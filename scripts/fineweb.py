"""One-shard training and held-out byte evaluation for parameter allocation."""
import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import sentencepiece as spm
import torch
from torch import nn
from torch.nn import functional as F

from byte_lm import decode, roundtrip, save

SEQ = 512
MICRO = 16
ACC = 4
TOKENS = MICRO * SEQ * ACC
VOCAB = 1024


def read_shard(path):
    header = np.fromfile(path,dtype="<i4",count=256)
    if len(header)!=256 or tuple(header[:2])!=(20240520,1):
        raise ValueError(f"{path} header")
    if header[2] <= 1 or path.stat().st_size != 1024+int(header[2])*2:
        raise ValueError(f"{path} length")
    tokens = np.memmap(path,mode="c",offset=1024,dtype="<u2")
    if tokens.max() >= VOCAB:
        raise ValueError(f"{path} token")
    return torch.from_numpy(tokens)


def load(folder):
    expected=json.loads(Path("results/inputs.json").read_text())
    for fname,desc in expected["files"].items():
        with (folder/fname).open("rb") as f:
            if hashlib.file_digest(f,"sha256").hexdigest()!=desc["sha256"]:
                raise ValueError(f"input drift: {fname}")
    train, dev = [read_shard(folder/name) for name in ("train.bin","dev.bin")]
    if torch.equal(train[:SEQ*4],dev[:SEQ*4]):
        raise ValueError("overlapping prefixes")
    tokenizer=spm.SentencePieceProcessor(model_file=str(folder/"sp.model"))
    if tokenizer.vocab_size()!=VOCAB:
        raise ValueError("wrong tokenizer")
    return train,dev,tokenizer


def lengths(tokenizer):
    base=torch.zeros(VOCAB,dtype=torch.int32)
    boundary=torch.zeros(VOCAB,dtype=torch.bool)
    space=torch.zeros_like(boundary)
    for i in range(VOCAB):
        boundary[i]=tokenizer.is_control(i) or tokenizer.is_unknown(i) or tokenizer.is_unused(i)
        if boundary[i]:
            continue
        if tokenizer.is_byte(i):
            base[i]=1
            continue
        piece=tokenizer.id_to_piece(i)
        space[i]=piece.startswith("▁")
        base[i]=len(piece.removeprefix("▁").encode("utf-8"))
    return base,space,boundary


class LanguageModel(nn.Module):
    def __init__(self,width=384,depth=6):
        super().__init__()
        self.token=nn.Embedding(VOCAB,width)
        self.position=nn.Embedding(SEQ,width)
        self.layers=nn.ModuleList(nn.TransformerEncoderLayer(
            width,6,width*4,batch_first=True,dropout=0,norm_first=True,activation="gelu")
            for _ in range(depth))
        self.norm=nn.LayerNorm(width)
        self.out=nn.Linear(width,VOCAB,bias=False)
        self.register_buffer("future",torch.ones(SEQ,SEQ,dtype=torch.bool).triu(1))

    def forward(self,x):
        pos=torch.arange(x.size(1),device=x.device)
        h=self.token(x)+self.position(pos)
        for layer in self.layers:
            h=layer(h,src_mask=self.future,is_causal=True)
        return self.out(self.norm(h))


def objective(net, block, reduction="mean"):
    x,y=block[:-1].reshape(-1,SEQ),block[1:].reshape(-1,SEQ)
    with torch.autocast(device_type="cuda",dtype=torch.bfloat16):
        return F.cross_entropy(net(x).reshape(-1,VOCAB),y.reshape(-1),reduction=reduction)


@torch.no_grad()
def score(net, tokens, tables):
    n=(tokens.numel()-1)//SEQ*SEQ
    if n==0:
        raise ValueError("empty score")
    base,space,boundary=tables
    count=torch.zeros((),device=tokens.device,dtype=torch.int64)
    loss=torch.zeros((),device=tokens.device,dtype=torch.float64)
    for t in range(0,n,MICRO*SEQ):
        block=tokens[t:min(t+MICRO*SEQ,n)+1]
        loss+=objective(net,block,"sum").double()
        count+=(base[block[1:]]+(space[block[1:]] & ~boundary[block[:-1]])).sum()
    return dict(tokens=n,bytes=int(count),nats=float(loss),bpb=float(loss)/(int(count)*math.log(2)))


def train(model,train_tokens,folder,cfg):
    opt=torch.optim.AdamW(model.parameters(),fused=True,betas=(.9,.95),weight_decay=.1)
    start=0
    state=folder/"last.pt"
    if state.exists():
        saved=torch.load(state,weights_only=True,map_location="cpu")
        if saved["config"]!=cfg:
            raise ValueError("resume mismatch")
        start=saved["step"]
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["opt"])
    steps=cfg["steps"]
    if len(train_tokens)<TOKENS*steps+1:
        raise ValueError("shard exhausted")
    for step in range(start,steps):
        opt.param_groups[0]["lr"]=8e-4*min(1,(step+1)/100,(steps-step)/(.25*steps))
        opt.zero_grad(set_to_none=True)
        for i in range(ACC):
            offset=step*TOKENS+i*MICRO*SEQ
            error=objective(model,train_tokens[offset:offset+MICRO*SEQ+1])
            (error/ACC).backward()
        nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if (step+1)%200==0 or step+1==steps:
            save(state,dict(model=model.state_dict(),opt=opt.state_dict(),config=cfg,step=step+1))
            print("trained",step+1,float(error),flush=True)


@torch.no_grad()
def calibrate(net, calibration, tables):
    original={key:w.clone() for key,w in net.named_parameters()}
    ref=score(net,calibration,tables)["bpb"]
    risk={}
    for key,w in net.named_parameters():
        if w.ndim==2:
            w.copy_(decode(original[key],4))
            risk[key]=score(net,calibration,tables)["bpb"]-ref
            w.copy_(original[key])
    budget=sum(original[k].numel() for k in risk)
    chosen=[]
    for key in sorted(risk,key=lambda k:-risk[k]/original[k].numel()):
        size=original[key].numel()
        if size<=budget and risk[key]>0:
            chosen.append(key)
            budget-=size
    plans={}
    for arm in ("uniform4","uniform5","adaptive","fp32"):
        plans[arm]={k:32 for k in original}
        for key in risk:
            plans[arm][key]={"uniform4":4,"uniform5":5,"adaptive":4+int(key in chosen),"fp32":32}[arm]
    return plans,risk


def atomic(path, obj):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")
    tmp.replace(path)


def run(args):
    torch.set_num_threads(2)
    if torch.cuda.device_count()!=1 or torch.cuda.get_device_properties(0).total_memory>22*1024**3:
        raise ValueError("wrong GPU visibility")
    raw_train,raw_dev,sp=load(args.data)
    train_data=raw_train.long().cuda()
    tables=tuple(t.cuda() for t in lengths(sp))
    code=hashlib.sha256(Path(__file__).read_bytes()+Path(__file__).with_name("byte_lm.py").read_bytes()
                        +Path("results/inputs.json").read_bytes()).hexdigest()
    for seed in args.seeds:
        cfg=dict(seed=seed,code=code,steps=args.steps,pilot=args.pilot,width=args.width,depth=args.depth)
        root=args.output/hashlib.sha256(json.dumps(cfg).encode()).hexdigest()[:16]
        root.mkdir(parents=True,exist_ok=True)
        result=root/"result.json"
        if result.exists():
            continue
        start=time.monotonic()
        torch.manual_seed(seed)
        model=LanguageModel(args.width,args.depth).cuda()
        train(model,train_data,root,cfg)
        calibration=train_data[args.steps*TOKENS:args.steps*TOKENS+SEQ*128+1]
        if len(calibration)!=SEQ*128+1:
            raise ValueError("reserve calibration before validation")
        plans,risk=calibrate(model,calibration,tables)
        original={k:w.detach().clone() for k,w in model.named_parameters()}
        val=raw_dev[:SEQ*16+1] if args.pilot else raw_dev
        val=val.long().cuda()
        out=dict(config=cfg,sensitivity=risk,params=sum(v.numel() for v in original.values()),
                 train_tokens=args.steps*TOKENS,device=torch.cuda.get_device_name(),torch=str(torch.__version__),arms={})
        for arm,layout in plans.items():
            dest=root/(arm+".json")
            if not dest.exists():
                with torch.no_grad():
                    size=roundtrip(model,original,layout)
                stats=score(model,val,tables)
                stats.update(payload=size,layout=layout)
                atomic(dest,stats)
            out["arms"][arm]=json.loads(dest.read_text())
            print(seed,arm,out["arms"][arm]["bpb"],flush=True)
        assert out["arms"]["adaptive"]["payload"]<=out["arms"]["uniform5"]["payload"]
        out["last_invocation_seconds"]=time.monotonic()-start
        out["peak_allocated"]=torch.cuda.max_memory_allocated()
        atomic(result,out)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("data",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--steps",type=int,default=3000)
    p.add_argument("--seeds",type=int,nargs="+",default=[0,1,2])
    p.add_argument("--width",type=int, default=384)
    p.add_argument("--depth",type=int, default=6)
    p.add_argument("--pilot",action="store_true")
    run(p.parse_args())
