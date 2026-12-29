"""Follow-up to one-shard training. No gradient updates or validation-based selection."""
from pathlib import Path
import argparse
import json
import hashlib
import random

import torch

from fineweb import load, lengths, score, LanguageModel, SEQ, TOKENS, atomic
from byte_lm import roundtrip, decode
from allocation import choose
from gpu import one_gpu, same_gpu


@torch.no_grad()
def plan(net, calibration, tables, original, seed):
    ref=score(net,calibration,tables)["bpb"]
    costs={}
    sizes={}
    for name,w in net.named_parameters():
        if w.ndim!=2:
            continue
        sizes[name]=w.numel()
        costs[name]={}
        for bits in (4,5,6):
            w.copy_(decode(original[name],bits))
            costs[name][bits]=score(net,calibration,tables)["bpb"]-ref
            w.copy_(original[name])
    best=choose(sizes,costs)
    random_layout=best.copy()
    rng=random.Random(seed)
    for size in sorted(set(sizes.values())):
        keys=[name for name,n in sizes.items() if n==size]
        vals=[best[name] for name in keys]
        rng.shuffle(vals)
        random_layout.update(zip(keys,vals))
    return {"mixed":best,"shuffle":random_layout,"uniform5":{k:5 for k in sizes}},costs


def assess(root, train, val, tables, out):
    ref=json.loads((root/"result.json").read_text())
    gpu=one_gpu()
    same_gpu([ref,dict(gpu=gpu)])  # the uniform5 score below is reused from ref
    cfg=ref["config"]
    if cfg["pilot"] or cfg["steps"]!=3000:
        raise ValueError("training dose")
    state=torch.load(root/"last.pt",weights_only=True,map_location="cpu")
    if state["config"]!=cfg or state["step"]!=cfg["steps"]:
        raise ValueError("wrong checkpoint")
    code=hashlib.sha256(Path(__file__).read_bytes()+Path(__file__).with_name("allocation.py").read_bytes()
                        +(root/"result.json").read_bytes()).hexdigest()
    folder=out/code[:16]
    folder.mkdir(exist_ok=True,parents=True)
    target=folder/"result.json"
    if target.exists():
        return
    net=LanguageModel(cfg["width"],cfg["depth"]).cuda()
    net.load_state_dict(state["model"])
    original={k:w.detach().clone() for k,w in net.named_parameters()}
    offset=cfg["steps"]*TOKENS
    layouts,costs=plan(net,train[offset:offset+SEQ*128+1].long().cuda(),tables,original,cfg["seed"])
    metrics={}
    for key,layout in layouts.items():
        complete={k:layout.get(k,32) for k in original}
        with torch.no_grad():
            size=roundtrip(net,original,complete)
        if size!=ref["arms"]["uniform5"]["payload"]:
            raise ValueError("unmatched artifact sizes")
        prior=next((v for v in [ref["arms"]["uniform5"],*metrics.values()] if v["layout"]==complete),None)
        path=folder/(key+".json")
        if not path.exists():
            if prior is None:
                prior=score(net,val,tables)
                prior.update(payload=size,layout=complete)
            atomic(path,prior)
        metrics[key]=json.loads(path.read_text())
        print(cfg["seed"],key,metrics[key]["bpb"],flush=True)
    atomic(target,dict(config=cfg,gpu=gpu,analysis_code=code,calibration=costs,arms=metrics))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("data",type=Path)
    p.add_argument("states",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    torch.set_num_threads(2)
    one_gpu()
    train,dev,sp=load(args.data)
    tables=tuple(t.cuda() for t in lengths(sp))
    val=dev.long().cuda()
    for path in sorted(args.states.glob("*/result.json")):
        assess(path.parent,train,val,tables,args.out)
