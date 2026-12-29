"""Exploratory evaluation of locked layouts beyond training and calibration."""
from pathlib import Path
import argparse
import json
import statistics

import torch

from check_resume import read_seed
from fineweb import LanguageModel, load, lengths, score, atomic, SEQ, TOKENS
from byte_lm import roundtrip


@torch.no_grad()
def run(data,states,out):
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_properties(0).total_memory >= 22*1024**3:
        raise RuntimeError("expected one slice")
    train, _, tokenizer = load(data)
    tables = tuple(t.cuda() for t in lengths(tokenizer))
    locked = json.loads(Path("results/mixed.json").read_text())
    rows = []
    for seed in range(3):
        root, training = read_seed(states,seed)
        _, study = read_seed(out,seed)
        cfg = training["config"]
        ckpt = torch.load(root/"last.pt",weights_only=True,map_location="cpu")
        if cfg != study["config"] or cfg != ckpt["config"] or cfg["pilot"] or ckpt["step"] != cfg["steps"]:
            raise ValueError("unmatched checkpoint")
        # Leave a gap of one whole window beyond the last calibration target.
        start = cfg["steps"] * TOKENS + (128+1) * SEQ
        tail = train[start:].long().cuda()
        net = LanguageModel(cfg["width"],cfg["depth"]).cuda()
        net.load_state_dict(ckpt["model"])
        original = {key:p.clone() for key,p in net.named_parameters()}
        saved = locked["rows"][seed]
        metrics = {}
        for arm in ("uniform5","mixed","shuffle"):
            layout = study["arms"][arm]["layout"]
            for key, w in original.items():
                expected = 32 if w.ndim != 2 else 5 if arm == "uniform5" else saved[arm][key]
                if layout[key] != expected:
                    raise ValueError("layout changed")
            if roundtrip(net,original,layout) != saved["payload"]:
                raise ValueError("payload changed")
            metrics[arm] = score(net,tail,tables)
        if len({(x["tokens"],x["bytes"]) for x in metrics.values()}) != 1:
            raise ValueError("different scored text")
        delta = {arm:metrics["mixed"]["bpb"]-metrics[arm]["bpb"] for arm in ("uniform5","shuffle")}
        rows.append(dict(seed=seed,offset=start,metrics=metrics,delta=delta))
        print(seed,delta,flush=True)
    stats = {arm:dict(mean=statistics.mean(r["delta"][arm] for r in rows),
                      wins=sum(r["delta"][arm]<0 for r in rows)) for arm in ("uniform5","shuffle")}
    atomic(Path("results/tail.json"),dict(rows=rows,paired=stats))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for arg in ("data","states","out"):
        parser.add_argument(arg,type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    run(args.data,args.states,args.out)
