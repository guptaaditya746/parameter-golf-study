"""Evaluate paired saved training states without rerunning training."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from byte_lm import LM, corpus, sensitivity


def evaluate(path, parts, hashes, root):
    meta = json.loads(path.read_text())
    cfg = meta["config"]
    if cfg["hashes"] != hashes:
        raise ValueError("input drift")
    identity = hashlib.sha256(path.read_bytes() + Path(__file__).read_bytes() +
                              Path(__file__).with_name("byte_lm.py").read_bytes()).hexdigest()[:16]
    target = root / identity / "result.json"
    if target.exists():
        return
    target.parent.mkdir(exist_ok=True, parents=True)
    state = torch.load(path.with_name("state.pt"), map_location="cpu", weights_only=True)
    if state["config"] != cfg or state["step"] != cfg["steps"]:
        raise ValueError("state and report disagree")
    net = LM(cfg["width"], cfg["shared"]).cuda()
    net.load_state_dict(state["net"])
    results = sensitivity(net, parts)
    if abs(results["fp32"]["test_bpb"] - meta["test_bpb"]) > .0001:
        raise ValueError("reference mismatch")
    meta.update(results)
    target.with_suffix(".tmp").write_text(json.dumps(meta,allow_nan=False)+"\n")
    target.with_suffix(".tmp").replace(target)
    print(identity, cfg["steps"], cfg["seed"], cfg["shared"], results["adaptive"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("training", type=Path)
    p.add_argument("output", type=Path)
    args=p.parse_args()
    torch.set_num_threads(2)
    if torch.cuda.device_count()!=1:
        raise ValueError("expected one visible slice")
    parts, hashes = corpus(args.data)
    for result in sorted(args.training.glob("*/result.json")):
        evaluate(result,parts,hashes,args.output)
