"""Independently replay the interrupted seed's saved mixed arm from FP32."""
from pathlib import Path
import argparse
import json
import torch

from fineweb import LanguageModel, load, lengths, score, atomic
from byte_lm import roundtrip


def read_seed(root, seed):
    reports = []
    for path in root.glob("*/result.json"):
        report = json.loads(path.read_text())
        if report["config"]["seed"] == seed:
            reports.append((path.parent,report))
    if len(reports) != 1:
        raise ValueError("expected one report for the requested seed")
    return reports[0]


@torch.no_grad()
def replay(data, states, out):
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_properties(0).total_memory >= 22*1024**3:
        raise RuntimeError("expected one slice")
    folder, training = read_seed(states, 1)
    _, result = read_seed(out, 1)
    cfg = training["config"]
    state = torch.load(folder/"last.pt", weights_only=True, map_location="cpu")
    if result["config"] != cfg or state["config"] != cfg or state["step"] != 3000 or cfg["pilot"]:
        raise ValueError("mismatched training state")
    _, validation, tokenizer = load(data)
    tables = tuple(t.cuda() for t in lengths(tokenizer))
    net = LanguageModel(cfg["width"],cfg["depth"]).cuda()
    net.load_state_dict(state["model"])
    original = {name: p.clone() for name,p in net.named_parameters()}
    prior = result["arms"]["mixed"]
    size = roundtrip(net, original, prior["layout"])
    observed = score(net,validation.long().cuda(),tables)
    observed["payload"] = size
    original_metrics = {key:prior[key] for key in observed}
    audit = dict(seed=1, arm="mixed", original=original_metrics, replay=observed,
                 identical=observed==original_metrics)
    atomic(Path("results/resume.json"),audit)
    print(audit,flush=True)
    if not audit["identical"]:
        raise ValueError("resumed evaluation changed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for arg in ("data","states","out"):
        parser.add_argument(arg,type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    replay(args.data,args.states,args.out)
