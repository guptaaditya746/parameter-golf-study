"""Audit the exact-budget comparison and export paired scores and bit assignments."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import statistics
import random

from allocation import choose
from gpu import same_gpu


def audit(result, reference):
    if reference["config"] != result["config"] or reference["config"]["pilot"]:
        raise ValueError("unpaired checkpoint")
    if "gpu" in result:  # files written before 30 Dec 2026 do not record it
        same_gpu([result, reference])
    arms = result["arms"]
    baseline = reference["arms"]["uniform5"]
    if arms["uniform5"] != baseline:
        raise ValueError("unpaired control")
    costs = result["calibration"]
    if any(set(row) != {"4", "5", "6"} for row in costs.values()):
        raise ValueError("incomplete calibration")
    # Width and layer shapes are supplied by the actual model, independently of scores.
    from fineweb import LanguageModel
    config = result["config"]
    model = LanguageModel(config["width"], config["depth"])
    sizes = {name: p.numel() for name, p in model.named_parameters() if p.ndim == 2}
    best = choose(sizes, {name: {int(k): v for k,v in row.items()} for name,row in costs.items()})
    if any(arms["mixed"]["layout"][k] != v for k,v in best.items()):
        raise ValueError("calibrated layout mismatch")
    layouts = {}
    predicted = {}
    for key in ("mixed", "shuffle", "uniform5"):
        arm = arms[key]
        for field in ("tokens", "bytes", "payload"):
            if arm[field] != baseline[field]:
                raise ValueError("unmatched " + field)
        if not math.isclose(arm["nats"] / (math.log(2) * arm["bytes"]), arm["bpb"], abs_tol=1e-12):
            raise ValueError("loss mismatch")
        if arm["layout"].keys() != baseline["layout"].keys():
            raise ValueError("missing parameter")
        for name, bits in arm["layout"].items():
            if name not in sizes and bits != 32:
                raise ValueError("changed vector precision")
        layouts[key] = {k: arm["layout"][k] for k in sizes}
        predicted[key] = sum(costs[k][str(b)] for k,b in layouts[key].items())
    if set(layouts["uniform5"].values()) != {5}:
        raise ValueError("invalid uniform baseline")
    def histogram(layout):
        return Counter((sizes[k],bits) for k,bits in layout.items())
    if histogram(layouts["mixed"]) != histogram(layouts["shuffle"]):
        raise ValueError("shuffle changed size groups")
    if sum(sizes[k]*(b-5) for k,b in layouts["mixed"].items()):
        raise ValueError("matrix budget mismatch")
    rng = random.Random(config["seed"])
    for size in sorted(set(sizes.values())):
        names = [name for name,n in sizes.items() if n == size]
        expected = [best[name] for name in names]
        rng.shuffle(expected)
        if expected != [layouts["shuffle"][name] for name in names]:
            raise ValueError("unexpected shuffle for this seed")
    changed = sum(b != layouts["shuffle"][k] for k,b in best.items())
    # Rebuild the header and count packed weights, row scales and full vectors.
    for arm in arms.values():
        stored = 4 + len(json.dumps(arm["layout"], sort_keys=True).encode())
        for name, p in model.named_parameters():
            bits = arm["layout"][name]
            stored += (bits*p.numel()+7)//8
            if bits != 32:
                stored += 4*p.shape[0]
        if stored != arm["payload"]:
            raise ValueError("serialized size mismatch")
    delta = {key: arms["mixed"]["bpb"] - arms[key]["bpb"] for key in ("uniform5","shuffle")}
    return dict(seed=config["seed"], payload=baseline["payload"], tokens=baseline["tokens"],
                bytes_scored=baseline["bytes"], bpb={k:v["bpb"] for k,v in arms.items()},
                delta=delta, predicted_delta={k:predicted["mixed"]-predicted[k] for k in delta},
                shuffle_changes=changed,
                mixed=best, shuffle=layouts["shuffle"])


def report(rows):
    if sorted(row["seed"] for row in rows) != [0,1,2]:
        raise ValueError("need exactly seeds 0, 1 and 2")
    if len({(r["payload"], r["tokens"], r["bytes_scored"]) for r in rows}) != 1:
        raise ValueError("different evaluation sizes")
    paired = {}
    for control in ("uniform5","shuffle"):
        values = [row["delta"][control] for row in rows]
        mean = statistics.mean(values)
        half = 4.302653 * statistics.stdev(values) / math.sqrt(3)
        paired[control] = dict(mean=mean, seed_interval=[mean-half,mean+half],
                               wins=sum(x < 0 for x in values))
    return dict(rows=sorted(rows,key=lambda r:r["seed"]), paired=paired,
                advance=all(x["wins"]==3 for x in paired.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("states", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    refs = {}
    for p in args.states.glob("*/result.json"):
        ref = json.loads(p.read_text())
        seed = ref["config"]["seed"]
        if seed in refs:
            raise ValueError("duplicate training seed")
        refs[seed] = ref
    results = [json.loads(p.read_text()) for p in args.out.glob("*/result.json")]
    rows = [audit(r,refs[r["config"]["seed"]]) for r in results]
    Path("results/mixed.json").write_text(json.dumps(report(rows),allow_nan=False,indent=2)+"\n")
