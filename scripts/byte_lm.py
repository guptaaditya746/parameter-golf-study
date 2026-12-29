"""Reduced WikiText-2 byte LM. Requires torch, numpy and pyarrow."""
import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from torch import nn
from torch.nn import functional as F

LENGTH = 128
BATCH = 32


def corpus(folder):
    parts = {}
    hashes = {}
    for split in ("train", "validation", "test"):
        path = folder / (split + ".parquet")
        hashes[split] = hashlib.sha256(path.read_bytes()).hexdigest()
        rows = pq.read_table(path, columns=["text"])["text"].to_pylist()
        raw = "\n".join(rows).encode("utf-8")
        if len(raw) < LENGTH * BATCH + 1:
            raise ValueError(split)
        parts[split] = torch.frombuffer(bytearray(raw), dtype=torch.uint8).long().cuda()
    if len(set(hashes.values())) != 3:
        raise ValueError("duplicate splits")
    return parts, hashes


class LM(nn.Module):
    def __init__(self, width, shared):
        super().__init__()
        self.token = nn.Embedding(256, width)
        self.position = nn.Embedding(LENGTH, width)
        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(width, 4, width * 4, dropout=0, batch_first=True,
                                       norm_first=True, activation="gelu")
            for _ in range(1 if shared else 3)])
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, 256, bias=False)
        self.register_buffer("mask", torch.triu(torch.ones(LENGTH, LENGTH, dtype=torch.bool), 1))

    def forward(self, tokens):
        h = self.token(tokens) + self.position(torch.arange(tokens.size(1), device=tokens.device))
        for i in range(3):
            h = self.blocks[i % len(self.blocks)](h, src_mask=self.mask, is_causal=True)
        return self.head(self.norm(h))


def loss(net, batch):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = net(batch[:, :-1])
        return F.cross_entropy(logits.flatten(0, 1), batch[:, 1:].reshape(-1))


@torch.no_grad()
def bpb(net, data, count=1024):
    n = min(count, (len(data)-1) // LENGTH)
    rows = data.unfold(0, LENGTH+1, LENGTH)[:n]
    return sum(loss(net, b) * len(b) for b in rows.split(BATCH)).item() / (n * math.log(2))


def save(path, state):
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def train(parts, config, folder):
    torch.manual_seed(config["seed"])
    net = LM(config["width"], config["shared"]).cuda()
    opt = torch.optim.AdamW(net.parameters(), fused=True)
    stream = torch.Generator(device="cuda").manual_seed(config["seed"])
    path = folder / "state.pt"
    step = 0
    if path.exists():
        ck = torch.load(path, weights_only=True)
        if ck["config"] != config:
            raise ValueError("checkpoint configuration mismatch")
        net.load_state_dict(ck["net"])
        opt.load_state_dict(ck["opt"])
        stream.set_state(ck["rng"])
        step = ck["step"]
    data = parts["train"]
    steps = config["steps"]
    offsets = torch.arange(LENGTH+1, device="cuda")
    for t in range(step, steps):
        lr = .002 * min(1., (t+1)/50, (steps-t)/(.2*steps))
        opt.param_groups[0]["lr"] = lr
        opt.zero_grad(set_to_none=True)
        for _ in range(2):
            start = torch.randint(len(data)-LENGTH, (BATCH, 1), generator=stream, device="cuda")
            (loss(net, data[start + offsets]) / 2).backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        if (t+1) % 500 == 0 or t+1 == steps:
            save(path, dict(net=net.state_dict(), opt=opt.state_dict(), step=t+1,
                            rng=stream.get_state(), config=config))
            print(folder, t+1, bpb(net, parts["validation"], 128), flush=True)
    return net


def decode(matrix, bits):
    # Per output row, keep the scale at full precision.
    limit = (1 << (bits - 1)) - 1
    scale = matrix.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / limit
    codes = (matrix / scale).round().clamp(-limit, limit)
    return codes * scale


def pack(w, bits):
    if bits == 32:
        return w.cpu().numpy().astype("<f4").tobytes()
    limit = (1 << (bits - 1)) - 1
    scale = w.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / limit
    codes = (w / scale).round().clamp(-limit, limit).to(torch.int16).cpu().numpy() + limit
    planes = ((codes.reshape(-1, 1) >> np.arange(bits)) & 1).astype(np.uint8)
    return scale.cpu().numpy().astype("<f4").tobytes() + np.packbits(planes).tobytes()


def unpack(blob, w, bits):
    if bits == 32:
        array = np.frombuffer(blob, "<f4").reshape(w.shape).copy()
    else:
        n = w.size(0)
        scale = np.frombuffer(blob[:4*n], "<f4").reshape(n, 1)
        packed = np.frombuffer(blob[4*n:], np.uint8)
        planes = np.unpackbits(packed, count=w.numel()*bits).reshape(-1, bits)
        codes = planes @ (1 << np.arange(bits))
        array = (codes.reshape(w.shape) - (1 << (bits-1)) + 1) * scale
    return torch.as_tensor(array, device=w.device, dtype=w.dtype)


def roundtrip(net, original, layout):
    schema = json.dumps(layout, sort_keys=True).encode()
    artifact = len(schema).to_bytes(4,"little") + schema
    items = dict(net.named_parameters())
    pieces = [pack(original[key], layout[key]) for key in items]
    artifact += b"".join(pieces)
    pos = 4 + int.from_bytes(artifact[:4],"little")
    widths = json.loads(artifact[4:pos])
    for key, w in items.items():
        bits = widths[key]
        size = (bits*w.numel()+7)//8 + (0 if bits == 32 else 4*w.shape[0])
        w.copy_(unpack(artifact[pos:pos+size], w, bits))
        pos += size
    assert pos == len(artifact)
    return len(artifact)


@torch.no_grad()
def sensitivity(net, parts):
    weights = {k: v for k,v in net.named_parameters() if v.ndim == 2}
    original = {k: v.clone() for k,v in weights.items()}
    calib = parts["validation"][:LENGTH*256+1]
    ref = bpb(net, calib)
    penalty = {}
    for key, w in weights.items():
        w.copy_(decode(original[key], 4))
        penalty[key] = bpb(net, calib) - ref
        w.copy_(original[key])
    # Start with 4 bits. Spend an extra bit per weight on average.
    budget = sum(w.numel() for w in weights.values())
    chosen = []
    for key in sorted(weights, key=lambda k: -penalty[k] / weights[k].numel()):
        size = weights[key].numel()
        if size <= budget and penalty[key] > 0:
            chosen.append(key)
            budget -= size
    report = dict(penalty=penalty, promoted=chosen)
    original.update({k:v.clone() for k,v in net.named_parameters() if v.ndim != 2})
    for name in ("fp32", "uniform4", "uniform5", "adaptive"):
        layout = {key: 32 for key in original}
        for key in weights:
            layout[key] = {"fp32":32, "uniform4":4, "uniform5":5, "adaptive":4+int(key in chosen)}[name]
        size = roundtrip(net, original, layout)
        report[name] = dict(test_bpb=bpb(net, parts["test"], 100000), payload_bytes=size)
    assert report["adaptive"]["payload_bytes"] <= report["uniform5"]["payload_bytes"]
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("scratch", type=Path)
    p.add_argument("--steps", type=int, nargs="+", default=[1000,2000,4000])
    p.add_argument("--seeds", type=int, nargs="+", default=[0,1,2])
    p.add_argument("--width", type=int, default=128)
    p.add_argument("--golf", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(2)
    device = torch.cuda.get_device_properties(0)
    assert torch.cuda.device_count() == 1 and device.total_memory < 22*1024**3
    parts, hashes = corpus(args.data)
    for steps in args.steps:
        for seed in args.seeds:
            for shared in ([False] if args.golf else [False, True]):
                cfg = dict(steps=steps, seed=seed, shared=shared, width=args.width, hashes=hashes,
                           code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
                folder = args.scratch / hashlib.sha256(json.dumps(cfg).encode()).hexdigest()[:16]
                folder.mkdir(parents=True, exist_ok=True)
                result = folder / "result.json"
                if result.exists():
                    continue
                start = time.monotonic()
                model = train(parts, cfg, folder)
                report = dict(config=cfg, params=sum(p.numel() for p in model.parameters()),
                              tokens=steps*2*BATCH*LENGTH, validation=bpb(model, parts["validation"]),
                              device=device.name, torch=str(torch.__version__))
                report.update(sensitivity(model, parts) if args.golf else {"test_bpb":bpb(model, parts["test"],100000)})
                report["elapsed"] = time.monotonic() - start
                result.with_suffix(".tmp").write_text(json.dumps(report, allow_nan=False))
                result.with_suffix(".tmp").replace(result)
                print(report, flush=True)
