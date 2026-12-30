"""Idea 2: store the official trainer's checkpoint in fewer bytes, or better at the same size. No retraining.

The official baseline rounds every large matrix to int8 (one scale per row), saves it with torch.save and
compresses it with zlib. This script keeps that file format, so the official dequantizer reads every arm
unchanged, and varies three things:

  * bits per weight: 8, 6 or 5 (values stored in int8, so a compressor can exploit the unused range),
  * the clipping level (which percentile of |w| per row maps to the largest code),
  * whether the tied token embedding stays in fp16,
  * the smallest allowed row scale. The official code floors every row scale at 1/127 ("official"). For any
    row whose largest kept weight is below 1, the step is then fixed at 1/127 (about 0.0079), so a row of small
    weights uses only a few of the 255 levels. "none" uses a floor of 1e-8 instead, so the step follows the row,

and four compressors: zlib (official), lzma, zstd and brotli.

Honesty rules:
  * Clipping levels are chosen on calibration text from a training shard the run never read.
  * The candidate is chosen on calibration text among arms under 16,000,000 total bytes, BEFORE validation.
  * Every arm is then scored once on the full official validation file with the official eval_val.
  * The int8+zlib control must reproduce the trainer's own "final_int8_zlib_roundtrip_exact" number.

Usage (inside the job, official data staged):
  python scripts/compress_official.py RUN_DIR DATA_DIR TOKENIZER CALIB_SHARD OUT_JSON
RUN_DIR holds final_model.pt, the copied train_gpt.py and logs/<run>.txt.
"""
import argparse
import importlib.util
import io
import json
import lzma
import os
import re
import sys
import time
import zlib
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gpu import one_gpu  # noqa: E402

CAP = 16_000_000
PERCENTILES = (99.99984, 99.99, 99.9, 99.5)  # 99.99984 is the official int8 setting


def load_official(run_dir, data_dir, tokenizer):
    os.environ.update(DATA_PATH=str(data_dir), TOKENIZER_PATH=str(tokenizer))
    spec = importlib.util.spec_from_file_location("train_gpt", run_dir / "train_gpt.py")
    tg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tg)  # defines functions and Hyperparameters; main() does not run
    return tg


def build_model(tg, args, device):
    """Same construction as the official main(): bf16 model, fp32 linears and small params, compiled."""
    model = tg.GPT(vocab_size=args.vocab_size, num_layers=args.num_layers, model_dim=args.model_dim,
                   num_heads=args.num_heads, num_kv_heads=args.num_kv_heads, mlp_mult=args.mlp_mult,
                   tie_embeddings=args.tie_embeddings, tied_embed_init_std=args.tied_embed_init_std,
                   logit_softcap=args.logit_softcap, rope_base=args.rope_base,
                   qk_gain_init=args.qk_gain_init).to(device).bfloat16()
    for module in model.modules():
        if isinstance(module, tg.CastedLinear):
            module.float()
    tg.restore_low_dim_params_to_fp32(model)
    return model, torch.compile(model, dynamic=False, fullgraph=True)


def quantize(tg, state, bits, pct, keep_embedding, floor="official"):
    """The official per-row scheme with a chosen bit width and clip level, in the official file format."""
    if bits == 8 and pct == PERCENTILES[0] and not keep_embedding and floor == "official":
        return tg.quantize_state_dict_int8(state)[0]  # the untouched official function
    qmax = 2 ** (bits - 1) - 1
    smallest = 1.0 / qmax if floor == "official" else 1e-8
    obj = {"__quant_format__": "int8_clean_per_row_v1", "quantized": {}, "scales": {}, "dtypes": {},
           "passthrough": {}, "qmeta": {}, "passthrough_orig_dtypes": {}}
    for name, tensor in state.items():
        t = tensor.detach().to("cpu").contiguous()
        if not t.is_floating_point():
            obj["passthrough"][name] = t
            continue
        small = t.numel() <= tg.INT8_KEEP_FLOAT_MAX_NUMEL
        if small or (keep_embedding and name == "tok_emb.weight"):
            obj["passthrough"][name] = tg.keep_float_tensor(name, t, obj["passthrough_orig_dtypes"])
            continue
        t32 = t.float()
        if t32.ndim == 2:
            clip = torch.quantile(t32.abs(), pct / 100.0, dim=1)
            scale = (clip / qmax).clamp_min(smallest)
            q = torch.clamp(torch.round(torch.clamp(t32, -clip[:, None], clip[:, None]) / scale[:, None]), -qmax, qmax)
            obj["qmeta"][name] = {"scheme": "per_row", "axis": 0}
            scale = scale.to(tg.INT8_PER_ROW_SCALE_DTYPE)
        else:
            clip = float(torch.quantile(t32.abs().flatten(), pct / 100.0))
            scale = torch.tensor(clip / qmax if clip > 0 else 1.0, dtype=torch.float32)
            q = torch.clamp(torch.round(torch.clamp(t32, -clip, clip) / scale), -qmax, qmax)
        obj["quantized"][name] = q.to(torch.int8).contiguous()
        obj["scales"][name] = scale.contiguous()
        obj["dtypes"][name] = str(t.dtype).removeprefix("torch.")
    return obj


def compressors():
    found = {"zlib": lambda b: zlib.compress(b, level=9),
             "lzma": lambda b: lzma.compress(b, preset=9 | lzma.PRESET_EXTREME)}
    try:
        import zstandard
        found["zstd"] = lambda b: zstandard.ZstdCompressor(level=22).compress(b)
    except ImportError:
        pass
    try:
        import brotli
        found["brotli"] = lambda b: brotli.compress(b, quality=11)
    except ImportError:
        pass
    return found


def score(tg, args, model, compiled, state_obj, tokens, luts, device):
    model.load_state_dict(tg.dequantize_state_dict_int8(state_obj), strict=True)
    loss, bpb = tg.eval_val(args, compiled, 0, 1, device, 8, tokens, *luts)
    return dict(loss=loss, bpb=bpb)


def main():
    p = argparse.ArgumentParser()
    for name in ("run_dir", "data_dir", "tokenizer", "calib_shard", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--calib-tokens", type=int, default=4 * 524_288)
    p.add_argument("--smoke-val-tokens", type=int, default=0,
                   help="smoke test only: score this many validation tokens and skip the control check")
    a = p.parse_args()
    gpu = one_gpu()
    started = time.time()
    tg = load_official(a.run_dir, a.data_dir, a.tokenizer)
    args = tg.Hyperparameters()
    device = torch.device("cuda", 0)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    from torch.backends.cuda import enable_cudnn_sdp, enable_flash_sdp, enable_math_sdp, enable_mem_efficient_sdp
    enable_cudnn_sdp(False); enable_flash_sdp(True); enable_mem_efficient_sdp(False); enable_math_sdp(False)

    import sentencepiece as spm
    sp = spm.SentencePieceProcessor(model_file=str(a.tokenizer))
    luts = tg.build_sentencepiece_luts(sp, args.vocab_size, device)
    val = tg.load_validation_tokens(args.val_files, args.train_seq_len)
    if a.smoke_val_tokens:
        val = val[: a.smoke_val_tokens + 1].contiguous()
    calib_all = tg.load_data_shard(a.calib_shard)
    calib = calib_all[: a.calib_tokens + 1].contiguous()

    code_bytes = len((a.run_dir / "train_gpt.py").read_text(encoding="utf-8").encode("utf-8"))
    log = next((a.run_dir / "logs").glob("*.txt")).read_text()
    official = float(re.findall(r"final_int8_zlib_roundtrip_exact val_loss:\S+ val_bpb:(\S+)", log)[-1])
    raw = re.findall(r"step:(\d+)/\d+ val_loss:\S+ val_bpb:(\S+)", log)[-1]
    state = torch.load(a.run_dir / "final_model.pt", map_location="cpu")
    model, compiled = build_model(tg, args, device)
    packers = compressors()

    # 1. Choose the clip level per (bits, embedding, floor) on calibration text only.
    calibration = []
    for bits in (8, 6, 5):
        for keep in (False, True):
            for floor in ("official", "none"):
                for pct in PERCENTILES:
                    obj = quantize(tg, state, bits, pct, keep, floor)
                    stats = score(tg, args, model, compiled, obj, calib, luts, device)
                    calibration.append(dict(bits=bits, keep_embedding=keep, floor=floor, percentile=pct,
                                            calib_bpb=stats["bpb"]))
                    print("calib", bits, keep, floor, pct, round(stats["bpb"], 5), flush=True)
    chosen = {}
    for row in calibration:
        key = (row["bits"], row["keep_embedding"], row["floor"])
        if key not in chosen or row["calib_bpb"] < chosen[key]["calib_bpb"]:
            chosen[key] = row
    official_key = dict(bits=8, keep_embedding=False, floor="official", percentile=PERCENTILES[0])

    # 2. Sizes of every chosen scheme under every compressor (sizes need no validation text).
    arms = [dict(official_key, official=True,
                 calib_bpb=next(r["calib_bpb"] for r in calibration if all(r[k] == v for k, v in official_key.items())))]
    arms += [dict(row, official=False) for row in chosen.values()
             if any(row[k] != v for k, v in official_key.items())]  # the control is not repeated
    for arm in arms:
        obj = quantize(tg, state, arm["bits"], arm["percentile"], arm["keep_embedding"], arm["floor"])
        buf = io.BytesIO(); torch.save(obj, buf); blob = buf.getvalue()
        arm["raw_bytes"] = len(blob)
        arm["model_bytes"] = {name: len(pack(blob)) for name, pack in packers.items()}
        arm["total_bytes"] = {name: n + code_bytes for name, n in arm["model_bytes"].items()}
        arm["obj"] = obj

    # 3. Pick the candidate BEFORE validation: lowest calibration bpb among non-official arms that fit
    #    under 16,000,000 total bytes with their smallest compressor.
    def best_size(arm):
        return min(arm["total_bytes"].items(), key=lambda kv: kv[1])
    fitting = [arm for arm in arms[1:] if best_size(arm)[1] < CAP]
    candidate = min(fitting, key=lambda arm: arm["calib_bpb"]) if fitting else None

    # 4. Score every arm once on the full validation file.
    for arm in arms:
        arm.update(score(tg, args, model, compiled, arm.pop("obj"), val, luts, device))
        print("val", arm["bits"], arm["keep_embedding"], arm["floor"], arm["percentile"], round(arm["bpb"], 6), flush=True)
    control = arms[0]
    if not a.smoke_val_tokens and abs(control["bpb"] - official) > 1e-5:
        raise SystemExit(f"control {control['bpb']:.8f} does not reproduce the trainer's {official:.8f}")

    report = dict(run=a.run_dir.name, smoke=bool(a.smoke_val_tokens), gpu=gpu, torch=str(torch.__version__), code_bytes=code_bytes, cap=CAP,
                  calib_shard=a.calib_shard.name, calib_tokens=a.calib_tokens, val_tokens=int(val.numel() - 1),
                  trainer_prequant=dict(step=int(raw[0]), bpb=float(raw[1])), trainer_roundtrip_bpb=official,
                  calibration=calibration, arms=arms,
                  candidate=None if candidate is None else dict(
                      bits=candidate["bits"], keep_embedding=candidate["keep_embedding"], floor=candidate["floor"],
                      percentile=candidate["percentile"], compressor=best_size(candidate)[0],
                      total_bytes=best_size(candidate)[1], bpb=candidate["bpb"],
                      minus_control=candidate["bpb"] - control["bpb"]),
                  seconds=time.time() - started)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = a.out.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    tmp.replace(a.out)
    print(json.dumps(report["candidate"]), flush=True)


if __name__ == "__main__":
    main()
