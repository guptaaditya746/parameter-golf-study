"""Check the GPU before a run, and keep results from different GPUs apart.

Allowed: exactly one visible GPU with at most 42 GiB. That covers an A100 MIG
slice (for example 3g.20gb, about 20 GiB) and a full A100 40 GB (about 39.4 GiB).
Larger cards such as an 80 GB H100 are refused, as the cluster policy asks.

A slice and a full card run at different speeds, so their results must never be
compared with each other. Every result file records `gpu` (name and memory), and
`same_gpu` refuses a comparison across different GPUs.
"""

MAX_GIB = 42


def one_gpu():
    """Return {"name", "memory_gib"} of the single visible GPU, or raise."""
    import torch  # imported here so the comparison helpers work without torch

    count = torch.cuda.device_count()
    if count != 1:
        raise RuntimeError(f"expected exactly one visible GPU, found {count}")
    props = torch.cuda.get_device_properties(0)
    gib = props.total_memory / 1024**3
    if gib > MAX_GIB:
        raise RuntimeError(f"{props.name} has {gib:.1f} GiB; use an A100 slice or a full A100 40 GB")
    return dict(name=props.name, memory_gib=round(gib, 2))


def gpu_of(record):
    """The GPU a result came from. Older files only stored the name.

    The name tells slice and full card apart: a slice is named like
    "NVIDIA A100-SXM4-40GB MIG 3g.20gb", the full card "NVIDIA A100-SXM4-40GB".
    """
    if "gpu" in record:
        return record["gpu"]["name"]
    for key in ("device", "hardware"):
        if key in record:
            return record[key]
    raise ValueError("result does not say which GPU it ran on")


def same_gpu(records):
    """Raise if the records come from more than one GPU; return that GPU's name."""
    names = {gpu_of(r) for r in records}
    if len(names) != 1:
        raise ValueError(f"results from different GPUs cannot be compared: {sorted(names)}")
    memory = {r["gpu"]["memory_gib"] for r in records if "gpu" in r}
    if len(memory) > 1:
        raise ValueError(f"results from GPUs with different memory: {sorted(memory)}")
    return names.pop()
