# Results

| File | What it holds |
|---|---|
| [study.json](study.json) | The 80 WikiText checkpoints re-scored at full precision, 4-bit, 5-bit and adaptive precision. |
| [study.md](study.md) | Adaptive minus 5-bit as a paired table. |
| [paired.json](paired.json) | Paired differences per width and budget. |
| [transfer.json](transfer.json) | FineWeb runs: 3 seeds x 4 precisions, sizes, scores and bit layouts. |
| [transfer.md](transfer.md) | The FineWeb runs as a table. |
| [inputs.json](inputs.json) | Pinned FineWeb input files with hashes. |
| [demo.json](demo.json) | Output of the tiny made-up CPU demo. CI checks it still matches. |

None of these is an official competition score. The main [README](../README.md) explains each result and its limits.

## Run record

Save one Markdown report per run with its date, commit, configuration, seed, data revision, split, evaluator, hardware, elapsed time, reference score, candidate score, uncertainty and conclusion. Keep raw outputs in `runs/`.

## Fixed payloads

The [comparison](mixed.md) links the [scores and matrix widths](mixed.json), [interrupted arm replay](resume.json) and [unused tail diagnostic](tail.json). Regenerate the chart with `python scripts/plot_mixed.py` from the repository root.

## Which GPU

Scripts run on exactly one GPU: an A100 MIG slice or a full A100 40 GB ([scripts/gpu.py](../scripts/gpu.py)). New result files record `gpu` (name and memory). A slice and a full card run at different speeds, so the summary scripts refuse to compare results from different GPUs. Older files only record the name, which already tells them apart (a slice name ends in `MIG 3g.20gb`).
