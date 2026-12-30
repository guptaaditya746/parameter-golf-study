# Parameter Golf study

**Interview prep:** [60-second pitch, questions, bugs to find and CV bullets](docs/interview.md)

[Research guide](research/README.md) · [Paper draft](research/manuscript.md) · [Remote runs](research/REMOTE.md)

**Question.** How much language-model quality fits in a fixed number of stored bytes?

**At exactly 7,468,422 bytes, choosing four, five or six bits per matrix beat both controls on all three FineWeb seeds.** Compared with five bits everywhere the mean gain was 0.000492 bits per byte (0.029%). On a further 1,629,696 unused targets, mixed precision beat five bits on two seeds. The placement mattered more consistently than the choice to mix precisions.

[Per-seed comparisons](results/mixed.md) · [Layouts and scores](results/mixed.json) · [Held-out tail](results/tail.json) · [Replay](results/resume.json)

![Paired changes across all three seeds](docs/figures/mixed.svg)

### Official baseline replica and a better export

We retrained the official baseline on one A100 (1.2267 bits per byte after the official int8 export; the record is 1.2244). Storing the same model as **6-bit weights with a 16-bit embedding** gave **1.2243 at 11.87 MB instead of 15.86 MB**. One model, one seed. Removing the official rounding floor changed nothing. [Findings](docs/findings.md#compressing-the-official-baseline-replica)

![Size against score for each export](docs/figures/compress_official.svg)

### Earlier adaptive precision study

I tested one idea: start every weight matrix at 4 bits and give a fifth bit to each matrix that rounding to 4 bits makes worse (**adaptive precision**), never storing more than plain 5-bit. **It never beat plain 5-bit.** On small WikiText models it chose the same layout in 64 of 80 cases and was slightly worse in the other 16. On FineWeb (3 seeds) the difference was +0.00005 bits per byte [-0.00008, +0.00017], an interval that includes zero, while storing up to 1% fewer bytes.

The bigger lesson is the trade-off itself: 5-bit weights cost **+0.005 bits per byte** against full precision while storing **6.2x less**. Dropping to 4-bit costs another +0.020.

![Stored size versus score for each precision on FineWeb](docs/figures/transfer.png)

> **Read this first.** Sizes count the stored weights only, not the decoder code the real challenge also charges for. Training used one FineWeb shard on one A100 MIG slice, not the challenge's 8 x H100 in ten minutes, so this is not a challenge score. The WikiText models are the same 80 checkpoints trained in the `marin-speedrun` study.

## How adaptive precision works

```mermaid
flowchart LR
    A["Trained model"] --> B["Round one matrix<br/>to 4 bits"]
    B --> C["Loss increase on<br/>calibration text"]
    C --> E["5 bits for every matrix<br/>that rounding hurt,<br/>4 bits for the rest"]
    E --> F["Pack, reload,<br/>score validation text"]
```

Why it tied: almost every matrix was hurt by rounding, so almost every matrix got its fifth bit, and the result was plain 5-bit again. Matrices that rounding did not hurt stayed at 4 bits, which saved a few bytes but cost a little accuracy.

## Results

FineWeb, 11.6M-parameter model, mean of 3 seeds, scored after decoding the stored weights:

| Precision | Stored weights (MB) | Validation bits per byte | vs 5-bit |
|---|--:|--:|--:|
| Full precision (32-bit) | 46.52 | 1.67831 | -0.00493 |
| 4-bit everywhere | 6.02 | 1.70287 | +0.01962 |
| 5-bit everywhere | 7.47 | 1.68324 | reference |
| Adaptive bits per matrix | 7.44 | 1.68329 | +0.00005 |

Adaptive won 0 of 3 seed pairs. Each score covers 62,021,632 validation tokens (151,080,363 bytes).

![Adaptive minus 5-bit on the WikiText models](docs/figures/study.png)

[FineWeb table](results/transfer.md) · [WikiText table](results/study.md) · [Raw numbers](results/) · [FineWeb protocol](docs/transfer.md) · [Exact-budget follow-up](docs/allocation.md)

## What this teaches

- **Bits per byte** is loss in nats divided by ln 2 and by the number of original text bytes, so different tokenizers can be compared fairly.
- **Quantisation is a size-quality trade-off.** Measure it after decoding, with every stored byte counted.
- **A greedy rule can collapse into the baseline.** Check whether the "new" method actually picked anything different.

## Open work

- Test the frozen mixed rule on new shards and report decoder bytes and decode time.
- Count decoder code and test a full challenge-style artifact.

## Try it

```bash
python -m unittest discover -s tests -v   # standard library only
python scripts/demo.py                    # tiny made-up example, prints JSON
```

Redraw the new chart from the saved results (needs matplotlib): `python scripts/plot_transfer.py`

[Run plan](docs/PLAN.md) · [Ideas log](docs/ideas-log.md) · [Experiment log](docs/experiment-log.md) · [Findings](docs/findings.md) · [Next steps](docs/next-steps.md) · [Learning notes](NOTES.md) · [Cluster guide](docs/slurm-guide.md)

[Parameter Golf](https://github.com/openai/parameter-golf) · [Sources](NOTICE.md)
