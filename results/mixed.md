# Exact-budget allocation on FineWeb

## Mixed precision at equal size

The original rule could leave bytes unused. The second study spends the same budget on every arm. Uniform gives five bits to every matrix. Mixed allocates four, five or six bits using calibration text. Shuffle moves those same bit assignments between equal-sized matrices. The uniform baseline comes from the same three training checkpoints. All arms include the layout, per-row scales and FP32 vectors.

**At exactly 7,468,422 bytes, choosing four, five or six bits per matrix beat both controls on all three FineWeb seeds.** Compared with five bits everywhere the mean gain was 0.000492 bits per byte (0.029%). On a further 1,629,696 unused targets, mixed precision beat five bits on two seeds. The placement mattered more consistently than the choice to mix precisions.

| Seed | Uniform 5 | Shuffled | Mixed | Mixed − uniform | Mixed − shuffled | Shuffled matrices changed |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1.6813501 | 1.6819893 | 1.6809727 | -0.0003774 | -0.0010165 | 12 |
| 1 | 1.6879049 | 1.6882176 | 1.6868773 | -0.0010275 | -0.0013402 | 10 |
| 2 | 1.6804656 | 1.6814717 | 1.6803948 | -0.0000708 | -0.0010769 | 12 |

Lower bits per byte is better. Each score uses 62,021,632 targets and 151,080,363 bytes. The paired mean against uniform was -0.0004919 with a 95% seed interval of [-0.0017055, +0.0007217]. Against the shuffle it was -0.0011445 [-0.0015721, -0.0007170]. These descriptive t intervals have two degrees of freedom. All three seeds share the training order and evaluation text. There is only one shuffle per seed.

The [predeclared rule](../docs/allocation.md) required six strict wins on the full validation file. Mixed precision passed. With three seeds an exact one-sided sign test against one control has a minimum p-value of 1/8 under independent fair signs. We still have little precision on the expected gain over uniform quantization.

### Calibration and failures

| Seed | Predicted change vs uniform | Measured change | 4-bit matrices | 5-bit matrices | 6-bit matrices |
|---:|---:|---:|---:|---:|---:|
| 0 | -0.0017342 | -0.0003774 | 3 | 18 | 6 |
| 1 | -0.0013758 | -0.0010275 | 4 | 18 | 5 |
| 2 | -0.0010157 | -0.0000708 | 5 | 15 | 7 |

Calibration overpredicted the gain on all three seeds. In seed 2 it predicted a gain of 0.001016 and delivered only 0.000071. The allocator estimates each matrix in isolation. Interactions and changes between calibration and evaluation text could both explain the gap.

### Unused shard tail

After reading the main results, we locked the layouts and scored complete windows beginning at token index 98,370,048. This leaves one full context after calibration. Each model scored 1,629,696 targets covering 3,965,913 bytes. These windows share the same source shard, so this is a sensitivity check.

| Seed | Mixed − uniform | Mixed − shuffled |
|---:|---:|---:|
| 0 | -0.0003476 | -0.0010090 |
| 1 | -0.0009645 | -0.0013584 |
| 2 | +0.0000441 | -0.0009801 |

Seed 2 reversed against uniform. The means were -0.0004226 and -0.0011158 respectively. Performance against shuffle held up in all three pairs. This justifies testing the frozen rule on fresh training shards and more initializations before recommending a different storage format.

### Reproducibility

A fresh decode of the saved seed 1 layout reproduced all stored loss, denominator and payload metrics exactly. The comparison measures stored parameter bytes and leaves decoder size and latency open. No leaderboard score follows from these checkpoints.

[Bit assignments and scores](mixed.json) · [Resume check](resume.json) · [Tail scores](tail.json) · [Reproduction](../docs/allocation.md)
