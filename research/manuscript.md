# Mixed-precision compression — working manuscript

## Abstract

Layer sensitivity motivates nonuniform precision. The challenge also charges for the information needed to reconstruct the model. We propose a paired study of sensitivity-aware allocation against uniform quantisation. The primary question is whether the change improves bits per byte on unseen groups.

## Methods

Choose sensitive layers on calibration text. Use equal training time and enforce the total artifact cap before ranking on development text. The proposed search varies minimum layer precision in bits over 2, 3, 4. We select the best mean development gain, resolving ties by the listed order. Each training seed contributes equally to the exploratory estimate.

Divide summed negative log likelihood in nats by ln(2) times the original byte count. Evaluate the reloaded artifact.

## Planned results

| Comparison | Independent groups | Reference | Candidate | Signed gain | Interval |
| --- | --- | --- | --- | --- | --- |
| bits per byte | pending | pending | pending | pending | pending |

Figure 1 will show the held-out paired gain with a zero reference line. Report the study-specific checks alongside the [replay report](REMOTE.md). Keep synthetic controls separate from measured evidence.

## Limitations

A codebook can erase apparent savings. Count metadata and decoding code and test reconstruction from a clean directory. The development search adds selection uncertainty. The group bootstrap conditions on the already selected setting. Report how many groups were available and whether confirmation used genuinely fresh data.

## Reference

[HAWQ mixed precision](https://arxiv.org/abs/1905.03696)

## Small-model allocation under a five-bit cap

At 4,000 steps for independent width-128 models the following mean test bits per byte were measured after reloading each representation. fp32 1.99180, uniform4 2.10127, uniform5 2.01288, adaptive 2.01288. Adaptive beat five bits in 0 of five seeds. Mean serialized payloads were 458,485 and 458,485 bytes, respectively.

Check the same decision at a second width. If the calibration-based ordering fails, compare independent penalties to joint loss changes before enlarging the model.

![Five-seed budget ladder](../docs/figures/study.png)

## Width replication

Across 80 matched checkpoints, adaptive allocation reproduced the uniform five-bit result and size 64 times. The 16 mean differences ranged from +0.000000 to +0.000818 bits per byte. Ties cannot support a strict improvement. Single-matrix penalties often favor promoting every matrix when the budget allows it.

## One-shard transfer to FineWeb

Each of three seeds trained on 98.304 million FineWeb targets. Decoded losses averaged 1.67831 bits per byte at full precision, 1.70287 at four bits, 1.68324 at five and 1.68329 under the adaptive policy. The paired change versus uniform five bits was +0.000048 with a 95% seed interval of [-0.000075, +0.000170]. Adaptive won 0 pairs. Each arm used 62,021,632 validation targets with 151,080,363 decoded target bytes.

Report the selected matrix layouts alongside prediction errors. Compare an actual rate-distortion curve with promotion under an equal upper bound. Reserve new validation data before choosing a rule.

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

[Bit assignments and scores](../results/mixed.json) · [Resume check](../results/resume.json) · [Tail scores](../results/tail.json) · [Reproduction](../docs/allocation.md)
