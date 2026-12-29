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
