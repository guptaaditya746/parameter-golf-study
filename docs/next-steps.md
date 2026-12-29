# Next steps

[Existing ideas](ideas-log.md) · [Run plan](PLAN.md)

Allocate precision by calibration loss at equal payload size. Measure held-out bits per byte including the impact of decoding.

## Small-model allocation under a five-bit cap

At 4,000 steps for independent width-128 models the following mean test bits per byte were measured after reloading each representation. fp32 1.99180, uniform4 2.10127, uniform5 2.01288, adaptive 2.01288. Adaptive beat five bits in 0 of five seeds. Mean serialized payloads were 458,485 and 458,485 bytes, respectively.

Check the same decision at a second width. If the calibration-based ordering fails, compare independent penalties to joint loss changes before enlarging the model.

## Width replication

Across 80 matched checkpoints, adaptive allocation reproduced the uniform five-bit result and size 64 times. The 16 mean differences ranged from +0.000000 to +0.000818 bits per byte. Ties cannot support a strict improvement. Single-matrix penalties often favor promoting every matrix when the budget allows it.
