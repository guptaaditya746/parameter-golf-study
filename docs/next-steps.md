# Next steps

[Existing ideas](ideas-log.md) · [Run plan](PLAN.md)

Allocate precision by calibration loss at equal payload size. Measure held-out bits per byte including the impact of decoding.

## Small-model allocation under a five-bit cap

At 4,000 steps for independent width-128 models the following mean test bits per byte were measured after reloading each representation. fp32 1.99180, uniform4 2.10127, uniform5 2.01288, adaptive 2.01288. Adaptive beat five bits in 0 of five seeds. Mean serialized payloads were 458,485 and 458,485 bytes, respectively.

Check the same decision at a second width. If the calibration-based ordering fails, compare independent penalties to joint loss changes before enlarging the model.

## Width replication

Across 80 matched checkpoints, adaptive allocation reproduced the uniform five-bit result and size 64 times. The 16 mean differences ranged from +0.000000 to +0.000818 bits per byte. Ties cannot support a strict improvement. Single-matrix penalties often favor promoting every matrix when the budget allows it.

## One-shard transfer to FineWeb

Each of three seeds trained on 98.304 million FineWeb targets. Decoded losses averaged 1.67831 bits per byte at full precision, 1.70287 at four bits, 1.68324 at five and 1.68329 under the adaptive policy. The paired change versus uniform five bits was +0.000048 with a 95% seed interval of [-0.000075, +0.000170]. Adaptive won 0 pairs. Each arm used 62,021,632 validation targets with 151,080,363 decoded target bytes.

Report the selected matrix layouts alongside prediction errors. Compare an actual rate-distortion curve with promotion under an equal upper bound. Reserve new validation data before choosing a rule.

## Resume point

The research step closed when the five-hour Codex allowance reached the reserved 5%. Slurm still had time available. One existing allocation served all eight studies. The work stopped before additional training. All three one-shard seeds and their four original precision arms finished. The later exact allocation comparison stopped on SIGTERM during seed 1 after the mixed arm. No complete comparison against the shuffle is available. The acceptance criterion remains unresolved. The local resume path requires the saved training folders.
