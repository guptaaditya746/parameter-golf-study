# Mixed-precision compression

**Can per-layer bit allocation improve compression at fixed artifact size?**

Proposed follow-up. Execution is pending. [Existing project](../README.md) · [Ideas and prior decisions](../docs/ideas-log.md) · [Learning notes](../NOTES.md)

## Reading and reproduction

Layer sensitivity motivates nonuniform precision. The challenge also charges for the information needed to reconstruct the model. [Read the reference](https://arxiv.org/abs/1905.03696)

Start with [the existing project entry point](../scripts/demo.py). Match its split, preprocessing, scorer and compute budget before changing one factor. Record the upstream revision, dataset version, reported value, reproduced value and difference. If the population or metric differs, report the two estimates separately.

## Comparison

| Choice | Proposed design |
| --- | --- |
| Reference | uniform quantisation |
| Candidate | sensitivity-aware allocation |
| Outcome | bits per byte (lower is better) |
| Independent unit | training seed |
| Development grid | minimum layer precision in bits · 2, 3, 4 |

Choose sensitive layers on calibration text. Use equal training time and enforce the total artifact cap before ranking on development text.

**Source fields.** seed, validation split, token loss sum, original bytes, serialized bytes and runtime. Keep raw data in its authorised environment. Export only paired aggregate scores. Check missingness, duplicate IDs, group sizes, outliers, failed runs and split overlap before fitting. Keep the same cases across settings.

## Interview questions

**How is the endpoint calculated?** Divide summed negative log likelihood in nats by ln(2) times the original byte count. Evaluate the reloaded artifact.

**What could produce a misleading win?** A codebook can erase apparent savings. Count metadata and decoding code and test reconstruction from a clean directory.

**Why compare in pairs?** For matched scores A and B, Var(B − A) = Var(A) + Var(B) − 2 Cov(A,B). Shared difficulty can reduce the variance of the difference. Equal group weights answer a different question from pooling all cases.

## Next decision

Check the original study criteria first. Freeze the setting on development scores. Inspect the held-out effect, its interval and the failure cases before accepting a change. Treat this replay as exploratory wherever the project specifies a different scorer, weighting or multiple-testing rule.

[Remote workflow](REMOTE.md) · [Machine-readable grid](study.json) · [Paper draft](manuscript.md)
