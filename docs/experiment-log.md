# Experiment Log

## Small-model allocation under a five-bit cap

At 4,000 steps for independent width-128 models the following mean test bits per byte were measured after reloading each representation. fp32 1.99180, uniform4 2.10127, uniform5 2.01288, adaptive 2.01288. Adaptive beat five bits in 0 of five seeds. Mean serialized payloads were 458,485 and 458,485 bytes, respectively.

Use the [study instructions](study.md) and run the small grid. The score uses WikiText-2 raw test bytes. The smoke trial of three updates tested inference and volume accounting. It is excluded from all study tables. All states are paired with the original training run and checked against its reference score before inclusion. Four CPU tests cover duplicate splits, causal masking, uniform loss and packing. See the [paired comparison](../results/study.md). The [official task](https://github.com/openai/parameter-golf) counts a complete artifact trained on FineWeb. These small payloads require a separate decoder.

## Width replication

Across 80 matched checkpoints, adaptive allocation reproduced the uniform five-bit result and size 64 times. The 16 mean differences ranged from +0.000000 to +0.000818 bits per byte. Ties cannot support a strict improvement. Single-matrix penalties often favor promoting every matrix when the budget allows it.

All paired states passed reference-score and payload checks. Each of 16 contrasts uses five independent initializations. Small and wide models reuse the same underlying corpus. One study compares decoded test loss under a common payload ceiling. Its intervals describe seed dispersion conditional on this split. Run both commands from [the study design](study.md). Execute `python scripts/paired.py` and `python scripts/plot_study.py` from the repository root with Matplotlib 3.10.8. The [run table](../results/study.md) reports paired 95% intervals.

## One-shard transfer to FineWeb

Each of three seeds trained on 98.304 million FineWeb targets. Decoded losses averaged 1.67831 bits per byte at full precision, 1.70287 at four bits, 1.68324 at five and 1.68329 under the adaptive policy. The paired change versus uniform five bits was +0.000048 with a 95% seed interval of [-0.000075, +0.000170]. Adaptive won 0 pairs. Each arm used 62,021,632 validation targets with 151,080,363 decoded target bytes.

[Protocol and commands](transfer.md) · [Per-seed score and size](../results/transfer.md). The trial uses a 512-token evaluation context, one training shard and an external decoder. Test-set curves from WikiText informed this follow-up. The FineWeb diagnostic uses the reference byte accounting. It cannot establish a full challenge score. The interval uses the paired t statistic with two degrees of freedom. It describes variation across initializations under identical training order.

## Allocation closeout

The research step closed when the five-hour Codex allowance reached the reserved 5%. Slurm still had time available. One existing allocation served all eight studies. The work stopped before additional training. All three one-shard seeds and their four original precision arms finished. The later exact allocation comparison stopped on SIGTERM during seed 1 after the mixed arm. No complete comparison against the shuffle is available. The acceptance criterion remains unresolved. The local resume path requires the saved training folders.

## Mixed precision at equal size

**At exactly 7,468,422 bytes, choosing four, five or six bits per matrix beat both controls on all three FineWeb seeds.** Compared with five bits everywhere the mean gain was 0.000492 bits per byte (0.029%). On a further 1,629,696 unused targets, mixed precision beat five bits on two seeds. The placement mattered more consistently than the choice to mix precisions.

Resumed from the three local step-3,000 checkpoints. The analysis hash matched the archived seed 1 mixed score. Completed the missing shuffled evaluation and the other two pairs. The [fresh replay](../results/resume.json) exactly matched the saved score. The audit reconstructed the allocation, random permutation, scored counts, and stored size. Added a post-hoc check using the unused tail with fixed layouts. All comparisons share the same training runs.

[Study table](../results/mixed.md) · [Protocol](../docs/allocation.md)
