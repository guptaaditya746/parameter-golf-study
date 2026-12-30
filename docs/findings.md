# Findings

## Small-model allocation under a five-bit cap

At 4,000 steps for independent width-128 models the following mean test bits per byte were measured after reloading each representation. fp32 1.99180, uniform4 2.10127, uniform5 2.01288, adaptive 2.01288. Adaptive beat five bits in 0 of five seeds. Mean serialized payloads were 458,485 and 458,485 bytes, respectively.

## Width replication

Across 80 matched checkpoints, adaptive allocation reproduced the uniform five-bit result and size 64 times. The 16 mean differences ranged from +0.000000 to +0.000818 bits per byte. Ties cannot support a strict improvement. Single-matrix penalties often favor promoting every matrix when the budget allows it.

## One-shard transfer to FineWeb

Each of three seeds trained on 98.304 million FineWeb targets. Decoded losses averaged 1.67831 bits per byte at full precision, 1.70287 at four bits, 1.68324 at five and 1.68329 under the adaptive policy. The paired change versus uniform five bits was +0.000048 with a 95% seed interval of [-0.000075, +0.000170]. Adaptive won 0 pairs. Each arm used 62,021,632 validation targets with 151,080,363 decoded target bytes.

## Mixed precision at equal size

**At exactly 7,468,422 bytes, choosing four, five or six bits per matrix beat both controls on all three FineWeb seeds.** Compared with five bits everywhere the mean gain was 0.000492 bits per byte (0.029%). On a further 1,629,696 unused targets, mixed precision beat five bits on two seeds. The placement mattered more consistently than the choice to mix precisions.

[Study table](../results/mixed.md) · [Protocol](../docs/allocation.md)

## Compressing the official baseline replica

We replicated the official baseline (13,780 steps, seed 1337) on one A100 40 GB and scored it with the official int8 + zlib export: **1.22668 bits per byte**, 15,863,819 bytes. The official record is 1.2244. Then we tried other ways to store the same trained model ([results](../results/compress_official.json), [chart](figures/compress_official.svg)).

```mermaid
flowchart LR
  M[Trained model<br/>1.2190 before export] --> A[Official int8 export<br/>1.2267, 15.86 MB]
  M --> B[6-bit + 16-bit embedding<br/>1.2243, 11.87 MB]
  M --> C[8-bit + 16-bit embedding<br/>1.2193, 16.03 MB: over the cap]
```

- **The embedding is where the export loses quality.** Keeping only the token embedding in 16 bits brings 8-bit back to 1.21932, almost the 1.2190 before export. But that model is 16,032,978 bytes, over the 16,000,000 cap.
- **Best arm under the cap, chosen on calibration text before validation:** 6 bits for every matrix, embedding in 16 bits, brotli. **1.22427 bits per byte at 11,865,116 bytes**: 0.0024 better than the official export, and 4.0 MB smaller (the official export uses zlib; with brotli it would be 15,753,557 bytes).
- **The rounding floor did not matter.** Removing the official 1/127 floor on row scales changed scores by at most 0.00001. The idea that the floor wastes levels was wrong for this model.
- **Without the 16-bit embedding, fewer bits break the model:** 6-bit 1.3464, 5-bit 1.6548.
- **Limits:** one trained model, one seed. Clip levels were chosen on a training shard the run never read, then scored once on the full validation set. The freed 4.0 MB could pay for a wider model, which this study did not test.
