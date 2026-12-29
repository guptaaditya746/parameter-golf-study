# Exact payload comparison

The first byte models exposed a limitation. Offering a fifth bit to each matrix with positive sensitivity can promote every matrix. When all get five bits, the model is identical to the control.

## Follow-up decided before scoring FineWeb

For each of the same three seeds use the original FP32 state and the same 128 calibration windows. Perturb one matrix at a time to four, five and six bits. Measure the excess calibration loss in bits per byte. Minimize the sum of those penalties over matrix widths under an exact five-bit payload. Keep row scales and vector parameters fixed. Ignore joint effects in the allocation model. Score the jointly rounded, decoded network to measure their impact.

For a matrix with n elements the change in bytes from the reference is (bits − 5) × n / 8. Every matrix here has an integral number of bytes at all three widths. Use a dynamic program keyed by cumulative change. Discard paths whose remaining matrices cannot bring that change back to zero. Retain the cheapest partial layout for each change. Compare total payloads after serializing the header. Require equality before scoring.

Compare to uniform five and to a shuffle of the selected precisions within equal-size matrix groups. The latter preserves the bit histogram and tests whether assigning a specific precision to a specific layer mattered. A fixed-size group with one member cannot contribute to this control. Record unchanged layouts. Report per-seed contrasts and keep all seeds. Require lower validation bits per byte than both controls across all three seeds to advance. No tuning on validation.

## Run

From the repository root, finish the [training protocol](transfer.md) using an unchanged checkout. Keep private checkpoints on local scratch.

```bash
python scripts/test_allocation.py
python scripts/mixed.py "$DATA" "$SCRATCH" "$OUT"
```

Keep one output directory per version. The script reuses completed arms if the input configuration and study code match. The uniform control is read from the paired training report. These contrasts share data and weights with the first study.

## Audit and decision

Run `python scripts/report_mixed.py "$SCRATCH" "$OUT"` after evaluation. It reconstructs the optimization from the logged calibration costs, checks the stored payload and scored denominators, and verifies that the shuffle preserves the precision counts within each matrix size. It also checks the uniform control against each original training report. To resume, retain the original script bytes, training reports, checkpoints and completed arm files.

In results/mixed.json, delta is mixed minus control in validation bits per byte. A negative value favors mixed. Predicted deltas use sums of isolated calibration losses. Their discrepancy from measured deltas includes both interactions and the change in text. The paired t intervals across three initializations use two degrees of freedom and describe only seed variation. The primary decision uses all six strict comparisons. There is one shuffle per seed, so variability over alternative shuffles remains unknown.

## Replay and sensitivity

Use the same states as the primary run. From the repository root, run the following in sequence under the existing wrapper on one slice. Use a fresh private output folder per study version. The byte language model module imports PyArrow. Stage that package with Torch, NumPy and SentencePiece.

```bash
python scripts/report_mixed.py "$SCRATCH" "$OUT"
python scripts/plot_mixed.py
python scripts/check_resume.py "$DATA" "$SCRATCH" "$OUT"
python scripts/check_tail.py "$DATA" "$SCRATCH" "$OUT"
```

The independent replay reconstructs the saved seed 1 mixed layout from its FP32 checkpoint. All five metrics must compare exactly to pass the replay check on this stack. The exploratory tail check uses the saved widths from results/mixed.json, skipping all trained targets, 128 calibration windows and a one-window gap. It scores all remaining complete windows with the original byte accounting. Keep the validation decision independent of this secondary diagnostic.
