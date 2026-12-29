# Ideas log (Parameter Golf Study)

## To try

Start with the [reference run](PLAN.md). Freeze the comparison before tuning and use paired measurements on held-out examples.

### 1. Allocate precision by sensitivity

Measure loss changes from quantising one layer at a time on calibration text. Allocate bits under a total serialized size cap and compare with uniform precision.

**Decision.** Require lower held-out bits per byte after decoding with all metadata counted.

### 2. Trade depth for shared parameters

Train recurrent blocks with shared weights and compare with a shallower untied model. Match stored bytes and wall time.

**Decision.** Keep sharing if validation loss falls across seeds with both constraints met. Report tokens processed.

### 3. Optimise vocabulary and output cost together

Compare tied embeddings and factored output layers at several vocabulary sizes. Include tokenizer overhead under the upstream rules.

**Decision.** Select on development text and verify once on identical validation bytes. Reject models exceeding time or size.

## Tried: worked

No benchmark runs yet. Record the idea, score change, uncertainty and run link here.

## Tried: did not work (and why)

No failed experiments recorded. Include failures and inconclusive comparisons with the evidence and next decision.
