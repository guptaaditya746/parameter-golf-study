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

## Small-model allocation under a five-bit cap

At 4,000 steps for independent width-128 models the following mean test bits per byte were measured after reloading each representation. fp32 1.99180, uniform4 2.10127, uniform5 2.01288, adaptive 2.01288. Adaptive beat five bits in 0 of five seeds. Mean serialized payloads were 458,485 and 458,485 bytes, respectively.

Check the same decision at a second width. If the calibration-based ordering fails, compare independent penalties to joint loss changes before enlarging the model.

## Width replication

Across 80 matched checkpoints, adaptive allocation reproduced the uniform five-bit result and size 64 times. The 16 mean differences ranged from +0.000000 to +0.000818 bits per byte. Ties cannot support a strict improvement. Single-matrix penalties often favor promoting every matrix when the budget allows it.

## One-shard transfer to FineWeb

Each of three seeds trained on 98.304 million FineWeb targets. Decoded losses averaged 1.67831 bits per byte at full precision, 1.70287 at four bits, 1.68324 at five and 1.68329 under the adaptive policy. The paired change versus uniform five bits was +0.000048 with a 95% seed interval of [-0.000075, +0.000170]. Adaptive won 0 pairs. Each arm used 62,021,632 validation targets with 151,080,363 decoded target bytes.

Report the selected matrix layouts alongside prediction errors. Compare an actual rate-distortion curve with promotion under an equal upper bound. Reserve new validation data before choosing a rule.

## Mixed precision at equal size

**At exactly 7,468,422 bytes, choosing four, five or six bits per matrix beat both controls on all three FineWeb seeds.** Compared with five bits everywhere the mean gain was 0.000492 bits per byte (0.029%). On a further 1,629,696 unused targets, mixed precision beat five bits on two seeds. The placement mattered more consistently than the choice to mix precisions.

Freeze the rule before collecting more data. The seed 2 reversal on the tail rules out a blanket recommendation.
