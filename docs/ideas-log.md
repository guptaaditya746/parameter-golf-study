# Ideas log (Parameter Golf Study)

## To try

So far we studied how to store weights in fewer bits. Mixed 4/5/6 bits beat plain 5 bits by 0.000492 bits per byte. But our model uses only 7.47 MB of weight storage, and the real task allows **16,000,000 bytes for code plus compressed model**, with training under 10 minutes on 8×H100 ([rules](https://github.com/openai/parameter-golf)). The challenge ran March 18 to April 30, 2026, so we aim for **leaderboard-comparable** numbers, not a submission. For scale: the official baseline is 1.2244 and the best entry is 1.0565. Our 1.68 comes from a much smaller training run. Data and size come first.

### 1. Reproduce the official baseline end to end (size: large, GPU, 6-10 h)
**Why:** We have never run the official trainer, evaluator or artifact count. Without this, no later number can be compared.
**Plan:**
1. Run the unchanged [train_gpt.py](https://github.com/openai/parameter-golf/blob/main/train_gpt.py) on one A100. Use the official sp1024 data and full validation file.
   - Sub-steps: download about 10 train shards (about 2 GB), not the default 80; check hashes; remove the "< 22 GiB" MIG guard in our own scripts.
2. Measure tokens per second. The [baseline record](https://github.com/openai/parameter-golf/tree/main/records/track_10min_16mb/2026-03-17_NaiveBaseline) used 7.2B tokens in 600 s on 8×H100.
3. Run two tracks and name them clearly: (a) "A100 600 s", same clock time; (b) "A100 extended", more steps, as close to the baseline token count as one session allows. (b) needs more shards.
4. Report val_bpb before and after int8+zlib, and code + model bytes.
   - Sub-step: score one of our saved checkpoints with the official `eval_val` and explain any difference from our scorer.
**Decision:** Works if the run produces the official "exact roundtrip" line, total size is below 16,000,000 bytes, and 3 seeds of a short fixed-token run give a standard deviation we can write down. That spread is our noise check for all later ideas.
**Chart:** val_bpb against tokens trained (log x), our curve over the official 8×H100 log, with the quantized end point.
**Interview angle:** Bits per byte, training budgets, and fair reproduction.
**Sources:** [repo and rules](https://github.com/openai/parameter-golf), [baseline record](https://github.com/openai/parameter-golf/tree/main/records/track_10min_16mb/2026-03-17_NaiveBaseline), [data guide](https://github.com/openai/parameter-golf/blob/main/data/README.md)

### 2. Fill all 16 MB: better quantization and real compression (size: large, GPU, 8 h)
**Why:** We pack raw bits and use less than half the budget. The task counts **compressed** bytes, so entropy of the codes matters, not only bit width. This builds on our mixed-precision result.
**Plan:**
1. Take the FP32 checkpoints from idea 1. Do not retrain for each test.
2. Compare int8, int6, int5 and mixed, each packed with zlib, lzma, brotli and zstd. Count code bytes.
   - Sub-steps: per-row scales and clipping level; keep embeddings at higher precision.
3. Add GPTQ (quantization that corrects the error layer by layer), using training text for calibration. It was used in records such as [full-Hessian GPTQ](https://github.com/openai/parameter-golf/tree/main/records/track_10min_16mb/2026-03-29_Loader_FullGPTQ_XSA11_BigramHash2816).
4. Spend the saved bytes on a larger model. Train 2-3 sizes and pick by final score at 16 MB.
   - Sub-step: repeat the frozen mixed rule on new seeds with 5 shuffles each. Our current interval against uniform 5-bit includes zero.
**Decision:** New pipeline beats int8+zlib at ≤16,000,000 total bytes on 3 training seeds, paired, by more than 2× the seed spread of the difference. Choose settings on calibration text, score validation once.
**Chart:** val_bpb against total artifact bytes, one curve per scheme, with a vertical line at 16 MB.
**Interview angle:** Rate-distortion, quantization error, and why compression changes the best bit width.
**Sources:** [rules](https://github.com/openai/parameter-golf), [GPTQ record](https://github.com/openai/parameter-golf/tree/main/records/track_10min_16mb/2026-03-29_Loader_FullGPTQ_XSA11_BigramHash2816), [WD and int6 record](https://github.com/openai/parameter-golf/tree/main/records/track_10min_16mb/2026-04-03_MuonEqR_DepthRecurrence_WD090_AllInt6), [OpenAI summary](https://openai.com/index/what-parameter-golf-taught-us/)

### 3. Train the model to survive quantization (size: large, GPU, 8-10 h)
**Why:** In the official baseline, quantization costs 0.007 bits per byte (1.2172 to 1.2244). Records changed training to reduce this cost. Our own study only changed weights after training.
**Plan:**
1. Fix a short token budget from idea 1. Compare: baseline, stronger weight decay, late quantization-aware training (QAT), and both.
   - Sub-steps: EMA or weight averaging; weight clipping level.
2. Second factor: optimizer. The official script already uses Muon for matrices. Compare with AdamW only, same tokens.
3. Measure the quantization gap and compressed size for each.
   - Sub-step: redo per-matrix sensitivity; does QAT make layers more equal, so mixed bits stop helping?
**Decision:** Keep a change if the **after-quantization** score at equal tokens and ≤16 MB improves on all 3 seeds, and the mean gain is above 2× the seed spread.
**Chart:** Paired dots per recipe: score before and after quantization, with compressed size as a label.
**Interview angle:** QAT with straight-through estimator, weight decay, Muon vs AdamW.
**Sources:** [QAT record](https://github.com/openai/parameter-golf/tree/main/records/track_10min_16mb/2026-03-19_MLP3x_QAT_Int6_SlidingWindow), [WD record](https://github.com/openai/parameter-golf/tree/main/records/track_10min_16mb/2026-04-03_MuonEqR_DepthRecurrence_WD090_AllInt6), [baseline record](https://github.com/openai/parameter-golf/tree/main/records/track_10min_16mb/2026-03-17_NaiveBaseline)

### 4. Better scoring at test time: more context and legal test-time training (size: large, GPU, 6-8 h)
**Why:** This costs almost no artifact bytes. On the [leaderboard](https://github.com/openai/parameter-golf), a sliding-window entry scores 1.1925 against the 1.2244 baseline, and the top entries use test-time training (TTT) or n-gram methods. Our scorer uses fixed 512-token windows.
**Plan:**
1. On one fixed checkpoint, compare no overlap, stride 64, and longer context.
   - Sub-steps: train with longer sequences; a small n-gram mix on already-seen tokens.
2. Add score-first TTT: score a chunk first, then train on it. Never the other order.
3. Write a test that changes future tokens and checks that earlier scores do not change.
4. Report evaluation time. The official limit is 10 extra minutes on 8×H100.
**Decision:** The leak test passes. Gain is positive on 3 checkpoints and larger than the seed spread. Report it separately from model changes.
**Chart:** Waterfall: baseline score, then the gain from each step, with evaluation seconds.
**Interview angle:** Data leakage, causal evaluation, online learning.
**Sources:** [sliding window record](https://github.com/openai/parameter-golf/tree/main/records/track_10min_16mb/2026-03-19_SlidingWindowEval), [TTT record](https://github.com/openai/parameter-golf/tree/main/records/track_10min_16mb/2026-04-06_SP8192_QK5_LegalTTT_1.0828), [rules](https://github.com/openai/parameter-golf)

### 5. Depth recurrence and parameter sharing, at matched bytes (size: large, GPU, 10 h)
**Why:** Our WikiText test shared one block three times and scored worse (2.161 against 2.013 at 4,000 steps). But the shared model was also smaller, so it was not an equal-bytes test. Records instead repeat only some layers, after part of training.
**Plan:**
1. Arms: baseline; loop two middle layers once; loop three layers. Then use the freed or equal bytes for width.
   - Sub-steps: switch recurrence on late; layerwise LayerNorm scale; parallel attention/MLP.
2. Match the artifact bytes. Report both equal-token and equal-wall-time results, because loops are slower.
**Decision:** Looping wins only if it is better on 3 seeds at equal bytes **and** equal wall time.
**Chart:** Score against compute per token, point size = stored bytes.
**Interview angle:** Parameters vs FLOPs, weight tying, scaling laws.
**Sources:** [3-layer recurrence record](https://github.com/openai/parameter-golf/tree/main/records/track_10min_16mb/2026-04-09_SP8192_3LayerRecur_ParResid_QK525_LegalTTT), [recurrence record](https://github.com/openai/parameter-golf/tree/main/records/track_10min_16mb/2026-04-03_MuonEqR_DepthRecurrence_WD090_AllInt6)

### 6. Bigger vocabulary (tokenizer study) (size: medium, GPU + CPU, 8 h)
**Why:** Strong entries moved from 1,024 tokens to [4,096](https://github.com/openai/parameter-golf/tree/main/records/track_10min_16mb/2026-04-01_Vocab4096_MLPMult4_WD085) and [8,192](https://github.com/openai/parameter-golf/tree/main/records/track_10min_16mb/2026-04-05_SP8192_GPTQ-Embeddings_SDClip_Loop45x2). A bigger vocabulary covers more bytes per token but the embedding costs more of the 16 MB.
**Plan:**
1. First check the download size of the documents needed to re-tokenize ([data guide](https://github.com/openai/parameter-golf/blob/main/data/README.md); size unsure). Stop if it is too large.
2. Compare 1,024 and 4,096 (and 8,192 if cheap), with tied embeddings and equal total bytes.
   - Sub-steps: int8 embeddings; hashed bigram embedding; verify the byte count so the tokenizer cannot "lose" text.
**Decision:** Same validation text bytes for every arm. Better on 3 seeds at equal wall time and ≤16 MB.
**Chart:** Stacked bars of the byte budget (embedding, other weights, code) next to each score.
**Interview angle:** Tokenization trade-offs and why bpb, not token loss, compares tokenizers.
**Sources:** records above, [data guide](https://github.com/openai/parameter-golf/blob/main/data/README.md)

## Tried: worked

| Idea | Result | Evidence |
|---|---|---|
| Mixed 4/5/6 bits per matrix at exactly the 5-bit size (idea 1, exact-budget version) | Beat uniform 5-bit and a shuffled layout on all 3 FineWeb seeds. Gain vs 5-bit only 0.000492 bits per byte (0.029%); seed interval [-0.0017055, +0.0007217] includes zero; seed 2 reversed on unused text. Promising, not proven | [mixed.md](../results/mixed.md) |
| Re-export the official baseline replica: 6-bit weights + 16-bit embedding | 1.22427 bits per byte at 11.87 MB vs official int8 export 1.22668 at 15.86 MB (one model, one seed). Most of the export loss sits in the embedding | `results/compress_official.json` |

## Tried: did not work (and why)

| Idea | Result | Why |
|---|---|---|
| Adaptive precision: 4 bits everywhere, a fifth bit for every matrix that rounding hurts | Never beat plain 5-bit: same layout in 64 of 80 WikiText checkpoints, slightly worse in the other 16; on FineWeb +0.000048 bits per byte, 0 of 3 seeds better | Almost every matrix is hurt by rounding, so the rule promotes almost all of them and collapses into plain 5-bit ([transfer.md](../results/transfer.md), [study.md](../results/study.md)) |
| Remove the 1/127 row-scale floor of the official int8 export | No effect: at most 0.00001 bits per byte at 8, 6 or 5 bits | `results/compress_official.json` |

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
