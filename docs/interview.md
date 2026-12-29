# Interview prep: Parameter Golf study

**How to use this page:** read a question, answer it out loud in under 90 seconds, then open the model answer.
Interviewers almost always ask "why?" next, so practise the reason, not only the fact.

> **Read this first.** This is a study in the spirit of OpenAI's Parameter Golf challenge, not a challenge score.
> Sizes count the stored weights only, not the decoder code the real challenge also charges for. Training used one
> FineWeb shard on one A100 MIG slice (a fraction of one GPU), not the challenge's hardware or time limit. The main
> gain is tiny and not yet proven. All numbers come from [`results/`](../results/README.md).

## Whole project in one picture

```mermaid
flowchart LR
    A["Data<br/>1 FineWeb shard,<br/>98,304,000 training tokens"] --> B["Model<br/>11.6M parameters,<br/>3 seeds"]
    B --> C["Compress<br/>4, 5 or 6 bits per matrix,<br/>count every stored byte"]
    C --> D["Try 1: adaptive bits<br/>collapsed into plain 5-bit,<br/>+0.00005, not proven"]
    C --> E["Try 2: mixed bits at exactly<br/>7,468,422 bytes"]
    E --> F["Evaluation<br/>decode, score 62,021,632 tokens,<br/>vs uniform 5-bit and a shuffle"]
    F --> G["Result<br/>won 3 of 3 seeds vs both,<br/>-0.000492 bits per byte = 0.029%,<br/>interval vs 5-bit includes zero"]
    D --> H["Lesson<br/>where the bits go matters,<br/>but the gain is tiny and unproven"]
    G --> H
```

## 60-second pitch

> I studied how much language-model quality fits in a fixed number of stored bytes. I trained an 11.6-million
> parameter model on one FineWeb shard with three seeds, then stored its weights at 4, 5 or 6 bits and scored the
> decoded model, counting every stored byte. Five bits cost only 0.005 bits per byte against full precision while
> storing 6.2 times less. My first idea, "adaptive precision", never beat plain 5-bit: the rule gave almost every
> matrix the fifth bit, so it collapsed into the baseline. My second idea spent exactly the 5-bit budget on a
> mix of 4, 5 and 6 bits. It beat uniform 5-bit and a shuffled control on all three seeds. But the gain is tiny,
> 0.029%, the seed interval against 5-bit includes zero, calibration over-predicted the gain, and one seed reversed
> on extra text. So the honest summary is: promising, not proven.

## Likely interview questions

1. What does "quantising weights to 5 bits" mean here, and what does it cost?
   > *your answer*

   <details><summary>Model answer</summary>

   For each row of a weight matrix I find the largest absolute value, use it to set a scale, and round every weight
   to one of a few integer levels. With 5 bits there are 31 levels (−15 to +15); each row keeps its scale as a 32-bit
   float. Then I decode back to floats and score the model. On FineWeb, 5-bit everywhere stored 7,468,422 bytes
   instead of 46,524,833 (6.2 times less) and cost +0.0049 bits per byte (mean of 3 seeds). Going down to 4 bits cost
   another +0.0196, so the cost grows fast as bits drop.

   </details>

2. Why do you insist on "counting every stored byte"?
   > *your answer*

   <details><summary>Model answer</summary>

   Because it is easy to cheat by accident. A 4-bit matrix also needs its per-row scales, the vectors (biases, layer
   norms) stay at 32 bits, and the file needs a small header that says which matrix has how many bits. I pack all of
   that, reload it from the bytes, and only then score. The mixed and uniform layouts were compared at exactly
   7,468,422 bytes each, header included. What I still do not count is the decoder code, which the real challenge
   does count.

   </details>

3. Your first idea, "adaptive precision", failed. What was it, and why did it fail?
   > *your answer*

   <details><summary>Model answer</summary>

   Start every matrix at 4 bits. Round one matrix at a time to 4 bits and measure how much the loss goes up on
   calibration text. Give a fifth bit to each matrix that rounding hurt, without exceeding the 5-bit size. The problem:
   almost every matrix was hurt a little, so almost every matrix got its fifth bit. On FineWeb, seed 0 promoted all 27
   matrices, so it *was* plain 5-bit; seeds 1 and 2 left 2 and 1 matrices at 4 bits and were slightly worse. On the 80
   WikiText models it copied 5-bit in 64 cases and was worse in the other 16. The rule could only choose 4 or 5 bits,
   never 6, so its only possible moves were to copy the baseline or to save a few bytes at a small cost.

   </details>

4. How did you fix that design in the second study?
   > *your answer*

   <details><summary>Model answer</summary>

   I allowed 4, 5 or 6 bits per matrix and required the total to be *exactly* the 5-bit size. So any 6-bit matrix must
   be paid for by 4-bit matrices. For each matrix I measured the calibration loss at 4, 5 and 6 bits, alone. Then a
   small dynamic program chose the layout with the lowest total predicted loss: its state is "how many bytes am I
   above or below the 5-bit budget so far", and it drops paths that can no longer get back to zero. The chosen
   layouts used 3 to 5 four-bit matrices and 5 to 7 six-bit matrices out of 27.

   </details>

5. Why add a "shuffle" control? Isn't uniform 5-bit enough?
   > *your answer*

   <details><summary>Model answer</summary>

   Uniform 5-bit asks "is mixing precisions better at all?". The shuffle asks "does it matter *which* matrix gets
   which precision?". It keeps the same number of 4-, 5- and 6-bit matrices but moves them between matrices of the
   same size, so the byte count stays identical. Mixed beat the shuffle on all 3 seeds by −0.00114 bits per byte on
   average (−0.0011445), interval [−0.0015721, −0.0007170], which excludes zero. So placement mattered more clearly than mixing itself.
   One limit: only one shuffle per seed.

   </details>

6. Mixed precision won on all 3 seeds against both controls. Is that proof?
   > *your answer*

   <details><summary>Model answer</summary>

   No. With 3 seeds, even if the method did nothing, there is a 1 in 8 chance that all three differences go the same
   way by luck. So the best possible one-sided sign-test p-value is 1/8, which is not small. Against uniform 5-bit the
   mean change was −0.000492 with a seed interval of [−0.0017055, +0.0007217], which includes zero. I would call it
   "passed my pre-declared rule" but "not proven".

   </details>

7. How big is the gain in practical terms?
   > *your answer*

   <details><summary>Model answer</summary>

   Tiny. −0.000492 bits per byte on a score of about 1.683 is 0.029%. Per seed it ranged from −0.0010275 to only
   −0.0000708. For comparison, going from 5 to 4 bits everywhere costs +0.0196. So the mixed layout recovers a very
   small slice of what quantisation costs. It is interesting as a method, but it would not move a leaderboard on its
   own.

   </details>

8. Your calibration predicted a bigger gain than you measured. Why?
   > *your answer*

   <details><summary>Model answer</summary>

   On all 3 seeds the predicted gain was larger than the real one. Worst case, seed 2: predicted −0.0010157, measured
   −0.0000708. Two reasons are likely. First, the allocator measures each matrix alone and adds the costs, but when
   many matrices are rounded together their errors interact. Second, calibration text is a small slice of training
   text, while the score is on the full validation file. The lesson: a per-part cost model is a ranking tool, not a
   promise of the size of the gain.

   </details>

9. What happened on the "unused tail", and what does it tell you?
   > *your answer*

   <details><summary>Model answer</summary>

   After seeing the main results, I froze the layouts and scored 1,629,696 extra tokens from the end of the training
   shard that the model never trained on. Mixed still beat the shuffle on all 3 seeds, but against uniform 5-bit seed 2
   reversed: +0.0000441, so mixed was slightly worse there. The check was post-hoc and on the same shard, so it is
   only a sensitivity check. It is a clear warning against recommending the mixed format before testing on fresh data.

   </details>

10. Why use bits per byte instead of loss per token?
    > *your answer*

    <details><summary>Model answer</summary>

    Loss per token depends on the tokenizer: a tokenizer with longer tokens has fewer, harder tokens. Bits per byte
    divides the total loss (in nats, divided by ln 2) by the number of bytes of the original text, so different
    tokenizers can be compared. Getting the byte count right is fiddly: each validation score here covers 62,021,632
    tokens and 151,080,363 bytes, counted with the same rules as the reference evaluator (spaces at word starts,
    byte-fallback tokens, special-token boundaries).

    </details>

11. Training was interrupted. How do you know the resumed results are trustworthy?
    > *your answer*

    <details><summary>Model answer</summary>

    The run stopped during seed 1. Before trusting the resumed run, I decoded the saved seed 1 mixed layout again from
    its checkpoint and compared everything: tokens, bytes, summed loss, bits per byte (1.6868773446807799) and payload
    (7,468,422). All five matched exactly. An audit script also rebuilt the allocation, the shuffle and the stored
    size from the logs.

    </details>

12. Is this a Parameter Golf score?
    > *your answer*

    <details><summary>Model answer</summary>

    No. The challenge counts the whole artifact including code, and trains on much more hardware under a time limit.
    I trained on 98,304,000 tokens from one shard on a GPU slice, and counted only the stored weights. What carries
    over is the method: measure after decoding, match sizes exactly, and use a control that isolates the idea.

    </details>

13. What would you do next, and what would change your mind?
    > *your answer*

    <details><summary>Model answer</summary>

    Freeze the rule exactly as it is, then test it on new training shards with more seeds and several shuffles per
    seed, and add the decoder code and decode time to the size. If mixed precision still beats uniform 5-bit on most
    seeds with an interval that excludes zero, I would recommend it. If the gain against uniform stays inside the
    noise, as the seed 2 tail result hints, I would drop it and keep plain 5-bit, which is simpler.

    </details>

## Bugs to find

Snippets 1–4 are adapted from this repo's real code with **one bug planted for practice**; the real code in
`scripts/` does not have them. Snippet 5 is a **real gap, documented in README**.

### Bug 1: the payload size

```python
def payload_bytes(net, layout):
    size = 0
    for key, w in net.named_parameters():
        bits = layout[key]
        size += (bits * w.numel() + 7) // 8      # codes, rounded up to whole bytes
    return size
```

*Hint:* what else must be stored to decode a quantised row?

<details><summary>Answer</summary>

It forgets the per-row scales (4 bytes per row for every quantised matrix) and the layout header. Low-bit layouts
look smaller than they really are, which flatters exactly the method under test. The real code adds
`4 * w.shape[0]` for quantised matrices and packs the header into the artifact before measuring.

</details>

### Bug 2: the shuffle control

```python
def shuffled(best, sizes, seed):
    rng = random.Random(seed)
    keys = list(best)
    vals = [best[k] for k in keys]
    rng.shuffle(vals)
    return dict(zip(keys, vals))
```

*Hint:* the control must store exactly the same number of bytes as the mixed layout.

<details><summary>Answer</summary>

It shuffles bit widths across *all* matrices. A 6-bit width can move from a small matrix to a large one, so the
total size changes and the control is no longer at equal size. The real code shuffles only within groups of
matrices with the same number of elements, which keeps the bit histogram and the total bytes identical.

</details>

### Bug 3: counting text bytes

```python
# base[t]: bytes of token t without its leading space
# space[t]: token t starts with a word-initial space
# boundary[t]: token t is a control / special token
for t in range(0, n, MICRO * SEQ):
    block = tokens[t:min(t + MICRO * SEQ, n) + 1]
    loss += objective(net, block, "sum").double()
    count += (base[block[1:]] + (space[block[1:]] & ~boundary[block[1:]])).sum()
bpb = float(loss) / (int(count) * math.log(2))
```

*Hint:* whether a leading space is a real byte depends on the token *before* the target.

<details><summary>Answer</summary>

The space after a special token is not a real byte, so the check must look at the previous token:
`~boundary[block[:-1]]`. Here it looks at the target itself (off by one), so the byte count, the denominator of
bits per byte, is slightly wrong for every score.

</details>

### Bug 4: where calibration text comes from

```python
train, dev, sp = load(args.data)
val = dev.long().cuda()
calibration = val[:SEQ * 128 + 1]           # text to measure each matrix's rounding cost
layouts, costs = plan(net, calibration, tables, original, seed)
for key, layout in layouts.items():
    roundtrip(net, original, layout)
    print(key, score(net, val, tables)["bpb"])
```

*Hint:* which text chooses the layout, and which text judges it?

<details><summary>Answer</summary>

The layout is chosen on the first part of the validation file, and then the same validation file scores it. That is
the test set used for selection, so the mixed layout gets an unfair advantage. The real code calibrates on training
tokens right after the ones used for training: `train[offset:offset + SEQ*128 + 1]`.

</details>

### Exercise 5 (real gap, documented in README): why does this rule return the baseline?

```python
budget = sum(original[k].numel() for k in risk)     # one extra bit per weight on average
chosen = []
for key in sorted(risk, key=lambda k: -risk[k] / original[k].numel()):
    size = original[key].numel()
    if size <= budget and risk[key] > 0:
        chosen.append(key)
        budget -= size
bits = {k: 4 + int(k in chosen) for k in risk}
```

*Hint:* how many matrices have `risk > 0`, and is the budget ever short?

<details><summary>Answer</summary>

There is no code bug: the rule does what it says. But the budget is big enough to give *every* matrix a fifth bit,
and almost every matrix has a positive risk, so the answer is "5 bits everywhere", the baseline. Matrices with zero
or negative measured risk stay at 4 bits and make it slightly worse. This is why adaptive precision copied plain
5-bit in 64 of 80 WikiText cases and won 0 of 3 FineWeb seeds. The fix was the exact-size 4/5/6-bit allocator.

</details>

## CV bullet points

- Built a weight-quantisation study that counts every stored byte (codes, row scales, header, 32-bit vectors) and
  scores the decoded 11.6M-parameter model on 62,021,632 FineWeb validation tokens: 5-bit weights cost +0.0049 bits
  per byte versus full precision at 6.2x smaller (3 seeds, one shard, not a challenge score).
- Wrote an exact-size dynamic-programming allocator of 4/5/6 bits per matrix that beat uniform 5-bit and a
  shuffled-layout control on all 3 seeds at exactly 7,468,422 bytes; the gain over uniform was small (0.000492 bits
  per byte, 0.029%) and its seed interval includes zero, so I reported it as unproven.
- Reported negative results openly: a greedy "adaptive precision" rule collapsed into plain 5-bit in 64 of 80
  WikiText checkpoints and never beat it (FineWeb +0.00005, interval includes zero), and the calibration model
  over-predicted the mixed-precision gain on all 3 seeds.

## Be ready for these follow-ups

- *"Is this result good?"* The method is careful (exact sizes, a placement control, a byte-exact replay), but the
  effect is 0.029% and not proven with 3 seeds. The most solid finding is the shuffle comparison, whose interval
  excludes zero.
- *"What was your part?"* I worked with an AI assistant on code and runs. A decision I can defend: after adaptive
  precision tied, I fixed the size *exactly* and added the shuffle control before scoring, so the second study could
  not win by spending more bytes or by luck of the bit histogram.
- *"Why only 3 seeds?"* Each seed trains a model on 98,304,000 tokens on a GPU slice; that was the budget. It is
  also why I quote the 1/8 sign-test floor instead of claiming significance.
- *"What did you decide before seeing results?"* The rule "six strict wins (3 seeds × 2 controls) on the full
  validation file", written in `docs/allocation.md` before scoring FineWeb. The tail check was added afterwards and
  is labelled post-hoc.

## Where every number comes from

All files are in `results/`. "mean of 3 seeds" means the mean over the 3 entries of `transfer.json`.

| Number | Meaning | Source |
|---|---|---|
| 98,304,000 | training tokens per seed | `transfer.json -> [*] -> train_tokens` |
| 11.6M | model parameters (11,630,592) | `transfer.json -> [*] -> params` |
| 3 seeds | seeds 0, 1, 2 | `transfer.json -> [*] -> config.seed`; `mixed.json -> rows -> seed` |
| 7,468,422 | bytes for uniform 5-bit, mixed and shuffle | `transfer.json -> [*] -> arms -> uniform5 -> payload`; `mixed.json -> rows -> payload` |
| 46,524,833 | bytes at full precision | `transfer.json -> [*] -> arms -> fp32 -> payload` |
| 6.2x / 6.2 times | 46,524,833 ÷ 7,468,422 = 6.23 | computed from the two payloads above |
| +0.0049 / 0.005 | 5-bit minus full precision, mean of 3 seeds (0.004926) | `transfer.json -> arms -> uniform5/fp32 -> bpb` |
| +0.0196 | 4-bit minus 5-bit, mean of 3 seeds (0.019625) | `transfer.json -> arms -> uniform4/uniform5 -> bpb` |
| 31 levels (−15 to +15) | 5-bit codes | `scripts/byte_lm.py -> decode` (limit = 2^(bits−1) − 1), a design fact |
| +0.00005 [not proven] | adaptive minus 5-bit, mean of 3 seeds (0.0000475, t interval [−0.000075, +0.000170]) | computed from `transfer.json -> arms -> adaptive/uniform5 -> bpb` |
| 0 of 3 | FineWeb seeds where adaptive beat 5-bit | `transfer.json -> arms -> adaptive/uniform5 -> bpb` |
| 27; 2 and 1 left at 4 bits | matrices; seed 0 promoted all 27 | `transfer.json -> [*] -> arms -> adaptive -> layout` (count of 4 vs 5) |
| 64 of 80; 16 | WikiText cases identical to 5-bit; the rest, all worse | `paired.json -> * -> * -> uniform5_copies` (sum 64); `study.json -> adaptive vs uniform5` |
| −0.000492 [−0.0017055, +0.0007217] | mixed minus uniform 5-bit, mean of 3 seeds | `mixed.json -> paired -> uniform5 -> mean, seed_interval` |
| 0.029% | 0.000492 ÷ 1.683 | `mixed.json -> paired -> uniform5 -> mean` ÷ mean of `rows -> bpb -> uniform5` |
| about 1.683 | mean uniform 5-bit score | `mixed.json -> rows -> bpb -> uniform5` (mean 1.68324) |
| −0.00114 (−0.0011445) [−0.0015721, −0.0007170] | mixed minus shuffle, mean of 3 seeds | `mixed.json -> paired -> shuffle -> mean, seed_interval` |
| 3 of 3 (both controls) | wins | `mixed.json -> paired -> uniform5/shuffle -> wins`; `mixed.json -> advance` = true |
| −0.0010275 / −0.0000708 | best and worst seed vs uniform (seeds 1 and 2) | `mixed.json -> rows -> delta -> uniform5` |
| −0.0010157 | predicted change, seed 2 | `mixed.json -> rows[2] -> predicted_delta -> uniform5` |
| over-predicted on 3 of 3 | predicted gain larger than measured | `mixed.json -> rows -> predicted_delta` vs `delta` |
| 3 to 5 / 5 to 7 | four-bit / six-bit matrices out of 27 | `mixed.json -> rows -> mixed` (counts per seed) |
| 1/8 | best one-sided sign-test p with 3 seeds | `mixed.md` (generated from `mixed.json`); equals 0.5^3 |
| 1,629,696 | extra tail tokens per model | `tail.json -> rows -> metrics -> * -> tokens` |
| +0.0000441 | seed 2 tail, mixed minus uniform | `tail.json -> rows[2] -> delta -> uniform5` |
| 3 of 3 (tail vs shuffle) | tail wins vs shuffle | `tail.json -> paired -> shuffle -> wins` |
| 62,021,632 / 151,080,363 | scored tokens / text bytes per score | `mixed.json -> rows -> tokens, bytes_scored` |
| 1.6868773446807799; 7,468,422; five matched | replay of seed 1 mixed | `resume.json -> original/replay -> bpb, payload`; `identical` = true |
| six strict wins | 3 seeds × 2 controls | `mixed.json -> advance`; `docs/allocation.md` |
