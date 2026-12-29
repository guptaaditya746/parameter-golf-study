# One-shard precision transfer

The small byte study returned ties at its largest budget. This follow-up tests the same allocation heuristic with a larger vocabulary, deeper network and different tokenizer. The comparison and evaluation set were chosen after inspecting the small models.

## Inputs and split

Use the [Parameter Golf reference](https://github.com/openai/parameter-golf) SP1024 files pinned in results/inputs.json. Run sequentially with Python 3.11, Torch 2.4.0+cu124, SentencePiece 0.2.1, PyArrow 23.0.1 and NumPy 1.26.4.

```bash
python scripts/test_fineweb.py
python scripts/stage_fineweb.py "$DATA"
python scripts/fineweb.py "$DATA" "$SCRATCH" --steps 3 --seeds 123 --pilot
python scripts/fineweb.py "$DATA" "$SCRATCH" --steps 3000 --seeds 0 1 2
```

The smoke state uses a small validation prefix and is excluded. Read one 100M-token shard in order. Optimize on 98,304,000 targets. Calibrate on the next 65,536, with one boundary context token. Reserve the entire supplied validation shard for evaluation. Verify file hashes, headers, vocabulary bounds and distinct initial contexts. The checks cannot rule out duplicated passages in the upstream corpus.

## Design

Train a six-layer pre-norm causal Transformer with width 384, six heads, learned positions and separate input and output weights. Each AdamW update averages four 16 × 512 microbatches. BF16 autocast covers the forward pass. Use peak learning rate 0.0008, 100 warmup steps and a linear final quarter cooldown. The optimizer and model checkpoint every 200 updates. No dropout or random sampling occurs after initialization. Rerunning the same configuration continues from the latest completed state and skips finished arms.

Rank each matrix by the increase in calibration bits per byte when rounding it alone to four bits, divided by its size. Promote whole matrices with positive estimated penalties under a five-bit budget. The main contrast is adaptive minus uniform five bits. Uniform four bits and original weights provide anchors. Count the layout, per-row scales, codes and FP32 vectors. Compare decoded models on consecutive 512-token windows. Each next-token loss contributes once to the total. Count UTF-8 bytes with special-token boundaries, byte fallback and SentencePiece word-initial spaces as in the upstream evaluator. Divide summed natural-log loss by total target bytes and ln(2).

Single-slice studies measure parameter payload. A full contest artifact would also require decoder and training code. Hardware, training time and token budget differ from reference conditions. Record all seeds including decode, memory or numerical failures.
