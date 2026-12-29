# First reproducible run

[Project page](https://github.com/openai/parameter-golf) · [Technical reference](https://github.com/openai/parameter-golf)

## 1. Prepare inputs

Pin the reference commit, tokenizer and validation shards. Verify the byte count against the reference evaluator. Record compressed weights, decoder code and every required artifact.

## 2. Establish the reference

Reproduce a small training run first. Compare candidates with identical hardware, data order and training time. Re-evaluate the reloaded artifact and check the upstream limits before reporting.

## 3. Test one change

Measure loss changes from quantising one layer at a time on calibration text. Allocate bits under a total serialized size cap and compare with uniform precision. Require lower held-out bits per byte after decoding with all metadata counted. Freeze the split and decision rule before inspecting final scores.

## 4. Report

Record the commit, upstream versions, seeds, hardware, runtime, paired measurements and failure cases in [results](../results/README.md). Link each completed experiment from the [ideas log](ideas-log.md).
