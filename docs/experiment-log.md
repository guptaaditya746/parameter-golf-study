# Experiment Log

## Small-model allocation under a five-bit cap

At 4,000 steps for independent width-128 models the following mean test bits per byte were measured after reloading each representation. fp32 1.99180, uniform4 2.10127, uniform5 2.01288, adaptive 2.01288. Adaptive beat five bits in 0 of five seeds. Mean serialized payloads were 458,485 and 458,485 bytes, respectively.

Use the [study instructions](study.md) and run the small grid. The score uses WikiText-2 raw test bytes. The smoke trial of three updates tested inference and volume accounting. It is excluded from all study tables. All states are paired with the original training run and checked against its reference score before inclusion. Four CPU tests cover duplicate splits, causal masking, uniform loss and packing. See the [paired comparison](../results/study.md). The [official task](https://github.com/openai/parameter-golf) counts a complete artifact trained on FineWeb. These small payloads require a separate decoder.
