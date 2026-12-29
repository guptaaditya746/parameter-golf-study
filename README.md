# Parameter Golf Study

[Research guide](research/README.md) · [Paper draft](research/manuscript.md) · [Remote runs](research/REMOTE.md)

**How much language modelling quality fits in a fixed byte and time budget?**

The original challenge targets a 16 MB artifact and under ten minutes on eight H100s. FineWeb validation uses bits per byte. The demo converts summed natural-log loss to bits per original byte and accounts for code and model bytes.

**Status** · CPU demonstration with synthetic inputs. Official evaluation pending.

## Quick start

Use Python 3.11 or newer from the repository root. The demo and tests use the standard library.

```bash
python scripts/demo.py
python -m unittest discover -s tests -v
```

The demo prints JSON. The [saved example](results/demo.json) is reproducible without a GPU or a dataset download.

## First experiment

Pin the reference commit, tokenizer and validation shards. Verify the byte count against the reference evaluator. Record compressed weights, decoder code and every required artifact.

[Run plan](docs/PLAN.md) · [Ideas log](docs/ideas-log.md) · [Learning notes](NOTES.md) · [Results](results/README.md)

[Project page](https://github.com/openai/parameter-golf) · [Technical reference](https://github.com/openai/parameter-golf)

## Small-model allocation under a five-bit cap

At 4,000 steps for independent width-128 models the following mean test bits per byte were measured after reloading each representation. fp32 1.99180, uniform4 2.10127, uniform5 2.01288, adaptive 2.01288. Adaptive beat five bits in 0 of five seeds. Mean serialized payloads were 458,485 and 458,485 bytes, respectively. [Measurements](results/study.json) · [Run instructions](docs/experiment-log.md) · [Cluster guide](docs/slurm-guide.md)

## Width replication

Across 80 matched checkpoints, adaptive allocation reproduced the uniform five-bit result and size 64 times. The 16 mean differences ranged from +0.000000 to +0.000818 bits per byte. Ties cannot support a strict improvement. Single-matrix penalties often favor promoting every matrix when the budget allows it.

## FineWeb seed reports

[Scores and sizes](results/transfer.md) · [Single-shard training](docs/transfer.md) · [Exact payload allocation](docs/allocation.md). These scores cover the available completed seeds on one MIG device. The protocol targets three.

## One-shard transfer to FineWeb

Each of three seeds trained on 98.304 million FineWeb targets. Decoded losses averaged 1.67831 bits per byte at full precision, 1.70287 at four bits, 1.68324 at five and 1.68329 under the adaptive policy. The paired change versus uniform five bits was +0.000048 with a 95% seed interval of [-0.000075, +0.000170]. Adaptive won 0 pairs. Each arm used 62,021,632 validation targets with 151,080,363 decoded target bytes. [Measurements](results/transfer.json) · [Run instructions](docs/experiment-log.md) · [Cluster guide](docs/slurm-guide.md)
