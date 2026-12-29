# Parameter Golf Study · learning notes

## Research question

How much language modelling quality fits in a fixed byte and time budget?

The original challenge targets a 16 MB artifact and under ten minutes on eight H100s. FineWeb validation uses bits per byte. The demo converts summed natural-log loss to bits per original byte and accounts for code and model bytes.

## Follow one example

Read [the implementation](src/parameter_golf_study/baseline.py) alongside the [demo output](results/demo.json). The [tests](tests/test_baseline.py) exercise a known result and an invalid input.

```mermaid
flowchart LR
    A["Loss and byte counts"] --> B["Bits per byte"] --> C["Size and quality"]
```

## What could make the result misleading?

A smaller checkpoint can require extra decoding code. Count all bytes required by the reference protocol.

## Reproduction

Reproduce a small training run first. Compare candidates with identical hardware, data order and training time. Re-evaluate the reloaded artifact and check the upstream limits before reporting.
