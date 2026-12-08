---
title: "How suggestions are estimated"
description: "The rules behind report.suggestions: what each one looks for, how it estimates the payoff, and how suggestions are ranked."
---

A finding such as "memory-bound" says what the report shows, not what to change.
`report.suggestions` turns the same numbers into specific changes, each with an
estimated time after the change, ranked by the time it would save. `render()` lists
them under `suggestions`, and the Jupyter display under **Suggestions**.

```python
import dataclasses

import neural_cost as nc

ops = [
    nc.Operation("fc1", "linear", ((8, 1024), (1024, 4096)), (8, 4096)),
    nc.Operation("fc2", "linear", ((8, 4096), (4096, 1024)), (8, 1024)),
]
hardware = nc.HardwareSpec("example GPU", peak_flops=100e12, memory_bandwidth=1e12)
measurement = nc.Measurement(1e-4, (1e-4,) * 10)
report = nc.analyze_gap(nc.estimate_operations(ops), measurement, hardware, operations=ops)
report = dataclasses.replace(report, input_shapes=((8, 1024),))  # nc.profile sets this

for suggestion in report.suggestions:
    print(f"{suggestion.rule}: saves {suggestion.saved_seconds * 1e6:.1f} µs")
    print(f"  {suggestion.message}")
```

Each `Suggestion` has the `rule` that made it, a `message`, the `baseline_seconds` the
estimate starts from, the `estimated_seconds` after the change, and the `operations` it
is about. `saving` is the fraction of the baseline saved and `saved_seconds` the
difference.

## Suggestions are hypotheses

Every estimate comes from the same roofline model as the bound: datasheet peaks,
compulsory traffic, and the operations the adapter captured. A suggestion says what
the model predicts if its premise holds, for example that two operations run as separate
kernels today. Check the premise (a profiler trace, `attribute_gap`) and measure
again after the change. When coverage is low, the suggestions describe only the modeled
part of the workload, as the bound does.

## The rules

Suggestions need the per-operation analysis (`analyze_gap(..., operations=ops)`, which
`nc.profile` always passes) and the hardware. Without them the list is empty.

### Fusion

A producer followed by elementwise, normalization or pooling operations that consume its
output can run as one kernel, which keeps the intermediates on chip. This is the chain
model behind the report's fused bound. For each chain, the rule removes that chain's
intermediate traffic (each intermediate written once and read once) from the memory
bound:

    estimated = max(compute bound, memory bound − eliminated bytes / bandwidth)

The message names the chain, its share of all bytes moved, and the bytes fusion would
keep on chip. The rule stays silent when the bound already assumes fusion (a
`FusedCostEstimate` was analyzed), and reports at most the three chains that save most.

### Dispatch

Every kernel launch costs host time, about 5 µs by default (`suggest(report,
launch_seconds=...)` changes it). With `N` kernels (operations, counting `repeat`),
launches explain `N × launch cost` of the measured time. The rule fires when that is at
least 25% of the measured time, and estimates that collapsing them into one launch
saves `(N − 1) × launch cost`, never going below the roofline bound:

    estimated = max(bound, measured − (N − 1) × launch cost)

When `N × launch cost` exceeds the measured time, the step can't be paying a launch per
operation (it is already compiled or captured), so the rule stays silent. Its baseline
is the measured time, not the bound.

### Precision

In a memory-bound workload, operations with 4-byte (fp32) tensors move twice the bytes
bf16 or fp16 would. If those operations move a fraction `f` of the bytes:

    estimated = max(compute bound, memory bound × (1 − f / 2))

The compute bound is left unchanged, which is conservative on hardware with faster
16-bit math. The message says how much of the fp32 traffic is weights. Check accuracy
before switching.

### Batch size

Weights are read once per call, while FLOPs and activation traffic grow with the batch.
With weight bytes `W`, other bytes `A` and FLOPs `F`, a batch `k` times larger has
arithmetic intensity `kF / (W + kA)`. It reaches the ridge point `R` (peak FLOP/s /
bandwidth) at

    k = R·W / (F − R·A)

when `F > R·A`; otherwise activations dominate and a larger batch never crosses the
ridge. At the ridge, compute and memory time are equal, so the bound per original batch
becomes `F / peak FLOP/s`. Weights are the declared `parameter_bytes` of each operation,
or the weight operand of `linear` and `conv` operations. When the report knows the input
shapes, the message gives the batch size to try (the first dimension of the first
input); otherwise it gives the factor. The rule stays silent for factors above 256. A
larger batch raises throughput at the cost of latency per call.

## Ranking and thresholds

Suggestions are ranked by `saved_seconds`, so a dispatch saving measured in milliseconds
ranks above a fusion saving measured in nanoseconds, even when the fusion saving is a
larger fraction of its (tiny) bound. A suggestion is kept only when it saves at least 5%
of its baseline and at least 1% of the measured time: when a workload runs far from its
bound, lowering the bound changes little.
