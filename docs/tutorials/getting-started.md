---
title: "Your first gap analysis"
description: "Trace a small PyTorch model, measure it, and read how far it is from the hardware limit."
---

In this tutorial you profile a two-layer PyTorch model on your CPU. At the end
you have a report that says how far its runtime is from the hardware limit.
It takes a few minutes.

You need Python 3.11 or newer. The sample output comes from an Apple M1 CPU with
PyTorch 2.15, so your times and hardware figures will differ.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/davidgraymi/neural-cost/blob/main/examples/notebooks/getting-started.ipynb)

## 1. Install

```bash
pip install "neural-cost[torch]"
```

## 2. Trace the model

Create `first_gap.py`:

```python
import torch
from neural_cost import analyze_gap, detect_hardware, estimate_operations
from neural_cost.adapters import TorchAdapter

model = torch.nn.Sequential(
    torch.nn.Linear(1024, 4096), torch.nn.ReLU(), torch.nn.Linear(4096, 1024)
)
x = torch.randn(64, 1024)  # batch size 64

adapter = TorchAdapter(use_profiler=False)
ops = adapter.operations(model, (x,))
for op in ops:
    print(op.name, op.kind, op.inputs, op.output)
print(adapter.coverage.summary())
```

Run it with `python first_gap.py`:

```text
0 linear ((64, 1024), (1024, 4096)) (64, 4096)
2 linear ((64, 4096), (4096, 1024)) (64, 1024)
coverage: 66.7% of 3 modules modeled (unmodeled: ReLU x1)
```

The adapter recorded both linear layers but not the `ReLU`. The coverage line
tells you that, so you know what the later numbers describe.

## 3. Count the work

Add these lines to the file and run it again:

```python
estimate = estimate_operations(ops)
print(f"{estimate.flops:,} FLOPs, {estimate.total_bytes:,} bytes, "
      f"{estimate.arithmetic_intensity:.2f} FLOP/byte")
```

```text
1,073,741,824 FLOPs, 36,196,352 bytes, 29.66 FLOP/byte
```

These numbers come from the shapes alone, so you get the same ones on any machine.

## 4. Describe the hardware and measure

```python
hardware, info = detect_hardware(device="cpu")
print(f"{hardware.device_name}: {hardware.peak_flops / 1e12:.2f} TFLOP/s, "
      f"{hardware.memory_bandwidth / 1e9:.1f} GB/s")

measurement = adapter.benchmark(model, x, warmup=10, repeats=40)
print(f"{measurement.median_seconds * 1e3:.3f} ms median of "
      f"{len(measurement.samples_seconds)} runs, spread {measurement.relative_spread:.1%}")
```

```text
Apple M1 (CPU): 1.90 TFLOP/s, 68.2 GB/s
2.906 ms median of 40 runs, spread 10.0%
```

## 5. Read the gap

```python
report = analyze_gap(estimate, measurement, hardware, coverage=adapter.coverage)
print(report.render())
```

```text
Neural cost gap analysis
  coverage: 66.7% of 3 modules modeled (unmodeled: ReLU x1)
  WARNING: Low coverage: only 66.7% of the traced modules were modeled; the roofline bound and efficiency describe part of the workload, not all of it.
  bound: 0.565 ms (compute 0.565 ms, memory 0.530 ms)
  observed: 2.906 ms
  roofline efficiency: 19.4% (compute-bound)
  achieved: 369.467 GFLOP/s, 12.455 GB/s
  next: Noisy timing: the middle half of 40 samples spans 10% of the median (fastest 2.756 ms, median 2.906 ms). Increase warmup and repeats, close other work on the device, or fix GPU clocks before comparing.
  next: Compute-bound: consider faster kernels, tensor cores, or greater parallelism.
  next: Large roofline gap: inspect launch overhead, synchronization, shape padding, and data movement.
```

Read it from the top:

- **coverage** limits what the rest means. Here the bound leaves out the `ReLU`.
- **bound** is the fastest the counted work could run on this hardware.
- **observed** is your median runtime.
- **roofline efficiency** is the bound divided by the observed time.
- **next** lists things to check. A noisy timing warning means you should rerun
  before you compare numbers.

When you quote a result like this one, state the device, batch size, number of
timed runs, timing spread and coverage.

## Where to go next

- [Estimate an LLM's decode speed](llm-decode-roofline.md) from its config, with no GPU.
- [Find where the time goes](where-time-goes.md) in a model like this one.
- [Attribute the gap](../how-to/attribution.md) lists every component of the breakdown.
- [Detect or measure hardware](../how-to/hardware.md) for a GPU.
- [Concepts](../explanation/concepts.md) explains why the bound is a lower bound.
