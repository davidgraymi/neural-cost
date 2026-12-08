---
title: "Find where the time goes"
description: "Split a PyTorch model's runtime into causes, change the batch size, and see which cause moves."
---

In this tutorial you take a small PyTorch model that runs well below its roofline
bound, and split its runtime into causes: the unavoidable work, launch overhead, slow
kernels, and time spent between kernels. Then you change the batch size and see which
causes shrink. It takes about ten minutes.

You need Python 3.11 or newer. It helps to have done
[Your first gap analysis](getting-started.md) first. The sample output comes from an
Apple M1 CPU with PyTorch 2.15, so your numbers will differ; the reasoning is the same.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/davidgraymi/neural-cost/blob/main/examples/notebooks/where-time-goes.ipynb)

## 1. Install

```bash
pip install "neural-cost[torch]"
```

## 2. Measure the gap

Build a two-layer model, run it at batch size 4, and compare it with its roofline
bound:

```python
import torch
from neural_cost import analyze_gap, detect_hardware, estimate_operations
from neural_cost.adapters import TorchAdapter

model = torch.nn.Sequential(
    torch.nn.Linear(512, 2048), torch.nn.GELU(), torch.nn.Linear(2048, 512)
)
x = torch.randn(4, 512)  # batch size 4

adapter = TorchAdapter(use_profiler=False)
hardware, _ = detect_hardware(device="cpu")
ops = adapter.operations(model, (x,))
measurement = adapter.benchmark(model, x, warmup=10, repeats=40)
gap = analyze_gap(estimate_operations(ops), measurement, hardware, coverage=adapter.coverage)
print(gap.render())
```

```text
Neural cost gap analysis
  coverage: 66.7% of 3 modules modeled (unmodeled: GELU x1)
  WARNING: Low coverage: only 66.7% of the traced modules were modeled; the roofline bound and efficiency describe part of the workload, not all of it. Unmodeled: GELU x1 (33%). Add the missing work as portable Operation entries, or open an issue to model them; supported kinds: https://davidmgray.com/neural-cost/docs/reference/operations/
  bound: 0.124 ms (compute 0.009 ms, memory 0.124 ms)
  observed: 0.353 ms
  roofline efficiency: 35.2% (memory-bound)
  achieved: 47.466 GFLOP/s, 23.994 GB/s
  next: Memory-bound: consider fusion, reduced precision, or fewer materialized tensors.
  next: Large roofline gap: inspect launch overhead, synchronization, shape padding, and data movement.
```

The model runs at about a third of its bound. Note the coverage line: the bound counts
the two linear layers but not the `GELU`, so the GELU's time is part of the gap. The
report says the gap is large, but not why.

## 3. Calibrate the device

To explain the gap, neural-cost needs to know what this device really achieves, not
just its datasheet. `calibrate` measures it: matmuls and copies over a range of sizes,
and the cost of launching a kernel. It takes a few seconds:

```python
calibration = adapter.calibrate("cpu")
hardware, _ = detect_hardware(device="cpu", measured=calibration)
print(f"{hardware.device_name}: {hardware.peak_flops / 1e12:.2f} TFLOP/s, "
      f"{hardware.memory_bandwidth / 1e9:.1f} GB/s")
print(f"matmul: {calibration.achievable_flops / 1e9:.0f} GFLOP/s, "
      f"copy: {calibration.achievable_bandwidth / 1e9:.1f} GB/s, "
      f"dispatch: {calibration.dispatch_seconds * 1e6:.1f} µs per kernel")
```

```text
Apple M1 (CPU): 5.68 TFLOP/s, 68.2 GB/s
matmul: 5682 GFLOP/s, copy: 59.2 GB/s, dispatch: 1.3 µs per kernel
```

Passing the calibration to `detect_hardware` raises the spec to any rate the device
beat; a roofline peak must never sit below what the device achieves. On this Mac the
measured matmul rate is well above the CPU's estimated peak, so the spec moves up.

## 4. Attribute the gap

Now split the measured time into causes. `trace_kernels` lists every kernel PyTorch
launches, including the GELU the adapter didn't model, and `replay` times each layer
on its own:

```python
from neural_cost import attribute_gap

kernels = adapter.trace_kernels(model, (x,))
attribution = attribute_gap(
    ops, measurement, hardware, calibration,
    kernel_count=len(kernels),
    extra_kernels=[(k.bytes, k.python_dispatch) for k in kernels if not k.heavy],
    isolated_seconds=adapter.replay(ops, "cpu"),
    assume_fusion=False,
)
print(attribution.render())
```

```text
Gap attribution — measured 0.353 ms, 3 kernels, calibration: torch microbenchmarks (cpu, float32)
  roofline_floor       0.1243 ms   35.2% ███████████·····················
  unfused_traffic      0.0000 ms    0.0% ································
  serialization        0.0000 ms    0.0% ································
  peak_derate          0.0000 ms    0.0% ································
  dispatch             0.0040 ms    1.1% ································
  kernel_inefficiency     0.0885 ms   25.0% ████████························
  timing_jitter        0.0029 ms    0.8% ································
  residual             0.1337 ms   37.8% ████████████····················
  explained by model: 62.2%
  next: residual (38%, ≤1.61x if removed): Look between kernels: allocator churn, host-side Python, layout conversions; capture with CUDA graphs or compile to remove glue.
  next: kernel_inefficiency (25%, ≤1.33x if removed): Pad or reshape to library-friendly sizes (multiples of 8/64), switch layouts (channels_last), try another backend (oneDNN, cuDNN autotune, Triton), or fuse.
```

The components add up to the measured 0.353 ms. Read them from the top:

- **roofline_floor** (35%) is the bound from step 2: work no implementation can avoid.
- **dispatch** (1%) is the cost of launching three kernels. It's small here.
- **kernel_inefficiency** (25%) is how much slower each linear layer runs, timed on
  its own, than the calibration says the device can go at that size. The kernels
  themselves leave speed unused.
- **residual** (38%) is the time the model can't place in any kernel it counts: the
  unmodeled GELU, and Python and framework work between kernels.

Every row is described in [Attribute the gap](../how-to/attribution.md). In a
notebook, end a cell with `attribution` to see the same breakdown as a table with
bars:

```python
attribution
```

## 5. Change the batch size

A larger batch gives each kernel more work for the same launch and framework
overhead. Put steps 2 and 4 in a function, and run it at batch 256:

```python
def explain(batch):
    x = torch.randn(batch, 512)
    ops = adapter.operations(model, (x,))
    measurement = adapter.benchmark(model, x, warmup=10, repeats=40)
    kernels = adapter.trace_kernels(model, (x,))
    attribution = attribute_gap(
        ops, measurement, hardware, calibration,
        kernel_count=len(kernels),
        extra_kernels=[(k.bytes, k.python_dispatch) for k in kernels if not k.heavy],
        isolated_seconds=adapter.replay(ops, "cpu"),
        assume_fusion=False,
    )
    per_sample_us = measurement.median_seconds / batch * 1e6
    print(f"batch {batch}: {per_sample_us:.1f} µs per sample, "
          f"spread {measurement.relative_spread:.1%}")
    print(attribution.render())


explain(256)
```

```text
batch 256: 5.9 µs per sample, spread 0.3%
Gap attribution — measured 1.519 ms, 3 kernels, calibration: torch microbenchmarks (cpu, float32)
  roofline_floor       0.1999 ms   13.2% ████····························
  unfused_traffic      0.0000 ms    0.0% ································
  serialization        0.0000 ms    0.0% ································
  peak_derate          0.7269 ms   47.9% ███████████████·················
  dispatch             0.0040 ms    0.3% ································
  kernel_inefficiency     0.2371 ms   15.6% █████···························
  timing_jitter        0.0091 ms    0.6% ································
  residual             0.3419 ms   22.5% ███████·························
  explained by model: 77.5%
  next: peak_derate (48%, ≤1.92x if removed): Largely a hardware property; use tuned libraries (cuBLAS/oneDNN/Accelerate) and aligned shapes to approach achievable peak.
  next: residual (23%, ≤1.29x if removed): Look between kernels: allocator churn, host-side Python, layout conversions; capture with CUDA graphs or compile to remove glue.
  next: kernel_inefficiency (16%, ≤1.18x if removed): Pad or reshape to library-friendly sizes (multiples of 8/64), switch layouts (channels_last), try another backend (oneDNN, cuDNN autotune, Triton), or fuse.
```

Each sample now costs 5.9 µs instead of 88 µs (0.353 ms ÷ 4), about 15 times less.
The breakdown shows why:

- **residual** fell from 38% to 23% of the time: the overhead between kernels grew
  far less than the work did.
- **peak_derate** (48%) is now the largest cause. The step became compute-bound, and
  matmuls of this size reach only about half of the rate the device achieves on large
  ones. That's a property of the hardware and its math library, so the advice is
  larger or better-aligned shapes, not code changes.
- **explained by model** rose from 62% to 78%: more of the time is in work the model
  understands.

## What you learned

- `analyze_gap` says how big the gap is; `attribute_gap` says what it's made of.
- Calibrating the device first means the bound and the breakdown use rates the device
  really achieves.
- Changing one thing and attributing again shows which cause moved, so you know
  whether a change helped for the reason you expected.

When you report a result like this, state the device, batch size, number of timed
runs, timing spread and coverage. To learn how the measurements behind these numbers
are taken, read [How runtime and memory are measured](../explanation/measurement.md).
