---
title: "Your first gap analysis"
description: "Profile a small PyTorch model in one call and read how far it is from the hardware limit."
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

## 2. Profile the model

Create `first_gap.py`:

```python
import torch
import neural_cost as nc

model = torch.nn.Sequential(
    torch.nn.Linear(1024, 4096), torch.nn.ReLU(), torch.nn.Linear(4096, 1024)
)
x = torch.randn(64, 1024)  # batch size 64

report = nc.profile(model, x, repeats=40)
print(report)
```

Run it with `python first_gap.py`. It takes a few seconds:

```text
Neural cost gap analysis
  coverage: 66.7% of 3 modules modeled (unmodeled: ReLU x1)
  WARNING: Low coverage: only 66.7% of the traced modules were modeled; the roofline bound and efficiency describe part of the workload, not all of it. Unmodeled: ReLU x1 (33%). Add the missing work as portable Operation entries, or open an issue to model them; supported kinds: https://davidmgray.com/neural-cost/docs/reference/operations/
  hardware: Apple M1 (CPU) (1.90 TFLOP/s, 68.2 GB/s)
  bound: 0.565 ms (compute 0.565 ms, memory 0.530 ms)
  observed: 2.900 ms (median of 40 runs on cpu, spread 3.9%)
  roofline efficiency: 19.5% (compute-bound)
  achieved: 370.243 GFLOP/s, 12.481 GB/s
  top 2 of 2 operations by share of lower bound:
     #  operation  kind               FLOPs      bytes   FLOP/B       bound   share  regime
     1  0          linear       536.9 MFLOP    18.1 MB    29.65    0.282 ms   50.0%  compute
     2  2          linear       536.9 MFLOP    18.1 MB    29.67    0.282 ms   50.0%  compute
  next: Top bottleneck layer: '0' (linear) accounts for 50.0% of theoretical execution time (compute-bound).
  next: Compute-bound: consider faster kernels, tensor cores, or greater parallelism.
  next: Large roofline gap: inspect launch overhead, synchronization, shape padding, and data movement.
```

`nc.profile` saw a PyTorch module, so it used the PyTorch adapter. It traced the
model's operations, ran it 10 times to warm up and 40 times to time it, and
looked up the hardware of the device the model ran on, here the CPU.

## 3. Read the report

Read it from the top:

- **coverage** limits what the rest means. The adapter recorded both linear
  layers but not the `ReLU`, so the bound leaves out the `ReLU`.
- **hardware** is the device the report is scored against. It must be the
  device the model ran on.
- **bound** is the fastest the counted work could run on this hardware.
- **observed** is your median runtime. The spread says how much the runs
  varied; above 10% the report adds a noisy-timing warning, and you should
  rerun before you compare numbers.
- **roofline efficiency** is the bound divided by the observed time.
- The table shows how the bound splits between operations.
- **next** lists things to check.

## 4. Look at the pieces

The report keeps what it was computed from. Add these lines to the file and
run it again:

```python
for op in report.operations:
    print(op.name, op.kind, op.inputs, op.output)

m = report.measurement
print(f"{m.median_seconds * 1e3:.3f} ms median of {len(m.samples_seconds)} runs "
      f"on {m.device}, spread {m.relative_spread:.1%}")
```

```text
0 linear ((64, 1024), (1024, 4096)) (64, 4096)
2 linear ((64, 4096), (4096, 1024)) (64, 1024)
2.900 ms median of 40 runs on cpu, spread 3.9%
```

The operations come from the shapes alone, so you get the same ones on any
machine. The timing is yours.

When you quote a result like this one, state the device, batch size, number of
timed runs, timing spread and coverage. The report has all five.

## 5. Show it in a notebook

In Jupyter or Colab, end a cell with the report instead of printing it:

```python
report
```

The notebook shows the same report as tables: a coverage badge, amber below 90%,
warnings about coverage, noisy timing or a device mismatch highlighted, the
operations with their share of the bound, and a roofline chart with your
measurement on it. Outside a notebook, `print(report)` keeps showing the text.

## Where to go next

- [Estimate an LLM's decode speed](llm-decode-roofline.md) from its config, with no GPU.
- [Find where the time goes](where-time-goes.md) in a model like this one, step by step.
- [Profile from the command line](../how-to/profile-from-cli.md) with `neural-cost profile script.py:build`.
- [Attribute the gap](../how-to/attribution.md) lists every component of the breakdown.
- [Detect or measure hardware](../how-to/hardware.md) for a GPU.
- [Concepts](../explanation/concepts.md) explains why the bound is a lower bound.
