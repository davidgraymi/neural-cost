---
title: "Concepts"
description: "How neural-cost models a workload: portable operations, static profiles, measurement and gap analysis."
---

1. **Model or function** plus example inputs goes into an **adapter** (PyTorch, JAX, TensorFlow, or a custom `FrameworkAdapter`).
2. The adapter emits portable **`Operation` records**: `linear`, `conv2d`, `embedding`, `attention`, RNN/LSTM, `layernorm`, pooling and more.
3. The **static profile** turns operations into FLOPs, tensor traffic, parameter bytes and activation bounds.
4. The **dynamic tracer** measures runtime, allocator telemetry and (for PyTorch) profiler events.
5. **Hardware detection** (chip table, STREAM triad, `nvidia-smi`, CPU fallback) produces a `HardwareSpec` with peak FLOP/s and bandwidth.
6. **Gap analysis** combines all three into roofline efficiency, memory overhead, findings and
   [suggestions](suggestions.md): specific changes ranked by their estimated payoff.

The [operations reference](../reference/operations.md) lists every operation kind and the layers each adapter captures.

## Why the bound is a lower bound

A workload has to do its arithmetic and move its data. `analyze_gap` times each at
the hardware's peak rate (FLOPs ÷ peak FLOP/s, and bytes ÷ bandwidth) and takes the
larger of the two. This assumes that compute and memory transfers overlap perfectly
and that nothing else costs time: no kernel launches, synchronization or framework
overhead. Real runs pay those, so they are normally slower.

The bound is only as good as its inputs. Unmodeled operations make it describe part
of the workload, which is what coverage reports. A peak set below what the device
achieves can put the bound above a measured time. The byte count is of unfused
tensor traffic, so a compiler that fuses operations, or data that stays in cache,
can move less than that. The report shows a fused bound and cache residency
alongside it when they apply.

A bound that holds is not necessarily tight. [Validation](validation.md) shows how
far real workloads run from it, and [gap attribution](../how-to/attribution.md) splits the
difference into causes.

## Current scope

The package profiles concrete-shape dense, matrix-multiply, convolution,
embedding lookup, multi-head attention, and common elementwise inference graphs,
alongside `softmax`, `layernorm`, `batchnorm`, and `pooling`.  Recurrent layers
(RNN, GRU, LSTM) are modelled as one input→hidden GEMM over all timesteps plus
T sequential hidden→hidden GEMMs.  The published validation covers single-device
eager PyTorch (CPU, MPS), jitted JAX (CPU, MPS) and graph-mode TensorFlow (CPU)
on one Apple M3; CUDA results come from
running `python benchmarks/run.py --suites validation` on such a machine, and the analytical
LLM-serving and distributed models (MoE, paged attention, continuous batching,
3D parallelism) are not yet validated against measured systems.  Static training storage includes gradients
and optimizer state but does not yet trace a full backward graph.  Activation
checkpointing, distributed communication, dynamic shapes, fusion details,
complete graph coverage, and non-PyTorch kernel-level traces remain deliberate
next increments rather than silently approximated.
