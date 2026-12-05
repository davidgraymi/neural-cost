---
title: "Where hardware numbers come from"
description: "How neural-cost picks a device's peak FLOP/s and memory bandwidth, and why it errs high."
---

A roofline bound is only a lower bound if the peak it divides by is at least as fast as
the device can really go. A peak set too low puts the bound above measured times. So
`detect_hardware()` prefers published and measured figures, and when it has to
estimate, it errs high.

## Sources

`detect_hardware()` returns a `(HardwareSpec, DetectionResult)` pair. Its numbers come
from these sources:

- **Apple Silicon chip table.** Apple Silicon chips (M1–M4 series) are looked up in a
  table of published peak FP32 throughput and memory bandwidth.
- **On-device measurement.** When `device=` is a framework device object
  (`torch.device("mps")`, `jax.devices()[0]`, or a tensor or array on one), the
  achievable FLOP/s (square matmuls up to 4096²) and memory bandwidth (a 256 MiB
  streaming kernel) are measured on that device through the framework itself.
- **NumPy STREAM triad (CPU specs only).** Measures effective CPU memory bandwidth with
  a STREAM triad kernel (`c = a + scalar * b`), run on every core in cache-sized blocks
  with no temporaries, so it counts only DRAM traffic. It is never used for a GPU spec,
  whose memory it doesn't touch.
- **nvidia-smi.** Probes GPU model, clock rates and bus on systems with NVIDIA GPUs.
- **CPU estimate.** Without an accelerator, or with `device="cpu"`, the peak is
  logical cores × maximum clock × the FP32 FLOP per cycle of the widest SIMD unit the
  CPU reports: 64 for AVX-512, 32 for AVX2+FMA, 16 for AVX, 8 for SSE2, 32 for SVE and
  16 for NEON (two vector FMA pipes per core), or 2 for scalar FMA. Flags and the
  model name come from `/proc/cpuinfo` on Linux and `sysctl machdep.cpu` on Intel
  macOS. This is a datasheet-style upper bound, so roofline bounds built on it hold.

## How measured and published numbers combine

The spec keeps the published (or, for CPUs, estimated) peak and bandwidth, and raises
either one to the measurement when the device beats it: a roofline peak must not sit
below a rate the device achieves. `info.source` says which source each number came
from (`table`, `estimate`, `NumPy STREAM triad` or `measured on device`) and lists the
measured values next to them. Measured values that fall short of the table are
reported but don't lower the spec.

## Apple Silicon

On Apple Silicon the CPU peak is the higher of the NEON performance- and
efficiency-core peak and the per-cluster AMX/SME matrix units that Accelerate
(PyTorch's CPU BLAS) drives. The CPU is bounded by the chip's unified memory
bandwidth; the NumPy triad reaches only about half of it.

Variants are told apart by GPU core count (from `system_profiler`). The FP32 peak
scales with cores, and binned chips get their narrower memory bus: M3 Max 30-core
300 GB/s against 40-core 400 GB/s, and M4 Max 32-core 410 GB/s against 40-core
546 GB/s.

## Device type

Every detected `HardwareSpec` records a `device_type` (`"cpu"` or `"gpu"`). When an
adapter benchmark records the device it ran on, `analyze_gap` compares the two and
adds a **Device mismatch** finding if they disagree, because a CPU run scored against
a GPU peak (or the reverse) gives a meaningless efficiency.
