---
title: "Detect or measure hardware"
description: "Detect or measure peak FLOP/s and memory bandwidth for the device a workload runs on."
section: "How-to guides"
order: 3
---

Auto-detection via `detect_hardware()` returns a `(HardwareSpec, DetectionResult)` tuple
to determine hardware peak compute and memory bandwidth:

- **Apple Silicon lookup from chip table**: Identifies Apple Silicon chips (M1–M4 series) and looks up published peak FP32 throughput and memory bandwidth.
- **On-device measurement**: When `device=` is a framework device object (`torch.device("mps")`, `jax.devices()[0]`, or a tensor/array on one), the achievable FLOP/s (square matmuls up to 4096²) and memory bandwidth (a 256 MiB streaming kernel) are measured on that device through the framework itself. See [below](#measured-and-estimated-numbers).
- **NumPy STREAM-triad bandwidth benchmark (CPU specs only)**: Measures live effective CPU memory bandwidth using a STREAM Triad kernel (`c = a + scalar * b`), run on every core in cache-sized blocks with no temporaries, so it counts only DRAM traffic. It is never used for a GPU spec, whose memory it does not touch.
- **NVIDIA GPU probe via nvidia-smi**: Probes GPU models, clock rates, and bus specs on systems with NVIDIA GPUs.
- **CPU fallback**: Without an accelerator (or with `device="cpu"`), the peak is logical cores × maximum clock × the FP32 FLOP/cycle of the widest SIMD unit the CPU reports: 64 for AVX-512, 32 for AVX2+FMA, 16 for AVX, 8 for SSE2, 32 for SVE and 16 for NEON (two vector FMA pipes per core), or 2 for scalar FMA. Flags and the CPU's model name come from `/proc/cpuinfo` on Linux and `sysctl machdep.cpu` on Intel macOS. This is a datasheet-style upper bound, so roofline lower bounds built on it hold; Apple Silicon uses its NEON/AMX table instead.

```python
from neural_cost import detect_hardware

hardware, info = detect_hardware()
print(f"Device: {hardware.device_name} ({info.source})")
print(f"Peak FLOP/s: {hardware.peak_flops / 1e12:.1f} TFLOP/s")
print(f"Bandwidth: {hardware.memory_bandwidth / 1e9:.1f} GB/s")
```

## Device-aware specs

By default `detect_hardware()` describes the fastest detected accelerator.  If
the workload runs on a different device (for example JAX with
`JAX_PLATFORMS=cpu` on an Apple Silicon Mac), pass `device=` so the run is
scored against the right peak:

```python
cpu_spec, _ = detect_hardware(device="cpu")             # skip GPU tables
spec, _ = detect_hardware(device=jax.devices()[0])      # JAX device object
spec, _ = detect_hardware(device=torch.device("mps"))   # torch device
spec, _ = JaxAdapter().hardware()                       # active JAX device
```

Every detected `HardwareSpec` records a `device_type` (`"cpu"` or `"gpu"`).
When an adapter benchmark records the device it ran on, `analyze_gap` adds a
**Device mismatch** finding if the two disagree.  On Apple Silicon the CPU
peak is the higher of the NEON P/E-core peak and the per-cluster AMX/SME matrix
units that Accelerate (PyTorch's CPU BLAS) drives, and the CPU is bounded by the
chip's unified memory bandwidth (the NumPy triad reaches only about half of
it).  The CLI accepts the same option:
`neural-cost hardware --device cpu`.

## Measured and estimated numbers

Pass a framework device object and `detect_hardware()` measures the device
itself (with `benchmark_memory=True`, the default), or measure once with
`measure_device()` and pass the result as `measured=`:

```python
from neural_cost import detect_hardware, measure_device

spec, info = detect_hardware(device=torch.device("mps"))
info.device_flops, info.device_bandwidth   # achievable FLOP/s and bytes/s on the GPU
print(info.source)
# Apple Silicon table (Apple M3 (10-core GPU)) [FP32]; peak: table, bandwidth: table;
#   measured on device: 2.95 TFLOP/s matmul, 91.2 GB/s streaming (torch microbenchmarks (mps, float32))

calibration = measure_device(jax.devices()[0])          # a HardwareCalibration
spec, info = detect_hardware(device="gpu", measured=calibration)
```

The spec keeps the published (or, for CPUs, estimated) peak and bandwidth and
raises either one to the measurement when the device beats it: a roofline peak
must not sit below a rate the device achieves. `info.source` says which number
each came from (`table`, `estimate`, `NumPy STREAM triad`, or `measured on
device`) and lists the measured values next to them. Plain strings such as
`device="cuda"` name no framework, so nothing is measured; the CPU NumPy triad
is never used for a GPU.

Apple variants are told apart by GPU core count (from `system_profiler`): the
FP32 peak scales with cores, and binned chips get their narrower memory bus
(M3 Max 30-core 300 GB/s vs 40-core 400 GB/s; M4 Max 32-core 410 GB/s vs
40-core 546 GB/s).

## Measuring the peak on the active device

Spec sheets do not cover every backend (jax-mps, jax-metal, TPU, future
plugins), and the achievable peak can sit well below the datasheet. JAX can
measure both peaks on the device itself with a matmul sweep for FLOP/s and a
streaming `x + 1` sweep for bandwidth. Results are cached per device for the
process:

```python
adapter = JaxAdapter()
calibration = adapter.calibrate(device=jax.devices()[0])     # HardwareCalibration
spec = calibration.to_hardware_spec(device_type="gpu")       # score against achievable peaks
calibration.fraction_of(adapter.hardware()[0])               # e.g. (0.81, 0.84) of spec sheet

spec, _ = adapter.hardware()                  # tables, measured fallback if no table entry
spec, _ = adapter.hardware(measure="always")  # always measure on the device
```

```bash
neural-cost hardware --calibrate jax --quick
#   Achievable Compute: 0.440 TFLOP/s (81% of spec)
#   Achievable BW:      57.60 GB/s (84% of spec)
```
