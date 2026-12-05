---
title: "Detect or measure hardware"
description: "Get the peak FLOP/s and memory bandwidth for the device a workload runs on."
---

Every roofline bound divides by a peak FLOP/s and a memory bandwidth, held in a
`HardwareSpec`. This guide shows how to get the right one. For where each number comes
from, see [Where hardware numbers come from](../explanation/hardware-numbers.md).

## Detect the hardware

```python
from neural_cost import detect_hardware

hardware, info = detect_hardware()
print(f"Device: {hardware.device_name} ({info.source})")
print(f"Peak FLOP/s: {hardware.peak_flops / 1e12:.1f} TFLOP/s")
print(f"Bandwidth: {hardware.memory_bandwidth / 1e9:.1f} GB/s")
```

`info.source` says where each number came from. From the shell:

```bash
neural-cost hardware             # includes a live STREAM bandwidth measurement
neural-cost hardware --no-bench  # skip the measurement
neural-cost hardware --json      # machine-readable
```

## Describe the device the workload runs on

By default `detect_hardware()` describes the fastest detected accelerator. If the
workload runs on a different device, for example JAX with `JAX_PLATFORMS=cpu` on an
Apple Silicon Mac, pass `device=` so the run is scored against the right peak:

<!-- test: skip (needs JAX, PyTorch and an Apple GPU) -->
```python
import jax
import torch
from neural_cost import detect_hardware
from neural_cost.adapters import JaxAdapter

cpu_spec, _ = detect_hardware(device="cpu")             # skip GPU tables
spec, _ = detect_hardware(device=jax.devices()[0])      # JAX device object
spec, _ = detect_hardware(device=torch.device("mps"))   # torch device
spec, _ = JaxAdapter().hardware()                       # active JAX device
```

```bash
neural-cost hardware --device cpu
```

If you get this wrong, `analyze_gap` adds a **Device mismatch** finding when the
benchmark ran on a different kind of device from the spec.

## Measure the device itself

Pass a framework device object, and `detect_hardware()` also measures achievable
FLOP/s and bandwidth on that device through the framework. Or measure once with
`measure_device()` and pass the result as `measured=`:

<!-- test: skip (needs an Apple GPU) -->
```python
import jax
import torch
from neural_cost import detect_hardware, measure_device

spec, info = detect_hardware(device=torch.device("mps"))
info.device_flops, info.device_bandwidth   # achievable FLOP/s and bytes/s on the GPU
print(info.source)
# Apple Silicon table (Apple M3 (10-core GPU)) [FP32]; peak: table, bandwidth: table;
#   measured on device: 2.95 TFLOP/s matmul, 91.2 GB/s streaming (torch microbenchmarks (mps, float32))

calibration = measure_device(jax.devices()[0])          # a HardwareCalibration
spec, info = detect_hardware(device="gpu", measured=calibration)
```

A plain string such as `device="cuda"` names no framework, so nothing is measured.

## Score against achievable peaks with JAX

Spec sheets don't cover every backend (jax-mps, jax-metal, TPU), and the achievable
peak can sit well below the datasheet. `JaxAdapter` measures both peaks on the device,
with a matmul sweep for FLOP/s and a streaming `x + 1` sweep for bandwidth. Results are
cached per device for the process:

<!-- test: skip (needs a JAX GPU device) -->
```python
import jax
from neural_cost.adapters import JaxAdapter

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

## Set the hardware by hand

For a device you don't have, or to match a published figure, build the spec yourself:

```python
from neural_cost import HardwareSpec

a100 = HardwareSpec("A100", peak_flops=312e12, memory_bandwidth=2.0e12)
```

The CLI commands take the same numbers as `--peak-flops` and `--memory-bandwidth`.
