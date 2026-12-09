---
title: "Compare hardware and batch sizes before you run"
description: "Project a workload's roofline bound onto other GPUs and batch sizes to choose hardware and a batch size without renting anything."
---

`what_if` answers "which GPU should I rent?" and "what batch size should I use?"
before you buy hardware or run anything again. It takes a workload's FLOPs and bytes,
from a profiled run, traced code or an architecture, and scores them against the
published specs of each device at each batch size. Nothing runs on a GPU.

Every number it prints is a **projected lower bound**: the larger of FLOPs over peak
FLOP/s and bytes over memory bandwidth. Real code is slower by however far its kernels
are from the roofline, so read the table to compare devices and batch sizes against
each other. Don't read it as a runtime forecast.

## From a profiled run

Profile the model once, on whatever machine you have, then project the report:

```python
import torch
import neural_cost as nc

model = torch.nn.Sequential(torch.nn.Linear(1024, 4096), torch.nn.GELU(), torch.nn.Linear(4096, 1024))
x = torch.randn(8, 1024)
report = nc.profile(model, x)
print(report.what_if(hardware=["A100", "H100", "M3 Max"], batch_size=[1, 8, 32, 64]))
```

```text
What-if projection: roofline lower bounds, not predicted runtimes
  workload: traced at batch 8, rescaled to each batch size (weights held fixed); peaks at FP32
  coverage: 66.7% of 3 modules modeled (unmodeled: GELU x1)
  WARNING: Low coverage: only 66.7% of the traced modules were modeled; the roofline bound and efficiency describe part of the workload, not all of it.
  device            batch       bound  regime   FLOP/B   ridge     memory  fits  samples/s
  A100                  1    17.37 us  memory      0.5    10.1    32.0 MB   yes      57.6k
  A100                  8    17.52 us  memory      4.0    10.1    32.1 MB   yes       457k
  A100                 32    27.53 us compute     15.4    10.1    32.5 MB   yes      1.16M
  A100                 64    55.06 us compute     29.7    10.1    33.0 MB   yes      1.16M
  H100                  1    10.03 us  memory      0.5    17.9    32.0 MB   yes      99.7k
  H100                  8    10.12 us  memory      4.0    17.9    32.1 MB   yes       791k
  H100                 32    10.41 us  memory     15.4    17.9    32.5 MB   yes      3.07M
  H100                 64    17.90 us compute     29.7    17.9    33.0 MB   yes      3.58M
  M3 Max                1    84.04 us  memory      0.5    35.5    32.0 MB     -      11.9k
  M3 Max                8    84.76 us  memory      4.0    35.5    32.1 MB     -      94.4k
  M3 Max               32    87.21 us  memory     15.4    35.5    32.5 MB     -       367k
  M3 Max               64    90.49 us  memory     29.7    35.5    33.0 MB     -       707k
  batch size where it turns compute-bound:
    A100: batch 21 (ridge 10.1 FLOP/byte)
    H100: batch 38 (ridge 17.9 FLOP/byte)
    M3 Max: batch 78 (ridge 35.5 FLOP/byte)
  note: the measured run reached 20.6% of its bound on Apple M1 (CPU); expect a similar fraction elsewhere, not the bound itself.
```

The profile ran on an Apple M1 CPU with PyTorch 2.15, batch 8, 30 timed runs. Without
`hardware=`, the projection uses the report's own device; without `batch_size=`, it
keeps the profiled batch. A report saved with `report.save(...)` projects the same way
after `nc.load_report(...)`.

## Read the table

- **bound** is the projected lower bound for one call. **regime** says which limit
  sets it: `memory` when bytes over bandwidth is larger, `compute` otherwise.
- **FLOP/B** is the workload's arithmetic intensity and **ridge** the device's ridge
  point (peak FLOP/s over bandwidth). Below the ridge, the device waits on memory.
- **memory** is a lower bound on the footprint: parameters plus the largest activation.
  **fits** is `no` when even that exceeds device memory, `yes` when every activation
  held at once still fits, `?` in between and `-` when the device memory is unknown
  (Apple's unified memory depends on the configuration).
- **samples/s** is the throughput bound, batch size over bound. Once a workload is
  compute-bound it stops rising with the batch: the A100 rows above level off at 1.16M.
- **batch size where it turns compute-bound** is the smallest batch whose intensity
  reaches each device's ridge. Below it, a bigger batch is nearly free, because the
  weights are read once whatever the batch. `never` means the intensity levels off
  below the ridge, for example when activations dominate the traffic.
- The **note** gives the roofline efficiency the measured run reached. Expect a
  similar fraction of each bound on other devices, not the bound itself.

The peak FLOP/s comes from the precision of the operation with the most FLOPs: FP32
here, the tensor-core FP16 column for 2-byte tensors and INT8 for 1-byte ones. Pass
`precision="bf16"` (or `"tf32"`, `"fp8"`) to pick another column.

Low coverage matters here as it does in any report: the GELU above isn't modeled, so
every bound leaves it out. Check the `coverage:` line before you compare devices.

## Batch sizes: rescaled or re-traced

A report holds operations traced at one batch size. To project other sizes,
`what_if` rescales them with `nc.scale_batch`: every activation whose leading
dimension is the batch gets the new batch, and weights keep their shape. That is
exact for batch-first models like the one above, but it can't tell the batch from
another dimension of the same size. Sequence-first layouts, inputs flattened to
`(batch * seq, ...)` and broadcast tensors rescale wrongly, and projecting from
batch 1 adds a note saying so.

For an exact answer, pass a function that traces the model at a given batch size.
`what_if` traces it again at each one:

```python
from neural_cost.adapters import TorchAdapter

adapter = TorchAdapter()

def trace(batch_size):
    return adapter.operations(model, (torch.randn(batch_size, 1024),))

print(nc.what_if(trace, hardware=["A100", "L4"], batch_size=[1, 64, 256]))
```

Tracing runs the model once per batch size on your machine; it times nothing.

## From the command line

`neural-cost what-if` takes the same workloads as `neural-cost profile`
(see [Profile from the command line](profile-from-cli.md)), plus saved reports:

```bash
neural-cost what-if bench.py:build --hardware A100,H100,L4 --batch-size 1,8,32
neural-cost what-if baseline.json --hardware H100,L4 --batch-size 1,64
neural-cost what-if meta-llama/Meta-Llama-3-8B --hardware A100,H100 --batch-size 1,8,32 --seq-len 1
neural-cost what-if --arch transformer --hardware A100,H100,L4 --batch-size 1,8,32 --seq-len 1
```

With `bench.py:build`, it calls `build()` and traces the returned `(fn, args)` without
timing it. If `build` takes a `batch_size` argument, as in `def build(batch_size=8):`,
it is called again for each batch size and re-traced. Otherwise the traced operations
are rescaled from the batch of the first input. A Hugging Face model or `--arch`
re-runs the analytical architecture model at each batch size; there, **memory** is the
modeled resident footprint (weights, KV cache and activations). Add `--json` for
machine-readable output and `--precision` to choose the peak's precision column.

The last command projects a 32-layer, 4096-wide transformer decoding one token per
sequence. Its intensity is about one FLOP per byte per sequence, so on every device the
bound barely changes from batch 1 to 32 while the throughput bound rises 32 times: the
batch reuses the weights it has to read anyway.

## Known devices

`nc.hardware_preset_names()` lists them: NVIDIA A100, H100, L40, L40S, L4 and T4
(with their PCIe and SXM variants) and Apple M1 to M4 chips. `nc.get_hardware_preset("H100",
"bf16")` returns the `HardwareSpec`. For other hardware, pass your own `HardwareSpec` in
the `hardware=` list from Python (see [Detect or measure hardware](hardware.md)).
The tables hold published peaks; `adapter.calibrate()` on the real device shows how much
of them is achievable.
