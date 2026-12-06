---
title: "Benchmark suites and output"
description: "What each benchmark suite times, how every case is measured, and the files a run writes."
---

`benchmarks/run.py` runs the suites below. To run them, see
[Run the benchmarks](../how-to/benchmarks.md).

## Suites

| Suite | What it times | Frameworks |
|---|---|---|
| `models` | FF DNN, ConvNeXt, ViT, Transformer (`--include-legacy` adds CNN, RNN, LSTM) at `--scale`, eager and compiled | PyTorch, JAX, TensorFlow |
| `llm` | Prefill, KV-cache decode, paged decode, MoE decode and the three speculative-decoding kernels, eager and compiled | PyTorch |
| `validation` | The grid in `benchmarks/validate.py`: lower-bound validity plus zero-shot, op-replay and leave-one-out predictions | PyTorch, JAX, TensorFlow |

## Measurement rules

Each suite only *plans* cases: one per `suite × framework × device ×
workload × variant × batch`. The harness (`benchmarks/harness.py`) then treats
every case identically:

* **Same timing.** Every case goes through one function, `measure()`. It runs
  the case for at least `--min-warmup-seconds` (compiles, ramps GPU clocks),
  then times it through the framework adapter's `benchmark()` with the same
  `--warmup`, `--repeats` and `--min-sample-ms` settings. That is the same code
  path users run, with device sync, sync-overhead measurement and profiler
  device time. Defaults: 15 warmup and 40 repeats (5 and 15 with `--quick`).
* **Same grid on every device.** The CPU and every accelerator run the same
  workloads, batches and variants. `eager` is the model called directly;
  `compiled` is `torch.compile`, `jax.jit` or `tf.function(jit_compile=True)`.
  XLA's CPU backend runs depthwise convolutions slowly, so compiling a
  depthwise-heavy model such as ConvNeXt can make it slower than eager in
  TensorFlow (see [Published results](../explanation/benchmark-results.md)).
* **Same roofline.** Each device's `HardwareSpec` is detected once per run and
  shared by every framework and suite (override it with
  `--spec cuda:312e12:2.0e12`).
* **Same memory budget.** A configuration whose estimated footprint (times 3
  for allocator pools) exceeds the device's budget is skipped in every
  framework, along with the larger batches of that architecture. For
  inference the footprint comes from the shared model tables (parameters plus
  the input and the largest block's live tensors), not from each framework's
  traced graph, so every framework skips the same configurations.
* **Peak memory on jax-mps.** jax-mps cannot reset its peak-memory counter
  and gives no compiled memory plan, so a case gets a peak only if it raises
  the worker's high-water mark. Its `models` and `validation` cases therefore
  run from the smallest estimated footprint to the largest (validation
  calibrates after timing), and a case that still has no peak says why in
  `extra.peak_memory_note`, which `REPORT.md` repeats in the Coverage table's
  Note column.
* **Same output.** Every case becomes one row with the same columns, whatever
  the suite. A case that cannot run still gets a row, with `status`
  `skipped`, `unsupported` or `error` and a `reason`. Floats carry 6
  significant digits.
* **Isolated.** Each (suite, framework, device) group runs in its own Python
  process. A crash, out-of-memory kill or `--timeout-minutes` marks that
  group's unfinished cases as errors, and the run carries on. JAX and
  TensorFlow are pinned to the group's device (`JAX_PLATFORMS`,
  `CUDA_VISIBLE_DEVICES`) and never preallocate GPU memory.

There is no separate GPU benchmark any more. The CPU and every accelerator run
the same grid, variants and timing settings. Device placement (`.to(device)`,
`jax.device_put`, `tf.device`) and synchronisation (`torch.cuda.synchronize`,
MPS events, `block_until_ready`) come from the adapters, so the only thing
that changes between devices is the device.

## Model definitions

The `models` suite builds each architecture per framework
(`benchmarks/models/torch_models.py`, `jax_models.py`, `tf_models.py`) from the
dimensions in `configs.py`, so the three frameworks run the same network at a
given `--scale`. PyTorch is the reference: the JAX and Keras models copy its
layers, biases and LayerNorms. `tests/test_benchmark_models.py` checks that the
JAX and TensorFlow adapters report FLOPs within 5% and parameters within 3% of
PyTorch. In practice they are within 3% and 2%: JAX counts LayerNorm and GELU as
primitive ops, and counts the ViT position embedding as a parameter.

`--precision fp16|bf16` runs in PyTorch and JAX; `--mode train_step|backward_only`
runs in PyTorch. Other frameworks record those cases as `unsupported`.

## Output files

```text
benchmarks/results/<machine>/<UTC time>-<commit>/     e.g. apple-m3/20261130T234313Z-28daa39/
  results.json   run metadata + one row per case
  results.csv    the same rows, one column each (suite-specific values in `extra`, as JSON)
  REPORT.md      the same tables for every run, plus figures/ when matplotlib is installed
benchmarks/results/<machine>/LATEST                  name of the newest run
```

`results.json` records:

* **When:** start and finish (UTC), duration, local time zone.
* **What code:** neural-cost version, full git commit, `git describe`, branch,
  whether the tree had local changes, and the remote.
* **What software:** Python version, implementation and build; the version of
  every package that can move a number (torch, jax, jaxlib, the JAX GPU
  plugins, tensorflow, keras, numpy, ...); each framework's devices,
  CUDA/cuDNN/HIP versions and compute capability; and the framework settings
  in the environment (`JAX_PLATFORMS`, `XLA_FLAGS`, `CUDA_VISIBLE_DEVICES`,
  thread counts, ...). Only the exact names listed in
  `run_info.RECORDED_ENVIRONMENT_VARIABLES` are recorded, so no secret in the
  environment can end up in published results.
* **What machine:** OS and kernel, CPU model, physical and logical cores, RAM,
  and each device's name, memory budget and roofline spec with its source.
* **How:** the exact command line and every setting.


`REPORT.md` has the same sections for every run: run metadata, devices and
specs, coverage (cases per status for each suite, framework and device),
compiled-vs-eager speedups, the accelerator-vs-CPU crossover batch, validation
error rates, speculative-decoding speedups, then one table per suite and
device with the same columns.

## Continuous integration

Every pull request runs a tiny version of every suite on Linux, macOS and
Windows (`ci.yml`, job *Benchmarks run*), so the runner keeps working on all
three. Hosted runners are shared VMs, so those timings are kept as build
artifacts, never published.

`.github/workflows/benchmark-validation.yml` runs for every release, against the
wheel just published to PyPI, and on demand. It reports problems rather than
blocking the release: the same check already runs on every pull request. It runs
`run.py --quick --suites validation --devices cpu --fail-on-violation` and fails
if any measured runtime beats its roofline lower bound by more than the 10% noise tolerance.
