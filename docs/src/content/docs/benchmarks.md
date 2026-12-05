---
title: "Run the benchmarks"
description: "One command runs every benchmark on any device and OS, with the same output and full provenance."
section: "How-to guides"
order: 11
---

## Run every benchmark

One command runs every benchmark suite, in every installed framework, on
every device those frameworks can use. It works the same on Linux, macOS and
Windows, from any directory:

```bash
pip install -e '.[torch,jax,tensorflow]'
python benchmarks/run.py            # everything, every device found
python benchmarks/run.py --quick    # smaller grid, 5 warmup / 15 repeats
python -m benchmarks                # the same command
```

From Python:

```python
from benchmarks import run_benchmarks

payload = run_benchmarks(quick=True, suites=["models"], devices=["cpu", "cuda"])
```

Narrow a run with `--suites`, `--frameworks` and `--devices`; print the plan
without running anything with `--list`.

| Suite | What it times | Frameworks |
|---|---|---|
| `models` | FF DNN, ConvNeXt, ViT, Transformer (`--include-legacy` adds CNN, RNN, LSTM) at `--scale`, eager and compiled | PyTorch, JAX, TensorFlow |
| `llm` | Prefill, KV-cache decode, paged decode, MoE decode and the three speculative-decoding kernels, eager and compiled | PyTorch |
| `validation` | The grid in `benchmarks/validate.py`: lower-bound validity plus zero-shot, op-replay and leave-one-out predictions | PyTorch, JAX, TensorFlow |

### Every benchmark is measured the same way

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
  TensorFlow (see [Apple M3](#apple-m3)).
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

### Output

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

Pass `--results-dir` to write elsewhere. Rebuild `REPORT.md`, `results.csv`
and the figures from a `results.json` with
`python benchmarks/run.py --report path/to/results.json`.

`REPORT.md` has the same sections for every run: run metadata, devices and
specs, coverage (cases per status for each suite, framework and device),
compiled-vs-eager speedups, the accelerator-vs-CPU crossover batch, validation
error rates, speculative-decoding speedups, then one table per suite and
device with the same columns.

To explain an anomaly in a run, write a `NOTES.md` next to its `results.json`.
`REPORT.md` includes it under *Notes*, and `--report` keeps it when it rebuilds
the report.

### GPU-vs-CPU crossover

When a run includes the CPU and an accelerator, `REPORT.md` lists, for each
framework and architecture, the first batch at which the accelerator beats the
CPU. Sweep a finer grid with `--batches`:

```bash
python benchmarks/run.py --suites models --batches 1 4 8 16 32 64 128 256 512 1024
```

### Model definitions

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

On a 16 GB Mac, set `PYTORCH_MPS_HIGH_WATERMARK_RATIO=1.0` and
`PYTORCH_MPS_LOW_WATERMARK_RATIO=0.8` so PyTorch raises an out-of-memory error
before macOS kills the process. TensorFlow runs on the CPU on macOS
(tensorflow-metal is unmaintained).

### CPU and GPU runs are identical

There is no separate GPU benchmark any more. The CPU and every accelerator run
the same grid, variants and timing settings. Device placement (`.to(device)`,
`jax.device_put`, `tf.device`) and synchronisation (`torch.cuda.synchronize`,
MPS events, `block_until_ready`) come from the adapters, so the only thing
that changes between devices is the device.

## Published results

### Apple M3

Run [`20261130T234313Z-28daa39`](https://github.com/davidgraymi/neural-cost/tree/main/benchmarks/results/apple-m3/20261130T234313Z-28daa39)
([`REPORT.md`](https://github.com/davidgraymi/neural-cost/blob/main/benchmarks/results/apple-m3/20261130T234313Z-28daa39/REPORT.md), [`results.json`](https://github.com/davidgraymi/neural-cost/blob/main/benchmarks/results/apple-m3/20261130T234313Z-28daa39/results.json),
[`results.csv`](https://github.com/davidgraymi/neural-cost/blob/main/benchmarks/results/apple-m3/20261130T234313Z-28daa39/results.csv), [`figures/`](https://github.com/davidgraymi/neural-cost/tree/main/benchmarks/results/apple-m3/20261130T234313Z-28daa39/figures))
is a full `python benchmarks/run.py` on an Apple M3 MacBook Pro (8-core CPU,
10-core GPU, 16 GiB) at neural-cost 0.20.0 (`28daa39`), with torch 2.15.0,
jax 0.11.2 + jax-mps 0.11.1 and tensorflow 2.21.0. It took 90.5 minutes.
Every case is fp32 inference, timed as the median of 40 samples after 15
warm-up runs; `REPORT.md` gives each case's coefficient of variation and p95.
Batches are 1, 4, 16 and 64 for `models`, 1 for `llm`, and 1–128 for
`validation`.

Coverage: 275 cases ran, 0 errors, 0 lower-bound violations.

* `models` (PyTorch, JAX, TensorFlow on CPU; PyTorch and JAX on MPS): 128 ran.
  32 configurations were skipped because their estimated footprint exceeds
  the memory budget (12.8 GiB CPU, 11.8 GiB MPS), all at batch 16 or 64.
* `llm` (PyTorch only, CPU and MPS): 52 ran. The suite has no JAX or
  TensorFlow implementation.
* `validation`: all 95 ran; see [Validation](../validation/) for the scores.
* TensorFlow cannot use MPS on macOS (tensorflow-metal is unmaintained), so it
  ran on the CPU only.

Both devices are scored against the Apple M3 table bandwidth (100 GB/s). The
run's spec source credits a CPU NumPy STREAM triad for it, but the table value
was the larger one, and no bandwidth was measured on the GPU. The harness now
measures achievable FLOP/s and bandwidth on each device through PyTorch or JAX
during the probe, reports them in a *Measured on device* column, and names the
origin of every number in the spec source
([#123](https://github.com/davidgraymi/neural-cost/issues/123)). Known
anomalies in this run, each with an open issue:

* PyTorch MoE decode on MPS is about 6× slower than on the CPU (3.53 ms vs
  0.59 ms eager), from host syncs in the routing loop:
  [#119](https://github.com/davidgraymi/neural-cost/issues/119).
* PyTorch ConvNeXt on the CPU slows down 14× from batch 4 to batch 16, and
  `torch.compile` is 2–3× slower than eager at batch 1 and 4:
  [#120](https://github.com/davidgraymi/neural-cost/issues/120). Both come from
  PyTorch: the macOS arm64 wheel has no oneDNN, so the depthwise convolution
  runs one channel at a time, PyTorch moves those calls to the slower NNPACK
  from batch 16, and Inductor's `channels_last` layout optimization makes the
  same calls slower. The run's `REPORT.md` has the profile and workarounds
  under *Notes*.
* TensorFlow-compiled ConvNeXt is about 2× slower than eager on the CPU at
  batch 4 and above ([#121](https://github.com/davidgraymi/neural-cost/issues/121)).
  The cause is XLA's CPU backend. It has no fast kernel for depthwise
  convolutions, so each 7×7 depthwise layer runs about 6× slower under
  `jit_compile=True` than in TensorFlow's own kernel. On an M1 at batch 4,
  stage-1 shape (56×56×96), it takes 19.5 ms under XLA and 3.2 ms in a plain
  `tf.function`. XLA still makes the LayerNorm and GELU layers faster, but
  ConvNeXt has 18 depthwise layers, enough to cancel that gain. The
  benchmark's setup is not the problem:
  * Plain `tf.function` (no XLA) avoids the slowdown: 165 ms against 260 ms
    eager and 271 ms XLA for the full model at batch 4. It loses to XLA on
    every other model (FF DNN, ViT and Transformer are 1.2–1.6× faster under
    XLA), so `compiled` stays `jit_compile=True`, the same compiler as `jax.jit`.
  * The optimized HLO sends the depthwise convolution
    (`feature_group_count=96`) to a YNNPACK fusion. Turning YNNPACK off with
    `--xla_cpu_experimental_ynn_fusion_type=` makes it slower (42 ms).
    `--xla_cpu_use_xnnpack=false`, `--xla_cpu_use_acl=true` and
    `--xla_cpu_use_thunk_runtime=false` make no difference.
  * The `Empty bitcode string provided for eigen` warning is unrelated. The
    slow operation never goes through Eigen.
  * JAX uses the same XLA kernel in both of its modes (about 19 ms for the
    same layer, eager and `jax.jit`), so JAX ConvNeXt has no compiled-vs-eager
    gap on the CPU. Its convolutions are simply slow in both modes.
* Peak memory is missing for every MPS and TensorFlow case:
  [#122](https://github.com/davidgraymi/neural-cost/issues/122). PyTorch MPS
  now samples the allocator after every op of an extra untimed call, and JAX
  takes the allocator snapshot before warmup so jax-mps peaks count.
  The report's Coverage table counts the cases with a measured peak; an empty
  value means not measured. jax-mps cases now run from the smallest estimated
  footprint to the largest
  ([#142](https://github.com/davidgraymi/neural-cost/issues/142)); this run
  predates that. TensorFlow CPU workers now run with the BFC allocator
  (`TF_CPU_ALLOCATOR_USE_BFC=true`), whose statistics give a peak
  ([#143](https://github.com/davidgraymi/neural-cost/issues/143)); this run
  used TensorFlow's default CPU allocator, so it has no TensorFlow CPU peak.
  Eager JAX on the CPU stays unmeasured, as its backend has no allocator
  statistics (#143).
* The speculative-decoding kernels were sized so speculation never wins
  (0.49–0.77× at gamma 4, acceptance 0.7): [#124](https://github.com/davidgraymi/neural-cost/issues/124).
  The `llm` suite now uses an 8-layer target over a 1024-token context
  (memory-bound, about 30× a draft step's KV bytes), and the summary reports
  the measured draft/target step ratio.

Older Apple M3 reports in `benchmarks/results/apple-m3/` (`BENCHMARK_REPORT.md`,
`GPU_BENCHMARK_REPORT.md`, `VALIDATION_REPORT.md` and their JSON files) were
produced by the separate pre-unified scripts with different models and
settings. They are kept as an archive and are not comparable with this run.

## Free CUDA runs (Colab or Kaggle)

[`benchmarks/cloud_gpu_benchmark.ipynb`](https://github.com/davidgraymi/neural-cost/blob/main/benchmarks/cloud_gpu_benchmark.ipynb)
runs the suite on a free NVIDIA GPU. Open it in Google Colab (*Runtime → Change
runtime type → T4 GPU*) or Kaggle (*Accelerator → GPU T4 x2 / P100*), set
`REF` to a release tag or commit, and run all cells. It clones that commit,
installs it, runs `benchmarks/run.py` and downloads a zip to unpack into
`benchmarks/results/`.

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

## JAX on Apple Silicon (MPS / Metal)

JAX requires an explicit GPU plugin to run on Apple Silicon GPUs.
**Without a plugin, JAX silently falls back to CPU** even on MPS-capable machines.
Install one of:

```bash
# Official Apple plugin via package extra:
pip install "neural-cost[jax-metal]"
# or directly:
pip install jax-metal

# Community jax-mps plugin via package extra:
pip install "neural-cost[jax-mps]"
# or directly:
pip install jax-mps && python benchmarks/run.py   # run.py selects JAX's mps device itself
```

**What the plugins are.** `jax-metal` is Apple's Metal PJRT plugin.
[`jax-mps`](https://github.com/tillahoffmann/jax-mps) is a community PJRT plugin.
It maps the StableHLO that JAX emits onto MLX operations, which run on the
Apple GPU. Both are experimental. jax-mps has no float64 and no sub-byte or fp8
dtypes, and it is single-device.

**Version pins.** jax-mps is compiled against one jaxlib minor version's
StableHLO bytecode. jax-mps 0.11.x requires `jax>=0.11,<0.12`,
`jaxlib>=0.11,<0.12` and Python ≥ 3.12. With a mismatched jaxlib, JIT
compilation fails with deserialization errors. The `neural-cost[jax-mps]`
extra carries the same pin (`jax>=0.11,<0.12`), so installing it with
`neural-cost[jax]` resolves to a compatible jax. The plain `jax` extra only
requires `jax>=0.4`. If you upgrade jax yourself, upgrade jax-mps to the
matching minor release. On Python 3.11 the jax-mps extra installs nothing.
jax-metal 0.1.1, its latest release, only works with jax/jaxlib **0.4.34**.
With newer jaxlib the `METAL` device is listed, but every computation fails
with `unknown attribute code` (a StableHLO bytecode mismatch). The
`neural-cost[jax-metal]` extra pins `jax==0.4.34`/`jaxlib==0.4.34`. jaxlib
0.4.34 has no wheels for Python ≥ 3.14, where the extra installs nothing. The
two plugin extras need different jax versions, so install one or the other,
never both.

**Selecting a backend.** JAX uses one platform per process, chosen by
`JAX_PLATFORMS` before `import jax`. Use `cpu`, `mps` (jax-mps) or `METAL`
(jax-metal). Check with `jax.devices()[0].platform`. Score each run against
its own device with `JaxAdapter().hardware()`, and compare platforms with
`neural-cost compare bench.py:build --platforms cpu,mps`.

**Worked example.** [`examples/jax_flax_apple_silicon.py`](https://github.com/davidgraymi/neural-cost/blob/main/examples/jax_flax_apple_silicon.py)
profiles an AlphaZero-style Flax ResNet with GroupNorm (batch 128, 8×8×119)
end to end. It shows the exact `JaxAdapter` call for a jitted Flax `apply`
(weights as argument 0 with `parameter_argnums=(0,)`), device-aware specs,
coverage, and the per-module breakdown:

```bash
pip install "neural-cost[jax]" flax
JAX_PLATFORMS=cpu python examples/jax_flax_apple_silicon.py
python examples/jax_flax_apple_silicon.py --compare cpu,mps
```

For a closure such as `jax.jit(lambda x: model.apply(variables, x))`, use
`JaxAdapter().operations(fn, (obs,))`. Closed-over arrays are treated as
parameters automatically.

Without a plugin, `run.py` records JAX's `mps` cases as skipped and names the
plugin to install.

Known JAX MPS limitations (tracked upstream):
- `jax.jit()` **regresses CNN latency 3×** on MPS — XLA's Metal conv lowering inserts
  extra memory-layout transposes for statically-shaped graphs (known bug).
- `jax.jit()` gains are large for LSTM (+1.79×) and Transformer (+1.12×) where XLA
  eliminates intermediate tensor roundtrips.

## Quick standalone comparison

`examples/architecture_comparison.py` is a single-file example, separate from
the benchmark suites: five small architectures (hidden dimension 128, batch
16) in every installed framework, with a terminal report.

```bash
python examples/architecture_comparison.py   # --peak-flops / --memory-bandwidth to override
```

<details>
<summary>Sample output (Apple M3, 3.6 TFLOP/s · 100 GB/s, batch=16, seq=32)</summary>

```
┌─ Hardware ──────────────────────────────────────────────────────────────────
│  Device          : Apple M3
│  Peak FP32       : 3.60 TFLOP/s
│  Peak bandwidth  : 100.0 GB/s
│  Ridge point     : 36.0 FLOP/byte
│  Detection source: Apple Silicon table (Apple M3) [FP32]; peak: table, bandwidth: table
└────────────────────────────────────────────────────────────────────────────

Benchmarking PyTorch…
    FF DNN         0.05 ms  11.8% eff
    CNN            4.83 ms  8.4% eff
    RNN            0.78 ms  8.2% eff
    LSTM           2.43 ms  9.3% eff
    Transformer    1.30 ms  13.3% eff
Benchmarking JAX…
    FF DNN         0.08 ms  11.3% eff
    CNN            1.89 ms  31.9% eff
    RNN            1.00 ms  13.1% eff
    LSTM           3.71 ms  15.3% eff
    Transformer    2.41 ms  21.3% eff
Benchmarking TensorFlow…
    FF DNN         1.89 ms  0.3% eff
    CNN            4.21 ms  6.6% eff
    RNN            19.94 ms  0.3% eff
    LSTM           34.28 ms  0.7% eff
    Transformer    11.91 ms  1.0% eff


━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  FF DNN
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Framework         FLOPs    Param B    I/O MB      AI   ms(med)     ±ms   effic.       roofline         GFLOP/s     GB/s bound   
───────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
PyTorch            3.8M    475,176       0.6    6.09     0.053   0.010    11.8% [██░░░░░░░░░░░░░░░░]     71.61    11.76 memory  
JAX                3.8M    475,176       0.9    4.45     0.076   0.005    11.3% [██░░░░░░░░░░░░░░░░]     50.03    11.25 memory  
TensorFlow         3.8M    475,176       0.6    6.42     1.894   0.101     0.3% [░░░░░░░░░░░░░░░░░░]      2.00     0.31 memory  
───────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
  Diagnostics (top layer bottleneck & fusion):
    • PyTorch: Top Bottleneck: _0 (linear, memory-bound) (73.7%), Fused Eff: 10.5%, Resident in SLC
    • JAX: Top Bottleneck: dot_1 (matmul, memory-bound) (53.7%), Fused Eff: 8.2%, Resident in SLC
    • TensorFlow: Top Bottleneck: dense (linear, memory-bound) (77.8%), Fused Eff: 0.3%, Resident in SLC
───────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
  AI = arithmetic intensity (FLOP/byte).  Ridge point = 36.0 FLOP/byte  (above → compute-bound, below → memory-bound)

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  CNN
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Framework         FLOPs    Param B    I/O MB      AI   ms(med)     ±ms   effic.       roofline         GFLOP/s     GB/s bound   
───────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
PyTorch          671.1M    309,288      40.4   16.63     4.829   0.094     8.4% [██░░░░░░░░░░░░░░░░]    138.97     8.36 memory  
JAX              666.9M    309,288      60.3   11.06     1.890   0.017    31.9% [██████░░░░░░░░░░░░]    352.90    31.91 memory  
TensorFlow       670.1M    309,288      27.8   24.12     4.207   0.108     6.6% [█░░░░░░░░░░░░░░░░░]    159.26     6.60 memory  
───────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
  Diagnostics (top layer bottleneck & fusion):
    • PyTorch: Top Bottleneck: _4 (conv2d, compute-bound) (31.2%), Fused Eff: 3.9%
    • JAX: Top Bottleneck: conv_10 (conv2d, compute-bound) (22.8%), Fused Eff: 9.8%
    • TensorFlow: Top Bottleneck: conv2d_1 (conv2d, compute-bound) (40.8%), Fused Eff: 4.4%
───────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
  AI = arithmetic intensity (FLOP/byte).  Ridge point = 36.0 FLOP/byte  (above → compute-bound, below → memory-bound)

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  RNN
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Framework         FLOPs    Param B    I/O MB      AI   ms(med)     ±ms   effic.       roofline         GFLOP/s     GB/s bound   
───────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
PyTorch           67.1M    267,304       6.4   10.43     0.784   0.007     8.2% [█░░░░░░░░░░░░░░░░░]     85.63     8.21 memory  
JAX               67.4M    267,304      13.1    5.14     1.003   0.013    13.1% [██░░░░░░░░░░░░░░░░]     67.22    13.09 memory  
TensorFlow        67.1M    267,304       6.6   10.22    19.936   0.280     0.3% [░░░░░░░░░░░░░░░░░░]      3.37     0.33 memory  
───────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
  Diagnostics (top layer bottleneck & fusion):
    • PyTorch: Top Bottleneck: rnn.layer0.hh (linear, memory-bound) (40.7%), Resident in SLC
    • JAX: Top Bottleneck: dot_4 (matmul, memory-bound) (20.0%), Fused Eff: 13.0%
    • TensorFlow: Top Bottleneck: simple_rnn.hh (linear, memory-bound) (39.9%), Resident in SLC
───────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
  AI = arithmetic intensity (FLOP/byte).  Ridge point = 36.0 FLOP/byte  (above → compute-bound, below → memory-bound)

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  LSTM
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Framework         FLOPs    Param B    I/O MB      AI   ms(med)     ±ms   effic.       roofline         GFLOP/s     GB/s bound   
───────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
PyTorch          268.5M       1.1M      22.6   11.90     2.432   0.007     9.3% [██░░░░░░░░░░░░░░░░]    110.38     9.27 memory  
JAX              270.2M       1.1M      56.6    4.77     3.705   0.024    15.3% [███░░░░░░░░░░░░░░░]     72.92    15.29 memory  
TensorFlow       268.5M       1.1M      23.1   11.63    34.282   0.362     0.7% [░░░░░░░░░░░░░░░░░░]      7.83     0.67 memory  
───────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
  Diagnostics (top layer bottleneck & fusion):
    • PyTorch: Top Bottleneck: lstm.layer0.hh (linear, memory-bound) (41.9%)
    • JAX: Top Bottleneck: dot_4 (matmul, memory-bound) (17.1%), Fused Eff: 15.2%
    • TensorFlow: Top Bottleneck: lstm.hh (linear, memory-bound) (41.9%)
───────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
  AI = arithmetic intensity (FLOP/byte).  Ridge point = 36.0 FLOP/byte  (above → compute-bound, below → memory-bound)

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  Transformer
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Framework         FLOPs    Param B    I/O MB      AI   ms(med)     ±ms   effic.       roofline         GFLOP/s     GB/s bound   
───────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
PyTorch          422.2M       1.6M      17.3   24.37     1.302   0.014    13.3% [██░░░░░░░░░░░░░░░░]    324.40    13.31 memory  
JAX              423.6M       1.6M      51.4    8.24     2.407   0.021    21.3% [████░░░░░░░░░░░░░░]    175.95    21.34 memory  
TensorFlow       421.4M       1.6M      10.0   42.19    11.910   0.054     1.0% [░░░░░░░░░░░░░░░░░░]     35.38     0.84 compute 
───────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
  Diagnostics (top layer bottleneck & fusion):
    • PyTorch: Top Bottleneck: attn1 (attention, compute-bound) (10.0%), Fused Eff: 9.0%
    • JAX: Top Bottleneck: add_54 (elementwise, memory-bound) (4.0%), Fused Eff: 8.5%
    • TensorFlow: Top Bottleneck: multi_head_attention (attention, compute-bound) (15.3%), Fused Eff: 1.0%
───────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
  AI = arithmetic intensity (FLOP/byte).  Ridge point = 36.0 FLOP/byte  (above → compute-bound, below → memory-bound)

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  Per-Architecture × Per-Framework Summary
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  Architecture    PyTorch                       JAX                           TensorFlow                  
  ────────────────────────────────────────────────────────────────────────────────────────────────────────
  FF DNN          11.8% eff  0.05ms  3.8M FLOPs  11.3% eff  0.08ms  3.8M FLOPs  0.3% eff  1.89ms  3.8M FLOPs
  CNN             8.4% eff  4.83ms  671.1M FLOPs  31.9% eff  1.89ms  666.9M FLOPs  6.6% eff  4.21ms  670.1M FLOPs
  RNN             8.2% eff  0.78ms  67.1M FLOPs  13.1% eff  1.00ms  67.4M FLOPs  0.3% eff  19.94ms  67.1M FLOPs
  LSTM            9.3% eff  2.43ms  268.5M FLOPs  15.3% eff  3.71ms  270.2M FLOPs  0.7% eff  34.28ms  268.5M FLOPs
  Transformer     13.3% eff  1.30ms  422.2M FLOPs  21.3% eff  2.41ms  423.6M FLOPs  1.0% eff  11.91ms  421.4M FLOPs

  *Efficiency >100% means hardware spec is conservative; pass --peak-flops to calibrate.

  Canonical cross-framework consistency (dense FLOPs, unique parameters)
  FF DNN             3.8M dense FLOPs    118,794 params  identical
  CNN              660.6M dense FLOPs     77,322 params  identical
  RNN               67.1M dense FLOPs     66,826 params  identical
  LSTM             268.5M dense FLOPs    263,434 params  identical
  Transformer      419.5M dense FLOPs    397,834 params  identical
```

> **Reading the table**
> Every framework now reports identical dense FLOPs and parameters for each
> architecture (last block); the small differences in the total FLOPs column are
> auxiliary point-wise work that each adapter captures at different granularity.
> All architectures are memory-bound on this device (AI < ridge point of 36 FLOP/byte).
> JAX runs under `jax.jit` (one fused XLA program) and PyTorch in eager mode;
> TensorFlow runs eagerly, so Python dispatch dominates at this batch size,
> especially for sequential (RNN/LSTM) workloads. Use `attribute_gap` to see how
> much of each gap is dispatch, unfused traffic, or kernel inefficiency.

</details>

## Matrix-multiply workload comparison (original)

For a quick cross-framework sanity check on plain matmul shapes, run:

```bash
pip install "neural-cost[torch,jax,tensorflow]"
# Or from local editable checkout:
# pip install -e '.[torch,jax,tensorflow]'
python examples/compare_frameworks.py
```

Optional overrides with known hardware specs:

```bash
python examples/compare_frameworks.py --peak-flops 312e12 --memory-bandwidth 1.6e12
```
