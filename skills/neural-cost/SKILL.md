---
name: neural-cost
description: Explain why a neural network or JAX/PyTorch/TensorFlow function is slow with neural-cost. Use it for roofline analysis (memory- vs compute-bound), efficiency against the hardware peak, per-op and per-module breakdowns, CPU vs GPU/MPS comparisons, multi-stage pipelines (search plus env plus net), and choosing a device, batch size or net size.
---

# neural-cost

neural-cost compares a measured runtime with a roofline lower bound:
max(FLOPs / peak FLOP/s, compulsory bytes / peak bandwidth). It then explains
the gap. Use the library rather than ad-hoc timing when the question is
"why is this slow", "is it memory- or compute-bound", "which device or net
size", or "CPU vs GPU".

## Install

| Need | Command |
|---|---|
| PyTorch models | `pip install "neural-cost[torch]"` |
| JAX / Flax functions | `pip install "neural-cost[jax]"` |
| TensorFlow / Keras | `pip install "neural-cost[tensorflow]"` |
| JAX on the Apple GPU via jax-mps | `pip install "neural-cost[jax,jax-mps]"`. jax-mps 0.11.x needs jax/jaxlib 0.11.x and Python ≥ 3.12, and the extra pins jax to match. Run with `JAX_PLATFORMS=mps`. |
| JAX on the Apple GPU via jax-metal | `pip install "neural-cost[jax-metal]"`. It pins jax/jaxlib 0.4.34, the only versions jax-metal 0.1.1 works with, so use Python ≤ 3.13. Run with `JAX_PLATFORMS=METAL`. Never install both plugin extras. |
| Log reports to TensorBoard, W&B or MLflow | `pip install "neural-cost[tensorboard]"`, `"neural-cost[wandb]"` or `"neural-cost[mlflow]"` |

The core package has no dependencies. Without a GPU plugin, JAX on a Mac
silently runs on the CPU, so check `jax.devices()[0].platform`. Run
`neural-cost doctor` to catch setup problems (wrong device, plugin or version
mismatches, devices missing from the spec tables, CPU frequency scaling); it
prints a fix for each and exits 1 if a check fails.

## Recipe: one call (start here)

```python
import torch

import neural_cost as nc

model = torch.nn.Sequential(torch.nn.Linear(256, 256), torch.nn.ReLU(), torch.nn.Linear(256, 10))
x = torch.randn(64, 256)

report = nc.profile(model, x)  # PyTorch module, Keras model, or (jitted) JAX function
print(report)
```

`nc.profile(model, *inputs)` picks the adapter from the model and inputs
(`adapter="jax"` or an adapter instance overrides it), traces the operations,
warms up and times with the adapter's synchronizing `benchmark`, detects the
hardware of the device the model ran on, and returns the `GapAnalysis`.
JAX: `nc.profile(jax.jit(fn), x, w)`. Override any step with `hardware=`,
`warmup=`, `repeats=` or `min_sample_seconds=`. The report keeps
`report.operations`, `report.measurement`, `report.hardware` and
`report.coverage`. In Jupyter or Colab, displaying `report` (or a
`PipelineReport` or `GapAttribution`) shows HTML tables, highlighted warnings
and a roofline chart; `print(report)` is the text. Use the step-by-step recipes below when you need adapter
options (Flax parameters, trip counts, `use_profiler=False`).

From the shell: `neural-cost profile bench.py:build`, where `build()` returns
`(fn, args)`. Add `--json` for machine-readable output.

## Recipe: JAX / Flax, step by step

```python
import jax
import jax.numpy as jnp

from neural_cost import analyze_gap, estimate_operations
from neural_cost.adapters import JaxAdapter


def fn(x, w):  # any jittable function; weights as later arguments
    return jnp.tanh(x @ w)


fn = jax.jit(fn)
x, w = jnp.ones((128, 256)), jnp.ones((256, 256))

adapter = JaxAdapter()  # args after the first are parameters by default
hardware, _ = adapter.hardware(benchmark_memory=False)  # spec of the ACTIVE JAX device
operations = adapter.operations(fn, (x, w))
measurement = adapter.benchmark(fn, x, w, warmup=3, repeats=10)
gap = analyze_gap(
    estimate_operations(operations),
    measurement,
    hardware,
    operations=operations,
    coverage=adapter.coverage,
)
print(gap.render(top=5))
```

- **Flax:** jit `model.apply` and pass `variables` as argument 0 with
  `JaxAdapter(parameter_argnums=(0,))`, or close over them:
  `jax.jit(lambda obs: model.apply(variables, obs))` and then
  `operations(fn, (obs,))`. Arrays a function closes over count as weights.
- **Per-module view:** `gap.render(top=8, group_by_scope=True)` sums
  operations per Flax module or `jax.named_scope`, such as
  `ResNet/Block_0/GroupNorm_0` vs `ResNet/Block_0/Conv_0`.
- **Granularity:** chains of elementwise primitives (LayerNorm, GELU,
  softmax) are fused into one `elementwise` operation, a bias `add` is folded
  into its matmul or conv, and `q·kᵀ → softmax → ·v` becomes one `attention`
  operation, so bytes match the PyTorch and TensorFlow adapters.
  `JaxAdapter(fuse_elementwise=False)` keeps one operation per primitive.
- **`while_loop` with a data-dependent trip count** (tree search, rollouts):
  pass `JaxAdapter(trip_counts={0: 16})` or `default_trip_count=...`.
  Without either, the body is counted once with a warning. Check
  `adapter.while_trip_counts` and `adapter.warnings`. A counted
  `i < N` loop with literal bounds is inferred.
- **Devices without a spec-table entry** (TPU, new plugins):
  `adapter.hardware(measure="auto")` measures peaks on the device.
  With a table entry, `detect_hardware(device=<device object>)` also measures
  the device and its `source` says which numbers were measured and which
  come from the table.
  `adapter.calibrate()` returns achievable FLOP/s and bandwidth.

## Recipe: PyTorch, step by step

```python
import torch

from neural_cost import analyze_gap, detect_hardware, estimate_operations
from neural_cost.adapters import TorchAdapter

model = torch.nn.Sequential(torch.nn.Linear(256, 256), torch.nn.ReLU(), torch.nn.Linear(256, 10))
x = torch.randn(64, 256)

adapter = TorchAdapter()
operations = adapter.operations(model, (x,))
measurement = adapter.benchmark(model, x, warmup=3, repeats=10)  # synchronizes CUDA/MPS
hardware, _ = detect_hardware(device=x.device, benchmark_memory=False)  # match the device!
gap = analyze_gap(
    estimate_operations(operations),
    measurement,
    hardware,
    operations=operations,
    coverage=adapter.coverage,
)
print(gap.render(top=5))
```

`TorchAdapter` hooks modules (Linear, 1-D to 3-D Conv and ConvTranspose,
pooling, Embedding, RNN/GRU/LSTM, MultiheadAttention, norms) and
`scaled_dot_product_attention`.
Untracked modules such as ReLU and GELU show up in `adapter.coverage`.
TensorFlow: `TensorFlowAdapter()` follows the same pattern.

## Pipelines and comparisons

- **Several functions with call counts** (search = tree + N env steps + N net
  forwards): `Pipeline({"tree": Stage(f, args), "env": Stage(g, args, calls=16),
  "net": Stage(h, args, calls=16)}, total=Stage(search, args)).run(adapter=JaxAdapter())`.
  `.render()` gives the time split plus the unexplained remainder (dispatch and
  loop overhead). With `hardware=` it adds a roofline per stage.
- **CPU vs GPU for one JAX function:** write a zero-arg factory
  `build() -> (fn, args)` in `bench.py`, then run
  `neural-cost compare bench.py:build --platforms cpu,mps`. Each platform runs
  in a subprocess with its own hardware spec and speedups are relative to the
  first one. In Python, use `compare_backends(...)`.

## CLI

| Command | Use |
|---|---|
| `neural-cost doctor` | Check the setup (devices, plugins, version pins, power saving); exit 1 on a failed check |
| `neural-cost hardware [--device cpu] [--calibrate jax]` | Detected peaks; `--calibrate` measures achievable peaks on the device |
| `neural-cost profile bench.py:build` | Trace, time and roofline-score your own `(fn, args)`, like `nc.profile` |
| `neural-cost profile --arch transformer ...` | Static FLOPs, bytes and memory for standard architectures |
| `neural-cost benchmark --framework jax` | Measured runtime vs roofline for built-in workloads |
| `neural-cost compare [bench.py:build --platforms cpu,mps]` | Framework comparison, or one function across platforms |
| `neural-cost pipeline pipe.py:build --framework jax --roofline` | Pipeline stage split |
| `neural-cost audit --max-latency-ms ... --max-vram ...` | CI budget gate on the theoretical floor |
| `neural-cost diff baseline.json candidate.json [--fail-if-slower 5%]` | Compare two saved runs; exit 1 on a measured regression |
| `neural-cost what-if bench.py:build --hardware A100,H100,L4 --batch-size 1,8,32` | Projected roofline bound per device and batch size, without a GPU |

Add `--json` for machine-readable output.

## Did my change make it faster?

Save each run with `report.save("baseline.json")` (or
`neural-cost profile bench.py:build --save baseline.json`), make the change,
save `candidate.json`, then run `neural-cost diff baseline.json candidate.json`.
It reports the median-time change and whether it is beyond timing noise (the
two runs' interquartile ranges don't overlap), per-operation changes in share,
FLOPs and bytes, regime and efficiency changes, and coverage on both sides. A
`WARNING` line means the device, hardware spec or input shapes differ, so the
runs are not comparable. In Python: `nc.diff_reports(nc.load_report(a),
nc.load_report(b))`.

## Which GPU should I rent? What batch size?

`report.what_if(hardware=["A100", "H100", "M3 Max"], batch_size=[1, 8, 32, 64])`
projects a profiled workload onto other devices from the published-spec tables
(`nc.hardware_preset_names()`, `nc.get_hardware_preset("H100", "bf16")`) without
running anything. Each row gives the projected bound, regime, intensity vs the
device's ridge, the memory footprint (and whether it fits) and samples/s; below
the table is the batch size where the workload turns compute-bound on each
device. It rescales the traced operations to each batch (weights held fixed,
batch must be the leading dimension); for an exact answer pass a function
instead: `nc.what_if(lambda b: adapter.operations(model, (torch.randn(b, 1024),)),
hardware=[...], batch_size=[...])`. From the shell:
`neural-cost what-if bench.py:build|report.json|<hf-id>|--arch ... --hardware
A100,H100 --batch-size 1,8,32` (a `build(batch_size=...)` is re-traced per
batch). These are lower bounds, not runtime predictions: say so, quote the
coverage, and scale by the efficiency the measured run reached.

## Performance budgets in pytest

With `neural-cost[pytest]` installed, pytest loads a plugin. Mark a test
`@pytest.mark.perf_budget(max_ms=5, min_efficiency=0.3, min_coverage=0.9)` and
call the `nc_profile` fixture: `nc_profile(model, x)` runs `nc.profile`, returns
the report, and fails the test with the report printed when a budget is missed.
Other marker options: `tolerance=0.1` (noise allowance on `max_ms` and
`min_efficiency`), `repeats=`, `warmup=`, `device="cuda"` (skip when absent;
also `"gpu"`, `"mps"`, `"tpu"`, `"cpu"`) and `max_regression=`. Run
`pytest --perf-save DIR` to save each test's report, then
`pytest --perf-baseline DIR` to fail tests that got slower than
`--perf-max-regression` (default 10%) beyond the timing noise. Set
`min_coverage` whenever you set `min_efficiency`.

## Export to Perfetto, TensorBoard, W&B or MLflow

`report.save_chrome_trace("trace.json")` writes Chrome trace JSON for
https://ui.perfetto.dev: the measured median and every timed sample beside the
roofline bound and each operation's own bound (click a slice for its FLOPs,
bytes and regime). `report.log_to_tensorboard(writer_or_logdir, step)` writes
the scalars from `nc.report_metrics(report)` (`median_seconds`,
`lower_bound_seconds`, `efficiency`, `coverage`, `samples`, `relative_spread`,
...), the report text and the roofline chart. `report.log_to_wandb()` (active
run, or `run=`) and `report.log_to_mlflow()` log the same metrics, tag the run
with device, hardware, regime and coverage, and upload `report.json` (readable
by `neural-cost diff`), `trace.json` and `roofline.svg` as an artifact. Both
`GapAnalysis` and `PipelineReport` have these methods. Log `coverage` beside
`efficiency`.

## Interpreting the report

- **bound**: the fastest the modeled work could possibly run.
  **roofline efficiency** = bound / observed (100% = at the roofline).
- **memory-bound** (arithmetic intensity, FLOP/B, below the ridge point =
  peak FLOP/s / bandwidth): bytes moved dominate. Next steps are fusion
  (compare the fused bound in the report), bf16/fp16, fewer materialized
  intermediates, and larger batches to reuse weights.
- **compute-bound**: try faster kernels, tensor cores, lower precision, or
  more parallelism.
- **Low efficiency on small workloads** usually means dispatch/launch overhead
  rather than the math. Try larger batches, `jax.jit`, or fewer kernels.
  `attribute_gap(...)` splits the gap into components.
- The per-op table ranks operations by share of the lower bound. Use
  `sort="bytes"` to find where the traffic goes.

## Caveats you must check

Every warning, finding and error names its fix (for example `Rerun with
warmup=10, repeats=50`); apply it rather than working around it. When an adapter
fails to trace a model, the exception carries a note naming the inputs and, for
PyTorch, the module that raised.

1. **Coverage.** Only modeled operations count. Read the `coverage:` line,
   or `adapter.coverage.fraction` and `.unmodeled_primitives`. Below 90%,
   `render()` prints `WARNING: Low coverage`, and the bound and efficiency then
   describe only part of the workload. JAX models dense, conv, elementwise,
   reductions, gather/scatter, dynamic slices and control flow. Primitives such
   as `sort` and RNG (`threefry2x32`) are not modeled.
2. **Device.** Score a run against the device it ran on. `nc.profile`,
   `JaxAdapter().hardware()` and `detect_hardware(device=...)` handle this;
   the report's `hardware:` line names the spec. If the findings include
   `Device mismatch`, the efficiency is meaningless; fix the spec. Spec-sheet
   peaks are optimistic, so `adapter.calibrate()` shows the achievable peak.
3. **Loop trip counts.** Data-dependent `while` loops are counted once unless
   `trip_counts` or `default_trip_count` is given. Check `adapter.warnings`.
4. **Timing.** Use the adapter's `benchmark`, which waits for asynchronous
   JAX/CUDA/MPS work, and warm up so compilation is excluded.
5. **Attention masks.** Causal and sliding-window attention count only the
   visible (query, key) pairs, about half of `T²` for a causal prefill. This
   is detected from `is_causal` / `use_causal_mask` on fused attention. Explicit
   `attn_mask` tensors, and JAX attention written as `dot_general` plus `where`,
   count the full score matrix because that is what runs.

## Reporting rule

When you report results, always state:

- the device (`measurement.device`, `hardware.name` and `hardware.device_type`),
- the batch size and input shapes,
- the number of timed runs (`len(measurement.samples_seconds)`), that the
  figure is a median, and its spread (`measurement.relative_spread`, the
  interquartile range over the median). If `measurement.noise_warning()` is
  not `None` (spread above 10 %), say the timing is noisy and rerun with more
  warmup and repeats before drawing conclusions,
- for sub-millisecond workloads, whether samples were single calls or batched
  (`measurement.calls_per_sample`). If `measurement.sync_overhead_warning()`
  is not `None`, the median is mostly device-sync latency: rerun with
  `min_sample_seconds=1e-3` before quoting a roofline efficiency,
- **the coverage**. Never quote a roofline efficiency without saying how much
  of the workload it covers, e.g. "59% roofline efficiency over 100% of 257
  traced equations".
