---
title: "Framework adapters"
description: "What each adapter captures, its options, and the fields of a measurement."
---

An adapter turns a model or function into portable `Operation` records and times it.
All adapters are optional imports, each needing its framework's extra:

```python
from neural_cost.adapters import JaxAdapter, TensorFlowAdapter, TorchAdapter
```

```python
import torch
from neural_cost import estimate_model
from neural_cost.adapters import TorchAdapter

model = torch.nn.Sequential(torch.nn.Linear(128, 64), torch.nn.ReLU(), torch.nn.Linear(64, 10))
inputs = (torch.randn(16, 128),)
estimate = estimate_model(model, inputs, TorchAdapter())
measurement = TorchAdapter().benchmark(model, *inputs)
```

How the adapters time a run and read peak memory on each backend is explained in
[How runtime and memory are measured](../explanation/measurement.md). The operation
kinds they emit are listed in [Operations and captured layers](operations.md).

## Common methods

| Method | Returns |
|---|---|
| `operations(model, example_inputs)` | A list of `Operation` records. Afterwards, `adapter.coverage` holds a `Coverage` (PyTorch and JAX). |
| `benchmark(function, *args, warmup=3, repeats=10, min_sample_seconds=None)` | A `Measurement`. With `min_sample_seconds`, each sample times back-to-back calls until it lasts at least that long. |

## `TorchAdapter`

`TorchAdapter(use_profiler=True)`

Captures `Linear`, 1-D to 3-D (transposed) convolution and pooling, `Embedding`,
`RNN`, `GRU`, `LSTM`, `MultiheadAttention`, `LayerNorm` and `BatchNorm` modules through
forward hooks. With `use_profiler=False`, `benchmark` skips the extra
`torch.profiler` pass that collects event counts, per-op self time and CPU peak memory.

It also has `calibrate(device)` (size-dependent throughput curves, dispatch and sync
latency), `trace_kernels(model, inputs)` (every ATen kernel, including uncaptured ones),
`count_kernels`, `replay(ops, device)` (each operation timed alone at its exact shape)
and `trace`. [Attribute the gap](../how-to/attribution.md) shows them together.

## `TensorFlowAdapter`

`TensorFlowAdapter(trace_device_time=True)`

Captures the equivalent Keras layers. On accelerators, `trace_device_time=True` adds a
`tf.profiler` pass that fills `trace_device_time_seconds`.

## `JaxAdapter`

`JaxAdapter(parameter_argnums=None, *, trip_counts=None, default_trip_count=None, trace_device_time=True, fuse_elementwise=True)`

Traces `dot_general`, `conv_general_dilated`, elementwise, comparison and reduction
primitives, and indexing primitives (`gather`, `scatter*`, `dynamic_slice`,
`dynamic_update_slice`). Reductions count one FLOP per input element, and group and
layer norms lowered to reductions plus elementwise operations are traced in full.

| Option | Effect |
|---|---|
| `parameter_argnums` | Positional arguments that hold weights, for example `(0,)` for a Flax `apply`. Defaults to every argument after the first. Closed-over arrays are always treated as parameters. |
| `fuse_elementwise` | `True` merges elementwise chains, folds bias adds and collapses attention, to count traffic like the other adapters. `False` keeps one operation per primitive. |
| `trip_counts`, `default_trip_count` | Trip counts for `while_loop`s whose bounds aren't literals: `trip_counts[k]` for the `k`-th while loop in trace order, else `default_trip_count`. |
| `trace_device_time` | On accelerators, add a `jax.profiler` pass that fills `trace_device_time_seconds`. |

It recurses into `scan` (scaled by its static length), `cond` (most expensive branch)
and `while_loop`. A counted `while i < N` loop with literal bounds is inferred; for
data-dependent loops (tree search, environment rollouts) supply the trip count:

<!-- test: skip (fragment: needs your own search function) -->
```python
adapter = JaxAdapter(trip_counts={0: 16}, default_trip_count=8)
ops = adapter.operations(search_fn, (obs, params))
adapter.while_trip_counts  # [(16, "user"), (8, "default"), ...] in trace order
```

It also has `hardware()` and `calibrate(device)`; see
[Detect or measure hardware](../how-to/hardware.md#score-against-achievable-peaks-with-jax).

## `Measurement` fields

| Field | Meaning |
|---|---|
| `median_seconds` | Median of the timed samples |
| `samples_seconds` | Every timed sample |
| `min_seconds` | Fastest sample |
| `relative_spread` | Interquartile range of the samples divided by the median |
| `calls_per_sample` | Calls timed back to back in each sample (1 unless `min_sample_seconds` is set) |
| `sync_overhead_seconds` | One synchronized call minus the per-call time of back-to-back calls |
| `sync_overhead_ratio` | Sync overhead left in each per-call sample (`sync_overhead_seconds / calls_per_sample`), as a fraction of the median |
| `trace_device_time_seconds` | Time a device had a kernel running, from a profiler pass; `None` on CPUs |
| `trace_event_count` | Profiler events, when a profiler pass ran |
| `peak_memory_bytes`, `allocated_memory_bytes`, `reserved_memory_bytes` | Allocator figures; `None` where the backend reports none |
| `device` | The device the benchmark ran on |

`noise_warning()` returns a message when `relative_spread` exceeds 10%, and
`sync_overhead_warning()` when `sync_overhead_ratio` does.
`analyze_gap` adds both to its findings.

## Coverage

Bounds and efficiencies only describe the operations an adapter understood.
After `operations()`, `JaxAdapter` (jaxpr equations) and `TorchAdapter`
(executed leaf modules) record a `Coverage`. Pass it to `analyze_gap`, or use
`profile_model` + `analyze_model_gap`, which pass it for you:

<!-- test: skip (fragment: needs your own function) -->
```python
adapter = JaxAdapter()
ops = adapter.operations(fn, (obs, params))
gap = analyze_gap(estimate_operations(ops), adapter.benchmark(fn, obs, params),
                  hardware, operations=ops, coverage=adapter.coverage)
print(gap.render())
# Neural cost gap analysis
#   coverage: 41.2% of 340 equations modeled (unmodeled: sort x12, threefry2x32 x8, ...)
#   WARNING: Low coverage: only 41.2% of the traced equations were modeled; ...
```

`Coverage.unmodeled_primitives` lists skipped primitives by frequency, and
`unmodeled_output_bytes` sums their output sizes as a rough measure of the
traffic left out. The warning threshold defaults to 90%
(`analyze_gap(..., coverage_threshold=0.8)`).

## Per-operation breakdown

When `analyze_gap` receives `operations=`, `render()` includes a table of
the top operations. Choose how many rows (`top`) and the sort key
(`"share"` of the lower bound, `"bytes"` or `"flops"`). `JaxAdapter` prefixes
operation names with their name scope (`jax.named_scope`, Flax module
names), and `group_by_scope=True` sums each scope, which shows whether
normalization layers or convolutions drive the traffic:

<!-- test: skip (fragment: continues the example above) -->
```python
print(gap.render(top=5, group_by_scope=True))
#   top 5 of 6 scopes by share of lower bound:
#      #  operation                  kind         FLOPs        bytes   FLOP/B      bound   share  regime
#      1  model/block_0/Conv_0       conv2d       604.0 MFLOP  4.3 MB  139.11   1.116 ms   36.1%  compute
#      3  model/block_0/GroupNorm_0  elementwise  3.7 MFLOP   25.2 MB    0.15   0.369 ms   11.9%  memory
```

Group and layer norms lowered to reductions plus elementwise ops are traced in
full. Reductions count one FLOP per input element.

## Custom frameworks

Subclass `FrameworkAdapter` and implement `operations(model, example_inputs)`
to return portable `Operation` records.  The adapter can also override
`benchmark` to synchronize an accelerator or collect framework-specific memory
statistics.  This contract keeps model extraction separate from the framework-
independent estimator and analyzer.
