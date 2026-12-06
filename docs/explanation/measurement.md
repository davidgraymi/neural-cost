---
title: "How runtime and memory are measured"
description: "How each adapter times a run, reads peak memory and counts traffic, and why the warnings exist."
---

A roofline efficiency compares a bound with a measurement, so the measurement needs to
be as trustworthy as the bound. This page explains how the adapters take one. The
fields they return are listed in the [adapter reference](../reference/adapters.md#measurement-fields).

## Timing without a profiler

`benchmark` always times a loop with no profiler attached, because a profiler slows the
code it watches. Anything that needs a profiler runs in a separate, untimed pass
afterwards: event counts, per-op self time and CPU peak memory in PyTorch
(`torch.profiler`, skipped with `use_profiler=False`), and device time in JAX and
TensorFlow.

Each adapter waits for the device after every call, so a sample includes the work it
started: CUDA and MPS synchronization in PyTorch, blocking on every output
array for JAX's asynchronous dispatch, and `tf.test.experimental.sync_devices` in TensorFlow. On MPS,
PyTorch reports GPU time from `torch.mps.Event` pairs.

## Device time

On accelerators, the JAX and TensorFlow adapters run an extra pass under
`jax.profiler` or `tf.profiler` and report `trace_device_time_seconds`: the time each
device had a kernel running, with overlapping streams merged and idle gaps excluded.
The difference between it and the wall-clock median is time the device sat idle,
waiting on the host. CPU runs have no device timeline, so the field stays `None`.

## Noise and synchronization

A median from noisy samples makes any efficiency figure unreliable. Every
measurement reports `relative_spread`, the interquartile range divided by the median,
and above 10% `analyze_gap` adds a warning to its findings.

Each sample normally times one call plus a wait for the device: the latency of a
single invocation. For short kernels that wait dominates; on Apple MPS it is about
280 µs per call, against 6 µs for the kernel itself. So every adapter also measures
`sync_overhead_seconds`, one synchronized call minus the per-call time of
back-to-back calls, and warns when the part of it left in each sample is more than
10% of the median. Setting
`min_sample_seconds` times back-to-back calls until each sample lasts that long, and
divides by `calls_per_sample`; `attribute_gap` uses that to amortize the per-call
sync in its dispatch term.

## Peak memory

Each backend exposes different allocator statistics, so peak memory is read
differently on each:

- **PyTorch CUDA** reports the allocator's peak, current and reserved bytes.
- **PyTorch MPS** has no peak counter. The peak is sampled with
  `torch.mps.current_allocated_memory()` after every operation of one extra, untimed
  call. A compiled function runs eagerly there, so its figure is the eager peak.
  Reserved memory is the largest `driver_allocated_memory()` seen while timing.
- **PyTorch CPU** has no allocator statistics. The peak is the high-water mark of the
  profiler's allocation timeline plus the memory live before the first call: the
  tensor arguments and the parameters, gradients, buffers and optimizer state of the
  modules the function uses. Those are found in the function itself, its closure
  cells, the globals it names, `functools.partial` arguments and the instance of a
  bound method or callable object, so `lambda x: model(x)` counts the model's weights.
- **TensorFlow** returns the peak and current allocator bytes for the GPU holding the
  inputs. Its default CPU allocator keeps no statistics, so a CPU measurement has a
  peak only when the process starts with `TF_CPU_ALLOCATOR_USE_BFC=true`, which
  switches the CPU to the BFC allocator the GPU uses. That allocator can also change
  CPU timings: MobileNetV2 ran about 15% faster under it on an Apple M3.
- **JAX** uses the allocator peak when the warmup or timed calls raised it (GPU, TPU,
  jax-mps). Otherwise, and on the CPU, it uses the peak of XLA's compiled memory plan
  for jitted functions. Reserved memory is the allocator pool, never its capacity
  limit. The CPU backend has no allocator statistics, so an eager (not jitted) function
  on the CPU has no peak: compiling it to read XLA's plan would fuse away the
  intermediates eager mode keeps, and the process's resident set size can't see memory
  the allocator reuses after warmup.

Counters a backend reports as -1 are treated as unknown.

## Counting traffic at the same granularity

A PyTorch hook sees one `layernorm` module; a JAX trace sees the `reduce_sum`, `sub`
and `rsqrt` primitives that implement it. Counted one primitive at a time, JAX would
report far more memory traffic for the same model. So `JaxAdapter` counts traffic the
way XLA's loop fusion runs it:

- A chain of elementwise primitives connected by dataflow (LayerNorm, GELU, softmax)
  becomes one `elementwise` operation (`attrs["fused_ops"]`) that reads each outside
  input once and writes one result.
- A bias `add` after a matmul or convolution is folded into it.
- `q·kᵀ → softmax → ·v` with no parameter operands becomes one `attention` operation.

Fusion never crosses a `scan`, `while` or `cond`, and a chain is cut after any value
read elsewhere. [Check cross-framework consistency](../how-to/cross-framework.md)
shows how to confirm that adapters agree.
