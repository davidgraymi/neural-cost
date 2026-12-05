---
title: "Published benchmark results"
description: "What a full benchmark run on an Apple M3 measured, and why some of its numbers look odd."
---

These are results from a full `python benchmarks/run.py`, with the anomalies explained.
How each case is measured is in [Benchmark suites and output](../reference/benchmark-suites.md);
to produce your own run, see [Run the benchmarks](../how-to/benchmarks.md).

## Apple M3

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
* `validation`: all 95 ran; see [Validation](../explanation/validation.md) for the scores.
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
