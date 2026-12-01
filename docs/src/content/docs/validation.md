---
title: "Validation"
description: "Out-of-sample prediction error and lower-bound checks on real hardware."
section: "Reference"
order: 2
---

The `validation` benchmark suite runs a grid of MLP, CNN, LSTM and Transformer
workloads on every installed backend and writes its scores into the run's
`REPORT.md` (the per-workload rows are in `results.json` and `results.csv`). It scores three predictors,
and none of them is ever fit to the workload it predicts:

* **Zero-shot**: microbenchmark calibration only. It never sees a model runtime.
* **Op-replay**: each captured op is timed alone with synthetic tensors, then
  the times are composed. It never runs the model.
* **LOO fit**: a 4-parameter non-negative model
  (`T = c₀ + α·kernels + FLOPs/P + bytes/BW`), with each workload predicted
  by a fit on all the others.

It also checks that the roofline is a valid **lower bound**. Any measurement
faster than the bound would falsify the model.

Results on an Apple M3 MacBook Pro (8-core CPU, 10-core GPU, 16 GiB), run
[`20261130T234313Z-28daa39`](https://github.com/davidgraymi/neural-cost/tree/main/benchmarks/results/apple-m3/20261130T234313Z-28daa39) at neural-cost 0.20.0
([`REPORT.md`](https://github.com/davidgraymi/neural-cost/blob/main/benchmarks/results/apple-m3/20261130T234313Z-28daa39/REPORT.md),
[`results.json`](https://github.com/davidgraymi/neural-cost/blob/main/benchmarks/results/apple-m3/20261130T234313Z-28daa39/results.json),
[`results.csv`](https://github.com/davidgraymi/neural-cost/blob/main/benchmarks/results/apple-m3/20261130T234313Z-28daa39/results.csv)). Coverage: all 95 validation
workloads ran, none skipped or failed (TensorFlow has no MPS backend on macOS,
so it runs on the CPU only). Batch sizes are 1–128, depending on the workload;
fp32 inference. Each latency is the median of 40 timed samples after 15
warm-up runs; the spread column is the range of the per-workload coefficient of
variation over those 40 samples. TensorFlow has no calibration, so only the
LOO fit applies.

| Backend | Workloads | Bound violations | Timing CV | Zero-shot MAPE (median) | Op-replay MAPE (median) | LOO fit MAPE (median) | Rank corr. (best predictor) |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager, CPU | 23 | 0 | 0.2–3.1% | 62% (67%) | **24% (17%)** | 51% (52%) | 0.987 |
| PyTorch eager, MPS | 23 | 0 | 0.6–4.3% | 64% (20%) | 57% (16%) | **41% (24%)** | 0.945 |
| JAX jit, CPU | 13 | 0 | 0.5–6.8% | **45% (29%)** | n/a | 67% (40%) | 0.989 |
| JAX jit, MPS | 13 | 0 | 0.5–11.9% | 20% (13%) | n/a | **18% (15%)** | 0.956 |
| TensorFlow graph, CPU | 23 | 0 | 0.4–4.4% | n/a | n/a | **22% (22%)** | 0.954 |

What this shows, and what it doesn't. The bound was never violated in the 95
workloads, and it is far from tight: across all 95, the median workload runs at
7–24% of the roofline, depending on the backend. The best predictor ranks
workloads correctly (Spearman ρ 0.945–0.989), but its error is still large:
a mean absolute error of 18–45% and a median of 15–29%. On MPS the means sit
well above the medians because a few workloads are predicted badly; op-replay
on PyTorch MPS, for example, has a 16% median error and a 57% mean. Composition
effects that only appear when ops run together are what the `residual`
component isolates. The report contains every per-workload number. The
archived `apple-m3/VALIDATION_REPORT.md` ran older code with different
settings, so its numbers are not comparable with these. Run it on your
hardware with:

```bash
python benchmarks/run.py --suites validation
```

Building the validation harness surfaced and fixed real bugs: weights were
double-counted in linear/conv traffic, the FX adapter silently dropped
RNN/LSTM/attention layers, and Keras parameter counts included BatchNorm
moving statistics. Recurrent layers also used to be recorded as one big GEMM
instead of T sequential ones. These caused the up-to-6× cross-framework FLOP
discrepancies earlier versions of this README showed.
