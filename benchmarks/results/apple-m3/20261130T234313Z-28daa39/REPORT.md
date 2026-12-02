# neural-cost benchmark report

|  |  |
| --- | --- |
| Run | `20261130T234313Z-28daa39` |
| Date | 2026-11-30 23:43:13 UTC → 01:13:41 UTC (90.5 min) |
| Code | neural-cost 0.20.0 · `28daa395e8aacf08c9bce0871cb9769c9c9458de` (clean) · v0.20.0-4-g28daa39 · branch `main` |
| OS | macOS 27.2.1 · macOS-27.2.1-arm64-arm-64bit-Mach-O |
| CPU | Apple M3 · 8 cores / 8 threads · 16.0 GiB RAM |
| Python | CPython 3.13.18 |
| Packages | torch 2.15.0 · jax 0.11.2 · jaxlib 0.11.2 · jax-mps 0.11.1 · tensorflow 2.21.0 · keras 3.15.1 · numpy 2.5.5 |
| Command | `python benchmarks/run.py` |
| Settings | warmup 15 · repeats 40 · warm-up ≥ 0.25 s · min sample 1.0 ms · seed 0 · scale standard · precision fp32 · mode inference · model batches [1, 4, 16, 64] |

## Devices

| Device | Name | Peak | Bandwidth | Measured on device | Ridge (FLOP/B) | Memory budget | Spec source | Frameworks |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `cpu` | Apple M3 | 2.43 TFLOP/s | 100.00 GB/s | – | 24.3 | 12.8 GiB | CPU estimate (8 cores, Apple NEON/AMX table [FP32]) + NumPy STREAM triad | JAX (cpu), TensorFlow (/CPU:0), PyTorch (cpu) |
| `mps` | Apple M3 | 3.60 TFLOP/s | 100.00 GB/s | – | 36.0 | 11.8 GiB | Apple Silicon table (Apple M3 (10-core GPU)) [FP32] + NumPy STREAM triad | JAX (mps), PyTorch (mps) |

## Coverage

| Suite | Framework | Device | ok | skipped | unsupported | error | Peak memory | Note |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| models | PyTorch | `cpu` | 28 | 4 | 0 | 0 | 28/28 |  |
| models | JAX | `cpu` | 22 | 10 | 0 | 0 | 11/22 |  |
| models | TensorFlow | `cpu` | 28 | 4 | 0 | 0 | 0/28 |  |
| models | PyTorch | `mps` | 28 | 4 | 0 | 0 | 0/28 |  |
| models | JAX | `mps` | 22 | 10 | 0 | 0 | 0/22 |  |
| models | TensorFlow | `mps` | 0 | 0 | 0 | 0 | – | skipped: TensorFlow cannot use the mps device (tensorflow-metal is unmaintained, so TensorFlow runs on the CPU on macOS) |
| llm | PyTorch | `cpu` | 26 | 0 | 0 | 0 | 26/26 |  |
| llm | JAX | `cpu` | 0 | 0 | 0 | 0 | – | unsupported: the llm suite has no JAX implementation |
| llm | TensorFlow | `cpu` | 0 | 0 | 0 | 0 | – | unsupported: the llm suite has no TensorFlow implementation |
| llm | PyTorch | `mps` | 26 | 0 | 0 | 0 | 0/26 |  |
| llm | JAX | `mps` | 0 | 0 | 0 | 0 | – | unsupported: the llm suite has no JAX implementation |
| llm | TensorFlow | `mps` | 0 | 0 | 0 | 0 | – | unsupported: the llm suite has no TensorFlow implementation |
| validation | PyTorch | `cpu` | 23 | 0 | 0 | 0 | 23/23 |  |
| validation | JAX | `cpu` | 13 | 0 | 0 | 0 | 13/13 |  |
| validation | TensorFlow | `cpu` | 23 | 0 | 0 | 0 | 0/23 |  |
| validation | PyTorch | `mps` | 23 | 0 | 0 | 0 | 0/23 |  |
| validation | JAX | `mps` | 13 | 0 | 0 | 0 | 0/13 |  |
| validation | TensorFlow | `mps` | 0 | 0 | 0 | 0 | – | skipped: TensorFlow cannot use the mps device (tensorflow-metal is unmaintained, so TensorFlow runs on the CPU on macOS) |

*Peak memory* counts the `ok` cases with a measured `peak_allocated_bytes`. An empty value in `results.csv` means not measured, not zero.

## Figures

![Roofline](figures/roofline.png)

![Latency vs batch (models)](figures/models_batch_scaling.png)

## Notes

### PyTorch ConvNeXt on the CPU ([#120](https://github.com/davidgraymi/neural-cost/issues/120))

The 14× slowdown from batch 4 to batch 16 and the 2–3× `torch.compile`
regression both come from PyTorch, not from the benchmark. They are left in the
results as measured.

The macOS arm64 torch 2.15.0 wheel is built without oneDNN (`USE_MKLDNN=OFF`),
so PyTorch has no CPU kernel for the 7×7 depthwise convolution. It runs a
grouped convolution as one convolution per channel: 6,624 calls per forward
pass for this ConvNeXt, plus 40 ungrouped ones.

* **Batch 4 → 16 cliff.** Below batch 16 each per-channel call uses
  `_slow_conv2d_forward` (im2col + Accelerate GEMM). From batch 16, PyTorch's
  heuristic sends them to NNPACK, which is about 3× slower for these
  single-channel 7×7 convolutions. Profiled eager on an Apple M1 (16 GiB, torch
  2.15.0, median of 5): 192, 416, 824 and 4,264 ms at batch 1, 4, 8 and 16.
  NNPACK is 96% of the batch-16 time. With
  `torch.backends.nnpack.flags(enabled=False)`, batch 16 takes 1,265 ms, in
  line with the smaller batches. Batch 8 scales linearly, so memory pressure
  is not the cause.
* **`torch.compile` regression.** Inductor leaves every convolution to
  `extern_kernels.convolution` (the same aten path as eager). Its layout
  optimization converts them to `channels_last`, which is slower on that path:
  eager `channels_last` takes 366 ms at batch 1, against 363 ms compiled and
  192 ms eager. With `torch._inductor.config.layout_optimization = False`,
  compiled matches eager (188 ms at batch 1, 609 ms at batch 4). At batch 16
  both variants are dominated by NNPACK, hence the 0.98× ratio.

Builds with oneDNN (for example Linux x86-64 wheels) can use its grouped
convolution instead, so these numbers may not carry over to them; that was not
measured here.

## Summaries

### Compiled vs eager (eager median ÷ compiled median; above 1× compiling helps)

| Suite | Device | Framework | Workload | Batch | Speedup |
| --- | --- | --- | --- | --- | ---: |
| models | `cpu` | PyTorch | ConvNeXt | 1 | 0.48× |
| models | `cpu` | PyTorch | ConvNeXt | 4 | 0.36× |
| models | `cpu` | PyTorch | ConvNeXt | 16 | 0.98× |
| models | `cpu` | PyTorch | FF DNN | 1 | 0.95× |
| models | `cpu` | PyTorch | FF DNN | 4 | 0.98× |
| models | `cpu` | PyTorch | FF DNN | 16 | 0.99× |
| models | `cpu` | PyTorch | FF DNN | 64 | 0.97× |
| models | `cpu` | PyTorch | Transformer | 1 | 1.01× |
| models | `cpu` | PyTorch | Transformer | 4 | 1.01× |
| models | `cpu` | PyTorch | Transformer | 16 | 0.94× |
| models | `cpu` | PyTorch | ViT | 1 | 1.05× |
| models | `cpu` | PyTorch | ViT | 4 | 1.06× |
| models | `cpu` | PyTorch | ViT | 16 | 1.03× |
| models | `cpu` | PyTorch | ViT | 64 | 1.03× |
| models | `cpu` | JAX | ConvNeXt | 1 | 1.34× |
| models | `cpu` | JAX | ConvNeXt | 4 | 1.31× |
| models | `cpu` | JAX | FF DNN | 1 | 1.08× |
| models | `cpu` | JAX | FF DNN | 4 | 1.04× |
| models | `cpu` | JAX | FF DNN | 16 | 1.05× |
| models | `cpu` | JAX | FF DNN | 64 | 1.06× |
| models | `cpu` | JAX | Transformer | 1 | 1.17× |
| models | `cpu` | JAX | Transformer | 4 | 1.18× |
| models | `cpu` | JAX | ViT | 1 | 1.30× |
| models | `cpu` | JAX | ViT | 4 | 1.26× |
| models | `cpu` | JAX | ViT | 16 | 1.23× |
| models | `cpu` | TensorFlow | ConvNeXt | 1 | 1.10× |
| models | `cpu` | TensorFlow | ConvNeXt | 4 | 0.57× |
| models | `cpu` | TensorFlow | ConvNeXt | 16 | 0.48× |
| models | `cpu` | TensorFlow | FF DNN | 1 | 2.08× |
| models | `cpu` | TensorFlow | FF DNN | 4 | 3.00× |
| models | `cpu` | TensorFlow | FF DNN | 16 | 2.05× |
| models | `cpu` | TensorFlow | FF DNN | 64 | 1.59× |
| models | `cpu` | TensorFlow | Transformer | 1 | 1.53× |
| models | `cpu` | TensorFlow | Transformer | 4 | 1.29× |
| models | `cpu` | TensorFlow | Transformer | 16 | 1.19× |
| models | `cpu` | TensorFlow | ViT | 1 | 3.55× |
| models | `cpu` | TensorFlow | ViT | 4 | 2.30× |
| models | `cpu` | TensorFlow | ViT | 16 | 1.75× |
| models | `cpu` | TensorFlow | ViT | 64 | 1.58× |
| models | `mps` | PyTorch | ConvNeXt | 1 | 1.01× |
| models | `mps` | PyTorch | ConvNeXt | 4 | 1.00× |
| models | `mps` | PyTorch | ConvNeXt | 16 | 1.00× |
| models | `mps` | PyTorch | FF DNN | 1 | 1.02× |
| models | `mps` | PyTorch | FF DNN | 4 | 1.01× |
| models | `mps` | PyTorch | FF DNN | 16 | 1.00× |
| models | `mps` | PyTorch | FF DNN | 64 | 1.04× |
| models | `mps` | PyTorch | Transformer | 1 | 1.03× |
| models | `mps` | PyTorch | Transformer | 4 | 1.01× |
| models | `mps` | PyTorch | Transformer | 16 | 1.02× |
| models | `mps` | PyTorch | ViT | 1 | 1.08× |
| models | `mps` | PyTorch | ViT | 4 | 1.15× |
| models | `mps` | PyTorch | ViT | 16 | 1.13× |
| models | `mps` | PyTorch | ViT | 64 | 1.13× |
| models | `mps` | JAX | ConvNeXt | 1 | 5.95× |
| models | `mps` | JAX | ConvNeXt | 4 | 2.42× |
| models | `mps` | JAX | FF DNN | 1 | 6.22× |
| models | `mps` | JAX | FF DNN | 4 | 6.03× |
| models | `mps` | JAX | FF DNN | 16 | 5.73× |
| models | `mps` | JAX | FF DNN | 64 | 4.39× |
| models | `mps` | JAX | Transformer | 1 | 3.71× |
| models | `mps` | JAX | Transformer | 4 | 2.07× |
| models | `mps` | JAX | ViT | 1 | 9.22× |
| models | `mps` | JAX | ViT | 4 | 4.68× |
| models | `mps` | JAX | ViT | 16 | 2.35× |
| llm | `cpu` | PyTorch | decode L=128 | 1 | 0.78× |
| llm | `cpu` | PyTorch | decode L=2048 | 1 | 0.94× |
| llm | `cpu` | PyTorch | decode L=512 | 1 | 0.83× |
| llm | `cpu` | PyTorch | moe-decode | 1 | 0.97× |
| llm | `cpu` | PyTorch | paged-decode L=128 | 1 | 0.78× |
| llm | `cpu` | PyTorch | paged-decode L=2048 | 1 | 0.97× |
| llm | `cpu` | PyTorch | paged-decode L=512 | 1 | 0.87× |
| llm | `cpu` | PyTorch | prefill L=128 | 1 | 0.96× |
| llm | `cpu` | PyTorch | prefill L=2048 | 1 | 1.02× |
| llm | `cpu` | PyTorch | prefill L=512 | 1 | 1.11× |
| llm | `cpu` | PyTorch | spec-draft L=128 gamma=4 | 1 | 0.89× |
| llm | `cpu` | PyTorch | spec-target L=128 gamma=4 | 1 | 0.73× |
| llm | `cpu` | PyTorch | spec-verify L=128 gamma=4 | 1 | 0.82× |
| llm | `mps` | PyTorch | decode L=128 | 1 | 0.86× |
| llm | `mps` | PyTorch | decode L=2048 | 1 | 0.98× |
| llm | `mps` | PyTorch | decode L=512 | 1 | 0.95× |
| llm | `mps` | PyTorch | moe-decode | 1 | 0.99× |
| llm | `mps` | PyTorch | paged-decode L=128 | 1 | 0.85× |
| llm | `mps` | PyTorch | paged-decode L=2048 | 1 | 0.98× |
| llm | `mps` | PyTorch | paged-decode L=512 | 1 | 0.96× |
| llm | `mps` | PyTorch | prefill L=128 | 1 | 0.97× |
| llm | `mps` | PyTorch | prefill L=2048 | 1 | 0.99× |
| llm | `mps` | PyTorch | prefill L=512 | 1 | 1.00× |
| llm | `mps` | PyTorch | spec-draft L=128 gamma=4 | 1 | 0.72× |
| llm | `mps` | PyTorch | spec-target L=128 gamma=4 | 1 | 0.67× |
| llm | `mps` | PyTorch | spec-verify L=128 gamma=4 | 1 | 0.79× |

### Accelerator vs CPU crossover (`models`, fastest variant on each device)

| Framework | Workload | Accelerator | First batch faster than CPU | Speedup there | All batches (CPU ÷ accelerator) |
| --- | --- | --- | ---: | ---: | --- |
| PyTorch | ConvNeXt | `mps` | B=1 | 9.16× | B=1: 9.16×, B=4: 7.22×, B=16: 28.76× |
| PyTorch | FF DNN | `mps` | B=1 | 1.07× | B=1: 1.07×, B=4: 2.56×, B=16: 2.44×, B=64: 2.69× |
| PyTorch | Transformer | `mps` | B=1 | 2.46× | B=1: 2.46×, B=4: 2.49×, B=16: 2.35× |
| PyTorch | ViT | `mps` | B=1 | 1.45× | B=1: 1.45×, B=4: 1.70×, B=16: 2.28×, B=64: 2.83× |
| JAX | ConvNeXt | `mps` | B=1 | 3.65× | B=1: 3.65×, B=4: 3.02× |
| JAX | FF DNN | `mps` | B=1 | 1.10× | B=1: 1.10×, B=4: 2.39×, B=16: 2.93×, B=64: 3.68× |
| JAX | Transformer | `mps` | B=1 | 3.25× | B=1: 3.25×, B=4: 3.22× |
| JAX | ViT | `mps` | B=1 | 2.40× | B=1: 2.40×, B=4: 2.41×, B=16: 2.36× |

### Validation (lower-bound validity and prediction error)

| Framework | Device | Bound violations | Tightness (median) | Zero-shot MAPE | Op-replay MAPE | LOO fit MAPE | Roofline-only MAPE | LOO rank corr. |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PyTorch | `cpu` | 0 | 0.13 | 61.7% | 24.2% | 51.2% | 85.1% | 0.94 |
| JAX | `cpu` | 0 | 0.14 | 44.7% | – | 67.1% | 85.7% | 0.95 |
| TensorFlow | `cpu` | 0 | 0.07 | – | – | 21.9% | 91.4% | 0.95 |
| PyTorch | `mps` | 0 | 0.24 | 63.8% | 57.4% | 40.8% | 74.5% | 0.94 |
| JAX | `mps` | 0 | 0.21 | 20.3% | – | 17.5% | 72.5% | 0.96 |

### Speculative decoding (from the `spec-*` kernels)

| Framework | Device | Variant | Setting | Draft/target step | ms/token (speculative) | ms/token (plain) | Speedup | Break-even alpha |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| PyTorch | `cpu` | eager | gamma=4, alpha=0.7 | – | 0.042 | 0.021 | 0.49× | – |
| PyTorch | `cpu` | compiled | gamma=4, alpha=0.7 | – | 0.049 | 0.028 | 0.58× | 0.98 |
| PyTorch | `mps` | eager | gamma=4, alpha=0.7 | – | 0.030 | 0.021 | 0.69× | 0.89 |
| PyTorch | `mps` | compiled | gamma=4, alpha=0.7 | – | 0.040 | 0.031 | 0.77× | 0.84 |

## Results: `models`

### `cpu`

| Workload | Batch | Framework | Variant | Median ms | CV % | p95 ms | Throughput /s | GFLOP/s | GB/s | Roofline eff. | Bound |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| ConvNeXt | 1 | PyTorch | eager | 110.340 | 0.2 | 110.870 | 9.1 | 81.0 | 3.1 | 3.3% | compute |
| ConvNeXt | 1 | PyTorch | compiled | 231.582 | 0.8 | 236.462 | 4.3 | 38.6 | 1.5 | 1.6% | compute |
| ConvNeXt | 1 | JAX | eager | 82.542 | 1.7 | 85.454 | 12.1 | 108.8 | 10.0 | 10.0% | memory |
| ConvNeXt | 1 | JAX | compiled | 61.649 | 1.7 | 63.446 | 16.2 | 145.7 | 13.4 | 13.4% | memory |
| ConvNeXt | 1 | TensorFlow | eager | 90.073 | 0.5 | 91.397 | 11.1 | 99.2 | 3.5 | 4.1% | compute |
| ConvNeXt | 1 | TensorFlow | compiled | 81.604 | 2.4 | 85.638 | 12.3 | 109.5 | 3.8 | 4.5% | compute |
| ConvNeXt | 4 | PyTorch | eager | 248.785 | 6.0 | 250.684 | 16.1 | 143.7 | 4.1 | 5.9% | compute |
| ConvNeXt | 4 | PyTorch | compiled | 683.491 | 1.2 | 702.327 | 5.9 | 52.3 | 1.5 | 2.2% | compute |
| ConvNeXt | 4 | JAX | eager | 268.770 | 0.9 | 273.871 | 14.9 | 133.7 | 11.1 | 11.1% | memory |
| ConvNeXt | 4 | JAX | compiled | 205.597 | 1.9 | 211.381 | 19.5 | 174.8 | 14.5 | 14.5% | memory |
| ConvNeXt | 4 | TensorFlow | eager | 176.220 | 0.3 | 177.555 | 22.7 | 202.8 | 5.2 | 8.4% | compute |
| ConvNeXt | 4 | TensorFlow | compiled | 311.065 | 1.1 | 320.172 | 12.9 | 114.9 | 2.9 | 4.7% | compute |
| ConvNeXt | 16 | PyTorch | eager | 3,419.330 | 0.4 | 3,460.030 | 4.7 | 41.8 | 1.1 | 1.7% | compute |
| ConvNeXt | 16 | PyTorch | compiled | 3,474.390 | 0.5 | 3,533.240 | 4.6 | 41.1 | 1.1 | 1.7% | compute |
| ConvNeXt | 16 | TensorFlow | eager | 587.091 | 0.8 | 606.341 | 27.3 | 243.5 | 5.7 | 10.0% | compute |
| ConvNeXt | 16 | TensorFlow | compiled | 1,234.300 | 0.8 | 1,262.630 | 13.0 | 115.8 | 2.7 | 4.8% | compute |
| FF DNN | 1 | PyTorch | eager | 1.553 | 0.2 | 1.559 | 644.1 | 32.5 | 65.1 | 65.1% | memory |
| FF DNN | 1 | PyTorch | compiled | 1.633 | 0.2 | 1.644 | 612.3 | 30.9 | 61.9 | 61.9% | memory |
| FF DNN | 1 | JAX | eager | 1.794 | 10.7 | 2.244 | 557.5 | 28.1 | 56.8 | 56.8% | memory |
| FF DNN | 1 | JAX | compiled | 1.658 | 10.8 | 2.016 | 603.1 | 30.4 | 61.4 | 61.4% | memory |
| FF DNN | 1 | TensorFlow | eager | 5.309 | 4.7 | 5.906 | 188.4 | 9.5 | 19.0 | 19.0% | memory |
| FF DNN | 1 | TensorFlow | compiled | 2.556 | 1.6 | 2.658 | 391.3 | 19.7 | 39.5 | 39.5% | memory |
| FF DNN | 4 | PyTorch | eager | 3.977 | 0.6 | 4.010 | 1,005.9 | 50.7 | 25.6 | 25.6% | memory |
| FF DNN | 4 | PyTorch | compiled | 4.049 | 2.9 | 4.443 | 988.0 | 49.8 | 25.1 | 25.1% | memory |
| FF DNN | 4 | JAX | eager | 4.102 | 1.8 | 4.290 | 975.1 | 49.2 | 25.5 | 25.5% | memory |
| FF DNN | 4 | JAX | compiled | 3.927 | 1.8 | 4.122 | 1,018.7 | 51.4 | 26.7 | 26.7% | memory |
| FF DNN | 4 | TensorFlow | eager | 8.581 | 0.9 | 8.788 | 466.2 | 23.5 | 11.9 | 11.9% | memory |
| FF DNN | 4 | TensorFlow | compiled | 2.862 | 1.5 | 2.948 | 1,397.6 | 70.4 | 35.5 | 35.5% | memory |
| FF DNN | 16 | PyTorch | eager | 4.076 | 0.4 | 4.110 | 3,925.6 | 197.9 | 25.6 | 25.6% | memory |
| FF DNN | 16 | PyTorch | compiled | 4.103 | 0.6 | 4.163 | 3,899.5 | 196.6 | 25.4 | 25.4% | memory |
| FF DNN | 16 | JAX | eager | 5.436 | 4.0 | 6.248 | 2,943.4 | 148.6 | 21.5 | 21.5% | memory |
| FF DNN | 16 | JAX | compiled | 5.183 | 4.0 | 5.951 | 3,087.2 | 155.8 | 22.5 | 22.5% | memory |
| FF DNN | 16 | TensorFlow | eager | 8.449 | 0.9 | 8.592 | 1,893.7 | 95.5 | 12.4 | 12.4% | memory |
| FF DNN | 16 | TensorFlow | compiled | 4.123 | 1.7 | 4.359 | 3,881.0 | 195.6 | 25.3 | 25.3% | memory |
| FF DNN | 64 | PyTorch | eager | 5.486 | 1.0 | 5.612 | 11,666.9 | 588.1 | 21.0 | 24.2% | compute |
| FF DNN | 64 | PyTorch | compiled | 5.672 | 0.3 | 5.719 | 11,283.3 | 568.8 | 20.3 | 23.4% | compute |
| FF DNN | 64 | JAX | eager | 10.116 | 1.0 | 10.408 | 6,326.6 | 319.3 | 16.3 | 16.3% | memory |
| FF DNN | 64 | JAX | compiled | 9.533 | 1.7 | 10.051 | 6,713.9 | 338.9 | 17.3 | 17.3% | memory |
| FF DNN | 64 | TensorFlow | eager | 13.660 | 0.7 | 13.877 | 4,685.3 | 236.2 | 8.4 | 9.7% | compute |
| FF DNN | 64 | TensorFlow | compiled | 8.598 | 2.8 | 9.343 | 7,443.2 | 375.2 | 13.4 | 15.5% | compute |
| Transformer | 1 | PyTorch | eager | 56.536 | 0.5 | 57.179 | 17.7 | 857.0 | 9.7 | 35.3% | compute |
| Transformer | 1 | PyTorch | compiled | 55.979 | 0.7 | 56.876 | 17.9 | 865.5 | 9.8 | 35.7% | compute |
| Transformer | 1 | JAX | eager | 119.475 | 0.9 | 122.492 | 8.4 | 406.1 | 10.3 | 16.7% | compute |
| Transformer | 1 | JAX | compiled | 101.917 | 1.0 | 104.730 | 9.8 | 476.1 | 12.1 | 19.6% | compute |
| Transformer | 1 | TensorFlow | eager | 162.199 | 0.9 | 166.045 | 6.2 | 298.7 | 2.5 | 12.3% | compute |
| Transformer | 1 | TensorFlow | compiled | 105.689 | 1.3 | 109.183 | 9.5 | 458.4 | 3.8 | 18.9% | compute |
| Transformer | 4 | PyTorch | eager | 211.432 | 0.5 | 214.576 | 18.9 | 916.7 | 8.0 | 37.8% | compute |
| Transformer | 4 | PyTorch | compiled | 210.082 | 0.2 | 211.092 | 19.0 | 922.5 | 8.1 | 38.0% | compute |
| Transformer | 4 | JAX | eager | 467.409 | 2.2 | 489.551 | 8.6 | 415.2 | 9.5 | 17.1% | compute |
| Transformer | 4 | JAX | compiled | 396.068 | 1.0 | 410.821 | 10.1 | 490.0 | 11.2 | 20.2% | compute |
| Transformer | 4 | TensorFlow | eager | 544.695 | 1.0 | 562.414 | 7.3 | 355.8 | 2.0 | 14.7% | compute |
| Transformer | 4 | TensorFlow | compiled | 423.075 | 1.0 | 438.586 | 9.5 | 458.1 | 2.6 | 18.9% | compute |
| Transformer | 16 | PyTorch | eager | 778.224 | 1.7 | 818.500 | 20.6 | 996.2 | 8.0 | 41.1% | compute |
| Transformer | 16 | PyTorch | compiled | 825.761 | 1.2 | 862.913 | 19.4 | 938.8 | 7.6 | 38.7% | compute |
| Transformer | 16 | TensorFlow | eager | 2,074.980 | 0.5 | 2,104.460 | 7.7 | 373.6 | 1.9 | 15.4% | compute |
| Transformer | 16 | TensorFlow | compiled | 1,737.320 | 2.7 | 1,936.190 | 9.2 | 446.2 | 2.2 | 18.4% | compute |
| ViT | 1 | PyTorch | eager | 7.088 | 0.7 | 7.224 | 141.1 | 655.5 | 16.7 | 27.0% | compute |
| ViT | 1 | PyTorch | compiled | 6.749 | 2.3 | 7.256 | 148.2 | 688.4 | 17.6 | 28.4% | compute |
| ViT | 1 | JAX | eager | 17.291 | 0.6 | 17.474 | 57.8 | 269.4 | 14.4 | 14.4% | memory |
| ViT | 1 | JAX | compiled | 13.277 | 0.9 | 13.589 | 75.3 | 350.9 | 18.8 | 18.8% | memory |
| ViT | 1 | TensorFlow | eager | 49.239 | 0.6 | 49.992 | 20.3 | 94.3 | 1.8 | 3.9% | compute |
| ViT | 1 | TensorFlow | compiled | 13.854 | 1.0 | 14.040 | 72.2 | 335.3 | 6.4 | 13.8% | compute |
| ViT | 4 | PyTorch | eager | 20.973 | 0.8 | 21.314 | 190.7 | 886.1 | 16.3 | 36.5% | compute |
| ViT | 4 | PyTorch | compiled | 19.731 | 1.9 | 19.981 | 202.7 | 941.9 | 17.3 | 38.8% | compute |
| ViT | 4 | JAX | eager | 52.609 | 1.2 | 55.062 | 76.0 | 354.2 | 16.5 | 16.5% | memory |
| ViT | 4 | JAX | compiled | 41.808 | 1.2 | 43.723 | 95.7 | 445.7 | 20.7 | 20.7% | memory |
| ViT | 4 | TensorFlow | eager | 101.208 | 0.5 | 102.565 | 39.5 | 183.6 | 2.2 | 7.6% | compute |
| ViT | 4 | TensorFlow | compiled | 43.950 | 1.1 | 45.568 | 91.0 | 422.8 | 5.1 | 17.4% | compute |
| ViT | 16 | PyTorch | eager | 94.588 | 1.8 | 99.021 | 169.2 | 785.9 | 13.0 | 32.4% | compute |
| ViT | 16 | PyTorch | compiled | 91.536 | 1.8 | 95.653 | 174.8 | 812.1 | 13.5 | 33.5% | compute |
| ViT | 16 | JAX | eager | 199.413 | 0.8 | 202.942 | 80.2 | 373.8 | 16.7 | 16.7% | memory |
| ViT | 16 | JAX | compiled | 162.231 | 1.0 | 165.799 | 98.6 | 459.5 | 20.5 | 20.5% | memory |
| ViT | 16 | TensorFlow | eager | 294.597 | 1.6 | 306.414 | 54.3 | 252.3 | 2.6 | 10.4% | compute |
| ViT | 16 | TensorFlow | compiled | 168.802 | 0.8 | 172.242 | 94.8 | 440.3 | 4.5 | 18.2% | compute |
| ViT | 64 | PyTorch | eager | 443.860 | 3.1 | 481.011 | 144.2 | 669.9 | 10.8 | 27.6% | compute |
| ViT | 64 | PyTorch | compiled | 432.946 | 1.2 | 444.362 | 147.8 | 686.8 | 11.1 | 28.3% | compute |
| ViT | 64 | TensorFlow | eager | 1,100.950 | 0.6 | 1,123.830 | 58.1 | 270.0 | 2.7 | 11.1% | compute |
| ViT | 64 | TensorFlow | compiled | 698.555 | 0.9 | 722.121 | 91.6 | 425.6 | 4.2 | 17.5% | compute |

<details><summary>18 not measured</summary>

- ConvNeXt · JAX · eager · B=16: **skipped**, needs ~14.8 GiB with allocator overhead, budget 12.8 GiB
- ConvNeXt · JAX · compiled · B=16: **skipped**, needs ~14.8 GiB with allocator overhead, budget 12.8 GiB
- ConvNeXt · PyTorch · eager · B=64: **skipped**, needs ~19.7 GiB with allocator overhead, budget 12.8 GiB
- ConvNeXt · PyTorch · compiled · B=64: **skipped**, needs ~19.7 GiB with allocator overhead, budget 12.8 GiB
- ConvNeXt · JAX · eager · B=64: **skipped**, batch 16 already exceeds the memory budget
- ConvNeXt · JAX · compiled · B=64: **skipped**, batch 16 already exceeds the memory budget
- ConvNeXt · TensorFlow · eager · B=64: **skipped**, needs ~18.2 GiB with allocator overhead, budget 12.8 GiB
- ConvNeXt · TensorFlow · compiled · B=64: **skipped**, needs ~18.2 GiB with allocator overhead, budget 12.8 GiB
- Transformer · JAX · eager · B=16: **skipped**, needs ~21.6 GiB with allocator overhead, budget 12.8 GiB
- Transformer · JAX · compiled · B=16: **skipped**, needs ~21.6 GiB with allocator overhead, budget 12.8 GiB
- Transformer · PyTorch · eager · B=64: **skipped**, needs ~31.1 GiB with allocator overhead, budget 12.8 GiB
- Transformer · PyTorch · compiled · B=64: **skipped**, needs ~31.1 GiB with allocator overhead, budget 12.8 GiB
- Transformer · JAX · eager · B=64: **skipped**, batch 16 already exceeds the memory budget
- Transformer · JAX · compiled · B=64: **skipped**, batch 16 already exceeds the memory budget
- Transformer · TensorFlow · eager · B=64: **skipped**, needs ~21.0 GiB with allocator overhead, budget 12.8 GiB
- Transformer · TensorFlow · compiled · B=64: **skipped**, needs ~21.0 GiB with allocator overhead, budget 12.8 GiB
- ViT · JAX · eager · B=64: **skipped**, needs ~16.4 GiB with allocator overhead, budget 12.8 GiB
- ViT · JAX · compiled · B=64: **skipped**, needs ~16.4 GiB with allocator overhead, budget 12.8 GiB

</details>

### `mps`

| Workload | Batch | Framework | Variant | Median ms | CV % | p95 ms | Throughput /s | GFLOP/s | GB/s | Roofline eff. | Bound |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| ConvNeXt | 1 | PyTorch | eager | 12.150 | 0.4 | 12.260 | 82.3 | 735.4 | 27.8 | 27.8% | memory |
| ConvNeXt | 1 | PyTorch | compiled | 12.052 | 0.5 | 12.235 | 83.0 | 741.4 | 28.0 | 28.0% | memory |
| ConvNeXt | 1 | JAX | eager | 100.577 | 3.4 | 102.928 | 9.9 | 89.3 | 8.2 | 8.2% | memory |
| ConvNeXt | 1 | JAX | compiled | 16.898 | 0.7 | 17.237 | 59.2 | 531.6 | 49.1 | 49.1% | memory |
| ConvNeXt | 4 | PyTorch | eager | 34.476 | 0.4 | 34.693 | 116.0 | 1,036.7 | 29.5 | 29.5% | memory |
| ConvNeXt | 4 | PyTorch | compiled | 34.505 | 0.7 | 34.832 | 115.9 | 1,035.8 | 29.5 | 29.5% | memory |
| ConvNeXt | 4 | JAX | eager | 164.702 | 0.5 | 165.791 | 24.3 | 218.2 | 18.1 | 18.1% | memory |
| ConvNeXt | 4 | JAX | compiled | 68.145 | 0.9 | 69.243 | 58.7 | 527.3 | 43.8 | 43.8% | memory |
| ConvNeXt | 16 | PyTorch | eager | 118.910 | 0.4 | 119.861 | 134.6 | 1,202.3 | 31.4 | 33.4% | compute |
| ConvNeXt | 16 | PyTorch | compiled | 119.182 | 1.3 | 123.317 | 134.2 | 1,199.5 | 31.3 | 33.3% | compute |
| FF DNN | 1 | PyTorch | eager | 1.486 | 1.7 | 1.525 | 672.8 | 33.9 | 68.0 | 68.0% | memory |
| FF DNN | 1 | PyTorch | compiled | 1.451 | 4.2 | 1.608 | 689.2 | 34.7 | 69.6 | 69.6% | memory |
| FF DNN | 1 | JAX | eager | 9.399 | 5.4 | 10.016 | 106.4 | 5.4 | 10.8 | 10.8% | memory |
| FF DNN | 1 | JAX | compiled | 1.512 | 2.6 | 1.579 | 661.3 | 33.4 | 67.3 | 67.3% | memory |
| FF DNN | 4 | PyTorch | eager | 1.569 | 1.4 | 1.612 | 2,549.3 | 128.5 | 64.8 | 64.8% | memory |
| FF DNN | 4 | PyTorch | compiled | 1.551 | 2.2 | 1.643 | 2,578.7 | 130.0 | 65.6 | 65.6% | memory |
| FF DNN | 4 | JAX | eager | 9.880 | 3.9 | 10.459 | 404.9 | 20.4 | 10.6 | 10.6% | memory |
| FF DNN | 4 | JAX | compiled | 1.640 | 2.3 | 1.738 | 2,439.5 | 123.1 | 63.9 | 63.9% | memory |
| FF DNN | 16 | PyTorch | eager | 1.673 | 1.4 | 1.711 | 9,562.7 | 482.0 | 62.4 | 62.4% | memory |
| FF DNN | 16 | PyTorch | compiled | 1.672 | 2.0 | 1.754 | 9,568.1 | 482.3 | 62.4 | 62.4% | memory |
| FF DNN | 16 | JAX | eager | 10.153 | 3.2 | 10.508 | 1,575.9 | 79.5 | 11.5 | 11.5% | memory |
| FF DNN | 16 | JAX | compiled | 1.771 | 1.8 | 1.841 | 9,033.7 | 455.9 | 66.0 | 66.0% | memory |
| FF DNN | 64 | PyTorch | eager | 2.111 | 0.4 | 2.126 | 30,316.2 | 1,528.2 | 54.6 | 54.6% | memory |
| FF DNN | 64 | PyTorch | compiled | 2.037 | 1.4 | 2.118 | 31,413.0 | 1,583.5 | 56.6 | 56.6% | memory |
| FF DNN | 64 | JAX | eager | 11.384 | 2.9 | 11.712 | 5,622.1 | 283.8 | 14.5 | 14.5% | memory |
| FF DNN | 64 | JAX | compiled | 2.590 | 8.6 | 3.420 | 24,707.2 | 1,247.0 | 63.6 | 63.6% | memory |
| Transformer | 1 | PyTorch | eager | 23.391 | 0.6 | 23.474 | 42.8 | 2,071.4 | 23.5 | 57.5% | compute |
| Transformer | 1 | PyTorch | compiled | 22.799 | 0.2 | 22.923 | 43.9 | 2,125.2 | 24.2 | 59.0% | compute |
| Transformer | 1 | JAX | eager | 116.564 | 3.8 | 118.145 | 8.6 | 416.2 | 10.6 | 11.6% | compute |
| Transformer | 1 | JAX | compiled | 31.407 | 0.3 | 31.706 | 31.8 | 1,544.8 | 39.2 | 42.9% | compute |
| Transformer | 4 | PyTorch | eager | 84.814 | 0.1 | 85.018 | 47.2 | 2,285.1 | 20.0 | 63.5% | compute |
| Transformer | 4 | PyTorch | compiled | 84.343 | 0.2 | 84.798 | 47.4 | 2,297.9 | 20.1 | 63.8% | compute |
| Transformer | 4 | JAX | eager | 254.922 | 1.1 | 257.045 | 15.7 | 761.3 | 17.3 | 21.1% | compute |
| Transformer | 4 | JAX | compiled | 123.057 | 0.8 | 125.125 | 32.5 | 1,577.1 | 35.9 | 43.8% | compute |
| Transformer | 16 | PyTorch | eager | 339.252 | 0.3 | 342.756 | 47.2 | 2,285.2 | 18.5 | 63.5% | compute |
| Transformer | 16 | PyTorch | compiled | 331.005 | 0.2 | 332.652 | 48.3 | 2,342.1 | 18.9 | 65.1% | compute |
| ViT | 1 | PyTorch | eager | 5.010 | 1.1 | 5.136 | 199.6 | 927.3 | 23.6 | 25.8% | compute |
| ViT | 1 | PyTorch | compiled | 4.639 | 2.2 | 4.870 | 215.6 | 1,001.6 | 25.5 | 27.8% | compute |
| ViT | 1 | JAX | eager | 50.910 | 1.4 | 52.046 | 19.6 | 91.5 | 4.9 | 4.9% | memory |
| ViT | 1 | JAX | compiled | 5.523 | 1.0 | 5.638 | 181.1 | 843.5 | 45.2 | 45.2% | memory |
| ViT | 4 | PyTorch | eager | 13.303 | 0.6 | 13.379 | 300.7 | 1,397.0 | 25.7 | 38.8% | compute |
| ViT | 4 | PyTorch | compiled | 11.577 | 0.6 | 11.649 | 345.5 | 1,605.2 | 29.5 | 44.6% | compute |
| ViT | 4 | JAX | eager | 81.230 | 3.7 | 82.642 | 49.2 | 229.4 | 10.7 | 10.7% | memory |
| ViT | 4 | JAX | compiled | 17.346 | 0.5 | 17.581 | 230.6 | 1,074.2 | 49.9 | 49.9% | memory |
| ViT | 16 | PyTorch | eager | 45.254 | 0.2 | 45.465 | 353.6 | 1,642.7 | 27.3 | 45.6% | compute |
| ViT | 16 | PyTorch | compiled | 40.173 | 0.2 | 40.361 | 398.3 | 1,850.4 | 30.7 | 51.4% | compute |
| ViT | 16 | JAX | eager | 161.230 | 0.4 | 162.218 | 99.2 | 462.3 | 20.7 | 20.7% | memory |
| ViT | 16 | JAX | compiled | 68.687 | 5.4 | 78.385 | 232.9 | 1,085.2 | 48.5 | 48.5% | memory |
| ViT | 64 | PyTorch | eager | 173.176 | 0.1 | 173.538 | 369.6 | 1,717.0 | 27.7 | 47.7% | compute |
| ViT | 64 | PyTorch | compiled | 152.761 | 0.4 | 154.488 | 419.0 | 1,946.5 | 31.4 | 54.1% | compute |

<details><summary>14 not measured</summary>

- ConvNeXt · JAX · eager · B=16: **skipped**, needs ~14.8 GiB with allocator overhead, budget 11.8 GiB
- ConvNeXt · JAX · compiled · B=16: **skipped**, needs ~14.8 GiB with allocator overhead, budget 11.8 GiB
- ConvNeXt · PyTorch · eager · B=64: **skipped**, needs ~19.7 GiB with allocator overhead, budget 11.8 GiB
- ConvNeXt · PyTorch · compiled · B=64: **skipped**, needs ~19.7 GiB with allocator overhead, budget 11.8 GiB
- ConvNeXt · JAX · eager · B=64: **skipped**, batch 16 already exceeds the memory budget
- ConvNeXt · JAX · compiled · B=64: **skipped**, batch 16 already exceeds the memory budget
- Transformer · JAX · eager · B=16: **skipped**, needs ~21.6 GiB with allocator overhead, budget 11.8 GiB
- Transformer · JAX · compiled · B=16: **skipped**, needs ~21.6 GiB with allocator overhead, budget 11.8 GiB
- Transformer · PyTorch · eager · B=64: **skipped**, needs ~31.1 GiB with allocator overhead, budget 11.8 GiB
- Transformer · PyTorch · compiled · B=64: **skipped**, needs ~31.1 GiB with allocator overhead, budget 11.8 GiB
- Transformer · JAX · eager · B=64: **skipped**, batch 16 already exceeds the memory budget
- Transformer · JAX · compiled · B=64: **skipped**, batch 16 already exceeds the memory budget
- ViT · JAX · eager · B=64: **skipped**, needs ~16.4 GiB with allocator overhead, budget 11.8 GiB
- ViT · JAX · compiled · B=64: **skipped**, needs ~16.4 GiB with allocator overhead, budget 11.8 GiB

</details>

## Results: `llm`

### `cpu`

| Workload | Batch | Framework | Variant | Median ms | CV % | p95 ms | Throughput /s | GFLOP/s | GB/s | Roofline eff. | Bound |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| decode L=128 | 1 | PyTorch | eager | 0.061 | 0.9 | 0.063 | 16,304.7 | 34.2 | 68.9 | 68.9% | memory |
| decode L=128 | 1 | PyTorch | compiled | 0.079 | 0.7 | 0.080 | 12,729.8 | 26.7 | 53.8 | 53.8% | memory |
| decode L=2048 | 1 | PyTorch | eager | 0.825 | 1.1 | 0.845 | 1,212.4 | 40.7 | 81.4 | 81.4% | memory |
| decode L=2048 | 1 | PyTorch | compiled | 0.881 | 2.0 | 0.922 | 1,135.6 | 38.1 | 76.2 | 76.2% | memory |
| decode L=512 | 1 | PyTorch | eager | 0.208 | 1.2 | 0.211 | 4,797.0 | 40.2 | 80.6 | 80.6% | memory |
| decode L=512 | 1 | PyTorch | compiled | 0.252 | 0.8 | 0.255 | 3,963.3 | 33.2 | 66.6 | 66.6% | memory |
| moe-decode | 1 | PyTorch | eager | 0.589 | 0.5 | 0.599 | 1,697.8 | 42.8 | 85.5 | 85.5% | memory |
| moe-decode | 1 | PyTorch | compiled | 0.609 | 0.5 | 0.618 | 1,642.0 | 41.4 | 82.7 | 82.7% | memory |
| paged-decode L=128 | 1 | PyTorch | eager | 0.061 | 0.8 | 0.062 | 16,381.9 | 34.4 | 69.2 | 69.2% | memory |
| paged-decode L=128 | 1 | PyTorch | compiled | 0.079 | 0.6 | 0.079 | 12,734.7 | 26.7 | 53.8 | 53.8% | memory |
| paged-decode L=2048 | 1 | PyTorch | eager | 0.824 | 0.7 | 0.838 | 1,213.2 | 40.7 | 81.5 | 81.5% | memory |
| paged-decode L=2048 | 1 | PyTorch | compiled | 0.853 | 1.7 | 0.864 | 1,172.9 | 39.4 | 78.7 | 78.7% | memory |
| paged-decode L=512 | 1 | PyTorch | eager | 0.212 | 0.5 | 0.214 | 4,716.4 | 39.6 | 79.3 | 79.3% | memory |
| paged-decode L=512 | 1 | PyTorch | compiled | 0.243 | 0.7 | 0.247 | 4,120.9 | 34.6 | 69.3 | 69.3% | memory |
| prefill L=128 | 1 | PyTorch | eager | 0.333 | 1.0 | 0.339 | 383,838.0 | 805.0 | 25.2 | 33.2% | compute |
| prefill L=128 | 1 | PyTorch | compiled | 0.347 | 1.3 | 0.356 | 368,574.0 | 773.0 | 24.2 | 31.9% | compute |
| prefill L=2048 | 1 | PyTorch | eager | 78.560 | 0.8 | 80.246 | 26,069.1 | 874.7 | 1.7 | 36.1% | compute |
| prefill L=2048 | 1 | PyTorch | compiled | 77.106 | 0.6 | 77.899 | 26,561.0 | 891.2 | 1.7 | 36.7% | compute |
| prefill L=512 | 1 | PyTorch | eager | 4.788 | 2.7 | 5.048 | 106,936.0 | 897.0 | 7.0 | 37.0% | compute |
| prefill L=512 | 1 | PyTorch | compiled | 4.296 | 3.5 | 4.630 | 119,167.0 | 999.6 | 7.8 | 41.2% | compute |
| spec-draft L=128 gamma=4 | 1 | PyTorch | eager | 0.082 | 14.1 | 0.116 | 48,814.0 | 12.8 | 25.8 | 25.8% | memory |
| spec-draft L=128 gamma=4 | 1 | PyTorch | compiled | 0.092 | 16.5 | 0.130 | 43,359.2 | 11.4 | 22.9 | 22.9% | memory |
| spec-target L=128 gamma=4 | 1 | PyTorch | eager | 0.021 | 2.2 | 0.022 | 48,529.8 | 25.4 | 51.3 | 51.3% | memory |
| spec-target L=128 gamma=4 | 1 | PyTorch | compiled | 0.028 | 2.7 | 0.030 | 35,233.9 | 18.5 | 37.2 | 37.2% | memory |
| spec-verify L=128 gamma=4 | 1 | PyTorch | eager | 0.035 | 2.3 | 0.037 | 141,817.0 | 77.3 | 32.1 | 32.1% | memory |
| spec-verify L=128 gamma=4 | 1 | PyTorch | compiled | 0.043 | 2.3 | 0.045 | 116,152.0 | 63.3 | 26.3 | 26.3% | memory |

### `mps`

| Workload | Batch | Framework | Variant | Median ms | CV % | p95 ms | Throughput /s | GFLOP/s | GB/s | Roofline eff. | Bound |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| decode L=128 | 1 | PyTorch | eager | 0.091 | 5.3 | 0.102 | 11,012.8 | 23.1 | 46.6 | 46.6% | memory |
| decode L=128 | 1 | PyTorch | compiled | 0.105 | 2.4 | 0.110 | 9,479.6 | 19.9 | 40.1 | 40.1% | memory |
| decode L=2048 | 1 | PyTorch | eager | 0.908 | 1.2 | 0.950 | 1,101.3 | 37.0 | 73.9 | 73.9% | memory |
| decode L=2048 | 1 | PyTorch | compiled | 0.930 | 1.9 | 0.976 | 1,075.1 | 36.1 | 72.2 | 72.2% | memory |
| decode L=512 | 1 | PyTorch | eager | 0.279 | 1.4 | 0.289 | 3,586.2 | 30.1 | 60.3 | 60.3% | memory |
| decode L=512 | 1 | PyTorch | compiled | 0.293 | 3.3 | 0.315 | 3,409.2 | 28.6 | 57.3 | 57.3% | memory |
| moe-decode | 1 | PyTorch | eager | 3.526 | 1.2 | 3.617 | 283.6 | 7.1 | 14.3 | 14.3% | memory |
| moe-decode | 1 | PyTorch | compiled | 3.554 | 1.3 | 3.657 | 281.4 | 7.1 | 14.2 | 14.2% | memory |
| paged-decode L=128 | 1 | PyTorch | eager | 0.087 | 2.4 | 0.093 | 11,534.3 | 24.2 | 48.8 | 48.8% | memory |
| paged-decode L=128 | 1 | PyTorch | compiled | 0.102 | 1.7 | 0.105 | 9,808.6 | 20.6 | 41.5 | 41.5% | memory |
| paged-decode L=2048 | 1 | PyTorch | eager | 0.907 | 1.1 | 0.944 | 1,102.7 | 37.0 | 74.0 | 74.0% | memory |
| paged-decode L=2048 | 1 | PyTorch | compiled | 0.922 | 1.1 | 0.948 | 1,084.0 | 36.4 | 72.8 | 72.8% | memory |
| paged-decode L=512 | 1 | PyTorch | eager | 0.279 | 1.6 | 0.289 | 3,583.3 | 30.1 | 60.2 | 60.2% | memory |
| paged-decode L=512 | 1 | PyTorch | compiled | 0.291 | 2.4 | 0.313 | 3,436.2 | 28.8 | 57.8 | 57.8% | memory |
| prefill L=128 | 1 | PyTorch | eager | 0.381 | 1.9 | 0.406 | 336,271.0 | 705.2 | 22.0 | 22.0% | memory |
| prefill L=128 | 1 | PyTorch | compiled | 0.394 | 1.9 | 0.419 | 324,816.0 | 681.2 | 21.3 | 21.3% | memory |
| prefill L=2048 | 1 | PyTorch | eager | 38.715 | 0.1 | 38.838 | 52,898.8 | 1,775.0 | 3.5 | 49.3% | compute |
| prefill L=2048 | 1 | PyTorch | compiled | 38.995 | 0.1 | 39.078 | 52,520.0 | 1,762.3 | 3.4 | 49.0% | compute |
| prefill L=512 | 1 | PyTorch | eager | 2.927 | 0.6 | 3.007 | 174,927.0 | 1,467.4 | 11.5 | 40.8% | compute |
| prefill L=512 | 1 | PyTorch | compiled | 2.940 | 0.4 | 2.962 | 174,174.0 | 1,461.1 | 11.4 | 40.6% | compute |
| spec-draft L=128 gamma=4 | 1 | PyTorch | eager | 0.046 | 5.3 | 0.052 | 87,423.7 | 22.9 | 46.2 | 46.2% | memory |
| spec-draft L=128 gamma=4 | 1 | PyTorch | compiled | 0.063 | 2.5 | 0.068 | 63,024.1 | 16.5 | 33.3 | 33.3% | memory |
| spec-target L=128 gamma=4 | 1 | PyTorch | eager | 0.021 | 3.6 | 0.021 | 48,246.1 | 25.3 | 51.0 | 51.0% | memory |
| spec-target L=128 gamma=4 | 1 | PyTorch | compiled | 0.031 | 2.7 | 0.032 | 32,477.6 | 17.0 | 34.3 | 34.3% | memory |
| spec-verify L=128 gamma=4 | 1 | PyTorch | eager | 0.038 | 5.8 | 0.044 | 131,282.0 | 71.5 | 29.7 | 29.7% | memory |
| spec-verify L=128 gamma=4 | 1 | PyTorch | compiled | 0.048 | 5.1 | 0.055 | 104,012.0 | 56.7 | 23.5 | 23.5% | memory |

## Results: `validation`

### `cpu`

| Workload | Batch | Framework | Variant | Median ms | CV % | p95 ms | Throughput /s | GFLOP/s | GB/s | Roofline eff. | Bound |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| cnn 32px | 1 | PyTorch | eager | 0.124 | 0.3 | 0.125 | 8,034.5 | 165.9 | 6.8 | 6.8% | compute |
| cnn 32px | 1 | TensorFlow | compiled | 0.245 | 4.4 | 0.273 | 4,075.1 | 84.2 | 3.5 | 3.5% | compute |
| cnn 32px | 8 | PyTorch | eager | 0.522 | 0.6 | 0.530 | 15,330.6 | 316.6 | 8.0 | 13.1% | compute |
| cnn 32px | 8 | TensorFlow | compiled | 0.761 | 1.1 | 0.773 | 10,514.1 | 217.2 | 5.5 | 9.0% | compute |
| cnn 32px | 32 | PyTorch | eager | 9.552 | 2.2 | 9.920 | 3,350.1 | 69.2 | 1.6 | 2.9% | compute |
| cnn 32px | 32 | TensorFlow | compiled | 1.916 | 0.7 | 1.932 | 16,703.6 | 345.0 | 8.1 | 14.2% | compute |
| cnn 64px | 1 | PyTorch | eager | 0.316 | 0.3 | 0.318 | 3,164.9 | 261.5 | 7.2 | 10.8% | compute |
| cnn 64px | 1 | TensorFlow | compiled | 0.487 | 2.4 | 0.497 | 2,055.3 | 169.8 | 4.7 | 7.0% | compute |
| cnn 64px | 8 | PyTorch | eager | 1.845 | 1.8 | 1.935 | 4,335.2 | 358.1 | 8.4 | 14.8% | compute |
| cnn 64px | 8 | TensorFlow | compiled | 1.919 | 1.3 | 1.975 | 4,168.8 | 344.4 | 8.1 | 14.2% | compute |
| cnn 64px | 32 | PyTorch | eager | 22.645 | 3.1 | 23.099 | 1,413.1 | 116.7 | 2.7 | 4.8% | compute |
| cnn 64px | 32 | TensorFlow | compiled | 7.047 | 1.4 | 7.306 | 4,541.0 | 375.1 | 8.6 | 15.5% | compute |
| lstm d=128 | 1 | PyTorch | eager | 0.517 | 0.3 | 0.521 | 1,932.6 | 32.4 | 34.3 | 34.3% | memory |
| lstm d=128 | 1 | TensorFlow | compiled | 1.600 | 1.0 | 1.628 | 625.0 | 10.5 | 11.4 | 11.4% | memory |
| lstm d=128 | 16 | PyTorch | eager | 2.173 | 0.4 | 2.185 | 7,362.2 | 123.5 | 10.4 | 10.4% | memory |
| lstm d=128 | 16 | TensorFlow | compiled | 2.902 | 1.7 | 3.011 | 5,512.9 | 92.5 | 8.0 | 8.0% | memory |
| lstm d=256 | 1 | PyTorch | eager | 0.887 | 0.2 | 0.892 | 1,126.8 | 75.6 | 79.0 | 79.0% | memory |
| lstm d=256 | 1 | TensorFlow | compiled | 2.762 | 1.8 | 2.868 | 362.0 | 24.3 | 26.1 | 26.1% | memory |
| lstm d=256 | 16 | PyTorch | eager | 5.447 | 0.3 | 5.484 | 2,937.4 | 197.1 | 14.7 | 14.7% | memory |
| lstm d=256 | 16 | TensorFlow | compiled | 6.603 | 1.4 | 6.801 | 2,423.2 | 162.6 | 12.4 | 12.4% | memory |
| mlp w=1024 | 1 | PyTorch | eager | 0.044 | 0.7 | 0.044 | 22,927.4 | 96.6 | 193.9 | 100.0% | memory |
| mlp w=1024 | 1 | JAX | compiled | 0.075 | 2.2 | 0.075 | 13,363.0 | 56.3 | 113.2 | 100.0% | memory |
| mlp w=1024 | 1 | TensorFlow | compiled | 0.199 | 0.4 | 0.201 | 5,025.8 | 21.2 | 42.5 | 42.5% | memory |
| mlp w=1024 | 16 | PyTorch | eager | 0.214 | 0.2 | 0.215 | 74,718.3 | 314.9 | 40.9 | 40.9% | memory |
| mlp w=1024 | 16 | JAX | compiled | 0.314 | 1.4 | 0.321 | 50,971.5 | 214.9 | 28.8 | 28.8% | memory |
| mlp w=1024 | 16 | TensorFlow | compiled | 0.443 | 1.6 | 0.455 | 36,138.3 | 152.3 | 19.8 | 19.8% | memory |
| mlp w=1024 | 128 | PyTorch | eager | 0.590 | 0.6 | 0.596 | 217,030.0 | 914.7 | 18.8 | 37.7% | compute |
| mlp w=1024 | 128 | JAX | compiled | 1.246 | 4.5 | 1.343 | 102,749.0 | 433.3 | 10.6 | 17.9% | compute |
| mlp w=1024 | 128 | TensorFlow | compiled | 1.778 | 3.0 | 1.923 | 71,978.4 | 303.4 | 6.2 | 12.5% | compute |
| mlp w=256 | 1 | PyTorch | eager | 0.015 | 0.3 | 0.015 | 68,096.3 | 18.2 | 36.9 | 36.9% | memory |
| mlp w=256 | 1 | JAX | compiled | 0.009 | 2.0 | 0.009 | 108,619.0 | 29.1 | 59.3 | 59.3% | memory |
| mlp w=256 | 1 | TensorFlow | compiled | 0.107 | 0.5 | 0.108 | 9,380.0 | 2.5 | 5.1 | 5.1% | memory |
| mlp w=256 | 16 | PyTorch | eager | 0.033 | 0.4 | 0.033 | 491,039.0 | 131.2 | 19.0 | 19.0% | memory |
| mlp w=256 | 16 | JAX | compiled | 0.069 | 0.5 | 0.070 | 233,095.0 | 62.4 | 10.0 | 10.0% | memory |
| mlp w=256 | 16 | TensorFlow | compiled | 0.161 | 1.3 | 0.166 | 99,107.7 | 26.5 | 3.8 | 3.8% | memory |
| mlp w=256 | 128 | PyTorch | eager | 0.093 | 0.6 | 0.094 | 1,375,390.0 | 367.6 | 12.9 | 15.2% | compute |
| mlp w=256 | 128 | JAX | compiled | 0.236 | 0.8 | 0.241 | 543,515.0 | 145.5 | 7.4 | 7.4% | memory |
| mlp w=256 | 128 | TensorFlow | compiled | 0.310 | 1.7 | 0.321 | 413,097.0 | 110.4 | 3.9 | 4.6% | compute |
| mlp w=4096 | 1 | PyTorch | eager | 2.014 | 0.5 | 2.041 | 496.5 | 33.4 | 66.8 | 66.8% | memory |
| mlp w=4096 | 1 | JAX | compiled | 2.099 | 6.8 | 2.390 | 476.5 | 32.0 | 64.1 | 64.1% | memory |
| mlp w=4096 | 1 | TensorFlow | compiled | 3.559 | 3.0 | 3.795 | 281.0 | 18.9 | 37.8 | 37.8% | memory |
| mlp w=4096 | 16 | PyTorch | eager | 5.358 | 0.5 | 5.419 | 2,986.3 | 200.7 | 25.3 | 25.3% | memory |
| mlp w=4096 | 16 | JAX | compiled | 6.799 | 5.6 | 8.157 | 2,353.2 | 158.1 | 20.1 | 20.1% | memory |
| mlp w=4096 | 16 | TensorFlow | compiled | 5.342 | 1.2 | 5.458 | 2,995.1 | 201.2 | 25.4 | 25.4% | memory |
| mlp w=4096 | 128 | PyTorch | eager | 10.340 | 0.3 | 10.406 | 12,379.3 | 831.8 | 14.0 | 34.3% | compute |
| mlp w=4096 | 128 | JAX | compiled | 20.520 | 6.1 | 23.543 | 6,238.0 | 419.2 | 7.5 | 17.3% | compute |
| mlp w=4096 | 128 | TensorFlow | compiled | 20.844 | 2.8 | 23.295 | 6,140.9 | 412.6 | 7.0 | 17.0% | compute |
| transformer d=256 T=256 | 1 | PyTorch | eager | 0.814 | 0.4 | 0.820 | 1,228.7 | 581.2 | 9.0 | 24.0% | compute |
| transformer d=256 T=256 | 1 | JAX | compiled | 1.413 | 2.0 | 1.467 | 707.6 | 334.3 | 7.4 | 13.8% | compute |
| transformer d=256 T=256 | 1 | TensorFlow | compiled | 2.366 | 1.3 | 2.414 | 422.7 | 199.9 | 3.1 | 8.2% | compute |
| transformer d=256 T=256 | 8 | PyTorch | eager | 6.894 | 1.8 | 6.974 | 1,160.5 | 549.0 | 5.3 | 22.6% | compute |
| transformer d=256 T=256 | 8 | JAX | compiled | 8.671 | 1.1 | 8.837 | 922.6 | 436.0 | 7.1 | 18.0% | compute |
| transformer d=256 T=256 | 8 | TensorFlow | compiled | 14.732 | 1.7 | 15.650 | 543.0 | 256.9 | 2.5 | 10.6% | compute |
| transformer d=256 T=64 | 1 | PyTorch | eager | 0.266 | 0.6 | 0.269 | 3,761.5 | 395.6 | 15.8 | 16.3% | compute |
| transformer d=256 T=64 | 1 | JAX | compiled | 0.652 | 0.8 | 0.661 | 1,533.7 | 161.1 | 7.6 | 7.6% | memory |
| transformer d=256 T=64 | 1 | TensorFlow | compiled | 0.756 | 1.0 | 0.777 | 1,322.5 | 139.1 | 5.6 | 5.7% | compute |
| transformer d=256 T=64 | 8 | PyTorch | eager | 1.164 | 1.1 | 1.181 | 6,871.2 | 722.8 | 9.9 | 29.8% | compute |
| transformer d=256 T=64 | 8 | JAX | compiled | 1.984 | 2.3 | 2.078 | 4,033.3 | 423.7 | 9.0 | 17.5% | compute |
| transformer d=256 T=64 | 8 | TensorFlow | compiled | 3.977 | 1.2 | 4.077 | 2,011.8 | 211.6 | 2.9 | 8.7% | compute |

### `mps`

| Workload | Batch | Framework | Variant | Median ms | CV % | p95 ms | Throughput /s | GFLOP/s | GB/s | Roofline eff. | Bound |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| cnn 32px | 1 | PyTorch | eager | 0.234 | 4.3 | 0.249 | 4,273.5 | 88.3 | 3.6 | 3.6% | memory |
| cnn 32px | 8 | PyTorch | eager | 0.384 | 2.2 | 0.402 | 20,836.7 | 430.4 | 10.8 | 12.0% | compute |
| cnn 32px | 32 | PyTorch | eager | 0.800 | 1.3 | 0.832 | 40,022.4 | 826.6 | 19.4 | 23.0% | compute |
| cnn 64px | 1 | PyTorch | eager | 0.274 | 2.5 | 0.284 | 3,647.2 | 301.3 | 8.3 | 8.4% | compute |
| cnn 64px | 8 | PyTorch | eager | 0.787 | 1.4 | 0.808 | 10,164.9 | 839.7 | 19.6 | 23.3% | compute |
| cnn 64px | 32 | PyTorch | eager | 2.326 | 1.3 | 2.405 | 13,756.9 | 1,136.5 | 26.1 | 31.6% | compute |
| lstm d=128 | 1 | PyTorch | eager | 0.719 | 1.2 | 0.740 | 1,390.3 | 23.3 | 24.7 | 24.7% | memory |
| lstm d=128 | 16 | PyTorch | eager | 0.893 | 1.6 | 0.923 | 17,915.9 | 300.6 | 25.4 | 25.4% | memory |
| lstm d=256 | 1 | PyTorch | eager | 0.777 | 3.8 | 0.866 | 1,287.8 | 86.4 | 90.3 | 90.3% | memory |
| lstm d=256 | 16 | PyTorch | eager | 1.786 | 0.6 | 1.797 | 8,960.1 | 601.4 | 44.8 | 44.8% | memory |
| mlp w=1024 | 1 | PyTorch | eager | 0.130 | 2.1 | 0.134 | 7,702.9 | 32.5 | 65.2 | 65.2% | memory |
| mlp w=1024 | 1 | JAX | compiled | 0.306 | 1.7 | 0.324 | 3,264.2 | 13.8 | 27.7 | 27.7% | memory |
| mlp w=1024 | 16 | PyTorch | eager | 0.222 | 1.6 | 0.231 | 71,947.8 | 303.2 | 39.4 | 39.4% | memory |
| mlp w=1024 | 16 | JAX | compiled | 0.322 | 1.5 | 0.331 | 49,761.1 | 209.8 | 28.1 | 28.1% | memory |
| mlp w=1024 | 128 | PyTorch | eager | 0.470 | 1.1 | 0.479 | 272,626.0 | 1,149.1 | 23.6 | 31.9% | compute |
| mlp w=1024 | 128 | JAX | compiled | 0.504 | 3.3 | 0.545 | 254,163.0 | 1,071.8 | 26.2 | 29.8% | compute |
| mlp w=256 | 1 | PyTorch | eager | 0.033 | 1.7 | 0.034 | 30,340.3 | 8.1 | 16.4 | 16.4% | memory |
| mlp w=256 | 1 | JAX | compiled | 0.227 | 7.9 | 0.284 | 4,409.7 | 1.2 | 2.4 | 2.4% | memory |
| mlp w=256 | 16 | PyTorch | eager | 0.117 | 2.4 | 0.122 | 136,588.0 | 36.5 | 5.3 | 5.3% | memory |
| mlp w=256 | 16 | JAX | compiled | 0.235 | 11.9 | 0.311 | 68,033.2 | 18.2 | 2.9 | 2.9% | memory |
| mlp w=256 | 128 | PyTorch | eager | 0.142 | 2.5 | 0.146 | 903,131.0 | 241.4 | 8.4 | 8.4% | memory |
| mlp w=256 | 128 | JAX | compiled | 0.205 | 7.2 | 0.249 | 622,947.0 | 166.8 | 8.4 | 8.4% | memory |
| mlp w=4096 | 1 | PyTorch | eager | 1.727 | 1.1 | 1.769 | 579.0 | 38.9 | 77.9 | 77.9% | memory |
| mlp w=4096 | 1 | JAX | compiled | 1.745 | 2.0 | 1.808 | 573.2 | 38.5 | 77.1 | 77.1% | memory |
| mlp w=4096 | 16 | PyTorch | eager | 1.965 | 0.8 | 1.991 | 8,141.0 | 547.0 | 69.1 | 69.1% | memory |
| mlp w=4096 | 16 | JAX | compiled | 1.831 | 2.2 | 1.880 | 8,740.2 | 587.3 | 74.7 | 74.7% | memory |
| mlp w=4096 | 128 | PyTorch | eager | 3.762 | 0.6 | 3.836 | 34,021.1 | 2,285.9 | 38.5 | 63.5% | compute |
| mlp w=4096 | 128 | JAX | compiled | 3.673 | 0.5 | 3.729 | 34,846.7 | 2,341.7 | 41.7 | 65.0% | compute |
| transformer d=256 T=256 | 1 | PyTorch | eager | 0.580 | 1.9 | 0.603 | 1,724.8 | 815.9 | 12.7 | 22.7% | compute |
| transformer d=256 T=256 | 1 | JAX | compiled | 0.621 | 4.2 | 0.696 | 1,611.1 | 761.3 | 16.9 | 21.1% | compute |
| transformer d=256 T=256 | 8 | PyTorch | eager | 2.740 | 0.7 | 2.805 | 2,920.2 | 1,381.3 | 13.4 | 38.4% | compute |
| transformer d=256 T=256 | 8 | JAX | compiled | 3.161 | 0.7 | 3.222 | 2,530.9 | 1,195.9 | 19.6 | 33.2% | compute |
| transformer d=256 T=64 | 1 | PyTorch | eager | 0.299 | 1.8 | 0.310 | 3,343.0 | 351.6 | 14.1 | 14.1% | memory |
| transformer d=256 T=64 | 1 | JAX | compiled | 0.354 | 2.0 | 0.372 | 2,823.4 | 296.6 | 14.1 | 14.1% | memory |
| transformer d=256 T=64 | 8 | PyTorch | eager | 0.849 | 1.3 | 0.857 | 9,423.5 | 991.2 | 13.6 | 27.5% | compute |
| transformer d=256 T=64 | 8 | JAX | compiled | 0.780 | 2.4 | 0.818 | 10,252.4 | 1,077.1 | 22.8 | 29.9% | compute |

## Columns

Every row of `results.csv` / `results.json` has the same columns in every suite:
latency statistics over `repeats` timed samples (each sample is
`calls_per_sample` back-to-back calls, divided back to one call), throughput
(`batch` items, prompt tokens for `prefill`), the static cost neural-cost
traced (`flops`, `bytes`), and the roofline score against the device spec above:
`bound_ms` is the time the device could not beat, `roofline_efficiency` is
bound ÷ measured. `bound_violation` marks a measurement more than 10% faster
than its lowest valid bound (cache-aware when the working set fits in cache),
which would falsify the model. Suite-specific values are in `extra`.

`peak_allocated_bytes` is the most memory the framework's allocator had
allocated during the timed calls, and `peak_reserved_bytes` what it held from
the device. Where a backend exposes no such counter the value is empty, not
zero; the Coverage table counts the cases that have one. How each is measured:

- PyTorch CUDA: the allocator's peak counters, reset after warmup.
- PyTorch CPU: the high-water mark of the profiler's allocation timeline plus
  the parameters and inputs live before it.
- PyTorch MPS: MPS has no peak counter, so the peak is sampled with
  `torch.mps.current_allocated_memory()` after every op of one extra, untimed
  call. Memory freed inside a single op is missed, and a compiled function
  runs eagerly while sampled, so its figure is the eager peak. Reserved is the
  largest `torch.mps.driver_allocated_memory()` sampled before timing and after
  each timed sample.
- JAX: the device allocator's `peak_bytes_in_use` (GPU, TPU, jax-mps). The
  counter cannot be reset, so it counts only when this case raised it, falling
  back to XLA's compiled memory plan, which exists only for jitted functions.
  Eager cases on the CPU (no allocator statistics) therefore have no value, and
  neither does a jax-mps case smaller than an earlier one in the same worker,
  as jax-mps gives no compiled plan.
- TensorFlow: the GPU allocator's peak, reset after warmup. TensorFlow has no
  CPU allocator statistics, so CPU cases have no value.
