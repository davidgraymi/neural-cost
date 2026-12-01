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
