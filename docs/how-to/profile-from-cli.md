---
title: "Profile from the command line"
description: "Profile your own model from the shell, estimate an architecture's FLOPs, memory and latency floor, or time a single kernel."
---

`neural-cost profile script.py:build` profiles your own code, like `nc.profile` does in
Python. Given a model ID or `--arch` instead, `neural-cost profile` estimates an
architecture from its dimensions alone, so it needs no ML framework.
`neural-cost benchmark` times a single kernel on your machine.

## Profile your own code

Write a zero-argument function that builds the model and its inputs and returns them as
`(fn, args)`, the same shape `neural-cost compare` takes:

```python
# bench.py
import torch


def build():
    model = torch.nn.Sequential(torch.nn.Linear(1024, 4096), torch.nn.Linear(4096, 1024))
    return model, (torch.randn(64, 1024),)
```

Then point `neural-cost profile` at it:

```bash
neural-cost profile bench.py:build
neural-cost profile bench.py:build --repeats 50 --top 10
neural-cost profile bench.py:build --json
```

The framework comes from the model and its inputs; pass `--framework jax` (or `torch`,
`tensorflow`) to choose it. The hardware is detected for the device the model ran on;
pass both `--peak-flops` and `--memory-bandwidth` to score against another spec.

## Profile a Hugging Face model

Pass a model ID or a path to a `config.json`. Only the config is downloaded, never the
weights:

```bash
neural-cost profile mistralai/Mistral-7B-v0.1
```

Add `--plot` to save a roofline chart:

```bash
neural-cost profile mistralai/Mixtral-8x7B-v0.1 --plot mixtral_roofline.svg --plot-theme dark
```

## Profile an architecture by its dimensions

Choose a family with `--arch` and give its dimensions. To score it against a device
other than the one you're on, pass that device's peak FLOP/s and bandwidth:

```bash
neural-cost profile --arch transformer --batch-size 8 --seq-len 4096 \
    --embed-dim 4096 --num-heads 32 --num-kv-heads 8 --num-layers 32 --dtype fp16 \
    --peak-flops 312e12 --memory-bandwidth 2.0e12 --device-name A100
```

```text
┌─ Neural Cost Static Profile ───────────────────────────────────────────────
│  Architecture:        transformer (dtype: fp16)
│  Total Parameters:    5,637,144,576
│  Total Compute:       439.80 TFLOP (439.805 TFLOP)
│  DRAM Traffic:        38.50 GB (41.339 GB)
│  KV Cache Footprint:  4.00 GB
│  Activation Memory:   24.00 GB
│  Arithmetic Intensity:10638.96 FLOP/byte
├─ Roofline Projection ──────────────────────────────────────────────────────
│  Target Device:       A100
│  Hardware Ridge:      156.0 FLOP/byte
│  Bottleneck Regime:   COMPUTE-BOUND
│  Lower-Bound Latency: 1409.630 ms
│    Compute bound:     1409.630 ms
│    Bandwidth bound:   20.670 ms
└────────────────────────────────────────────────────────────────────────────
```

Other families and options:

```bash
# Quantized 70B transformer (W4A16 AWQ), with the kernel-launch floor:
neural-cost profile --arch transformer --num-layers 80 --embed-dim 8192 --num-heads 64 \
    --quantization w4a16_awq --num-kernels 640

# A training step with selective activation checkpointing and Adam moments:
neural-cost profile --arch transformer --batch-size 4 --seq-len 4096 --embed-dim 4096 \
    --num-layers 32 --checkpointing selective --training

# One decode step of an 8x7B Mixture-of-Experts layer:
neural-cost profile --arch moe --num-experts 8 --top-k 2 --embed-dim 4096 \
    --expert-hidden-dim 14336 --decode

# PagedAttention KV cache with a shared prompt prefix:
neural-cost profile --arch paged-attention --batch-size 32 --seq-len 2048 \
    --block-size 16 --shared-prefix-tokens 128

# A state space model (Mamba):
neural-cost profile --arch ssm --batch-size 1 --seq-len 4096 --embed-dim 4096 --num-layers 32
```

## Time a single kernel

`neural-cost benchmark` runs one kernel on this machine and reports its measured time,
throughput and roofline efficiency. Every kernel except `stream` runs through an ML
framework, so install one first (`pip install "neural-cost[torch]"`):

```bash
neural-cost benchmark --arch linear --batch-size 64 --in-features 1024 --out-features 1024
neural-cost benchmark --arch moe --batch-size 1 --num-experts 8 --top-k 2
neural-cost benchmark --arch paged-attention --batch-size 32 --seq-len 1024 --block-size 16
neural-cost benchmark --arch stream   # memory bandwidth (STREAM triad)
```

To profile your own model from Python, see
[Your first gap analysis](../tutorials/getting-started.md). Every option is listed in
the [CLI reference](../reference/cli.md#neural-cost-profile).
