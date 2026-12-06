---
title: "Estimate an LLM's decode speed"
description: "Build one decode step of Mistral-7B from its config, and find how fast it can generate tokens on an A100."
---

In this tutorial you estimate how fast Mistral-7B can generate tokens, without a GPU or
the model's weights. You describe one decode step as operations, count its work, and
place it on an A100's roofline at several batch sizes. At the end you have a chart that
shows why a single request is limited by memory bandwidth, and what batching changes.

You need Python 3.11 or newer and an internet connection to download the model's
config. No ML framework is needed.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/davidgraymi/neural-cost/blob/main/examples/notebooks/llm-decode-roofline.ipynb)

## 1. Install

```bash
pip install neural-cost
```

## 2. Read the model's config

The architecture's dimensions are in its `config.json` on the Hugging Face Hub.
`from_huggingface` downloads only that file, never the weights:

<!-- test: skip (downloads from the Hugging Face Hub; CI runs the hidden copy below) -->
```python
from neural_cost import from_huggingface

config = from_huggingface("mistralai/Mistral-7B-v0.1")
print(config.embed_dim, config.num_layers, config.num_heads, config.num_kv_heads,
      config.intermediate_dim, config.vocab_size, config.dtype)
```

<!-- test: run
from neural_cost import parse_hf_config

config = parse_hf_config(
    {"architectures": ["MistralForCausalLM"], "hidden_act": "silu", "hidden_size": 4096,
     "intermediate_size": 14336, "max_position_embeddings": 32768, "model_type": "mistral",
     "num_attention_heads": 32, "num_hidden_layers": 32, "num_key_value_heads": 8,
     "rms_norm_eps": 1e-05, "sliding_window": 4096, "tie_word_embeddings": False,
     "torch_dtype": "bfloat16", "vocab_size": 32000},
    "mistralai/Mistral-7B-v0.1",
)
-->

```text
4096 32 32 8 14336 32000 bf16
```

The model has 32 layers of width 4096. Its 32 query heads share 8 key-value heads
(grouped-query attention), and its weights are stored in bfloat16, 2 bytes each.

## 3. Describe one decode step

When a model generates, each step adds one token to every sequence in the batch. Per
layer, that token goes through the attention projections, attends to the cached keys
and values of every earlier token, and goes through the feed-forward block. Write that
down as `Operation` records:

```python
from neural_cost import Operation


def decode_step(config, batch, context, dtype_bytes=2):
    """The operations in one decode step: every sequence in the batch adds one token."""
    d, heads, kv_heads = config.embed_dim, config.num_heads, config.num_kv_heads
    head_dim = d // heads
    hidden = config.intermediate_dim

    def linear(name, inputs, outputs):
        return Operation(
            name, "linear", ((batch, inputs), (inputs, outputs)), (batch, outputs), dtype_bytes
        )

    kv_cache = (batch, context, kv_heads * head_dim)
    attention = Operation(
        "attention",
        "attention",
        ((batch, 1, d), kv_cache, kv_cache),  # the new query, then the cached keys and values
        (batch, 1, d),
        dtype_bytes,
        {"num_heads": heads, "head_dim": head_dim, "seq_len": 1, "kv_len": context,
         "include_projections": False},
    )
    layer = [
        linear("q_proj", d, d),
        linear("k_proj", d, kv_heads * head_dim),
        linear("v_proj", d, kv_heads * head_dim),
        attention,
        linear("o_proj", d, d),
        linear("gate_proj", d, hidden),
        linear("up_proj", d, hidden),
        linear("down_proj", hidden, d),
    ]
    return layer * config.num_layers + [linear("lm_head", d, config.vocab_size)]
```

Each `linear` names its input shape, its weight shape and its output shape. The
attention operation reads the new query and the whole key-value cache; its projections
are the separate `linear` operations, so `include_projections` is off. The small
operations (normalization, activations, residual adds) are left out; they add little
compared with the weights.

## 4. Count the work

Estimate one step for a single sequence with 1,024 tokens of context:

```python
from neural_cost import estimate_operations

estimate = estimate_operations(decode_step(config, batch=1, context=1024))
print(f"{estimate.flops / 1e9:.1f} GFLOP, {estimate.total_bytes / 1e9:.2f} GB, "
      f"{estimate.arithmetic_intensity:.2f} FLOP/byte")
```

```text
14.8 GFLOP, 14.36 GB, 1.03 FLOP/byte
```

One token needs about 15 GFLOP, and 14.4 GB of memory traffic: every weight is read
once to produce it. That's about one FLOP per byte moved. This ratio, the
**arithmetic intensity**, decides which limit matters.

## 5. Compare with the hardware

An A100 can do 312 TFLOP/s of bfloat16 math and move 2.0 TB/s from memory. Describe it
and work out the shortest possible step time. The step can't finish faster than its
math at peak rate, or faster than its memory traffic at full bandwidth:

```python
from neural_cost import HardwareSpec

a100 = HardwareSpec("A100 80GB", peak_flops=312e12, memory_bandwidth=2.0e12)
print(f"ridge point: {a100.peak_flops / a100.memory_bandwidth:.0f} FLOP/byte")

compute_s = estimate.flops / a100.peak_flops
memory_s = estimate.total_bytes / a100.memory_bandwidth
bound_s = max(compute_s, memory_s)
print(f"compute {compute_s * 1e3:.2f} ms, memory {memory_s * 1e3:.2f} ms "
      f"-> at most {1 / bound_s:.0f} tokens/s")
```

```text
ridge point: 156 FLOP/byte
compute 0.05 ms, memory 7.18 ms -> at most 139 tokens/s
```

The math would take 0.05 ms; moving the weights takes 7.18 ms. The step is
**memory-bound**: its arithmetic intensity (1) is far below the A100's **ridge point**
(156), the intensity at which the two limits are equal. No kernel can generate more
than 139 tokens per second for one sequence on this GPU.

## 6. Batch the requests

Every sequence in a batch reuses the same weights, so batching adds math without
adding weight traffic. Estimate the step at several batch sizes:

```python
print("batch  FLOP/byte  step (ms)  tokens/s")
results = []
for batch in (1, 4, 16, 64, 256):
    est = estimate_operations(decode_step(config, batch=batch, context=1024))
    step_s = max(est.flops / a100.peak_flops, est.total_bytes / a100.memory_bandwidth)
    results.append((batch, est, step_s))
    print(f"{batch:5d}  {est.arithmetic_intensity:9.1f}  {step_s * 1e3:9.2f}  {batch / step_s:8.0f}")
```

```text
batch  FLOP/byte  step (ms)  tokens/s
    1        1.0       7.18       139
    4        4.0       7.39       541
   16       14.3       8.23      1944
   64       40.8      11.59      5521
  256       75.5      25.04     10225
```

Up to batch 16, the step barely gets slower, so throughput grows almost in proportion.
But intensity levels off well below the ridge point: each sequence brings its own
key-value cache, and that traffic grows with the batch. At a 1,024-token context the
step stays memory-bound even at batch 256.

## 7. Plot the roofline

Put each batch size on the A100's roofline chart:

```python
from neural_cost import RooflinePoint, save_roofline_svg

points = [
    RooflinePoint(
        arithmetic_intensity=est.arithmetic_intensity,
        flops=est.flops / step_s,
        label=f"batch {batch}",
        latency_ms=step_s * 1e3,
    )
    for batch, est, step_s in results
]
save_roofline_svg(
    "mistral_decode_roofline.svg", a100, points, title="Mistral-7B decode, 1024-token context"
)
```

Open `mistral_decode_roofline.svg` in a browser:

![Roofline chart: the five batch sizes climb the sloped bandwidth line and stay left of the ridge point at 156 FLOP/byte](../assets/tutorials/mistral-decode-roofline.svg)

All five points sit on the sloped, bandwidth-limited part of the roof. Moving right
means more math per byte, and the flat part, where compute limits, starts at the ridge.

## What you learned

- A model's config is enough to estimate its work and memory traffic.
- Arithmetic intensity, compared with the hardware's ridge point, tells you whether
  memory bandwidth or compute limits a workload.
- Decoding one sequence is memory-bound; batching raises intensity until the
  key-value cache traffic catches up.

These are lower bounds, the fastest any implementation could run. Real systems are
slower; [Find where the time goes](where-time-goes.md) measures and explains that gap.
For the serving techniques that change these numbers (paged attention, speculative
decoding, Mixture-of-Experts), see [Model LLM serving costs](../how-to/llm-serving.md).
