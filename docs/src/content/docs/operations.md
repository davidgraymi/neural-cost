---
title: "Operations and captured layers"
description: "Every operation kind, how attention and transposed convolutions are counted, and what each adapter captures."
section: "Reference"
order: 2
---

## Supported operation kinds

| Kind | Description |
|---|---|
| `linear` | Dense / fully-connected projection |
| `conv2d` | 2-D convolution (NCHW / OIHW) |
| `conv` | 1-D, 2-D or 3-D convolution, channels-first; `transposed`, grouped and depthwise variants |
| `matmul` | Raw matrix multiply |
| `embedding` | Token embedding lookup (read-only traffic model) |
| `attention` | Multi-head self- or cross-attention (QKV projections + softmax + output); causal and sliding-window masks count only visible pairs |
| `elementwise` | Point-wise ops (ReLU, exp, tanh, …) |
| `softmax` / `layernorm` / `batchnorm` | Normalisation ops |
| `rmsnorm` | Root Mean Square normalisation |
| `swiglu` | Gated linear unit with Swish activation |
| `pooling` | Max / average / adaptive / global pooling over 1 to 3 spatial dimensions |
| `moe` | Mixture-of-Experts sparse routing and expert FFN execution |
| `gather` / `scatter` | Indexed reads and in-place indexed updates; only touched elements count as traffic |
| `custom` | Caller-supplied explicit FLOP count |

A transposed `conv` counts `C_out / groups × prod(k)` MACs for every input
element (the fvcore/ptflops convention), so the zeros a strided transposed
convolution inserts are not counted. Plain 2-D convolutions keep the
`conv2d` kind. `estimate_conv` estimates any `conv` record.

Masked attention pairs are not useful work, so they are excluded.
`attention` ops accept `kv_len` (key length; defaults to `seq_len`), `causal`,
`window` (sliding window, requires `causal`) and `q_offset` (absolute position
of the first query). A causal prefill scores `T(T+1)/2` pairs, about half of
`T²`. A decode step against a 1024-token cache scores 1024 pairs per head.
The adapters fill these in from `scaled_dot_product_attention(is_causal=...)`,
`nn.MultiheadAttention(is_causal=...)`, Keras `use_causal_mask=True`, and the
key length. Arbitrary `attn_mask` tensors are still counted as dense.
`attention_visible_pairs(q_len, kv_len, causal=True, window=...)` returns the
per-head count.

Adapters automatically emit the right kind for each layer type:

| Framework | Captured layer types |
|---|---|
| **PyTorch** | `Linear`, `Conv1d/2d/3d`, `ConvTranspose1d/2d/3d`, `Max/Avg/AdaptiveMax/AdaptiveAvgPool1d/2d/3d`, `Embedding`, `RNN`, `GRU`, `LSTM`, `MultiheadAttention`, `LayerNorm`, `BatchNorm1d/2d/3d` |
| **TensorFlow** | `Dense`, `Conv1D/2D/3D`, `Conv1D/2D/3DTranspose`, `DepthwiseConv1D/2D`, `SeparableConv1D/2D` (as depthwise + pointwise), 1-D/2-D/3-D max, average and global pooling, `Embedding`, `GRU`, `LSTM`, `MultiHeadAttention`, `BatchNormalization`, `LayerNormalization` |
| **JAX** | `dot_general` (matmul), `conv_general_dilated` (1-D to 3-D conv; `conv_transpose` as a transposed conv), elementwise/comparison/reduction primitives, `gather`/`scatter`/`dynamic_slice`/`dynamic_update_slice`, and `scan`/`while`/`cond` bodies |
