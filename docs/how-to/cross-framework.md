---
title: "Check cross-framework consistency"
description: "Check that PyTorch, JAX and TensorFlow count the same model the same way."
---

A roofline efficiency of 4% tells you a workload is slow, not why. Before the gap can be
explained, every framework has to count the same model the same way. This page covers
that check; [gap attribution](attribution.md) splits the measured time into causes, and
[validation](../explanation/validation.md) publishes out-of-sample error on real hardware.

## How it works

Adapters see a model at different granularity. A PyTorch hook records one
`layernorm` op, while a JAX trace records the `reduce_sum`, `sub` and `rsqrt`
primitives that implement it. `JaxAdapter` fuses such elementwise chains, folds
bias adds into their matmul and collapses `q·kᵀ → softmax → ·v` into one
`attention` op, so tensor traffic is comparable across adapters; FLOPs still
follow each adapter's view. `flop_breakdown` separates
granularity-invariant **dense FLOPs** (contractions, 2 FLOPs per MAC) and
**unique parameters** from **auxiliary FLOPs** (point-wise work, which depends
on what the adapter captures). Causal attention is one case where adapters
legitimately differ: a fused causal `attention` op counts only the visible
lower triangle, while attention written out as `dot_general` plus a mask
counts the full score matrix it computes. Compare non-causal models, or
models built the same way, when you expect exact agreement. `cross_check`
then compares adapters against their median:

<!-- test: skip (fragment: needs the same model in all three frameworks) -->
```python
from neural_cost import cross_check
from neural_cost.adapters import JaxAdapter, TensorFlowAdapter, TorchAdapter

report = cross_check({
    "torch": TorchAdapter().operations(torch_model, torch_inputs),
    "jax": JaxAdapter().operations(jax_fn, (x, params)),
    "tensorflow": TensorFlowAdapter().operations(keras_model, tf_inputs),
}, rtol=0.0)
print(report.render())
```

The test suite builds an MLP, an NHWC CNN, a 2-layer `lax.scan` LSTM and
multi-head attention identically in all three frameworks. It asserts that the
dense FLOPs and parameter counts match each other exactly and match
closed-form values (`tests/test_cross_framework.py`). The five reference
architectures in `examples/architecture_comparison.py` also agree exactly. The
JAX tracer recurses into `jit`, `scan` (scaled by trip count), `while`,
`cond` and `custom_jvp`, handles arbitrary `dot_general` contractions and
NHWC convolutions, and tracks parameters through transposes and broadcasts.
