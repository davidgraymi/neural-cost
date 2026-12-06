---
title: "Run JAX on Apple Silicon"
description: "Install a JAX GPU plugin for Apple Silicon, select its backend, and compare it with the CPU."
---

JAX needs a plugin to use an Apple Silicon GPU. **Without one, JAX silently falls back
to the CPU**, even on a Mac with a GPU.

## Install a plugin

Install one of the two plugins, never both. They need different jax versions.

```bash
# Apple's official Metal plugin:
pip install "neural-cost[jax-metal]"

# The community jax-mps plugin:
pip install "neural-cost[jax-mps]"
```

`jax-metal` is Apple's Metal PJRT plugin.
[`jax-mps`](https://github.com/tillahoffmann/jax-mps) is a community PJRT plugin that
maps the StableHLO JAX emits onto MLX operations, which run on the Apple GPU. Both are
experimental. jax-mps has no float64, no sub-byte or fp8 dtypes, and runs on one
device only.

## Match the jax version

Each plugin works with one jax version, and the extras pin it for you:

| Extra | Pins | Python |
|---|---|---|
| `neural-cost[jax-mps]` | `jax>=0.11,<0.12`, `jaxlib>=0.11,<0.12` | 3.12 or newer; installs nothing on 3.11 |
| `neural-cost[jax-metal]` | `jax==0.4.34`, `jaxlib==0.4.34` | 3.13 or older; installs nothing on 3.14 and newer |

If you install the plugin yourself instead, match those versions. jax-mps is compiled
against one jaxlib minor version's StableHLO bytecode, so with a mismatched jaxlib, JIT
compilation fails with deserialization errors. If you upgrade jax, upgrade jax-mps to
the matching minor release. jax-metal 0.1.1, its latest release, only works with
jax/jaxlib 0.4.34. With a newer jaxlib the `METAL` device is listed, but every
computation fails with `unknown attribute code`, a StableHLO bytecode mismatch.

## Select a backend

JAX uses one platform per process, chosen by `JAX_PLATFORMS` before `import jax`. Use
`cpu`, `mps` (jax-mps) or `METAL` (jax-metal), and check with
`jax.devices()[0].platform`. Score each run against its own device with
`JaxAdapter().hardware()`.

`benchmarks/run.py` selects JAX's `mps` device itself. Without a plugin, it records
JAX's `mps` cases as skipped and names the plugin to install.

## Profile a Flax model

[`examples/jax_flax_apple_silicon.py`](https://github.com/davidgraymi/neural-cost/blob/main/examples/jax_flax_apple_silicon.py)
profiles an AlphaZero-style Flax ResNet with GroupNorm (batch 128, 8×8×119) end to
end. It shows the `JaxAdapter` call for a jitted Flax `apply` (weights as argument 0
with `parameter_argnums=(0,)`), device-aware specs, coverage, and the per-module
breakdown:

```bash
pip install "neural-cost[jax]" flax
JAX_PLATFORMS=cpu python examples/jax_flax_apple_silicon.py
python examples/jax_flax_apple_silicon.py --compare cpu,mps
```

For a closure such as `jax.jit(lambda x: model.apply(variables, x))`, use
`JaxAdapter().operations(fn, (obs,))`. Closed-over arrays are treated as parameters.

## Compare one JAX function across platforms

Point `neural-cost compare` at a zero-argument factory that returns
`(function, args)`, and list the platforms. Each platform runs in its own subprocess
with its own hardware spec:

```python
# bench.py
def build():
    import jax, jax.numpy as jnp
    net = jax.jit(lambda x, w: jnp.tanh(x @ w))
    return net, (jnp.ones((128, 512)), jnp.ones((512, 512)))
```

```bash
neural-cost compare bench.py:build --platforms cpu,mps
# Backend comparison (speedup vs cpu)
#   platform  device  median    speedup  hardware spec                                  roofline               coverage
#   cpu       cpu:0   0.251 ms  1.00x    Apple M3 (CPU) (0.84 TFLOP/s, 100 GB/s)        49.4% (compute-bound)  100%
#   mps       mps:0   ...
```

From Python: `compare_backends("bench.py:build", ["cpu", "mps"]).render()`. A
platform that fails (plugin missing, timeout) is listed with its error, and the other
platforms still run. `--baseline` picks the speedup reference and `--json` prints
machine-readable results.

## Known limitations

- On MPS, `jax.jit()` makes CNNs about 3× slower: XLA's Metal convolution lowering
  inserts extra memory-layout transposes for statically shaped graphs.
- `jax.jit()` gains most for LSTM (1.79× faster) and Transformer (1.12×), where XLA
  removes round trips through intermediate tensors.
