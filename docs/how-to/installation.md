---
title: "Install neural-cost"
description: "Install the core package, then add the extra for your framework."
---

neural-cost needs Python 3.11 or newer. Install the core package from
[PyPI](https://pypi.org/project/neural-cost/) with `pip` or [`uv`](https://docs.astral.sh/uv/):

```bash
pip install neural-cost
```

```bash
uv add neural-cost
```

The core package has no dependencies. It covers the static estimators, the
analytical serving and distributed models, and the CLI.

## Add a framework adapter

Install the extra for the framework you want to trace:

| Framework | Installation Command | Description |
|---|---|---|
| **PyTorch** | `pip install "neural-cost[torch]"` | PyTorch eager execution & FX graph tracer adapter |
| **JAX** | `pip install "neural-cost[jax]"` | JAX primitives and jaxpr tracing |
| **JAX on Apple Silicon (Metal)** | `pip install "neural-cost[jax-metal]"` | Apple's official Metal PJRT plugin (`JAX_PLATFORMS=METAL`); pins jax/jaxlib 0.4.34, Python ≤ 3.13 |
| **JAX on Apple Silicon (MPS)** | `pip install "neural-cost[jax-mps]"` | Community PJRT plugin that runs JAX on the Apple GPU through MLX (`JAX_PLATFORMS=mps`); pins jax/jaxlib 0.11.x, Python ≥ 3.12 |
| **TensorFlow** | `pip install "neural-cost[tensorflow]"` | TensorFlow / Keras layer adapter |
| **All Frameworks** | `pip install "neural-cost[torch,jax,tensorflow]"` | All supported deep learning framework adapters |
| **Development** | `pip install "neural-cost[dev]"` | Test suite (`pytest`, `pytest-cov`), linter and formatter (`ruff`) and type checker (`mypy`) |

## Add an exporter

Writing a [Perfetto trace](export.md) needs no extra. To log reports to an experiment
tracker, install its extra:

| Target | Installation Command |
|---|---|
| **TensorBoard** | `pip install "neural-cost[tensorboard]"` |
| **Weights & Biases** | `pip install "neural-cost[wandb]"` |
| **MLflow** | `pip install "neural-cost[mlflow]"` |

## Add the pytest plugin

To check [performance budgets in your tests](pytest-budgets.md), install the
`pytest` extra: `pip install "neural-cost[pytest]"`.

## Run JAX on an Apple GPU

JAX needs a plugin to use an Apple GPU. Follow
[Run JAX on Apple Silicon](jax-apple-silicon.md) to choose
one and match its version pins.

## Troubleshoot the setup

Run `neural-cost doctor` to check the setup. It prints one line per check, with a fix
for each problem, and exits with status 1 if any check fails:

```bash
neural-cost doctor
```

It checks:

- which frameworks are installed and which devices each sees (CUDA, MPS, Metal, TPU),
- JAX running on the CPU of an Apple Silicon Mac because no GPU plugin is installed or
  `JAX_PLATFORMS` is not set, and `jax-mps` and `jax-metal` installed together,
- version mismatches: jax against jaxlib, and the jax version each GPU plugin needs,
- devices missing from the spec tables, whose peaks you should measure with
  `neural-cost hardware --calibrate jax` or `adapter.hardware(measure="auto")`,
- CPU frequency scaling (Linux governors other than `performance`), Low Power Mode and
  battery power on macOS, which make timings noisy.

Add `--json` for machine-readable output, for example in CI:

```bash
neural-cost doctor --json
```
