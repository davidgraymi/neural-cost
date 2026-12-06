# neural-cost

[![PyPI - Version](https://img.shields.io/pypi/v/neural-cost.svg?logo=pypi&label=PyPI&logoColor=gold)](https://pypi.org/project/neural-cost/)
[![PyPI - Python Version](https://img.shields.io/pypi/pyversions/neural-cost.svg?logo=python&logoColor=white)](https://pypi.org/project/neural-cost/)
[![CI](https://github.com/davidgraymi/neural-cost/actions/workflows/ci.yml/badge.svg)](https://github.com/davidgraymi/neural-cost/actions/workflows/ci.yml)
[![Coverage](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/davidgraymi/neural-cost/badges/coverage.json)](https://github.com/davidgraymi/neural-cost/actions/workflows/ci.yml)
[![Typed](https://img.shields.io/badge/typing-py.typed-blue)](https://peps.python.org/pep-0561/)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![PyPI - Downloads](https://img.shields.io/pypi/dm/neural-cost.svg?color=blue&label=Downloads)](https://pypi.org/project/neural-cost/)

**Find out how far your neural network runs from the limit of your hardware, in PyTorch, JAX or TensorFlow.**

[Website](https://davidmgray.com/neural-cost/) • [Documentation](https://davidmgray.com/neural-cost/docs/) • [PyPI](https://pypi.org/project/neural-cost/) • [Issues](https://github.com/davidgraymi/neural-cost/issues) • [Releases](https://github.com/davidgraymi/neural-cost/releases)

## Install

```bash
pip install "neural-cost[torch]"   # or: uv add "neural-cost[torch]"
```

The core package has **zero dependencies**. Frameworks are optional extras:
`[torch]`, `[jax]`, `[tensorflow]` ([all options](https://davidmgray.com/neural-cost/docs/how-to/installation/)).

## Quickstart

```python
import torch
from neural_cost import analyze_gap, detect_hardware, estimate_operations
from neural_cost.adapters import TorchAdapter

model = torch.nn.Sequential(torch.nn.Linear(1024, 4096), torch.nn.Linear(4096, 1024))
x = torch.randn(64, 1024)

adapter = TorchAdapter(use_profiler=False)
ops = adapter.operations(model, (x,))
measurement = adapter.benchmark(model, x, warmup=10, repeats=40)
hardware, _ = detect_hardware(device="cpu")
report = analyze_gap(estimate_operations(ops), measurement, hardware, coverage=adapter.coverage)
print(report.render())
```

```text
Neural cost gap analysis
  coverage: 100.0% of 2 modules modeled
  bound: 0.565 ms (compute 0.565 ms, memory 0.530 ms)
  observed: 2.796 ms
  roofline efficiency: 20.2% (compute-bound)
  achieved: 383.976 GFLOP/s, 12.944 GB/s
  next: Compute-bound: consider faster kernels, tensor cores, or greater parallelism.
  next: Large roofline gap: inspect launch overhead, synchronization, shape padding, and data movement.
```

Measured on an Apple M1 CPU with PyTorch 2.15: batch 64, median of 40 runs, 2.9%
timing spread, 100% coverage. Your numbers will differ.

No framework installed? `pip install neural-cost`, then:

```bash
neural-cost profile --arch transformer --seq-len 2048 --embed-dim 4096 --num-layers 32
```

## Documentation

| You want to | Start here |
|---|---|
| **Learn** by profiling a first model | [Your first gap analysis](https://davidmgray.com/neural-cost/docs/tutorials/getting-started/) · [Estimate an LLM's decode speed](https://davidmgray.com/neural-cost/docs/tutorials/llm-decode-roofline/) · [Find where the time goes](https://davidmgray.com/neural-cost/docs/tutorials/where-time-goes/) |
| **Do** a specific task | [Install](https://davidmgray.com/neural-cost/docs/how-to/installation/) · [Attribute the gap](https://davidmgray.com/neural-cost/docs/how-to/attribution/) · [Detect hardware](https://davidmgray.com/neural-cost/docs/how-to/hardware/) · [Profile memory](https://davidmgray.com/neural-cost/docs/how-to/memory/) · [LLM serving](https://davidmgray.com/neural-cost/docs/how-to/llm-serving/) · [Distributed training](https://davidmgray.com/neural-cost/docs/how-to/distributed/) · [Hugging Face models](https://davidmgray.com/neural-cost/docs/how-to/huggingface/) · [Pipelines](https://davidmgray.com/neural-cost/docs/how-to/pipelines/) · [Benchmarks](https://davidmgray.com/neural-cost/docs/how-to/benchmarks/) |
| **Look up** details | [Python API](https://davidmgray.com/neural-cost/docs/reference/api/) · [CLI](https://davidmgray.com/neural-cost/docs/reference/cli/) · [Framework adapters](https://davidmgray.com/neural-cost/docs/reference/adapters/) · [Operations](https://davidmgray.com/neural-cost/docs/reference/operations/) |
| **Understand** the model and its limits | [Concepts and current scope](https://davidmgray.com/neural-cost/docs/explanation/concepts/) · [Validation results](https://davidmgray.com/neural-cost/docs/explanation/validation/) |

## AI coding agents

The package ships an agent skill that matches the installed API:

```bash
neural-cost skill --install ~/.claude/skills   # Claude Code; or .claude/skills per project
neural-cost skill --agents-md                  # print as an AGENTS.md section
```

See [Install the agent skill](https://davidmgray.com/neural-cost/docs/how-to/agent-skill/).

## Contributing

See the [contributing guide](https://davidmgray.com/neural-cost/docs/how-to/contributing/). Licensed under [Apache 2.0](https://github.com/davidgraymi/neural-cost/blob/main/LICENSE).
