---
title: "neural-cost documentation"
description: "Estimate a neural network's FLOPs and tensor traffic, measure its runtime, and explain the gap to the roofline lower bound."
---

# neural-cost documentation

neural-cost estimates a network's useful compute and compulsory memory traffic,
measures its runtime, and explains the gap to the roofline lower bound. PyTorch,
JAX and TensorFlow are optional adapters; the core package has no dependencies.

```bash
pip install neural-cost
```

The docs are split by what you need right now:

<div class="grid cards" markdown>

-   **Tutorials**

    ---

    New to neural-cost? Start here and run your first gap analysis.

    [Getting started](tutorials/getting-started.md)

-   **How-to guides**

    ---

    Steps for one task: detect your hardware, profile a Hugging Face model or a
    pipeline, attribute the gap, or run the benchmarks.

    [Detect or measure your hardware](how-to/hardware.md)

-   **Reference**

    ---

    What each command and adapter does, option by option.

    [CLI](reference/cli.md) · [Framework adapters](reference/adapters.md)

-   **Explanation**

    ---

    How neural-cost models a workload, how accurate it is, and the analytical
    models for LLM serving and distributed training.

    [How neural-cost works](explanation/concepts.md)

</div>
