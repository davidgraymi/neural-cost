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

    [Your first gap analysis](tutorials/getting-started.md)

-   **How-to guides**

    ---

    Steps for one task: install for your framework, detect your hardware,
    attribute the gap, model LLM serving or distributed training, or run the
    benchmarks.

    [Install neural-cost](how-to/installation.md)

-   **Reference**

    ---

    Every class, function and command, and what each operation kind counts.

    [Python API](reference/api/index.md) · [CLI](reference/cli.md) · [Operations](reference/operations.md)

-   **Explanation**

    ---

    How neural-cost models a workload, and how accurate it is.

    [Concepts](explanation/concepts.md) · [Validation](explanation/validation.md)

</div>
