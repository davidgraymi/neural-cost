---
title: "Analyze portable operations"
description: "Describe a workload by hand and analyze it without any ML framework."
section: "How-to guides"
order: 2
---

Use this when your framework has no adapter, or when you only know the tensor
shapes. It needs only the core package.

Describe each operation, estimate the cost, then compare it with a measurement of
your own function:

```python
from neural_cost import (
    HardwareSpec,
    Operation,
    analyze_gap,
    benchmark,
    estimate_operations,
)

ops = [Operation("classifier", "linear", ((32, 768), (768, 1000)), (32, 1000), 2)]
estimate = estimate_operations(ops)

def run_inference():  # replace with the code you want to measure
    sum(range(100_000))

measurement = benchmark(run_inference, warmup=5, repeats=20)
hardware = HardwareSpec("GPU", peak_flops=312e12, memory_bandwidth=1.6e12)

print(analyze_gap(estimate, measurement, hardware).render())
```

To use the detected machine instead of a hand-written spec, call
`hardware, info = detect_hardware()`.

The fifth argument of `Operation` is the bytes per element. See the
[operations reference](../operations/) for the kinds you can use.

`benchmark` times synchronous Python or CPU functions. For GPU work, use the
adapter's `benchmark` method, which waits for the device.

The measured gap is expected. It includes launch overhead, synchronization,
framework behavior, unfused intermediates, workspaces, caches and imperfect
kernel use.
