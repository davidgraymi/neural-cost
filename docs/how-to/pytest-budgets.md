---
title: "Check performance budgets in pytest"
description: "Fail a test when a model's measured time, roofline efficiency or coverage misses a budget, or when it got slower than a saved baseline."
---

The neural-cost pytest plugin keeps performance checks in your test suite. Mark a
test with a budget, profile the model with the `nc_profile` fixture, and the test
fails, printing the full report, when the measured run misses the budget.

Unlike [`neural-cost audit`](ci-budget.md), which checks the *theoretical* latency
floor and needs no GPU, the plugin *measures* the model on the machine running the
tests.

## Install the plugin

```bash
pip install "neural-cost[pytest]"
```

pytest loads the plugin automatically through its entry point; there is nothing to
add to `conftest.py`. Install the extra for your framework too, such as
`neural-cost[pytest,torch]`.

## Set a budget on a test

```python
import pytest
import torch

model = torch.nn.Sequential(torch.nn.Linear(512, 512), torch.nn.ReLU(), torch.nn.Linear(512, 512))
x = torch.randn(32, 512)


@pytest.mark.perf_budget(max_ms=5, min_efficiency=0.05, min_coverage=0.6)
def test_encoder_speed(nc_profile):
    nc_profile(model, x)
```

`nc_profile(model, *inputs, **kwargs)` calls [`nc.profile`](../reference/api/estimate-and-analyze.md),
checks the report against the marker and returns it, so the test can also assert on
the report directly. Keyword arguments go to `nc.profile`, for example
`hardware=` to score against a fixed spec rather than the detected one.

| Option | Fails the test when |
|---|---|
| `max_ms` | the median time is above this many milliseconds |
| `min_efficiency` | the roofline efficiency is below this fraction |
| `min_coverage` | the share of the workload neural-cost models is below this fraction |
| `max_regression` | the run is this fraction slower than its baseline (see below) |

Always set `min_coverage` beside `min_efficiency`: an efficiency that covers half
the workload says little about the whole.

A test with the marker must use the `nc_profile` fixture, or it errors.

## Allow for noise

Timings vary between runs, especially on shared CI machines. Three options make a
budget less flaky:

- `repeats=` and `warmup=` set the timed and untimed calls for each profile.
  More repeats make the median steadier.
- `tolerance=0.1` lets `max_ms` and `min_efficiency` miss by up to 10% before the
  test fails.

```python
@pytest.mark.perf_budget(max_ms=5, tolerance=0.1, repeats=50, warmup=10)
def test_encoder_speed_steady(nc_profile):
    nc_profile(model, x)
```

## Skip when the device is absent

`device=` skips the test unless PyTorch or JAX can see such a device: `"cpu"`,
`"gpu"` (any GPU), `"cuda"`, `"mps"` or `"tpu"`. Move the model to the device
yourself.

```python
@pytest.mark.perf_budget(max_ms=1, device="cuda")
def test_encoder_speed_gpu(nc_profile):
    nc_profile(model.cuda(), x.cuda())
```

## Compare with a saved baseline

Save each test's report on the main branch:

```bash
pytest tests/perf --perf-save perf-baseline
```

Each `nc_profile` call is saved as `<test id>.json` in the directory (a second
call in the same test adds `-2`). On a branch, compare against those files:

```bash
pytest tests/perf --perf-baseline perf-baseline
```

A test fails when its run is more than 10% slower than its baseline **and** the
difference is beyond the timing noise: the middle halves of the two runs' samples
don't overlap, as in [`neural-cost diff`](compare-runs.md). The failure shows the
diff. Change the allowance with `--perf-max-regression 0.05`, or for one test with
`max_regression=`. A test with no saved baseline passes with a warning.

The baseline and the candidate must run on the same machine for the comparison to
mean anything; the diff warns when the device or hardware spec differs.

## Read a failure

```text
performance budget missed:
  - median time 8.000 ms exceeds max_ms=5
  - roofline efficiency 0.4% is below min_efficiency=90.0%

Neural cost gap analysis
  coverage: 100.0% of 10 modules modeled
  hardware: Fake CPU (1.00 TFLOP/s, 100.0 GB/s)
  bound: 0.034 ms (compute 0.034 ms, memory 0.008 ms)
  observed: 8.000 ms (median of 3 runs on cpu, spread 0.0%)
  roofline efficiency: 0.4% (compute-bound)
  ...
```

Each missed budget is listed first, then the report: the device, the number of
timed runs, their spread and the coverage, which say how far to trust the numbers.
