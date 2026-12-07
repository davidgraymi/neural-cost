---
title: "Compare two runs"
description: "Save a report, change the model, and see whether it got faster, by how much, and why."
---

Save a report before a change and another after it, then compare them with
`neural-cost diff`. The diff says whether the median time changed by more than the
timing noise, which operations changed, and whether the two runs were measured the
same way.

## Save a baseline

From Python, profile the model and save the report:

```python
import torch
import neural_cost as nc

x = torch.randn(64, 1024)
model = torch.nn.Sequential(torch.nn.Linear(1024, 2048), torch.nn.ReLU(), torch.nn.Linear(2048, 1024))
nc.profile(model, x).save("baseline.json")
```

From the shell, add `--save` to `neural-cost profile` (see
[Profile from the command line](profile-from-cli.md)):

```bash
neural-cost profile bench.py:build --save baseline.json
```

A saved report is versioned JSON. It keeps what an honest comparison needs: the
device, the hardware spec, the input shapes, every timed sample, the coverage, the
per-operation breakdown and the neural-cost version. `nc.load_report("baseline.json")`
reads it back. A `PipelineReport` from [Profile a pipeline](pipelines.md) saves and
compares the same way.

## Make the change and save a candidate

```python
model = torch.nn.Sequential(torch.nn.Linear(1024, 4096), torch.nn.ReLU(), torch.nn.Linear(4096, 1024))
nc.profile(model, x).save("candidate.json")
```

## Compare

```bash
neural-cost diff baseline.json candidate.json
```

```text
Neural cost diff (GapAnalysis)
  time: 1.252 ms -> 2.902 ms, 131.7% slower (beyond timing noise: the runs' middle halves do not overlap)
  spread: baseline 1.5%, candidate 10.4%
  roofline efficiency: 22.5% -> 19.5%
  regime: compute-bound on both
  coverage: 66.7% -> 66.7%
  2 of 2 changed operations:
    0: share 50.0% -> 50.0%, FLOPs 268.4 MFLOP -> 536.9 MFLOP, bytes 9.2 MB -> 18.1 MB
    2: share 50.0% -> 50.0%, FLOPs 268.4 MFLOP -> 536.9 MFLOP, bytes 9.2 MB -> 18.1 MB
```

This run was on an Apple M1 CPU with PyTorch 2.15, batch 64, 30 timed runs per side.
Read it from the top:

- **time** is the change in median time. The change is **beyond timing noise** when
  the middle halves (interquartile ranges) of the two runs' samples don't overlap;
  **within timing noise** means rerun with more repeats before you trust the
  direction.
- **spread** is each run's interquartile range over its median. Above 10%, the run
  was noisy, like the candidate here; the change is large enough to be clear anyway.
- **roofline efficiency** and **regime** show whether the code got closer to the
  hardware limit, and whether it moved between memory- and compute-bound.
- **coverage** must be similar on both sides, or the bounds describe different parts
  of the workload.
- The operation rows list changes in share of the bound, FLOPs, bytes and regime.
  An operation present on only one side shows as `added` or `removed`.

A `WARNING` line means the runs are not comparable as they stand: the device, the
hardware spec or the input shapes differ. A `note` says the files were written by
different neural-cost versions, whose counting rules may differ.

In Python, `nc.diff_reports(nc.load_report("baseline.json"), nc.load_report("candidate.json"))`
returns the same comparison as a `ReportDiff`.

## Fail CI on a measured regression

`--fail-if-slower` makes `diff` exit with status `1` when the candidate's median time
is more than the given amount slower than the baseline's:

```bash
neural-cost diff baseline.json candidate.json --fail-if-slower 5%
```

The gate compares medians only. Run both sides on the same machine, and choose a
threshold above the spread you usually see, or noisy runners will fail builds at
random. `neural-cost audit` ([Gate CI on a performance budget](ci-budget.md)) checks a
theoretical latency floor instead, which needs no measurement.

`--json` prints the comparison, including `change`, `speedup`, `significant`,
`regression` and every operation row, for scripts.
