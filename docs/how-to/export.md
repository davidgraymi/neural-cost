---
title: "Export reports to other tools"
description: "Open a report in Perfetto, or log it to TensorBoard, Weights & Biases or MLflow beside your training metrics."
---

Every `GapAnalysis` (from `nc.profile` or `nc.analyze_gap`) and `PipelineReport` can
be sent to the tools you already use. Each exporter imports its library only when you
call it, so install only the extra you need.

| Target | Call | Extra |
| --- | --- | --- |
| Perfetto / `chrome://tracing` | `report.save_chrome_trace("trace.json")` | none |
| TensorBoard | `report.log_to_tensorboard(writer, step)` | `neural-cost[tensorboard]` |
| Weights & Biases | `report.log_to_wandb()` | `neural-cost[wandb]` |
| MLflow | `report.log_to_mlflow()` | `neural-cost[mlflow]` |

The examples below use this report:

```python
import torch
import neural_cost as nc

x = torch.randn(64, 1024)
model = torch.nn.Sequential(torch.nn.Linear(1024, 2048), torch.nn.ReLU(), torch.nn.Linear(2048, 1024))
report = nc.profile(model, x)
```

## Open a report in Perfetto

```python
report.save_chrome_trace("trace.json")
```

Open [ui.perfetto.dev](https://ui.perfetto.dev) and drag `trace.json` onto it (or load
it in `chrome://tracing`). The trace has four tracks:

- **measured median**: one slice as long as the median time. Its arguments hold the
  device, the number of timed runs, the spread, the efficiency and the coverage.
- **timed samples**: every timed run, one after another, so you can see the spread.
- **roofline bound**: the fastest the workload could run on the hardware spec.
- **per-operation bounds**: each operation's own roofline bound, one after another.
  Click a slice to see its FLOPs, bytes, arithmetic intensity, regime and share of the
  bound.

The gap between the measured slice and the bound slices is the time to win back.
Operations in the per-operation track run back to back, so that track is at least
as long as the roofline bound, which assumes perfect overlap and fusion.

A `PipelineReport` shows the measured total above the stages laid end to end (median
× calls, then any unexplained remainder) and each stage's bound × calls. Each stage
with a roofline analysis also gets its own process with the four tracks above.

`nc.chrome_trace(report)` returns the same trace as a dict.

## Log to TensorBoard

```bash
pip install 'neural-cost[tensorboard]'
```

<!-- test: skip (needs tensorboard) -->
```python
from torch.utils.tensorboard import SummaryWriter

writer = SummaryWriter("runs/profile")
report.log_to_tensorboard(writer, step=0)
writer.close()
```

Pass a directory instead of a writer (`report.log_to_tensorboard("runs/profile")`) and
neural-cost opens a `SummaryWriter` from PyTorch, or from tensorboardX without PyTorch,
and closes it when done. Then run `tensorboard --logdir runs`. It shows:

- **Scalars** under `neural_cost/`: `median_seconds`, `lower_bound_seconds` (the
  roofline bound), `efficiency`, `coverage`, `samples`, `relative_spread`, achieved
  FLOP/s and bandwidth, and the rest of `nc.report_metrics(report)`.
- **Text**: the rendered report, with the device, hardware, regime and coverage.
- **Images**: the roofline chart with the measured workload on it. Pass `image=False`
  to skip it.

Log at your training step to follow efficiency as a model or its inputs change.

## Log to Weights & Biases

```bash
pip install 'neural-cost[wandb]'
```

<!-- test: skip (needs wandb and an account) -->
```python
import wandb

wandb.init(project="my-model")
report.log_to_wandb()
wandb.finish()
```

`log_to_wandb` logs the same metrics as TensorBoard to the active run (or the `run=`
you pass), puts the device, hardware, regime and coverage in the run summary, and
uploads an artifact of type `neural-cost-report` with three files:

- `report.json`: the saved report, which `neural-cost diff` reads
  (see [Compare two runs](compare-runs.md));
- `trace.json`: the Perfetto trace;
- `roofline.svg`: the roofline chart.

Logging again adds a version of the same artifact. Pass `artifact_name=` to keep
reports apart, and `step=` to log the metrics at a training step.

## Log to MLflow

```bash
pip install 'neural-cost[mlflow]'
```

<!-- test: skip (needs mlflow) -->
```python
import mlflow

with mlflow.start_run():
    report.log_to_mlflow()
```

`log_to_mlflow` logs the metrics with `mlflow.log_metrics`, sets the device, hardware,
regime and coverage as run tags, and uploads the same three files under the run's
`neural-cost/` artifact directory (`artifact_path=` changes it). Without an active
run, MLflow starts one.

## Report what you logged

A dashboard number travels without its context. With a report, keep the device, batch
size (the `input_shapes` tag), number of timed runs (`samples`), timing spread
(`relative_spread`) and coverage together. Never quote `efficiency` without the
`coverage` beside it: the bound covers only the operations neural-cost modeled.
