"""Export reports to Perfetto, TensorBoard, W&B and MLflow (issue #187).

The loggers are tested against small fakes of each library, so they run
everywhere; the ``*_real`` tests repeat them with the library itself when it is
installed.
"""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

import neural_cost as nc
from neural_cost.analysis import analyze_gap
from neural_cost.estimate import estimate_operations
from neural_cost.hardware import HardwareSpec
from neural_cost.operations import Operation
from neural_cost.pipeline import PipelineReport, StageResult
from neural_cost.profiler import Measurement

CPU = HardwareSpec("Fake CPU", peak_flops=1e12, memory_bandwidth=1e11, device_type="cpu")
OPS = [
    Operation("fc1", "matmul", ((64, 64), (64, 64)), (64, 64)),
    Operation("act", "elementwise", ((64, 64),), (64, 64)),
]
SAMPLES = (0.9e-3, 0.95e-3, 1e-3, 1.05e-3, 1.1e-3)


def _gap(hardware=CPU, samples=SAMPLES):
    measurement = Measurement(1e-3, samples, device="cpu", peak_memory_bytes=4096)
    report = analyze_gap(
        estimate_operations(OPS),
        measurement,
        hardware,
        operations=OPS,
        coverage=nc.Coverage.from_counts(2, 0, ["sort"], unit="modules"),
    )
    return replace(report, input_shapes=((64, 64),))


def _pipeline(total=True):
    return PipelineReport(
        (
            StageResult("net/forward", 2, Measurement(1e-3, SAMPLES), 0.5, gap=_gap()),
            StageResult("env", 4, Measurement(1e-4, (1e-4,)), 0.1, note="no ops"),
        ),
        Measurement(4e-3, (4e-3, 4.1e-3, 3.9e-3), device="cpu") if total else None,
    )


# --- metrics and tags ------------------------------------------------------------------


def test_report_metrics_for_a_gap_analysis():
    gap = _gap()
    metrics = nc.report_metrics(gap)
    assert metrics["neural_cost/median_seconds"] == gap.observed_seconds
    assert metrics["neural_cost/lower_bound_seconds"] == gap.lower_bound_seconds
    assert metrics["neural_cost/efficiency"] == gap.efficiency
    assert metrics["neural_cost/coverage"] == pytest.approx(2 / 3)
    assert metrics["neural_cost/samples"] == 5
    assert metrics["neural_cost/peak_memory_bytes"] == 4096
    assert "neural_cost/fused_efficiency" not in nc.report_metrics(
        replace(gap, fused_efficiency=None)
    )
    assert all(isinstance(value, float) for value in metrics.values())


def test_report_metrics_leave_out_unmeasured_values():
    gap = replace(_gap(samples=(1e-3,)), measurement=None, coverage=None)
    metrics = nc.report_metrics(gap, prefix="")
    assert {"coverage", "samples", "relative_spread", "peak_memory_bytes"}.isdisjoint(metrics)
    gap = replace(gap, cache_efficiency=float("nan"))
    assert "cache_efficiency" not in nc.report_metrics(gap, prefix="")


def test_report_metrics_for_a_pipeline():
    metrics = nc.report_metrics(_pipeline(), prefix="nc.")
    assert metrics["nc.measured_total_seconds"] == 4e-3
    assert metrics["nc.unexplained_ratio"] == pytest.approx(0.4)
    assert metrics["nc.stages/net_forward/total_seconds"] == pytest.approx(2e-3)
    assert metrics["nc.stages/net_forward/calls"] == 2
    assert "nc.stages/net_forward/efficiency" in metrics
    assert "nc.stages/net_forward/median_seconds" not in metrics
    assert "nc.stages/env/efficiency" not in metrics
    assert "nc.measured_total_seconds" not in nc.report_metrics(_pipeline(total=False))


def test_report_tags():
    tags = nc.report_tags(_gap())
    assert tags["neural_cost/device"] == "cpu"
    assert tags["neural_cost/hardware"] == "Fake CPU"
    assert tags["neural_cost/bottleneck"] == _gap().bottleneck
    assert tags["neural_cost/input_shapes"] == "[[64, 64]]"
    assert tags["neural_cost/neural_cost_version"] == nc.__version__
    assert "modules" in tags["neural_cost/coverage"]
    bare = nc.report_tags(replace(_gap(), measurement=None, hardware=None, input_shapes=()), "")
    assert {"device", "hardware", "input_shapes"}.isdisjoint(bare)
    pipeline = nc.report_tags(_pipeline(), "")
    assert pipeline["kind"] == "PipelineReport"
    assert pipeline["device"] == "cpu"
    assert pipeline["hardware"] == "Fake CPU"


def test_exporters_reject_other_objects(tmp_path):
    for call in (
        lambda: nc.report_metrics(object()),
        lambda: nc.chrome_trace(object()),
        lambda: nc.log_to_tensorboard(object(), FakeWriter()),
    ):
        with pytest.raises(TypeError, match="GapAnalysis or PipelineReport"):
            call()


# --- Perfetto ------------------------------------------------------------------------


def _slices(trace, tid=None, pid=1):
    return [
        event
        for event in trace["traceEvents"]
        if event["ph"] == "X" and event["pid"] == pid and (tid is None or event["tid"] == tid)
    ]


def _thread_names(trace, pid=1):
    return {
        event["tid"]: event["args"]["name"]
        for event in trace["traceEvents"]
        if event["ph"] == "M" and event["name"] == "thread_name" and event["pid"] == pid
    }


def test_chrome_trace_puts_bounds_beside_measured_time(tmp_path):
    gap = _gap()
    path = gap.save_chrome_trace(tmp_path / "trace.json")
    trace = json.loads(path.read_text())
    assert trace["metadata"]["hardware"] == "Fake CPU"
    assert _thread_names(trace) == {
        1: "measured median",
        2: "timed samples",
        3: "roofline bound",
        4: "per-operation bounds",
    }
    (median,) = _slices(trace, 1)
    assert median["dur"] == pytest.approx(1e3)  # microseconds
    assert median["args"]["samples"] == 5
    samples = _slices(trace, 2)
    assert [event["dur"] for event in samples] == pytest.approx([s * 1e6 for s in SAMPLES])
    assert samples[1]["ts"] == pytest.approx(samples[0]["dur"])
    (bound,) = _slices(trace, 3)
    assert bound["dur"] == pytest.approx(gap.lower_bound_seconds * 1e6)
    operations = _slices(trace, 4)
    assert [event["name"] for event in operations] == ["fc1", "act"]
    assert operations[0]["args"]["flops"] == gap.layer_analyses[0].flops
    assert operations[1]["ts"] == pytest.approx(operations[0]["dur"])
    process = next(e for e in trace["traceEvents"] if e["name"] == "process_name")
    assert process["args"]["name"] == "neural-cost on Fake CPU"


def test_chrome_trace_without_hardware_or_measurement():
    gap = replace(_gap(), hardware=None, measurement=None, coverage=None)
    trace = nc.chrome_trace(gap)
    assert _slices(trace, 2) == []
    (median,) = _slices(trace, 1)
    assert "device" not in median["args"]
    process = next(e for e in trace["traceEvents"] if e["name"] == "process_name")
    assert process["args"]["name"] == "neural-cost"


def test_chrome_trace_for_a_pipeline(tmp_path):
    trace = json.loads(_pipeline().save_chrome_trace(tmp_path / "pipeline.json").read_text())
    (total,) = _slices(trace, 1)
    assert total["dur"] == pytest.approx(4e3)
    stages = _slices(trace, 2)
    assert [event["name"] for event in stages] == ["net/forward", "env", "unexplained"]
    assert stages[2]["dur"] == pytest.approx(1.6e3)
    (bound,) = _slices(trace, 3)
    assert bound["name"] == "net/forward bound"
    assert _thread_names(trace, pid=2)[4] == "per-operation bounds"  # the stage's own process
    assert _slices(trace, pid=3) == []  # env has no roofline analysis

    overlapping = replace(_pipeline(), measured_total=Measurement(1e-3, (1e-3,)))
    assert "unexplained" not in [e["name"] for e in _slices(nc.chrome_trace(overlapping), 2)]
    untimed = nc.chrome_trace(_pipeline(total=False))
    assert _slices(untimed, 1) == []


# --- TensorBoard ---------------------------------------------------------------------


class FakeWriter:
    def __init__(self, logdir=None):
        self.logdir = logdir
        self.scalars, self.texts, self.figures = {}, {}, {}
        self.flushed = self.closed = False

    def add_scalar(self, tag, value, step):
        self.scalars[tag] = (value, step)

    def add_text(self, tag, text, step):
        self.texts[tag] = text

    def add_figure(self, tag, figure, step):
        self.figures[tag] = figure

    def flush(self):
        self.flushed = True

    def close(self):
        self.closed = True


def test_log_to_tensorboard_writes_scalars_text_and_roofline():
    pytest.importorskip("matplotlib")
    gap, writer = _gap(), FakeWriter()
    gap.log_to_tensorboard(writer, step=7)
    assert writer.scalars["neural_cost/efficiency"] == (gap.efficiency, 7)
    assert "roofline efficiency" in writer.texts["neural_cost/report"]
    assert "- device: cpu" in writer.texts["neural_cost/report"]
    assert type(writer.figures["neural_cost/roofline"]).__name__ == "Figure"
    assert writer.flushed and not writer.closed


def test_log_to_tensorboard_for_a_pipeline_draws_each_stage():
    pytest.importorskip("matplotlib")
    writer = FakeWriter()
    nc.log_to_tensorboard(_pipeline(), writer, prefix="")
    assert set(writer.figures) == {"stages/net_forward/roofline"}
    assert "stages/env/share" in writer.scalars


def test_log_to_tensorboard_without_image_or_hardware():
    writer = FakeWriter()
    nc.log_to_tensorboard(_gap(), writer, image=False)
    nc.log_to_tensorboard(replace(_gap(), hardware=None), writer)
    assert writer.figures == {}


def test_log_to_tensorboard_opens_and_closes_a_writer_for_a_directory(tmp_path, monkeypatch):
    opened = []

    class Writer(FakeWriter):
        def __init__(self, logdir):
            super().__init__(logdir)
            opened.append(self)

    fake = ModuleType("torch.utils.tensorboard")
    fake.SummaryWriter = Writer
    monkeypatch.setitem(sys.modules, "torch.utils.tensorboard", fake)
    nc.log_to_tensorboard(_gap(), tmp_path / "runs", image=False)
    assert opened[0].logdir == str(tmp_path / "runs") and opened[0].closed


def test_tensorboard_writer_falls_back_to_tensorboardx(tmp_path, monkeypatch):
    fake = ModuleType("tensorboardX")
    fake.SummaryWriter = FakeWriter
    monkeypatch.setitem(sys.modules, "torch.utils.tensorboard", None)
    monkeypatch.setitem(sys.modules, "tensorboardX", fake)
    nc.log_to_tensorboard(_gap(), str(tmp_path), image=False)

    monkeypatch.setitem(sys.modules, "tensorboardX", None)
    with pytest.raises(ImportError, match="neural-cost\\[tensorboard\\]"):
        nc.log_to_tensorboard(_gap(), str(tmp_path))


def test_roofline_figure_needs_hardware_and_matplotlib(monkeypatch):
    with pytest.raises(ValueError, match="no hardware spec"):
        nc.roofline_figure(replace(_gap(), hardware=None))
    monkeypatch.setitem(sys.modules, "matplotlib.figure", None)
    with pytest.raises(ImportError, match="matplotlib"):
        nc.roofline_figure(_gap())


def test_roofline_figure_without_achieved_bandwidth():
    pytest.importorskip("matplotlib")
    figure = nc.roofline_figure(replace(_gap(), achieved_bandwidth=0.0))
    assert len(figure.axes[0].collections) == 0  # no measured point to draw


def test_log_to_tensorboard_real(tmp_path):
    pytest.importorskip("matplotlib")
    tensorboard = pytest.importorskip("tensorboard.backend.event_processing.event_accumulator")
    try:
        from torch.utils.tensorboard import SummaryWriter
    except ImportError:
        SummaryWriter = pytest.importorskip("tensorboardX").SummaryWriter
    writer = SummaryWriter(str(tmp_path))
    _gap().log_to_tensorboard(writer, step=3)
    writer.close()
    events = tensorboard.EventAccumulator(str(tmp_path))
    events.Reload()
    assert "neural_cost/efficiency" in events.Tags()["scalars"]
    assert "neural_cost/roofline" in events.Tags()["images"]


# --- Weights & Biases ----------------------------------------------------------------


class FakeArtifact:
    def __init__(self, name, type):
        self.name, self.type, self.files = name, type, {}

    def add_file(self, local_path, name, policy):
        self.files[name] = Path(local_path).read_text()


class FakeRun:
    def __init__(self):
        self.logged, self.summary, self.artifacts = [], {}, []

    def log(self, metrics, step=None):
        self.logged.append((metrics, step))

    def log_artifact(self, artifact):
        self.artifacts.append(artifact)


@pytest.fixture
def fake_wandb(monkeypatch):
    module = ModuleType("wandb")
    module.run = None
    module.Artifact = FakeArtifact
    monkeypatch.setitem(sys.modules, "wandb", module)
    return module


def test_log_to_wandb_logs_metrics_summary_and_artifact(fake_wandb):
    run = fake_wandb.run = FakeRun()
    gap = _gap()
    gap.log_to_wandb(step=5)
    ((metrics, step),) = run.logged
    assert step == 5 and metrics["neural_cost/efficiency"] == gap.efficiency
    assert run.summary["neural_cost/hardware"] == "Fake CPU"
    (artifact,) = run.artifacts
    assert (artifact.name, artifact.type) == ("neural-cost-report", "neural-cost-report")
    assert set(artifact.files) == {"report.json", "trace.json", "roofline.svg"}
    saved = tmp_report(artifact.files["report.json"])
    assert saved.efficiency == pytest.approx(gap.efficiency)


def tmp_report(text):
    import tempfile

    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "report.json"
        path.write_text(text)
        return nc.load_report(path)


def test_log_to_wandb_with_a_run_and_a_pipeline(fake_wandb):
    run = FakeRun()
    _pipeline().log_to_wandb(run, artifact_name="pipeline")
    (artifact,) = run.artifacts
    assert artifact.name == "pipeline"
    assert set(artifact.files) == {"report.json", "trace.json", "roofline-net_forward.svg"}


def test_log_to_wandb_needs_a_run_and_wandb(fake_wandb, monkeypatch):
    with pytest.raises(RuntimeError, match="wandb.init"):
        nc.log_to_wandb(_gap())
    monkeypatch.setitem(sys.modules, "wandb", None)
    with pytest.raises(ImportError, match="neural-cost\\[wandb\\]"):
        nc.log_to_wandb(_gap())


def test_log_to_wandb_real(tmp_path, monkeypatch):
    wandb = pytest.importorskip("wandb")
    monkeypatch.setenv("WANDB_MODE", "offline")
    monkeypatch.setenv("WANDB_SILENT", "true")
    run = wandb.init(project="neural-cost-test", dir=str(tmp_path))
    try:
        _gap().log_to_wandb(run)
        assert run.summary["neural_cost/hardware"] == "Fake CPU"
    finally:
        run.finish()


# --- MLflow --------------------------------------------------------------------------


@pytest.fixture
def fake_mlflow(monkeypatch):
    calls = SimpleNamespace(metrics=None, step=None, tags=None, artifacts=None, path=None)
    module = ModuleType("mlflow")

    def log_metrics(metrics, step=None):
        calls.metrics, calls.step = metrics, step

    def set_tags(tags):
        calls.tags = tags

    def log_artifacts(local_dir, artifact_path=None):
        calls.artifacts = sorted(path.name for path in Path(local_dir).iterdir())
        calls.path = artifact_path

    module.log_metrics, module.set_tags, module.log_artifacts = log_metrics, set_tags, log_artifacts
    monkeypatch.setitem(sys.modules, "mlflow", module)
    return calls


def test_log_to_mlflow_logs_metrics_tags_and_artifacts(fake_mlflow):
    gap = _gap()
    gap.log_to_mlflow(step=2)
    assert fake_mlflow.step == 2
    assert fake_mlflow.metrics["neural_cost/efficiency"] == gap.efficiency
    assert fake_mlflow.tags["neural_cost/device"] == "cpu"
    assert fake_mlflow.artifacts == ["report.json", "roofline.svg", "trace.json"]
    assert fake_mlflow.path == "neural-cost"

    _pipeline().log_to_mlflow(artifact_path="pipeline", prefix="")
    assert "stages/env/share" in fake_mlflow.metrics
    assert fake_mlflow.path == "pipeline"


def test_log_to_mlflow_needs_mlflow(monkeypatch):
    monkeypatch.setitem(sys.modules, "mlflow", None)
    with pytest.raises(ImportError, match="neural-cost\\[mlflow\\]"):
        nc.log_to_mlflow(_gap())


def test_log_to_mlflow_real(tmp_path, monkeypatch):
    mlflow = pytest.importorskip("mlflow")
    monkeypatch.chdir(tmp_path)  # the default artifact store is ./mlartifacts or ./mlruns
    monkeypatch.setenv("MLFLOW_DISABLE_AGENT_HINT", "1")
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path / 'mlflow.db'}")
    with mlflow.start_run() as run:
        _gap().log_to_mlflow()
    data = mlflow.get_run(run.info.run_id).data
    assert data.tags["neural_cost/hardware"] == "Fake CPU"
    assert "neural_cost/efficiency" in data.metrics
    names = [
        item.path for item in mlflow.MlflowClient().list_artifacts(run.info.run_id, "neural-cost")
    ]
    assert "neural-cost/report.json" in names


def test_write_artifacts_without_hardware(tmp_path):
    files = nc.write_artifacts(replace(_gap(), hardware=None), tmp_path)
    assert [path.name for path in files] == ["report.json", "trace.json"]
