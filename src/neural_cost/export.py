"""Export reports to Perfetto, TensorBoard, Weights & Biases and MLflow.

Each exporter takes a ``GapAnalysis`` or ``PipelineReport`` (the same reports
``save`` writes) and imports its library only when called, so the core package
keeps zero mandatory dependencies:

- ``save_chrome_trace`` writes Chrome trace JSON with the measured time beside
  the roofline bound of every operation. Open it in https://ui.perfetto.dev or
  ``chrome://tracing``. It needs no extra.
- ``log_to_tensorboard`` writes the scalars from ``report_metrics``, the report
  as text and the roofline chart as an image (extra ``neural-cost[tensorboard]``).
- ``log_to_wandb`` and ``log_to_mlflow`` log the same scalars, tag the run with
  the device, hardware and regime, and upload the saved report, its trace and
  the roofline chart as an artifact (extras ``neural-cost[wandb]`` and
  ``neural-cost[mlflow]``).

Every metric name starts with ``prefix`` (``"neural_cost/"`` by default) and
times are in seconds. Values that are not measured (no coverage, fewer than
three samples for a spread) are left out rather than logged as zero.
"""

from __future__ import annotations

import json
import math
import re
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeAlias

if TYPE_CHECKING:
    from .analysis import GapAnalysis
    from .pipeline import PipelineReport

Report: TypeAlias = "GapAnalysis | PipelineReport"

DEFAULT_PREFIX = "neural_cost/"
_US = 1e6  # Chrome trace timestamps and durations are in microseconds.


def _check(report: Any) -> None:
    from .analysis import GapAnalysis
    from .pipeline import PipelineReport

    if not isinstance(report, (GapAnalysis, PipelineReport)):
        raise TypeError(
            f"cannot export a {type(report).__name__}; export a GapAnalysis or PipelineReport"
        )


def _key(name: str) -> str:
    """A stage name with the characters metric names don't allow replaced by ``_``."""
    return re.sub(r"[^\w\-. ]", "_", name) or "_"


def _finite(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _gap_metrics(gap: GapAnalysis) -> dict[str, float | None]:
    measurement = gap.measurement
    return {
        "median_seconds": gap.observed_seconds,
        "lower_bound_seconds": gap.lower_bound_seconds,
        "compute_bound_seconds": gap.compute_bound_seconds,
        "bandwidth_bound_seconds": gap.bandwidth_bound_seconds,
        "efficiency": gap.efficiency,
        "fused_efficiency": gap.fused_efficiency,
        "cache_efficiency": gap.cache_efficiency,
        "achieved_flops": gap.achieved_flops,
        "achieved_bandwidth": gap.achieved_bandwidth,
        "coverage": gap.coverage.fraction if gap.coverage is not None else None,
        "samples": len(measurement.samples_seconds) if measurement is not None else None,
        "relative_spread": measurement.relative_spread if measurement is not None else None,
        "peak_memory_bytes": measurement.peak_memory_bytes if measurement is not None else None,
    }


def report_metrics(report: Report, prefix: str = DEFAULT_PREFIX) -> dict[str, float]:
    """The report's numbers as flat scalar metrics, as every logger here writes them.

    For a ``GapAnalysis``: ``median_seconds``, ``lower_bound_seconds`` (the
    roofline bound), ``compute_bound_seconds``, ``bandwidth_bound_seconds``,
    ``efficiency``, ``achieved_flops``, ``achieved_bandwidth`` and, when known,
    ``fused_efficiency``, ``cache_efficiency``, ``coverage`` (the modeled
    fraction), ``samples``, ``relative_spread`` and ``peak_memory_bytes``.

    For a ``PipelineReport``: ``stage_sum_seconds`` and, with an end-to-end
    measurement, ``measured_total_seconds`` and ``unexplained_ratio``; then for
    each stage ``stages/<name>/total_seconds``, ``per_call_seconds``, ``calls``
    and ``share``, plus its roofline metrics when the stage has one.

    Args:
        report: A ``GapAnalysis`` or ``PipelineReport``.
        prefix: Put in front of every name.

    Returns:
        Metric name to value. Values that were not measured are left out.

    Raises:
        TypeError: For any other kind of report.
    """
    from .analysis import GapAnalysis

    _check(report)
    raw: dict[str, float | None]
    if isinstance(report, GapAnalysis):
        raw = _gap_metrics(report)
    else:
        total = report.measured_total
        raw = {
            "stage_sum_seconds": report.stage_sum_seconds,
            "measured_total_seconds": total.median_seconds if total is not None else None,
            "unexplained_ratio": report.unexplained_ratio,
        }
        for stage in report.stages:
            base = f"stages/{_key(stage.name)}/"
            raw[base + "total_seconds"] = stage.total_seconds
            raw[base + "per_call_seconds"] = stage.per_call_seconds
            raw[base + "calls"] = stage.calls
            raw[base + "share"] = stage.share
            if stage.gap is not None:
                for name, value in _gap_metrics(stage.gap).items():
                    if name != "median_seconds":  # per_call_seconds already
                        raw[base + name] = value
    return {
        prefix + name: number
        for name, value in raw.items()
        if (number := _finite(value)) is not None
    }


def report_tags(report: Report, prefix: str = DEFAULT_PREFIX) -> dict[str, str]:
    """Text facts about the report, for run tags: device, hardware, regime and coverage.

    Args:
        report: A ``GapAnalysis`` or ``PipelineReport``.
        prefix: Put in front of every name.

    Returns:
        Tag name to value: ``kind``, ``neural_cost_version`` and, when known,
        ``device``, ``hardware``, ``bottleneck``, ``coverage`` and ``input_shapes``.

    Raises:
        TypeError: For any other kind of report.
    """
    from . import __version__
    from .analysis import GapAnalysis

    _check(report)
    tags: dict[str, str | None] = {
        "kind": type(report).__name__,
        "neural_cost_version": __version__,
    }
    if isinstance(report, GapAnalysis):
        tags["device"] = report.measurement.device if report.measurement is not None else None
        tags["hardware"] = report.hardware.name if report.hardware is not None else None
        tags["bottleneck"] = report.bottleneck
        tags["coverage"] = report.coverage.summary() if report.coverage is not None else None
        if report.input_shapes:
            tags["input_shapes"] = str([list(shape) for shape in report.input_shapes])
    else:
        measurements = [report.measured_total, *(stage.measurement for stage in report.stages)]
        tags["device"] = next((m.device for m in measurements if m is not None and m.device), None)
        tags["hardware"] = next(
            (s.gap.hardware.name for s in report.stages if s.gap and s.gap.hardware), None
        )
    return {prefix + name: value for name, value in tags.items() if value}


def _gaps(report: Report) -> Iterator[tuple[str, GapAnalysis]]:
    """``(name prefix, analysis)`` for the report and each pipeline stage that has one."""
    from .analysis import GapAnalysis

    if isinstance(report, GapAnalysis):
        yield "", report
        return
    for stage in report.stages:
        if stage.gap is not None:
            yield f"stages/{_key(stage.name)}/", stage.gap


# --- Perfetto / Chrome trace JSON ------------------------------------------------------


def _meta(pid: int, tid: int | None, name: str, value: Any) -> dict[str, Any]:
    event: dict[str, Any] = {"ph": "M", "pid": pid, "name": name, "args": {}}
    if tid is not None:
        event["tid"] = tid
    event["args"]["sort_index" if name.endswith("sort_index") else "name"] = value
    return event


def _slice(
    pid: int, tid: int, name: str, start: float, seconds: float, cat: str, **args: Any
) -> dict[str, Any]:
    from ._serialize import to_jsonable

    return {
        "ph": "X",
        "pid": pid,
        "tid": tid,
        "name": name,
        "cat": cat,
        "ts": start * _US,
        "dur": max(seconds, 0.0) * _US,
        "args": to_jsonable({key: value for key, value in args.items() if value is not None}),
    }


def _gap_trace(gap: GapAnalysis, pid: int, title: str) -> list[dict[str, Any]]:
    """One process per analysis: measured time on top, roofline bounds below."""
    measurement = gap.measurement
    events = [_meta(pid, None, "process_name", title), _meta(pid, None, "process_sort_index", pid)]
    tracks = ["measured median", "timed samples", "roofline bound", "per-operation bounds"]
    for tid, track in enumerate(tracks, start=1):
        events += [_meta(pid, tid, "thread_name", track), _meta(pid, tid, "thread_sort_index", tid)]
    events.append(
        _slice(
            pid,
            1,
            "measured median",
            0.0,
            gap.observed_seconds,
            "measured",
            device=measurement.device if measurement is not None else None,
            samples=len(measurement.samples_seconds) if measurement is not None else None,
            relative_spread=measurement.relative_spread if measurement is not None else None,
            efficiency=gap.efficiency,
            coverage=gap.coverage.summary() if gap.coverage is not None else None,
        )
    )
    start = 0.0
    for index, sample in enumerate(measurement.samples_seconds if measurement else ()):
        events.append(_slice(pid, 2, f"sample {index + 1}", start, sample, "measured"))
        start += sample
    events.append(
        _slice(
            pid,
            3,
            f"{gap.bottleneck}-bound roofline bound",
            0.0,
            gap.lower_bound_seconds,
            "roofline",
            compute_bound_ms=gap.compute_bound_seconds * 1e3,
            memory_bound_ms=gap.bandwidth_bound_seconds * 1e3,
            efficiency=gap.efficiency,
            hardware=gap.hardware.name if gap.hardware is not None else None,
        )
    )
    start = 0.0
    for layer in gap.layer_analyses:
        events.append(
            _slice(
                pid,
                4,
                layer.name,
                start,
                layer.lower_bound_seconds,
                layer.kind,
                kind=layer.kind,
                regime=f"{layer.bottleneck}-bound",
                flops=layer.flops,
                bytes=layer.total_bytes,
                flop_per_byte=layer.arithmetic_intensity,
                compute_bound_ms=layer.compute_bound_seconds * 1e3,
                memory_bound_ms=layer.bandwidth_bound_seconds * 1e3,
                share_of_bound=layer.time_share_ratio,
            )
        )
        start += layer.lower_bound_seconds
    return events


def _pipeline_trace(report: PipelineReport) -> list[dict[str, Any]]:
    """The stages one after another (median × calls) beside each stage's bound × calls."""
    events = [_meta(1, None, "process_name", "neural-cost pipeline")]
    tracks = ["measured total", "stages (median × calls)", "stage roofline bounds (× calls)"]
    for tid, track in enumerate(tracks, start=1):
        events += [_meta(1, tid, "thread_name", track), _meta(1, tid, "thread_sort_index", tid)]
    total = report.measured_total
    if total is not None:
        events.append(
            _slice(
                1,
                1,
                "measured total",
                0.0,
                total.median_seconds,
                "measured",
                device=total.device,
                samples=len(total.samples_seconds),
                relative_spread=total.relative_spread,
            )
        )
    start = 0.0
    for stage in report.stages:
        events.append(
            _slice(
                1,
                2,
                stage.name,
                start,
                stage.total_seconds,
                "measured",
                calls=stage.calls,
                per_call_ms=stage.per_call_seconds * 1e3,
                share=stage.share,
                note=stage.note,
            )
        )
        if stage.gap is not None:
            events.append(
                _slice(
                    1,
                    3,
                    f"{stage.name} bound",
                    start,
                    stage.gap.lower_bound_seconds * stage.calls,
                    "roofline",
                    regime=f"{stage.gap.bottleneck}-bound",
                    efficiency=stage.gap.efficiency,
                )
            )
        start += stage.total_seconds
    unexplained = report.unexplained_seconds
    if unexplained is not None and unexplained > 0:
        events.append(_slice(1, 2, "unexplained", start, unexplained, "measured"))
    for pid, stage in enumerate(report.stages, start=2):
        if stage.gap is not None:
            events += _gap_trace(stage.gap, pid, f"stage {stage.name} (one call)")
    return events


def chrome_trace(report: Report) -> dict[str, Any]:
    """The report as Chrome trace JSON, for https://ui.perfetto.dev or ``chrome://tracing``.

    A ``GapAnalysis`` becomes one process with four tracks: the measured
    median, every timed sample one after another, the roofline bound, and each
    operation's own roofline bound one after another (their sum is the
    serialized bound, which is at least the roofline bound). Click a slice to
    see its FLOPs, bytes, regime and share.

    A ``PipelineReport`` shows the measured total above the stages laid end to
    end (median × calls, then any unexplained remainder) and each stage's
    bound × calls; each stage with a roofline analysis also gets its own
    process as above.

    Args:
        report: A ``GapAnalysis`` or ``PipelineReport``.

    Returns:
        A JSON-ready dict with ``traceEvents`` and the report's ``metadata``.

    Raises:
        TypeError: For any other kind of report.
    """
    from .analysis import GapAnalysis

    _check(report)
    if isinstance(report, GapAnalysis):
        title = "neural-cost"
        if report.hardware is not None:
            title += f" on {report.hardware.name}"
        events = _gap_trace(report, 1, title)
    else:
        events = _pipeline_trace(report)
    return {
        "traceEvents": events,
        "displayTimeUnit": "ms",
        "metadata": report_tags(report, prefix=""),
    }


def save_chrome_trace(report: Report, path: str | Path) -> Path:
    """Write ``chrome_trace(report)`` to ``path``.

    Args:
        report: A ``GapAnalysis`` or ``PipelineReport``.
        path: The file to write, conventionally ending in ``.json``.

    Returns:
        The path written.

    Raises:
        TypeError: For any other kind of report.
    """
    target = Path(path)
    target.write_text(json.dumps(chrome_trace(report), allow_nan=False) + "\n", encoding="utf-8")
    return target


# --- TensorBoard -------------------------------------------------------------------------


def roofline_figure(gap: GapAnalysis) -> Any:
    """The roofline chart with the measured workload as a matplotlib figure.

    Args:
        gap: An analysis with ``hardware`` set.

    Returns:
        A ``matplotlib.figure.Figure``.

    Raises:
        ValueError: If the analysis has no hardware spec.
        ImportError: If matplotlib is not installed.
    """
    if gap.hardware is None:
        raise ValueError(
            "the analysis has no hardware spec to draw a roofline for; rerun analyze_gap with "
            "a HardwareSpec, e.g. detect_hardware()[0]"
        )
    try:
        from matplotlib.figure import Figure
    except ImportError as error:
        raise ImportError(
            "the roofline image needs matplotlib: pip install 'neural-cost[tensorboard]'"
        ) from error

    peak, bandwidth = gap.hardware.peak_flops, gap.hardware.memory_bandwidth
    ridge = peak / bandwidth
    intensity = gap.achieved_flops / gap.achieved_bandwidth if gap.achieved_bandwidth > 0 else None
    low = min(ridge, intensity or ridge) / 100
    high = max(ridge, intensity or ridge) * 100
    xs = [low * (high / low) ** (step / 200) for step in range(201)]

    figure = Figure(figsize=(7.2, 4.5), dpi=100)
    axes = figure.subplots()
    axes.loglog(xs, [min(peak, bandwidth * x) for x in xs], color="#2563eb", label="roofline")
    axes.axvline(ridge, color="#d97706", linestyle=":", label=f"ridge {ridge:.1f} FLOP/B")
    if intensity is not None:
        axes.scatter(
            [intensity],
            [gap.achieved_flops],
            color="#dc2626",
            zorder=3,
            label=f"measured: {gap.efficiency:.1%} of roofline ({gap.bottleneck}-bound)",
        )
    axes.set_xlabel("arithmetic intensity (FLOP/byte)")
    axes.set_ylabel("FLOP/s")
    axes.set_title(f"Roofline — {gap.hardware.name}")
    axes.grid(True, which="major", alpha=0.3)
    axes.legend(loc="lower right", fontsize="small")
    figure.tight_layout()
    return figure


def _summary_writer(logdir: str | Path) -> Any:
    """A ``SummaryWriter`` from ``torch.utils.tensorboard``, else from ``tensorboardX``."""
    import importlib

    for module in ("torch.utils.tensorboard", "tensorboardX"):
        try:
            return importlib.import_module(module).SummaryWriter(str(logdir))
        except ImportError:
            continue
    raise ImportError(
        "logging to TensorBoard needs a SummaryWriter from torch or tensorboardX: "
        "pip install 'neural-cost[tensorboard]'"
    )


def log_to_tensorboard(
    report: Report,
    writer: Any,
    step: int = 0,
    *,
    prefix: str = DEFAULT_PREFIX,
    image: bool = True,
) -> None:
    """Write the report's scalars, text and roofline chart to TensorBoard.

    Scalars are ``report_metrics(report)``; the text is the rendered report
    with its tags; the image is ``roofline_figure`` for the report (or for
    each pipeline stage with a roofline analysis) that has a hardware spec.

    Args:
        report: A ``GapAnalysis`` or ``PipelineReport``.
        writer: A ``SummaryWriter`` from ``torch.utils.tensorboard`` or
            ``tensorboardX`` (anything with ``add_scalar``, ``add_text`` and
            ``add_figure``), or a log directory to open one in. A writer opened
            here is closed before returning; one you pass is only flushed.
        step: The global step to log at, for example the training step.
        prefix: Put in front of every tag.
        image: Log the roofline chart (needs matplotlib).

    Raises:
        TypeError: For any other kind of report.
        ImportError: If ``writer`` is a directory and neither torch nor
            tensorboardX is installed, or ``image`` is set and matplotlib is not.
    """
    _check(report)
    owned = isinstance(writer, (str, Path))
    if owned:
        writer = _summary_writer(writer)
    try:
        for name, value in report_metrics(report, prefix).items():
            writer.add_scalar(name, value, step)
        tags = "\n".join(f"- {name}: {value}" for name, value in report_tags(report, "").items())
        writer.add_text(prefix + "report", f"```\n{report.render()}\n```\n\n{tags}", step)
        if image:
            for base, gap in _gaps(report):
                if gap.hardware is not None:
                    writer.add_figure(prefix + base + "roofline", roofline_figure(gap), step)
        writer.flush()
    finally:
        if owned:
            writer.close()


# --- Artifacts for Weights & Biases and MLflow -----------------------------------------


def write_artifacts(report: Report, directory: str | Path) -> list[Path]:
    """Write the files the W&B and MLflow loggers upload.

    These are ``report.json`` (the saved report, which ``neural-cost diff``
    reads), ``trace.json`` (``chrome_trace``) and ``roofline.svg`` (when the
    report has a hardware spec; for a pipeline, one ``roofline-<stage>.svg``
    per stage with a roofline analysis).

    Args:
        report: A ``GapAnalysis`` or ``PipelineReport``.
        directory: An existing directory to write into.

    Returns:
        The files written.

    Raises:
        TypeError: For any other kind of report.
    """
    from ._html import roofline_svg
    from .reports import save_report

    _check(report)
    folder = Path(directory)
    files = [save_report(report, folder / "report.json")]
    files.append(save_chrome_trace(report, folder / "trace.json"))
    for base, gap in _gaps(report):
        svg = roofline_svg(gap)
        if svg is not None:
            stage = base.removeprefix("stages/").rstrip("/")
            name = f"roofline-{stage}.svg" if stage else "roofline.svg"
            path = folder / name.replace(" ", "_")
            path.write_text(svg, encoding="utf-8")
            files.append(path)
    return files


def log_to_wandb(
    report: Report,
    run: Any = None,
    step: int | None = None,
    *,
    prefix: str = DEFAULT_PREFIX,
    artifact_name: str = "neural-cost-report",
) -> None:
    """Log the report to Weights & Biases: metrics, summary tags and an artifact.

    Logs ``report_metrics(report)`` with ``run.log``, puts ``report_tags`` in
    the run summary, and uploads ``write_artifacts`` as an artifact of type
    ``neural-cost-report``.

    Args:
        report: A ``GapAnalysis`` or ``PipelineReport``.
        run: The run from ``wandb.init()``; defaults to the active run.
        step: The step to log the metrics at; ``None`` lets W&B choose.
        prefix: Put in front of every metric and summary key.
        artifact_name: The artifact's name. Logging again adds a version.

    Raises:
        TypeError: For any other kind of report.
        ImportError: If wandb is not installed.
        RuntimeError: Without ``run`` and with no active run.
    """
    _check(report)
    try:
        import wandb
    except ImportError as error:
        raise ImportError("logging to W&B needs wandb: pip install 'neural-cost[wandb]'") from error
    run = run if run is not None else wandb.run
    if run is None:
        raise RuntimeError("no active W&B run: call wandb.init() first or pass run=")
    run.log(report_metrics(report, prefix), step=step)
    run.summary.update(report_tags(report, prefix))
    artifact = wandb.Artifact(artifact_name, type="neural-cost-report")
    with tempfile.TemporaryDirectory() as directory:
        for path in write_artifacts(report, directory):
            # "mutable" copies the file to W&B's staging area, so the directory can go.
            artifact.add_file(str(path), name=path.name, policy="mutable")
        run.log_artifact(artifact)


def log_to_mlflow(
    report: Report,
    step: int | None = None,
    *,
    prefix: str = DEFAULT_PREFIX,
    artifact_path: str = "neural-cost",
) -> None:
    """Log the report to the active MLflow run: metrics, tags and artifacts.

    Logs ``report_metrics(report)`` with ``mlflow.log_metrics``, sets
    ``report_tags`` as run tags, and uploads ``write_artifacts`` under
    ``artifact_path``. MLflow starts a run if none is active.

    Args:
        report: A ``GapAnalysis`` or ``PipelineReport``.
        step: The step to log the metrics at; ``None`` means 0.
        prefix: Put in front of every metric and tag name.
        artifact_path: The run's artifact directory to upload into.

    Raises:
        TypeError: For any other kind of report.
        ImportError: If mlflow is not installed.
    """
    _check(report)
    try:
        import mlflow
    except ImportError as error:
        raise ImportError(
            "logging to MLflow needs mlflow: pip install 'neural-cost[mlflow]'"
        ) from error
    mlflow.log_metrics(report_metrics(report, prefix), step=step)
    mlflow.set_tags(report_tags(report, prefix))
    with tempfile.TemporaryDirectory() as directory:
        write_artifacts(report, directory)
        mlflow.log_artifacts(directory, artifact_path=artifact_path)
