"""Save reports as versioned JSON and load them back.

A saved report keeps what an honest comparison needs: the device, the hardware
spec, the input shapes, every timed sample (so the spread), the coverage and
the neural-cost version that wrote it.

The file is an envelope around the report's ``to_dict()``::

    {"format": "neural-cost-report", "schema_version": 1, "kind": "GapAnalysis",
     "neural_cost_version": "0.23.0", "created_utc": "...", "report": {...}}

Loading ignores fields it doesn't know, so a newer neural-cost can read older
files; it refuses files with a newer ``schema_version``.
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .analysis import GapAnalysis
    from .pipeline import PipelineReport

FORMAT = "neural-cost-report"
SCHEMA_VERSION = 1


@dataclass(frozen=True, slots=True)
class SavedReport:
    """A report read from disk, with the envelope's metadata.

    Attributes:
        report: The ``GapAnalysis`` or ``PipelineReport``.
        kind: ``"GapAnalysis"`` or ``"PipelineReport"``.
        neural_cost_version: The version that wrote the file.
        created_utc: When the file was written, as an ISO 8601 string.
        schema_version: The file's schema version.
    """

    report: GapAnalysis | PipelineReport
    kind: str
    neural_cost_version: str | None
    created_utc: str | None
    schema_version: int


def _known(cls: type, data: dict[str, Any]) -> dict[str, Any]:
    """The entries of ``data`` that are fields of dataclass ``cls``."""
    names = {field.name for field in dataclasses.fields(cls)}
    return {key: value for key, value in data.items() if key in names}


def _shape(value: Any) -> tuple[int, ...]:
    return tuple(int(dimension) for dimension in value)


def _measurement(data: dict[str, Any] | None) -> Any:
    from .profiler import Measurement

    if data is None:
        return None
    fields = _known(Measurement, data)
    fields["samples_seconds"] = tuple(fields.get("samples_seconds") or ())
    return Measurement(**fields)


def _hardware(data: dict[str, Any] | None) -> Any:
    from .hardware import CacheSpec, HardwareSpec

    if data is None:
        return None
    fields = _known(HardwareSpec, data)
    fields["caches"] = tuple(CacheSpec(**_known(CacheSpec, c)) for c in fields.get("caches", ()))
    return HardwareSpec(**fields)


def _coverage(data: dict[str, Any] | None) -> Any:
    from .coverage import Coverage

    if data is None:
        return None
    fields = _known(Coverage, data)
    fields["unmodeled_primitives"] = tuple(
        (str(name), int(count)) for name, count in fields.get("unmodeled_primitives", ())
    )
    return Coverage(**fields)


def _operation(data: dict[str, Any]) -> Any:
    from .operations import Operation

    fields = _known(Operation, data)
    fields["inputs"] = tuple(_shape(shape) for shape in fields.get("inputs", ()))
    fields["output"] = _shape(fields.get("output", ()))
    fields["attrs"] = {
        key: tuple(value) if isinstance(value, list) else value
        for key, value in (fields.get("attrs") or {}).items()
    }
    return Operation(**fields)


def gap_analysis_from_dict(data: dict[str, Any]) -> GapAnalysis:
    """Rebuild a ``GapAnalysis`` from ``GapAnalysis.to_dict()``.

    Args:
        data: The dict, for example parsed from a saved report's ``"report"``.

    Returns:
        The analysis, with its operations, measurement, hardware and coverage.
    """
    from .analysis import GapAnalysis, LayerGapAnalysis

    fields = _known(GapAnalysis, data)
    fields["findings"] = tuple(fields.get("findings", ()))
    fields["layer_analyses"] = tuple(
        LayerGapAnalysis(**_known(LayerGapAnalysis, layer))
        for layer in fields.get("layer_analyses", ())
    )
    fields["operations"] = tuple(_operation(op) for op in fields.get("operations", ()))
    fields["input_shapes"] = tuple(_shape(shape) for shape in fields.get("input_shapes", ()))
    fields["coverage"] = _coverage(fields.get("coverage"))
    fields["measurement"] = _measurement(fields.get("measurement"))
    fields["hardware"] = _hardware(fields.get("hardware"))
    return GapAnalysis(**fields)


def pipeline_report_from_dict(data: dict[str, Any]) -> PipelineReport:
    """Rebuild a ``PipelineReport`` from ``PipelineReport.to_dict()``.

    Args:
        data: The dict, for example parsed from a saved report's ``"report"``.

    Returns:
        The report, with each stage's measurement and roofline analysis.
    """
    from .pipeline import PipelineReport, StageResult

    stages = []
    for stage in data.get("stages", ()):
        fields = _known(StageResult, stage)
        fields["measurement"] = _measurement(fields["measurement"])
        gap = fields.get("gap")
        fields["gap"] = gap_analysis_from_dict(gap) if gap is not None else None
        stages.append(StageResult(**fields))
    return PipelineReport(tuple(stages), _measurement(data.get("measured_total")))


def _kind(report: Any) -> str:
    from .analysis import GapAnalysis
    from .pipeline import PipelineReport

    if isinstance(report, GapAnalysis):
        return "GapAnalysis"
    if isinstance(report, PipelineReport):
        return "PipelineReport"
    raise TypeError(f"cannot save a {type(report).__name__}; save a GapAnalysis or PipelineReport")


def save_report(report: GapAnalysis | PipelineReport, path: str | Path) -> Path:
    """Write ``report`` to ``path`` as versioned JSON.

    Args:
        report: A ``GapAnalysis`` or ``PipelineReport``.
        path: The file to write.

    Returns:
        The path written.

    Raises:
        TypeError: For any other kind of report.
    """
    from . import __version__

    envelope = {
        "format": FORMAT,
        "schema_version": SCHEMA_VERSION,
        "kind": _kind(report),
        "neural_cost_version": __version__,
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "report": report.to_dict(),
    }
    target = Path(path)
    target.write_text(json.dumps(envelope, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return target


def read_report(path: str | Path) -> SavedReport:
    """Read a saved report and its metadata.

    Args:
        path: A file written by ``save_report`` (or ``report.save``).

    Returns:
        The report with the version and time it was written.

    Raises:
        ValueError: If the file is not a neural-cost report, was written by a
            newer schema, or holds an unknown kind of report.
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("format") != FORMAT:
        raise ValueError(
            f"{path} is not a saved neural-cost report; write one with report.save(path) "
            "or neural-cost profile --save"
        )
    version = int(data.get("schema_version", 0))
    if version > SCHEMA_VERSION:
        raise ValueError(
            f"{path} uses report schema {version}; this neural-cost reads up to "
            f"{SCHEMA_VERSION}. Upgrade neural-cost to read it."
        )
    kind = data.get("kind")
    report: GapAnalysis | PipelineReport
    if kind == "GapAnalysis":
        report = gap_analysis_from_dict(data["report"])
    elif kind == "PipelineReport":
        report = pipeline_report_from_dict(data["report"])
    else:
        raise ValueError(
            f"{path} holds an unknown kind of report: {kind!r}; upgrade neural-cost to read it"
        )
    return SavedReport(
        report=report,
        kind=kind,
        neural_cost_version=data.get("neural_cost_version"),
        created_utc=data.get("created_utc"),
        schema_version=version,
    )


def load_report(path: str | Path) -> GapAnalysis | PipelineReport:
    """Load a ``GapAnalysis`` or ``PipelineReport`` saved with ``save_report``.

    Args:
        path: The saved file.

    Returns:
        The report.
    """
    return read_report(path).report
