"""Compare two saved runs: did the change make it faster, and why?

``diff_reports(baseline, candidate)`` lines up two ``GapAnalysis`` (or two
``PipelineReport``) results and reports the change in median time, whether
that change is larger than the timing noise, per-operation (or per-stage)
changes, regime and efficiency changes, coverage on both sides, and warnings
when the two runs were not measured the same way.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from statistics import quantiles
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .analysis import GapAnalysis
    from .pipeline import PipelineReport


@dataclass(frozen=True, slots=True)
class DiffRow:
    """How one operation (or pipeline stage) changed between two runs.

    Attributes:
        name: The operation or stage name. A repeated name gets ``#2``,
            ``#3`` ... in order of appearance.
        status: ``"changed"``, ``"same"``, ``"added"`` (only in the
            candidate) or ``"removed"`` (only in the baseline).
        baseline_share: Share of the baseline's bound (operations) or of its
            time (stages); ``None`` when the row is absent from the baseline.
        candidate_share: The same for the candidate.
        baseline_flops: FLOPs in the baseline (operations only).
        candidate_flops: FLOPs in the candidate (operations only).
        baseline_bytes: Bytes moved in the baseline (operations only).
        candidate_bytes: Bytes moved in the candidate (operations only).
        baseline_regime: ``"memory"`` or ``"compute"`` (operations only).
        candidate_regime: The same for the candidate.
        baseline_seconds: Total seconds of the stage in the baseline (stages only).
        candidate_seconds: The same for the candidate.
    """

    name: str
    status: str
    baseline_share: float | None = None
    candidate_share: float | None = None
    baseline_flops: int | None = None
    candidate_flops: int | None = None
    baseline_bytes: int | None = None
    candidate_bytes: int | None = None
    baseline_regime: str | None = None
    candidate_regime: str | None = None
    baseline_seconds: float | None = None
    candidate_seconds: float | None = None

    @property
    def share_change(self) -> float:
        """Candidate share minus baseline share (a missing side counts as 0)."""
        return (self.candidate_share or 0.0) - (self.baseline_share or 0.0)

    @property
    def regime_changed(self) -> bool:
        """Whether the operation moved between memory- and compute-bound."""
        return (
            self.baseline_regime is not None
            and self.candidate_regime is not None
            and self.baseline_regime != self.candidate_regime
        )


@dataclass(frozen=True, slots=True)
class ReportDiff:
    """The difference between a baseline run and a candidate run.

    Attributes:
        kind: ``"GapAnalysis"`` or ``"PipelineReport"``.
        baseline_seconds: The baseline's median time (a pipeline's measured
            total, or its stage sum without one).
        candidate_seconds: The candidate's median time.
        baseline_spread: The baseline's relative spread (interquartile range
            over the median), or ``None`` with fewer than three samples.
        candidate_spread: The same for the candidate.
        significant: ``True`` when the middle halves (interquartile ranges)
            of the two runs' samples do not overlap, ``False`` when they do,
            ``None`` when either run has fewer than three samples.
        baseline_efficiency: Roofline efficiency of the baseline, if analyzed.
        candidate_efficiency: The same for the candidate.
        baseline_regime: ``"memory"`` or ``"compute"`` for the baseline.
        candidate_regime: The same for the candidate.
        baseline_coverage: Coverage fraction of the baseline, if known.
        candidate_coverage: The same for the candidate.
        rows: Per-operation (or per-stage) changes, largest share change first.
        warnings: Reasons the two runs may not be comparable.
    """

    kind: str
    baseline_seconds: float
    candidate_seconds: float
    baseline_spread: float | None
    candidate_spread: float | None
    significant: bool | None
    baseline_efficiency: float | None = None
    candidate_efficiency: float | None = None
    baseline_regime: str | None = None
    candidate_regime: str | None = None
    baseline_coverage: float | None = None
    candidate_coverage: float | None = None
    rows: tuple[DiffRow, ...] = ()
    warnings: tuple[str, ...] = ()

    @property
    def change(self) -> float:
        """Relative change in median time: +0.10 is 10% slower, -0.10 is 10% faster."""
        return self.candidate_seconds / self.baseline_seconds - 1.0

    @property
    def speedup(self) -> float:
        """Baseline time over candidate time: above 1 means the candidate is faster."""
        return self.baseline_seconds / self.candidate_seconds

    def is_slower(self, threshold: float = 0.0) -> bool:
        """Whether the candidate is more than ``threshold`` (e.g. 0.05) slower."""
        return self.change > threshold

    def verdict(self) -> str:
        """One line: faster or slower by how much, and whether that exceeds the noise."""
        direction = "slower" if self.change > 0 else "faster"
        line = f"{abs(self.change):.1%} {direction}" if self.change else "no change"
        if self.significant is None:
            return line + " (noise unknown: a run has fewer than 3 samples)"
        if self.significant:
            return line + " (beyond timing noise: the runs' middle halves do not overlap)"
        return line + " (within timing noise: the runs' middle halves overlap)"

    def to_dict(self) -> dict[str, Any]:
        """Return the diff as a JSON-ready dict, including ``change`` and ``speedup``."""
        from ._serialize import to_jsonable

        payload = to_jsonable(self)
        payload["change"] = self.change
        payload["speedup"] = self.speedup
        payload["verdict"] = self.verdict()
        for row, data in zip(self.rows, payload["rows"], strict=True):
            data["share_change"] = row.share_change
            data["regime_changed"] = row.regime_changed
        return payload

    def render(self, top: int = 10) -> str:
        """Return a terminal-friendly comparison.

        Args:
            top: Changed rows to list (0 hides the table).

        Returns:
            The report text.
        """
        lines = [f"Neural cost diff ({self.kind})"]
        lines.extend(f"  WARNING: {warning}" for warning in self.warnings)
        lines.append(
            f"  time: {self.baseline_seconds * 1e3:.3f} ms -> {self.candidate_seconds * 1e3:.3f} ms, "
            f"{self.verdict()}"
        )
        lines.append(
            f"  spread: baseline {_percent(self.baseline_spread)}, "
            f"candidate {_percent(self.candidate_spread)}"
        )
        if self.baseline_efficiency is not None or self.candidate_efficiency is not None:
            lines.append(
                f"  roofline efficiency: {_percent(self.baseline_efficiency)} -> "
                f"{_percent(self.candidate_efficiency)}"
            )
        if self.baseline_regime or self.candidate_regime:
            regime = f"{self.baseline_regime}-bound -> {self.candidate_regime}-bound"
            if self.baseline_regime == self.candidate_regime:
                regime = f"{self.candidate_regime}-bound on both"
            lines.append(f"  regime: {regime}")
        if self.baseline_coverage is not None or self.candidate_coverage is not None:
            lines.append(
                f"  coverage: {_percent(self.baseline_coverage)} -> "
                f"{_percent(self.candidate_coverage)}"
            )
        changed = [row for row in self.rows if row.status != "same"]
        label = "stages" if self.kind == "PipelineReport" else "operations"
        if top > 0 and changed:
            lines.append(f"  {min(top, len(changed))} of {len(changed)} changed {label}:")
            lines.extend(f"    {_row_line(row, self.kind)}" for row in changed[:top])
        elif self.rows and not changed:
            lines.append(f"  {label}: no changes")
        return "\n".join(lines)


def _percent(value: float | None) -> str:
    return "–" if value is None else f"{value:.1%}"


def _si(value: float, unit: str) -> str:
    for prefix in ("", "K", "M", "G", "T", "P"):
        if abs(value) < 1000 or prefix == "P":
            return f"{value:.0f} {unit}" if prefix == "" else f"{value:.1f} {prefix}{unit}"
        value /= 1000
    return f"{value:.1f} {unit}"  # pragma: no cover


def _row_line(row: DiffRow, kind: str) -> str:
    if row.status in {"added", "removed"}:
        return f"{row.name}: {row.status}"
    if kind == "PipelineReport":
        before = (row.baseline_seconds or 0.0) * 1e3
        after = (row.candidate_seconds or 0.0) * 1e3
        return (
            f"{row.name}: {before:.3f} ms -> {after:.3f} ms, share "
            f"{_percent(row.baseline_share)} -> {_percent(row.candidate_share)}"
        )
    parts = [f"share {_percent(row.baseline_share)} -> {_percent(row.candidate_share)}"]
    if row.baseline_flops != row.candidate_flops:
        parts.append(
            f"FLOPs {_si(row.baseline_flops or 0, 'FLOP')} -> {_si(row.candidate_flops or 0, 'FLOP')}"
        )
    if row.baseline_bytes != row.candidate_bytes:
        parts.append(
            f"bytes {_si(row.baseline_bytes or 0, 'B')} -> {_si(row.candidate_bytes or 0, 'B')}"
        )
    if row.regime_changed:
        parts.append(f"{row.baseline_regime}-bound -> {row.candidate_regime}-bound")
    return f"{row.name}: " + ", ".join(parts)


def _samples(measurement: Any) -> tuple[float, ...]:
    return tuple(getattr(measurement, "samples_seconds", ()) or ())


def _spread(measurement: Any) -> float | None:
    spread = getattr(measurement, "relative_spread", None)
    return spread if isinstance(spread, float) else None


def _overlap(baseline: Any, candidate: Any) -> bool | None:
    """Whether the interquartile ranges of two runs' samples overlap."""
    a, b = _samples(baseline), _samples(candidate)
    if len(a) < 3 or len(b) < 3:
        return None
    a1, _, a3 = quantiles(a, n=4, method="inclusive")
    b1, _, b3 = quantiles(b, n=4, method="inclusive")
    return a1 <= b3 and b1 <= a3


def _named(items: list[tuple[str, Any]]) -> dict[str, Any]:
    """Key items by name, numbering repeats ``name#2``, ``name#3`` in order."""
    seen: Counter[str] = Counter()
    keyed = {}
    for name, item in items:
        seen[name] += 1
        keyed[name if seen[name] == 1 else f"{name}#{seen[name]}"] = item
    return keyed


def _hardware_warnings(baseline: Any, candidate: Any) -> list[str]:
    warnings = []
    a_device = getattr(baseline.measurement, "device", None)
    b_device = getattr(candidate.measurement, "device", None)
    if a_device and b_device and a_device != b_device:
        warnings.append(
            f"Device differs: baseline ran on {a_device}, candidate on {b_device}. "
            "Rerun both on the same device to compare times."
        )
    a_hw, b_hw = baseline.hardware, candidate.hardware
    if (
        a_hw is not None
        and b_hw is not None
        and (
            a_hw.name != b_hw.name
            or a_hw.peak_flops != b_hw.peak_flops
            or a_hw.memory_bandwidth != b_hw.memory_bandwidth
        )
    ):
        warnings.append(
            f"Hardware spec differs: baseline '{a_hw.name}' ({a_hw.peak_flops / 1e12:.2f} TFLOP/s, "
            f"{a_hw.memory_bandwidth / 1e9:.1f} GB/s), candidate '{b_hw.name}' "
            f"({b_hw.peak_flops / 1e12:.2f} TFLOP/s, {b_hw.memory_bandwidth / 1e9:.1f} GB/s); "
            "efficiencies are scored against different peaks. Analyze both runs with the "
            "same HardwareSpec to compare efficiencies."
        )
    return warnings


def _diff_gap(baseline: GapAnalysis, candidate: GapAnalysis) -> ReportDiff:
    warnings = _hardware_warnings(baseline, candidate)
    if (
        baseline.input_shapes
        and candidate.input_shapes
        and baseline.input_shapes != candidate.input_shapes
    ):
        warnings.append(
            f"Input shapes differ: {list(baseline.input_shapes)} vs "
            f"{list(candidate.input_shapes)}. Profile both with the same inputs to compare "
            "like with like."
        )
    before = _named([(layer.name, layer) for layer in baseline.layer_analyses])
    after = _named([(layer.name, layer) for layer in candidate.layer_analyses])
    rows = []
    for name in [*before, *(name for name in after if name not in before)]:
        a, b = before.get(name), after.get(name)
        if a is None or b is None:
            status = "added" if a is None else "removed"
        elif (
            a.flops == b.flops
            and a.total_bytes == b.total_bytes
            and a.bottleneck == b.bottleneck
            and abs(a.time_share_ratio - b.time_share_ratio) < 5e-4
        ):
            status = "same"
        else:
            status = "changed"
        rows.append(
            DiffRow(
                name=name,
                status=status,
                baseline_share=a.time_share_ratio if a else None,
                candidate_share=b.time_share_ratio if b else None,
                baseline_flops=a.flops if a else None,
                candidate_flops=b.flops if b else None,
                baseline_bytes=a.total_bytes if a else None,
                candidate_bytes=b.total_bytes if b else None,
                baseline_regime=a.bottleneck if a else None,
                candidate_regime=b.bottleneck if b else None,
            )
        )
    return ReportDiff(
        kind="GapAnalysis",
        baseline_seconds=baseline.observed_seconds,
        candidate_seconds=candidate.observed_seconds,
        baseline_spread=_spread(baseline.measurement),
        candidate_spread=_spread(candidate.measurement),
        significant=_negate(_overlap(baseline.measurement, candidate.measurement)),
        baseline_efficiency=baseline.efficiency,
        candidate_efficiency=candidate.efficiency,
        baseline_regime=baseline.bottleneck,
        candidate_regime=candidate.bottleneck,
        baseline_coverage=baseline.coverage.fraction if baseline.coverage else None,
        candidate_coverage=candidate.coverage.fraction if candidate.coverage else None,
        rows=tuple(sorted(rows, key=lambda row: abs(row.share_change), reverse=True)),
        warnings=tuple(warnings),
    )


def _negate(value: bool | None) -> bool | None:
    return None if value is None else not value


def _diff_pipeline(baseline: PipelineReport, candidate: PipelineReport) -> ReportDiff:
    warnings = []
    a_total, b_total = baseline.measured_total, candidate.measured_total
    if (a_total is None) != (b_total is None):
        warnings.append(
            "Only one run measured the end-to-end total; times compare a total with a stage "
            "sum. Pass total= to both pipelines (or neither)."
        )
    a_device = getattr(a_total, "device", None)
    b_device = getattr(b_total, "device", None)
    if a_device and b_device and a_device != b_device:
        warnings.append(
            f"Device differs: baseline ran on {a_device}, candidate on {b_device}. "
            "Rerun both on the same device to compare times."
        )
    before = _named([(stage.name, stage) for stage in baseline.stages])
    after = _named([(stage.name, stage) for stage in candidate.stages])
    rows = []
    for name in [*before, *(name for name in after if name not in before)]:
        a, b = before.get(name), after.get(name)
        if a is None or b is None:
            status = "added" if a is None else "removed"
        elif a.total_seconds == b.total_seconds and a.calls == b.calls:
            status = "same"
        else:
            status = "changed"
        rows.append(
            DiffRow(
                name=name,
                status=status,
                baseline_share=a.share if a else None,
                candidate_share=b.share if b else None,
                baseline_seconds=a.total_seconds if a else None,
                candidate_seconds=b.total_seconds if b else None,
            )
        )
    return ReportDiff(
        kind="PipelineReport",
        baseline_seconds=baseline.reference_seconds,
        candidate_seconds=candidate.reference_seconds,
        baseline_spread=_spread(a_total),
        candidate_spread=_spread(b_total),
        significant=_negate(_overlap(a_total, b_total)),
        rows=tuple(
            sorted(
                rows,
                key=lambda row: abs((row.candidate_seconds or 0.0) - (row.baseline_seconds or 0.0)),
                reverse=True,
            )
        ),
        warnings=tuple(warnings),
    )


def diff_reports(
    baseline: GapAnalysis | PipelineReport, candidate: GapAnalysis | PipelineReport
) -> ReportDiff:
    """Compare a candidate run with a baseline run of the same kind.

    Args:
        baseline: The reference ``GapAnalysis`` or ``PipelineReport``, for
            example from ``load_report("baseline.json")``.
        candidate: The run to judge, of the same kind.

    Returns:
        The time change and whether it exceeds the noise, per-operation (or
        per-stage) changes, efficiency, regime and coverage on both sides,
        and warnings when the device or hardware spec differs.

    Raises:
        TypeError: If the two reports are of different kinds, or neither kind.
    """
    from .analysis import GapAnalysis
    from .pipeline import PipelineReport

    if isinstance(baseline, GapAnalysis) and isinstance(candidate, GapAnalysis):
        return _diff_gap(baseline, candidate)
    if isinstance(baseline, PipelineReport) and isinstance(candidate, PipelineReport):
        return _diff_pipeline(baseline, candidate)
    raise TypeError(
        f"cannot diff a {type(baseline).__name__} with a {type(candidate).__name__}; "
        "compare two GapAnalysis or two PipelineReport results"
    )
