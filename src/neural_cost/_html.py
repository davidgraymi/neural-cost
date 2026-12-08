"""Rich HTML for reports in Jupyter and Colab (``_repr_html_``).

Plain HTML and the roofline SVG from ``neural_cost.plot``: no dependencies.
Text ``render()`` stays the default everywhere else.
"""

from __future__ import annotations

from html import escape
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .analysis import GapAnalysis
    from .attribution import GapAttribution
    from .pipeline import PipelineReport

#: Findings that mean the numbers may not be trustworthy; shown highlighted.
WARNING_PREFIXES = ("Device mismatch", "Noisy timing", "Short samples", "Low coverage")

_STYLE = (
    "<style>"
    ".nc-report{font-family:system-ui,-apple-system,sans-serif;font-size:13px;line-height:1.4;"
    "max-width:900px}"
    ".nc-report h4{margin:0 0 6px 0;font-size:15px}"
    ".nc-report table{border-collapse:collapse;margin:6px 0}"
    ".nc-report th,.nc-report td{padding:2px 10px 2px 0;text-align:left;vertical-align:top}"
    ".nc-report td.num,.nc-report th.num{text-align:right;font-variant-numeric:tabular-nums}"
    ".nc-report thead th{border-bottom:1px solid #94a3b8}"
    ".nc-badge{display:inline-block;padding:1px 8px;border-radius:9px;font-weight:600;"
    "color:#fff;margin-right:6px}"
    ".nc-ok{background:#15803d}.nc-low{background:#b45309}"
    ".nc-warn{background:#fef3c7;color:#78350f;border-left:4px solid #d97706;"
    "padding:4px 8px;margin:4px 0}"
    ".nc-bar{display:inline-block;height:9px;background:#3b82f6;vertical-align:middle}"
    ".nc-bar.neg{background:#f43f5e}"
    ".nc-next{margin:4px 0 0 0;padding-left:18px}"
    "</style>"
)


def _ms(seconds: float | None) -> str:
    return "–" if seconds is None else f"{seconds * 1e3:.3f} ms"


def _si(value: float, unit: str) -> str:
    for prefix in ("", "K", "M", "G", "T", "P"):
        if abs(value) < 1000 or prefix == "P":
            return f"{value:.0f} {unit}" if prefix == "" else f"{value:.1f} {prefix}{unit}"
        value /= 1000
    return f"{value:.1f} {unit}"  # pragma: no cover


def _bar(fraction: float, width: int = 120) -> str:
    pixels = round(min(1.0, abs(fraction)) * width)
    negative = " neg" if fraction < 0 else ""
    return f'<span class="nc-bar{negative}" style="width:{pixels}px"></span>'


def _wrap(title: str, body: list[str]) -> str:
    return f'{_STYLE}<div class="nc-report"><h4>{escape(title)}</h4>' + "".join(body) + "</div>"


def _warnings(messages: list[str]) -> list[str]:
    return [f'<div class="nc-warn">⚠ {escape(message)}</div>' for message in messages]


def _next(messages: list[str]) -> list[str]:
    if not messages:
        return []
    items = "".join(f"<li>{escape(message)}</li>" for message in messages)
    return [f'<div><b>Next</b><ul class="nc-next">{items}</ul></div>']


def coverage_badge(coverage: Any, threshold: float) -> str:
    """A green badge at or above ``threshold``, amber below it."""
    level = "nc-ok" if coverage.fraction >= threshold else "nc-low"
    badge = f"coverage {coverage.fraction:.1%}"
    detail = coverage.summary().removeprefix(f"coverage: {coverage.fraction:.1%} ")
    return f'<span class="nc-badge {level}">{badge}</span>{escape(detail)}'


def roofline_svg(gap: GapAnalysis) -> str | None:
    """The roofline chart with the measured workload, or ``None`` without hardware."""
    if gap.hardware is None or gap.achieved_bandwidth <= 0:
        return None
    from .plot import RooflinePoint, generate_roofline_svg

    point = RooflinePoint(
        arithmetic_intensity=gap.achieved_flops / gap.achieved_bandwidth,
        flops=gap.achieved_flops,
        label=f"measured ({gap.efficiency:.1%} of roofline)",
        bottleneck=gap.bottleneck,
        latency_ms=gap.observed_seconds * 1e3,
    )
    svg = generate_roofline_svg(gap.hardware, point, theme="light", width=720, height=450)
    return svg.replace("<svg ", '<svg style="max-width:100%;height:auto" ', 1)


def gap_analysis_html(gap: GapAnalysis, top: int = 10) -> str:
    """HTML for a ``GapAnalysis``: summary, warnings, per-op table and roofline chart."""
    body: list[str] = []
    if gap.coverage is not None:
        body.append(f"<div>{coverage_badge(gap.coverage, gap.coverage_threshold)}</div>")
    warnings = [f for f in gap.findings if f.startswith(WARNING_PREFIXES)]
    others = [f for f in gap.findings if not f.startswith(WARNING_PREFIXES)]
    body.extend(_warnings(warnings))

    rows: list[tuple[str, str]] = []
    if gap.hardware is not None:
        rows.append(
            (
                "hardware",
                (
                    f"{gap.hardware.name} ({gap.hardware.peak_flops / 1e12:.2f} TFLOP/s, "
                    f"{gap.hardware.memory_bandwidth / 1e9:.1f} GB/s)"
                ),
            )
        )
    rows.append(
        (
            "bound",
            (
                f"{_ms(gap.lower_bound_seconds)} (compute {_ms(gap.compute_bound_seconds)}, "
                f"memory {_ms(gap.bandwidth_bound_seconds)})"
            ),
        )
    )
    if gap.fused_lower_bound_seconds is not None:
        rows.append(("fused bound", _ms(gap.fused_lower_bound_seconds)))
    rows.append(("observed", _ms(gap.observed_seconds) + gap._timing_note()))
    rows.append(
        (
            "roofline efficiency",
            f"<b>{gap.efficiency:.1%}</b> ({escape(gap.bottleneck)}-bound) {_bar(gap.efficiency)}",
        )
    )
    rows.append(
        (
            "achieved",
            f"{gap.achieved_flops / 1e9:.3f} GFLOP/s, {gap.achieved_bandwidth / 1e9:.3f} GB/s",
        )
    )
    body.append(
        "<table>"
        + "".join(
            f"<tr><th>{escape(name)}</th><td>{value if name == 'roofline efficiency' else escape(value)}</td></tr>"
            for name, value in rows
        )
        + "</table>"
    )

    if gap.layer_analyses and top > 0:
        ranked = sorted(gap.layer_analyses, key=lambda layer: layer.time_share_ratio, reverse=True)
        shown = ranked[:top]
        head = (
            "<tr><th>#</th><th>operation</th><th>kind</th><th class='num'>FLOPs</th>"
            "<th class='num'>bytes</th><th class='num'>FLOP/B</th><th class='num'>bound</th>"
            "<th class='num'>share</th><th></th><th>regime</th></tr>"
        )
        lines = [
            f"<tr><td>{rank}</td><td>{escape(layer.name)}</td><td>{escape(layer.kind)}</td>"
            f"<td class='num'>{_si(layer.flops, 'FLOP')}</td>"
            f"<td class='num'>{_si(layer.total_bytes, 'B')}</td>"
            f"<td class='num'>{layer.arithmetic_intensity:.2f}</td>"
            f"<td class='num'>{_ms(layer.lower_bound_seconds)}</td>"
            f"<td class='num'>{layer.time_share_ratio:.1%}</td>"
            f"<td>{_bar(layer.time_share_ratio, 80)}</td><td>{escape(layer.bottleneck)}</td></tr>"
            for rank, layer in enumerate(shown, 1)
        ]
        body.append(
            f"<div><b>Top {len(shown)} of {len(ranked)} operations</b> by share of lower bound"
            f"<table><thead>{head}</thead><tbody>{''.join(lines)}</tbody></table></div>"
        )
    body.extend(_next(others))
    suggestions = gap.suggestions
    if suggestions:
        items = "".join(
            f"<li><b>{escape(s.rule)}</b> (saves ~{s.saving:.0%}): {escape(s.message)}</li>"
            for s in suggestions
        )
        body.append(
            "<div><b>Suggestions</b> (hypotheses, ranked by estimated time saved)"
            f'<ol class="nc-next">{items}</ol></div>'
        )
    svg = roofline_svg(gap)
    if svg is not None:
        body.append(f"<div>{svg}</div>")
    return _wrap("Neural cost gap analysis", body)


def pipeline_report_html(report: PipelineReport) -> str:
    """HTML for a ``PipelineReport``: the stage table with share bars."""
    title = "Pipeline profile"
    if report.measured_total is not None:
        title += f" (measured total {_ms(report.measured_total.median_seconds)}"
        if report.measured_total.device:
            title += f" on {report.measured_total.device}"
        title += ")"
    head = (
        "<tr><th>stage</th><th class='num'>calls</th><th class='num'>per call</th>"
        "<th class='num'>total</th><th class='num'>share</th><th></th><th>roofline</th></tr>"
    )
    lines = []
    for stage in sorted(report.stages, key=lambda s: s.total_seconds, reverse=True):
        roofline = ""
        if stage.gap is not None:
            roofline = f"{stage.gap.efficiency:.1%} ({escape(stage.gap.bottleneck)}-bound)"
            if stage.gap.coverage is not None:
                level = (
                    "nc-ok"
                    if stage.gap.coverage.fraction >= stage.gap.coverage_threshold
                    else "nc-low"
                )
                roofline += (
                    f' <span class="nc-badge {level}">'
                    f"{stage.gap.coverage.fraction:.0%} coverage</span>"
                )
        elif stage.note:
            roofline = escape(stage.note)
        lines.append(
            f"<tr><td>{escape(stage.name)}</td><td class='num'>{stage.calls:g}</td>"
            f"<td class='num'>{_ms(stage.per_call_seconds)}</td>"
            f"<td class='num'>{_ms(stage.total_seconds)}</td>"
            f"<td class='num'>{stage.share:.1%}</td><td>{_bar(stage.share)}</td>"
            f"<td>{roofline}</td></tr>"
        )
    warnings: list[str] = []
    unexplained = report.unexplained_seconds
    if unexplained is not None and report.unexplained_ratio is not None:
        lines.append(
            f"<tr><td><i>unexplained</i></td><td></td><td></td>"
            f"<td class='num'>{_ms(unexplained)}</td>"
            f"<td class='num'>{report.unexplained_ratio:.1%}</td>"
            f"<td>{_bar(report.unexplained_ratio)}</td><td>dispatch / loop overhead</td></tr>"
        )
        if unexplained < 0:
            warnings.append(
                "Stages sum to more than the measured total; stages may overlap "
                "(asynchronous dispatch, caching) or call counts may be too high. Check "
                "each Stage's calls= and synchronize inside stages that dispatch async work."
            )
    else:
        lines.append(
            f"<tr><td><i>sum</i></td><td></td><td></td>"
            f"<td class='num'>{_ms(report.stage_sum_seconds)}</td><td></td><td></td><td></td></tr>"
        )
    for stage in report.stages:
        for check in ("noise_warning", "sync_overhead_warning"):
            method = getattr(stage.measurement, check, None)
            if callable(method) and (message := method()) is not None:
                warnings.append(f"{stage.name}: {message}")
    body = [
        *_warnings(warnings),
        f"<table><thead>{head}</thead><tbody>{''.join(lines)}</tbody></table>",
    ]
    return _wrap(title, body)


def gap_attribution_html(attribution: GapAttribution) -> str:
    """HTML for a ``GapAttribution``: the waterfall as a table with bars."""
    title = (
        f"Gap attribution — measured {_ms(attribution.measured_seconds)}, "
        f"{attribution.kernel_count} kernels"
    )
    if attribution.calibration is not None:
        title += f", calibration: {attribution.calibration.source}"
    head = (
        "<tr><th>component</th><th class='num'>time</th><th class='num'>share</th>"
        "<th></th><th>what it is</th></tr>"
    )
    lines = [
        f"<tr><td>{escape(c.name)}</td><td class='num'>{c.seconds * 1e3:.4f} ms</td>"
        f"<td class='num'>{c.fraction:.1%}</td><td>{_bar(c.fraction)}</td>"
        f"<td>{escape(c.explanation)}</td></tr>"
        for c in attribution.components
    ]
    warnings = list(attribution.warnings)
    if attribution.bound_violated:
        warnings.insert(
            0,
            "Measured time is below the roofline floor: the hardware spec or FLOP/byte count "
            "is wrong.",
        )
    elif attribution.overexplained:
        warnings.insert(
            0,
            "Components exceed measured time (negative residual): calibration or kernel count "
            "is likely overestimated.",
        )
    body = [
        *_warnings(warnings),
        f"<table><thead>{head}</thead><tbody>{''.join(lines)}</tbody></table>",
        f"<div>explained by model: <b>{attribution.explained_fraction:.1%}</b></div>",
        *_next(list(attribution.recommendations())),
    ]
    return _wrap(title, body)
