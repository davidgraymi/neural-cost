"""Rich HTML display of reports in Jupyter and Colab (issue #181)."""

from __future__ import annotations

from types import SimpleNamespace

import neural_cost as nc
from neural_cost.analysis import analyze_gap
from neural_cost.attribution import GapAttribution, GapComponent, HardwareCalibration
from neural_cost.estimate import estimate_operations
from neural_cost.hardware import HardwareSpec
from neural_cost.operations import Operation
from neural_cost.pipeline import PipelineReport, StageResult
from neural_cost.profiler import Measurement

GPU = HardwareSpec("Fake GPU", peak_flops=1e13, memory_bandwidth=1e12, device_type="gpu")
OPS = [
    Operation("enc/<mm>", "matmul", ((64, 64), (64, 64)), (64, 64)),
    Operation("enc/act", "elementwise", ((64, 64),), (64, 64)),
]


def _gap(measurement=None, hardware=GPU, coverage=None, operations=OPS):
    measurement = measurement or Measurement(1e-3, (1e-3,) * 5, device="cuda:0")
    return analyze_gap(
        estimate_operations(operations),
        measurement,
        hardware,
        operations=operations,
        coverage=coverage,
    )


def test_gap_analysis_html_has_table_badge_and_chart():
    gap = _gap(coverage=nc.Coverage(9, 1, 0, unit="modules"))
    html = gap._repr_html_()
    assert '<span class="nc-badge nc-ok">coverage 100.0%</span>of 10 modules modeled' in html
    assert "Fake GPU (10.00 TFLOP/s, 1000.0 GB/s)" in html
    assert "median of 5 runs on cuda:0" in html
    assert "Top 2 of 2 operations" in html
    assert "enc/&lt;mm&gt;" in html and "enc/<mm>" not in html  # escaped
    assert "<svg " in html and "measured (" in html
    assert 'class="nc-warn"' not in html
    assert "<li>Top bottleneck layer" in html
    assert str(gap) == gap.render()  # the text report is unchanged


def test_gap_analysis_html_highlights_warnings():
    noisy = Measurement(1e-3, (0.5e-3, 1e-3, 1e-3, 2e-3, 3e-3), device="cpu")
    gap = _gap(measurement=noisy, coverage=nc.Coverage(1, 0, 3, (("sort", 3),)))
    html = gap._repr_html_()
    assert "nc-badge nc-low" in html
    for warning in ("Device mismatch", "Noisy timing", "Low coverage"):
        assert f'<div class="nc-warn">⚠ {warning}' in html
        assert f"<li>{warning}" not in html


def test_gap_analysis_html_without_hardware_operations_or_bandwidth():
    gap = nc.GapAnalysis(1e-3, 1e-3, 5e-4, 2e-3, 0.5, 1e9, 0.0, "compute", ())
    html = gap._repr_html_()
    assert "<svg" not in html and "operations</b>" not in html and "<ul" not in html
    fused = _gap(operations=OPS).fused_lower_bound_seconds
    assert fused is not None and "fused bound" in _gap()._repr_html_()


def test_pipeline_report_html():
    good = _gap(coverage=nc.Coverage(1, 0, 0))
    low = _gap(coverage=nc.Coverage(1, 0, 1))
    stages = (
        StageResult("net", 2, Measurement(2e-3, (2e-3,) * 3), 0.6, gap=good),
        StageResult("env", 4, Measurement(1e-4, (1e-4,) * 3), 0.1, gap=low),
        StageResult("tree<1>", 1, Measurement(1e-4, (1e-4,) * 3), 0.05, note="no ops"),
        StageResult("plain", 1, Measurement(1e-4, (1e-4,) * 3), 0.05),
        StageResult("bare", 1, Measurement(1e-4, (1e-4,) * 3), 0.05, gap=_gap()),
    )
    total = Measurement(5e-3, (5e-3,) * 3, device="cpu")
    html = PipelineReport(stages, total)._repr_html_()
    assert "Pipeline profile (measured total 5.000 ms on cpu)" in html
    assert "nc-badge nc-ok" in html and "nc-badge nc-low" in html
    assert "tree&lt;1&gt;" in html and "no ops" in html
    assert "<i>unexplained</i>" in html and 'class="nc-warn"' not in html

    overlapping = PipelineReport(stages, Measurement(1e-3, (1e-3,) * 3))._repr_html_()
    assert "(measured total 1.000 ms)" in overlapping
    assert "Stages sum to more than the measured total" in overlapping
    assert 'class="nc-bar neg"' in overlapping

    noisy = Measurement(1e-3, (0.5e-3, 1e-3, 1e-3, 2e-3, 3e-3))
    no_total = PipelineReport((StageResult("only", 1, noisy, 1.0),))._repr_html_()
    assert "<i>sum</i>" in no_total and "only: Noisy timing" in no_total
    duck = PipelineReport((StageResult("duck", 1, SimpleNamespace(median_seconds=1e-3), 1.0),))
    assert "duck" in duck._repr_html_()


def _attribution(**kwargs):
    components = (
        GapComponent("roofline_floor", 1e-3, 0.5, "floor <work>", "reduce work"),
        GapComponent("dispatch", 8e-4, 0.4, "launches", "use graphs"),
        GapComponent("residual", 2e-4, 0.1, "rest", "profile"),
    )
    defaults = {
        "measured_seconds": 2e-3,
        "components": components,
        "kernel_count": 12,
        "calibration": None,
        "overexplained": False,
        "bound_violated": False,
    }
    return GapAttribution(**{**defaults, **kwargs})


def test_gap_attribution_html():
    html = _attribution()._repr_html_()
    assert "Gap attribution — measured 2.000 ms, 12 kernels" in html
    assert "floor &lt;work&gt;" in html
    assert "explained by model: <b>90.0%</b>" in html
    assert "<li>dispatch (40%" in html and 'class="nc-warn"' not in html

    calibrated = _attribution(
        calibration=HardwareCalibration(1e12, 1e11, source="bench"),
        overexplained=True,
        warnings=("few samples",),
    )._repr_html_()
    assert "calibration: bench" in calibrated
    assert "negative residual" in calibrated and "⚠ few samples" in calibrated

    violated = _attribution(bound_violated=True, overexplained=True)._repr_html_()
    assert "below the roofline floor" in violated and "negative residual" not in violated


def test_untrusted_strings_are_escaped_everywhere():
    evil = "<script>x</script>"
    hardware = HardwareSpec(evil, peak_flops=1e13, memory_bandwidth=1e12)
    gap = _gap(hardware=hardware)
    object.__setattr__(gap, "bottleneck", evil)  # as a crafted saved report could
    stage = StageResult("s", 1, Measurement(1e-3, (1e-3,) * 3), 1.0, gap=gap)
    for html in (gap._repr_html_(), PipelineReport((stage,))._repr_html_()):
        assert "<script>" not in html and "&lt;script&gt;" in html
