"""benchmarks/report.py renders any run the same way."""

from __future__ import annotations

import pytest

from benchmarks.report import compiled_speedups, console_summary, crossover, render, write_figures


def _row(
    device="cpu", framework="torch", workload="FF DNN", variant="eager", batch=4, ms=1.0, **kw
):
    row = {
        "case_id": f"models/{framework}/{device}/{workload}/{variant}/b{batch}",
        "suite": "models",
        "framework": framework,
        "device": device,
        "workload": workload,
        "variant": variant,
        "batch": batch,
        "status": "ok",
        "latency_median_ms": ms,
        "latency_cv_pct": 1.0,
        "latency_p95_ms": ms * 1.1,
        "throughput_per_s": batch / ms * 1e3,
        "flops": 10**9,
        "bytes": 10**8,
        "arithmetic_intensity": 10.0,
        "achieved_gflops": 1.0 / ms,
        "achieved_gbps": 0.1 / ms,
        "roofline_efficiency": 0.5,
        "bottleneck": "memory",
    }
    return row | kw


def test_report_sections_and_columns(bench_payload):
    rows = [
        _row(),
        _row(variant="compiled", ms=0.5),
        _row(status="error", reason="Boom: x", variant="compiled", batch=8),
    ]
    text = render(bench_payload(rows))
    for heading in (
        "# neural-cost benchmark report",
        "## Devices",
        "## Coverage",
        "## Results: `models`",
        "## Columns",
    ):
        assert heading in text
    assert "| FF DNN | 4 | PyTorch | compiled | 0.500 |" in text
    assert "**error**, Boom: x" in text
    assert "`abcdef0123456789` (clean)" in text


def test_violations_are_flagged(bench_payload):
    text = render(bench_payload([_row(bound_violation=True)]))
    assert "beat their lower bound" in text and "⚠ below bound" in text


def test_group_rows_appear_in_coverage_only(bench_payload):
    group = _row(
        workload="*",
        variant="*",
        batch=0,
        status="skipped",
        reason="jax is not installed",
        framework="jax",
    )
    payload = bench_payload([_row(), group])
    text = render(payload)
    assert "skipped: jax is not installed" in text
    assert "* · JAX" not in text
    assert "skipped: jax is not installed" in console_summary(payload)


def test_compiled_speedup_and_crossover():
    rows = [
        _row(ms=4.0),
        _row(variant="compiled", ms=2.0),
        _row(device="cuda", batch=4, ms=8.0),
        _row(device="cpu", batch=64, ms=40.0),
        _row(device="cuda", batch=64, ms=10.0),
    ]
    assert compiled_speedups(rows)[0][-1] == "2.00×"
    (line,) = crossover(rows)
    assert line[2:5] == ["`cuda`", "B=64", "4.00×"]


def test_notes_file_is_included(bench_payload, tmp_path):
    payload = bench_payload([_row()])
    assert "## Notes" not in render(payload, out_dir=tmp_path)
    (tmp_path / "NOTES.md").write_text("PyTorch ConvNeXt is slow upstream.\n", encoding="utf-8")
    text = render(payload, out_dir=tmp_path)
    assert "## Notes\n\nPyTorch ConvNeXt is slow upstream." in text
    assert text.index("## Notes") < text.index("## Columns")


def test_figures(bench_payload, tmp_path):
    pytest.importorskip("matplotlib")
    rows = [_row(batch=b, ms=b / 4, variant=v) for b in (1, 4, 16) for v in ("eager", "compiled")]
    paths = write_figures(bench_payload(rows), tmp_path)
    assert set(paths) == {"Roofline", "Latency vs batch (models)"}
    assert all(p.exists() for p in paths.values())
