"""Save, load and diff reports (issue #182)."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

import neural_cost as nc
from neural_cost.analysis import analyze_gap
from neural_cost.cli import main
from neural_cost.cli.diff_cmd import parse_threshold
from neural_cost.estimate import estimate_operations
from neural_cost.hardware import CacheSpec, HardwareSpec
from neural_cost.operations import Operation
from neural_cost.pipeline import PipelineReport, StageResult
from neural_cost.profiler import Measurement
from neural_cost.reports import SCHEMA_VERSION, read_report

CPU = HardwareSpec(
    "Fake CPU",
    peak_flops=1e12,
    memory_bandwidth=1e11,
    memory_capacity=2**34,
    caches=(CacheSpec("L2", 1e12, 2**20),),
    device_type="cpu",
)
OPS = [
    Operation(
        "conv", "conv2d", ((1, 3, 32, 32), (8, 3, 3, 3)), (1, 8, 30, 30), attrs={"stride": (1, 1)}
    ),
    Operation("mm", "matmul", ((64, 64), (64, 64)), (64, 64)),
    Operation("mm", "matmul", ((64, 64), (64, 64)), (64, 64)),
]


def _samples(median: float, spread: float = 0.02) -> tuple[float, ...]:
    return tuple(median * (1 + spread * k) for k in (-2, -1, 0, 1, 2))


def _gap(median=1e-3, ops=OPS, hardware=CPU, device="cpu", shapes=((1, 3, 32, 32),), samples=None):
    measurement = Measurement(median, samples or _samples(median), device=device)
    report = analyze_gap(
        estimate_operations(ops),
        measurement,
        hardware,
        operations=ops,
        coverage=nc.Coverage.from_counts(3, 1, ["sort"], 128, unit="modules"),
    )
    return replace(report, input_shapes=shapes)


def _pipeline(net=2e-3, total=5e-3, device="cpu", extra=()):
    gap = _gap()
    stages = (
        StageResult("net", 2, Measurement(net, _samples(net)), 0.6, gap=gap),
        StageResult("env", 4, Measurement(1e-4, _samples(1e-4)), 0.1, note="no ops"),
        *extra,
    )
    measured = Measurement(total, _samples(total), device=device) if total else None
    return PipelineReport(stages, measured)


def test_gap_analysis_round_trip(tmp_path):
    report = _gap()
    path = report.save(tmp_path / "gap.json")
    envelope = json.loads(path.read_text())
    assert envelope["format"] == "neural-cost-report"
    assert envelope["schema_version"] == SCHEMA_VERSION
    assert envelope["kind"] == "GapAnalysis"
    assert envelope["neural_cost_version"] == nc.__version__
    loaded = nc.GapAnalysis.load(path)
    assert loaded == report
    assert loaded.operations[0].attrs == {"stride": (1, 1)}
    assert loaded.hardware.caches == CPU.caches
    assert loaded.coverage.unmodeled_primitives == (("sort", 1),)
    assert loaded.render() == report.render()


def test_pipeline_report_round_trip(tmp_path):
    for report in (_pipeline(), _pipeline(total=None)):
        path = report.save(tmp_path / "pipe.json")
        loaded = PipelineReport.load(path)
        assert loaded == report
        assert loaded.render() == report.render()
    assert read_report(path).kind == "PipelineReport"
    bare = nc.GapAnalysis(1e-3, 1e-3, 5e-4, 2e-3, 0.5, 1e9, 1e8, "compute", ())
    assert nc.load_report(bare.save(tmp_path / "bare.json")) == bare


def test_load_ignores_unknown_fields(tmp_path):
    path = _gap().save(tmp_path / "gap.json")
    envelope = json.loads(path.read_text())
    envelope["report"]["added_in_a_later_version"] = 1
    envelope["report"]["measurement"]["new_field"] = 2
    path.write_text(json.dumps(envelope))
    assert nc.load_report(path) == _gap()


def test_load_errors(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text("[]")
    with pytest.raises(ValueError, match="not a saved neural-cost report"):
        nc.load_report(path)
    envelope = {"format": "neural-cost-report", "schema_version": SCHEMA_VERSION + 1}
    path.write_text(json.dumps(envelope))
    with pytest.raises(ValueError, match="Upgrade neural-cost"):
        nc.load_report(path)
    path.write_text(json.dumps({**envelope, "schema_version": 1, "kind": "Other"}))
    with pytest.raises(ValueError, match="unknown kind"):
        nc.load_report(path)
    gap_path = _gap().save(tmp_path / "gap.json")
    pipe_path = _pipeline().save(tmp_path / "pipe.json")
    with pytest.raises(TypeError, match="not a GapAnalysis"):
        nc.GapAnalysis.load(pipe_path)
    with pytest.raises(TypeError, match="not a PipelineReport"):
        PipelineReport.load(gap_path)
    with pytest.raises(TypeError, match="cannot save"):
        nc.save_report(object(), tmp_path / "x.json")


def test_diff_regression_and_changed_operations():
    candidate_ops = [OPS[0], Operation("mm", "matmul", ((64, 64), (64, 128)), (64, 128)), OPS[2]]
    candidate_ops.append(Operation("new", "elementwise", ((64, 64),), (64, 64)))
    diff = nc.diff_reports(_gap(), _gap(median=1.5e-3, ops=candidate_ops[1:]))
    assert diff.change == pytest.approx(0.5)
    assert diff.speedup == pytest.approx(1 / 1.5)
    assert diff.significant is True
    assert diff.is_slower(0.05) and not diff.is_slower(0.6)
    status = {row.name: row.status for row in diff.rows}
    assert status == {"conv": "removed", "mm": "changed", "mm#2": "changed", "new": "added"}
    text = diff.render()
    assert "50.0% slower (beyond timing noise" in text
    assert "conv: removed" in text and "new: added" in text
    assert "FLOPs 524.3 KFLOP -> 1.0 MFLOP" in text
    assert "WARNING" not in text
    assert "changed operations" not in diff.render(top=0)
    payload = diff.to_dict()
    json.dumps(payload, allow_nan=False)
    assert payload["change"] == pytest.approx(0.5)
    assert {"share_change", "regime_changed"} <= set(payload["rows"][0])


def test_diff_same_run_and_noise():
    same = nc.diff_reports(_gap(), _gap())
    assert same.change == 0 and same.significant is False
    text = same.render()
    assert "no change (within timing noise" in text and "operations: no changes" in text
    assert "on both" in text
    faster = nc.diff_reports(_gap(), _gap(median=0.5e-3))
    assert "50.0% faster" in faster.verdict() and not faster.is_slower()
    few = nc.diff_reports(_gap(samples=(1e-3, 1e-3)), _gap())
    assert few.significant is None and few.baseline_spread is None
    assert "noise unknown" in few.render() and "spread: baseline –" in few.render()


def test_diff_regime_change_and_rows():
    row = nc.DiffRow("x", "changed", 0.2, 0.3, 1, 2, 3, 3, "memory", "compute")
    assert row.share_change == pytest.approx(0.1) and row.regime_changed
    assert not nc.DiffRow("y", "added", candidate_regime="memory").regime_changed
    a = _gap(ops=[Operation("mm", "matmul", ((4, 4), (4, 4)), (4, 4))])
    b = _gap(ops=[Operation("mm", "matmul", ((512, 512), (512, 512)), (512, 512))])
    diff = nc.diff_reports(a, b)
    assert "regime: memory-bound -> compute-bound" in diff.render()
    assert "memory-bound -> compute-bound" in diff.render().splitlines()[-1]


def test_diff_warns_about_device_hardware_and_shapes():
    other = HardwareSpec("Fake GPU", peak_flops=1e13, memory_bandwidth=1e12, device_type="gpu")
    diff = nc.diff_reports(_gap(), _gap(hardware=other, device="cuda:0", shapes=((2, 3, 32, 32),)))
    text = diff.render()
    assert "WARNING: Device differs: baseline ran on cpu, candidate on cuda:0." in text
    assert "WARNING: Hardware spec differs" in text
    assert "WARNING: Input shapes differ" in text
    bare = nc.GapAnalysis(1e-3, 1e-3, 5e-4, 2e-3, 0.5, 1e9, 1e8, "compute", ())
    plain = nc.diff_reports(bare, bare)
    assert plain.warnings == () and plain.baseline_coverage is None
    assert "coverage:" not in plain.render() and "operations" not in plain.render()


def test_diff_pipelines():
    gone = StageResult("tree", 1, Measurement(1e-4, _samples(1e-4)), 0.02)
    baseline = _pipeline(extra=(gone,))
    candidate = _pipeline(net=3e-3, total=7e-3, device="cuda:0")
    diff = nc.diff_reports(baseline, candidate)
    assert diff.kind == "PipelineReport" and diff.change == pytest.approx(0.4)
    status = {row.name: row.status for row in diff.rows}
    assert status == {"net": "changed", "env": "same", "tree": "removed"}
    text = diff.render()
    assert "net: 4.000 ms -> 6.000 ms" in text and "tree: removed" in text
    assert "Device differs" in text and "roofline efficiency" not in text
    one_sided = nc.diff_reports(_pipeline(total=None), _pipeline())
    assert "Only one run measured the end-to-end total" in one_sided.render()
    assert one_sided.significant is None
    assert "stages: no changes" in nc.diff_reports(_pipeline(), _pipeline()).render()


def test_diff_rejects_mixed_kinds():
    with pytest.raises(TypeError, match="cannot diff a GapAnalysis with a PipelineReport"):
        nc.diff_reports(_gap(), _pipeline())


@pytest.mark.parametrize(
    ("text", "expected"), [("5%", 0.05), ("0.05", 0.05), (" 10 % ", 0.1), ("ten%", None)]
)
def test_parse_threshold(text, expected):
    if expected is None:
        with pytest.raises(argparse.ArgumentTypeError):
            parse_threshold(text)
    else:
        assert parse_threshold(text) == pytest.approx(expected)
    with pytest.raises(argparse.ArgumentTypeError, match="negative"):
        parse_threshold("-1%")


@pytest.fixture
def saved(tmp_path):
    baseline = _gap().save(tmp_path / "baseline.json")
    candidate = _gap(median=1.2e-3).save(tmp_path / "candidate.json")
    return baseline, candidate


def test_cli_diff_text_and_gate(saved, capsys):
    baseline, candidate = saved
    main(["diff", str(baseline), str(candidate), "--fail-if-slower", "50%"])
    assert "ok: within the 50.0% limit" in capsys.readouterr().out
    with pytest.raises(SystemExit) as exc:
        main(["diff", str(baseline), str(candidate), "--fail-if-slower", "5%"])
    assert exc.value.code == 1
    assert "REGRESSION: 20.0% slower, past the 5.0% limit" in capsys.readouterr().out
    main(["diff", str(baseline), str(candidate)])
    out = capsys.readouterr().out
    assert "20.0% slower" in out and "limit" not in out


def test_cli_diff_json_and_version_note(saved, capsys):
    baseline, candidate = saved
    main(["diff", str(baseline), str(candidate), "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert payload["regression"] is False and payload["warnings"] == []
    envelope = json.loads(candidate.read_text())
    envelope["neural_cost_version"] = "0.0.1"
    candidate.write_text(json.dumps(envelope))
    with pytest.raises(SystemExit):
        main(["diff", str(baseline), str(candidate), "--json", "--fail-if-slower", "0.1"])
    payload = json.loads(capsys.readouterr().out)
    assert payload["regression"] is True and payload["fail_if_slower"] == 0.1
    assert payload["neural_cost_versions"] == [nc.__version__, "0.0.1"]
    assert any("different neural-cost versions" in w for w in payload["warnings"])
    main(["diff", str(baseline), str(candidate)])
    assert "note: Saved by different neural-cost versions" in capsys.readouterr().out


def test_profile_records_input_shapes_and_saves(tmp_path, monkeypatch, capsys):
    torch = pytest.importorskip("torch")
    model = torch.nn.Linear(8, 4)
    report = nc.profile(model, torch.ones(2, 8), hardware=CPU, warmup=1, repeats=3)
    assert report.input_shapes == ((2, 8),)
    assert nc.load_report(report.save(tmp_path / "r.json")).input_shapes == ((2, 8),)

    script = tmp_path / "bench.py"
    script.write_text(
        "import torch\n\ndef build():\n    return torch.nn.Linear(8, 4), (torch.ones(2, 8),)\n"
    )
    monkeypatch.setattr("neural_cost.hardware_detect.detect_hardware", lambda **kwargs: (CPU, None))
    args = ["profile", f"{script}:build", "--warmup", "1", "--repeats", "3"]
    main([*args, "--save", str(tmp_path / "a.json")])
    assert f"saved: {tmp_path / 'a.json'}" in capsys.readouterr().out
    main([*args, "--json", "--save", str(tmp_path / "b.json")])
    assert json.loads(capsys.readouterr().out)["input_shapes"] == [[2, 8]]
    assert nc.load_report(tmp_path / "b.json").input_shapes == ((2, 8),)


def test_input_shapes_skip_unknown_dimensions():
    from neural_cost.api import _input_shapes

    inputs = (SimpleNamespace(shape=(2, None)), SimpleNamespace(shape=(3,)), 1.0)
    assert _input_shapes(inputs) == ((3,),)
