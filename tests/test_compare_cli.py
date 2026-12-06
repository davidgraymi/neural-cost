"""Tests for ``neural-cost compare`` (the framework head-to-head) and its legacy entry point."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from neural_cost import _cli
from neural_cost.cli import compare_cmd, main
from neural_cost.cli.compare_cmd import Result, print_results, print_summary
from neural_cost.hardware import HardwareSpec

FAST = ["--warmup", "1", "--repeats", "2"]


@pytest.fixture
def tiny(monkeypatch):
    """Shrink the workloads and skip the bandwidth benchmark."""
    if not compare_cmd.available_adapters():
        pytest.skip("needs torch, jax or tensorflow")
    monkeypatch.setattr(compare_cmd, "SHAPES", [(2, 8, 8)])
    hw = HardwareSpec("Fake", peak_flops=1e12, memory_bandwidth=1e11)
    detection = SimpleNamespace(source="test", measured_bandwidth_gb_s=12.5)
    monkeypatch.setattr(compare_cmd, "detect_hardware", lambda **_: (hw, detection))


def test_compare_every_installed_framework(tiny, capsys):
    main(["compare", *FAST, "--peak-flops", "2e12", "--memory-bandwidth", "2e11"])
    out = capsys.readouterr().out
    assert "measured NumPy STREAM: 12.5 GB/s" in out
    assert "Per-framework summary" in out
    assert "2.00 TFLOP/s" in out


def test_compare_json(tiny, capsys):
    main(["compare", *FAST, "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert payload["hardware"]["name"] == "Fake"
    assert {r["shape_label"] for r in payload["results"]} == {"2×8→8"}


def test_compare_without_frameworks(monkeypatch, capsys):
    monkeypatch.setattr(compare_cmd, "available_adapters", list)
    monkeypatch.setattr(compare_cmd, "detect_hardware", lambda **_: (None, None))
    with pytest.raises(SystemExit) as exc:
        main(["compare", "--json"])
    assert exc.value.code == 1
    assert "Install at least one framework" in capsys.readouterr().err


def test_compare_main_exit_code(capsys):
    with pytest.raises(SystemExit) as exc:
        compare_cmd.compare_main(["script.py:f"])
    assert exc.value.code == 2
    assert "requires --platforms" in capsys.readouterr().err


def test_legacy_main(monkeypatch):
    calls = []
    monkeypatch.setattr(_cli, "compare_main", lambda: calls.append(True))
    _cli.main()
    assert calls == [True]


def test_backend_compare_needs_target(capsys):
    args = SimpleNamespace(platforms="cpu", target=None)
    assert compare_cmd.run_compare(args) == 2
    assert "needs a target" in capsys.readouterr().err


def test_backend_compare_text(monkeypatch, capsys):
    from neural_cost import backends

    comparison = SimpleNamespace(render=lambda: "TABLE", results=[SimpleNamespace(ok=False)])
    monkeypatch.setattr(backends, "compare_backends", lambda *a, **k: comparison)
    args = SimpleNamespace(
        platforms="cpu, ,mps", target="x.py:f", baseline=None, warmup=0, repeats=1, json=False
    )
    assert compare_cmd.run_compare(args) == 1
    assert capsys.readouterr().out.strip() == "TABLE"


def test_print_results_over_roofline_and_multiple_frameworks(capsys):
    def result(fw, eff):
        return Result(fw, "1×1→1", 2, 4, 0.5, 1.0, 0.1, eff, 1.0, 1.0, "memory")

    hw = HardwareSpec("Fake", 1e12, 1e11)
    rows = [result("A", 0.5), result("B", 1.5)]
    print_results(rows, hw)
    print_summary(rows)
    out = capsys.readouterr().out
    assert ">100%*" in out
    assert "50.0%" in out


def test_compare_main_success_without_measured_bandwidth(tiny, monkeypatch, capsys):
    pytest.importorskip("torch")
    hw = HardwareSpec("Fake", peak_flops=1e12, memory_bandwidth=1e11)
    detection = SimpleNamespace(source="spec sheet", measured_bandwidth_gb_s=None)
    monkeypatch.setattr(compare_cmd, "detect_hardware", lambda **_: (hw, detection))
    monkeypatch.setattr(compare_cmd, "available_adapters", lambda: ["torch"])
    compare_cmd.compare_main(FAST)
    out = capsys.readouterr().out
    assert "spec sheet" in out and "measured NumPy" not in out
