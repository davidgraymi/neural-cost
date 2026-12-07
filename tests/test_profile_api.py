"""Tests for ``neural_cost.profile`` and ``neural-cost profile script.py:build``."""

from __future__ import annotations

import json
import textwrap
from types import SimpleNamespace

import pytest

import neural_cost as nc
from neural_cost import api
from neural_cost.adapters.base import FrameworkAdapter
from neural_cost.cli import main
from neural_cost.cli.profile_cmd import is_code_target
from neural_cost.hardware import HardwareSpec
from neural_cost.operations import Operation
from neural_cost.profiler import Measurement

FAKE = HardwareSpec("Fake CPU", peak_flops=1e12, memory_bandwidth=1e11, device_type="cpu")
FAST = {"warmup": 1, "repeats": 3}


class _StubAdapter(FrameworkAdapter):
    """An adapter with fixed operations and a fixed measurement on ``device``."""

    name = "stub"

    def __init__(self, device: str | None = "cpu") -> None:
        self.device = device
        self.calls: list[dict] = []

    def operations(self, model, example_inputs):
        self.coverage = nc.Coverage(1, 0, 0, unit="modules")
        return [Operation("mm", "matmul", ((64, 64), (64, 64)), (64, 64))]

    def benchmark(self, function, *args, **kwargs):
        self.calls.append(kwargs)
        return Measurement(1e-3, (1e-3, 1e-3, 1e-3), device=self.device)


def test_profile_with_stub_adapter_attaches_everything():
    adapter = _StubAdapter()
    report = nc.profile(
        lambda x: x, 1, adapter=adapter, hardware=FAKE, warmup=2, repeats=4, min_sample_seconds=0.1
    )
    assert adapter.calls == [{"warmup": 2, "repeats": 4, "min_sample_seconds": 0.1}]
    assert report.hardware is FAKE
    assert report.measurement is not None and report.measurement.device == "cpu"
    assert [op.name for op in report.operations] == ["mm"]
    assert report.coverage is not None and report.coverage.fraction == 1.0
    assert len(report.layer_analyses) == 1
    text = str(report)
    assert text == report.render()
    assert "hardware: Fake CPU (1.00 TFLOP/s, 100.0 GB/s)" in text
    assert "(median of 3 runs on cpu, spread 0.0%)" in text


@pytest.mark.parametrize(
    ("measured", "inputs", "expected"),
    [
        ("cpu", (), "cpu"),
        (None, (SimpleNamespace(device="cuda:0"),), "cuda:0"),
        (None, (SimpleNamespace(device=lambda: "x"),), None),
        (None, (), None),
    ],
)
def test_profile_detects_hardware_for_the_measured_device(monkeypatch, measured, inputs, expected):
    seen = {}

    def fake_detect(device=None, benchmark_memory=True):
        seen.update(device=device, benchmark_memory=benchmark_memory)
        return FAKE, None

    monkeypatch.setattr("neural_cost.hardware_detect.detect_hardware", fake_detect)
    nc.profile(lambda *a: None, *inputs, adapter=_StubAdapter(measured), benchmark_memory=False)
    assert seen == {"device": expected, "benchmark_memory": False}


def test_profile_accepts_an_adapter_name(monkeypatch):
    stub = _StubAdapter()
    monkeypatch.setattr("neural_cost.adapters.get_adapter", lambda name: stub)
    report = nc.profile(lambda x: x, 1, adapter="anything", hardware=FAKE)
    assert report.measurement is not None and stub.calls


def test_infer_framework_rejects_plain_python():
    with pytest.raises(ValueError, match="cannot tell which framework"):
        nc.infer_framework(lambda x: x, (1.0, [2.0], {"a": 3}))


def test_infer_framework_from_a_bound_method_and_nested_inputs():
    torch = pytest.importorskip("torch")
    model = torch.nn.Linear(2, 2)
    assert nc.infer_framework(model.forward, ()) == "torch"
    assert nc.infer_framework(lambda d: d, ({"x": [torch.ones(1)]},)) == "torch"


def test_gap_analysis_to_dict_is_strict_json():
    report = nc.profile(lambda x: x, 1, adapter=_StubAdapter(), hardware=FAKE)
    payload = report.to_dict()
    json.dumps(payload, allow_nan=False)
    assert payload["hardware"]["name"] == "Fake CPU"
    assert payload["measurement"]["samples_seconds"] == [1e-3, 1e-3, 1e-3]
    assert payload["operations"][0]["inputs"] == [[64, 64], [64, 64]]


def test_to_jsonable_handles_odd_values():
    from neural_cost._serialize import to_jsonable

    assert to_jsonable({1: float("inf"), "b": (float("nan"), object)}) == {
        "1": None,
        "b": [None, str(object)],
    }


def test_profile_pytorch():
    torch = pytest.importorskip("torch")
    model = torch.nn.Sequential(torch.nn.Linear(32, 64), torch.nn.ReLU(), torch.nn.Linear(64, 8))
    report = nc.profile(model, torch.randn(4, 32), hardware=FAKE, **FAST)
    assert len(report.operations) == 2
    assert report.coverage is not None and report.coverage.unit == "modules"
    assert report.measurement is not None and report.measurement.device == "cpu"
    assert len(report.measurement.samples_seconds) == 3


def test_profile_pytorch_detects_cpu_hardware():
    torch = pytest.importorskip("torch")
    report = nc.profile(torch.nn.Linear(16, 16), torch.randn(2, 16), benchmark_memory=False, **FAST)
    assert report.hardware is not None and report.hardware.device_type == "cpu"
    assert not any("Device mismatch" in finding for finding in report.findings)


def test_profile_jax():
    pytest.importorskip("jax")
    import jax
    import jax.numpy as jnp

    fn = jax.jit(lambda x, w: jnp.tanh(x @ w))
    report = nc.profile(fn, jnp.ones((8, 16)), jnp.ones((16, 16)), hardware=FAKE, **FAST)
    assert {op.kind for op in report.operations} >= {"matmul"}
    assert report.coverage is not None and report.coverage.unit == "equations"
    assert api.infer_framework(lambda x: x, (jnp.ones(1),)) == "jax"


def test_profile_tensorflow():
    tf = pytest.importorskip("tensorflow")
    model = tf.keras.Sequential([tf.keras.Input((16,)), tf.keras.layers.Dense(8)])
    report = nc.profile(model, tf.ones((4, 16)), hardware=FAKE, **FAST)
    assert [op.kind for op in report.operations] == ["linear"]
    assert report.measurement is not None and report.measurement.device == "cpu"


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("bench.py:build", True),
        ("pkg.module:build", True),
        ("hf:mistralai/Mistral-7B-v0.1", False),
        ("meta-llama/Meta-Llama-3-8B", False),
        ("C:\\models\\config.json", False),
        ("bench.py:", False),
        (None, False),
    ],
)
def test_is_code_target(value, expected):
    assert is_code_target(value) is expected


@pytest.fixture
def script(tmp_path, monkeypatch):
    """Write a build() script around a stub adapter and make the stub the inferred one."""
    path = tmp_path / "bench.py"
    path.write_text(
        textwrap.dedent(
            """
            def build():
                return (lambda x: x), [1.0]

            def build_kwargs():
                return (lambda x, y=1: x), (1.0,), {"y": 2}

            def build_bad():
                return 1
            """
        )
    )
    monkeypatch.setattr("neural_cost.adapters.get_adapter", lambda name: _StubAdapter())
    monkeypatch.setattr(
        "neural_cost.hardware_detect.detect_hardware", lambda **kwargs: (FAKE, None)
    )
    return path


def test_cli_profile_script(script, capsys):
    main(["profile", f"{script}:build", "--framework", "stub", "--top", "0"])
    out = capsys.readouterr().out
    assert "hardware: Fake CPU" in out
    assert "top 1" not in out


def test_cli_profile_script_json_with_explicit_hardware(script, capsys):
    main(
        [
            "profile",
            f"{script}:build",
            "--framework",
            "stub",
            "--json",
            "--peak-flops",
            "2e12",
            "--memory-bandwidth",
            "2e11",
            "--device-name",
            "Mine",
        ]
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["hardware"]["name"] == "Mine"
    assert payload["hardware"]["peak_flops"] == 2e12


@pytest.mark.parametrize(
    ("target", "extra", "message"),
    [
        ("build_kwargs", [], "keyword arguments are not supported"),
        ("build_bad", [], "must return (fn, args)"),
        ("build", ["--peak-flops", "1e12"], "pass both --peak-flops and --memory-bandwidth"),
    ],
)
def test_cli_profile_script_errors(script, capsys, target, extra, message):
    with pytest.raises(SystemExit) as exc:
        main(["profile", f"{script}:{target}", "--framework", "stub", *extra])
    assert exc.value.code == 1
    assert message in capsys.readouterr().err


def test_timing_note_without_samples_device_or_spread():
    estimate = nc.CostEstimate(flops=10**6, read_bytes=10**5, write_bytes=10**5, operations=1)
    duck = SimpleNamespace(median_seconds=1e-3)
    assert "median of" not in nc.analyze_gap(estimate, duck, FAKE).render()
    two = Measurement(1e-3, (1e-3, 1e-3))
    assert "(median of 2 runs)" in nc.analyze_gap(estimate, two, FAKE).render()


def test_render_without_hardware():
    report = nc.GapAnalysis(1e-3, 1e-3, 5e-4, 2e-3, 0.5, 1e9, 1e8, "compute", ())
    assert "hardware:" not in report.render()
