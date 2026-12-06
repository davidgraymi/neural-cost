"""Backend comparison across JAX platforms in subprocesses (issue #57)."""

import json
import textwrap

import pytest

from neural_cost import BackendComparison, BackendResult, compare_backends
from neural_cost.backends import _error_line


def comparison():
    return BackendComparison(
        (
            BackendResult(
                "cpu",
                "cpu:0",
                0.020,
                hardware_name="Apple M3 (CPU)",
                peak_flops=6e11,
                memory_bandwidth=1e11,
                efficiency=0.2,
                bottleneck="memory",
                coverage=1.0,
            ),
            BackendResult("mps", "mps:0", 0.005, hardware_name="Apple M3 (10-core GPU)"),
            BackendResult("cuda", error="worker failed (1): RuntimeError: no cuda"),
        ),
        baseline="cpu",
    )


def test_speedups_render_and_dict():
    result = comparison()
    assert result.speedup("mps") == pytest.approx(4.0)
    assert result.speedup("cpu") == pytest.approx(1.0)
    assert result.speedup("cuda") is None and result.speedup("tpu") is None
    assert result.fastest().platform == "mps"
    text = result.render()
    assert "speedup vs cpu" in text and "4.00x" in text
    assert "0.60 TFLOP/s, 100 GB/s" in text and "20.0% (memory-bound)" in text
    assert "cuda: worker failed (1): RuntimeError: no cuda" in text
    data = result.to_dict()
    assert data["results"][1]["speedup"] == pytest.approx(4.0)
    assert json.dumps(data)


def test_error_line_prefers_exception():
    stderr = "Traceback...\nRuntimeError: backend missing\nFor simplicity, JAX has removed frames"
    assert _error_line(stderr) == "RuntimeError: backend missing"
    assert _error_line("") == "no output"
    assert _error_line("x" * 500).endswith("…")


TARGET = """
def build():
    import jax, jax.numpy as jnp
    return jax.jit(lambda x, w: jnp.tanh(x @ w)), (jnp.ones((8, 16)), jnp.ones((16, 16)))

def bad():
    return 42
"""


@pytest.fixture
def target(tmp_path):
    pytest.importorskip("jax")
    path = tmp_path / "bench.py"
    path.write_text(textwrap.dedent(TARGET))
    return path


def test_compare_backends_runs_each_platform_in_subprocess(target):
    result = compare_backends(f"{target}:build", ["cpu", "no_such_platform"], warmup=1, repeats=2)
    cpu, missing = result.results
    assert cpu.ok and cpu.device and cpu.hardware_device_type == "cpu"
    assert cpu.efficiency is not None and cpu.coverage == 1.0
    assert not missing.ok and "no_such_platform" in missing.error
    assert result.baseline == "cpu"


def test_bad_factory_reports_error(target):
    result = compare_backends(f"{target}:bad", ["cpu"], warmup=0, repeats=1)
    assert "TypeError" in result.results[0].error
    with pytest.raises(ValueError):
        compare_backends(f"{target}:build", [" "])


def test_cli_compare_platforms_json(target, capsys):
    from neural_cost.cli.root import build_parser

    args = build_parser().parse_args(
        ["compare", f"{target}:build", "--platforms", "cpu", "--repeats", "2", "--json"]
    )
    assert args.func(args) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["baseline"] == "cpu" and payload["results"][0]["speedup"] == 1.0

    no_platforms = build_parser().parse_args(["compare", f"{target}:build"])
    assert no_platforms.func(no_platforms) == 2


KWARGS_TARGET = """
def build():
    import jax.numpy as jnp
    return (lambda x, scale: x * scale), (jnp.ones(4),), {"scale": 2.0}
"""


def _run_main(target, *extra, capsys):
    from neural_cost import backends

    backends.main([str(target), "--warmup", "0", "--repeats", "1", *extra])
    return json.loads(capsys.readouterr().out)


def test_worker_in_process_with_roofline(target, capsys):
    payload = _run_main(f"{target}:build", capsys=capsys)
    assert payload["coverage"] == 1.0
    assert payload["bottleneck"] in {"compute", "memory"}


def test_worker_in_process_variants(target, tmp_path, monkeypatch, capsys):
    from neural_cost.adapters import JaxAdapter
    from neural_cost.operations import Operation

    kwargs_target = tmp_path / "kw.py"
    kwargs_target.write_text(textwrap.dedent(KWARGS_TARGET))
    payload = _run_main(f"{kwargs_target}:build", capsys=capsys)
    assert "efficiency" not in payload  # keyword arguments skip the roofline

    payload = _run_main(f"{target}:build", "--no-roofline", capsys=capsys)
    assert "efficiency" not in payload and payload["hardware_name"]

    def broken_trace(self, function, args):
        raise RuntimeError("untraceable")

    monkeypatch.setattr(JaxAdapter, "operations", broken_trace)
    assert "efficiency" not in _run_main(f"{target}:build", capsys=capsys)

    one_op = Operation("mm", "matmul", ((8, 16), (16, 16)), (8, 16))
    monkeypatch.setattr(JaxAdapter, "operations", lambda self, function, args: [one_op])
    payload = _run_main(f"{target}:build", capsys=capsys)
    assert "efficiency" in payload and "coverage" not in payload

    def no_hardware(self, *args, **kwargs):
        raise RuntimeError("no spec")

    monkeypatch.setattr(JaxAdapter, "hardware", no_hardware)
    payload = _run_main(f"{target}:build", capsys=capsys)
    assert payload["error"] == "hardware detection failed: no spec"

    with pytest.raises(TypeError, match="must return"):
        _run_main(f"{target}:bad", capsys=capsys)


def test_run_worker_timeout_and_unparseable_output(monkeypatch):
    import subprocess

    from neural_cost import backends

    commands = []

    def timeout(command, **kwargs):
        commands.append(command)
        raise subprocess.TimeoutExpired(command, kwargs["timeout"])

    monkeypatch.setattr(backends.subprocess, "run", timeout)
    result = compare_backends("t.py:f", ["cpu"], roofline=False, timeout=5)
    assert result.results[0].error == "timed out after 5 s"
    assert "--no-roofline" in commands[0]

    completed = subprocess.CompletedProcess([], 1, stdout="{broken\nlog line\n", stderr="")
    monkeypatch.setattr(backends.subprocess, "run", lambda command, **kwargs: completed)
    result = compare_backends("t.py:f", ["cpu"])
    assert result.results[0].error == "worker failed (1): no output"
