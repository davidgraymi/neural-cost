"""Tests for the pytest plugin: ``@pytest.mark.perf_budget`` and the ``nc_profile`` fixture."""

from __future__ import annotations

import importlib
import sys
import textwrap
from types import SimpleNamespace

import pytest

import neural_cost as nc
from neural_cost import pytest_plugin
from neural_cost.pytest_plugin import Budget, check_budget, device_available, report_filename

pytest_plugins = ["pytester"]

# A conftest for the inner test runs: a stub adapter with a fixed operation and
# fixed timings, so each run's median, spread, efficiency and coverage are known.
CONFTEST = """
import pytest
import neural_cost as nc
from neural_cost.adapters.base import FrameworkAdapter
from neural_cost.hardware import HardwareSpec
from neural_cost.operations import Operation
from neural_cost.profiler import Measurement

FAKE = HardwareSpec("Fake CPU", peak_flops=1e12, memory_bandwidth=1e11, device_type="cpu")


class Stub(FrameworkAdapter):
    name = "stub"

    def __init__(self, ms, covered):
        self.ms, self.covered = ms, covered
        self.calls = []

    def operations(self, model, example_inputs):
        self.coverage = nc.Coverage(self.covered, 0, 10 - self.covered, unit="modules")
        return [Operation("mm", "matmul", ((256, 256), (256, 256)), (256, 256))]

    def benchmark(self, function, *args, **kwargs):
        self.calls.append(kwargs)
        samples = tuple(s / 1e3 for s in self.ms)
        return Measurement(sorted(samples)[len(samples) // 2], samples, device="cpu")


@pytest.fixture
def stub():
    def make(ms=(1.0, 1.0, 1.0), covered=10):
        return {"adapter": Stub(ms, covered), "hardware": FAKE}
    return make
"""


@pytest.fixture
def run(pytester):
    pytester.makeconftest(CONFTEST)

    def go(source: str, *args: str):
        pytester.makepyfile(test_budgeted=textwrap.dedent(source))
        return pytester.runpytest(*args)

    return go


def test_plugin_registers_marker_and_options(pytester):
    result = pytester.runpytest("--markers")
    result.stdout.fnmatch_lines(["@pytest.mark.perf_budget(*"])
    result = pytester.runpytest("--help")
    result.stdout.fnmatch_lines(["*--perf-baseline=DIR*", "*--perf-save=DIR*"])


def test_budget_met_passes_and_returns_report(run):
    result = run(
        """
        import pytest

        @pytest.mark.perf_budget(max_ms=5, min_efficiency=0.01, min_coverage=0.9, repeats=7, warmup=2)
        def test_fast(nc_profile, stub):
            kwargs = stub()
            report = nc_profile(lambda x: x, 1, **kwargs)
            assert report.observed_seconds == 1e-3
            assert kwargs["adapter"].calls[0]["repeats"] == 7
            assert kwargs["adapter"].calls[0]["warmup"] == 2

        def test_without_marker(nc_profile, stub):
            nc_profile(lambda x: x, 1, **stub(ms=(100.0,) * 3))
        """
    )
    result.assert_outcomes(passed=2)


def test_explicit_profile_arguments_win_over_marker(run):
    result = run(
        """
        import pytest

        @pytest.mark.perf_budget(repeats=7)
        def test_override(nc_profile, stub):
            kwargs = stub()
            nc_profile(lambda x: x, 1, repeats=3, **kwargs)
            assert kwargs["adapter"].calls[0]["repeats"] == 3
        """
    )
    result.assert_outcomes(passed=1)


def test_missed_budgets_fail_with_the_report(run):
    result = run(
        """
        import pytest

        @pytest.mark.perf_budget(max_ms=5, min_efficiency=0.9, min_coverage=0.9)
        def test_slow(nc_profile, stub):
            nc_profile(lambda x: x, 1, **stub(ms=(8.0, 8.0, 8.0), covered=5))
        """
    )
    result.assert_outcomes(failed=1)
    result.stdout.fnmatch_lines(
        [
            "*performance budget missed:",
            "*- median time 8.000 ms exceeds max_ms=5",
            "*- roofline efficiency * is below min_efficiency=90.0%",
            "*- coverage 50.0% is below min_coverage=90.0%",
            "*hardware: Fake CPU*",
        ]
    )


def test_tolerance_allows_noise(run):
    result = run(
        """
        import pytest

        @pytest.mark.perf_budget(max_ms=5, tolerance=0.1)
        def test_within(nc_profile, stub):
            nc_profile(lambda x: x, 1, **stub(ms=(5.4,) * 3))

        @pytest.mark.perf_budget(max_ms=5, tolerance=0.1)
        def test_beyond(nc_profile, stub):
            nc_profile(lambda x: x, 1, **stub(ms=(5.6,) * 3))
        """
    )
    result.assert_outcomes(passed=1, failed=1)
    result.stdout.fnmatch_lines(["*exceeds max_ms=5 (tolerance 10%)"])


@pytest.mark.parametrize(
    ("marker", "message"),
    [
        ("perf_budget(5)", "*takes keyword arguments only*"),
        ("perf_budget(max_seconds=5)", "*unknown option(s) max_seconds; known:*"),
        ("perf_budget(min_coverage=2)", "*min_coverage must be between 0 and 1*"),
        ("perf_budget(max_ms=-1)", "*max_ms must be non-negative*"),
        ("perf_budget(device='npu')", "*device must be one of cpu, gpu, cuda, mps, tpu*"),
    ],
)
def test_bad_marker_is_an_error(run, marker, message):
    result = run(
        f"""
        import pytest

        @pytest.mark.{marker}
        def test_bad(nc_profile):
            pass
        """
    )
    result.assert_outcomes(errors=1)
    result.stdout.fnmatch_lines([message])


def test_marker_without_fixture_is_an_error(run):
    result = run(
        """
        import pytest

        @pytest.mark.perf_budget(max_ms=5)
        def test_forgot():
            pass
        """
    )
    result.assert_outcomes(errors=1)
    result.stdout.fnmatch_lines(["*doesn't use the nc_profile fixture*"])


def test_absent_device_skips(run, monkeypatch):
    monkeypatch.setattr(pytest_plugin, "_torch_devices", set)
    monkeypatch.setattr(pytest_plugin, "_jax_devices", set)
    result = run(
        """
        import pytest

        @pytest.mark.perf_budget(device="tpu")
        def test_tpu(nc_profile):
            raise AssertionError("must not run")

        @pytest.mark.perf_budget(device="cpu")
        def test_cpu(nc_profile, stub):
            nc_profile(lambda x: x, 1, **stub())
        """,
        "-rs",
    )
    result.assert_outcomes(passed=1, skipped=1)
    result.stdout.fnmatch_lines(["*perf_budget needs a tpu device*"])


def test_save_then_compare_with_baseline(run, pytester):
    source = """
        import pytest

        @pytest.mark.perf_budget({options})
        def test_model(nc_profile, stub):
            nc_profile(lambda x: x, 1, **stub(ms={ms}))
            nc_profile(lambda x: x, 1, **stub())
        """
    run(source.format(options="", ms=(1.0, 1.0, 1.1)), "--perf-save", "base").assert_outcomes(
        passed=1
    )
    saved = sorted(path.name for path in (pytester.path / "base").iterdir())
    assert saved == ["test_budgeted.py_test_model-2.json", "test_budgeted.py_test_model.json"]

    # 20% slower and beyond the noise: fails the default 10% allowance.
    result = run(source.format(options="", ms=(1.2, 1.2, 1.3)), "--perf-baseline", "base")
    result.assert_outcomes(failed=1)
    result.stdout.fnmatch_lines(
        [
            "*- 20.0% slower than the baseline, more than max_regression=10.0%",
            "*Neural cost diff (GapAnalysis)*",
        ]
    )
    # The marker's allowance, then the command line's, can raise it.
    result = run(
        source.format(options="max_regression=0.25", ms=(1.2, 1.2, 1.3)), "--perf-baseline", "base"
    )
    result.assert_outcomes(passed=1)
    result = run(
        source.format(options="", ms=(1.2, 1.2, 1.3)),
        "--perf-baseline",
        "base",
        "--perf-max-regression",
        "0.25",
    )
    result.assert_outcomes(passed=1)
    # Slower, but the middle halves overlap: within the noise, so it passes.
    result = run(source.format(options="", ms=(0.9, 1.2, 1.3)), "--perf-baseline", "base")
    result.assert_outcomes(passed=1)


def test_missing_baseline_warns(run):
    result = run(
        """
        def test_model(nc_profile, stub):
            nc_profile(lambda x: x, 1, **stub())
        """,
        "--perf-baseline",
        "nowhere",
    )
    result.assert_outcomes(passed=1, warnings=1)
    result.stdout.fnmatch_lines(["*no performance baseline for test_budgeted.py::test_model*"])


def _report(median_ms: float, samples: int = 3, coverage: nc.Coverage | None = None):
    operations = [nc.Operation("mm", "matmul", ((64, 64), (64, 64)), (64, 64))]
    hardware = nc.HardwareSpec("Fake", peak_flops=1e12, memory_bandwidth=1e11)
    seconds = median_ms / 1e3
    measurement = nc.Measurement(seconds, (seconds,) * samples)
    return nc.analyze_gap(
        nc.estimate_operations(operations), measurement, hardware, coverage=coverage
    )


def test_check_budget_without_coverage_or_noise():
    report = _report(1.0)
    assert check_budget(report, Budget(min_coverage=0.5)) == [
        "coverage is unknown, so min_coverage=50.0% can't be checked"
    ]
    assert check_budget(report, Budget()) == []
    slower = nc.diff_reports(_report(1.0, samples=1), _report(2.0, samples=1))
    message = (
        "100.0% slower than the baseline, more than max_regression=10.0% "
        "(noise unknown: a run has fewer than 3 samples)"
    )
    assert check_budget(report, Budget(), slower) == [message]


def test_report_filename():
    assert (
        report_filename("tests/test_a.py::test_b[cuda-16]") == "tests_test_a.py_test_b_cuda-16.json"
    )
    assert report_filename("t.py::x", 3) == "t.py_x-3.json"


def test_device_available(monkeypatch):
    monkeypatch.setattr(pytest_plugin, "_torch_devices", lambda: {"mps", "gpu"})
    monkeypatch.setattr(pytest_plugin, "_jax_devices", lambda: {"tpu"})
    assert device_available("cpu")
    assert device_available("gpu") and device_available("mps") and device_available("tpu")
    assert not device_available("cuda")


def _fake_module(monkeypatch, name, module):
    monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(importlib.util, "find_spec", lambda _: object())


def test_framework_devices_absent(monkeypatch):
    monkeypatch.setattr(importlib.util, "find_spec", lambda _: None)
    assert pytest_plugin._torch_devices() == set()
    assert pytest_plugin._jax_devices() == set()


@pytest.mark.parametrize(
    ("cuda", "mps", "expected"),
    [
        (False, None, set()),
        (True, False, {"cuda", "gpu"}),
        (False, True, {"mps", "gpu"}),
    ],
)
def test_torch_devices(monkeypatch, cuda, mps, expected):
    backends = SimpleNamespace()
    if mps is not None:
        backends.mps = SimpleNamespace(is_available=lambda: mps)
    torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: cuda), backends=backends)
    _fake_module(monkeypatch, "torch", torch)
    assert pytest_plugin._torch_devices() == expected


def test_jax_devices(monkeypatch):
    platforms = ["cpu", "tpu", "gpu", "rocm", "METAL"]
    jax = SimpleNamespace(devices=lambda: [SimpleNamespace(platform=p) for p in platforms])
    _fake_module(monkeypatch, "jax", jax)
    assert pytest_plugin._jax_devices() == {"tpu", "cuda", "gpu", "mps"}
