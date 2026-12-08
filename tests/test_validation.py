import dataclasses
import json
import math

import pytest

from neural_cost import (
    HardwareSpec,
    Operation,
    ValidationCase,
    fit_cost_model,
    validate_lower_bound,
    validate_predictor,
)
from neural_cost.validation import nnls, spearman

HW = HardwareSpec("test", peak_flops=1e12, memory_bandwidth=1e11)


def _synthetic(c0=20e-6, alpha=3e-6, pf=2e11, bw=4e10, noise=0.0):
    cases = []
    for i, (n, k) in enumerate(
        [
            (64, 2),
            (96, 9),
            (128, 4),
            (192, 1),
            (256, 3),
            (384, 7),
            (512, 8),
            (768, 2),
            (1024, 5),
            (2048, 12),
        ]
    ):
        flops, nbytes = 2 * n**3, 12 * n * n
        t = c0 + alpha * k + flops / pf + nbytes / bw
        t *= 1 + noise * (1 if i % 2 else -1)
        bound = max(flops / HW.peak_flops, nbytes / HW.memory_bandwidth)
        cases.append(ValidationCase(f"mm{n}", flops, nbytes, k, t, bound))
    return cases


def test_nnls_recovers_nonnegative_solution():
    rows = [[1, 0], [0, 1], [1, 1]]
    assert nnls(rows, [1, 2, 3]) == pytest.approx([1, 2], abs=1e-9)
    # Unconstrained solution has a negative coefficient; NNLS clamps it to 0.
    x = nnls([[1, 1], [1, 2], [1, 3]], [3, 2, 1])
    assert min(x) >= 0


def test_fit_recovers_generating_coefficients():
    model = fit_cost_model(_synthetic())
    assert model.call_overhead_seconds == pytest.approx(20e-6, rel=1e-4)
    assert model.dispatch_seconds == pytest.approx(3e-6, rel=1e-4)
    assert model.effective_flops == pytest.approx(2e11, rel=1e-4)
    assert model.effective_bandwidth == pytest.approx(4e10, rel=1e-3)
    cal = model.to_calibration(HW)
    assert cal.dispatch_seconds == pytest.approx(3e-6, rel=1e-4)


def test_loo_error_is_small_on_model_generated_data():
    report = validate_predictor(_synthetic(noise=0.02), hardware="test")
    assert report.bound_violations == 0
    assert report.loo_mape < 0.1
    assert report.loo_rank_correlation > 0.95
    assert report.roofline_only_mape > report.loo_mape
    assert "LOO MAPE" in report.to_markdown()
    assert '"loo_mape"' in report.to_json()


def test_lower_bound_violation_detected():
    cases = [ValidationCase("fast", 10, 10, 1, 1e-6, 2e-6), ValidationCase("ok", 1, 1, 1, 1, 0.5)]
    result = validate_lower_bound(cases)
    assert result["violations"] == 1
    assert result["tightness_max"] == pytest.approx(2.0)


def test_case_from_operations_serialized_vs_fused():
    ops = [
        Operation("fc", "linear", ((64, 64), (64, 64)), (64, 64)),
        Operation("act", "elementwise", ((64, 64),), (64, 64)),
    ]
    serial = ValidationCase.from_operations("a", ops, 1e-3, HW)
    fused = ValidationCase.from_operations("a", ops, 1e-3, HW, fused=True)
    assert fused.bytes < serial.bytes
    assert fused.lower_bound_seconds <= serial.lower_bound_seconds
    assert serial.kernels == 2
    with pytest.raises(ValueError):
        ValidationCase.from_operations("a", ops, 0, HW)


def test_spearman():
    assert spearman([1, 2, 3], [10, 20, 30]) == pytest.approx(1.0)
    assert spearman([1, 2, 3], [3, 2, 1]) == pytest.approx(-1.0)
    assert math.isnan(spearman([1], [1]))


def test_zero_shot_and_replay_predictions_are_scored():
    from neural_cost import HardwareCalibration
    from neural_cost.validation import replay_prediction

    cal = HardwareCalibration(1e11, 1e10, dispatch_seconds=1e-6, call_overhead_seconds=1e-5)
    cases = []
    for n in (32, 64, 128, 256):
        ops = [Operation("fc", "linear", ((n, n), (n, n)), (n, n))]
        measured = 2 * n**3 / 1e11 * 1.2 + 2e-5
        cases.append(
            ValidationCase.from_operations(
                f"fc{n}", ops, measured, HW, calibration=cal, isolated_seconds=[measured - 1e-5]
            )
        )
    report = validate_predictor(cases)
    assert report.zero_shot_mape is not None and report.replay_mape is not None
    assert report.replay_mape < 0.01  # replay plus call overhead reproduces the measurement
    assert "Op-replay" in report.to_markdown()

    costs = [Operation("a", "linear", ((4, 4), (4, 4)), (4, 4))]
    from neural_cost import estimate_operation

    est = [estimate_operation(op) for op in costs]
    # A missing replay falls back to the calibrated model; extra kernels add traffic.
    assert replay_prediction(est, [None], cal) > cal.call_overhead_seconds
    with pytest.raises(ValueError):
        replay_prediction(est, [], cal)


def test_cache_aware_bound_uses_resident_level():
    from neural_cost import CacheSpec

    hw = HardwareSpec("c", 1e12, 1e11, caches=(CacheSpec("L2", 1e12, 10**8),))
    ops = [Operation("act", "elementwise", ((256, 256),), (256, 256))]  # memory-bound
    warm = ValidationCase.from_operations("w", ops, 1e-3, hw)
    cold = ValidationCase.from_operations("w", ops, 1e-3, hw, cache_aware=False)
    assert warm.metadata["bound_memory_level"] == "L2"
    assert cold.metadata["bound_memory_level"] == "DRAM"
    assert warm.lower_bound_seconds < cold.lower_bound_seconds


def test_bound_credits_cache_capacity_for_a_spilling_working_set():
    # Issue #90: a 134 MB MLP with a 38 MB L3 beat the all-DRAM bound on a
    # Colab host. Up to the cache's capacity of each op's traffic may stay on
    # chip between calls, so only the excess is charged to DRAM.
    from neural_cost import CacheSpec

    cap = 4 * 1024 * 1024
    ops = [Operation("act", "elementwise", ((2048, 2048),), (2048, 2048))]  # 32 MiB of traffic
    plain = HardwareSpec("c", 1e15, 1e10)
    cached = HardwareSpec("c", 1e15, 1e10, caches=(CacheSpec("L3", float("inf"), cap),))
    cold = ValidationCase.from_operations("w", ops, 1e-3, plain)
    warm = ValidationCase.from_operations("w", ops, 1e-3, cached)
    assert warm.metadata["bound_memory_level"] == "DRAM (beyond L3)"
    assert warm.lower_bound_seconds == pytest.approx(cold.lower_bound_seconds - cap / 1e10)
    off = ValidationCase.from_operations("w", ops, 1e-3, cached, cache_aware=False)
    assert off.lower_bound_seconds == cold.lower_bound_seconds


def test_numerical_edge_cases(monkeypatch):
    from neural_cost import validation
    from neural_cost.validation import _geomean, _solve

    assert spearman([1, 1, 2], [1, 2, 3]) == pytest.approx(math.sqrt(3) / 2)
    assert math.isnan(_geomean([0.0, -1.0]))
    assert _solve([[0.0]], [1.0]) is None
    assert nnls([], []) == []
    # A singular subproblem drops the column again; with every subproblem
    # singular, the active-set loop runs out of iterations and returns zeros.
    monkeypatch.setattr(validation, "_solve", lambda matrix, rhs: None)
    assert nnls([[1.0, 0.0], [0.0, 1.0]], [1.0, 2.0]) == [0.0, 0.0]
    monkeypatch.undo()
    with pytest.raises(ValueError, match="at least one case"):
        fit_cost_model([])
    with pytest.raises(ValueError, match="needs at least one case; build ValidationCase"):
        validate_lower_bound([])


def test_fused_case_with_calibration():
    from neural_cost import HardwareCalibration

    cal = HardwareCalibration(1e11, 1e10, dispatch_seconds=1e-6, call_overhead_seconds=1e-5)
    ops = [Operation("fc", "linear", ((64, 64), (64, 64)), (64, 64))]
    case = ValidationCase.from_operations("f", ops, 1e-3, HW, fused=True, calibration=cal)
    assert case.calibrated_seconds > cal.call_overhead_seconds


def test_report_rendering_with_and_without_optional_scores():
    full = validate_predictor(_synthetic(), hardware="test")
    full_with_extras = dataclasses.replace(
        full,
        zero_shot_mape=0.1,
        zero_shot_median_ape=0.1,
        zero_shot_rank_correlation=1.0,
        replay_mape=0.2,
        replay_median_ape=0.2,
        replay_rank_correlation=1.0,
    )
    text = full_with_extras.render()
    assert "zero-shot" in text and "op-replay" in text and "leave-one-out" in text
    assert "fit (all data)" in text

    small = validate_predictor(
        [
            ValidationCase("a", 10, 10, 1, 1e-3, 1e-4, {"tag": {1}}),
            ValidationCase("b", 1, 1, 1, 1, 0.5),
        ]
    )
    assert small.loo_mape is None
    small = dataclasses.replace(small, full_model=None)
    assert "leave-one-out" not in small.render() and "fit (all data)" not in small.render()
    assert "LOO MAPE" not in small.to_markdown()
    assert "Fitted call overhead" not in small.to_markdown()
    assert '"tag": "{1}"' in small.to_json()


def _reject_constant(name):
    raise ValueError(f"non-JSON constant {name}")


def test_to_json_writes_null_for_non_finite_numbers():
    report = validate_predictor([ValidationCase("a", 10, 10, 1, 1e-3, 1e-4, {"x": [math.inf]})])
    assert math.isnan(report.bound_rank_correlation)
    data = json.loads(report.to_json(), parse_constant=_reject_constant)
    assert data["bound_rank_correlation"] is None
    assert data["cases"][0]["metadata"]["x"] == [None]


class _Measurement:
    median_seconds = 2e-3
    samples_seconds = (2e-3, 3e-3)


class _FakeAdapter:
    name = "fake"

    def __init__(self):
        self.benchmarks = 0

    def operations(self, model, inputs):
        return [Operation("fc", "linear", ((8, 8), (8, 8)), (8, 8))]

    def benchmark(self, runner, *inputs, warmup, repeats):
        self.benchmarks += 1
        return _Measurement()


class _TracingAdapter(_FakeAdapter):
    def trace_kernels(self, runner, inputs):
        from types import SimpleNamespace

        return [
            SimpleNamespace(bytes=64, python_dispatch=True, heavy=False),
            SimpleNamespace(bytes=1024, python_dispatch=False, heavy=True),
        ]

    def replay(self, operations, device):
        return [1e-3 for _ in operations]


class _CountingAdapter(_FakeAdapter):
    def count_kernels(self, runner, inputs):
        return 3


def test_run_validation_suite_with_each_adapter_capability():
    from neural_cost import HardwareCalibration
    from neural_cost.validation import Workload, run_validation_suite

    cal = HardwareCalibration(1e11, 1e10, dispatch_seconds=1e-6, call_overhead_seconds=1e-5)
    workloads = [Workload("w", model=None, inputs=())]

    tracing = _TracingAdapter()
    report = run_validation_suite(
        tracing, workloads, HW, calibration=cal, warmup_seconds=1e-3, repeats=2
    )
    assert report.title == "fake" and report.calibration_source == cal.source
    assert report.cases[0].replay_seconds is not None
    assert tracing.benchmarks == 2  # one warm-up run, then the measurement

    counting = run_validation_suite(_CountingAdapter(), workloads, HW, title="t")
    assert counting.cases[0].metadata["min_seconds"] == 2e-3

    plain = run_validation_suite(_FakeAdapter(), [Workload("w", None, (), kernels=1)], HW)
    assert plain.cases[0].zero_shot_seconds is None
