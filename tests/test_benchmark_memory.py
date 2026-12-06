import json
import sys
import unittest
from pathlib import Path
from typing import Any

# Ensure repo root is importable
sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest

from neural_cost import (
    Measurement,
    analyze_memory_gap,
    profile_model,
)
from neural_cost.adapters import TorchAdapter


class BenchmarkMemoryTelemetryTests(unittest.TestCase):
    def test_result_schema_includes_memory_telemetry(self) -> None:
        from benchmarks.harness import FIELDS, Case, Result, RunConfig, result_from_measurement

        self.assertIn("peak_allocated_bytes", FIELDS)
        self.assertIn("peak_reserved_bytes", FIELDS)
        self.assertIn("param_bytes", FIELDS)
        case = Case("models", "torch", "cpu", "FF DNN", "eager", 8)
        meas = Measurement(
            5e-4, (5e-4, 5.1e-4), peak_memory_bytes=60_000, reserved_memory_bytes=80_000
        )
        row = result_from_measurement(case, RunConfig(), meas, None, param_bytes=50_000).to_dict()
        self.assertEqual(row["peak_allocated_bytes"], 60_000)
        self.assertEqual(row["peak_reserved_bytes"], 80_000)
        self.assertEqual(json.loads(json.dumps(row))["param_bytes"], 50_000)
        self.assertIsInstance(Result.from_dict(row), Result)

    def test_torch_block_collects_memory_telemetry(self) -> None:
        pytest.importorskip("torch")
        import torch

        model = torch.nn.Sequential(
            torch.nn.Linear(64, 128),
            torch.nn.ReLU(),
            torch.nn.Linear(128, 10),
        ).eval()
        x = torch.randn(8, 64)

        # The benchmark scripts time through the adapter, like users do.
        meas = TorchAdapter().benchmark(model, x, warmup=2, repeats=5)
        self.assertIsInstance(meas, Measurement)
        self.assertEqual(len(meas.samples_seconds), 5)
        self.assertIsNotNone(meas.sync_overhead_seconds)
        self.assertIsNotNone(meas.peak_memory_bytes)
        self.assertGreater(meas.peak_memory_bytes, 0)
        if meas.reserved_memory_bytes is not None:
            self.assertGreaterEqual(meas.reserved_memory_bytes, meas.peak_memory_bytes)

    def test_torch_adapter_trace_collects_allocator_telemetry(self) -> None:
        pytest.importorskip("torch")
        import torch

        adapter = TorchAdapter()
        model = torch.nn.Linear(128, 64).eval()
        x = torch.randn(16, 128)

        meas = adapter.trace(model, x, warmup=2, repeats=3)
        self.assertIsInstance(meas, Measurement)
        self.assertEqual(len(meas.samples_seconds), 3)
        self.assertIsNotNone(meas.peak_memory_bytes)
        self.assertGreater(meas.peak_memory_bytes, 0)

    def test_torch_trace_time_counts_nested_ops_once(self) -> None:
        pytest.importorskip("torch")
        import torch

        adapter = TorchAdapter()
        model = torch.nn.Sequential(*[torch.nn.Linear(256, 256) for _ in range(4)]).eval()
        x = torch.randn(64, 256)

        with torch.no_grad():
            meas = adapter.trace(model, x, warmup=2, repeats=5)
        self.assertIsNotNone(meas.trace_device_time_seconds)
        self.assertGreater(meas.trace_device_time_seconds, 0)
        # Profiled op time sits inside the timed loop, so it cannot exceed the
        # wall clock. Summing inclusive times over nested ops roughly doubled it.
        self.assertLessEqual(meas.trace_device_time_seconds, sum(meas.samples_seconds))

    def test_memory_gap_correlation_with_profile(self) -> None:
        pytest.importorskip("torch")
        import torch

        adapter = TorchAdapter()
        model = torch.nn.Sequential(
            torch.nn.Linear(32, 64),
            torch.nn.ReLU(),
            torch.nn.Linear(64, 10),
        ).eval()
        x = torch.randn(4, 32)

        prof = profile_model(model, (x,), adapter)
        mem = prof.memory
        self.assertGreater(mem.parameter_bytes, 0)
        self.assertGreater(mem.inference_minimum_bytes, 0)

        meas = adapter.benchmark(model, x, warmup=1, repeats=2)
        mem_gap = analyze_memory_gap(mem, meas)
        self.assertEqual(mem_gap.observed_peak_bytes, meas.peak_memory_bytes)
        self.assertEqual(mem_gap.observed_reserved_bytes, meas.reserved_memory_bytes)
        self.assertIsNotNone(mem_gap.overhead_ratio)
        self.assertGreater(len(mem_gap.findings), 0)


def test_torch_cpu_peak_is_high_water_not_sum_of_allocations() -> None:
    torch = pytest.importorskip("torch")

    def churn(x):
        for _ in range(5):
            block = torch.empty(2_500_000)  # 10 MB, freed before the next one
            del block
        return x

    meas = TorchAdapter().trace(churn, torch.ones(1), warmup=1, repeats=3)
    # Only one 10 MB block is ever live; summing allocations reported 150 MB.
    assert meas.peak_memory_bytes is not None
    assert 10_000_000 <= meas.peak_memory_bytes < 11_000_000


def test_torch_benchmark_times_without_profiler_and_keeps_trace_stats(monkeypatch) -> None:
    torch = pytest.importorskip("torch")
    profiling = []
    real_profile = torch.profiler.profile

    class Spy(real_profile):
        def __enter__(self):
            profiling.append(True)
            return super().__enter__()

        def __exit__(self, *exc):
            profiling.pop()
            return super().__exit__(*exc)

    monkeypatch.setattr(torch.profiler, "profile", Spy)
    states = []
    model = torch.nn.Linear(64, 64).eval()
    x = torch.randn(4, 64)

    def run(inp):
        states.append(bool(profiling))
        return model(inp)

    meas = TorchAdapter().benchmark(run, x, warmup=1, repeats=4, min_sample_seconds=None)
    # Warmup, overhead probes and 4 timed calls run unprofiled; only the last
    # 4 calls (the separate trace pass) run under the profiler.
    assert states[-4:] == [True] * 4
    assert not any(states[:-4]) and len(states) > 8
    assert meas.trace_event_count and meas.trace_event_count > 0
    assert meas.peak_memory_bytes is not None
    plain = TorchAdapter(use_profiler=False).benchmark(run, x, warmup=0, repeats=2)
    assert plain.trace_event_count is None


def test_torch_mps_reports_gpu_time_and_high_water_peak() -> None:
    torch = pytest.importorskip("torch")
    if not torch.backends.mps.is_available():
        pytest.skip("MPS not available")
    x = torch.randn(1024, 1024, device="mps")
    meas = TorchAdapter(use_profiler=False).benchmark(
        lambda a: (a @ a).relu() @ a, x, warmup=2, repeats=5
    )
    # The input and the intermediate product are live together: at least 8 MiB.
    assert meas.peak_memory_bytes is not None and meas.peak_memory_bytes >= 2 * x.nbytes
    assert meas.allocated_memory_bytes is not None
    assert meas.reserved_memory_bytes is not None
    assert meas.reserved_memory_bytes >= meas.peak_memory_bytes
    assert 0 < meas.trace_device_time_seconds <= sum(meas.samples_seconds)


def test_mps_high_water_samples_the_allocator_after_every_op() -> None:
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace

    from neural_cost.adapters._torch_timing import _mps_high_water

    readings = iter([100, 700, 300, 200])  # baseline, then one per op
    fake = SimpleNamespace(mps=SimpleNamespace(current_allocated_memory=lambda: next(readings)))
    x = torch.ones(4)
    # Three ATen ops: mul, add, sum.
    assert _mps_high_water(fake, lambda a: (a * 2 + 1).sum(), (x,), {}, lambda: None) == 700


def test_mps_high_water_is_unknown_when_the_call_fails() -> None:
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace

    from neural_cost.adapters._torch_timing import _mps_high_water

    fake = SimpleNamespace(mps=SimpleNamespace(current_allocated_memory=lambda: 1))

    def broken(a):
        raise RuntimeError("unsupported under the mode")

    assert _mps_high_water(fake, broken, (torch.ones(1),), {}, lambda: None) is None


def test_measurement_spread_and_noise_warning() -> None:
    steady = Measurement(1.0, (0.99, 1.0, 1.0, 1.01, 1.0))
    assert steady.min_seconds == 0.99
    assert steady.relative_spread is not None and steady.relative_spread < 0.05
    assert steady.noise_warning() is None

    noisy = Measurement(1.0, (0.7, 1.0, 1.4, 0.8, 1.3))
    assert noisy.relative_spread > 0.10
    warning = noisy.noise_warning()
    assert warning is not None and "Noisy timing" in warning

    assert Measurement(1.0, (1.0, 2.0)).relative_spread is None  # too few samples


def test_analyze_gap_reports_noisy_timing() -> None:
    from neural_cost import CostEstimate, HardwareSpec, analyze_gap

    hardware = HardwareSpec("test", peak_flops=1e12, memory_bandwidth=1e11)
    estimate = CostEstimate(flops=10**9, read_bytes=10**6, write_bytes=10**6, operations=1)
    noisy = Measurement(1e-3, (0.7e-3, 1e-3, 1.4e-3, 0.8e-3, 1.3e-3))
    assert any("Noisy timing" in f for f in analyze_gap(estimate, noisy, hardware).findings)
    steady = Measurement(1e-3, (1e-3,) * 5)
    assert not any("Noisy timing" in f for f in analyze_gap(estimate, steady, hardware).findings)


def _call_wait_log(**options):
    from neural_cost.profiler import timed_samples

    log = []

    def call():
        log.append("c")
        return len(log)

    result = timed_samples(call, lambda out: log.append("w"), **options)
    return result, "".join(log)


def test_timed_samples_batches_short_calls_with_one_wait_per_sample() -> None:
    (samples, per_sample, overhead), log = _call_wait_log(
        warmup=2, repeats=3, min_sample_seconds=1e-3
    )
    assert per_sample > 1  # appending to a list takes far less than 1 ms
    assert log.endswith(("c" * per_sample + "w") * 3)
    assert log.startswith("cw" * 2 + "cw" * 5)  # warmup, then single-call probes
    assert len(samples) == 3 and overhead >= 0


def test_timed_samples_default_is_one_call_per_sample() -> None:
    (samples, per_sample, _), log = _call_wait_log(warmup=0, repeats=4)
    assert per_sample == 1 and len(samples) == 4
    assert log.endswith("cw" * 4)


def test_sync_overhead_is_single_call_minus_batched_cost(monkeypatch) -> None:
    from neural_cost import profiler

    # A fake clock, so the test does not depend on how precisely the runner
    # sleeps: each call costs 1 µs, each wait 2 ms (like a GPU round trip).
    now = [0]
    monkeypatch.setattr(profiler, "perf_counter_ns", lambda: now[0])

    def call():
        now[0] += 1_000

    def wait(output):
        now[0] += 2_000_000

    samples, calls, overhead = profiler.timed_samples(call, wait, warmup=1, repeats=3)
    assert overhead == pytest.approx(2e-3)
    assert calls == 1 and samples == [pytest.approx(2.001e-3)] * 3
    batched, calls, _ = profiler.timed_samples(
        call, wait, warmup=0, repeats=2, min_sample_seconds=0.1
    )
    assert calls > 1
    # Batching spreads the 2 ms wait over every call in the sample.
    assert batched[0] == pytest.approx(1e-6 + 2e-3 / calls)


def test_short_sample_warning_and_amortized_overhead() -> None:
    short = Measurement(10e-6, (10e-6,) * 5, sync_overhead_seconds=2e-6)
    assert short.sync_overhead_ratio == pytest.approx(0.2)
    assert "min_sample_seconds" in short.sync_overhead_warning()
    batched = Measurement(10e-6, (10e-6,) * 5, calls_per_sample=100, sync_overhead_seconds=2e-6)
    assert batched.sync_overhead_ratio == pytest.approx(0.002)
    assert batched.sync_overhead_warning() is None
    with pytest.raises(ValueError):
        Measurement(1.0, (1.0,), calls_per_sample=0)


def test_attribution_amortizes_call_overhead_for_batched_samples() -> None:
    from neural_cost import HardwareCalibration, HardwareSpec, Operation, attribute_gap

    ops = [Operation("fc", "linear", ((8, 64), (64, 64)), (8, 64), 4)]
    hardware = HardwareSpec("test", peak_flops=1e12, memory_bandwidth=1e11)
    calibration = HardwareCalibration(1e11, 1e10, dispatch_seconds=0, call_overhead_seconds=5e-6)
    single = attribute_gap(ops, Measurement(20e-6, (20e-6,) * 3), hardware, calibration)
    batched = attribute_gap(
        ops, Measurement(20e-6, (20e-6,) * 3, calls_per_sample=10), hardware, calibration
    )

    def dispatch(result):
        return next(c.seconds for c in result.components if c.name == "dispatch")

    assert dispatch(single) == pytest.approx(5e-6)
    assert dispatch(batched) == pytest.approx(0.5e-6)


def test_torch_mps_device_time_is_gpu_time_not_profiler_host_time() -> None:
    torch = pytest.importorskip("torch")
    if not torch.backends.mps.is_available():
        pytest.skip("MPS not available")
    x = torch.randn(256, 256, device="mps")

    def run(a: Any) -> Any:
        return (a @ a).relu() @ a

    # The profiler sees only host-side dispatch on MPS, so trace() has no device time.
    assert TorchAdapter().trace(run, x, warmup=1, repeats=2).trace_device_time_seconds is None
    # benchmark() keeps the GPU time from the torch.mps.Event pairs of the timed loop.
    meas = TorchAdapter().benchmark(run, x, warmup=1, repeats=3, min_sample_seconds=None)
    assert meas.trace_device_time_seconds is not None
    assert 0 < meas.trace_device_time_seconds <= sum(meas.samples_seconds)


_GLOBAL_MODEL: Any = None


def test_torch_cpu_peak_includes_weights_of_a_closure_around_the_model() -> None:
    torch = pytest.importorskip("torch")
    import functools

    global _GLOBAL_MODEL
    model = torch.nn.Sequential(torch.nn.Linear(512, 512), torch.nn.Linear(512, 8)).eval()
    param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    x = torch.randn(2, 512)
    _GLOBAL_MODEL = model

    def closure(a: Any) -> Any:
        with torch.no_grad():
            return model(a)

    def uses_global(a: Any) -> Any:
        return _GLOBAL_MODEL(a)

    class Runner:
        def __init__(self) -> None:
            self.net = model

        def __call__(self, a: Any) -> Any:
            return self.net(a)

        def run(self, a: Any) -> Any:
            return self.net(a)

    def apply(net: Any, a: Any) -> Any:
        return net(a)

    adapter = TorchAdapter()
    for function in (
        closure,
        uses_global,
        Runner(),
        Runner().run,
        functools.partial(apply, model),
        lambda a: closure(a),
    ):
        peak = adapter.trace(function, x, warmup=1, repeats=2).peak_memory_bytes
        assert peak is not None and peak >= param_bytes, function


def test_torch_live_bytes_counts_optimizer_state_once() -> None:
    torch = pytest.importorskip("torch")
    from neural_cost.adapters._torch_timing import _live_bytes

    model = torch.nn.Linear(64, 64)
    optimizer = torch.optim.AdamW(model.parameters())
    x = torch.randn(4, 64)

    def step(a: Any) -> None:
        optimizer.zero_grad()
        model(a).sum().backward()
        optimizer.step()

    step(x)
    param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    # Parameters, their gradients, two AdamW moments per parameter (plus scalar
    # steps) and the input; parameters reached through both the model and the
    # optimizer count once.
    live = _live_bytes(torch, step, (x,), {})
    assert 4 * param_bytes + x.nbytes <= live < 4 * param_bytes + x.nbytes + 1024
