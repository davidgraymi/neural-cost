"""Validation: are neural-cost's bounds valid and its predictions accurate here?

Times the workloads in ``benchmarks/validate.py`` through the shared
:func:`~benchmarks.harness.measure`, then scores the group with
:func:`neural_cost.validate_predictor`.  Each row's ``extra`` holds its
per-operation lower bound, tightness and the zero-shot, op-replay and
leave-one-out predictions; the group summary holds the error rates.

Variants are fixed by the workloads: PyTorch runs ``eager``, JAX (``jax.jit``)
and TensorFlow (``tf.function`` graphs) run ``compiled``.  TensorFlow has no
calibration microbenchmarks, so its section has no zero-shot or replay
predictions.

Every case is timed before the calibration and kernel tracing run, and on
jax-mps from the smallest estimated footprint to the largest, because its
peak-memory counter is a process-wide high-water mark (issue #142).
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Any

from benchmarks.harness import (
    OK,
    VIOLATION_TOLERANCE,
    Case,
    Result,
    Summary,
    error_result,
    measure,
)
from benchmarks.suites import Context, by_expected_memory, note_missing_peak

SUITE = "validation"
VARIANT = {"torch": "eager", "jax": "compiled", "tensorflow": "compiled"}


def plan(ctx: Context) -> list[Case]:
    from benchmarks.validate import validation_grid

    return [
        Case(
            SUITE,
            ctx.framework,
            ctx.device,
            workload,
            VARIANT[ctx.framework],
            batch,
            {"scale": None},
        )
        for workload, batch in validation_grid(ctx.framework, ctx.config.quick)
    ]


def _setup(ctx: Context) -> tuple[Any, Callable[[], Any], list]:
    """(adapter, calibrate, workloads) for this framework and device.

    ``calibrate()`` returns the calibration, or None where the framework has
    none.  It runs after every case is timed: its microbenchmarks would
    otherwise set a high-water mark no case can raise on a device whose peak
    counter cannot be reset (jax-mps).
    """
    from benchmarks import validate
    from neural_cost.adapters import JaxAdapter, TensorFlowAdapter, TorchAdapter

    quick = ctx.config.quick
    if ctx.framework == "torch":
        torch_adapter = TorchAdapter()
        device = str(ctx.torch_device)
        return (
            torch_adapter,
            lambda: torch_adapter.calibrate(device),
            validate.torch_workloads(device, quick),
        )
    if ctx.framework == "jax":
        jax_adapter = JaxAdapter(trace_device_time=ctx.platform != "mps")
        jax_device = ctx.jax_device
        return (
            jax_adapter,
            lambda: jax_adapter.calibrate(device=jax_device),
            validate.jax_workloads(quick, jax_device),
        )
    return TensorFlowAdapter(), lambda: None, validate.tf_workloads(quick, ctx.tf_device)


def _ms(seconds: float | None) -> float | None:
    return None if seconds is None else seconds * 1e3


def _planned(ctx: Context, adapter: Any, cases: list[Case], by_name: dict) -> list[tuple]:
    """(case, workload, operations or the error tracing them) in the order to time them.

    Where the peak counter is process-wide (jax-mps), from the smallest
    estimated footprint to the largest, so each case raises it (issue #142).
    """
    from neural_cost import estimate_memory

    planned: list[tuple] = []
    for case in cases:
        workload = by_name[f"{case.workload} b={case.batch}"]
        try:
            operations: Any = adapter.operations(workload.model, workload.inputs)
        except Exception as exc:  # noqa: BLE001 - reported when the case runs
            operations = exc
        planned.append((case, workload, operations))
    if not ctx.peak_is_process_wide:
        return planned

    def footprint(item: tuple) -> int | None:
        operations = item[2]
        if isinstance(operations, Exception):
            return None
        return estimate_memory(operations).inference_minimum_bytes

    return by_expected_memory(planned, footprint)


def run(ctx: Context, cases: list[Case]) -> Iterator[Result | Summary]:
    from neural_cost import ValidationCase, estimate_operations
    from neural_cost.validation import validate_predictor

    config = ctx.config
    adapter, calibrate, workloads = _setup(ctx)
    by_name = {w.name: w for w in workloads}
    timed: list[tuple[Case, Result, Any, Any]] = []
    failed: list[Result] = []
    for case, workload, operations in _planned(ctx, adapter, cases, by_name):
        try:
            if isinstance(operations, Exception):
                raise operations
            result = measure(
                case,
                config,
                ctx.hardware,
                adapter,
                workload.runner or workload.model,
                workload.inputs,
                cost=estimate_operations(operations),
                operations=operations,
                extra={"family": workload.metadata.get("family")},
            )
        except Exception as exc:  # noqa: BLE001
            failed.append(error_result(case, config, exc))
            continue
        note_missing_peak(ctx, result)
        if ctx.hardware is None:
            failed.append(result)  # timed, but there is no spec to validate against
            continue
        timed.append((case, result, workload, operations))

    calibration = calibrate() if timed else None
    measured: list[tuple[Result, Any]] = []
    for case, result, workload, operations in timed:
        runner = workload.runner or workload.model
        try:
            kernels, extra_kernels = workload.kernels, None
            if kernels is None and hasattr(adapter, "trace_kernels"):
                traced = adapter.trace_kernels(runner, workload.inputs)
                kernels = len(traced)
                extra_kernels = [(r.bytes, r.python_dispatch) for r in traced if not r.heavy]
            elif kernels is None and hasattr(adapter, "count_kernels"):
                kernels = adapter.count_kernels(runner, workload.inputs)
            isolated = None
            if calibration is not None and hasattr(adapter, "replay"):
                isolated = adapter.replay(operations, workload.metadata.get("device"))
            validation_case = ValidationCase.from_operations(
                workload.name,
                operations,
                result.latency_median_ms / 1e3,
                ctx.hardware,
                kernels=kernels,
                fused=workload.fused,
                metadata={**workload.metadata, "min_seconds": result.latency_min_ms / 1e3},
                calibration=calibration,
                isolated_seconds=isolated,
                extra_kernels=extra_kernels,
            )
            measured.append((result, validation_case))
        except Exception as exc:  # noqa: BLE001
            failed.append(error_result(case, config, exc))

    yield from failed
    if len(measured) < 2:
        yield from (result for result, _ in measured)
        return

    report = validate_predictor(
        [vc for _, vc in measured],
        title=f"{ctx.framework} {ctx.device}",
        hardware=ctx.hardware.name,
        calibration_source=calibration.source if calibration is not None else None,
    )
    for (result, _), scored in zip(measured, report.cases, strict=True):
        per_op_bound = scored.lower_bound_seconds
        result.extra |= {
            "per_op_bound_ms": _ms(per_op_bound),
            "tightness": scored.tightness,
            "loo_predicted_ms": _ms(scored.predicted_seconds),
            "loo_error": scored.relative_error,
            "zero_shot_ms": _ms(scored.zero_shot_seconds),
            "zero_shot_error": scored.zero_shot_error,
            "replay_ms": _ms(scored.replay_seconds),
            "replay_error": scored.replay_error,
        }
        if result.status == OK and scored.measured_seconds < per_op_bound * (
            1 - VIOLATION_TOLERANCE
        ):
            result.bound_violation = True
        yield result

    metrics = {
        key: getattr(report, key)
        for key in (
            "bound_violations",
            "tightness_median",
            "tightness_min",
            "tightness_max",
            "bound_rank_correlation",
            "zero_shot_mape",
            "zero_shot_median_ape",
            "zero_shot_rank_correlation",
            "replay_mape",
            "replay_median_ape",
            "replay_rank_correlation",
            "loo_mape",
            "loo_median_ape",
            "loo_bias",
            "loo_within_25pct",
            "loo_rank_correlation",
            "roofline_only_mape",
            "calibration_source",
        )
    }
    if calibration is not None:
        metrics["calibration"] = {
            "achievable_gflops": calibration.achievable_flops / 1e9,
            "achievable_gbps": calibration.achievable_bandwidth / 1e9,
            "dispatch_us": calibration.dispatch_seconds * 1e6,
            "call_overhead_us": calibration.call_overhead_seconds * 1e6,
        }
    yield Summary(SUITE, ctx.framework, ctx.device, metrics)
