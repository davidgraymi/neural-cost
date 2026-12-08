"""What-if projections: a workload's roofline bound on other hardware and batch sizes.

``what_if`` answers "which GPU should I rent?" and "what batch size should I
use?" from the published-spec hardware tables and the analytical estimates,
so it needs no GPU and runs nothing.  Every number is a projected lower bound
(``max(FLOPs / peak, bytes / bandwidth)``), not a predicted runtime: real runs
are slower by however far the kernels are from the roofline.

Other batch sizes come from one of two places:

- **Re-tracing**: pass a function that returns the operations for a batch
  size.  This is exact for any model.
- **Rescaling**: pass traced operations (or a report) and the batch they were
  traced at.  ``scale_batch`` multiplies the leading dimension of every
  activation that has the batch as its leading dimension and leaves weights
  alone.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from .hardware import HardwareSpec
from .operations import Operation, numel

if TYPE_CHECKING:
    from .analysis import GapAnalysis
    from .coverage import Coverage

#: Bytes per element -> the precision whose peak FLOP/s applies.
_PRECISION_BY_BYTES = {4: "fp32", 2: "fp16", 1: "int8"}
#: Operation kinds whose inputs after the first are weights (and a bias).
_WEIGHT_KINDS = frozenset({"linear", "conv", "conv2d"})
#: Attributes that are a total over the batch, so they scale with it.
_PER_BATCH_ATTRS = ("flops", "index_bytes")


def _is_parameter(operation: Operation, index: int, shape: tuple[int, ...]) -> bool:
    """Whether ``operation.inputs[index]`` is a weight, which batch size doesn't change."""
    if operation.kind in _WEIGHT_KINDS and index >= 1:
        return True
    if operation.kind == "matmul" and index == 1 and "flops" not in operation.attrs:
        return True  # the cost formula's [K, N] right-hand side
    declared = operation.attrs.get("parameter_bytes")
    return (
        isinstance(declared, (int, float))
        and declared > 0
        and numel(shape) * operation.dtype_bytes == declared
    )


def _scale_operation(operation: Operation, from_batch: int, to_batch: int) -> Operation:
    scaled = False

    def scale(shape: tuple[int, ...]) -> tuple[int, ...]:
        nonlocal scaled
        if not shape or shape[0] != from_batch:
            return shape
        scaled = True
        return (to_batch, *shape[1:])

    inputs = tuple(
        shape if _is_parameter(operation, index, shape) else scale(shape)
        for index, shape in enumerate(operation.inputs)
    )
    output = scale(operation.output)
    if not scaled:
        return operation
    attrs = dict(operation.attrs)
    for name in _PER_BATCH_ATTRS:
        value = attrs.get(name)
        if isinstance(value, int):
            attrs[name] = round(value * to_batch / from_batch)
        elif isinstance(value, float):
            attrs[name] = value * to_batch / from_batch
    return Operation(operation.name, operation.kind, inputs, output, operation.dtype_bytes, attrs)


def scale_batch(
    operations: Iterable[Operation], from_batch: int, to_batch: int
) -> tuple[Operation, ...]:
    """Rescale operations traced at one batch size to another, without re-tracing.

    Every input and output whose leading dimension equals ``from_batch``
    gets ``to_batch`` instead, and attributes that total over the batch
    (``flops``, ``index_bytes``) scale in proportion. Weights keep their
    shape: the second and later inputs of linear and convolution operations,
    the ``[K, N]`` side of a matmul, and any input whose size equals the
    operation's ``parameter_bytes``.

    The batch must be the leading dimension. Sequence-first layouts, inputs
    flattened to ``(batch * seq, ...)``, and broadcast tensors whose leading
    dimension happens to equal ``from_batch`` (likely when it is 1) are
    rescaled wrongly; re-trace at each batch size for an exact answer.

    Args:
        operations: Operations traced at ``from_batch``.
        from_batch: The batch size they were traced at.
        to_batch: The batch size to project to.

    Returns:
        The rescaled operations, in order.

    Raises:
        ValueError: If either batch size is not positive.
    """
    if from_batch <= 0 or to_batch <= 0:
        raise ValueError("batch sizes must be positive")
    if from_batch == to_batch:
        return tuple(operations)
    return tuple(_scale_operation(operation, from_batch, to_batch) for operation in operations)


@dataclass(frozen=True, slots=True)
class WorkloadPoint:
    """FLOPs, traffic and memory footprint at one batch size."""

    batch_size: int | None
    flops: float
    total_bytes: float
    memory_bytes: int | None
    memory_conservative_bytes: int | None


def _from_operations(operations: Sequence[Operation], batch_size: int | None) -> WorkloadPoint:
    from .estimate import estimate_operations
    from .memory import estimate_memory

    estimate = estimate_operations(operations)
    memory = estimate_memory(operations)
    return WorkloadPoint(
        batch_size,
        estimate.flops,
        estimate.total_bytes,
        memory.inference_minimum_bytes,
        memory.inference_conservative_bytes,
    )


@dataclass(frozen=True, slots=True)
class WhatIfRow:
    """The projected roofline bound of one workload on one device at one batch size.

    Attributes:
        hardware: The device, with the peak for the workload's precision.
        batch_size: The batch size, or ``None`` when it isn't known.
        flops: FLOPs of one call.
        total_bytes: Compulsory memory traffic of one call, in bytes.
        compute_bound_seconds: ``flops / hardware.peak_flops``.
        bandwidth_bound_seconds: ``total_bytes / hardware.memory_bandwidth``.
        memory_bytes: Lower bound on the memory footprint (parameters plus
            the largest activation), or ``None`` when unknown.
        memory_conservative_bytes: Footprint with every activation held at
            once, or ``None`` when unknown.
    """

    hardware: HardwareSpec
    batch_size: int | None
    flops: float
    total_bytes: float
    compute_bound_seconds: float
    bandwidth_bound_seconds: float
    memory_bytes: int | None = None
    memory_conservative_bytes: int | None = None

    @property
    def bound_seconds(self) -> float:
        """The roofline lower bound: the larger of the compute and bandwidth bounds."""
        return max(self.compute_bound_seconds, self.bandwidth_bound_seconds)

    @property
    def regime(self) -> str:
        """``"compute"`` or ``"memory"``: which bound is larger."""
        return "compute" if self.compute_bound_seconds >= self.bandwidth_bound_seconds else "memory"

    @property
    def arithmetic_intensity(self) -> float:
        """FLOPs per byte of traffic."""
        return self.flops / self.total_bytes if self.total_bytes else math.inf

    @property
    def fits(self) -> bool | None:
        """Whether the footprint fits in device memory.

        ``False`` when even the lower bound exceeds it, ``True`` when the
        conservative footprint fits, and ``None`` when it depends on how
        long activations live or the device memory is unknown.
        """
        capacity = self.hardware.memory_capacity
        if capacity is None or self.memory_bytes is None:
            return None
        if self.memory_bytes > capacity:
            return False
        conservative = self.memory_conservative_bytes
        return True if conservative is not None and conservative <= capacity else None

    @property
    def samples_per_second(self) -> float | None:
        """Throughput bound, ``batch_size / bound_seconds``, when the batch size is known."""
        if self.batch_size is None or self.bound_seconds <= 0:
            return None
        return self.batch_size / self.bound_seconds

    def to_dict(self) -> dict[str, Any]:
        """Return the row, with its derived values, as a JSON-ready dict."""
        from ._serialize import to_jsonable

        return to_jsonable(
            {
                "hardware": self.hardware.name,
                "peak_flops": self.hardware.peak_flops,
                "memory_bandwidth": self.hardware.memory_bandwidth,
                "memory_capacity": self.hardware.memory_capacity,
                "ridge_point": self.hardware.ridge_point,
                "batch_size": self.batch_size,
                "flops": self.flops,
                "total_bytes": self.total_bytes,
                "arithmetic_intensity": self.arithmetic_intensity,
                "compute_bound_seconds": self.compute_bound_seconds,
                "bandwidth_bound_seconds": self.bandwidth_bound_seconds,
                "bound_seconds": self.bound_seconds,
                "regime": self.regime,
                "memory_bytes": self.memory_bytes,
                "memory_conservative_bytes": self.memory_conservative_bytes,
                "fits": self.fits,
                "samples_per_second": self.samples_per_second,
            }
        )


@dataclass(frozen=True, slots=True)
class RidgeCrossing:
    """The batch size at which a workload turns compute-bound on one device.

    Attributes:
        hardware: The device name.
        ridge_point: The device's ridge point in FLOP/byte.
        batch_size: The smallest batch whose arithmetic intensity reaches the
            ridge point (1 if it already does at batch 1), or ``None`` if it
            never does.
        limit_intensity: The intensity the workload approaches as the batch
            grows (FLOPs and traffic per extra sample), or ``None`` if the
            traffic doesn't grow with the batch.
    """

    hardware: str
    ridge_point: float
    batch_size: int | None
    limit_intensity: float | None


def _ridge_crossing(
    hardware: HardwareSpec, low: WorkloadPoint, high: WorkloadPoint
) -> RidgeCrossing:
    """Fit FLOPs and bytes as linear in the batch through two points and solve for the ridge."""
    assert low.batch_size is not None and high.batch_size is not None
    span = high.batch_size - low.batch_size
    flops_slope = (high.flops - low.flops) / span
    bytes_slope = (high.total_bytes - low.total_bytes) / span
    flops_at_0 = low.flops - flops_slope * low.batch_size
    bytes_at_0 = low.total_bytes - bytes_slope * low.batch_size
    ridge = hardware.ridge_point
    limit = flops_slope / bytes_slope if bytes_slope > 0 else None

    def flops(batch: float) -> float:
        return flops_at_0 + flops_slope * batch

    def traffic(batch: float) -> float:
        return bytes_at_0 + bytes_slope * batch

    if flops(1) >= ridge * traffic(1):
        return RidgeCrossing(hardware.name, ridge, 1, limit)
    denominator = flops_slope - ridge * bytes_slope
    if denominator <= 0:
        return RidgeCrossing(hardware.name, ridge, None, limit)
    batch = math.ceil((ridge * bytes_at_0 - flops_at_0) / denominator - 1e-9)
    return RidgeCrossing(hardware.name, ridge, max(1, batch), limit)


@dataclass(frozen=True, slots=True)
class WhatIfReport:
    """Projected roofline bounds across devices and batch sizes (from ``what_if``).

    Attributes:
        rows: One row per device and batch size, devices in the order given.
        crossings: For each device, the batch size where the workload turns
            compute-bound. Empty when only one batch size could be evaluated.
        precision: The precision whose peak FLOP/s the named devices use.
        method: How other batch sizes were obtained: ``"as traced"``,
            ``"rescaled"``, ``"re-traced"`` or ``"architecture"``.
        base_batch_size: The batch size the operations were traced at.
        coverage: The tracing adapter's coverage, when known.
        measured_efficiency: The roofline efficiency of the measured run the
            workload came from, when it came from a report.
        measured_hardware: The device that measured run was scored against.
        notes: Caveats to print with the table.
    """

    rows: tuple[WhatIfRow, ...]
    crossings: tuple[RidgeCrossing, ...] = ()
    precision: str = "fp32"
    method: str = "as traced"
    base_batch_size: int | None = None
    coverage: Coverage | None = None
    measured_efficiency: float | None = None
    measured_hardware: str | None = None
    notes: tuple[str, ...] = ()

    def row(self, hardware: str, batch_size: int | None = None) -> WhatIfRow:
        """The row for a device (and batch size, if the report has several).

        Args:
            hardware: The device name, as in ``row.hardware.name``.
            batch_size: The batch size; the first row for the device if omitted.

        Returns:
            The row.

        Raises:
            KeyError: If there is no such row.
        """
        for candidate in self.rows:
            if candidate.hardware.name == hardware and (
                batch_size is None or candidate.batch_size == batch_size
            ):
                return candidate
        raise KeyError(f"no row for {hardware!r} at batch {batch_size}")

    def to_dict(self) -> dict[str, Any]:
        """Return the projection as a JSON-ready dict."""
        from ._serialize import to_jsonable

        return {
            "kind": "projected roofline bound, not a predicted runtime",
            "precision": self.precision,
            "method": self.method,
            "base_batch_size": self.base_batch_size,
            "coverage": to_jsonable(self.coverage),
            "coverage_fraction": self.coverage.fraction if self.coverage else None,
            "measured_efficiency": self.measured_efficiency,
            "measured_hardware": self.measured_hardware,
            "rows": [row.to_dict() for row in self.rows],
            "ridge_crossings": to_jsonable(self.crossings),
            "notes": list(self.notes),
        }

    def __str__(self) -> str:
        """The ``render()`` table, so ``print(report)`` shows it."""
        return self.render()

    def render(self) -> str:
        """Return the projection as a terminal-friendly table."""
        lines = ["What-if projection: roofline lower bounds, not predicted runtimes"]
        lines.append(f"  workload: {self._workload_note()}; peaks at {self.precision.upper()}")
        if self.coverage is not None:
            lines.append(f"  {self.coverage.summary()}")
            warning = self.coverage.warning()
            if warning is not None:
                lines.append(f"  WARNING: {warning}")
        header = (
            f"{'device':<16} {'batch':>6} {'bound':>11} {'regime':>7} {'FLOP/B':>8} "
            f"{'ridge':>7} {'memory':>10} {'fits':>5} {'samples/s':>10}"
        )
        lines.append(f"  {header}")
        for row in self.rows:
            fits = {True: "yes", False: "no", None: "?"}[row.fits]
            if row.hardware.memory_capacity is None or row.memory_bytes is None:
                fits = "-"
            lines.append(
                f"  {row.hardware.name[:16]:<16} {_or_dash(row.batch_size):>6} "
                f"{_seconds(row.bound_seconds):>11} {row.regime:>7} "
                f"{row.arithmetic_intensity:>8.1f} {row.hardware.ridge_point:>7.1f} "
                f"{_or_dash(row.memory_bytes, _bytes):>10} {fits:>5} "
                f"{_or_dash(row.samples_per_second, _count):>10}"
            )
        if self.crossings:
            lines.append("  batch size where it turns compute-bound:")
            for crossing in self.crossings:
                lines.append(f"    {crossing.hardware}: {_crossing_text(crossing)}")
        if self.measured_efficiency is not None:
            on = f" on {self.measured_hardware}" if self.measured_hardware else ""
            lines.append(
                f"  note: the measured run reached {self.measured_efficiency:.1%} of its "
                f"bound{on}; expect a similar fraction elsewhere, not the bound itself."
            )
        lines.extend(f"  note: {note}" for note in self.notes)
        return "\n".join(lines)

    def _workload_note(self) -> str:
        base = self.base_batch_size
        at = f" at batch {base}" if base is not None else ""
        if self.method == "rescaled":
            return f"traced{at}, rescaled to each batch size (weights held fixed)"
        if self.method == "re-traced":
            return "re-traced at each batch size"
        if self.method == "architecture":
            return "analytical architecture model at each batch size"
        return f"as traced{at}"


def _or_dash(value: Any, formatter: Callable[[Any], str] = str) -> str:
    return "-" if value is None else formatter(value)


def _seconds(value: float) -> str:
    if value >= 1:
        return f"{value:.3f} s"
    if value >= 1e-3:
        return f"{value * 1e3:.3f} ms"
    return f"{value * 1e6:.2f} us"


def _bytes(value: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if abs(value) < 1024:
            return f"{value:.0f} {unit}" if unit == "B" else f"{value:.1f} {unit}"
        value /= 1024
    return f"{value:.1f} TB"


def _count(value: float) -> str:
    for unit in ("", "k", "M", "G"):
        if abs(value) < 1000:
            return f"{value:.3g}{unit}"
        value /= 1000
    return f"{value:.3g}T"


def _crossing_text(crossing: RidgeCrossing) -> str:
    ridge = f"ridge {crossing.ridge_point:.1f} FLOP/byte"
    if crossing.batch_size == 1:
        return f"already at batch 1 ({ridge})"
    if crossing.batch_size is not None:
        return f"batch {crossing.batch_size} ({ridge})"
    if crossing.limit_intensity is None:
        return f"never ({ridge})"
    return (
        f"never; intensity levels off at {crossing.limit_intensity:.1f} FLOP/byte, "
        f"below the {ridge}"
    )


def _precision_of(operations: Sequence[Operation]) -> str:
    """The precision of the operation with the most FLOPs."""
    from .estimate import estimate_operation

    if not operations:
        return "fp32"
    heaviest = max(operations, key=lambda operation: estimate_operation(operation).flops)
    return _PRECISION_BY_BYTES.get(heaviest.dtype_bytes, "fp32")


def resolve_hardware_list(
    hardware: str | HardwareSpec | Sequence[str | HardwareSpec], precision: str
) -> tuple[HardwareSpec, ...]:
    """Turn device names (``"A100"``) and specs into specs, names at ``precision``."""
    from .hardware_detect import get_hardware_preset

    items = [hardware] if isinstance(hardware, (str, HardwareSpec)) else list(hardware)
    if not items:
        raise ValueError("pass at least one device")
    return tuple(
        item if isinstance(item, HardwareSpec) else get_hardware_preset(item, precision)
        for item in items
    )


def _batch_list(batch_size: int | Sequence[int] | None) -> list[int] | None:
    if batch_size is None:
        return None
    sizes = [batch_size] if isinstance(batch_size, int) else list(batch_size)
    if not sizes or any(not isinstance(size, int) or size <= 0 for size in sizes):
        raise ValueError("batch sizes must be positive integers")
    return sizes


def project(
    evaluate: Callable[[int | None], WorkloadPoint],
    hardware: Sequence[HardwareSpec],
    batch_sizes: Sequence[int | None],
    *,
    crossing_batches: tuple[int, int] | None,
    **report_fields: Any,
) -> WhatIfReport:
    """Evaluate the workload at each batch size and score it on each device.

    ``evaluate`` maps a batch size (``None`` for "as traced") to the
    workload; ``crossing_batches`` are the two batch sizes the ridge-crossing
    fit uses, or ``None`` to skip it.
    """
    cache: dict[int | None, WorkloadPoint] = {}

    def at(batch: int | None) -> WorkloadPoint:
        if batch not in cache:
            cache[batch] = evaluate(batch)
        return cache[batch]

    rows = tuple(
        WhatIfRow(
            spec,
            at(batch).batch_size,
            at(batch).flops,
            at(batch).total_bytes,
            at(batch).flops / spec.peak_flops,
            at(batch).total_bytes / spec.memory_bandwidth,
            at(batch).memory_bytes,
            at(batch).memory_conservative_bytes,
        )
        for spec in hardware
        for batch in batch_sizes
    )
    crossings: tuple[RidgeCrossing, ...] = ()
    if crossing_batches is not None:
        low, high = (at(batch) for batch in crossing_batches)
        crossings = tuple(_ridge_crossing(spec, low, high) for spec in hardware)
    return WhatIfReport(rows, crossings, **report_fields)


def crossing_pair(batch_sizes: Sequence[int]) -> tuple[int, int]:
    """Two batch sizes to fit the ridge crossing through: the extremes, or ``b`` and ``2b``."""
    low, high = min(batch_sizes), max(batch_sizes)
    return (low, high) if high > low else (low, 2 * low)


def what_if(
    workload: GapAnalysis | Iterable[Operation] | Callable[[int], Iterable[Operation]],
    hardware: str | HardwareSpec | Sequence[str | HardwareSpec] | None = None,
    batch_size: int | Sequence[int] | None = None,
    *,
    current_batch_size: int | None = None,
    precision: str | None = None,
) -> WhatIfReport:
    """Project a workload's roofline bound onto other devices and batch sizes.

    Nothing runs on any device: the bound is FLOPs over the device's peak and
    traffic over its bandwidth, whichever is larger, from the published
    hardware tables. It is a lower bound on runtime, not a prediction.

    Args:
        workload: A ``GapAnalysis`` (from ``profile``), traced operations, or
            a function that returns the operations for a batch size (for
            example ``lambda b: adapter.operations(model, (torch.randn(b, 512),))``),
            which is re-traced at each batch size instead of rescaled.
        hardware: Device names such as ``"A100"`` or ``"M3 Max"`` (see
            ``hardware_preset_names``) or ``HardwareSpec`` objects. Default:
            the report's own hardware.
        batch_size: Batch sizes to project to. Default: the batch as traced.
        current_batch_size: The batch the operations were traced at, needed
            to rescale them. Default: the leading dimension of the report's
            first input.
        precision: The precision whose peak FLOP/s to use for named devices
            (``"fp32"``, ``"tf32"``, ``"fp16"``, ``"bf16"``, ``"int8"``...).
            Default: from the element size of the operation with the most
            FLOPs (4 bytes is FP32, 2 is FP16, 1 is INT8).

    Returns:
        A ``WhatIfReport`` with one row per device and batch size and, when
        batch sizes are known, the batch where the workload turns
        compute-bound on each device. ``print(report)`` shows the table.

    Raises:
        ValueError: If the report has no operations, no hardware is given,
            or a batch size is requested without a known current batch size.
    """
    from .analysis import GapAnalysis

    sizes = _batch_list(batch_size)
    fields: dict[str, Any] = {}

    if callable(workload) and not isinstance(workload, (GapAnalysis, list, tuple)):
        if sizes is None:
            raise ValueError("pass batch_size= to re-trace the workload")
        trace = workload
        traced: dict[int, tuple[Operation, ...]] = {}

        def operations_at(batch: int) -> tuple[Operation, ...]:
            if batch not in traced:
                traced[batch] = tuple(trace(batch))
            return traced[batch]

        chosen = precision or _precision_of(operations_at(sizes[0]))
        if hardware is None:
            raise ValueError("pass hardware=, for example hardware=['A100', 'H100']")
        specs = resolve_hardware_list(hardware, chosen)
        return project(
            lambda batch: _from_operations(operations_at(batch or sizes[0]), batch),
            specs,
            sizes,
            crossing_batches=crossing_pair(sizes),
            precision=chosen,
            method="re-traced",
        )

    if isinstance(workload, GapAnalysis):
        report = workload
        operations = report.operations
        if not operations:
            raise ValueError(
                "the report has no operations to project; make it with neural_cost.profile "
                "or analyze_gap(..., operations=ops)"
            )
        if current_batch_size is None and report.input_shapes and report.input_shapes[0]:
            current_batch_size = report.input_shapes[0][0]
        if hardware is None:
            hardware = report.hardware
        fields.update(
            coverage=report.coverage,
            measured_efficiency=report.efficiency,
            measured_hardware=report.hardware.name if report.hardware else None,
        )
    else:
        operations = tuple(workload)
        if not operations:
            raise ValueError("no operations to project")

    if hardware is None:
        raise ValueError("pass hardware=, for example hardware=['A100', 'H100']")
    chosen = precision or _precision_of(operations)
    specs = resolve_hardware_list(hardware, chosen)
    base = current_batch_size
    if sizes is not None and base is None:
        raise ValueError(
            "the batch size the operations were traced at is unknown; pass current_batch_size="
        )
    notes: list[str] = []
    if sizes is not None and sizes != [base]:
        fields["method"] = "rescaled"
        if base == 1:
            notes.append(
                "rescaled from batch 1, where batch and broadcast dimensions look alike; "
                "re-trace at each batch size (pass a function) for an exact answer."
            )

    def evaluate(batch: int | None) -> WorkloadPoint:
        if batch is None or batch == base:
            return _from_operations(operations, base)
        assert base is not None
        return _from_operations(scale_batch(operations, base, batch), batch)

    crossing = crossing_pair(sizes or [base]) if base is not None else None
    return project(
        evaluate,
        specs,
        sizes or [None],
        crossing_batches=crossing,
        precision=chosen,
        base_batch_size=base,
        notes=tuple(notes),
        **fields,
    )
