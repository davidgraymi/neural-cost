"""Roofline gap analysis: compare a cost estimate with a measurement on given hardware."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .coverage import DEFAULT_COVERAGE_THRESHOLD, Coverage
from .estimate import (
    ContinuousBatchIterationEstimate,
    CostEstimate,
    FusedCostEstimate,
    MoECostEstimate,
    PagedAttentionCostEstimate,
    ParallelismCostEstimate,
    SSMCostEstimate,
    estimate_fused_operations,
    estimate_operation,
)
from .hardware import ClusterTopology, HardwareSpec
from .hardware_detect import normalize_device_type
from .memory import MemoryEstimate
from .model import ModelProfile
from .operations import Operation
from .profiler import Measurement

if TYPE_CHECKING:
    from .whatif import WhatIfReport


@dataclass(frozen=True, slots=True)
class LayerGapAnalysis:
    """Roofline attribution and bottleneck breakdown for a single operation/layer."""

    name: str
    kind: str
    flops: int
    read_bytes: int
    write_bytes: int
    total_bytes: int
    arithmetic_intensity: float
    compute_bound_seconds: float
    bandwidth_bound_seconds: float
    lower_bound_seconds: float
    bottleneck: str
    time_share_ratio: float


@dataclass(frozen=True, slots=True)
class GapAnalysis:
    """Measured runtime compared with its roofline lower bound (from ``analyze_gap``).

    ``operations``, ``measurement`` and ``hardware`` are the inputs the
    analysis was computed from, so a report can say which device it was
    scored against and how noisy its timing was. ``input_shapes`` are the
    shapes of the profiled inputs, when ``neural_cost.profile`` made the
    report. ``save`` writes it all as versioned JSON for
    ``neural-cost diff``.
    """

    lower_bound_seconds: float
    compute_bound_seconds: float
    bandwidth_bound_seconds: float
    observed_seconds: float
    efficiency: float
    achieved_flops: float
    achieved_bandwidth: float
    bottleneck: str
    findings: tuple[str, ...]
    cache_bound_seconds: float | None = None
    resident_cache_level: str | None = None
    cache_efficiency: float | None = None
    fused_lower_bound_seconds: float | None = None
    fused_efficiency: float | None = None
    layer_analyses: tuple[LayerGapAnalysis, ...] = ()
    coverage: Coverage | None = None
    coverage_threshold: float = DEFAULT_COVERAGE_THRESHOLD
    operations: tuple[Operation, ...] = ()
    measurement: Measurement | None = None
    hardware: HardwareSpec | None = None
    input_shapes: tuple[tuple[int, ...], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Return the analysis as a JSON-ready dict.

        Non-finite numbers become ``None``, and the measurement, hardware,
        coverage and operations are included when the analysis has them.
        """
        from ._serialize import to_jsonable

        return to_jsonable(self)

    def save(self, path: str | Path) -> Path:
        """Write the analysis to ``path`` as versioned JSON (see ``neural_cost.reports``).

        Args:
            path: The file to write.

        Returns:
            The path written.
        """
        from .reports import save_report

        return save_report(self, path)

    @classmethod
    def load(cls, path: str | Path) -> GapAnalysis:
        """Read an analysis written by ``save``.

        Args:
            path: The saved file.

        Returns:
            The analysis.

        Raises:
            TypeError: If the file holds another kind of report.
        """
        from .reports import load_report

        report = load_report(path)
        if not isinstance(report, cls):
            raise TypeError(
                f"{path} holds a {type(report).__name__}, not a GapAnalysis; "
                "load it with neural_cost.load_report(path)"
            )
        return report

    def _timing_note(self) -> str:
        """`` (median of 30 runs on cpu, spread 3.1%)`` when the measurement says so."""
        samples = getattr(self.measurement, "samples_seconds", None)
        if not samples:
            return ""
        parts = [f"median of {len(samples)} runs"]
        device = getattr(self.measurement, "device", None)
        if device:
            parts[0] += f" on {device}"
        spread = getattr(self.measurement, "relative_spread", None)
        if spread is not None:
            parts.append(f"spread {spread:.1%}")
        return f" ({', '.join(parts)})"

    def save_chrome_trace(self, path: str | Path) -> Path:
        """Write the report as Chrome trace JSON for https://ui.perfetto.dev.

        See ``neural_cost.export.chrome_trace`` for what each track shows.

        Args:
            path: The file to write.

        Returns:
            The path written.
        """
        from .export import save_chrome_trace

        return save_chrome_trace(self, path)

    def log_to_tensorboard(self, writer: Any, step: int = 0, **kwargs: Any) -> None:
        """Write scalars, the report text and the roofline chart to TensorBoard.

        Args:
            writer: A ``SummaryWriter`` (torch or tensorboardX) or a log directory.
            step: The global step to log at.
            **kwargs: ``prefix`` and ``image``, as for ``neural_cost.export.log_to_tensorboard``.
        """
        from .export import log_to_tensorboard

        log_to_tensorboard(self, writer, step, **kwargs)

    def log_to_wandb(self, run: Any = None, step: int | None = None, **kwargs: Any) -> None:
        """Log metrics, tags and the saved report as an artifact to Weights & Biases.

        Args:
            run: The run from ``wandb.init()``; defaults to the active run.
            step: The step to log the metrics at.
            **kwargs: ``prefix`` and ``artifact_name``, as for
                ``neural_cost.export.log_to_wandb``.
        """
        from .export import log_to_wandb

        log_to_wandb(self, run, step, **kwargs)

    def log_to_mlflow(self, step: int | None = None, **kwargs: Any) -> None:
        """Log metrics, tags and the saved report as artifacts to the active MLflow run.

        Args:
            step: The step to log the metrics at.
            **kwargs: ``prefix`` and ``artifact_path``, as for
                ``neural_cost.export.log_to_mlflow``.
        """
        from .export import log_to_mlflow

        log_to_mlflow(self, step, **kwargs)

    def what_if(
        self,
        hardware: str | HardwareSpec | Sequence[str | HardwareSpec] | None = None,
        batch_size: int | Sequence[int] | None = None,
        **kwargs: Any,
    ) -> WhatIfReport:
        """Project this workload's roofline bound onto other devices and batch sizes.

        Uses the published hardware tables and rescales the traced operations
        (weights held fixed), so it needs no GPU. See ``neural_cost.what_if``.

        Args:
            hardware: Device names such as ``"A100"``, ``"H100"`` or ``"M3 Max"``,
                or ``HardwareSpec`` objects. Default: this report's hardware.
            batch_size: Batch sizes to project to. Default: the batch as profiled.
            **kwargs: ``current_batch_size`` and ``precision``, as for
                ``neural_cost.what_if``.

        Returns:
            The projected bound, regime and memory footprint per device and
            batch size, and the batch where the workload turns compute-bound.
        """
        from .whatif import what_if

        return what_if(self, hardware, batch_size, **kwargs)

    def _repr_html_(self) -> str:
        """Rich display in Jupyter and Colab: tables, warnings and the roofline chart."""
        from ._html import gap_analysis_html

        return gap_analysis_html(self)

    def __str__(self) -> str:
        """The ``render()`` report, so ``print(report)`` shows it."""
        return self.render()

    def render(self, top: int = 5, sort: str = "share", group_by_scope: bool = False) -> str:
        """Return a compact, terminal-friendly performance-gap report.

        With per-operation analyses (``analyze_gap(..., operations=ops)``) the
        report includes a table of the ``top`` operations ordered by ``sort``:
        ``"share"`` (of the serialized lower bound), ``"bytes"`` or
        ``"flops"``.  ``group_by_scope=True`` sums operations that share a
        name scope (e.g. ``ResNet/block_0/GroupNorm_0`` from Flax or
        ``jax.named_scope``), which shows whether norms or convs dominate.
        ``top=0`` omits the table.
        """
        lines = ["Neural cost gap analysis"]
        if self.coverage is not None:
            lines.append(f"  {self.coverage.summary()}")
            warning = self.coverage.warning(self.coverage_threshold)
            if warning is not None:
                lines.append(f"  WARNING: {warning}")
        if self.hardware is not None:
            lines.append(
                f"  hardware: {self.hardware.name} ({self.hardware.peak_flops / 1e12:.2f} TFLOP/s, "
                f"{self.hardware.memory_bandwidth / 1e9:.1f} GB/s)"
            )
        lines.append(
            f"  bound: {self.lower_bound_seconds * 1e3:.3f} ms "
            f"(compute {self.compute_bound_seconds * 1e3:.3f} ms, "
            f"memory {self.bandwidth_bound_seconds * 1e3:.3f} ms)"
        )
        if self.fused_lower_bound_seconds is not None:
            lines.append(
                f"  fused bound: {self.fused_lower_bound_seconds * 1e3:.3f} ms"
                + (
                    f" (efficiency {self.fused_efficiency:.1%})"
                    if self.fused_efficiency is not None
                    else ""
                )
            )
        if self.resident_cache_level and self.cache_bound_seconds is not None:
            lines.append(
                f"  cache residency: {self.resident_cache_level} "
                f"(bound {self.cache_bound_seconds * 1e3:.3f} ms"
                + (
                    f", efficiency {self.cache_efficiency:.1%}"
                    if self.cache_efficiency is not None
                    else ""
                )
                + ")"
            )
        lines.extend(
            [
                f"  observed: {self.observed_seconds * 1e3:.3f} ms{self._timing_note()}",
                f"  roofline efficiency: {self.efficiency:.1%} ({self.bottleneck}-bound)",
                (
                    f"  achieved: {self.achieved_flops / 1e9:.3f} GFLOP/s, "
                    f"{self.achieved_bandwidth / 1e9:.3f} GB/s"
                ),
            ]
        )
        if self.layer_analyses and top > 0:
            lines.extend(
                render_layer_table(
                    self.layer_analyses, top=top, sort=sort, group_by_scope=group_by_scope
                )
            )
        lines.extend(
            f"  next: {finding}"
            for finding in self.findings
            if not finding.startswith("Low coverage")  # already shown as a WARNING
        )
        return "\n".join(lines)


@dataclass(frozen=True, slots=True)
class MemoryGapAnalysis:
    """Comparison between idealized tensor storage and allocator telemetry."""

    theoretical_minimum_bytes: int
    theoretical_conservative_bytes: int
    observed_peak_bytes: int | None
    observed_reserved_bytes: int | None
    overhead_ratio: float | None
    findings: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ModelGapAnalysis:
    """Combined compute and memory gap analysis for one workload."""

    performance: GapAnalysis
    memory: MemoryGapAnalysis


_LAYER_SORT_KEYS = {
    "share": lambda layer: layer.time_share_ratio,
    "bytes": lambda layer: layer.total_bytes,
    "flops": lambda layer: layer.flops,
}


def _si(value: float, unit: str) -> str:
    for prefix in ("", "K", "M", "G", "T", "P"):
        if abs(value) < 1000 or prefix == "P":
            return f"{value:.0f} {unit}" if prefix == "" else f"{value:.1f} {prefix}{unit}"
        value /= 1000
    return f"{value:.1f} {unit}"  # pragma: no cover


def group_layers_by_scope(
    layers: Iterable[LayerGapAnalysis],
) -> tuple[LayerGapAnalysis, ...]:
    """Sum per-operation analyses that share a name scope (the name up to its last ``/``).

    Operations without a scope keep their own row.  The grouped ``kind`` is
    the common kind, or ``"mixed"``.
    """
    groups: dict[str, list[LayerGapAnalysis]] = {}
    for layer in layers:
        scope, sep, _ = layer.name.rpartition("/")
        groups.setdefault(scope if sep else layer.name, []).append(layer)
    grouped = []
    for name, members in groups.items():
        kinds = {member.kind for member in members}
        flops = sum(member.flops for member in members)
        read = sum(member.read_bytes for member in members)
        write = sum(member.write_bytes for member in members)
        compute = sum(member.compute_bound_seconds for member in members)
        bandwidth = sum(member.bandwidth_bound_seconds for member in members)
        bound = sum(member.lower_bound_seconds for member in members)
        grouped.append(
            LayerGapAnalysis(
                name=name,
                kind=kinds.pop() if len(kinds) == 1 else "mixed",
                flops=flops,
                read_bytes=read,
                write_bytes=write,
                total_bytes=read + write,
                arithmetic_intensity=flops / (read + write) if read + write else 0.0,
                compute_bound_seconds=compute,
                bandwidth_bound_seconds=bandwidth,
                lower_bound_seconds=bound,
                bottleneck="compute" if compute >= bandwidth else "memory",
                time_share_ratio=sum(member.time_share_ratio for member in members),
            )
        )
    return tuple(grouped)


def render_layer_table(
    layers: Iterable[LayerGapAnalysis],
    top: int = 5,
    sort: str = "share",
    group_by_scope: bool = False,
) -> list[str]:
    """Format the top ``top`` per-operation analyses as aligned report lines."""
    if sort not in _LAYER_SORT_KEYS:
        raise ValueError(f"sort must be one of {sorted(_LAYER_SORT_KEYS)}")
    rows = group_layers_by_scope(layers) if group_by_scope else tuple(layers)
    ranked = sorted(rows, key=_LAYER_SORT_KEYS[sort], reverse=True)[:top]
    if not ranked:
        return []
    width = min(48, max(len("operation"), *(len(layer.name) for layer in ranked)))

    def clip(name: str) -> str:
        return name if len(name) <= width else "…" + name[-(width - 1) :]

    label = "scopes" if group_by_scope else "operations"
    order = {"share": "share of lower bound", "bytes": "bytes moved", "flops": "FLOPs"}[sort]
    lines = [
        f"  top {len(ranked)} of {len(rows)} {label} by {order}:",
        (
            f"    {'#':>2}  {'operation':<{width}}  {'kind':<11}  {'FLOPs':>11}  "
            f"{'bytes':>9}  {'FLOP/B':>7}  {'bound':>10}  {'share':>6}  regime"
        ),
    ]
    for rank, layer in enumerate(ranked, 1):
        lines.append(
            f"    {rank:>2}  {clip(layer.name):<{width}}  {layer.kind:<11}  "
            f"{_si(layer.flops, 'FLOP'):>11}  {_si(layer.total_bytes, 'B'):>9}  "
            f"{layer.arithmetic_intensity:>7.2f}  {layer.lower_bound_seconds * 1e3:>7.3f} ms  "
            f"{layer.time_share_ratio:>6.1%}  {layer.bottleneck}"
        )
    return lines


def analyze_layers_gap(
    operations: Iterable[Operation], hardware: HardwareSpec
) -> tuple[LayerGapAnalysis, ...]:
    """Compute per-layer roofline bounds, arithmetic intensity, and bottleneck classification."""
    op_list = list(operations)
    if not op_list:
        return ()

    raw_layers: list[tuple[Operation, CostEstimate, float, float, float, str]] = []
    total_lower_bound = 0.0

    for op in op_list:
        est = estimate_operation(op)
        compute = est.flops / hardware.peak_flops
        bandwidth = est.total_bytes / hardware.memory_bandwidth
        bound = max(compute, bandwidth)
        bottleneck = "compute" if compute >= bandwidth else "memory"
        total_lower_bound += bound
        raw_layers.append((op, est, compute, bandwidth, bound, bottleneck))

    results: list[LayerGapAnalysis] = []
    for op, est, compute, bandwidth, bound, bottleneck in raw_layers:
        share = bound / total_lower_bound if total_lower_bound > 0 else 0.0
        results.append(
            LayerGapAnalysis(
                name=op.name,
                kind=op.kind,
                flops=est.flops,
                read_bytes=est.read_bytes,
                write_bytes=est.write_bytes,
                total_bytes=est.total_bytes,
                arithmetic_intensity=est.arithmetic_intensity,
                compute_bound_seconds=compute,
                bandwidth_bound_seconds=bandwidth,
                lower_bound_seconds=bound,
                bottleneck=bottleneck,
                time_share_ratio=share,
            )
        )
    return tuple(results)


def device_mismatch(measurement: Measurement, hardware: HardwareSpec) -> str | None:
    """Return a warning when ``measurement`` ran on a different kind of device than ``hardware``.

    Both sides must declare a device: ``Measurement.device`` (set by adapter
    benchmarks) and ``HardwareSpec.device_type`` (set by
    ``neural_cost.detect_hardware``).  Otherwise ``None`` is returned.
    """
    device = getattr(measurement, "device", None)
    measured = normalize_device_type(device)
    if (
        measured is None
        or getattr(hardware, "device_type", None) is None
        or measured == hardware.device_type
    ):
        return None
    return (
        f"Device mismatch: the measurement ran on {measured} ({device}) but the "
        f"hardware spec '{hardware.name}' describes a {hardware.device_type}; efficiency figures "
        f"are not meaningful. Score it against the device the run used: "
        f"pass detect_hardware(device={device!r})[0] as the hardware."
    )


def analyze_gap(
    estimate: CostEstimate | FusedCostEstimate,
    measurement: Measurement,
    hardware: HardwareSpec,
    operations: Iterable[Operation] | None = None,
    coverage: Coverage | None = None,
    coverage_threshold: float = DEFAULT_COVERAGE_THRESHOLD,
) -> GapAnalysis:
    """Analyze observed runtime against a roofline lower bound.

    Findings are hypotheses to investigate, not assertions about kernel-level
    behavior.  The compulsory-traffic model makes the achieved bandwidth an
    effective value, especially where intermediates are materialized.

    Args:
        estimate: The workload's FLOPs and tensor traffic, from
            ``estimate_operations`` or ``estimate_model``.
        measurement: The measured runtime, from an adapter's ``benchmark`` or
            ``benchmark``.
        hardware: Peak FLOP/s and memory bandwidth to score against, from
            ``detect_hardware`` or built by hand.
        operations: The operations behind ``estimate``. When given, the report
            includes a per-operation breakdown.
        coverage: The adapter's ``coverage`` (set by ``adapter.operations(...)``),
            so the report states how much of the traced function the bound
            describes.
        coverage_threshold: Coverage below this fraction adds a warning.

    Returns:
        The bound, the observed time, the roofline efficiency, the bottleneck
        and findings. ``render()`` formats it as a report.
    """
    operation_list = tuple(operations) if operations is not None else None
    compute = estimate.flops / hardware.peak_flops
    bandwidth = estimate.total_bytes / hardware.memory_bandwidth
    lower_bound = max(compute, bandwidth)
    observed = measurement.median_seconds
    efficiency = min(1.0, lower_bound / observed)
    bottleneck = "compute" if compute >= bandwidth else "memory"
    findings: list[str] = []

    mismatch = device_mismatch(measurement, hardware)
    if mismatch is not None:
        findings.append(mismatch)
    if coverage is not None and (warning := coverage.warning(coverage_threshold)) is not None:
        findings.append(warning)
    # Duck-typed measurements (median_seconds only) skip the noise check.
    for check_name in ("noise_warning", "sync_overhead_warning"):
        check = getattr(measurement, check_name, None)
        if callable(check) and (message := check()) is not None:
            findings.append(message)

    layer_analyses: tuple[LayerGapAnalysis, ...] = ()
    if operation_list is not None:
        layer_analyses = analyze_layers_gap(operation_list, hardware)
        if layer_analyses:
            top_layer = max(layer_analyses, key=lambda layer: layer.time_share_ratio)
            findings.append(
                f"Top bottleneck layer: '{top_layer.name}' ({top_layer.kind}) accounts for "
                f"{top_layer.time_share_ratio:.1%} of theoretical execution time ({top_layer.bottleneck}-bound)."
            )

    fused_lower_bound_seconds = None
    fused_efficiency = None
    fused_est: FusedCostEstimate | None = None
    if isinstance(estimate, FusedCostEstimate) and estimate.eliminated_bytes > 0:
        fused_est = estimate
    elif operation_list is not None:
        candidate_fused = estimate_fused_operations(operation_list)
        if candidate_fused.eliminated_bytes > 0:
            fused_est = candidate_fused

    if fused_est is not None:
        fused_bandwidth = fused_est.total_bytes / hardware.memory_bandwidth
        fused_lower_bound_seconds = max(compute, fused_bandwidth)
        fused_efficiency = min(1.0, fused_lower_bound_seconds / observed)
        findings.append(
            f"Fusion optimization: kernel fusion eliminates {fused_est.eliminated_bytes / 1024:.1f} KB of traffic "
            f"({fused_est.traffic_reduction_ratio:.1%} reduction), raising arithmetic intensity to "
            f"{fused_est.arithmetic_intensity:.1f} FLOP/byte and fused lower bound to {fused_lower_bound_seconds * 1e3:.3f} ms."
        )

    resident_cache = hardware.find_resident_cache(estimate.total_bytes)
    cache_bound_seconds = None
    resident_cache_level = None
    cache_efficiency = None

    if resident_cache is not None:
        resident_cache_level = resident_cache.name
        cache_mem_bound = estimate.total_bytes / resident_cache.bandwidth
        cache_bound_seconds = max(compute, cache_mem_bound)
        cache_efficiency = min(1.0, cache_bound_seconds / observed)
        findings.append(
            f"Cache-resident: total tensor traffic ({estimate.total_bytes / (1024 * 1024):.2f} MB) fits in {resident_cache.name} "
            f"({resident_cache.capacity / (1024 * 1024):.0f} MB, {resident_cache.bandwidth / 1e9:.0f} GB/s). "
            f"Hierarchical roofline bound is {cache_bound_seconds * 1e3:.3f} ms."
        )

    if bottleneck == "memory":
        findings.append(
            "Memory-bound: consider fusion, reduced precision, or fewer materialized tensors."
        )
    else:
        findings.append(
            "Compute-bound: consider faster kernels, tensor cores, or greater parallelism."
        )

    achieved_bw = estimate.total_bytes / observed
    bw_utilization = (
        achieved_bw / hardware.memory_bandwidth if hardware.memory_bandwidth > 0 else 0.0
    )
    if bw_utilization >= 0.60:
        findings.append(
            f"Memory-bandwidth saturation: achieved bandwidth ({achieved_bw / 1e9:.1f} GB/s) reaches "
            f"{bw_utilization:.1%} of hardware peak ({hardware.memory_bandwidth / 1e9:.1f} GB/s)."
        )

    if efficiency < 0.5:
        findings.append(
            "Large roofline gap: inspect launch overhead, synchronization, shape padding, and data movement."
        )
    if hardware.memory_capacity is not None and estimate.total_bytes > hardware.memory_capacity:
        findings.append(
            "Compulsory traffic exceeds device memory capacity; partitioning or offload may be required."
        )
    return GapAnalysis(
        lower_bound,
        compute,
        bandwidth,
        observed,
        efficiency,
        estimate.flops / observed,
        estimate.total_bytes / observed,
        bottleneck,
        tuple(findings),
        cache_bound_seconds=cache_bound_seconds,
        resident_cache_level=resident_cache_level,
        cache_efficiency=cache_efficiency,
        fused_lower_bound_seconds=fused_lower_bound_seconds,
        fused_efficiency=fused_efficiency,
        layer_analyses=layer_analyses,
        coverage=coverage,
        coverage_threshold=coverage_threshold,
        operations=operation_list or (),
        measurement=measurement,
        hardware=hardware,
    )


def analyze_memory_gap(estimate: MemoryEstimate, measurement: Measurement) -> MemoryGapAnalysis:
    """Explain allocator memory above a static tensor-storage estimate.

    If an adapter cannot obtain allocator telemetry, the result reports the
    static bounds and explicitly leaves the observed fields unset.
    """
    observed = measurement.peak_memory_bytes or measurement.allocated_memory_bytes
    reserved = measurement.reserved_memory_bytes
    findings: list[str] = []
    ratio = None
    if observed is None:
        findings.append("No allocator telemetry was collected for this device.")
    elif estimate.inference_conservative_bytes == 0:
        findings.append("No tensor storage was attributed to the static operation trace.")
    else:
        ratio = observed / estimate.inference_conservative_bytes
        if ratio > 1.5:
            findings.append(
                "Observed peak exceeds conservative tensor storage; inspect allocator pools, "
                "workspaces, retained tensors, and fragmentation."
            )
        else:
            findings.append("Observed peak is near the conservative static tensor-storage bound.")
    if reserved is not None and observed is not None and reserved > observed:
        findings.append(
            "Reserved memory exceeds allocated memory; the caching allocator retains a pool."
        )
    return MemoryGapAnalysis(
        estimate.inference_minimum_bytes,
        estimate.inference_conservative_bytes,
        observed,
        reserved,
        ratio,
        tuple(findings),
    )


def analyze_model_gap(
    profile: ModelProfile, measurement: Measurement, hardware: HardwareSpec
) -> ModelGapAnalysis:
    """Analyze compute roofline efficiency and memory allocation in one call.

    Args:
        profile: A static profile from ``profile_model``.
        measurement: The measured runtime and allocator statistics.
        hardware: Peak FLOP/s and memory bandwidth to score against.

    Returns:
        The roofline gap analysis (``performance``) and measured against
        estimated memory (``memory``).
    """
    cost_to_analyze = profile.fused_cost if profile.fused_cost is not None else profile.cost
    return ModelGapAnalysis(
        analyze_gap(
            cost_to_analyze,
            measurement,
            hardware,
            operations=profile.operations,
            coverage=profile.coverage,
        ),
        analyze_memory_gap(profile.memory, measurement),
    )


@dataclass(frozen=True, slots=True)
class SpeculativeDecodingAnalysis:
    """Hardware roofline speedup and breakeven analysis for speculative decoding."""

    gamma: int
    acceptance_rate: float
    expected_tokens_per_step: float
    draft_step_lower_bound_seconds: float
    target_verify_lower_bound_seconds: float
    spec_step_lower_bound_seconds: float
    latency_per_token_seconds: float
    baseline_decode_lower_bound_seconds: float
    speedup: float
    breakeven_acceptance_rate: float
    is_favorable: bool
    findings: tuple[str, ...]
    acceptance_profile: tuple[float, ...] = ()

    def render(self) -> str:
        """Return the speculative decoding analysis as a terminal-friendly report."""
        lines = [
            f"Speculative Decoding Analysis (gamma={self.gamma}, alpha={self.acceptance_rate:.1%})",
            f"  expected tokens/cycle: {self.expected_tokens_per_step:.2f}",
        ]
        if len(set(self.acceptance_profile)) > 1:
            lines.append(
                "  acceptance by position: "
                + ", ".join(f"{a:.0%}" for a in self.acceptance_profile)
            )
        lines += [
            f"  draft cycle bound: {self.draft_step_lower_bound_seconds * 1e3:.3f} ms",
            f"  target verify bound: {self.target_verify_lower_bound_seconds * 1e3:.3f} ms",
            f"  speculative step bound: {self.spec_step_lower_bound_seconds * 1e3:.3f} ms",
            f"  effective latency/token: {self.latency_per_token_seconds * 1e3:.3f} ms",
            f"  baseline decode bound: {self.baseline_decode_lower_bound_seconds * 1e3:.3f} ms",
            f"  speedup: {self.speedup:.2f}x ({'favorable' if self.is_favorable else 'slowdown'})",
            f"  breakeven alpha: {self.breakeven_acceptance_rate:.1%}"
            if self.breakeven_acceptance_rate <= 1.0
            else "  breakeven alpha: unattainable (overhead exceeds baseline)",
        ]
        lines.extend(f"  finding: {f}" for f in self.findings)
        return "\n".join(lines)


def analyze_speculative_decoding(
    draft_decode_cost: CostEstimate,
    target_verify_cost: CostEstimate,
    target_decode_cost: CostEstimate,
    hardware: HardwareSpec,
    gamma: int = 4,
    acceptance_rate: float | Sequence[float] = 0.7,
) -> SpeculativeDecodingAnalysis:
    """Analyze speculative decoding wall-clock speedup on target hardware.

    Evaluates whether the parallel verification in the target model plus the
    draft autoregressive steps achieves lower latency per token than standard
    autoregressive decoding in the target model alone.

    ``acceptance_rate`` is a scalar alpha or a length-gamma sequence of
    per-position conditional acceptance probabilities; ``acceptance_rate`` on the
    result is the scalar alpha with the same expected tokens per cycle.
    """
    from .estimate.decoding import (
        _acceptance_profile,
        _expected_speculative_tokens,
        _find_breakeven_alpha,
        _uniform_equivalent_alpha,
    )

    if gamma <= 0:
        raise ValueError(f"gamma (speculation depth) must be at least 1, got {gamma}")
    profile = _acceptance_profile(gamma, acceptance_rate)
    alpha = _uniform_equivalent_alpha(gamma, acceptance_rate)

    draft_t_comp = draft_decode_cost.flops / hardware.peak_flops
    draft_t_mem = draft_decode_cost.total_bytes / hardware.memory_bandwidth
    draft_single_bound = max(draft_t_comp, draft_t_mem)
    draft_step_bound = gamma * draft_single_bound

    verify_t_comp = target_verify_cost.flops / hardware.peak_flops
    verify_t_mem = target_verify_cost.total_bytes / hardware.memory_bandwidth
    verify_bound = max(verify_t_comp, verify_t_mem)

    spec_step_bound = draft_step_bound + verify_bound

    base_t_comp = target_decode_cost.flops / hardware.peak_flops
    base_t_mem = target_decode_cost.total_bytes / hardware.memory_bandwidth
    baseline_bound = max(base_t_comp, base_t_mem)

    e_tokens = _expected_speculative_tokens(gamma, acceptance_rate)
    eff_latency_per_token = spec_step_bound / e_tokens if e_tokens > 0 else float("inf")
    speedup = baseline_bound / eff_latency_per_token if eff_latency_per_token > 0 else 0.0

    ratio = spec_step_bound / baseline_bound if baseline_bound > 0 else float("inf")
    breakeven_alpha = _find_breakeven_alpha(gamma, ratio)

    findings: list[str] = []
    is_favorable = speedup > 1.0
    if is_favorable:
        findings.append(
            f"Speculative decoding achieves {speedup:.2f}x speedup; acceptance rate ({alpha:.1%}) exceeds breakeven ({breakeven_alpha:.1%})."
        )
    else:
        if breakeven_alpha > 1.0:
            findings.append(
                f"Speculative decoding regresses latency ({speedup:.2f}x); draft + verify latency ratio ({ratio:.2f}) exceeds max possible speculative yield ({1 + gamma}). Consider a lighter draft model."
            )
        else:
            findings.append(
                f"Speculative decoding regresses latency ({speedup:.2f}x); acceptance rate ({alpha:.1%}) is below the {breakeven_alpha:.1%} breakeven threshold."
            )

    return SpeculativeDecodingAnalysis(
        gamma=gamma,
        acceptance_rate=alpha,
        expected_tokens_per_step=e_tokens,
        draft_step_lower_bound_seconds=draft_step_bound,
        target_verify_lower_bound_seconds=verify_bound,
        spec_step_lower_bound_seconds=spec_step_bound,
        latency_per_token_seconds=eff_latency_per_token,
        baseline_decode_lower_bound_seconds=baseline_bound,
        speedup=speedup,
        breakeven_acceptance_rate=breakeven_alpha,
        is_favorable=is_favorable,
        findings=tuple(findings),
        acceptance_profile=profile,
    )


@dataclass(frozen=True, slots=True)
class MoEGapAnalysis:
    """Gap analysis and memory thrashing diagnosis for an MoE layer."""

    cost: MoECostEstimate
    lower_bound_seconds: float
    compute_bound_seconds: float
    bandwidth_bound_seconds: float
    bottleneck: str
    observed_seconds: float | None
    efficiency: float | None
    active_to_total_ratio: float
    loaded_to_total_ratio: float
    findings: tuple[str, ...]

    def render(self) -> str:
        """Return the Mixture-of-Experts analysis as a terminal-friendly report."""
        lines = [
            f"MoE Gap Analysis ({'decode' if self.cost.is_decode else 'prefill'})",
            f"  total params: {self.cost.total_parameters:,} ({self.cost.parameter_bytes / 1e6:.1f} MB)",
            f"  active params/token: {self.cost.active_parameters:,} ({self.active_to_total_ratio:.1%} sparsity)",
            f"  expected loaded experts: {self.cost.expected_loaded_experts:.2f} ({self.loaded_to_total_ratio:.1%} of pool)",
            f"  arithmetic intensity: {self.cost.arithmetic_intensity:.2f} FLOP/B",
            f"  lower bound: {self.lower_bound_seconds * 1e3:.3f} ms ({self.bottleneck}-bound)",
        ]
        if self.observed_seconds is not None:
            lines.append(f"  observed: {self.observed_seconds * 1e3:.3f} ms")
            if self.efficiency is not None:
                lines.append(f"  roofline efficiency: {self.efficiency:.1%}")
        lines.extend(f"  finding: {f}" for f in self.findings)
        return "\n".join(lines)


def analyze_moe_gap(
    moe_cost: MoECostEstimate,
    hardware: HardwareSpec,
    observed_seconds: float | None = None,
) -> MoEGapAnalysis:
    """Analyze compute roofline efficiency and memory thrashing for an MoE layer."""
    compute_s = moe_cost.total_flops / hardware.peak_flops
    bandwidth_s = moe_cost.total_bytes / hardware.memory_bandwidth
    bound_s = max(compute_s, bandwidth_s)
    bottleneck = "compute" if compute_s >= bandwidth_s else "memory"

    efficiency = (bound_s / observed_seconds) if observed_seconds and observed_seconds > 0 else None
    if efficiency is not None:
        efficiency = min(1.0, efficiency)

    active_ratio = (
        moe_cost.active_parameters / moe_cost.total_parameters
        if moe_cost.total_parameters > 0
        else 1.0
    )
    loaded_ratio = (
        moe_cost.compulsory_param_read_bytes / moe_cost.parameter_bytes
        if moe_cost.parameter_bytes > 0
        else 1.0
    )

    findings: list[str] = []
    if moe_cost.is_decode:
        if bottleneck == "memory":
            findings.append(
                f"Decode is severely memory-bandwidth bound (AI: {moe_cost.arithmetic_intensity:.2f} FLOP/B < ridge point {hardware.ridge_point:.1f} FLOP/B)."
            )
            if loaded_ratio > 0.5:
                findings.append(
                    "High expert dispersion across tokens forces loading >50% of the expert pool; batching amortizes DRAM traffic."
                )
            else:
                findings.append(
                    f"Sparse activation loads only {loaded_ratio:.1%} of parameters from DRAM per step, saving {(1 - loaded_ratio):.1%} bandwidth vs dense."
                )
    else:
        if bottleneck == "compute":
            findings.append(
                "Prefill phase achieves high arithmetic intensity and is compute-bound."
            )
        else:
            findings.append(
                "Prefill phase remains memory-bound; consider increasing sequence length or batch size."
            )

    return MoEGapAnalysis(
        cost=moe_cost,
        lower_bound_seconds=bound_s,
        compute_bound_seconds=compute_s,
        bandwidth_bound_seconds=bandwidth_s,
        bottleneck=bottleneck,
        observed_seconds=observed_seconds,
        efficiency=efficiency,
        active_to_total_ratio=active_ratio,
        loaded_to_total_ratio=loaded_ratio,
        findings=tuple(findings),
    )


@dataclass(frozen=True, slots=True)
class PagedAttentionGapAnalysis:
    """Memory overhead and concurrency gain analysis for PagedAttention vs contiguous allocation."""

    cost: PagedAttentionCostEstimate
    unpaged_contiguous_bytes: int
    paged_allocated_bytes: int
    memory_saved_bytes: int
    memory_savings_ratio: float
    concurrency_multiplier: float
    fragmentation_ratio: float
    findings: tuple[str, ...]

    def render(self) -> str:
        """Return the PagedAttention analysis as a terminal-friendly report."""
        lines = [
            f"PagedAttention Gap Analysis (block_size={self.cost.block_size})",
            f"  unpaged contiguous memory: {self.unpaged_contiguous_bytes / 1e6:.2f} MB",
            f"  paged allocated memory: {self.paged_allocated_bytes / 1e6:.2f} MB",
            f"  memory saved: {self.memory_saved_bytes / 1e6:.2f} MB ({self.memory_savings_ratio:.1%} reduction)",
            f"  concurrency boost: {self.concurrency_multiplier:.2f}x capacity",
            f"  internal fragmentation: {self.cost.fragmentation_bytes / 1e3:.1f} KB ({self.fragmentation_ratio:.1%})",
        ]
        if self.cost.shared_prefix_blocks > 0:
            lines.append(
                f"  prefix sharing: {self.cost.shared_prefix_blocks} blocks shared ({self.cost.shared_saved_bytes / 1e6:.2f} MB deduplicated)"
            )
        lines.extend(f"  finding: {f}" for f in self.findings)
        return "\n".join(lines)


def analyze_paged_attention_gap(
    paged_cost: PagedAttentionCostEstimate,
    max_context_len: int,
    batch_size: int,
    embed_dim: int,
    num_heads: int,
    num_kv_heads: int | None = None,
    num_layers: int = 1,
    dtype_bytes: int = 2,
) -> PagedAttentionGapAnalysis:
    """Analyze memory savings and concurrency gains of PagedAttention vs traditional reservation."""
    kv_heads = num_heads if num_kv_heads is None else int(num_kv_heads)
    head_dim = embed_dim // num_heads
    bytes_per_token = 2 * (kv_heads * head_dim) * num_layers * dtype_bytes

    unpaged_contiguous = batch_size * max_context_len * bytes_per_token
    paged_allocated = paged_cost.allocated_kv_bytes

    saved_bytes = max(0, unpaged_contiguous - paged_allocated)
    savings_ratio = saved_bytes / unpaged_contiguous if unpaged_contiguous > 0 else 0.0
    concurrency_mult = unpaged_contiguous / paged_allocated if paged_allocated > 0 else 1.0

    findings: list[str] = []
    if savings_ratio > 0.4:
        findings.append(
            f"PagedAttention saves {savings_ratio:.1%} VRAM vs contiguous reservation; supports {concurrency_mult:.2f}x higher request concurrency."
        )
    if paged_cost.fragmentation_ratio > 0.2:
        findings.append(
            f"Internal fragmentation is {paged_cost.fragmentation_ratio:.1%}; consider smaller block_size for short sequences."
        )
    if paged_cost.shared_prefix_blocks > 0:
        findings.append(
            f"Prefix caching deduplicates {paged_cost.shared_saved_bytes / 1e6:.2f} MB across concurrent sessions."
        )

    return PagedAttentionGapAnalysis(
        cost=paged_cost,
        unpaged_contiguous_bytes=unpaged_contiguous,
        paged_allocated_bytes=paged_allocated,
        memory_saved_bytes=saved_bytes,
        memory_savings_ratio=savings_ratio,
        concurrency_multiplier=concurrency_mult,
        fragmentation_ratio=paged_cost.fragmentation_ratio,
        findings=tuple(findings),
    )


@dataclass(frozen=True, slots=True)
class ContinuousBatchGapAnalysis:
    """Operational regime and throughput gap analysis for a continuous batching iteration."""

    iteration: ContinuousBatchIterationEstimate
    hardware: HardwareSpec
    lower_bound_seconds: float
    compute_bound_seconds: float
    bandwidth_bound_seconds: float
    bottleneck: str
    optimal_prefill_tokens_to_saturate: int
    findings: tuple[str, ...]

    def render(self) -> str:
        """Return the batch iteration analysis as a terminal-friendly report."""
        lines = [
            f"Continuous Batch Iteration Analysis ({self.iteration.total_tokens} total tokens: {self.iteration.decode_tokens} decode, {self.iteration.prefill_tokens} prefill)",
            f"  arithmetic intensity: {self.iteration.arithmetic_intensity:.2f} FLOP/B (ridge point: {self.hardware.ridge_point:.1f} FLOP/B)",
            f"  iteration bound: {self.lower_bound_seconds * 1e3:.3f} ms ({self.bottleneck}-bound)",
            f"  memory traffic: {self.iteration.total_bytes / 1e6:.2f} MB (weights {self.iteration.model_weight_bytes / 1e6:.2f} MB, KV read {self.iteration.kv_cache_read_bytes / 1e6:.2f} MB)",
        ]
        if (
            self.bottleneck == "memory"
            and self.optimal_prefill_tokens_to_saturate > self.iteration.prefill_tokens
        ):
            lines.append(
                f"  target saturation: inject ~{self.optimal_prefill_tokens_to_saturate} prefill chunk tokens to reach compute roofline"
            )
        lines.extend(f"  finding: {f}" for f in self.findings)
        return "\n".join(lines)


def analyze_continuous_batch_iteration(
    iteration: ContinuousBatchIterationEstimate,
    hardware: HardwareSpec,
) -> ContinuousBatchGapAnalysis:
    """Evaluate continuous batch operational regime and compute prefill chunking targets."""
    t_comp = iteration.total_flops / hardware.peak_flops
    t_mem = iteration.total_bytes / hardware.memory_bandwidth
    lower_bound_s = max(t_comp, t_mem)
    bottleneck = "compute" if t_comp >= t_mem else "memory"

    ridge = hardware.ridge_point
    findings: list[str] = []

    if bottleneck == "compute":
        findings.append(
            f"Iteration is compute-bound (AI: {iteration.arithmetic_intensity:.1f} FLOP/B >= ridge: {ridge:.1f} FLOP/B); Tensor Cores are fully utilized."
        )
        opt_prefill = iteration.prefill_tokens
    else:
        flops_per_tok = iteration.total_flops / max(1, iteration.total_tokens)
        needed_tokens = max(
            1,
            int((iteration.model_weight_bytes * ridge) / flops_per_tok),
        )
        opt_prefill = max(0, needed_tokens - iteration.decode_tokens)
        findings.append(
            f"Iteration is memory-bandwidth bound (AI: {iteration.arithmetic_intensity:.1f} FLOP/B < ridge: {ridge:.1f} FLOP/B)."
        )
        if iteration.prefill_tokens == 0:
            findings.append(
                "Decode-only iteration; co-locating chunked prefill will amortize weight DRAM reads and increase throughput."
            )
        else:
            findings.append(
                f"Increase prefill chunk budget to ~{opt_prefill} tokens to transition iteration to compute-bound."
            )

    return ContinuousBatchGapAnalysis(
        iteration=iteration,
        hardware=hardware,
        lower_bound_seconds=lower_bound_s,
        compute_bound_seconds=t_comp,
        bandwidth_bound_seconds=t_mem,
        bottleneck=bottleneck,
        optimal_prefill_tokens_to_saturate=opt_prefill,
        findings=tuple(findings),
    )


@dataclass(frozen=True, slots=True)
class SSMGapAnalysis:
    """Gap analysis and KV-cache elimination diagnosis for State Space Models (Mamba/S6/SSD)."""

    cost: SSMCostEstimate
    hardware: HardwareSpec
    lower_bound_seconds: float
    compute_bound_seconds: float
    bandwidth_bound_seconds: float
    bottleneck: str
    speedup_vs_transformer: float | None
    findings: tuple[str, ...]

    def render(self) -> str:
        """Return the state space model analysis as a terminal-friendly report."""
        phase = "decode" if self.cost.is_decode else "prefill"
        lines = [
            f"State Space Model Analysis ({phase}, B={self.cost.batch_size}, L={self.cost.seq_len}, D={self.cost.embed_dim}, N={self.cost.state_dim})",
            f"  total params: {self.cost.total_parameters:,} ({self.cost.parameter_bytes / 1e6:.1f} MB)",
            f"  recurrent state size: {self.cost.state_bytes / 1e6:.2f} MB (constant O(1) in sequence length)",
            f"  arithmetic intensity: {self.cost.arithmetic_intensity:.2f} FLOP/B (ridge: {self.hardware.ridge_point:.1f} FLOP/B)",
            f"  lower bound: {self.lower_bound_seconds * 1e3:.3f} ms ({self.bottleneck}-bound)",
        ]
        if self.cost.equivalent_transformer_kv_bytes > 0:
            lines.append(
                f"  KV elimination: {self.cost.memory_savings_ratio_vs_transformer:.1%} memory savings vs Transformer KV cache ({self.cost.equivalent_transformer_kv_bytes / 1e6:.2f} MB -> {self.cost.state_bytes / 1e6:.2f} MB)"
            )
        if self.speedup_vs_transformer is not None:
            lines.append(
                f"  decode throughput advantage: {self.speedup_vs_transformer:.2f}x vs attention KV retrieval"
            )
        lines.extend(f"  finding: {f}" for f in self.findings)
        return "\n".join(lines)


def analyze_ssm_gap(
    ssm_cost: SSMCostEstimate,
    hardware: HardwareSpec,
    equivalent_transformer_bound_seconds: float | None = None,
) -> SSMGapAnalysis:
    """Analyze compute roofline efficiency and KV cache elimination for a State Space Model."""
    t_comp = ssm_cost.total_flops / hardware.peak_flops if hardware.peak_flops > 0 else 0.0
    t_mem = (
        ssm_cost.total_bytes / hardware.memory_bandwidth if hardware.memory_bandwidth > 0 else 0.0
    )
    bound_s = max(t_comp, t_mem)
    bottleneck = "compute" if t_comp >= t_mem else "memory"

    speedup: float | None = None
    if equivalent_transformer_bound_seconds is not None and bound_s > 0:
        speedup = equivalent_transformer_bound_seconds / bound_s
    elif ssm_cost.is_decode and bound_s > 0 and hardware.memory_bandwidth > 0:
        # In Transformer decode, reading full context KV cache is the dominant memory bottleneck
        tf_mem_bytes = (
            ssm_cost.parameter_bytes
            + ssm_cost.equivalent_transformer_kv_bytes
            + ssm_cost.input_read_bytes
            + ssm_cost.output_write_bytes
        )
        tf_bound_s = tf_mem_bytes / hardware.memory_bandwidth
        speedup = tf_bound_s / bound_s

    findings: list[str] = []
    if ssm_cost.is_decode:
        if bottleneck == "memory":
            findings.append(
                f"Decode step is memory-bandwidth bound (AI: {ssm_cost.arithmetic_intensity:.2f} FLOP/B < ridge: {hardware.ridge_point:.1f} FLOP/B)."
            )
        else:
            findings.append("Decode step reaches compute roofline thanks to batching.")
        if ssm_cost.memory_savings_ratio_vs_transformer > 0.5:
            findings.append(
                f"State Space recurrence eliminates {ssm_cost.memory_savings_ratio_vs_transformer:.1%} of memory traffic vs Transformer KV cache at context {ssm_cost.seq_len}."
            )
    else:
        if bottleneck == "compute":
            findings.append(
                "Prefill parallel scan is compute-bound; state updates stay resident on-chip."
            )
        else:
            findings.append(
                "Prefill is memory-bound; consider increasing sequence length or batch size."
            )

    return SSMGapAnalysis(
        cost=ssm_cost,
        hardware=hardware,
        lower_bound_seconds=bound_s,
        compute_bound_seconds=t_comp,
        bandwidth_bound_seconds=t_mem,
        bottleneck=bottleneck,
        speedup_vs_transformer=speedup,
        findings=tuple(findings),
    )


@dataclass(frozen=True, slots=True)
class DistributedGapAnalysis:
    """Roofline scaling analysis, communication overheads, and MFU diagnosis for distributed 3D parallelism."""

    cost: ParallelismCostEstimate
    topology: ClusterTopology
    compute_time_seconds: float
    intra_node_comm_time_seconds: float
    inter_node_comm_time_seconds: float
    total_comm_time_seconds: float
    bubble_time_seconds: float
    step_time_seconds: float
    overlap_efficiency: float
    model_flops_utilization: float
    hardware_flops_utilization: float
    samples_per_second: float
    tokens_per_second: float
    bottleneck: str
    memory_fit: bool
    findings: tuple[str, ...]

    def render(self) -> str:
        """Return the distributed roofline analysis as a terminal-friendly report."""
        phase = "training" if self.cost.is_training else "inference"
        lines = [
            f"Distributed 3D Parallelism Roofline ({phase}, {self.topology.total_devices}x {self.topology.device.name})",
            f"  parallelism: TP={self.cost.tp_degree}, PP={self.cost.pp_degree}, DP={self.cost.dp_degree} (total devices: {self.cost.total_devices})",
            f"  topology: {self.topology.num_nodes} nodes x {self.topology.devices_per_node} devices/node",
            f"  throughput: {self.step_time_seconds * 1e3:.2f} ms/step | {self.samples_per_second:.2f} samples/s | {self.tokens_per_second:,.0f} tokens/s",
            f"  efficiency: MFU={self.model_flops_utilization:.1%} | HFU={self.hardware_flops_utilization:.1%} | bubble={self.cost.pp_bubble_fraction:.1%}",
            f"  time breakdown: compute={self.compute_time_seconds * 1e3:.2f} ms | bubble={self.bubble_time_seconds * 1e3:.2f} ms | comm={self.total_comm_time_seconds * 1e3:.2f} ms (intra: {self.intra_node_comm_time_seconds * 1e3:.2f} ms, inter: {self.inter_node_comm_time_seconds * 1e3:.2f} ms)",
            f"  memory per device: {self.cost.per_device_total_memory_bytes / 1e9:.2f} GB (params: {self.cost.per_device_param_bytes / 1e9:.2f} GB, opt: {self.cost.per_device_optimizer_bytes / 1e9:.2f} GB, acts: {self.cost.per_device_activation_bytes / 1e9:.2f} GB)",
            f"  bottleneck: {self.bottleneck.upper()}",
        ]
        lines.extend(f"  finding: {f}" for f in self.findings)
        return "\n".join(lines)


def analyze_distributed_gap(
    cost: ParallelismCostEstimate,
    topology: ClusterTopology,
    overlap_efficiency: float = 0.85,
) -> DistributedGapAnalysis:
    """Analyze communication rooflines, scaling efficiency, and MFU for 3D parallelism."""
    if overlap_efficiency < 0.0 or overlap_efficiency > 1.0:
        raise ValueError(
            f"overlap_efficiency must be between 0.0 (no overlap) and 1.0 (full overlap), "
            f"got {overlap_efficiency}"
        )

    # 1. Compute time per device
    t_comp = (
        cost.per_device_flops / topology.device.peak_flops
        if topology.device.peak_flops > 0
        else 0.0
    )

    # 2. Pipeline bubble idle time
    if cost.pp_bubble_fraction > 0 and cost.pp_bubble_fraction < 1.0:
        # 1F1B schedule bubble stretches compute duration:
        t_bubble = t_comp * (cost.pp_bubble_fraction / (1.0 - cost.pp_bubble_fraction))
    else:
        t_bubble = 0.0

    # 3. Communication time:
    # Intra-node communication:
    if topology.intra_node is not None:
        t_intra = topology.intra_node.transfer_time_seconds(cost.intra_node_comm_bytes)
    elif cost.intra_node_comm_bytes > 0:
        # Default fallback: 900 GB/s (NVLink4)
        t_intra = cost.intra_node_comm_bytes / 900e9
    else:
        t_intra = 0.0

    # Inter-node communication:
    if topology.inter_node is not None:
        t_inter = topology.inter_node.transfer_time_seconds(cost.inter_node_comm_bytes)
    elif cost.inter_node_comm_bytes > 0:
        # Default fallback: 50 GB/s (InfiniBand NDR)
        t_inter = cost.inter_node_comm_bytes / 50e9
    else:
        t_inter = 0.0

    t_comm = t_intra + t_inter

    # 4. Overlap model:
    # T_step = max(T_comp + T_bubble, T_comm) + (1 - overlap_efficiency) * min(T_comp + T_bubble, T_comm)
    t_work = t_comp + t_bubble
    step_time = max(t_work, t_comm) + (1.0 - overlap_efficiency) * min(t_work, t_comm)

    # 5. Throughput & FLOP utilization:
    samples_per_s = cost.batch_size / step_time if step_time > 0 else 0.0
    tokens_per_s = (cost.batch_size * cost.seq_len) / step_time if step_time > 0 else 0.0

    cluster_peak_flops = topology.total_peak_flops
    # Ideal theoretical model FLOPs per step (excluding recomputation overhead):
    ideal_multiplier = 6 if cost.is_training else 2
    ideal_step_flops = ideal_multiplier * cost.total_parameters * cost.seq_len * cost.batch_size
    mfu = (
        ideal_step_flops / (step_time * cluster_peak_flops)
        if (step_time > 0 and cluster_peak_flops > 0)
        else 0.0
    )
    # Hardware FLOPs (actual FLOPs computed including activation recomputation):
    hfu = (
        cost.total_step_flops / (step_time * cluster_peak_flops)
        if (step_time > 0 and cluster_peak_flops > 0)
        else 0.0
    )

    # 6. Memory capacity check:
    capacity = topology.device.memory_capacity
    memory_fit = capacity is None or cost.per_device_total_memory_bytes <= capacity

    # 7. Bottleneck identification:
    findings: list[str] = []
    if capacity is not None and not memory_fit:
        bottleneck = "out_of_memory"
        findings.append(
            f"VRAM capacity exceeded: {cost.per_device_total_memory_bytes / 1e9:.2f} GB required vs {capacity / 1e9:.2f} GB available. Increase TP, PP, or switch to ZeRO-3/FSDP."
        )
    elif t_bubble > 0.3 * t_work and cost.pp_degree > 1:
        bottleneck = "pipeline_bubble"
        findings.append(
            f"Pipeline bubble overhead ({cost.pp_bubble_fraction:.1%}) degrades scaling efficiency. Increase num_microbatches (currently {cost.num_microbatches})."
        )
    elif t_inter > t_work:
        bottleneck = "network_inter_node"
        findings.append(
            f"Inter-node network fabric ({topology.inter_node.name if topology.inter_node else 'InfiniBand'}) is the primary bottleneck ({t_inter * 1e3:.1f} ms comm > {t_work * 1e3:.1f} ms compute)."
        )
    elif t_intra > t_work:
        bottleneck = "nvlink_intra_node"
        findings.append(
            f"Intra-node interconnect ({topology.intra_node.name if topology.intra_node else 'NVLink'}) bandwidth limits scaling. Consider Sequence Parallelism."
        )
    else:
        bottleneck = "compute"
        findings.append(
            f"Compute-bound execution: cluster achieves {mfu:.1%} MFU ({hfu:.1%} HFU) with {overlap_efficiency:.0%} comm-compute overlap."
        )

    if cost.dp_mode == "zero3_fsdp":
        findings.append(
            f"ZeRO-3/FSDP sharding achieves {cost.per_device_total_memory_bytes / 1e9:.2f} GB/device footprint across {cost.dp_degree} DP ranks."
        )

    return DistributedGapAnalysis(
        cost=cost,
        topology=topology,
        compute_time_seconds=t_comp,
        intra_node_comm_time_seconds=t_intra,
        inter_node_comm_time_seconds=t_inter,
        total_comm_time_seconds=t_comm,
        bubble_time_seconds=t_bubble,
        step_time_seconds=step_time,
        overlap_efficiency=overlap_efficiency,
        model_flops_utilization=mfu,
        hardware_flops_utilization=hfu,
        samples_per_second=samples_per_s,
        tokens_per_second=tokens_per_s,
        bottleneck=bottleneck,
        memory_fit=memory_fit,
        findings=tuple(findings),
    )


@dataclass(frozen=True, slots=True)
class KernelLaunchAnalysis:
    """Analysis of host CPU dispatch overhead and kernel launch latency floor."""

    num_kernels: int
    launch_overhead_seconds: float
    total_launch_floor_seconds: float
    model_arithmetic_floor_seconds: float
    effective_lower_bound_seconds: float
    is_launch_bound: bool
    launch_to_arithmetic_ratio: float
    cuda_graph_potential_speedup: float
    measured_latency_seconds: float | None
    findings: tuple[str, ...]

    def render(self) -> str:
        """Return the kernel launch analysis as a terminal-friendly report."""
        lines = [
            f"Kernel Launch Floor Analysis ({self.num_kernels} micro-kernels, overhead: {self.launch_overhead_seconds * 1e6:.1f} µs/launch)",
            f"  dispatch floor: {self.total_launch_floor_seconds * 1e3:.3f} ms CPU host submission latency",
            f"  arithmetic floor: {self.model_arithmetic_floor_seconds * 1e3:.3f} ms theoretical roofline lower bound",
            f"  dispatch ratio: {self.launch_to_arithmetic_ratio:.2f}x (launch floor / arithmetic floor)",
            f"  regime: {'HOST-DISPATCH BOUND' if self.is_launch_bound else 'ACCELERATOR-EXECUTION BOUND'}",
            f"  CUDA Graph / fusion potential: {self.cuda_graph_potential_speedup:.2f}x speedup by collapsing {self.num_kernels} launches into 1",
        ]
        if self.measured_latency_seconds is not None:
            gap_ms = (self.measured_latency_seconds - self.effective_lower_bound_seconds) * 1e3
            lines.append(
                f"  measured gap: {self.measured_latency_seconds * 1e3:.3f} ms ({gap_ms:+.3f} ms vs effective floor)"
            )
        lines.extend(f"  finding: {f}" for f in self.findings)
        return "\n".join(lines)


def analyze_kernel_launch_floor(
    num_kernels: int,
    model_arithmetic_floor_seconds: float,
    launch_overhead_seconds: float = 5.0e-6,
    measured_latency_seconds: float | None = None,
) -> KernelLaunchAnalysis:
    """Analyze whether host CPU launch overhead limits execution latency.

    Parameters:
        num_kernels: Number of individual accelerator kernels dispatched in the step/forward pass.
        model_arithmetic_floor_seconds: Theoretical roofline latency floor (max(T_compute, T_bandwidth)).
        launch_overhead_seconds: Per-kernel host dispatch overhead (typically 3 to 10 microseconds).
        measured_latency_seconds: Optional empirical wall-clock time for causal gap diagnosis.
    """
    if num_kernels <= 0:
        raise ValueError("num_kernels must be positive")
    if model_arithmetic_floor_seconds <= 0:
        raise ValueError("model_arithmetic_floor_seconds must be positive")
    if launch_overhead_seconds < 0:
        raise ValueError(
            f"launch_overhead_seconds must be non-negative, got {launch_overhead_seconds}"
        )

    total_launch_floor = num_kernels * launch_overhead_seconds
    effective_floor = max(model_arithmetic_floor_seconds, total_launch_floor)
    is_launch_bound = total_launch_floor > model_arithmetic_floor_seconds
    ratio = total_launch_floor / model_arithmetic_floor_seconds

    # If CUDA Graphs or torch.compile is used, all N kernels become 1 launch:
    fused_latency = model_arithmetic_floor_seconds + launch_overhead_seconds
    graph_speedup = effective_floor / fused_latency if fused_latency > 0 else 1.0

    findings: list[str] = []
    if is_launch_bound:
        findings.append(
            f"Host kernel dispatch overhead ({total_launch_floor * 1e3:.2f} ms) exceeds tensor execution time ({model_arithmetic_floor_seconds * 1e3:.2f} ms). The accelerator is starved of work."
        )
        findings.append(
            f"Capturing with CUDA Graphs (`torch.cuda.make_graphed_callables`) or `torch.compile(mode='reduce-overhead')` can deliver up to {graph_speedup:.2f}x speedup."
        )
    else:
        findings.append(
            f"Execution is tensor-arithmetic bound ({model_arithmetic_floor_seconds * 1e3:.2f} ms > {total_launch_floor * 1e3:.2f} ms launch floor). Dispatch overhead is hidden."
        )

    if (
        measured_latency_seconds is not None
        and measured_latency_seconds > total_launch_floor
        and is_launch_bound
    ):
        findings.append(
            f"Empirical latency ({measured_latency_seconds * 1e3:.2f} ms) closely correlates with host launch tax rather than memory bandwidth."
        )

    return KernelLaunchAnalysis(
        num_kernels=num_kernels,
        launch_overhead_seconds=launch_overhead_seconds,
        total_launch_floor_seconds=total_launch_floor,
        model_arithmetic_floor_seconds=model_arithmetic_floor_seconds,
        effective_lower_bound_seconds=effective_floor,
        is_launch_bound=is_launch_bound,
        launch_to_arithmetic_ratio=ratio,
        cuda_graph_potential_speedup=graph_speedup,
        measured_latency_seconds=measured_latency_seconds,
        findings=tuple(findings),
    )
