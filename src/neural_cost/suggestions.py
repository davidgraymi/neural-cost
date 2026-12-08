"""Turn a gap analysis into specific, quantified suggestions.

Findings say what a report shows ("memory-bound"); suggestions say what to
try and roughly what it would buy. Each rule reads numbers the report already
has (per-operation bytes and FLOPs, the fusion model, the hardware peaks, the
kernel count and the measured time) and estimates the time after the change.

Suggestions are hypotheses from the same roofline model as the findings. A
suggestion is kept only when it saves at least ``MIN_SAVING`` of its baseline
and ``MIN_OBSERVED_SAVING`` of the measured time, and suggestions are ranked
by the seconds they save. The rules and their
estimates are described in ``docs/explanation/suggestions.md``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .estimate.core import fusion_groups
from .operations import Operation, int_attr, numel

if TYPE_CHECKING:
    from .analysis import GapAnalysis

#: A suggestion must save at least this fraction of its baseline...
MIN_SAVING = 0.05

#: ...and at least this fraction of the measured time.
MIN_OBSERVED_SAVING = 0.01

#: Per-kernel launch cost assumed by the dispatch rule (seconds).
DEFAULT_LAUNCH_SECONDS = 5e-6

#: Dispatch must explain at least this fraction of the measured time.
DISPATCH_SHARE = 0.25

#: The batch rule does not suggest growing the batch by more than this factor.
MAX_BATCH_FACTOR = 256.0

_WEIGHT_KINDS = frozenset({"linear", "conv", "conv2d"})


@dataclass(frozen=True, slots=True)
class Suggestion:
    """One change to try, with its estimated payoff.

    Attributes:
        rule: Which rule made it: ``"fusion"``, ``"dispatch"``,
            ``"precision"`` or ``"batch"``.
        message: The suggestion as a sentence, with its numbers.
        baseline_seconds: The time the estimate starts from: the roofline
            bound, or the measured time for ``"dispatch"``.
        estimated_seconds: The estimated time after the change, for the same
            amount of work (for ``"batch"``, per original batch).
        operations: The operations the suggestion is about, if any.
    """

    rule: str
    message: str
    baseline_seconds: float
    estimated_seconds: float
    operations: tuple[str, ...] = ()

    @property
    def saving(self) -> float:
        """Fraction of ``baseline_seconds`` the change would save (0 to 1)."""
        if self.baseline_seconds <= 0:
            return 0.0
        return max(0.0, 1.0 - self.estimated_seconds / self.baseline_seconds)

    @property
    def saved_seconds(self) -> float:
        """Seconds the change would save: ``baseline_seconds - estimated_seconds``."""
        return max(0.0, self.baseline_seconds - self.estimated_seconds)

    @property
    def speedup(self) -> float:
        """``baseline_seconds / estimated_seconds``."""
        if self.estimated_seconds <= 0:
            return math.inf
        return self.baseline_seconds / self.estimated_seconds


def _ms(seconds: float) -> str:
    if seconds >= 1e-3:
        return f"{seconds * 1e3:.3f} ms"
    if seconds >= 1e-6:
        return f"{seconds * 1e6:.2f} µs"
    return f"{seconds * 1e9:.1f} ns"


def _mb(nbytes: float) -> str:
    for unit, scale in (("GB", 1e9), ("MB", 1e6), ("KB", 1e3)):
        if nbytes >= scale:
            return f"{nbytes / scale:.2f} {unit}"
    return f"{nbytes:.0f} B"


def _names(names: list[str], limit: int = 3) -> str:
    quoted = [f"`{name}`" for name in names[:limit]]
    if len(names) > limit:
        quoted.append(f"{len(names) - limit} more")
    return ", ".join(quoted)


def _fusion(gap: GapAnalysis, bandwidth: float, limit: int = 3) -> list[Suggestion]:
    """Fuse the chains with the most intermediate traffic."""
    fused = gap.fused_lower_bound_seconds
    if fused is None or fused >= gap.lower_bound_seconds:
        return []  # the bound already assumes fusion, or fusion can't lower it
    total_bytes = sum(layer.total_bytes for layer in gap.layer_analyses)
    suggestions = []
    for start, stop, eliminated in fusion_groups(gap.operations):
        memory = max(0.0, gap.bandwidth_bound_seconds - eliminated / bandwidth)
        estimated = max(gap.compute_bound_seconds, memory)
        names = [op.name for op in gap.operations[start:stop]]
        moved = sum(layer.total_bytes for layer in gap.layer_analyses[start:stop])
        share = moved / total_bytes if total_bytes else 0.0
        followers = len(names) - 1
        message = (
            f"`{names[0]}` and the {followers} operation{'s' if followers > 1 else ''} after it "
            f"({_names(names[1:])}) move {share:.0%} of the bytes. If they run as separate "
            f"kernels, fusing them would keep {_mb(eliminated)} of intermediates on chip and "
            f"lower the bound from {_ms(gap.lower_bound_seconds)} to about {_ms(estimated)}."
        )
        suggestions.append(
            Suggestion("fusion", message, gap.lower_bound_seconds, estimated, tuple(names))
        )
    suggestions.sort(key=lambda s: s.saved_seconds, reverse=True)
    return suggestions[:limit]


def _kernel_count(operations: tuple[Operation, ...]) -> int:
    return sum(max(1, int_attr(op, "repeat", 1)) for op in operations)


def _batch_size(gap: GapAnalysis) -> int | None:
    if gap.input_shapes and gap.input_shapes[0]:
        return gap.input_shapes[0][0]
    return None


def _dispatch(gap: GapAnalysis, launch_seconds: float) -> list[Suggestion]:
    """Collapse many small kernels when launches explain much of the time."""
    kernels = _kernel_count(gap.operations)
    observed = gap.observed_seconds
    dispatch = kernels * launch_seconds
    if kernels < 2 or dispatch > observed or dispatch < DISPATCH_SHARE * observed:
        # More launch time than measured time means launches don't each cost
        # ``launch_seconds`` here (a compiled program or a CUDA graph).
        return []
    estimated = max(gap.lower_bound_seconds, observed - (kernels - 1) * launch_seconds)
    batch = _batch_size(gap)
    at_batch = f"At batch size {batch} the" if batch is not None else "The"
    message = (
        f"{at_batch} workload looks dispatch-bound: {kernels} kernels × "
        f"{launch_seconds * 1e6:.0f} µs launch cost ≈ {dispatch / observed:.0%} of the "
        f"{_ms(observed)} measured. Compiling the whole step into one program (`jax.jit`, "
        f'`torch.compile(mode="reduce-overhead")` or CUDA graphs) or a larger batch could '
        f"bring it toward {_ms(estimated)}."
    )
    return [Suggestion("dispatch", message, observed, estimated)]


def _precision(gap: GapAnalysis, peak: float, bandwidth: float) -> list[Suggestion]:
    """Halve the traffic of fp32 tensors in a memory-bound workload."""
    if gap.bottleneck != "memory":
        return []
    total_bytes = sum(layer.total_bytes for layer in gap.layer_analyses)
    fp32 = [
        (op, layer)
        for op, layer in zip(gap.operations, gap.layer_analyses, strict=False)
        if op.dtype_bytes == 4
    ]
    fp32_bytes = sum(layer.total_bytes for _, layer in fp32)
    if not total_bytes or not fp32_bytes:
        return []
    fraction = fp32_bytes / total_bytes
    memory = gap.bandwidth_bound_seconds * (1.0 - fraction / 2)
    estimated = max(gap.compute_bound_seconds, memory)
    weights = sum(_weight_bytes(op) for op, _ in fp32)
    what = (
        f"including {_mb(weights)} of weights" if weights else "activations and outputs in 4 bytes"
    )
    message = (
        f"Operations moving {fraction:.0%} of the bytes are fp32 ({what}) and the workload is "
        f"memory-bound; bf16 or fp16 would halve that traffic, lowering the bound from "
        f"{_ms(gap.lower_bound_seconds)} to about {_ms(estimated)}. Check accuracy first."
    )
    return [Suggestion("precision", message, gap.lower_bound_seconds, estimated)]


def _weight_bytes(op: Operation) -> int:
    """Parameter bytes one execution reads: declared, or the weight operand of a layer."""
    declared = int_attr(op, "parameter_bytes", 0)
    operand = (
        numel(op.inputs[1]) * op.dtype_bytes
        if op.kind in _WEIGHT_KINDS and len(op.inputs) >= 2
        else 0
    )
    return max(declared, operand) * max(1, int_attr(op, "repeat", 1))


def _batch(gap: GapAnalysis, peak: float, bandwidth: float) -> list[Suggestion]:
    """Grow the batch until weight reuse lifts intensity to the ridge point.

    Weight traffic ``W`` is read once per call; FLOPs ``F`` and the other
    traffic ``A`` scale with the batch. A batch ``k`` times larger has
    intensity ``kF / (W + kA)``, which reaches the ridge ``R`` at
    ``k = RW / (F − RA)`` when ``F > RA``.
    """
    if gap.bottleneck != "memory" or not gap.layer_analyses:
        return []
    flops = sum(layer.flops for layer in gap.layer_analyses)
    total = sum(layer.total_bytes for layer in gap.layer_analyses)
    weights = min(total, sum(_weight_bytes(op) for op in gap.operations))
    other = total - weights
    ridge = peak / bandwidth
    if not weights or not total or flops <= ridge * other:
        return []  # intensity doesn't grow enough with batch to reach the ridge
    factor = ridge * weights / (flops - ridge * other)
    if factor <= 1.0 or factor > MAX_BATCH_FACTOR:
        return []
    baseline = max(flops / peak, total / bandwidth)
    # At the ridge, compute and memory time are equal: k·F / peak for k
    # batches, so F / peak per original batch.
    estimated = flops / peak
    batch = _batch_size(gap)
    target = (
        f"a batch of about {math.ceil(factor * batch)} (now {batch})"
        if batch is not None
        else f"a batch about {factor:.1f}× larger"
    )
    message = (
        f"Arithmetic intensity is {flops / total:.1f} FLOP/B and the ridge is {ridge:.1f}; "
        f"{target} would cross it, since the {_mb(weights)} of weights are read once per "
        f"call. The bound per original batch would drop from {_ms(baseline)} to about "
        f"{_ms(estimated)}, at the cost of latency per call."
    )
    return [Suggestion("batch", message, baseline, estimated)]


def suggest(
    gap: GapAnalysis, launch_seconds: float = DEFAULT_LAUNCH_SECONDS
) -> tuple[Suggestion, ...]:
    """Suggest changes for a gap analysis, ranked by estimated saving.

    Needs the per-operation analysis (``analyze_gap(..., operations=ops)``)
    and the hardware; without them there is nothing to quantify and the
    result is empty.

    Args:
        gap: The analysis to read.
        launch_seconds: Per-kernel launch cost for the dispatch rule.

    Returns:
        The suggestions that save at least ``MIN_SAVING`` of their baseline
        and ``MIN_OBSERVED_SAVING`` of the measured time, most seconds saved
        first.
    """
    hardware = gap.hardware
    if hardware is None or not gap.operations or not gap.layer_analyses:
        return ()
    peak, bandwidth = hardware.peak_flops, hardware.memory_bandwidth
    if peak <= 0 or bandwidth <= 0:
        return ()
    candidates = [
        *_fusion(gap, bandwidth),
        *_dispatch(gap, launch_seconds),
        *_precision(gap, peak, bandwidth),
        *_batch(gap, peak, bandwidth),
    ]
    floor = MIN_OBSERVED_SAVING * gap.observed_seconds
    kept = [s for s in candidates if s.saving >= MIN_SAVING and s.saved_seconds >= floor]
    kept.sort(key=lambda s: s.saved_seconds, reverse=True)
    return tuple(kept)


__all__ = ["Suggestion", "suggest"]
