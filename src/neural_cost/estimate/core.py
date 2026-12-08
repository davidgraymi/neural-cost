"""Per-operation FLOP and compulsory-traffic estimates."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from math import prod

from .._links import OPERATIONS_REFERENCE_URL
from ..operations import Operation, int_attr, number_attr, numel


@dataclass(frozen=True, slots=True)
class CostEstimate:
    """Theoretical work and minimum tensor traffic for a workload.

    Attributes:
        flops: Floating-point operations.
        read_bytes: Minimum bytes read: every operation's inputs and parameters.
        write_bytes: Bytes written to memory.
        operations: The number of operations summed.
    """

    flops: int
    read_bytes: int
    write_bytes: int
    operations: int

    @property
    def total_bytes(self) -> int:
        """Bytes read plus bytes written."""
        return self.read_bytes + self.write_bytes

    @property
    def arithmetic_intensity(self) -> float:
        """FLOPs per byte of traffic; 0 when there is no traffic."""
        return self.flops / self.total_bytes if self.total_bytes else 0.0

    def __add__(self, other: CostEstimate) -> CostEstimate:
        return CostEstimate(
            self.flops + other.flops,
            self.read_bytes + other.read_bytes,
            self.write_bytes + other.write_bytes,
            self.operations + other.operations,
        )


def estimate_conv(operation: Operation) -> int:
    """FLOPs for an N-d (1-D, 2-D or 3-D), optionally transposed, convolution.

    Shapes are channels-first: input ``(N, C_in, *spatial)``, kernel
    ``(C_out, C_in / groups, *k)`` and output ``(N, C_out, *spatial_out)``.
    Adapters convert framework layouts (NHWC, HWIO, PyTorch's transposed
    ``(C_in, C_out / groups, *k)`` weights) to this one.

    A regular convolution does ``C_in / groups × prod(k)`` MACs per output
    element.  With ``attrs['transposed']`` every input element is scattered
    into ``C_out / groups × prod(k)`` outputs instead, the convention fvcore
    and ptflops use.  Stride, dilation and padding change only the spatial
    sizes, which the shapes already carry.
    """
    if len(operation.inputs) < 2:
        raise ValueError(
            f"conv operation {operation.name!r} requires input and kernel shapes; pass "
            "inputs=(data_shape, kernel_shape)"
        )
    data_shape, kernel_shape = operation.inputs[:2]
    output_shape = operation.output
    rank = len(kernel_shape)
    if rank not in {3, 4, 5} or len(data_shape) != rank or len(output_shape) != rank:
        raise ValueError(
            f"conv operation {operation.name!r} expects (N, C, *spatial) input/output and "
            "(C_out, C_in/groups, *k) kernel with 1 to 3 spatial dimensions, got input "
            f"{data_shape}, kernel {kernel_shape}, output {output_shape}; transpose "
            "channels-last shapes to channels-first"
        )
    groups = int_attr(operation, "groups", 1)
    if groups <= 0:
        raise ValueError("groups must be a positive integer")
    if data_shape[1] != kernel_shape[1] * groups or output_shape[1] != kernel_shape[0]:
        raise ValueError(
            f"conv operation {operation.name!r}: channel dimensions do not match (input "
            f"{data_shape}, kernel {kernel_shape}, output {output_shape}, groups={groups}); "
            "input channels must equal kernel_shape[1] * groups and output channels "
            "kernel_shape[0]"
        )
    if kernel_shape[0] % groups:
        raise ValueError(
            f"conv operation {operation.name!r}: output channels ({kernel_shape[0]}) must be "
            f"divisible by groups ({groups})"
        )
    taps = prod(kernel_shape[2:])
    if operation.attrs.get("transposed"):
        return 2 * numel(data_shape) * (kernel_shape[0] // groups) * taps
    return 2 * numel(output_shape) * kernel_shape[1] * taps


def estimate_conv2d(
    data: tuple[int, ...] | Operation,
    kernel: tuple[int, ...] | None = None,
    output: tuple[int, ...] | None = None,
    groups: int = 1,
) -> int:
    """Calculate FLOPs for 2D convolution with grouped and depthwise support.

    Accepts either an Operation instance or explicit (data, kernel, output, groups) shapes.
    Enforces the channel invariant: data[1] == kernel[1] * groups.
    """
    if isinstance(data, Operation):
        op = data
        if len(op.inputs) < 2:
            raise ValueError(
                f"conv2d operation {op.name!r} requires input and kernel shapes; pass "
                "inputs=(data_shape, kernel_shape)"
            )
        data_shape, kernel_shape = op.inputs[:2]
        output_shape = op.output
        groups_val = int_attr(op, "groups", groups)
    else:
        if kernel is None or output is None:
            raise ValueError(
                "explicit shapes require data, kernel, and output; pass all three, or pass an "
                "Operation instead"
            )
        data_shape = data
        kernel_shape = kernel
        output_shape = output
        groups_val = groups

    if len(data_shape) != 4 or len(kernel_shape) != 4 or len(output_shape) != 4:
        raise ValueError(
            "conv2d expects NCHW input, OIHW kernel, and NCHW output, got "
            f"{data_shape}, {kernel_shape}, {output_shape}; use kind='conv' for 1D or 3D"
        )
    if groups_val <= 0:
        raise ValueError("groups must be a positive integer")

    if data_shape[1] != kernel_shape[1] * groups_val or output_shape[1] != kernel_shape[0]:
        raise ValueError(
            f"conv2d channel dimensions do not match (input {data_shape}, kernel "
            f"{kernel_shape}, output {output_shape}, groups={groups_val}); input channels must "
            "equal kernel_shape[1] * groups and output channels kernel_shape[0]"
        )

    assert data_shape[1] == kernel_shape[1] * groups_val

    return 2 * numel(output_shape) * kernel_shape[1] * kernel_shape[2] * kernel_shape[3]


def _keys_at_or_before(start: int, stop: int, kv_len: int) -> int:
    """Sum of ``clamp(p + 1, 0, kv_len)`` for absolute positions ``start <= p < stop``.

    ``clamp(p + 1, 0, kv_len)`` counts the keys at positions ``0..p``.
    """
    total = 0
    # Positions 0 <= p < kv_len contribute p + 1.
    lo, hi = max(start, 0), min(stop, kv_len)
    if hi > lo:
        total += (lo + 1 + hi) * (hi - lo) // 2
    # Positions p >= kv_len see every key.
    lo = max(start, kv_len)
    if stop > lo:
        total += (stop - lo) * kv_len
    return total


def attention_visible_pairs(
    q_len: int,
    kv_len: int,
    *,
    causal: bool = False,
    window: int | None = None,
    q_offset: int | None = None,
) -> int:
    """Number of (query, key) pairs one head actually scores.

    Dense attention scores ``q_len × kv_len`` pairs.  With ``causal=True`` the
    query at absolute position ``p`` sees keys ``0..p``; with a sliding
    ``window`` of ``w`` it sees only keys ``p-w+1..p``.  ``q_offset`` is the
    absolute position of the first query.  The default, ``kv_len - q_len``,
    aligns queries to the end of the keys (FlashAttention, KV-cache decode);
    ``0`` is PyTorch ``scaled_dot_product_attention(is_causal=True)``'s
    top-left alignment.  The two agree when ``q_len == kv_len``.
    """
    if q_len < 0 or kv_len < 0:
        raise ValueError("q_len and kv_len must be non-negative")
    if window is not None and window <= 0:
        raise ValueError("window must be a positive integer")
    if window is not None and not causal:
        raise ValueError("window requires causal=True; sliding-window attention is causal")
    if not causal:
        return q_len * kv_len
    offset = kv_len - q_len if q_offset is None else q_offset
    start, stop = offset, offset + q_len
    visible = _keys_at_or_before(start, stop, kv_len)
    if window is not None:
        visible -= _keys_at_or_before(start - window, stop - window, kv_len)
    return visible


def attention_flop_parts(operation: Operation) -> tuple[int, int, int]:
    """Split multi-head attention FLOPs into (projections, QKᵀ + AV, softmax).

    With ``L`` queries, ``S`` keys and ``P`` scored pairs per head
    (``L × S`` unless masked, see ``attention_visible_pairs``):

    Projections: Q and output over B·L tokens, K and V over B·S tokens,
    each 2 × D × proj_dim per token.
    Scores and weighted sum: 2 × (2 × B·H·P × head_dim).
    Softmax: 5 × B·H·P.

    Optional attrs: ``kv_len`` (default ``seq_len``), ``causal``, ``window``
    (sliding-window size, requires ``causal``) and ``q_offset``.  Masked pairs
    are not useful work, so they are excluded; fused kernels such as
    FlashAttention skip them too.
    """
    if len(operation.output) >= 4:
        b = operation.output[0]
        num_heads = int_attr(operation, "num_heads", operation.output[1])
        seq_len = int_attr(operation, "seq_len", operation.output[2])
        head_dim = int_attr(operation, "head_dim", operation.output[3])
        d = num_heads * head_dim
        b_t = b * seq_len
    elif len(operation.output) >= 2:
        b_t = prod(operation.output[:-1])  # batch * seq combined
        d = operation.output[-1]
        num_heads = int_attr(operation, "num_heads", 1)
        head_dim = int_attr(operation, "head_dim", d // max(num_heads, 1))
        seq_len = int_attr(operation, "seq_len", operation.output[-2])
    else:
        b_t, d, num_heads, head_dim, seq_len = (
            1,
            numel(operation.output),
            1,
            numel(operation.output),
            1,
        )

    include_projections = bool(operation.attrs.get("include_projections", True))
    # ``proj_dim`` is the projected width (num_heads × key_dim); it differs from the
    # model width when, e.g., Keras MultiHeadAttention uses key_dim != D / num_heads.
    proj_dim = int_attr(operation, "proj_dim", d)
    attrs = operation.attrs
    kv_len = int_attr(operation, "kv_len", seq_len)
    window = attrs.get("window")
    q_offset = attrs.get("q_offset")
    batch = b_t // seq_len if seq_len else 0
    pairs = batch * attention_visible_pairs(
        seq_len,
        kv_len,
        causal=bool(attrs.get("causal", False)),
        window=None if window is None else int_attr(operation, "window"),
        q_offset=None if q_offset is None else int_attr(operation, "q_offset"),
    )
    kv_tokens = batch * kv_len
    proj_flops = 2 * 2 * (b_t + kv_tokens) * d * proj_dim if include_projections else 0
    attn_flops = 4 * num_heads * pairs * head_dim
    softmax_flops = 5 * num_heads * pairs
    return proj_flops, attn_flops, softmax_flops


def estimate_operation(operation: Operation) -> CostEstimate:
    """Estimate FLOPs and compulsory tensor I/O for one operation.

    The estimate intentionally models useful work and compulsory traffic, not
    cache misses, workspace, fusion, or allocator effects.  Those differences
    become visible in ``neural_cost.analyze_gap``.
    """
    input_bytes = sum(numel(shape) for shape in operation.inputs) * operation.dtype_bytes
    parameter_bytes = int_attr(operation, "parameter_bytes", 0)
    if operation.kind in {"matmul", "linear", "conv2d", "conv"} and len(operation.inputs) >= 2:
        # The weight is already an input; only extra parameters (e.g. bias) add traffic.
        weight_bytes = numel(operation.inputs[1]) * operation.dtype_bytes
        parameter_bytes = max(0, parameter_bytes - weight_bytes)
    elif operation.kind == "elementwise":
        parameter_bytes = 0  # a bias/scale operand is already counted as an input
    read_bytes = input_bytes + parameter_bytes
    write_bytes = numel(operation.output) * operation.dtype_bytes
    kind = operation.kind

    if kind in {"matmul", "linear"} and "flops" in operation.attrs:
        # Adapters that understand general contractions (e.g. JAX ``dot_general``
        # with batch and multi-axis contracting dimensions) supply exact FLOPs.
        flops = int_attr(operation, "flops")
    elif kind in {"matmul", "linear"}:
        if len(operation.inputs) < 2:
            raise ValueError(
                f"{kind} operation {operation.name!r} requires input and weight shapes; pass "
                "inputs=((..., M, K), (K, N))"
            )
        left, right = operation.inputs[:2]
        if len(left) < 2 or len(right) != 2:
            raise ValueError(
                f"{kind} operation {operation.name!r} expects [..., M, K] and [K, N] shapes, "
                f"got {left} and {right}; for a batched weight set attrs['flops'] explicitly"
            )
        if left[-1] != right[0]:
            raise ValueError(
                f"{kind} operation {operation.name!r}: inner dimensions do not match ({left} @ "
                f"{right}); the last input dimension must equal the weight's first"
            )
        flops = 2 * prod(left[:-1]) * right[0] * right[1]
    elif kind == "conv2d":
        flops = estimate_conv2d(operation)
    elif kind == "conv":
        flops = estimate_conv(operation)
    elif kind == "elementwise":
        flops = int(number_attr(operation, "flops_per_element", 1) * numel(operation.output))
    elif kind == "custom":
        if "flops" not in operation.attrs:
            raise ValueError(
                f"custom operation {operation.name!r} requires attrs['flops']; e.g. "
                "Operation(..., kind='custom', attrs={'flops': 1_000_000})"
            )
        flops = int_attr(operation, "flops")
    elif kind == "softmax" or kind in {"layernorm", "batchnorm"}:
        flops = 5 * numel(operation.output)
    elif kind == "rmsnorm":
        flops = 3 * numel(operation.output)
    elif kind == "swiglu":
        per_element = number_attr(operation, "flops_per_element", 3)
        flops = int_attr(operation, "flops", per_element * numel(operation.output))
    elif kind == "embedding":
        # Embedding lookup: no multiply-accumulate FLOPs, just one read per token.
        # output shape is (batch, seq_len, embed_dim) or (N, embed_dim).
        flops = numel(operation.output)  # 1 FLOP/element as a nominal indexing cost
    elif kind == "attention":
        flops = sum(attention_flop_parts(operation))
    elif kind in {"gather", "scatter"}:
        flops, read_bytes, write_bytes = _indexed_traffic(operation)
    elif kind == "pooling":
        kernel_size = operation.attrs.get("kernel_size")
        if not isinstance(kernel_size, tuple) or not 1 <= len(kernel_size) <= 3:
            raise ValueError(
                f"pooling operation {operation.name!r} requires attrs['kernel_size'] as a tuple "
                "of 1 to 3 sizes, e.g. {'kernel_size': (2, 2)}"
            )
        flops = numel(operation.output) * prod(kernel_size)
    elif kind == "moe":
        # Mixture-of-Experts layer
        out_shape = operation.output
        embed_dim = out_shape[-1]
        n_tokens = numel(out_shape[:-1]) if len(out_shape) > 1 else 1

        num_experts = int_attr(operation, "num_experts", 8)
        top_k = int_attr(operation, "top_k", 2)
        expert_hidden_dim = int_attr(operation, "expert_hidden_dim", 4 * embed_dim)
        shared_experts = int_attr(operation, "shared_experts", 0)
        expert_type = str(operation.attrs.get("expert_type", "swiglu")).lower()
        is_decode = bool(operation.attrs.get("is_decode", False))

        if num_experts <= 0 or top_k <= 0 or top_k > num_experts:
            raise ValueError(
                f"invalid experts configuration: {num_experts=}, {top_k=}; both must be positive "
                "and top_k at most num_experts"
            )

        # Router: Linear projection from embed_dim to num_experts
        router_flops = 2 * n_tokens * embed_dim * num_experts
        router_params = embed_dim * num_experts

        # Single expert parameter & FLOP count
        if expert_type == "swiglu":
            # Gate (D -> H), Up (D -> H), Down (H -> D)
            single_expert_params = 3 * embed_dim * expert_hidden_dim
            single_expert_flops = 6 * embed_dim * expert_hidden_dim + 3 * expert_hidden_dim
        else:
            # Standard MLP: Up (D -> H), Down (H -> D)
            single_expert_params = 2 * embed_dim * expert_hidden_dim
            single_expert_flops = 4 * embed_dim * expert_hidden_dim + 1 * expert_hidden_dim

        active_per_token = top_k + shared_experts
        expert_flops = n_tokens * active_per_token * single_expert_flops
        combine_flops = n_tokens * top_k * embed_dim
        flops = router_flops + expert_flops + combine_flops

        total_experts = num_experts + shared_experts
        total_params = router_params + total_experts * single_expert_params

        if is_decode:
            # Under decode (token-by-token generation), model expected unique experts loaded
            p_not_picked = (1.0 - (top_k / num_experts)) ** n_tokens if num_experts > 0 else 0.0
            expected_loaded = num_experts * (1.0 - p_not_picked)
            loaded_params = int(
                router_params + (expected_loaded + shared_experts) * single_expert_params
            )
            compulsory_param_bytes = loaded_params * operation.dtype_bytes
        else:
            compulsory_param_bytes = int_attr(
                operation, "parameter_bytes", total_params * operation.dtype_bytes
            )

        # Override read_bytes to incorporate compulsory parameter traffic
        token_read_bytes = sum(numel(shape) for shape in operation.inputs) * operation.dtype_bytes
        read_bytes = token_read_bytes + compulsory_param_bytes
    elif kind == "paged_attention":
        out_shape = operation.output
        embed_dim = out_shape[-1]
        n_tokens = numel(out_shape[:-1]) if len(out_shape) > 1 else 1

        block_size = int_attr(operation, "block_size", 16)
        context_len = int_attr(operation, "context_len", int_attr(operation, "prompt_len", 128))
        num_heads = int_attr(operation, "num_heads", 8)
        num_kv_heads = int_attr(operation, "num_kv_heads", num_heads)
        head_dim = int_attr(operation, "head_dim", embed_dim // max(num_heads, 1))
        num_layers = int_attr(operation, "num_layers", 1)

        if block_size <= 0 or context_len <= 0:
            raise ValueError("block_size and context_len must be positive")

        attn_flops = 4 * n_tokens * context_len * (num_heads * head_dim) * num_layers
        softmax_flops = 5 * n_tokens * num_heads * context_len * num_layers
        include_projections = bool(operation.attrs.get("include_projections", True))
        proj_flops = (
            4 * 2 * n_tokens * embed_dim * embed_dim * num_layers if include_projections else 0
        )
        flops = attn_flops + softmax_flops + proj_flops

        num_blocks = (context_len + block_size - 1) // block_size
        kv_head_dim = num_kv_heads * head_dim
        allocated_kv_bytes = (
            n_tokens
            * num_blocks
            * block_size
            * 2
            * kv_head_dim
            * num_layers
            * operation.dtype_bytes
        )
        block_table_bytes = n_tokens * num_blocks * 8

        token_read_bytes = sum(numel(shape) for shape in operation.inputs) * operation.dtype_bytes
        read_bytes = token_read_bytes + allocated_kv_bytes + block_table_bytes
        new_kv_write = n_tokens * 2 * kv_head_dim * num_layers * operation.dtype_bytes
        write_bytes = numel(operation.output) * operation.dtype_bytes + new_kv_write
    elif kind == "state_space_model":
        out_shape = operation.output
        embed_dim = out_shape[-1]
        n_tokens = numel(out_shape[:-1]) if len(out_shape) > 1 else 1

        state_dim = int_attr(operation, "state_dim", 16)
        expand_factor = int_attr(operation, "expand_factor", 2)
        conv_kernel_size = int_attr(operation, "conv_kernel_size", 4)
        num_layers = int_attr(operation, "num_layers", 1)
        is_decode = bool(operation.attrs.get("is_decode", False))

        d_in = expand_factor * embed_dim

        in_proj_flops = 2 * n_tokens * embed_dim * (2 * d_in) * num_layers
        conv_flops = 2 * n_tokens * d_in * conv_kernel_size * num_layers
        dt_rank = max(1, embed_dim // 16)
        delta_flops = 2 * n_tokens * (d_in * dt_rank + dt_rank * d_in) * num_layers
        bc_flops = 2 * 2 * n_tokens * d_in * state_dim * num_layers
        core_flops = 6 * n_tokens * d_in * state_dim * num_layers
        gate_flops = n_tokens * d_in * num_layers
        out_proj_flops = 2 * n_tokens * d_in * embed_dim * num_layers

        flops = (
            in_proj_flops
            + conv_flops
            + delta_flops
            + bc_flops
            + core_flops
            + gate_flops
            + out_proj_flops
        )

        in_proj_params = embed_dim * (2 * d_in)
        conv_params = d_in * conv_kernel_size
        delta_params = d_in * dt_rank + dt_rank * d_in
        bc_params = 2 * d_in * state_dim
        out_proj_params = d_in * embed_dim
        total_params = (
            in_proj_params + conv_params + delta_params + bc_params + out_proj_params
        ) * num_layers

        batch_size = n_tokens if is_decode else (out_shape[0] if len(out_shape) > 1 else 1)
        state_bytes = batch_size * d_in * state_dim * operation.dtype_bytes * num_layers
        token_bytes = sum(numel(shape) for shape in operation.inputs) * operation.dtype_bytes
        param_bytes = total_params * operation.dtype_bytes

        if is_decode:
            read_bytes = token_bytes + param_bytes + state_bytes
            write_bytes = numel(operation.output) * operation.dtype_bytes + state_bytes
        else:
            read_bytes = token_bytes + param_bytes
            write_bytes = numel(operation.output) * operation.dtype_bytes
    else:  # Defensive in case a caller bypasses static typing.
        raise ValueError(
            f"unsupported operation kind: {kind}; use kind='custom' with attrs['flops'] "
            f"(supported kinds: {OPERATIONS_REFERENCE_URL})"
        )
    # ``repeat`` models an operation executed N times, e.g. the body of a
    # ``lax.scan`` over a sequence.  Each iteration is a separate kernel.
    repeat = int_attr(operation, "repeat", 1)
    if repeat < 1:
        raise ValueError(
            f"operation {operation.name!r}: attrs['repeat'] must be a positive integer, got {repeat}"
        )
    return CostEstimate(flops * repeat, read_bytes * repeat, write_bytes * repeat, repeat)


def _indexed_traffic(operation: Operation) -> tuple[int, int, int]:
    """Return ``(flops, read_bytes, write_bytes)`` for a gather or scatter.

    Only the touched elements count as compulsory traffic, never the whole
    operand: a gather of 3 rows from a 1M-row table reads 3 rows.

    ``gather``: ``inputs = (operand, indices)``; reads the gathered slices
    (the output size) plus the indices, writes the output.  ``dynamic_slice``
    and ``slice`` are gathers with scalar or no indices.

    ``scatter``: ``inputs = (operand, indices, updates)``; XLA updates the
    operand buffer in place, so it reads the updates and indices and writes
    one update-sized region.  With ``attrs['combine']`` (scatter-add/mul/min/
    max) the touched operand region is also read and one FLOP per update
    element is counted.  ``dynamic_update_slice`` is a scatter without combine.

    ``attrs['index_bytes']`` is the total size of the index operands in bytes
    (default: the ``indices`` shape at 4 bytes per element).
    """
    dtype = operation.dtype_bytes
    inputs = operation.inputs
    if operation.kind == "gather":
        if not inputs:
            raise ValueError(
                f"gather operation {operation.name!r} requires at least the operand shape; pass "
                "inputs=(operand_shape, indices_shape)"
            )
        default_index = numel(inputs[1]) * 4 if len(inputs) > 1 else 0
        index_bytes = int_attr(operation, "index_bytes", default_index)
        moved = numel(operation.output) * dtype
        return 0, moved + index_bytes, moved
    if len(inputs) < 3:
        raise ValueError(
            f"scatter operation {operation.name!r} requires (operand, indices, updates) shapes "
            f"in inputs, got {len(inputs)}"
        )
    index_bytes = int_attr(operation, "index_bytes", numel(inputs[1]) * 4)
    updated = numel(inputs[2]) * dtype
    combine = bool(operation.attrs.get("combine", False))
    flops = numel(inputs[2]) if combine else 0
    read = updated + index_bytes + (updated if combine else 0)
    return flops, read, updated


def estimate_operations(operations: Iterable[Operation]) -> CostEstimate:
    """Aggregate theoretical cost for an iterable of operations.

    Args:
        operations: Portable operations, from an adapter or built by hand.

    Returns:
        The total FLOPs and minimum tensor reads and writes, which depend
        only on the shapes.
    """
    total = CostEstimate(0, 0, 0, 0)
    for operation in operations:
        total += estimate_operation(operation)
    return total


@dataclass(frozen=True, slots=True)
class FusedCostEstimate:
    """Cost estimate accounting for compiler operator fusion."""

    unfused: CostEstimate
    fused_read_bytes: int
    fused_write_bytes: int
    eliminated_bytes: int
    fused_groups_count: int

    @property
    def flops(self) -> int:
        """FLOPs, unchanged by fusion."""
        return self.unfused.flops

    @property
    def read_bytes(self) -> int:
        """Bytes read after fusion."""
        return self.fused_read_bytes

    @property
    def write_bytes(self) -> int:
        """Bytes written after fusion."""
        return self.fused_write_bytes

    @property
    def operations(self) -> int:
        """Number of operations before fusion."""
        return self.unfused.operations

    @property
    def total_bytes(self) -> int:
        """Bytes read plus bytes written after fusion."""
        return self.fused_read_bytes + self.fused_write_bytes

    @property
    def arithmetic_intensity(self) -> float:
        """FLOPs per byte of fused traffic; 0 when there is no traffic."""
        return self.flops / self.total_bytes if self.total_bytes else 0.0

    @property
    def traffic_reduction_ratio(self) -> float:
        """Fraction of the unfused traffic that fusion removes."""
        return self.eliminated_bytes / self.unfused.total_bytes if self.unfused.total_bytes else 0.0


_FUSIBLE_CONSUMER_KINDS = {
    "elementwise",
    "softmax",
    "layernorm",
    "rmsnorm",
    "batchnorm",
    "pooling",
    "swiglu",
}


def fusion_groups(operations: Iterable[Operation]) -> tuple[tuple[int, int, int], ...]:
    """Find the producer-consumer chains ``estimate_fused_operations`` assumes fused.

    Args:
        operations: Operations in execution order.

    Returns:
        One ``(start, stop, eliminated_bytes)`` per chain: the operations
        ``operations[start:stop]`` run as one kernel, and ``eliminated_bytes``
        is the intermediate traffic (each intermediate written once and read
        once) that fusion keeps on chip.
    """
    op_list = list(operations)
    groups: list[tuple[int, int, int]] = []
    i = 0
    while i < len(op_list):
        last_out_shape = op_list[i].output
        last_dtype = op_list[i].dtype_bytes
        eliminated = 0
        j = i + 1
        while j < len(op_list):
            next_op = op_list[j]
            if not (
                next_op.kind in _FUSIBLE_CONSUMER_KINDS
                and next_op.inputs
                and next_op.inputs[0] == last_out_shape
            ):
                break
            eliminated += 2 * numel(last_out_shape) * min(last_dtype, next_op.dtype_bytes)
            last_out_shape = next_op.output
            last_dtype = next_op.dtype_bytes
            j += 1
        if j > i + 1:
            groups.append((i, j, eliminated))
            i = j
        else:
            i += 1
    return tuple(groups)


def estimate_fused_operations(operations: Iterable[Operation]) -> FusedCostEstimate:
    """Estimate theoretical work and reduced tensor traffic under operator fusion.

    Identifies producer-consumer patterns (such as linear/conv2d followed by
    elementwise, normalization, or pooling layers) that modern optimizing
    compilers (e.g., PyTorch Inductor, JAX/XLA) fuse into single kernels,
    eliminating intermediate DRAM roundtrips.
    """
    op_list = list(operations)
    unfused = estimate_operations(op_list)
    if not op_list:
        return FusedCostEstimate(unfused, 0, 0, 0, 0)

    groups = fusion_groups(op_list)
    # Each intermediate is written once and read once.
    eliminated_read_bytes = eliminated_write_bytes = sum(g[2] for g in groups) // 2
    fused_groups = len(groups)

    fused_read = max(0, unfused.read_bytes - eliminated_read_bytes)
    fused_write = max(0, unfused.write_bytes - eliminated_write_bytes)
    eliminated_total = eliminated_read_bytes + eliminated_write_bytes

    return FusedCostEstimate(
        unfused=unfused,
        fused_read_bytes=fused_read,
        fused_write_bytes=fused_write,
        eliminated_bytes=eliminated_total,
        fused_groups_count=fused_groups,
    )


def estimate_adamw_traffic(num_parameters: int, dtype_bytes: int = 4) -> int:
    """Model DRAM traffic for an AdamW optimizer step across model parameters.

    For parameter count P:
      Reads:  Parameter (P), Gradient (P), First Moment (P), Second Moment (P) = 4P
      Writes: Updated Parameter (P), First Moment (P), Second Moment (P)       = 3P
      Total DRAM bytes: (4P + 3P) * dtype_bytes = 7 * P * dtype_bytes.
    """
    return 7 * int(num_parameters) * int(dtype_bytes)
