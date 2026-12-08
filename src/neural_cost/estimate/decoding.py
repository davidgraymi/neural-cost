"""LLM decoding costs: speculative decoding, paged attention and continuous batching."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from ..hardware import HardwareSpec
from .core import CostEstimate


@dataclass(frozen=True, slots=True)
class SpeculativeCostEstimate:
    """Theoretical cost, speedup, and acceptance threshold for speculative decoding."""

    gamma: int
    acceptance_rate: float
    expected_tokens_per_step: float
    draft_decode_flops: int
    target_verify_flops: int
    total_step_flops: int
    draft_decode_bytes: int
    target_verify_bytes: int
    total_step_bytes: int
    baseline_target_flops: int
    baseline_target_bytes: int
    speedup_flops: float
    speedup_bytes: float
    breakeven_acceptance_rate_bytes: float
    breakeven_acceptance_rate_flops: float
    # Conditional acceptance probability of each draft position given all earlier
    # positions were accepted; acceptance_rate is its uniform-alpha equivalent.
    acceptance_profile: tuple[float, ...] = ()


AcceptanceRate = float | Sequence[float]


def _acceptance_profile(gamma: int, acceptance: AcceptanceRate) -> tuple[float, ...]:
    """Normalize a scalar alpha or per-position probabilities to a length-gamma profile."""
    if isinstance(acceptance, (int, float)):
        if not (0.0 <= acceptance <= 1.0):
            raise ValueError("acceptance_rate must be between 0.0 and 1.0")
        return (float(acceptance),) * max(gamma, 0)
    profile = tuple(float(a) for a in acceptance)
    if len(profile) != gamma:
        raise ValueError(
            f"acceptance profile has {len(profile)} positions but gamma is {gamma}; give one "
            "acceptance rate per draft position, or a single float"
        )
    if any(not (0.0 <= a <= 1.0) for a in profile):
        raise ValueError("acceptance probabilities must be between 0.0 and 1.0")
    return profile


def _expected_speculative_tokens(gamma: int, alpha: AcceptanceRate) -> float:
    """Expected accepted + bonus tokens per cycle: E[N] = 1 + sum_k prod_{i<=k} alpha_i.

    A scalar alpha gives the i.i.d. closed form (1 - alpha^(gamma + 1)) / (1 - alpha)
    (Leviathan et al. 2023). A sequence gives each position's acceptance probability
    conditional on all earlier drafts being accepted. Because E[N] depends only on
    the probability that the first k drafts survive, this is exact for any
    correlation between positions, not just independent ones.
    """
    if gamma <= 0:
        return 1.0
    if isinstance(alpha, (int, float)):
        alpha = max(0.0, min(1.0, float(alpha)))
        if abs(alpha - 1.0) < 1e-9:
            return float(1 + gamma)
        return (1.0 - (alpha ** (gamma + 1))) / (1.0 - alpha)
    expected, survival = 1.0, 1.0
    for a in _acceptance_profile(gamma, alpha):
        survival *= a
        expected += survival
    return expected


def _uniform_equivalent_alpha(gamma: int, acceptance: AcceptanceRate) -> float:
    """The scalar alpha whose i.i.d. E[N] matches this acceptance profile."""
    if isinstance(acceptance, (int, float)):
        return float(acceptance)
    e_tokens = _expected_speculative_tokens(gamma, acceptance)
    if e_tokens >= 1 + gamma - 1e-12:
        return 1.0
    return _find_breakeven_alpha(gamma, e_tokens)


def acceptance_profile_from_lengths(
    accepted_lengths: Iterable[int], gamma: int
) -> tuple[float, ...]:
    """Estimate per-position conditional acceptance from observed draft runs.

    Args:
        accepted_lengths: Number of draft tokens accepted in each verify cycle
            (0..gamma), e.g. from vLLM's spec-decode acceptance-length metrics.
        gamma: Speculation depth those cycles ran with.

    Returns:
        alpha_k = P(position k accepted | positions 1..k-1 accepted), k = 1..gamma.
        Positions never reached get 0.0.
    """
    if gamma <= 0:
        raise ValueError(f"gamma (speculation depth) must be at least 1, got {gamma}")
    lengths = list(accepted_lengths)
    if not lengths:
        raise ValueError(
            "accepted_lengths must not be empty; pass the accepted draft tokens of each "
            "verification step"
        )
    if any(n < 0 or n > gamma for n in lengths):
        raise ValueError(f"accepted lengths must be between 0 and gamma ({gamma})")
    profile: list[float] = []
    for k in range(1, gamma + 1):
        reached = sum(1 for n in lengths if n >= k - 1)
        accepted = sum(1 for n in lengths if n >= k)
        profile.append(accepted / reached if reached else 0.0)
    return tuple(profile)


def _find_breakeven_alpha(gamma: int, cost_ratio: float) -> float:
    """Solve for alpha* in [0, 1] where E[N(alpha*)] == cost_ratio.

    If cost_ratio <= 1.0, breakeven is 0.0 (always beneficial).
    If cost_ratio > 1 + gamma, breakeven is unattainable (returns inf).
    """
    if cost_ratio <= 1.0:
        return 0.0
    max_tokens = float(1 + gamma)
    if cost_ratio > max_tokens:
        return float("inf")

    low, high = 0.0, 1.0
    for _ in range(30):
        mid = (low + high) / 2.0
        val = _expected_speculative_tokens(gamma, mid)
        if val < cost_ratio:
            low = mid
        else:
            high = mid
    return (low + high) / 2.0


def estimate_speculative_decoding(
    draft_decode_cost: CostEstimate,
    target_verify_cost: CostEstimate,
    target_decode_cost: CostEstimate,
    gamma: int = 4,
    acceptance_rate: AcceptanceRate = 0.7,
) -> SpeculativeCostEstimate:
    """Estimate speculative decoding compute, memory traffic, and breakeven acceptance rate.

    Args:
        draft_decode_cost: Cost of generating 1 token autoregressively with draft model.
        target_verify_cost: Cost of parallel verification of gamma tokens in target model.
        target_decode_cost: Cost of generating 1 token autoregressively with target model (baseline).
        gamma: Lookahead speculation depth (number of candidate tokens proposed).
        acceptance_rate: Probability alpha of accepting each draft token, or a
            length-gamma sequence of per-position probabilities conditional on all
            earlier drafts being accepted (see ``acceptance_profile_from_lengths``).
    """
    if gamma <= 0:
        raise ValueError(f"gamma (speculation depth) must be at least 1, got {gamma}")
    profile = _acceptance_profile(gamma, acceptance_rate)

    e_tokens = _expected_speculative_tokens(gamma, acceptance_rate)

    draft_total_flops = gamma * draft_decode_cost.flops
    total_step_flops = draft_total_flops + target_verify_cost.flops
    baseline_flops_for_e_tokens = int(e_tokens * target_decode_cost.flops)
    speedup_flops = (
        (e_tokens * target_decode_cost.flops) / total_step_flops if total_step_flops > 0 else 0.0
    )

    draft_total_bytes = gamma * draft_decode_cost.total_bytes
    total_step_bytes = draft_total_bytes + target_verify_cost.total_bytes
    baseline_bytes_for_e_tokens = int(e_tokens * target_decode_cost.total_bytes)
    speedup_bytes = (
        (e_tokens * target_decode_cost.total_bytes) / total_step_bytes
        if total_step_bytes > 0
        else 0.0
    )

    ratio_flops = (
        total_step_flops / target_decode_cost.flops
        if target_decode_cost.flops > 0
        else float("inf")
    )
    ratio_bytes = (
        total_step_bytes / target_decode_cost.total_bytes
        if target_decode_cost.total_bytes > 0
        else float("inf")
    )

    breakeven_flops = _find_breakeven_alpha(gamma, ratio_flops)
    breakeven_bytes = _find_breakeven_alpha(gamma, ratio_bytes)

    return SpeculativeCostEstimate(
        gamma=gamma,
        acceptance_rate=_uniform_equivalent_alpha(gamma, acceptance_rate),
        expected_tokens_per_step=e_tokens,
        draft_decode_flops=draft_total_flops,
        target_verify_flops=target_verify_cost.flops,
        total_step_flops=total_step_flops,
        draft_decode_bytes=draft_total_bytes,
        target_verify_bytes=target_verify_cost.total_bytes,
        total_step_bytes=total_step_bytes,
        baseline_target_flops=baseline_flops_for_e_tokens,
        baseline_target_bytes=baseline_bytes_for_e_tokens,
        speedup_flops=speedup_flops,
        speedup_bytes=speedup_bytes,
        breakeven_acceptance_rate_bytes=breakeven_bytes,
        breakeven_acceptance_rate_flops=breakeven_flops,
        acceptance_profile=profile,
    )


@dataclass(frozen=True, slots=True)
class PagedAttentionCostEstimate:
    """Theoretical cost, fragmentation, and memory metrics for PagedAttention."""

    total_flops: int
    compulsory_kv_bytes: int
    allocated_kv_bytes: int
    fragmentation_bytes: int
    fragmentation_ratio: float
    block_size: int
    total_blocks: int
    shared_prefix_blocks: int
    shared_saved_bytes: int
    block_table_bytes: int
    total_read_bytes: int
    total_write_bytes: int
    total_bytes: int
    arithmetic_intensity: float


def estimate_paged_attention(
    batch_size: int,
    context_lens: int | tuple[int, ...] | list[int],
    embed_dim: int,
    num_heads: int,
    num_kv_heads: int | None = None,
    block_size: int = 16,
    num_layers: int = 1,
    dtype_bytes: int = 2,
    shared_prefix_len: int = 0,
    include_projections: bool = True,
) -> PagedAttentionCostEstimate:
    """Calculate PagedAttention memory allocation, fragmentation, and traffic.

    Parameters:
        batch_size: Number of concurrent sequences.
        context_lens: Either a single integer context length (for uniform sequences)
                      or a tuple of context lengths per sequence.
        embed_dim: Total embedding dimension (e.g. 4096).
        num_heads: Number of Query attention heads.
        num_kv_heads: Number of Key/Value attention heads (for GQA/MQA). Defaults to num_heads.
        block_size: Number of tokens per physical block/page (typically 16 or 32).
        num_layers: Number of Transformer layers (default 1).
        dtype_bytes: Bytes per element (e.g., 2 for FP16/BF16, 1 for FP8).
        shared_prefix_len: Length of common system prompt/prefix shared across all sequences.
        include_projections: Whether to include QKV and output projection FLOPs.
    """
    if batch_size <= 0 or embed_dim <= 0 or num_heads <= 0 or block_size <= 0:
        raise ValueError("batch_size, embed_dim, num_heads, and block_size must be positive")
    if num_layers <= 0 or dtype_bytes <= 0:
        raise ValueError("num_layers and dtype_bytes must be positive")
    if shared_prefix_len < 0:
        raise ValueError(f"shared_prefix_len must be non-negative, got {shared_prefix_len}")

    if isinstance(context_lens, int):
        if context_lens <= 0:
            raise ValueError("context_lens must be positive")
        c_lens = [context_lens] * batch_size
    else:
        c_lens = list(context_lens)
        if len(c_lens) != batch_size:
            raise ValueError(
                f"expected {batch_size} context lengths, got {len(c_lens)}; give one per "
                "sequence in the batch, or a single int"
            )
        if any(cl <= 0 for cl in c_lens):
            raise ValueError("all context lengths must be positive")

    kv_heads = num_heads if num_kv_heads is None else int(num_kv_heads)
    if kv_heads <= 0 or kv_heads > num_heads:
        raise ValueError(f"invalid num_kv_heads={kv_heads}; must be between 1 and num_heads")

    head_dim = embed_dim // num_heads
    kv_head_dim = kv_heads * head_dim
    bytes_per_token_kv = 2 * kv_head_dim * num_layers * dtype_bytes
    block_bytes = block_size * bytes_per_token_kv

    # Calculate allocated blocks per sequence
    blocks_per_seq = [(cl + block_size - 1) // block_size for cl in c_lens]
    raw_total_blocks = sum(blocks_per_seq)

    # Prefix sharing (Prompt / System Prompt caching)
    shared_blocks = shared_prefix_len // block_size if shared_prefix_len > 0 else 0
    saved_blocks = (batch_size - 1) * shared_blocks if (shared_blocks > 0 and batch_size > 1) else 0
    effective_total_blocks = max(1, raw_total_blocks - saved_blocks)

    allocated_kv_bytes = effective_total_blocks * block_bytes
    shared_saved_bytes = saved_blocks * block_bytes

    # Compulsory KV bytes: exactly useful tokens across sequences
    raw_compulsory_kv = sum(cl * bytes_per_token_kv for cl in c_lens)
    saved_compulsory_tokens = (
        (batch_size - 1) * shared_prefix_len if (shared_prefix_len > 0 and batch_size > 1) else 0
    )
    compulsory_kv_bytes = max(0, raw_compulsory_kv - saved_compulsory_tokens * bytes_per_token_kv)

    fragmentation_bytes = max(0, allocated_kv_bytes - compulsory_kv_bytes)
    fragmentation_ratio = (
        fragmentation_bytes / allocated_kv_bytes if allocated_kv_bytes > 0 else 0.0
    )

    block_table_bytes = effective_total_blocks * 8

    total_tokens = batch_size
    attn_flops = 4 * sum(cl for cl in c_lens) * (num_heads * head_dim) * num_layers
    softmax_flops = 5 * sum(cl for cl in c_lens) * num_heads * num_layers
    proj_flops = (
        4 * 2 * total_tokens * embed_dim * embed_dim * num_layers if include_projections else 0
    )
    total_flops = attn_flops + softmax_flops + proj_flops

    q_read_bytes = total_tokens * embed_dim * dtype_bytes
    total_read_bytes = q_read_bytes + allocated_kv_bytes + block_table_bytes

    o_write_bytes = total_tokens * embed_dim * dtype_bytes
    new_kv_write_bytes = total_tokens * bytes_per_token_kv
    total_write_bytes = o_write_bytes + new_kv_write_bytes

    total_bytes = total_read_bytes + total_write_bytes
    arithmetic_intensity = total_flops / total_bytes if total_bytes > 0 else 0.0

    return PagedAttentionCostEstimate(
        total_flops=total_flops,
        compulsory_kv_bytes=compulsory_kv_bytes,
        allocated_kv_bytes=allocated_kv_bytes,
        fragmentation_bytes=fragmentation_bytes,
        fragmentation_ratio=fragmentation_ratio,
        block_size=block_size,
        total_blocks=effective_total_blocks,
        shared_prefix_blocks=shared_blocks,
        shared_saved_bytes=shared_saved_bytes,
        block_table_bytes=block_table_bytes,
        total_read_bytes=total_read_bytes,
        total_write_bytes=total_write_bytes,
        total_bytes=total_bytes,
        arithmetic_intensity=arithmetic_intensity,
    )


@dataclass(frozen=True, slots=True)
class ContinuousBatchIterationEstimate:
    """Theoretical compute, memory traffic, and operational regime for a continuous batching step."""

    num_decode_requests: int
    num_prefill_requests: int
    decode_tokens: int
    prefill_tokens: int
    total_tokens: int
    model_weight_bytes: int
    kv_cache_read_bytes: int
    kv_cache_write_bytes: int
    activation_bytes: int
    total_bytes: int
    total_flops: int
    decode_flops: int
    prefill_flops: int
    arithmetic_intensity: float
    is_compute_bound: bool
    hardware_lower_bound_seconds: float | None = None


def estimate_continuous_batch_iteration(
    decode_context_lens: tuple[int, ...] | list[int] = (),
    prefill_chunk_lens: tuple[int, ...] | list[int] = (),
    embed_dim: int = 4096,
    num_heads: int = 32,
    num_kv_heads: int | None = None,
    intermediate_dim: int | None = None,
    num_layers: int = 32,
    dtype_bytes: int = 2,
    hardware: HardwareSpec | None = None,
) -> ContinuousBatchIterationEstimate:
    """Model a single iteration of continuous batching with co-located prefill and decode.

    In continuous batching (e.g., Orca, vLLM, Sarathi-Serve):
    - Decode requests each execute 1 token step reading historical KV cache.
    - Chunked prefill requests process chunks of prompt tokens with high arithmetic intensity.
    - Model weights are read once per iteration from DRAM and amortized across all tokens.
    """
    n_decode = len(decode_context_lens)
    n_prefill = len(prefill_chunk_lens)
    if n_decode == 0 and n_prefill == 0:
        raise ValueError(
            "iteration must contain at least one decode or prefill request; pass "
            "decode_context_lens or prefill_chunk_lens"
        )
    if embed_dim <= 0 or num_heads <= 0 or num_layers <= 0 or dtype_bytes <= 0:
        raise ValueError(
            "embed_dim, num_heads, num_layers and dtype_bytes must be positive, got "
            f"{embed_dim}, {num_heads}, {num_layers}, {dtype_bytes}"
        )

    kv_heads = num_heads if num_kv_heads is None else int(num_kv_heads)
    h_dim = intermediate_dim if intermediate_dim is not None else int(2.7 * embed_dim)
    head_dim = embed_dim // num_heads

    decode_tokens = n_decode
    prefill_tokens = sum(prefill_chunk_lens)
    total_tokens = decode_tokens + prefill_tokens

    # Standard Llama-style SwiGLU block params:
    attn_params_per_layer = embed_dim * embed_dim * 2 + 2 * embed_dim * (kv_heads * head_dim)
    ffn_params_per_layer = 3 * embed_dim * h_dim
    norm_params_per_layer = 2 * embed_dim
    params_per_layer = attn_params_per_layer + ffn_params_per_layer + norm_params_per_layer
    total_model_params = num_layers * params_per_layer
    model_weight_bytes = total_model_params * dtype_bytes

    kv_bytes_per_token = 2 * (kv_heads * head_dim) * num_layers * dtype_bytes
    kv_cache_read_bytes = sum(cl * kv_bytes_per_token for cl in decode_context_lens)
    kv_cache_write_bytes = total_tokens * kv_bytes_per_token

    activation_bytes = 2 * total_tokens * embed_dim * dtype_bytes
    total_bytes = model_weight_bytes + kv_cache_read_bytes + kv_cache_write_bytes + activation_bytes

    linear_flops = 2 * total_tokens * total_model_params
    decode_attn_flops = (
        4 * sum(cl for cl in decode_context_lens) * (num_heads * head_dim) * num_layers
    )
    decode_flops = 2 * decode_tokens * total_model_params + decode_attn_flops

    prefill_attn_flops = (
        4 * sum(cl * cl for cl in prefill_chunk_lens) * (num_heads * head_dim) * num_layers
    )
    prefill_flops = 2 * prefill_tokens * total_model_params + prefill_attn_flops

    total_flops = linear_flops + decode_attn_flops + prefill_attn_flops
    arithmetic_intensity = total_flops / total_bytes if total_bytes > 0 else 0.0

    lower_bound_s = None
    if hardware is not None:
        t_comp = total_flops / hardware.peak_flops
        t_mem = total_bytes / hardware.memory_bandwidth
        lower_bound_s = max(t_comp, t_mem)
        is_compute_bound = t_comp >= t_mem
    else:
        is_compute_bound = arithmetic_intensity >= 50.0

    return ContinuousBatchIterationEstimate(
        num_decode_requests=n_decode,
        num_prefill_requests=n_prefill,
        decode_tokens=decode_tokens,
        prefill_tokens=prefill_tokens,
        total_tokens=total_tokens,
        model_weight_bytes=model_weight_bytes,
        kv_cache_read_bytes=kv_cache_read_bytes,
        kv_cache_write_bytes=kv_cache_write_bytes,
        activation_bytes=activation_bytes,
        total_bytes=total_bytes,
        total_flops=total_flops,
        decode_flops=decode_flops,
        prefill_flops=prefill_flops,
        arithmetic_intensity=arithmetic_intensity,
        is_compute_bound=is_compute_bound,
        hardware_lower_bound_seconds=lower_bound_s,
    )
