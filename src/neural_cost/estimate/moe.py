"""Mixture-of-Experts layer cost."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class MoECostEstimate:
    """Theoretical cost and memory traffic breakdown for a Mixture-of-Experts layer."""

    total_flops: int
    router_flops: int
    expert_flops: int
    combine_flops: int
    total_parameters: int
    active_parameters: int
    expected_loaded_experts: float
    parameter_bytes: int
    active_parameter_bytes: int
    compulsory_param_read_bytes: int
    token_read_bytes: int
    token_write_bytes: int
    total_bytes: int
    arithmetic_intensity: float
    is_decode: bool


def estimate_moe(
    batch_size: int,
    seq_len: int,
    embed_dim: int,
    expert_hidden_dim: int,
    num_experts: int = 8,
    top_k: int = 2,
    shared_experts: int = 0,
    expert_type: str = "swiglu",
    dtype_bytes: int = 2,
    is_decode: bool = False,
) -> MoECostEstimate:
    """Model compute, parameter footprint, and compulsory traffic for an MoE layer.

    Parameters:
        batch_size: Batch dimension (number of independent sequences).
        seq_len: Sequence length (1 for decode, >1 for prefill).
        embed_dim: Model hidden dimension (e.g., 4096).
        expert_hidden_dim: Intermediate hidden dimension of each expert FFN (e.g., 14336).
        num_experts: Number of routed experts in the pool (e.g., 8, 64).
        top_k: Number of routed experts selected per token (e.g., 2, 8).
        shared_experts: Number of shared experts always executed for all tokens (e.g., DeepSeek).
        expert_type: 'swiglu' (3 linear projections) or 'mlp' (2 linear projections).
        dtype_bytes: Bytes per parameter and activation element (e.g., 2 for FP16/BF16).
        is_decode: If True, models token-by-token generation with probabilistic expert loading.
    """
    if batch_size <= 0 or seq_len <= 0 or embed_dim <= 0 or expert_hidden_dim <= 0:
        raise ValueError(
            "batch_size, seq_len, embed_dim and expert_hidden_dim must be positive, got "
            f"{batch_size}, {seq_len}, {embed_dim}, {expert_hidden_dim}"
        )
    if num_experts <= 0 or top_k <= 0 or top_k > num_experts:
        raise ValueError(
            f"invalid experts configuration: {num_experts=}, {top_k=}; both must be positive "
            "and top_k at most num_experts"
        )
    if shared_experts < 0:
        raise ValueError(f"shared_experts must be non-negative, got {shared_experts}")
    if dtype_bytes <= 0:
        raise ValueError(
            f"dtype_bytes must be positive (4 for float32, 2 for bfloat16), got {dtype_bytes}"
        )

    n_tokens = batch_size * seq_len
    norm_type = expert_type.lower()
    if norm_type == "swiglu":
        single_expert_params = 3 * embed_dim * expert_hidden_dim
        single_expert_flops = 6 * embed_dim * expert_hidden_dim + 3 * expert_hidden_dim
    else:
        single_expert_params = 2 * embed_dim * expert_hidden_dim
        single_expert_flops = 4 * embed_dim * expert_hidden_dim + 1 * expert_hidden_dim

    router_params = embed_dim * num_experts
    total_experts = num_experts + shared_experts
    total_params = router_params + total_experts * single_expert_params
    total_param_bytes = total_params * dtype_bytes

    active_params_per_token = router_params + (top_k + shared_experts) * single_expert_params
    active_param_bytes = active_params_per_token * dtype_bytes

    router_flops = 2 * n_tokens * embed_dim * num_experts
    expert_flops = n_tokens * (top_k + shared_experts) * single_expert_flops
    combine_flops = n_tokens * top_k * embed_dim
    total_flops = router_flops + expert_flops + combine_flops

    if is_decode:
        # Over n_tokens, probability an expert is never selected:
        p_not_picked = (1.0 - (top_k / num_experts)) ** n_tokens if num_experts > 0 else 0.0
        expected_loaded = num_experts * (1.0 - p_not_picked)
        compulsory_param_bytes = int(
            (router_params + (expected_loaded + shared_experts) * single_expert_params)
            * dtype_bytes
        )
    else:
        expected_loaded = float(num_experts)
        compulsory_param_bytes = total_param_bytes

    token_read_bytes = n_tokens * embed_dim * dtype_bytes
    token_write_bytes = n_tokens * embed_dim * dtype_bytes
    total_bytes = token_read_bytes + compulsory_param_bytes + token_write_bytes
    arithmetic_intensity = total_flops / total_bytes if total_bytes > 0 else 0.0

    return MoECostEstimate(
        total_flops=total_flops,
        router_flops=router_flops,
        expert_flops=expert_flops,
        combine_flops=combine_flops,
        total_parameters=total_params,
        active_parameters=active_params_per_token,
        expected_loaded_experts=expected_loaded,
        parameter_bytes=total_param_bytes,
        active_parameter_bytes=active_param_bytes,
        compulsory_param_read_bytes=compulsory_param_bytes,
        token_read_bytes=token_read_bytes,
        token_write_bytes=token_write_bytes,
        total_bytes=total_bytes,
        arithmetic_intensity=arithmetic_intensity,
        is_decode=is_decode,
    )
