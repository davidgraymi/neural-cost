"""Static cost profiles of the built-in architectures, shared by ``profile`` and ``audit``."""

from __future__ import annotations

import argparse
from typing import Any

from neural_cost.analysis import (
    analyze_paged_attention_gap,
)
from neural_cost.estimate import (
    estimate_moe,
    estimate_operation,
    estimate_paged_attention,
    estimate_ssm,
)
from neural_cost.operations import Operation


def profile_transformer(args: argparse.Namespace, dtype_bytes: int) -> dict[str, Any]:
    """Profile a transformer from the ``profile`` and ``audit`` command-line arguments."""
    b = args.batch_size
    s = args.seq_len
    d = args.embed_dim
    h = args.num_heads
    kv_h = args.num_kv_heads or h
    layers = args.num_layers
    inter_d = args.intermediate_dim or int(d * 8 / 3)

    head_dim = d // h

    # Per layer components:
    # 1. Attention: Q, K, V projections + attention score matmul + output projection
    # Q: (b, s, d) x (d, h * head_dim) -> FLOPs = 2 * b * s * d * d
    # K: (b, s, d) x (d, kv_h * head_dim) -> FLOPs = 2 * b * s * d * (kv_h * head_dim)
    # V: (b, s, d) x (d, kv_h * head_dim) -> FLOPs = 2 * b * s * d * (kv_h * head_dim)
    # OutProj: (b, s, d) x (d, d) -> FLOPs = 2 * b * s * d * d
    q_params = d * d
    k_params = d * (kv_h * head_dim)
    v_params = d * (kv_h * head_dim)
    out_params = d * d
    attn_proj_params = q_params + k_params + v_params + out_params

    # Attn core FLOPs: QK^T is 2 * b * h * s * s * head_dim, Score x V is 2 * b * h * s * s * head_dim
    attn_core_flops = 4 * b * h * s * s * head_dim
    attn_proj_flops = 2 * b * s * attn_proj_params
    attn_flops_per_layer = attn_proj_flops + attn_core_flops

    # 2. MLP / SwiGLU:
    # Gate & Up projections: 2 * (d x inter_d)
    # Down projection: (inter_d x d)
    mlp_params = 3 * d * inter_d
    mlp_flops_per_layer = 2 * b * s * mlp_params

    # 3. LayerNorms (2 per layer):
    norm_params = 2 * d
    norm_flops_per_layer = 4 * b * s * d

    # Total per layer:
    layer_params = attn_proj_params + mlp_params + norm_params
    layer_flops = attn_flops_per_layer + mlp_flops_per_layer + norm_flops_per_layer

    total_params = layer_params * layers
    total_flops = layer_flops * layers

    # Memory:
    weight_bytes = total_params * dtype_bytes
    dequant_flops = 0
    quant_spec_name = None

    if getattr(args, "quantization", None):
        from neural_cost.quantization import get_quantization_preset

        q_spec = get_quantization_preset(args.quantization)
        quant_spec_name = q_spec.name
        linear_params = (attn_proj_params + mlp_params) * layers
        q_weight_bytes = int(linear_params * q_spec.weight_format.bytes_per_element)
        num_groups = (linear_params + q_spec.group_size - 1) // q_spec.group_size
        scale_bytes = num_groups * 2
        zero_bytes = num_groups * 2 if q_spec.has_zero_point else 0
        total_q_linear_bytes = q_weight_bytes + scale_bytes + zero_bytes
        norm_bytes = norm_params * layers * dtype_bytes
        weight_bytes = total_q_linear_bytes + norm_bytes

        if not q_spec.native_hardware_mma and q_spec.is_weight_only:
            dequant_flops = 4 * linear_params
        total_flops += dequant_flops

    ckpt_strategy = getattr(args, "checkpointing", None)
    is_training = getattr(args, "training", False) or ckpt_strategy is not None

    if is_training:
        gradient_bytes = total_params * dtype_bytes
        optimizer_bytes = 2 * total_params * dtype_bytes
    else:
        gradient_bytes = 0
        optimizer_bytes = 0

    ckpt_res = None
    if ckpt_strategy:
        from neural_cost.checkpointing import estimate_activation_checkpointing

        ckpt_est = estimate_activation_checkpointing(
            batch_size=b,
            seq_len=s,
            embed_dim=d,
            num_layers=layers,
            num_heads=h,
            intermediate_dim=inter_d,
            num_kv_heads=kv_h,
            dtype_bytes=dtype_bytes,
            strategy=ckpt_strategy,
        )
        activation_bytes = ckpt_est.checkpointed_activation_bytes
        total_flops = ckpt_est.total_training_flops
        ckpt_res = {
            "strategy": ckpt_est.strategy.value,
            "uncheckpointed_activation_bytes": ckpt_est.uncheckpointed_activation_bytes,
            "checkpointed_activation_bytes": ckpt_est.checkpointed_activation_bytes,
            "activation_savings_ratio": ckpt_est.activation_savings_ratio,
            "recompute_flops": ckpt_est.recompute_flops,
            "compute_overhead_ratio": ckpt_est.compute_overhead_ratio,
        }
    elif is_training:
        total_flops = total_flops * 3  # 1x forward + 2x backward
        # Activations per token: input + post-attn + post-mlp
        activation_bytes = layers * (b * s * d * 3) * dtype_bytes
    else:
        # Activations per token: input + post-attn + post-mlp
        activation_bytes = layers * (b * s * d * 3) * dtype_bytes

    # KV Cache: 2 (K and V) * layers * batch_size * kv_h * head_dim * seq_len * dtype_bytes
    kv_cache_bytes = 0 if is_training else 2 * layers * b * kv_h * head_dim * s * dtype_bytes

    total_bytes = (
        weight_bytes + gradient_bytes + optimizer_bytes + kv_cache_bytes + activation_bytes
    )
    arithmetic_intensity = total_flops / total_bytes if total_bytes > 0 else 0.0

    res = {
        "architecture": "transformer",
        "batch_size": b,
        "seq_len": s,
        "embed_dim": d,
        "num_heads": h,
        "num_kv_heads": kv_h,
        "num_layers": layers,
        "dtype": args.dtype,
        "total_parameters": total_params,
        "weight_bytes": weight_bytes,
        "is_training": is_training,
        "gradient_bytes": gradient_bytes,
        "optimizer_bytes": optimizer_bytes,
        "kv_cache_bytes": kv_cache_bytes,
        "activation_bytes": activation_bytes,
        "total_bytes": total_bytes,
        "flops": total_flops,
        "arithmetic_intensity": arithmetic_intensity,
    }
    if ckpt_res:
        res["checkpointing"] = ckpt_res
    if quant_spec_name:
        res["quantization"] = quant_spec_name
        res["dequant_flops"] = dequant_flops
    return res


def profile_mlp(args: argparse.Namespace, dtype_bytes: int) -> dict[str, Any]:
    """Profile an MLP from the ``profile`` and ``audit`` command-line arguments."""
    b = args.batch_size
    k = args.in_features
    n = args.out_features
    op = Operation(
        name="linear",
        kind="linear",
        inputs=((b, k), (k, n)),
        output=(b, n),
        dtype_bytes=dtype_bytes,
    )
    est = estimate_operation(op)
    return {
        "architecture": "mlp",
        "batch_size": b,
        "in_features": k,
        "out_features": n,
        "dtype": args.dtype,
        "total_parameters": k * n,
        "weight_bytes": k * n * dtype_bytes,
        "total_bytes": est.total_bytes,
        "flops": est.flops,
        "arithmetic_intensity": est.arithmetic_intensity,
    }


def profile_convnet(args: argparse.Namespace, dtype_bytes: int) -> dict[str, Any]:
    """Profile a convolutional network from the ``profile`` and ``audit`` command-line arguments."""
    b = args.batch_size
    cin = args.in_channels
    cout = args.out_channels
    h = args.height
    w = args.width
    k = args.kernel_size

    op = Operation(
        name="conv2d",
        kind="conv2d",
        inputs=((b, cin, h, w), (cout, cin, k, k)),
        output=(b, cout, h, w),
        dtype_bytes=dtype_bytes,
    )
    est = estimate_operation(op)
    param_count = cin * cout * k * k
    return {
        "architecture": "convnet",
        "batch_size": b,
        "in_channels": cin,
        "out_channels": cout,
        "height": h,
        "width": w,
        "kernel_size": k,
        "dtype": args.dtype,
        "total_parameters": param_count,
        "weight_bytes": param_count * dtype_bytes,
        "total_bytes": est.total_bytes,
        "flops": est.flops,
        "arithmetic_intensity": est.arithmetic_intensity,
    }


def profile_moe(args: argparse.Namespace, dtype_bytes: int) -> dict[str, Any]:
    """Profile a Mixture-of-Experts layer from the ``profile`` and ``audit`` command-line arguments."""
    b = args.batch_size
    s = args.seq_len if not args.decode else 1
    d = args.embed_dim
    experts = args.num_experts
    k = args.top_k
    hidden = args.expert_hidden_dim or int(d * 8 / 3)
    layers = args.num_layers

    single_layer_est = estimate_moe(
        batch_size=b,
        seq_len=s,
        embed_dim=d,
        expert_hidden_dim=hidden,
        num_experts=experts,
        top_k=k,
        expert_type=args.expert_type,
        is_decode=args.decode,
        dtype_bytes=dtype_bytes,
    )

    total_flops = single_layer_est.total_flops * layers
    total_bytes = single_layer_est.total_bytes * layers
    ai = total_flops / total_bytes if total_bytes > 0 else 0.0

    return {
        "architecture": "moe",
        "batch_size": b,
        "seq_len": s,
        "embed_dim": d,
        "expert_hidden_dim": hidden,
        "num_experts": experts,
        "top_k": k,
        "expert_type": args.expert_type,
        "is_decode": args.decode,
        "num_layers": layers,
        "dtype": args.dtype,
        "total_parameters": single_layer_est.total_parameters * layers,
        "active_parameters": single_layer_est.active_parameters * layers,
        "expected_loaded_experts_per_layer": single_layer_est.expected_loaded_experts,
        "total_bytes": total_bytes,
        "flops": total_flops,
        "arithmetic_intensity": ai,
    }


def profile_paged_attention(args: argparse.Namespace, dtype_bytes: int) -> dict[str, Any]:
    """Profile a paged-attention KV cache from the ``profile`` and ``audit`` command-line arguments."""
    b = args.batch_size
    s = args.seq_len
    d = args.embed_dim
    h = args.num_heads
    kv_h = args.num_kv_heads or h
    block = args.block_size
    layers = args.num_layers
    max_len = args.max_model_len or s
    shared_prefix = args.shared_prefix_tokens

    paged = estimate_paged_attention(
        batch_size=b,
        context_lens=s,
        embed_dim=d,
        num_heads=h,
        num_kv_heads=kv_h,
        block_size=block,
        num_layers=layers,
        dtype_bytes=dtype_bytes,
        shared_prefix_len=shared_prefix,
    )
    gap = analyze_paged_attention_gap(
        paged,
        max_context_len=max_len,
        batch_size=b,
        embed_dim=d,
        num_heads=h,
        num_kv_heads=kv_h,
        num_layers=layers,
        dtype_bytes=dtype_bytes,
    )

    return {
        "architecture": "paged-attention",
        "batch_size": b,
        "context_len": s,
        "embed_dim": d,
        "num_heads": h,
        "num_kv_heads": kv_h,
        "block_size": block,
        "num_layers": layers,
        "dtype": args.dtype,
        "total_blocks": paged.total_blocks,
        "allocated_kv_bytes": paged.allocated_kv_bytes,
        "compulsory_kv_bytes": paged.compulsory_kv_bytes,
        "fragmentation_bytes": paged.fragmentation_bytes,
        "fragmentation_ratio": paged.fragmentation_ratio,
        "contiguous_reserved_bytes": gap.unpaged_contiguous_bytes,
        "memory_saved_bytes": gap.memory_saved_bytes,
        "memory_savings_ratio": gap.memory_savings_ratio,
        "concurrency_multiplier": gap.concurrency_multiplier,
        "flops": paged.total_flops,
        "total_bytes": paged.total_bytes,
        "arithmetic_intensity": paged.arithmetic_intensity,
    }


def profile_ssm(args: argparse.Namespace, dtype_bytes: int) -> dict[str, Any]:
    """Profile a state space model from the ``profile`` and ``audit`` command-line arguments."""
    b = args.batch_size
    s = args.seq_len
    d = args.embed_dim
    state_dim = getattr(args, "state_dim", 16)
    expand = getattr(args, "expand_factor", 2)
    conv_k = getattr(args, "conv_kernel_size", 4)
    layers = args.num_layers
    is_decode = getattr(args, "decode", False)
    num_heads = getattr(args, "num_heads", 32)
    num_kv_heads = getattr(args, "num_kv_heads", None)

    est = estimate_ssm(
        batch_size=b,
        seq_len=s,
        embed_dim=d,
        state_dim=state_dim,
        expand_factor=expand,
        conv_kernel_size=conv_k,
        num_layers=layers,
        dtype_bytes=dtype_bytes,
        is_decode=is_decode,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
    )

    return {
        "architecture": args.arch,
        "batch_size": b,
        "seq_len": s,
        "embed_dim": d,
        "state_dim": state_dim,
        "expand_factor": expand,
        "conv_kernel_size": conv_k,
        "num_layers": layers,
        "dtype": args.dtype,
        "is_decode": is_decode,
        "total_parameters": est.total_parameters,
        "weight_bytes": est.parameter_bytes,
        "state_bytes": est.state_bytes,
        "equivalent_transformer_kv_bytes": est.equivalent_transformer_kv_bytes,
        "memory_savings_ratio_vs_transformer": est.memory_savings_ratio_vs_transformer,
        "total_bytes": est.total_bytes,
        "flops": est.total_flops,
        "arithmetic_intensity": est.arithmetic_intensity,
    }
