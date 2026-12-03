"""Scale-tier dimensions shared by the PyTorch, JAX and TensorFlow benchmark models.

Every framework builds its models from these tables, so a given architecture and
scale is the same network, with the same FLOPs and parameters, in all three.
"""

from __future__ import annotations

from typing import Any

NUM_CLASSES = 10
IN_CHANNELS = 3

CONVNEXT: dict[str, dict[str, Any]] = {
    "micro": {"depths": [1, 1], "dims": [32, 64], "stem": 2, "img_size": 32},
    "standard": {"depths": [3, 3, 9, 3], "dims": [96, 192, 384, 768], "stem": 4, "img_size": 224},
    "production": {
        "depths": [3, 3, 27, 3],
        "dims": [128, 256, 512, 1024],
        "stem": 4,
        "img_size": 224,
    },
}

VIT: dict[str, dict[str, Any]] = {
    "micro": {"img_size": 32, "patch_size": 4, "embed_dim": 128, "num_heads": 4, "depth": 2},
    "standard": {"img_size": 224, "patch_size": 16, "embed_dim": 384, "num_heads": 6, "depth": 6},
    "production": {
        "img_size": 224,
        "patch_size": 16,
        "embed_dim": 768,
        "num_heads": 12,
        "depth": 12,
    },
}
VIT_MLP_RATIO = 4

DEEP_DNN: dict[str, dict[str, int]] = {
    "micro": {"in_features": 784, "hidden_features": 128, "out_features": 128},
    "standard": {"in_features": 1024, "hidden_features": 4096, "out_features": 1024},
    "production": {"in_features": 2048, "hidden_features": 8192, "out_features": 2048},
}

TRANSFORMER: dict[str, dict[str, int]] = {
    "micro": {"seq_len": 32, "embed_dim": 128, "num_heads": 4, "num_layers": 2, "ffn_dim": 512},
    "standard": {
        "seq_len": 512,
        "embed_dim": 768,
        "num_heads": 12,
        "num_layers": 6,
        "ffn_dim": 3072,
    },
    "production": {
        "seq_len": 1024,
        "embed_dim": 1024,
        "num_heads": 16,
        "num_layers": 12,
        "ffn_dim": 4096,
    },
}


def scale_config(table: dict[str, Any], scale: str) -> Any:
    """Return ``table[scale]``, rejecting unknown scale tiers."""
    if scale not in table:
        raise ValueError(f"Unknown scale: {scale}")
    return table[scale]


def describe(arch: str, scale: str) -> str | None:
    """One-line description of a modern architecture at ``scale``, for reports."""
    if arch == "ConvNeXt":
        c = scale_config(CONVNEXT, scale)
        return (
            f"{len(c['dims'])}-stage ConvNeXt, depths {c['depths']}, dims {c['dims']} "
            f"({c['stem']}×{c['stem']} stem; 7×7 depthwise → LayerNorm → 1×1 (dim×4) → GELU → 1×1), "
            f"input {c['img_size']}×{c['img_size']}×3"
        )
    if arch == "ViT":
        c = scale_config(VIT, scale)
        return (
            f"{c['depth']}-block pre-norm ViT, {c['patch_size']}×{c['patch_size']} patches, "
            f"embed {c['embed_dim']}, {c['num_heads']} heads, MLP×{VIT_MLP_RATIO}, "
            f"input {c['img_size']}×{c['img_size']}×3"
        )
    if arch in {"FF DNN", "Deep DNN"}:
        c = scale_config(DEEP_DNN, scale)
        return (
            f"{c['in_features']} → {c['hidden_features']} → {c['hidden_features']} → "
            f"{c['out_features']} → {NUM_CLASSES}, GELU + LayerNorm"
        )
    if arch == "Transformer":
        c = scale_config(TRANSFORMER, scale)
        return (
            f"{c['num_layers']}-layer pre-norm encoder (SDPA, {c['num_heads']} heads, "
            f"FFN {c['ffn_dim']}, LayerNorm), embed {c['embed_dim']}, seq {c['seq_len']}"
        )
    return None


def inference_footprint(
    arch: str, scale: str, batch: int, dtype_bytes: int
) -> tuple[int, int] | None:
    """(parameter bytes, peak live activation bytes) of one inference step, or None.

    Worked out from the tables above, not from a framework's traced graph, so
    every framework gets the same figure for a configuration (issue #149).
    Traced graphs differ in granularity: JAX records one output per primitive,
    so summing every output, as
    :attr:`~neural_cost.MemoryEstimate.conservative_peak_activation_bytes`
    does, gives it several times PyTorch's footprint for the same network.

    The activations are the input batch plus the largest working set of any
    block: the tensors that are live together at that block's peak, with
    attention scores materialized (no fused kernel) and nothing freed early.
    Legacy architectures return None.
    """
    act, params = _activation_elements(arch, scale), _parameter_count(arch, scale)
    if act is None or params is None:
        return None
    return params * dtype_bytes, batch * act * dtype_bytes


def _parameter_count(arch: str, scale: str) -> int | None:
    def linear(n_in: int, n_out: int) -> int:
        return n_in * n_out + n_out

    if arch == "ConvNeXt":
        c = scale_config(CONVNEXT, scale)
        dims, depths = c["dims"], c["depths"]
        total = IN_CHANNELS * dims[0] * c["stem"] ** 2 + dims[0] + 2 * dims[0]  # stem + norm
        for i, (dim, depth) in enumerate(zip(dims, depths, strict=True)):
            # 7×7 depthwise, LayerNorm, 1×1 up, 1×1 down
            block = 49 * dim + dim + 2 * dim + linear(dim, 4 * dim) + linear(4 * dim, dim)
            total += depth * block
            if i < len(dims) - 1:
                total += 2 * dim + 4 * dim * dims[i + 1] + dims[i + 1]  # norm + 2×2 conv
        return total + 2 * dims[-1] + linear(dims[-1], NUM_CLASSES)
    if arch in {"ViT", "Transformer"}:
        if arch == "ViT":
            v = scale_config(VIT, scale)
            dim, depth, hidden = v["embed_dim"], v["depth"], VIT_MLP_RATIO * v["embed_dim"]
            tokens = (v["img_size"] // v["patch_size"]) ** 2
            stem = IN_CHANNELS * v["patch_size"] ** 2 * dim + dim + tokens * dim
        else:
            t = scale_config(TRANSFORMER, scale)
            dim, depth, hidden, stem = t["embed_dim"], t["num_layers"], t["ffn_dim"], 0
        block = 4 * dim + 4 * linear(dim, dim) + linear(dim, hidden) + linear(hidden, dim)
        return stem + depth * block + 2 * dim + linear(dim, NUM_CLASSES)
    if arch in {"FF DNN", "Deep DNN"}:
        d = scale_config(DEEP_DNN, scale)
        n_in, hidden, out = d["in_features"], d["hidden_features"], d["out_features"]
        return (
            linear(n_in, hidden)
            + linear(hidden, hidden)
            + linear(hidden, out)
            + 2 * (2 * hidden + out)
            + linear(out, NUM_CLASSES)
        )
    return None


def _attention_block(tokens: int, dim: int, heads: int, hidden: int) -> int:
    """Live elements per sample at the peak of a pre-norm attention + MLP block."""
    # residual, norm, q, k, v, scores, softmax
    attention = 2 * tokens * dim + 3 * tokens * dim + 2 * heads * tokens * tokens
    # residual, norm, hidden, activation
    mlp = 2 * tokens * dim + 2 * tokens * hidden
    return max(attention, mlp)


def _activation_elements(arch: str, scale: str) -> int | None:
    """Peak live activation elements per sample, input included."""
    if arch == "ConvNeXt":
        c = scale_config(CONVNEXT, scale)
        image = IN_CHANNELS * c["img_size"] ** 2
        side = c["img_size"] // c["stem"]
        peak = 0
        for dim in c["dims"]:
            # shortcut, 1×1 up (4×), activation (4×)
            peak = max(peak, 9 * dim * side * side)
            side //= 2
        return image + peak
    if arch == "ViT":
        v = scale_config(VIT, scale)
        tokens, dim = (v["img_size"] // v["patch_size"]) ** 2, v["embed_dim"]
        image = IN_CHANNELS * v["img_size"] ** 2
        return image + _attention_block(tokens, dim, v["num_heads"], VIT_MLP_RATIO * dim)
    if arch == "Transformer":
        t = scale_config(TRANSFORMER, scale)
        tokens, dim = t["seq_len"], t["embed_dim"]
        return tokens * dim + _attention_block(tokens, dim, t["num_heads"], t["ffn_dim"])
    if arch in {"FF DNN", "Deep DNN"}:
        d = scale_config(DEEP_DNN, scale)
        return d["in_features"] + 2 * d["hidden_features"]  # input, linear, activation
    return None
