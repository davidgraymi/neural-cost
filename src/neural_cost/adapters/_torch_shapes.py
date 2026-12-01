"""Module types and shape helpers shared by the PyTorch adapters."""

from typing import Any

from ..operations import OperationKind

# Leaf modules with no compulsory cost in inference (eval-mode dropout is identity).
_FREE_MODULES = frozenset(
    {
        "Identity",
        "Flatten",
        "Unflatten",
        "Dropout",
        "Dropout1d",
        "Dropout2d",
        "Dropout3d",
        "AlphaDropout",
        "FeatureAlphaDropout",
    }
)

_FUNCTIONAL_CONVS = frozenset(
    {
        "conv1d",
        "conv2d",
        "conv3d",
        "conv_transpose1d",
        "conv_transpose2d",
        "conv_transpose3d",
    }
)


def _conv_types(torch: Any) -> tuple[type[Any], ...]:
    nn = torch.nn
    return (
        nn.Conv1d,
        nn.Conv2d,
        nn.Conv3d,
        nn.ConvTranspose1d,
        nn.ConvTranspose2d,
        nn.ConvTranspose3d,
    )


def _pool_types(torch: Any) -> tuple[type[Any], ...]:
    nn = torch.nn
    return tuple(
        getattr(nn, f"{prefix}Pool{dims}d")
        for prefix in ("Max", "Avg", "AdaptiveMax", "AdaptiveAvg")
        for dims in (1, 2, 3)
    )


def _pool_window(module: Any, source: tuple[int, ...], output: tuple[int, ...]) -> tuple[int, ...]:
    """Pooling window per spatial dimension (``ceil(in / out)`` for adaptive pools)."""
    dims = int(module.__class__.__name__[-2])
    kernel = getattr(module, "kernel_size", None)
    if kernel is not None:
        return tuple(kernel) if isinstance(kernel, (tuple, list)) else (int(kernel),) * dims
    spatial_in, spatial_out = source[-dims:], output[-dims:]
    return tuple(-(-i // max(o, 1)) for i, o in zip(spatial_in, spatial_out, strict=True))


def _conv_shapes(
    data: tuple[int, ...],
    weight: tuple[int, ...],
    output: tuple[int, ...],
    groups: int,
    transposed: bool,
) -> tuple[OperationKind, tuple[tuple[int, ...], tuple[int, ...]], tuple[int, ...], dict[str, Any]]:
    """Portable (kind, inputs, output, attrs) for a PyTorch convolution.

    PyTorch stores transposed-convolution weights as ``(C_in, C_out / groups, *k)``;
    the portable record wants ``(C_out, C_in / groups, *k)``.  Unbatched inputs
    ``(C, *spatial)`` get a batch dimension of 1.  Plain 2-D convolutions keep
    the ``conv2d`` kind; everything else is ``conv``.
    """
    if transposed:
        weight = (weight[1] * groups, weight[0] // groups, *weight[2:])
    if len(data) == len(weight) - 1:
        data, output = (1, *data), (1, *output)
    attrs: dict[str, Any] = {"groups": groups}
    if transposed:
        attrs["transposed"] = True
    kind: OperationKind = "conv2d" if len(weight) == 4 and not transposed else "conv"
    return kind, (data, weight), output, attrs


def _sdpa_attrs(
    q_shape: tuple[int, ...], k_shape: tuple[int, ...], is_causal: bool
) -> dict[str, Any]:
    """Attention attrs for ``scaled_dot_product_attention`` on (..., L, E) / (..., S, E)."""
    if len(q_shape) == 4:
        _, heads, q_len, head_dim = q_shape
    elif len(q_shape) == 3:
        _, q_len, head_dim = q_shape
        heads = 1
    else:
        heads, q_len, head_dim = 1, 1, 1
    kv_len = k_shape[-2] if len(k_shape) >= 2 else q_len
    attrs: dict[str, Any] = {
        "num_heads": heads,
        "seq_len": q_len,
        "kv_len": kv_len,
        "head_dim": head_dim,
        "include_projections": False,
    }
    if is_causal:
        # PyTorch aligns the causal mask to the top-left corner when L != S.
        attrs.update(causal=True, q_offset=0)
    return attrs
