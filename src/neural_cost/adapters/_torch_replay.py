"""Isolated replay of portable operations as PyTorch kernels.

Replaying each captured :class:`~neural_cost.operations.Operation` alone, with
synthetic tensors of the recorded shapes, measures what the kernel library
actually achieves for that exact shape.  Comparing the isolated times with the
roofline separates *kernel inefficiency* (the library is slow for this shape)
from *composition effects* (what happens only when ops run together: framework
glue, uncaptured ops, cache interference).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from math import ceil, prod
from time import perf_counter_ns
from typing import Any

from ..operations import Operation, int_attr


def make_sync(torch: Any, device: Any) -> Callable[[], None]:
    if device.type == "cuda":
        return lambda: torch.cuda.synchronize(device)
    if device.type == "mps":
        return torch.mps.synchronize
    return lambda: None


def per_call(
    fn: Callable[[], Any],
    sync: Callable[[], None],
    *,
    target_seconds: float = 3e-3,
    trials: int = 5,
    reps: int | None = None,
) -> float:
    """Best per-call time of ``fn`` repeated back to back and synchronized once."""
    fn()
    sync()
    if reps is None:
        start = perf_counter_ns()
        for _ in range(10):
            fn()
        sync()
        single = max((perf_counter_ns() - start) / 1e10, 1e-7)
        reps = max(10, min(5000, int(target_seconds / single)))
    best = float("inf")
    for _ in range(trials):
        start = perf_counter_ns()
        for _ in range(reps):
            fn()
        sync()
        best = min(best, (perf_counter_ns() - start) / 1e9 / reps)
    return best


def _dtype(torch: Any, dtype_bytes: int, device: Any) -> Any:
    if dtype_bytes == 2:
        return torch.bfloat16 if device.type == "cpu" else torch.float16
    if dtype_bytes == 8:
        return torch.float64
    return torch.float32


def _conv_builder(torch: Any, op: Operation, rand: Callable[..., Any]) -> Callable[[], Any] | None:
    """Replay an N-d (optionally transposed) convolution, inferring stride and padding."""
    functional = torch.nn.functional
    data, kernel = op.inputs[0], op.inputs[1]
    output = op.output
    dims = len(output) - 2
    if len(data) != dims + 2 or len(kernel) != dims + 2:
        return None
    groups = int_attr(op, "groups", 1)
    taps = kernel[2:]
    x = rand(data)
    if op.attrs.get("transposed"):
        stride = tuple(max(1, round(o / i)) for i, o in zip(data[2:], output[2:], strict=True))
        padding = tuple(
            max(0, ceil(((i - 1) * s + k - o) / 2))
            for i, o, s, k in zip(data[2:], output[2:], stride, taps, strict=True)
        )
        extra = tuple(
            o - ((i - 1) * s - 2 * p + k)
            for i, o, s, p, k in zip(data[2:], output[2:], stride, padding, taps, strict=True)
        )
        if any(not 0 <= e < s for e, s in zip(extra, stride, strict=True)):
            return None
        # PyTorch stores transposed weights as (C_in, C_out / groups, *k).
        weight = rand((kernel[1] * groups, kernel[0] // groups, *taps))
        conv_t = getattr(functional, f"conv_transpose{dims}d")
        fn = lambda: conv_t(x, weight, None, stride, padding, extra, groups)
    else:
        stride = tuple(max(1, round(i / o)) for i, o in zip(data[2:], output[2:], strict=True))
        padding = tuple(
            max(0, ceil(((o - 1) * s + k - i) / 2))
            for i, o, s, k in zip(data[2:], output[2:], stride, taps, strict=True)
        )
        weight = rand(kernel)
        conv = getattr(functional, f"conv{dims}d")
        fn = lambda: conv(x, weight, None, stride, padding, 1, groups)
    return fn if tuple(fn().shape) == tuple(output) else None


def _builder(torch: Any, op: Operation, device: Any) -> Callable[[], Any] | None:
    """Return a zero-argument callable executing ``op`` once, or None if unsupported."""
    functional = torch.nn.functional
    dtype = _dtype(torch, op.dtype_bytes, device)

    def rand(shape: tuple[int, ...]) -> Any:
        return torch.randn(shape, device=device, dtype=dtype)

    kind, attrs = op.kind, op.attrs
    if kind == "linear" and len(op.inputs) >= 2 and len(op.inputs[1]) == 2:
        x, (k, n) = rand(op.inputs[0]), op.inputs[1]
        weight = rand((n, k))
        has_bias = int_attr(op, "parameter_bytes", 0) > k * n * op.dtype_bytes
        bias = rand((n,)) if has_bias else None
        return lambda: functional.linear(x, weight, bias)
    if kind == "matmul" and len(op.inputs) >= 2:
        a, b = rand(op.inputs[0]), rand(op.inputs[1])
        try:
            torch.matmul(a, b)
        except RuntimeError:
            return None
        return lambda: torch.matmul(a, b)
    if kind in {"conv2d", "conv"} and len(op.inputs) >= 2 and 3 <= len(op.output) <= 5:
        return _conv_builder(torch, op, rand)
    if kind == "elementwise":
        x = rand(op.output)
        return lambda: torch.relu(x)
    if kind == "softmax":
        x = rand(op.output)
        return lambda: torch.softmax(x, -1)
    if kind == "layernorm":
        x = rand(op.output)
        return lambda: functional.layer_norm(x, (op.output[-1],))
    if kind == "rmsnorm" and hasattr(functional, "rms_norm"):
        x = rand(op.output)
        return lambda: functional.rms_norm(x, (op.output[-1],))
    if kind == "batchnorm" and len(op.output) >= 2:
        x = rand(op.output)
        mean = torch.zeros(op.output[1], device=device, dtype=dtype)
        var = torch.ones_like(mean)
        return lambda: functional.batch_norm(x, mean, var, training=False)
    if kind == "embedding" and op.inputs:
        dim = op.output[-1]
        vocab = max(1, int_attr(op, "parameter_bytes", 0) // (dim * op.dtype_bytes))
        indices = torch.randint(0, vocab, op.inputs[0], device=device)
        table = rand((vocab, dim))
        return lambda: functional.embedding(indices, table)
    if kind == "pooling" and op.inputs and 3 <= len(op.inputs[0]) <= 5:
        x = rand(op.inputs[0])
        dims = len(op.inputs[0]) - 2
        size = op.output[2:] if len(op.output) == dims + 2 else (1,) * dims
        pool = getattr(functional, f"adaptive_avg_pool{dims}d")
        return lambda: pool(x, size)
    if kind == "attention" and len(op.output) >= 2:
        num_heads = int_attr(op, "num_heads", 1)
        if len(op.output) >= 4:
            b, heads = op.output[0], num_heads
            t = int_attr(op, "seq_len", op.output[2])
            hd = int_attr(op, "head_dim", op.output[3])
            d = heads * hd
        else:
            d = op.output[-1]
            t = int_attr(op, "seq_len", op.output[-2])
            b = max(1, prod(op.output[:-1]) // t)
            heads = num_heads
            hd = int_attr(op, "head_dim", d // max(heads, 1))
        q = rand((b, heads, t, hd))
        sdpa = functional.scaled_dot_product_attention
        s_len = int_attr(op, "kv_len", t)
        mask_kwargs: dict[str, Any] = {}
        if attrs.get("causal"):
            q_offset = attrs.get("q_offset")
            window = attrs.get("window")
            if window is None and (s_len == t or q_offset == 0):
                mask_kwargs["is_causal"] = True
            else:
                offset = s_len - t if q_offset is None else int_attr(op, "q_offset")
                pos = torch.arange(t, device=device)[:, None] + offset
                key = torch.arange(s_len, device=device)[None, :]
                allowed = key <= pos
                if window is not None:
                    allowed &= key > pos - int_attr(op, "window")
                mask_kwargs["attn_mask"] = allowed
        if not bool(attrs.get("include_projections", True)):
            kv = q if s_len == t else rand((b, heads, s_len, hd))
            return lambda: sdpa(q, kv, kv, **mask_kwargs)
        proj = int_attr(op, "proj_dim", d)
        x = rand((b, t, d))
        w_in, w_out = rand((3 * proj, d)), rand((d, proj))
        x_kv = rand((b, s_len, d)) if s_len != t else None

        def project() -> tuple[Any, Any, Any]:
            if x_kv is None:  # self-attention: one packed in-projection, like nn.MHA
                qkv = functional.linear(x, w_in)
                q_p, k_p, v_p = qkv[..., :proj], qkv[..., proj : 2 * proj], qkv[..., 2 * proj :]
            else:
                q_p = functional.linear(x, w_in[:proj])
                kv = functional.linear(x_kv, w_in[proj:])
                k_p, v_p = kv[..., :proj], kv[..., proj:]
            return (
                q_p.reshape(b, t, heads, -1).transpose(1, 2),
                k_p.reshape(b, s_len, heads, -1).transpose(1, 2),
                v_p.reshape(b, s_len, heads, -1).transpose(1, 2),
            )

        def full() -> Any:
            qh, kh, vh = project()
            out = sdpa(qh, kh, vh, **mask_kwargs).transpose(1, 2).reshape(b, t, proj)
            return functional.linear(out, w_out)

        return full
    return None


def replay_operations(
    operations: Sequence[Operation], device: Any = None, *, target_seconds: float = 3e-3
) -> list[float | None]:
    """Isolated per-operation seconds (× ``repeat``), or None where unsupported.

    Identical operations are measured once.  Each time is the best
    back-to-back per-call time, i.e. kernel plus steady-state dispatch.
    """
    import torch

    device = torch.device(device or "cpu")
    sync = make_sync(torch, device)
    cache: dict[tuple, float | None] = {}
    results: list[float | None] = []
    with torch.no_grad():
        for op in operations:
            key = (
                op.kind,
                op.inputs,
                op.output,
                op.dtype_bytes,
                tuple(
                    sorted(
                        (k, v) for k, v in op.attrs.items() if k not in {"parameter_id", "repeat"}
                    )
                ),
            )
            if key not in cache:
                try:
                    fn = _builder(torch, op, device)
                    cache[key] = (
                        per_call(fn, sync, target_seconds=target_seconds)
                        if fn is not None
                        else None
                    )
                except (RuntimeError, ValueError, TypeError):
                    cache[key] = None
            seconds = cache[key]
            repeat = int_attr(op, "repeat", 1)
            results.append(seconds * repeat if seconds is not None else None)
    return results
