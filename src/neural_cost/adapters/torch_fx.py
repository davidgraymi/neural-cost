"""PyTorch adapter that traces with torch.fx (available only when PyTorch is installed)."""

from collections.abc import Sequence
from typing import Any

from ..operations import Operation, int_attr
from ._torch_shapes import (
    _FUNCTIONAL_CONVS,
    _conv_shapes,
    _conv_types,
    _pool_types,
    _pool_window,
    _sdpa_attrs,
)
from .torch import TorchAdapter


class TorchFxAdapter(TorchAdapter):
    """Capture PyTorch module and inline functional operations via torch.fx graph tracing."""

    name = "pytorch-fx"

    def operations(self, model: Any, example_inputs: Sequence[Any]) -> Sequence[Operation]:
        """Trace ``model`` on ``example_inputs`` and return its portable operations."""
        try:
            import torch
            import torch.fx
            from torch.fx.passes.shape_prop import ShapeProp
        except ImportError as error:  # pragma: no cover
            raise ImportError("Install neural-cost[torch] to use TorchFxAdapter") from error

        _CONV_TYPES = _conv_types(torch)
        _POOL_TYPES = _pool_types(torch)

        try:
            gm = torch.fx.symbolic_trace(model)
            # Without no_grad, autograd keeps every activation alive for a
            # backward pass that never comes: ~7x the memory of a forward pass.
            with torch.no_grad():
                ShapeProp(gm).propagate(*example_inputs)
        except Exception:  # noqa: BLE001
            # Fall back gracefully to hook-based capture if symbolic tracing fails
            return super().operations(model, example_inputs)

        captured: list[Operation] = []
        modules = dict(model.named_modules())
        # FX treats torch.nn modules as leaves.  Recurrent and attention modules
        # have no functional decomposition here, so take their operations from
        # the hook-based capture (one forward pass, computed lazily).
        delegated_types = (
            torch.nn.RNN,
            torch.nn.GRU,
            torch.nn.LSTM,
            torch.nn.MultiheadAttention,
        )
        hook_ops: list[Operation] | None = None

        def delegated(target: str) -> list[Operation]:
            nonlocal hook_ops
            if hook_ops is None:
                hook_ops = list(TorchAdapter.operations(self, model, example_inputs))
            return [op for op in hook_ops if op.name == target or op.name.startswith(target + ".")]

        def norm_attrs(mod: Any) -> dict[str, Any]:
            if getattr(mod, "weight", None) is None:
                return {}
            return {
                "parameter_bytes": sum(
                    p.numel() * p.element_size() for p in mod.parameters(recurse=False)
                ),
                "parameter_id": id(mod.weight),
            }

        def get_shape(val: Any) -> tuple[int, ...] | None:
            if hasattr(val, "shape"):
                return tuple(int(d) for d in val.shape)
            if isinstance(val, torch.fx.Node) and "tensor_meta" in val.meta:
                meta = val.meta["tensor_meta"]
                if hasattr(meta, "shape"):
                    return tuple(int(d) for d in meta.shape)
            return None

        def get_dtype_bytes(val: Any) -> int:
            if hasattr(val, "dtype"):
                return val.element_size() if hasattr(val, "element_size") else 4
            if isinstance(val, torch.fx.Node) and "tensor_meta" in val.meta:
                meta = val.meta["tensor_meta"]
                if hasattr(meta, "dtype"):
                    return torch.empty((), dtype=meta.dtype).element_size()
            return 4

        for node in gm.graph.nodes:
            if node.op == "call_module" and isinstance(
                modules.get(str(node.target)), delegated_types
            ):
                # Checked first: these return tuples, which carry no single output shape.
                captured.extend(delegated(str(node.target)))
                continue
            out_shape = get_shape(node)
            if not out_shape:
                continue
            dtype_b = get_dtype_bytes(node)

            if node.op == "call_module":
                mod = modules.get(str(node.target))
                if mod is None:
                    continue
                in_shapes = tuple(s for s in (get_shape(arg) for arg in node.args) if s is not None)
                if isinstance(mod, torch.nn.Linear):
                    if in_shapes:
                        captured.append(
                            Operation(
                                node.name,
                                "linear",
                                (in_shapes[0], tuple(mod.weight.T.shape)),
                                out_shape,
                                dtype_b,
                                {
                                    "parameter_bytes": sum(
                                        p.numel() * p.element_size()
                                        for p in mod.parameters(recurse=False)
                                    ),
                                    "parameter_id": id(mod.weight),
                                },
                            )
                        )
                elif isinstance(mod, _CONV_TYPES):
                    if in_shapes:
                        kind, conv_inputs, conv_output, conv_attrs = _conv_shapes(
                            in_shapes[0],
                            tuple(mod.weight.shape),
                            out_shape,
                            mod.groups,
                            bool(mod.transposed),
                        )
                        captured.append(
                            Operation(
                                node.name,
                                kind,
                                conv_inputs,
                                conv_output,
                                dtype_b,
                                {
                                    "parameter_bytes": sum(
                                        p.numel() * p.element_size()
                                        for p in mod.parameters(recurse=False)
                                    ),
                                    "parameter_id": id(mod.weight),
                                    **conv_attrs,
                                },
                            )
                        )
                elif isinstance(mod, torch.nn.Embedding):
                    captured.append(
                        Operation(
                            node.name,
                            "embedding",
                            in_shapes or (out_shape,),
                            out_shape,
                            dtype_b,
                            {
                                "parameter_bytes": mod.weight.numel() * mod.weight.element_size(),
                                "parameter_id": id(mod.weight),
                            },
                        )
                    )
                elif isinstance(
                    mod,
                    (torch.nn.ReLU, torch.nn.GELU, torch.nn.SiLU, torch.nn.Sigmoid, torch.nn.Tanh),
                ):
                    captured.append(
                        Operation(
                            node.name, "elementwise", in_shapes or (out_shape,), out_shape, dtype_b
                        )
                    )
                elif isinstance(mod, torch.nn.LayerNorm):
                    captured.append(
                        Operation(
                            node.name,
                            "layernorm",
                            in_shapes or (out_shape,),
                            out_shape,
                            dtype_b,
                            norm_attrs(mod),
                        )
                    )
                elif (
                    hasattr(torch.nn, "RMSNorm") and isinstance(mod, torch.nn.RMSNorm)
                ) or mod.__class__.__name__ == "RMSNorm":
                    attrs = {}
                    if hasattr(mod, "weight") and mod.weight is not None:
                        attrs["parameter_bytes"] = sum(
                            p.numel() * p.element_size() for p in mod.parameters(recurse=False)
                        )
                        attrs["parameter_id"] = id(mod.weight)
                    captured.append(
                        Operation(
                            node.name,
                            "rmsnorm",
                            in_shapes or (out_shape,),
                            out_shape,
                            dtype_b,
                            attrs,
                        )
                    )
                elif isinstance(
                    mod, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d, torch.nn.BatchNorm3d)
                ):
                    captured.append(
                        Operation(
                            node.name,
                            "batchnorm",
                            in_shapes or (out_shape,),
                            out_shape,
                            dtype_b,
                            norm_attrs(mod),
                        )
                    )
                elif isinstance(mod, _POOL_TYPES):
                    source_shape = in_shapes[0] if in_shapes else out_shape
                    captured.append(
                        Operation(
                            node.name,
                            "pooling",
                            in_shapes or (out_shape,),
                            out_shape,
                            dtype_b,
                            {"kernel_size": _pool_window(mod, source_shape, out_shape)},
                        )
                    )

            elif node.op in {"call_function", "call_method"}:
                fn = node.target
                fn_name = fn.__name__ if hasattr(fn, "__name__") else str(fn)
                in_shapes = tuple(s for s in (get_shape(arg) for arg in node.args) if s is not None)

                if fn_name in {"matmul", "mm", "bmm", "linear"} or fn in {
                    torch.matmul,
                    torch.mm,
                    torch.bmm,
                    torch.nn.functional.linear,
                }:
                    if len(in_shapes) >= 2:
                        captured.append(
                            Operation(node.name, "matmul", in_shapes[:2], out_shape, dtype_b)
                        )
                elif fn_name in {
                    "add",
                    "mul",
                    "sub",
                    "truediv",
                    "div",
                    "relu",
                    "gelu",
                    "silu",
                    "sigmoid",
                    "tanh",
                    "exp",
                    "log",
                    "sqrt",
                    "neg",
                    "abs",
                } or any(
                    f in str(fn)
                    for f in [
                        "add",
                        "mul",
                        "sub",
                        "div",
                        "relu",
                        "gelu",
                        "silu",
                        "sigmoid",
                        "tanh",
                        "exp",
                    ]
                ):
                    captured.append(
                        Operation(
                            node.name, "elementwise", in_shapes or (out_shape,), out_shape, dtype_b
                        )
                    )
                elif fn_name in {"layer_norm", "batch_norm"} or fn in {
                    torch.nn.functional.layer_norm,
                    torch.nn.functional.batch_norm,
                }:
                    kind = "layernorm" if "layer" in fn_name else "batchnorm"
                    captured.append(
                        Operation(node.name, kind, in_shapes or (out_shape,), out_shape, dtype_b)
                    )
                elif fn_name == "softmax" or fn == torch.nn.functional.softmax:
                    captured.append(
                        Operation(
                            node.name, "softmax", in_shapes or (out_shape,), out_shape, dtype_b
                        )
                    )
                elif fn_name in _FUNCTIONAL_CONVS and len(in_shapes) >= 2:
                    transposed = fn_name.startswith("conv_transpose")
                    # conv{n}d(input, weight, bias, stride, padding, dilation, groups);
                    # conv_transpose{n}d(..., stride, padding, output_padding, groups, dilation).
                    group_index = 7 if transposed else 6
                    groups = int(
                        node.kwargs.get(
                            "groups",
                            node.args[group_index] if len(node.args) > group_index else 1,
                        )
                    )
                    kind, conv_inputs, conv_output, conv_attrs = _conv_shapes(
                        in_shapes[0], in_shapes[1], out_shape, groups, transposed
                    )
                    captured.append(
                        Operation(node.name, kind, conv_inputs, conv_output, dtype_b, conv_attrs)
                    )
                elif fn_name == "scaled_dot_product_attention" or fn == getattr(
                    torch.nn.functional, "scaled_dot_product_attention", None
                ):
                    all_args = list(node.args) + list(node.kwargs.values())
                    in_shapes = tuple(
                        s for s in (get_shape(arg) for arg in all_args) if s is not None
                    )
                    q_shape = in_shapes[0] if in_shapes else out_shape
                    k_shape = in_shapes[1] if len(in_shapes) > 1 else q_shape
                    is_causal = node.kwargs.get(
                        "is_causal", node.args[5] if len(node.args) > 5 else False
                    )
                    captured.append(
                        Operation(
                            node.name,
                            "attention",
                            in_shapes or (out_shape,),
                            out_shape,
                            dtype_b,
                            _sdpa_attrs(q_shape, k_shape, is_causal is True),
                        )
                    )
                elif fn_name in {"rms_norm"} or fn == getattr(
                    torch.nn.functional, "rms_norm", None
                ):
                    captured.append(
                        Operation(
                            node.name, "rmsnorm", in_shapes or (out_shape,), out_shape, dtype_b
                        )
                    )

        if not captured:
            return super().operations(model, example_inputs)
        return _attach_attribute_parameters(gm, captured)


def _attach_attribute_parameters(gm: Any, captured: list[Operation]) -> list[Operation]:
    """Count parameters read through ``get_attr`` nodes, such as a ViT position embedding.

    Module ops carry their own weights, but an ``nn.Parameter`` used directly in
    ``forward`` (``x + self.pos_embed``, ``F.linear(x, self.weight)``) reaches
    the graph as a ``get_attr`` node.  Its bytes go to the first captured op
    downstream of it, unless a module call in the graph already counts it.  An op that then holds several parameters gets a
    ``parameter_id`` derived from all of them, so each combination counts once.
    """
    from dataclasses import replace

    index = {op.name: position for position, op in enumerate(captured)}
    extra: dict[int, list[Any]] = {}
    # Parameters of called modules are already counted by those modules' ops.
    seen = {
        id(parameter)
        for node in gm.graph.nodes
        if node.op == "call_module"
        for parameter in gm.get_submodule(str(node.target)).parameters()
    }
    for node in gm.graph.nodes:
        if node.op != "get_attr":
            continue
        try:
            value = gm.get_parameter(str(node.target))
        except AttributeError:  # a buffer or a constant, not a parameter
            continue
        if id(value) in seen:
            continue
        seen.add(id(value))
        pending, visited = list(node.users), set()
        while pending:
            user = pending.pop(0)
            if user in visited:
                continue
            visited.add(user)
            if user.name in index:
                extra.setdefault(index[user.name], []).append(value)
                break
            pending.extend(user.users)
    result = list(captured)
    for position, parameters in extra.items():
        op = result[position]
        attrs = dict(op.attrs)
        ids = [id(parameter) for parameter in parameters]
        if "parameter_id" in attrs:
            ids.insert(0, int_attr(op, "parameter_id"))
        attrs["parameter_bytes"] = int_attr(op, "parameter_bytes", 0) + sum(
            parameter.numel() * parameter.element_size() for parameter in parameters
        )
        attrs["parameter_id"] = ids[0] if len(ids) == 1 else hash(tuple(ids))
        result[position] = replace(op, attrs=attrs)
    return result
