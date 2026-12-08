"""Context for errors raised while an adapter traces a user's model."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any


def describe_input(value: Any) -> str:
    """Name one example input by dtype and shape, e.g. ``float32[1, 3, 224, 224]``."""
    shape = getattr(value, "shape", None)
    if shape is not None:
        try:
            dims = ", ".join(str(int(d)) if d is not None else "?" for d in shape)
        except (TypeError, ValueError):
            dims = str(shape)
        dtype = getattr(value, "dtype", None)
        name = getattr(dtype, "name", None) or (str(dtype).removeprefix("torch.") if dtype else "")
        return f"{name}[{dims}]"
    if isinstance(value, (list, tuple)):
        inner = ", ".join(describe_input(item) for item in value[:4])
        more = ", ..." if len(value) > 4 else ""
        return f"({inner}{more})" if isinstance(value, tuple) else f"[{inner}{more}]"
    if isinstance(value, dict):
        return "{" + ", ".join(f"{k!r}: {describe_input(v)}" for k, v in value.items()) + "}"
    return type(value).__name__


def describe_inputs(inputs: Sequence[Any]) -> str:
    """Name every positional example input, e.g. ``float32[1, 16], int64[1]``."""
    return ", ".join(describe_input(value) for value in inputs) or "no inputs"


def annotate_trace_error(
    error: BaseException,
    framework: str,
    model: Any,
    inputs: Sequence[Any],
    location: str | None = None,
    hint: str | None = None,
) -> None:
    """Add a note to ``error`` naming the model, its inputs and where tracing failed.

    The exception keeps its type and message; Python prints the note under the
    traceback, so the user sees which module and which inputs to check.
    """
    model_name = getattr(model, "__qualname__", None) or type(model).__name__
    where = f" inside {location}" if location else ""
    error.add_note(
        f"neural-cost: tracing {model_name} with the {framework} adapter failed{where} "
        f"on inputs ({describe_inputs(inputs)}). "
        + (
            hint
            or "Call the model on these inputs directly to reproduce it, and check that each "
            "input's shape, dtype and device match what that layer expects."
        )
    )
