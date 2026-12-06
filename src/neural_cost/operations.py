"""A small, portable operation representation.

Framework adapters translate their graphs/modules into these records.  Custom
frameworks can construct them directly without depending on any ML runtime.
"""

from dataclasses import dataclass, field
from typing import Literal, get_args

OperationKind = Literal[
    "matmul",
    "linear",
    "conv2d",
    "conv",
    "elementwise",
    "custom",
    "softmax",
    "layernorm",
    "rmsnorm",
    "batchnorm",
    "pooling",
    "embedding",
    "attention",
    "swiglu",
    "moe",
    "paged_attention",
    "state_space_model",
    "gather",
    "scatter",
]


@dataclass(frozen=True, slots=True)
class Operation:
    """An operation and the tensor shapes needed to estimate its cost.

    Attributes:
        name: A label for reports, such as the layer name.
        kind: The operation kind, which selects the cost formula. The
            operations reference lists every kind.
        inputs: Input shapes, as tuples of concrete dimensions.
        output: Output shape.
        dtype_bytes: Bytes per element.
        attrs: Operation parameters such as ``kernel_size``, ``stride``, or a
            custom ``flops`` value.
    """

    name: str
    kind: OperationKind
    inputs: tuple[tuple[int, ...], ...]
    output: tuple[int, ...]
    dtype_bytes: int = 4
    attrs: dict[str, int | float | tuple[int, ...]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        valid_kinds = get_args(OperationKind)
        if self.kind not in valid_kinds:
            raise ValueError(
                f"unsupported operation kind {self.kind!r}; must be one of {valid_kinds}"
            )
        if self.dtype_bytes <= 0:
            raise ValueError("dtype_bytes must be positive")
        for shape in (*self.inputs, self.output):
            if any(d <= 0 for d in shape):
                raise ValueError("shapes must contain only positive dimensions")


def numel(shape: tuple[int, ...]) -> int:
    """Return the number of elements in a tensor of this shape."""
    result = 1
    for dimension in shape:
        result *= dimension
    return result


def number_attr(operation: Operation, name: str, default: float | None = None) -> int | float:
    """``operation.attrs[name]`` as a number, or ``default`` when it is absent.

    Raises ``KeyError`` when the attribute is absent and no default is given, and
    ``TypeError`` when it holds a shape tuple instead of a number.
    """
    if name in operation.attrs:
        value = operation.attrs[name]
    elif default is None:
        raise KeyError(name)
    else:
        value = default
    if isinstance(value, tuple):
        raise TypeError(
            f"operation {operation.name!r}: attribute {name!r} must be a number, got {value!r}"
        )
    return value


def int_attr(operation: Operation, name: str, default: float | None = None) -> int:
    """``number_attr`` truncated to ``int``."""
    return int(number_attr(operation, name, default))
