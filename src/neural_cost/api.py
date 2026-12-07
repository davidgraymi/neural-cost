"""High-level convenience API for adapter-backed analyses."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from .adapters.base import FrameworkAdapter
from .coverage import DEFAULT_COVERAGE_THRESHOLD
from .estimate import CostEstimate, estimate_operations

if TYPE_CHECKING:
    from .analysis import GapAnalysis
    from .hardware import HardwareSpec


def estimate_model(
    model: Any, example_inputs: Sequence[Any], adapter: FrameworkAdapter
) -> CostEstimate:
    """Estimate a model using a supplied framework adapter.

    Args:
        model: The model or function to trace.
        example_inputs: Inputs with the concrete shapes to estimate for.
        adapter: The framework adapter, such as ``TorchAdapter()``.

    Returns:
        The total FLOPs and minimum tensor traffic of the traced operations.
    """
    return estimate_operations(adapter.operations(model, example_inputs))


#: Top-level package of a class or value -> adapter name for ``get_adapter``.
_FRAMEWORK_PACKAGES = {
    "torch": "torch",
    "jax": "jax",
    "jaxlib": "jax",
    "flax": "jax",
    "equinox": "jax",
    "tensorflow": "tensorflow",
    "keras": "tensorflow",
    "tf_keras": "tensorflow",
}


def _package_framework(value: Any) -> str | None:
    """The framework whose package defines ``value``'s class (or a base class)."""
    for cls in type(value).__mro__:
        package = (cls.__module__ or "").partition(".")[0]
        if package in _FRAMEWORK_PACKAGES:
            return _FRAMEWORK_PACKAGES[package]
    return None


def _leaves(value: Any, depth: int = 0) -> Iterator[Any]:
    """Yield the non-container values in nested lists, tuples and dicts."""
    if depth < 8 and isinstance(value, (list, tuple)):
        for item in value:
            yield from _leaves(item, depth + 1)
    elif depth < 8 and isinstance(value, dict):
        for item in value.values():
            yield from _leaves(item, depth + 1)
    else:
        yield value


def infer_framework(model: Any, inputs: Sequence[Any] = ()) -> str:
    """Name the framework of ``model``, or of its inputs, for ``get_adapter``.

    The model's class decides first (a ``torch.nn.Module``, a Keras model, a
    ``jax.jit`` function or a Flax module); a plain Python function is
    identified by its input tensors.

    Args:
        model: The model or function to profile.
        inputs: Its positional inputs.

    Returns:
        ``"torch"``, ``"jax"`` or ``"tensorflow"``.

    Raises:
        ValueError: If neither the model nor any input belongs to a supported
            framework, for example a plain function of NumPy arrays.
    """
    found = _package_framework(model)
    if found is not None:
        return found
    bound = getattr(model, "__self__", None)  # a bound method such as model.apply
    if bound is not None and (found := _package_framework(bound)) is not None:
        return found
    for leaf in _leaves(tuple(inputs)):
        if (found := _package_framework(leaf)) is not None:
            return found
    raise ValueError(
        f"cannot tell which framework {model!r} uses from it or its inputs; "
        "pass adapter='torch', 'jax' or 'tensorflow' (or an adapter instance)"
    )


def _input_device(inputs: Sequence[Any]) -> Any:
    """The device the first input tensor lives on, or ``None``."""
    for leaf in _leaves(tuple(inputs)):
        device = getattr(leaf, "device", None)
        if device is not None and not callable(device):
            return device
    return None


def _input_shapes(inputs: Sequence[Any]) -> tuple[tuple[int, ...], ...]:
    """The shapes of the input tensors, in order; values without a shape are skipped."""
    shapes = []
    for leaf in _leaves(tuple(inputs)):
        shape = getattr(leaf, "shape", None)
        if shape is None:
            continue
        try:
            shapes.append(tuple(int(dimension) for dimension in shape))
        except (TypeError, ValueError):  # symbolic or unknown dimensions
            continue
    return tuple(shapes)


def profile(
    model: Any,
    *inputs: Any,
    adapter: FrameworkAdapter | str | None = None,
    hardware: HardwareSpec | None = None,
    warmup: int = 10,
    repeats: int = 30,
    min_sample_seconds: float | None = None,
    benchmark_memory: bool = True,
    coverage_threshold: float = DEFAULT_COVERAGE_THRESHOLD,
) -> GapAnalysis:
    """Trace, time and roofline-score ``model(*inputs)`` in one call.

    The steps are those of the manual workflow: pick an adapter, trace the
    operations, time the model with the adapter's synchronizing
    ``benchmark``, detect the hardware of the device the model ran on, and
    call ``analyze_gap``. Each step can be overridden.

    Args:
        model: A ``torch.nn.Module``, a Keras model, a (jitted) JAX function,
            or any callable whose inputs are framework tensors.
        *inputs: The positional inputs, with the shapes and device to profile.
        adapter: An adapter instance or a ``get_adapter`` name such as
            ``"torch"``. Default: inferred from ``model`` and ``inputs``.
        hardware: The spec to score against. Default: ``detect_hardware`` for
            the device the measurement ran on (falling back to the inputs'
            device).
        warmup: Untimed calls before timing.
        repeats: Timed samples.
        min_sample_seconds: If set, each sample times back-to-back calls until
            it lasts at least this long, which amortizes device sync for
            very short calls.
        benchmark_memory: Whether hardware detection may run a short memory
            bandwidth benchmark. Ignored when ``hardware`` is given.
        coverage_threshold: Coverage below this fraction adds a warning.

    Returns:
        The ``GapAnalysis``, with the operations, measurement, hardware,
        coverage and input shapes attached. ``report.save(path)`` keeps it for
        ``neural-cost diff``. ``print(report)`` shows it.

    Raises:
        ValueError: If no adapter is given and the framework can't be
            inferred.
    """
    from .adapters import get_adapter
    from .analysis import analyze_gap
    from .hardware_detect import detect_hardware, normalize_device_type

    if adapter is None:
        adapter = infer_framework(model, inputs)
    if isinstance(adapter, str):
        adapter = get_adapter(adapter)
    operations = list(adapter.operations(model, inputs))
    measurement = adapter.benchmark(
        model,
        *inputs,
        warmup=warmup,
        repeats=repeats,
        min_sample_seconds=min_sample_seconds,
    )
    if hardware is None:
        device: Any = measurement.device
        if normalize_device_type(device) is None:
            input_device = _input_device(inputs)
            device = str(input_device) if input_device is not None else None
        hardware, _ = detect_hardware(device=device, benchmark_memory=benchmark_memory)
    report = analyze_gap(
        estimate_operations(operations),
        measurement,
        hardware,
        operations=operations,
        coverage=adapter.coverage,
        coverage_threshold=coverage_threshold,
    )
    return replace(report, input_shapes=_input_shapes(inputs))
