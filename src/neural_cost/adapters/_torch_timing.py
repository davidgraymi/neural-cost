"""Device synchronisation, timers and profiler-trace helpers for the PyTorch adapter."""

from collections.abc import Sequence
from typing import Any


def _first(*values: Any) -> Any:
    """The first value that is not ``None``."""
    return next((value for value in values if value is not None), None)


def _tensor_device(torch: Any, args: Sequence[Any], kwargs: dict[str, Any]) -> Any:
    """Device of the first tensor among the arguments, searching nested containers."""
    stack = list(args) + list(kwargs.values())
    while stack:
        value = stack.pop(0)
        if isinstance(value, torch.Tensor):
            return value.device
        if isinstance(value, dict):
            stack.extend(value.values())
        elif isinstance(value, (list, tuple)):
            stack.extend(value)
    return None


def _synchronizer(torch: Any, device: Any) -> Any:
    """A function that waits for all queued work on ``device``."""
    kind = device.type if device is not None else "cpu"
    if kind == "cuda":
        return lambda: torch.cuda.synchronize(device)
    if kind == "mps":
        return torch.mps.synchronize
    return lambda: None


class _MpsTimer:
    """GPU time of each sample from a pair of ``torch.mps.Event`` markers.

    Used as ``neural_cost.profiler.timed_samples`` hooks: the events
    bracket the calls of one sample, and ``done`` reads the elapsed GPU time
    once the sample's work has finished.  ``done`` runs after the clock stops,
    so it also samples ``torch.mps.driver_allocated_memory()``: the largest
    value seen, together with the one before timing, is the high-water mark of
    the memory the MPS allocator held from the driver.
    """

    def __init__(self, torch: Any) -> None:
        self._torch = torch
        self._begin = torch.mps.Event(enable_timing=True)
        self._end = torch.mps.Event(enable_timing=True)
        self.total = 0.0
        self.driver_high_water = int(torch.mps.driver_allocated_memory())

    def start(self) -> None:
        self._begin.record()

    def stop(self) -> None:
        self._end.record()

    def done(self) -> None:
        self._end.synchronize()
        self.total += self._begin.elapsed_time(self._end) / 1_000
        self.driver_high_water = max(
            self.driver_high_water, int(self._torch.mps.driver_allocated_memory())
        )


def _mps_high_water(
    torch: Any, function: Any, args: Sequence[Any], kwargs: dict[str, Any], sync: Any
) -> int | None:
    """Peak bytes the MPS allocator had allocated during one untimed call.

    MPS has no peak counter and the profiler records no MPS allocations, so
    the call runs under a dispatch mode that reads
    ``torch.mps.current_allocated_memory()`` after every ATen op.  The host
    allocates each op's output when it dispatches the op, so the largest
    reading is the op-level high-water mark of live tensors (parameters,
    inputs, activations and outputs); scratch memory freed inside a single
    op is not seen.  A ``torch.compile``'d function runs eagerly under the
    mode, so its figure is the eager peak, an upper bound for the compiled
    program.  Returns ``None`` if the call fails under the mode.
    """
    try:
        from torch.utils._python_dispatch import TorchDispatchMode
    except ImportError:  # pragma: no cover - very old torch
        return None
    current = torch.mps.current_allocated_memory

    class HighWater(TorchDispatchMode):
        peak = 0

        def __torch_dispatch__(
            self, func: Any, types: Any, args: Any = (), kwargs: Any = None
        ) -> Any:
            output = func(*args, **(kwargs or {}))
            self.peak = max(self.peak, int(current()))
            return output

    sync()
    mode = HighWater()
    mode.peak = int(current())
    try:
        with mode:
            function(*args, **kwargs)
        sync()
    except Exception:  # noqa: BLE001 - an op the mode cannot replay means "unknown"
        return None
    return mode.peak


def _cpu_allocation_high_water(trace: Any) -> int | None:
    """Largest net CPU allocation reached during a ``profile_memory`` trace.

    The profiler records every allocation and free as a ``[memory]`` event
    with a signed byte count.  Walking them in time order gives the bytes
    live at each moment relative to the start of the trace.
    """
    try:
        raw = trace.profiler.kineto_results.events()
    except AttributeError:  # pragma: no cover - very old torch
        return None
    deltas = sorted(
        (event.start_ns(), event.nbytes())
        for event in raw
        if event.name() == "[memory]" and str(event.device_type()).endswith("CPU")
    )
    if not deltas:
        return None
    live = high = 0
    for _, nbytes in deltas:
        live += nbytes
        high = max(high, live)
    return high


def _live_bytes(torch: Any, function: Any, args: Sequence[Any], kwargs: dict[str, Any]) -> int:
    """Bytes held by parameters, gradients, buffers, optimizer state and tensor arguments.

    ``function`` is often not the module itself but a closure around it, for
    example ``lambda x: model(x)`` or a function that calls the model under
    ``torch.no_grad()``.  The search therefore also looks through what the
    function references: closure cells, the globals its code names,
    ``functools.partial`` arguments, the instance of a bound method and
    ``__wrapped__``, following nested functions a few levels deep.  Each
    storage is counted once, however many tensors view it.
    """
    seen: set[int] = set()
    visited: set[int] = set()
    total = 0

    def add(tensor: Any) -> None:
        nonlocal total
        storage = tensor.untyped_storage()
        key = storage.data_ptr()
        if key not in seen:
            seen.add(key)
            total += storage.nbytes()

    stack: list[tuple[Any, int]] = [(function, 0)]
    stack.extend((value, 0) for value in args)
    stack.extend((value, 0) for value in kwargs.values())
    while stack:
        value, depth = stack.pop()
        if isinstance(value, torch.Tensor):
            add(value)
            continue
        if id(value) in visited or depth > _LIVE_SEARCH_DEPTH:
            continue
        visited.add(id(value))
        if isinstance(value, torch.nn.Module):
            for tensor in value.parameters():
                add(tensor)
                if tensor.grad is not None:
                    add(tensor.grad)
            for tensor in value.buffers():
                add(tensor)
        elif isinstance(value, torch.optim.Optimizer):
            stack.extend((state, depth) for state in value.state.values())
            stack.extend((group["params"], depth) for group in value.param_groups)
        elif isinstance(value, dict):
            stack.extend((item, depth) for item in value.values())
        elif isinstance(value, (list, tuple, set)):
            stack.extend((item, depth) for item in value)
        else:
            stack.extend((item, depth + 1) for item in _referenced_objects(value))
    return total


_LIVE_SEARCH_DEPTH = 3
"""How many nested functions :func:`_live_bytes` follows from the benchmarked one."""


def _referenced_objects(function: Any) -> list[Any]:
    """Objects a callable holds or names: closure cells, globals, partial arguments, ``self``.

    For any other instance, such as a callable object that keeps its model as
    an attribute, these are its attributes.  Modules and classes hold nothing
    that belongs to one call, so they yield nothing.
    """
    import functools
    import types

    if isinstance(function, (types.ModuleType, type)):
        return []
    found: list[Any] = []
    if isinstance(function, functools.partial):
        found.append(function.func)
        found.extend(function.args)
        found.extend(function.keywords.values())
        return found
    if isinstance(function, types.MethodType):
        found.extend((function.__self__, function.__func__))
        return found
    wrapped = getattr(function, "__wrapped__", None)
    if wrapped is not None:
        found.append(wrapped)
    if isinstance(function, types.FunctionType):
        for cell in function.__closure__ or ():
            try:
                found.append(cell.cell_contents)
            except ValueError:  # an empty cell: the variable was never assigned
                pass
        names = function.__globals__
        found.extend(names[name] for name in function.__code__.co_names if name in names)
    else:
        found.extend(getattr(function, "__dict__", {}).values())
    return found


def _trace_cpu_seconds(events: Any) -> float:
    """Total CPU time in a profiler trace, counting each op once.

    ``cpu_time_total`` is inclusive: ``aten::linear`` already contains its
    ``aten::addmm`` child, so summing it over every event counts nested time
    repeatedly.  Self time partitions the trace without overlap.
    """
    return sum(event.self_cpu_time_total for event in events) / 1_000_000


def _trace_device_totals(events: Any) -> tuple[float, int]:
    """Device seconds and kernel-launching ops in a CUDA profiler trace.

    A CPU op's ``device_time_total`` includes the kernels of all its children,
    and the kernels may also appear as events of their own.  Summing the self
    device time of CPU-side ops attributes each kernel to exactly one op.
    """
    import torch

    cpu = torch.autograd.DeviceType.CPU
    seconds = 0.0
    launching_ops = 0
    for event in events:
        if getattr(event, "device_type", cpu) != cpu:
            continue  # the kernel itself; already counted under the op that launched it
        own = getattr(event, "self_device_time_total", None)
        if own is None:  # torch < 2.4
            own = event.self_cuda_time_total
        seconds += own
        launching_ops += own > 0
    return seconds / 1_000_000, launching_ops
