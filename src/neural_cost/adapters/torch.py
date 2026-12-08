"""PyTorch module adapter (available only when PyTorch is installed)."""

from collections.abc import Sequence
from dataclasses import dataclass
from statistics import median
from time import perf_counter_ns
from typing import Any

from ..coverage import Coverage
from ..operations import Operation
from ..profiler import Measurement
from ._errors import annotate_trace_error
from ._torch_shapes import (
    _FREE_MODULES,
    _conv_shapes,
    _conv_types,
    _pool_types,
    _pool_window,
    _sdpa_attrs,
)
from ._torch_timing import (
    _cpu_allocation_high_water,
    _first,
    _live_bytes,
    _mps_high_water,
    _MpsTimer,
    _synchronizer,
    _tensor_device,
    _trace_cpu_seconds,
    _trace_device_totals,
)
from .base import FrameworkAdapter

# ATen kernels that correspond to operations the hook adapter captures
# (contractions, normalization, attention, embedding, pooling, RNN cells).
_HEAVY_KERNEL_PREFIXES = (
    "addmm",
    "mm",
    "bmm",
    "baddbmm",
    "matmul",
    "linear",
    "conv",
    "convolution",
    "mkldnn_convolution",
    "mps_convolution",
    "cudnn",
    "miopen",
    "native_layer_norm",
    "native_batch_norm",
    "native_group_norm",
    "batch_norm",
    "rms_norm",
    "fused_rms_norm",
    "embedding",
    "native_multi_head_attention",
    "scaled_dot_product",
    "efficient_attention",
    "flash_attention",
    "lstm",
    "gru",
    "rnn",
    "thnn_fused",
    "adaptive_avg_pool",
    "avg_pool",
    "max_pool",
)


@dataclass(frozen=True, slots=True)
class KernelRecord:
    """One dispatched ATen kernel: name, bytes read + written, and dispatch level."""

    name: str
    bytes: int
    heavy: bool
    python_dispatch: bool


class TorchAdapter(FrameworkAdapter):
    """Capture PyTorch module calls through forward hooks.

    Captures ``Linear``, 1-D to 3-D (transposed) convolution and pooling,
    ``Embedding``, ``RNN``, ``GRU``, ``LSTM``, ``MultiheadAttention``,
    ``LayerNorm`` and ``BatchNorm`` modules.

    ``benchmark`` always times a loop with no profiler attached.  With
    ``use_profiler=True`` (the default) it then runs a separate profiled pass
    for trace statistics and CPU peak memory; ``use_profiler=False`` skips
    that pass and halves the benchmark's run time.

    Args:
        use_profiler: Run the extra profiled pass in ``benchmark``.
    """

    name = "pytorch"

    def __init__(self, use_profiler: bool = True) -> None:
        self.use_profiler = use_profiler
        self.coverage: Coverage | None = None

    def operations(self, model: Any, example_inputs: Sequence[Any]) -> Sequence[Operation]:
        """Trace ``model`` on ``example_inputs`` and return its portable operations."""
        try:
            import torch
        except ImportError as error:  # pragma: no cover - depends on optional package
            raise ImportError("Install neural-cost[torch] to use TorchAdapter") from error

        _CONV_TYPES = _conv_types(torch)
        _POOL_TYPES = _pool_types(torch)
        captured: list[Operation] = []
        hooks = []

        def dtype_bytes(tensor: Any) -> int:
            return tensor.element_size()

        # MultiheadAttention key length and causal flag, recorded by a pre-hook
        # because forward hooks do not see keyword arguments.
        mha_calls: dict[int, tuple[int | None, bool]] = {}

        def hook(name: str, module: Any):
            def record(_module: Any, inputs: tuple[Any, ...], output: Any) -> None:
                if not inputs:
                    return
                source = inputs[0]
                if not isinstance(source, torch.Tensor):
                    return
                if isinstance(module, torch.nn.Linear):
                    if not isinstance(output, torch.Tensor):
                        return
                    captured.append(
                        Operation(
                            name,
                            "linear",
                            (tuple(source.shape), tuple(module.weight.T.shape)),
                            tuple(output.shape),
                            dtype_bytes(source),
                            {
                                "parameter_bytes": sum(
                                    p.numel() * p.element_size()
                                    for p in module.parameters(recurse=False)
                                ),
                                "parameter_id": id(module.weight),
                            },
                        )
                    )
                elif isinstance(module, _CONV_TYPES):
                    if not isinstance(output, torch.Tensor):
                        return
                    kind, conv_inputs, conv_output, conv_attrs = _conv_shapes(
                        tuple(source.shape),
                        tuple(module.weight.shape),
                        tuple(output.shape),
                        module.groups,
                        bool(module.transposed),
                    )
                    captured.append(
                        Operation(
                            name,
                            kind,
                            conv_inputs,
                            conv_output,
                            dtype_bytes(source),
                            {
                                "parameter_bytes": sum(
                                    p.numel() * p.element_size()
                                    for p in module.parameters(recurse=False)
                                ),
                                "parameter_id": id(module.weight),
                                **conv_attrs,
                            },
                        )
                    )
                elif isinstance(module, _POOL_TYPES):
                    if not isinstance(output, torch.Tensor):
                        return
                    captured.append(
                        Operation(
                            name,
                            "pooling",
                            (tuple(source.shape),),
                            tuple(output.shape),
                            dtype_bytes(source),
                            {
                                "kernel_size": _pool_window(
                                    module, tuple(source.shape), tuple(output.shape)
                                )
                            },
                        )
                    )
                elif isinstance(module, torch.nn.Embedding):
                    if not isinstance(output, torch.Tensor):
                        return
                    captured.append(
                        Operation(
                            name,
                            "embedding",
                            (tuple(source.shape),),
                            tuple(output.shape),
                            dtype_bytes(module.weight),
                            {
                                "parameter_bytes": module.weight.numel()
                                * module.weight.element_size(),
                                "parameter_id": id(module.weight),
                            },
                        )
                    )
                elif isinstance(module, (torch.nn.RNN, torch.nn.GRU, torch.nn.LSTM)):
                    # Unroll as input×hidden + hidden×hidden linears per layer per direction.
                    if not isinstance(output, (tuple, list)):
                        return
                    directions = 2 if module.bidirectional else 1
                    gates = (
                        4
                        if isinstance(module, torch.nn.LSTM)
                        else (3 if isinstance(module, torch.nn.GRU) else 1)
                    )
                    if source.dim() >= 3:
                        steps = source.shape[1] if module.batch_first else source.shape[0]
                        batch = source.shape[0] if module.batch_first else source.shape[1]
                    else:  # unbatched (L, H_in)
                        steps, batch = source.shape[0], 1
                    in_size = source.shape[-1]
                    h = module.hidden_size
                    for layer in range(module.num_layers):
                        layer_in = in_size if layer == 0 else h * directions
                        for direction in range(directions):
                            suffix = f"l{layer}" + ("_reverse" if direction else "")
                            tag = f"{name}.layer{layer}" + (".reverse" if direction else "")
                            # The input projection is one GEMM over all timesteps; the
                            # recurrent projection is T dependent (B, H) GEMMs.
                            for proj, width, rows, repeat in (
                                ("ih", layer_in, batch * steps, 1),
                                ("hh", h, batch, steps),
                            ):
                                weight = getattr(module, f"weight_{proj}_{suffix}")
                                bias = getattr(module, f"bias_{proj}_{suffix}", None)
                                tensors = [weight] + ([bias] if bias is not None else [])
                                attrs: dict[str, Any] = {
                                    "parameter_bytes": sum(
                                        t.numel() * t.element_size() for t in tensors
                                    ),
                                    "parameter_id": id(weight),
                                }
                                if repeat > 1:
                                    attrs["repeat"] = repeat
                                captured.append(
                                    Operation(
                                        f"{tag}.{proj}",
                                        "linear",
                                        ((rows, width), (width, gates * h)),
                                        (rows, gates * h),
                                        source.element_size(),
                                        attrs,
                                    )
                                )
                elif isinstance(module, torch.nn.MultiheadAttention):
                    if not isinstance(output, (tuple, list, torch.Tensor)):
                        return
                    out_tensor = output[0] if isinstance(output, (tuple, list)) else output
                    if not isinstance(out_tensor, torch.Tensor):
                        return
                    embed_dim = module.embed_dim
                    num_heads = module.num_heads
                    if source.dim() >= 3:
                        batch_first = bool(getattr(module, "batch_first", False))
                        seq_len = source.shape[1] if batch_first else source.shape[0]
                        batch = source.shape[0] if batch_first else source.shape[1]
                    else:  # unbatched (L, E)
                        seq_len, batch = source.shape[0], 1
                    kv_len, is_causal = mha_calls.pop(id(module), (None, False))
                    mha_attrs: dict[str, Any] = {}
                    if kv_len is not None and kv_len != seq_len:
                        mha_attrs["kv_len"] = kv_len
                    if is_causal:
                        mha_attrs["causal"] = True
                    captured.append(
                        Operation(
                            name,
                            "attention",
                            (tuple(source.shape),),
                            (seq_len, batch, embed_dim),
                            dtype_bytes(source),
                            {
                                "num_heads": num_heads,
                                "seq_len": seq_len,
                                # out_proj is a child module, so recurse.
                                "parameter_bytes": sum(
                                    p.numel() * p.element_size() for p in module.parameters()
                                ),
                                "parameter_id": id(module.in_proj_weight)
                                if module.in_proj_weight is not None
                                else id(module),
                                **mha_attrs,
                            },
                        )
                    )
                else:  # LayerNorm, BatchNorm or RMSNorm: the rest of the tracked modules
                    if not isinstance(output, torch.Tensor):
                        return
                    if (
                        hasattr(torch.nn, "RMSNorm") and isinstance(module, torch.nn.RMSNorm)
                    ) or module.__class__.__name__ == "RMSNorm":
                        kind = "rmsnorm"
                    elif isinstance(module, torch.nn.LayerNorm):
                        kind = "layernorm"
                    else:
                        kind = "batchnorm"
                    norm_attrs: dict[str, int | float | tuple[int, ...]] = {}
                    if hasattr(module, "weight") and module.weight is not None:
                        norm_attrs["parameter_bytes"] = sum(
                            p.numel() * p.element_size() for p in module.parameters(recurse=False)
                        )
                        norm_attrs["parameter_id"] = id(module.weight)
                    captured.append(
                        Operation(
                            name,
                            kind,
                            (tuple(source.shape),),
                            tuple(output.shape),
                            dtype_bytes(source),
                            norm_attrs,
                        )
                    )

            return record

        _tracked_list: list[type[Any]] = [
            torch.nn.Linear,
            *_CONV_TYPES,
            *_POOL_TYPES,
            torch.nn.Embedding,
            torch.nn.RNN,
            torch.nn.GRU,
            torch.nn.LSTM,
            torch.nn.MultiheadAttention,
            torch.nn.LayerNorm,
            torch.nn.BatchNorm1d,
            torch.nn.BatchNorm2d,
            torch.nn.BatchNorm3d,
        ]
        if hasattr(torch.nn, "RMSNorm"):
            _tracked_list.append(torch.nn.RMSNorm)
        _TRACKED = tuple(_tracked_list)
        # MultiheadAttention may dispatch to scaled_dot_product_attention internally;
        # its hook already accounts for the full attention cost, so suppress the
        # functional capture while inside one.
        mha_depth = [0]

        def enter_mha(module: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
            mha_depth[0] += 1
            key = args[1] if len(args) > 1 else kwargs.get("key")
            kv_len = None
            if isinstance(key, torch.Tensor) and key.dim() >= 2:  # (S, E) when unbatched
                batch_first = key.dim() >= 3 and getattr(module, "batch_first", False)
                kv_len = key.shape[1] if batch_first else key.shape[0]
            is_causal = args[7] if len(args) > 7 else kwargs.get("is_causal", False)
            mha_calls[id(module)] = (kv_len, bool(is_causal))

        def exit_mha(*_args: Any) -> None:
            mha_depth[0] -= 1

        # Coverage: every tracked module, plus leaf modules outside tracked
        # subtrees, is a unit; record which ones actually execute.
        units: dict[int, tuple[str, bool]] = {}
        called: set[int] = set()
        tracked_prefixes: list[str] = []
        for name, module in model.named_modules():
            tracked = isinstance(module, _TRACKED) or module.__class__.__name__ == "RMSNorm"
            if any(name.startswith(prefix + ".") for prefix in tracked_prefixes):
                continue
            if tracked:
                tracked_prefixes.append(name)
            if tracked or not any(True for _ in module.children()):
                units[id(module)] = (module.__class__.__name__, tracked)
                hooks.append(module.register_forward_hook(lambda mod, *_: called.add(id(mod))))

        # Modules entered but not yet left: when the forward pass raises, the
        # last one is where it failed.
        active: list[str] = []

        def enter(path: str):
            def push(*_args: Any) -> None:
                active.append(path)

            return push

        def leave(*_args: Any) -> None:
            active.pop()  # every forward hook follows its own pre-hook

        for name, module in model.named_modules():
            label = f"module '{name}' ({type(module).__name__})" if name else type(module).__name__
            hooks.append(module.register_forward_pre_hook(enter(label)))
            hooks.append(module.register_forward_hook(leave))

        for name, module in model.named_modules():
            if isinstance(module, _TRACKED) or module.__class__.__name__ == "RMSNorm":
                if isinstance(module, torch.nn.MultiheadAttention):
                    hooks.append(module.register_forward_pre_hook(enter_mha, with_kwargs=True))
                    hooks.append(module.register_forward_hook(exit_mha))
                hooks.append(
                    module.register_forward_hook(hook(name or module.__class__.__name__, module))
                )

        was_training = model.training
        orig_sdpa = getattr(torch.nn.functional, "scaled_dot_product_attention", None)
        sdpa_counter = [0]
        if orig_sdpa is not None:

            def wrapped_sdpa(query, key, value, *args, **kwargs):
                out = orig_sdpa(query, key, value, *args, **kwargs)
                if (
                    mha_depth[0] == 0
                    and isinstance(query, torch.Tensor)
                    and isinstance(out, torch.Tensor)
                ):
                    sdpa_counter[0] += 1
                    q_shape = tuple(query.shape)
                    k_shape = tuple(key.shape) if isinstance(key, torch.Tensor) else q_shape
                    v_shape = tuple(value.shape) if isinstance(value, torch.Tensor) else q_shape
                    is_causal = kwargs.get("is_causal", args[2] if len(args) > 2 else False)
                    captured.append(
                        Operation(
                            f"scaled_dot_product_attention_{sdpa_counter[0]}",
                            "attention",
                            (q_shape, k_shape, v_shape),
                            tuple(out.shape),
                            dtype_bytes(query),
                            _sdpa_attrs(q_shape, k_shape, bool(is_causal)),
                        )
                    )
                return out

            torch.nn.functional.scaled_dot_product_attention = wrapped_sdpa

        try:
            model.eval()
            with torch.no_grad():
                model(*example_inputs)
        except Exception as error:
            annotate_trace_error(
                error, "torch", model, example_inputs, active[-1] if active else None
            )
            raise
        finally:
            if orig_sdpa is not None:
                torch.nn.functional.scaled_dot_product_attention = orig_sdpa
            for registered_hook in hooks:
                registered_hook.remove()
            model.train(was_training)
        modeled = free = 0
        unmodeled: list[str] = []
        for key, (class_name, tracked) in units.items():
            if key not in called:
                continue
            if tracked:
                modeled += 1
            elif class_name in _FREE_MODULES:
                free += 1
            else:
                unmodeled.append(class_name)
        self.coverage = Coverage.from_counts(modeled, free, unmodeled, unit="modules")
        return captured

    def count_kernels(self, model: Any, example_inputs: Sequence[Any]) -> int:
        """Count ATen operator dispatches in one forward pass (≈ kernels launched in eager)."""
        return len(self.trace_kernels(model, example_inputs))

    def trace_kernels(self, model: Any, example_inputs: Sequence[Any]) -> list[KernelRecord]:
        """Record every ATen kernel one forward pass dispatches, with its traffic.

        A ``TorchDispatchMode`` sees each operator that reaches a backend
        kernel, including activations, residual adds and copies that forward
        hooks never capture; view/metadata ops (no kernel) are skipped.  A
        ``TorchFunctionMode`` marks which kernels were the first issued by a
        Python-level call: only those pay Python dispatch overhead, while
        kernels a C++ composite issues internally (e.g. the per-timestep ops of
        an eager CPU LSTM) do not.
        """
        try:
            import torch
            from torch.overrides import TorchFunctionMode
            from torch.utils._python_dispatch import TorchDispatchMode
        except ImportError as error:  # pragma: no cover
            raise ImportError("Install neural-cost[torch] to use TorchAdapter") from error

        records: list[KernelRecord] = []
        call_state = {"depth": 0, "fresh": False}

        def tensor_bytes(value: Any) -> int:
            if isinstance(value, torch.Tensor):
                return value.numel() * value.element_size()
            if isinstance(value, (list, tuple)):
                return sum(tensor_bytes(v) for v in value)
            return 0

        def is_view(func: Any) -> bool:
            schema = getattr(func, "_schema", None)
            returns = schema.returns if schema is not None else ()
            return bool(returns) and all(
                r.alias_info is not None and not r.alias_info.is_write for r in returns
            )

        class _Calls(TorchFunctionMode):
            def __torch_function__(self, func, types, args=(), kwargs=None):
                call_state["depth"] += 1
                # The mode is disabled inside its own handler, so calls do not nest here.
                if call_state["depth"] == 1:  # pragma: no branch
                    call_state["fresh"] = True
                try:
                    return func(*args, **(kwargs or {}))
                finally:
                    call_state["depth"] -= 1

        class _Kernels(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                out = func(*args, **(kwargs or {}))
                if not is_view(func):
                    name = func.name() if hasattr(func, "name") else str(func)
                    short = name.split("::")[-1].split(".")[0]
                    records.append(
                        KernelRecord(
                            name,
                            tensor_bytes(list(args)) + tensor_bytes(out),
                            short.lstrip("_").startswith(_HEAVY_KERNEL_PREFIXES),
                            python_dispatch=call_state["fresh"] or call_state["depth"] == 0,
                        )
                    )
                    call_state["fresh"] = False
                return out

        with torch.no_grad(), _Calls(), _Kernels():
            model(*example_inputs)
        return records

    def replay(self, operations: Sequence[Operation], device: Any = None) -> list[float | None]:
        """Time each operation in isolation on ``device`` (see ``_torch_replay``).

        Returns per-operation seconds (multiplied by ``repeat``) or ``None``
        where an operation kind cannot be synthesized.  Pass the result to
        ``neural_cost.attribute_gap`` as ``isolated_seconds`` to split
        kernel inefficiency from composition effects.
        """
        from ._torch_replay import replay_operations

        return replay_operations(operations, device)

    def calibrate(self, device: Any = None, *, dtype: Any = None, quick: bool = False):
        """Measure size-dependent FLOP/s, bandwidth, dispatch and sync cost on ``device``.

        Returns a ``neural_cost.attribution.HardwareCalibration`` with
        ``flops_curve`` (square matmuls, 32² … 4096²) and ``bandwidth_curve``
        (copies, 64 KiB … 256 MiB) so cache-resident and small kernels are
        modeled at the rate they actually achieve.  Per-kernel dispatch is
        subtracted from every probe, matching the additive model
        ``T = sync + kernels × dispatch + Σ kernel time``.
        """
        try:
            import torch
        except ImportError as error:  # pragma: no cover
            raise ImportError("Install neural-cost[torch] to use TorchAdapter") from error
        from ..attribution import HardwareCalibration

        device = torch.device(device or "cpu")
        dtype = dtype or torch.float32

        from ._torch_replay import make_sync
        from ._torch_replay import per_call as _per_call

        sync = make_sync(torch, device)

        def per_call(fn: Any, **kwargs: Any) -> float:
            return _per_call(fn, sync, **kwargs)

        # 1. Dispatch: steady-state cost of a tiny kernel.
        tiny = torch.zeros(1, device=device, dtype=dtype)
        out = torch.empty_like(tiny)
        dispatch = per_call(lambda: torch.add(tiny, 1, out=out), reps=2000)
        asynchronous = device.type in {"cuda", "mps"}

        # 2. Per-call synchronization latency: one tiny kernel + sync, minus dispatch.
        sync_latency = float("inf")
        for _ in range(20):
            start = perf_counter_ns()
            torch.add(tiny, 1, out=out)
            sync()
            sync_latency = min(sync_latency, (perf_counter_ns() - start) / 1e9)
        sync_latency = max(0.0, sync_latency - dispatch)

        def kernel_time(seconds: float) -> float:
            # Synchronous dispatch adds to every kernel; asynchronous launches overlap
            # execution, so the back-to-back time already is the kernel time.
            return seconds if asynchronous else max(seconds - dispatch, 0.01 * seconds)

        # 3. Compute curve: square matmuls.
        sizes: tuple[int, ...] = (64, 256, 1024) if quick else (32, 64, 128, 256, 512, 1024, 2048)
        if device.type != "cpu" and not quick:
            sizes += (4096,)
        flops_curve = []
        for n in sizes:
            a = torch.randn(n, n, device=device, dtype=dtype)
            b = torch.randn(n, n, device=device, dtype=dtype)
            seconds = kernel_time(per_call(lambda a=a, b=b: torch.mm(a, b)))
            flops_curve.append((2.0 * n**3, 2.0 * n**3 / seconds))

        # 4. Bandwidth curve: copies (read + write) from cache-resident to DRAM-sized.
        mib = 1024 * 1024
        copy_sizes = (
            (mib // 16, 4 * mib, 64 * mib)
            if quick
            else (mib // 16, mib // 4, mib, 4 * mib, 16 * mib, 64 * mib, 256 * mib)
        )
        bandwidth_curve = []
        for size in copy_sizes:
            src = torch.ones(size // tiny.element_size(), device=device, dtype=dtype)
            dst = torch.empty_like(src)
            seconds = kernel_time(per_call(lambda s=src, d=dst: d.copy_(s)))
            bandwidth_curve.append((2.0 * size, 2.0 * size / seconds))
            del src, dst

        return HardwareCalibration(
            achievable_flops=max(rate for _, rate in flops_curve),
            achievable_bandwidth=bandwidth_curve[-1][1],
            dispatch_seconds=dispatch,
            call_overhead_seconds=sync_latency,
            source=f"torch microbenchmarks ({device}, {str(dtype).replace('torch.', '')})",
            flops_curve=tuple(flops_curve),
            bandwidth_curve=tuple(bandwidth_curve),
            async_dispatch=asynchronous,
        )

    def benchmark(
        self,
        function: Any,
        *args: Any,
        warmup: int = 3,
        repeats: int = 10,
        min_sample_seconds: float | None = None,
        **kwargs: Any,
    ) -> Measurement:
        """Time ``function`` and collect device memory and profiler telemetry.

        The timed samples always come from a loop with no profiler attached:
        ``torch.profiler`` adds per-operator overhead (15-20 % on small models)
        that would otherwise inflate the latency.  With ``use_profiler=True``
        a second, separate profiled pass of ``repeats`` iterations fills in
        ``trace_event_count``, ``trace_device_time_seconds`` and, on CPU, the
        peak memory.  ``min_sample_seconds`` batches short calls into longer
        samples (see ``neural_cost.profiler.timed_samples``).
        """
        from dataclasses import replace

        timed = self._time(
            function,
            *args,
            warmup=warmup,
            repeats=repeats,
            min_sample_seconds=min_sample_seconds,
            **kwargs,
        )
        if not getattr(self, "use_profiler", True):
            return timed
        traced = self.trace(function, *args, warmup=0, repeats=repeats, **kwargs)
        return replace(
            timed,
            peak_memory_bytes=_first(timed.peak_memory_bytes, traced.peak_memory_bytes),
            allocated_memory_bytes=_first(
                timed.allocated_memory_bytes, traced.allocated_memory_bytes
            ),
            reserved_memory_bytes=_first(timed.reserved_memory_bytes, traced.reserved_memory_bytes),
            trace_event_count=traced.trace_event_count,
            trace_device_time_seconds=_first(
                traced.trace_device_time_seconds, timed.trace_device_time_seconds
            ),
        )

    def _time(
        self,
        function: Any,
        *args: Any,
        warmup: int = 3,
        repeats: int = 10,
        min_sample_seconds: float | None = None,
        **kwargs: Any,
    ) -> Measurement:
        """Synchronized wall-clock timing with no profiler attached.

        CUDA reports allocator counters reset after warmup.  MPS reports the
        GPU time of each sample from ``torch.mps.Event`` pairs.  It has no peak
        counter, so its peak comes from one extra, untimed call that samples
        the allocator after every op (see ``_mps_high_water``), and its
        reserved memory is the largest ``driver_allocated_memory()`` sampled
        before timing and after each sample.
        """
        import torch

        from ..profiler import timed_samples

        if warmup < 0 or repeats < 1:
            raise ValueError(
                f"warmup must be non-negative and repeats must be at least one, got "
                f"warmup={warmup}, repeats={repeats}; the defaults are warmup=3, repeats=10"
            )
        device = _tensor_device(torch, args, kwargs)
        kind = device.type if device is not None else "cpu"
        sync = _synchronizer(torch, device)

        for _ in range(warmup):
            function(*args, **kwargs)
        sync()
        if kind == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        timer = _MpsTimer(torch) if kind == "mps" else None
        samples, calls, overhead = timed_samples(
            lambda: function(*args, **kwargs),
            lambda output: sync(),
            warmup=0,
            repeats=repeats,
            min_sample_seconds=min_sample_seconds,
            hooks=timer,
        )
        peak = allocated = reserved = None
        if kind == "cuda":
            peak = torch.cuda.max_memory_allocated(device)
            allocated = torch.cuda.memory_allocated(device)
            reserved = torch.cuda.max_memory_reserved(device)
        elif kind == "mps" and timer is not None:
            allocated = torch.mps.current_allocated_memory()
            peak = _mps_high_water(torch, function, args, kwargs, sync)
            reserved = max(timer.driver_high_water, torch.mps.driver_allocated_memory())
        return Measurement(
            median(samples),
            tuple(samples),
            peak,
            str(device or "cpu"),
            allocated,
            reserved,
            # GPU time for ``repeats`` calls, like the profiler's figure.
            trace_device_time_seconds=timer.total / calls if timer is not None else None,
            calls_per_sample=calls,
            sync_overhead_seconds=overhead,
        )

    def trace(
        self, function: Any, *args: Any, warmup: int = 3, repeats: int = 10, **kwargs: Any
    ) -> Measurement:
        """Profile ``repeats`` iterations with ``torch.profiler``.

        The returned samples include profiler overhead; ``benchmark``
        times a separate, unprofiled loop.  Device time is the self time of
        each op, so nested ops are counted once.  On MPS the profiler sees only
        host-side op time, so device time is ``None`` there; ``benchmark``
        reports GPU time from ``torch.mps.Event`` pairs instead.  CPU peak memory is the
        high-water mark of the profiler's allocation timeline on top of the
        parameters and inputs that were live before the first iteration.
        """
        try:
            import torch
        except ImportError as error:  # pragma: no cover
            raise ImportError("Install neural-cost[torch] to use TorchAdapter") from error
        if warmup < 0 or repeats < 1:
            raise ValueError(
                f"warmup must be non-negative and repeats must be at least one, got "
                f"warmup={warmup}, repeats={repeats}; the defaults are warmup=3, repeats=10"
            )
        device = _tensor_device(torch, args, kwargs)
        kind = device.type if device is not None else "cpu"
        sync = _synchronizer(torch, device)
        for _ in range(warmup):
            function(*args, **kwargs)
        sync()
        if kind == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        activities = [torch.profiler.ProfilerActivity.CPU]
        if kind == "cuda":
            activities.append(torch.profiler.ProfilerActivity.CUDA)
        samples: list[float] = []
        with torch.profiler.profile(
            activities=activities, profile_memory=kind in {"cuda", "cpu"}
        ) as trace:
            for _ in range(repeats):
                start = perf_counter_ns()
                function(*args, **kwargs)
                sync()
                samples.append((perf_counter_ns() - start) / 1_000_000_000)
        events = trace.events()
        peak = allocated = reserved = None
        device_time: float | None
        if kind == "cuda":
            peak = torch.cuda.max_memory_allocated(device)
            allocated = torch.cuda.memory_allocated(device)
            reserved = torch.cuda.max_memory_reserved(device)
            device_time, event_count = _trace_device_totals(events)
        elif kind == "mps":
            allocated = torch.mps.current_allocated_memory()
            reserved = torch.mps.driver_allocated_memory()
            # The profiler records only host-side dispatch on MPS, not GPU time.
            device_time = None
            event_count = len(events)
        else:
            high_water = _cpu_allocation_high_water(trace)
            if high_water is not None:
                peak = _live_bytes(torch, function, args, kwargs) + high_water
            allocated = reserved = peak
            device_time = _trace_cpu_seconds(events)
            event_count = len(events)
        return Measurement(
            median(samples),
            tuple(samples),
            peak,
            str(device) if device else "cpu",
            allocated,
            reserved,
            event_count,
            device_time,
        )
