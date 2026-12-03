"""Architecture sweep: the same networks in PyTorch, JAX and TensorFlow on every device.

Grid: architecture × batch × variant (``eager``, ``compiled``).  Every
framework builds the architecture from ``benchmarks/models/configs.py``, so a
given ``--scale`` is the same network, with the same FLOPs and parameters,
everywhere.  The batches, variants and settings are the same on the CPU and on
every accelerator.

* ``eager``: the model called directly (PyTorch eager, JAX op-by-op dispatch,
  TensorFlow eager).
* ``compiled``: ``torch.compile``, ``jax.jit``, ``tf.function(jit_compile=True)``.
  XLA's CPU backend has no fast depthwise-convolution kernel, so TensorFlow's
  compiled ConvNeXt can be slower than eager on the CPU (issue #121).  Plain
  ``tf.function`` avoids that, but it is slower than XLA on every other
  architecture, so ``compiled`` stays XLA, the same compiler as ``jax.jit``.

A configuration whose estimated footprint does not fit the device's memory
budget is skipped, along with every larger batch of that architecture; so is
everything after an out-of-memory error.  The inference estimate comes from the
shared model tables, not the framework's traced graph, so every framework
skips the same configurations.

On jax-mps the peak-memory counter is a process-wide high-water mark, so the
configurations run from the smallest expected footprint to the largest, and a
case that still has no peak says why in ``extra["peak_memory_note"]``.
"""

from __future__ import annotations

import sys
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from typing import Any

from benchmarks.harness import (
    SKIPPED,
    UNSUPPORTED,
    VARIANTS,
    Case,
    Result,
    error_result,
    is_out_of_memory,
    measure,
)
from benchmarks.models import configs, get_available_models, get_model
from benchmarks.suites import Context, by_expected_memory, note_missing_peak, release_memory

SUITE = "models"

COMPILERS = {
    "torch": "torch.compile",
    "jax": "jax.jit",
    "tensorflow": "tf.function(jit_compile=True)",
}

#: FLOPs of one step relative to a forward pass.
MODE_FLOP_MULTIPLIER = {"inference": 1.0, "backward_only": 2.0, "train_step": 3.0}

#: (precisions, modes) each framework implements in this suite.
SUPPORTED = {
    "torch": (("fp32", "fp16", "bf16"), ("inference", "backward_only", "train_step")),
    "jax": (("fp32", "fp16", "bf16"), ("inference",)),
    "tensorflow": (("fp32",), ("inference",)),
}


def plan(ctx: Context) -> list[Case]:
    config = ctx.config
    params = {"scale": config.scale, "precision": config.precision, "mode": config.mode}
    return [
        Case(SUITE, ctx.framework, ctx.device, arch, variant, batch, dict(params))
        for arch in get_available_models(include_legacy=config.include_legacy)
        for batch in config.model_batches()
        for variant in VARIANTS
    ]


@dataclass
class Built:
    """A model ready to time: one callable per variant plus its static profile."""

    variant: Callable[[str], Callable]
    inputs: tuple
    profile: Any
    cost: Any


def _scaled_cost(profile: Any, mode: str) -> Any:
    multiplier = MODE_FLOP_MULTIPLIER[mode]
    if multiplier == 1.0:
        return profile.cost
    return replace(profile.cost, flops=int(profile.cost.flops * multiplier))


def _build_torch(ctx: Context, arch: str, batch: int) -> Built:
    import torch

    from neural_cost import profile_model
    from neural_cost.adapters import TorchAdapter, TorchFxAdapter

    config = ctx.config
    model, inputs = get_model(arch, framework="torch", scale=config.scale, batch=batch)
    device = ctx.torch_device
    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}.get(config.precision)
    model = model.to(device).eval()
    if dtype is not None:
        model = model.to(dtype)
    inputs = tuple(
        x.to(device, dtype=dtype if dtype is not None and x.is_floating_point() else None)
        if isinstance(x, torch.Tensor)
        else x
        for x in inputs
    )
    try:  # FX traces functional calls and activations; hooks are the fallback
        profile = profile_model(model, inputs, TorchFxAdapter())
    except Exception:  # noqa: BLE001
        profile = profile_model(model, inputs, TorchAdapter())

    def variant(name: str) -> Callable:
        target = model if name == "eager" else torch.compile(model)
        if config.mode == "inference":

            def forward(*x: Any) -> Any:
                with torch.no_grad():
                    return target(*x)

            return forward
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

        def step(*x: Any) -> None:
            optimizer.zero_grad(set_to_none=True)
            out = target(*x)
            (out if isinstance(out, torch.Tensor) else out[0]).sum().backward()
            if config.mode == "train_step":
                optimizer.step()

        return step

    return Built(variant, inputs, profile, _scaled_cost(profile, config.mode))


def _build_jax(ctx: Context, arch: str, batch: int) -> Built:
    import jax
    import jax.numpy as jnp

    from neural_cost import profile_model
    from neural_cost.adapters import JaxAdapter

    config = ctx.config
    device = ctx.jax_device
    with jax.default_device(device):
        model, inputs = get_model(arch, framework="jax", scale=config.scale, batch=batch)
    dtype = {"fp16": jnp.float16, "bf16": jnp.bfloat16}.get(config.precision)
    if dtype is not None:
        inputs = jax.tree.map(
            lambda a: a.astype(dtype) if jnp.issubdtype(a.dtype, jnp.floating) else a, inputs
        )
    inputs = tuple(jax.device_put(inputs, device))  # committed: jit cannot move it elsewhere
    profile = profile_model(model, inputs, JaxAdapter())
    jitted = jax.jit(model)
    return Built(
        lambda name: model if name == "eager" else jitted,
        inputs,
        profile,
        _scaled_cost(profile, config.mode),
    )


def _build_tensorflow(ctx: Context, arch: str, batch: int) -> Built:
    import tensorflow as tf

    from neural_cost import profile_model
    from neural_cost.adapters import TensorFlowAdapter

    config = ctx.config
    device = ctx.tf_device
    with tf.device(device):
        model, inputs = get_model(arch, framework="tensorflow", scale=config.scale, batch=batch)
    profile = profile_model(model, inputs, TensorFlowAdapter())

    def eager(*x: Any) -> Any:
        with tf.device(device):
            return model(*x, training=False)

    compiled = tf.function(eager, jit_compile=True)
    return Built(
        lambda name: eager if name == "eager" else compiled,
        tuple(inputs),
        profile,
        _scaled_cost(profile, config.mode),
    )


BUILDERS = {"torch": _build_torch, "jax": _build_jax, "tensorflow": _build_tensorflow}


def _timing_adapter(ctx: Context) -> Any:
    from neural_cost.adapters import JaxAdapter, TensorFlowAdapter, TorchAdapter

    if ctx.framework == "torch":
        return TorchAdapter()
    if ctx.framework == "jax":
        # jax-mps has no profiler plugin; tracing it only logs errors.
        return JaxAdapter(trace_device_time=ctx.platform != "mps")
    return TensorFlowAdapter()


def _expected_footprints(ctx: Context, archs: set[str]) -> dict[str, tuple[int, int]]:
    """Per architecture: (parameter bytes, minimum activation bytes per sample).

    Traced from a batch-1 build on the host CPU, so estimating never touches
    the device allocator.  Activations scale with the batch, so
    ``params + batch * per_sample`` estimates
    :attr:`~neural_cost.MemoryEstimate.inference_minimum_bytes` at any batch.
    An architecture that fails to build here is left out (it runs last).
    """
    import jax

    from neural_cost import profile_model
    from neural_cost.adapters import JaxAdapter

    out: dict[str, tuple[int, int]] = {}
    with jax.default_device(jax.devices("cpu")[0]):
        for arch in archs:
            try:
                model, inputs = get_model(arch, framework="jax", scale=ctx.config.scale, batch=1)
                memory = profile_model(model, tuple(inputs), JaxAdapter()).memory
            except Exception as exc:  # noqa: BLE001 - only the order depends on it
                print(f"{arch}: no footprint estimate, runs last ({exc})", file=sys.stderr)
            else:
                out[arch] = (memory.parameter_bytes, memory.minimum_peak_activation_bytes)
                del model, inputs
    release_memory()
    return out


def _smallest_first(
    ctx: Context, groups: dict[tuple[str, int], list[Case]]
) -> dict[tuple[str, int], list[Case]]:
    """``groups`` from the smallest expected footprint to the largest (issue #142).

    For a device whose peak counter is a process-wide high-water mark, so each
    configuration raises it.  Within a configuration ``compiled`` runs before
    ``eager``: op-by-op dispatch keeps intermediates XLA would fuse away.
    """
    footprints = _expected_footprints(ctx, {arch for arch, _ in groups})

    def footprint(key: tuple[str, int]) -> int | None:
        if key[0] not in footprints:
            return None
        params, per_sample = footprints[key[0]]
        return params + key[1] * per_sample

    order = {variant: i for i, variant in enumerate(("compiled", "eager"))}
    return {
        key: sorted(groups[key], key=lambda case: order.get(case.variant, len(order)))
        for key in by_expected_memory(groups, footprint)
    }


#: Bytes per element of each precision.
DTYPE_BYTES = {"fp32": 4, "fp16": 2, "bf16": 2}


def _shared_footprint(ctx: Context, arch: str, batch: int) -> int | None:
    """Expected inference footprint of ``arch`` at ``batch``, the same in every framework.

    Worked out from the shared model tables (:func:`configs.inference_footprint`)
    rather than each framework's traced graph, so PyTorch, JAX and TensorFlow
    skip the same configurations (issue #149), and before anything is built.
    None for legacy architectures and the training modes, which only PyTorch
    runs and which keep every forward activation for the backward pass: those
    fall back to the traced estimate.
    """
    config = ctx.config
    if config.mode != "inference":
        return None
    footprint = configs.inference_footprint(
        arch, config.scale, batch, DTYPE_BYTES[config.precision]
    )
    return None if footprint is None else sum(footprint)


def run(ctx: Context, cases: list[Case]) -> Iterator[Result]:
    config = ctx.config
    precisions, modes = SUPPORTED[ctx.framework]
    if config.precision not in precisions or config.mode not in modes:
        reason = (
            f"{config.precision} {config.mode} is not implemented for {ctx.framework} "
            f"(supported: {', '.join(precisions)}; {', '.join(modes)})"
        )
        for case in cases:
            yield Result.for_case(case, config, UNSUPPORTED, reason)
        return

    adapter = _timing_adapter(ctx)
    groups: dict[tuple[str, int], list[Case]] = {}
    for case in cases:
        groups.setdefault((case.workload, case.batch), []).append(case)
    if ctx.peak_is_process_wide:
        groups = _smallest_first(ctx, groups)

    stops: dict[str, str] = {}  # arch -> why its larger batches are skipped
    for (arch, batch), group in groups.items():
        if arch in stops:
            for case in group:
                yield Result.for_case(case, config, SKIPPED, stops[arch])
            continue
        shared = _shared_footprint(ctx, arch, batch)
        too_big = ctx.exceeds_budget(shared)
        if too_big is None:
            try:
                built = BUILDERS[ctx.framework](ctx, arch, batch)
            except Exception as exc:  # noqa: BLE001 - one row per case, then carry on
                for case in group:
                    yield error_result(case, config, exc)
                if is_out_of_memory(exc):
                    stops[arch] = f"batch {batch} ran out of memory"
                release_memory()
                continue
            if shared is None:
                traced = built.profile.memory
                too_big = ctx.exceeds_budget(
                    traced.parameter_bytes + traced.conservative_peak_activation_bytes
                )
                if too_big is not None:
                    del built
                    release_memory()
        if too_big is not None:
            for case in group:
                yield Result.for_case(case, config, SKIPPED, too_big)
            stops[arch] = f"batch {batch} already exceeds the memory budget"
            continue
        memory = built.profile.memory
        extra_base = {
            "architecture": configs.describe(arch, config.scale),
            "memory_min_bytes": memory.inference_minimum_bytes,
            "memory_conservative_bytes": memory.inference_conservative_bytes,
        }
        for case in group:
            if arch in stops:  # an earlier variant at this batch ran out of memory
                yield Result.for_case(case, config, SKIPPED, stops[arch])
                continue
            compiler = COMPILERS[ctx.framework] if case.variant == "compiled" else None
            try:
                result = measure(
                    case,
                    config,
                    ctx.hardware,
                    adapter,
                    built.variant(case.variant),
                    built.inputs,
                    cost=built.cost,
                    operations=built.profile.operations,
                    param_bytes=built.profile.memory.parameter_bytes,
                    extra={**extra_base, "compiler": compiler},
                )
                if result.peak_allocated_bytes and memory.inference_minimum_bytes:
                    result.extra["memory_overhead_ratio"] = (
                        result.peak_allocated_bytes / memory.inference_minimum_bytes
                    )
                yield note_missing_peak(ctx, result)
            except Exception as exc:  # noqa: BLE001
                yield error_result(case, config, exc)
                if is_out_of_memory(exc):
                    stops[arch] = f"batch {batch} ran out of memory"
        del built
        release_memory()
