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
everything after an out-of-memory error.
"""

from __future__ import annotations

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
from benchmarks.suites import Context, release_memory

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
    groups: dict[str, dict[int, list[Case]]] = {}
    for case in cases:
        groups.setdefault(case.workload, {}).setdefault(case.batch, []).append(case)

    for arch, batches in groups.items():
        stop: str | None = None  # set once a batch is too large: larger ones are skipped
        for batch, group in batches.items():
            if stop is not None:
                for case in group:
                    yield Result.for_case(case, config, SKIPPED, stop)
                continue
            try:
                built = BUILDERS[ctx.framework](ctx, arch, batch)
            except Exception as exc:  # noqa: BLE001 - one row per case, then carry on
                for case in group:
                    yield error_result(case, config, exc)
                if is_out_of_memory(exc):
                    stop = f"batch {batch} ran out of memory"
                release_memory()
                continue
            too_big = ctx.exceeds_budget(built.profile.memory)
            if too_big is not None:
                for case in group:
                    yield Result.for_case(case, config, SKIPPED, too_big)
                stop = f"batch {batch} already exceeds the memory budget"
                del built
                release_memory()
                continue
            memory = built.profile.memory
            extra_base = {
                "architecture": configs.describe(arch, config.scale),
                "memory_min_bytes": memory.inference_minimum_bytes,
                "memory_conservative_bytes": memory.inference_conservative_bytes,
            }
            for case in group:
                if stop is not None:  # an earlier variant at this batch ran out of memory
                    yield Result.for_case(case, config, SKIPPED, stop)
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
                    yield result
                except Exception as exc:  # noqa: BLE001
                    yield error_result(case, config, exc)
                    if is_out_of_memory(exc):
                        stop = f"batch {batch} ran out of memory"
            del built
            release_memory()
