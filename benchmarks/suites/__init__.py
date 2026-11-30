"""Benchmark suites.

A suite is a module with two functions, both called inside a worker process
for one (framework, device) group:

``plan(ctx) -> list[Case]``
    Every case the group will run, before anything runs.  Pure: it may not
    import the framework, so the plan is the same on every machine.

``run(ctx, cases) -> Iterator[Result | Summary]``
    One :class:`~benchmarks.harness.Result` per planned case, in any order.
    Timed cases go through :func:`benchmarks.harness.measure`.

Add a suite by writing the module and listing it in :data:`SUITE_FRAMEWORKS`
and :data:`benchmarks.harness.SUITES`.
"""

from __future__ import annotations

import gc
import sys
from dataclasses import dataclass
from typing import Any

from benchmarks.harness import RunConfig

#: Frameworks each suite implements.  Any other framework gets one
#: ``unsupported`` row per device, so every run has the same shape.
SUITE_FRAMEWORKS: dict[str, tuple[str, ...]] = {
    "models": ("torch", "jax", "tensorflow"),
    "llm": ("torch",),
    "validation": ("torch", "jax", "tensorflow"),
}


@dataclass
class Context:
    """What a suite knows about the group it is running."""

    framework: str
    device: str  # canonical: cpu | cuda | rocm | mps
    platform: str | None  # the framework's own name for the device
    config: RunConfig
    hardware: Any  # neural_cost.HardwareSpec, or None when the device has no spec
    memory_budget_bytes: int | None = None

    @property
    def torch_device(self) -> Any:
        import torch

        return torch.device("cuda" if self.device in ("cuda", "rocm") else self.device)

    @property
    def jax_device(self) -> Any:
        import jax

        return jax.devices(self.platform or self.device)[0]

    @property
    def tf_device(self) -> str:
        return "/CPU:0" if self.device == "cpu" else "/GPU:0"

    def exceeds_budget(self, memory: Any) -> str | None:
        """Why a model with this :class:`~neural_cost.MemoryEstimate` would not fit, or None.

        Every framework on a device uses the same budget and estimate, so they
        skip the same configurations.  Some backends (jax-mps) never raise an
        out-of-memory error: an oversized model swaps until the OS kills the
        process, so it has to be skipped before it runs.
        """
        from benchmarks.harness import ALLOCATOR_OVERHEAD

        if self.memory_budget_bytes is None or memory is None:
            return None
        need = memory.parameter_bytes + memory.conservative_peak_activation_bytes
        if need * ALLOCATOR_OVERHEAD <= self.memory_budget_bytes:
            return None
        return (
            f"needs ~{need * ALLOCATOR_OVERHEAD / 2**30:.1f} GiB with allocator overhead, "
            f"budget {self.memory_budget_bytes / 2**30:.1f} GiB"
        )


def release_memory() -> None:
    """Free cached device memory between configurations.

    Without this, allocator pools of earlier configurations stay resident on
    unified-memory Macs and the OS kills the process before the framework can
    raise an out-of-memory error.
    """
    gc.collect()
    torch = sys.modules.get("torch")  # only a framework already in use
    if torch is not None:
        torch._dynamo.reset()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
    jax = sys.modules.get("jax")
    if jax is not None:
        jax.clear_caches()
    tf = sys.modules.get("tensorflow")
    if tf is not None:
        tf.keras.backend.clear_session()


def block_until_ready(value: Any) -> Any:
    """Wait for every JAX array in ``value``."""
    import jax

    for leaf in jax.tree.leaves(value):
        if hasattr(leaf, "block_until_ready"):
            leaf.block_until_ready()
    return value
