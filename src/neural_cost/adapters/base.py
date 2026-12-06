"""Framework adapter contract."""

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from typing import Any

from ..operations import Operation
from ..profiler import Measurement


class FrameworkAdapter(ABC):
    """Bridge a framework's model representation to neural-cost.

    Implement ``operations`` for theoretical analysis.  Override ``benchmark``
    when the framework requires synchronization or offers memory telemetry.
    """

    name: str = "custom"
    #: Set by ``operations()`` in adapters that track it: how much of the
    #: traced model was modeled (see ``neural_cost.coverage.Coverage``).
    coverage: Any = None

    @abstractmethod
    def operations(self, model: Any, example_inputs: Sequence[Any]) -> Sequence[Operation]:
        """Return portable operations for ``model`` and concrete example inputs.

        Args:
            model: The model or function to trace.
            example_inputs: Inputs with the concrete shapes to trace with.

        Returns:
            The operations the adapter recognized, in execution order.
        """

    def benchmark(
        self,
        function: Callable[..., Any],
        *args: Any,
        warmup: int = 3,
        repeats: int = 10,
        min_sample_seconds: float | None = None,
        **kwargs: Any,
    ) -> Measurement:
        """Time ``function``; override to synchronise a device or collect memory statistics.

        Args:
            function: The function to time, usually the model.
            *args: Positional arguments passed to ``function`` on every call.
            warmup: Untimed calls before timing starts.
            repeats: Timed samples to take.
            min_sample_seconds: If set, each sample times back-to-back calls
                until it lasts at least this long.
            **kwargs: Keyword arguments passed to ``function`` on every call.

        Returns:
            The timed samples, their statistics, and any memory statistics the
            framework reports.
        """
        from ..profiler import benchmark

        return benchmark(
            function,
            *args,
            warmup=warmup,
            repeats=repeats,
            min_sample_seconds=min_sample_seconds,
            **kwargs,
        )

    def profile(
        self,
        model: Any,
        example_inputs: Sequence[Any],
        *,
        training: bool = False,
        optimizer_state_multiplier: float = 0.0,
    ) -> Any:
        """Convenience method to profile a model using this adapter."""
        from ..model import profile_model

        return profile_model(
            model,
            example_inputs,
            self,
            training=training,
            optimizer_state_multiplier=optimizer_state_multiplier,
        )
