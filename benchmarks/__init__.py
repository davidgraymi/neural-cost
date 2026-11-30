"""neural-cost benchmarks: every suite, framework and device behind one entry point.

    from benchmarks import run_benchmarks
    payload = run_benchmarks(quick=True)

or ``python benchmarks/run.py`` / ``python -m benchmarks``.  See ``harness.py``.
"""

from __future__ import annotations

from typing import Any


def run_benchmarks(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """See :func:`benchmarks.harness.run_benchmarks`."""
    from benchmarks.harness import run_benchmarks as _run

    return _run(*args, **kwargs)


__all__ = ["run_benchmarks"]
