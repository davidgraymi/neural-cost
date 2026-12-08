"""A pytest plugin that fails a test when a model misses its performance budget.

Install ``neural-cost[pytest]`` and pytest loads it through the ``pytest11``
entry point::

    @pytest.mark.perf_budget(max_ms=5, min_efficiency=0.3, min_coverage=0.9)
    def test_encoder_speed(nc_profile):
        nc_profile(model, x)

``nc_profile(model, *inputs, **kwargs)`` calls ``neural_cost.profile``, checks
the report against the test's ``perf_budget`` marker, and fails the test with
the report when a budget is missed. It returns the ``GapAnalysis``, so a test
can also assert on it directly.

Command-line options:

* ``--perf-baseline DIR`` compares each report with the one saved under the
  same test in ``DIR`` and fails on a regression beyond the timing noise.
* ``--perf-save DIR`` saves each report there, to become the next baseline.
* ``--perf-max-regression FRACTION`` sets the default allowed slowdown.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import re
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

if TYPE_CHECKING:
    from .analysis import GapAnalysis
    from .diff import ReportDiff

MARKER = "perf_budget"
DEFAULT_MAX_REGRESSION = 0.10

#: Device names ``perf_budget(device=...)`` accepts.
DEVICES = ("cpu", "gpu", "cuda", "mps", "tpu")


@dataclass(frozen=True, slots=True)
class Budget:
    """The limits and timing options of one ``perf_budget`` marker.

    Attributes:
        max_ms: Largest allowed median time, in milliseconds.
        min_efficiency: Smallest allowed roofline efficiency (0 to 1).
        min_coverage: Smallest allowed coverage fraction (0 to 1).
        max_regression: Largest allowed slowdown against the
            ``--perf-baseline`` report, as a fraction (0.1 is 10% slower).
            Default: ``--perf-max-regression``.
        tolerance: Noise allowance on ``max_ms`` and ``min_efficiency``, as a
            fraction: with 0.1 a 5 ms budget fails above 5.5 ms.
        device: Skip the test unless this device is present: ``"cpu"``,
            ``"gpu"``, ``"cuda"``, ``"mps"`` or ``"tpu"``.
        repeats: Timed samples per profile (``profile``'s default if unset).
        warmup: Untimed calls before timing (``profile``'s default if unset).
    """

    max_ms: float | None = None
    min_efficiency: float | None = None
    min_coverage: float | None = None
    max_regression: float | None = None
    tolerance: float = 0.0
    device: str | None = None
    repeats: int | None = None
    warmup: int | None = None

    def __post_init__(self) -> None:
        for name in ("max_ms", "max_regression", "tolerance"):
            value = getattr(self, name)
            if value is not None and value < 0:
                raise ValueError(f"{name} must be non-negative, got {value}")
        for name in ("min_efficiency", "min_coverage"):
            value = getattr(self, name)
            if value is not None and not 0 <= value <= 1:
                raise ValueError(f"{name} must be between 0 and 1, got {value}")
        if self.device is not None and self.device not in DEVICES:
            raise ValueError(f"device must be one of {', '.join(DEVICES)}, got {self.device!r}")

    @classmethod
    def from_item(cls, item: pytest.Item) -> Budget:
        """Read the closest ``perf_budget`` marker of a test (no marker: no limits).

        Args:
            item: The test.

        Returns:
            The budget.

        Raises:
            pytest.fail.Exception: If the marker has positional or unknown
                arguments, or invalid values.
        """
        marker = item.get_closest_marker(MARKER)
        if marker is None:
            return cls()
        if marker.args:
            pytest.fail(f"{MARKER} takes keyword arguments only, got {marker.args}", pytrace=False)
        known = {field.name for field in dataclasses.fields(cls)}
        unknown = sorted(set(marker.kwargs) - known)
        if unknown:
            pytest.fail(
                f"{MARKER} got unknown option(s) {', '.join(unknown)}; "
                f"known: {', '.join(sorted(known))}",
                pytrace=False,
            )
        try:
            return cls(**marker.kwargs)
        except ValueError as error:
            pytest.fail(f"{MARKER}: {error}", pytrace=False)


def check_budget(
    report: GapAnalysis,
    budget: Budget,
    diff: ReportDiff | None = None,
    max_regression: float = DEFAULT_MAX_REGRESSION,
) -> list[str]:
    """List the budgets ``report`` misses.

    Args:
        report: The profiled run.
        budget: The limits.
        diff: The comparison with a baseline run, if there is one.
        max_regression: The allowed slowdown when ``budget.max_regression``
            is unset.

    Returns:
        One line per missed budget; empty when every budget is met.
    """
    failures = []
    slack = 1.0 + budget.tolerance
    median_ms = report.observed_seconds * 1e3
    if budget.max_ms is not None and median_ms > budget.max_ms * slack:
        failures.append(
            f"median time {median_ms:.3f} ms exceeds max_ms={budget.max_ms:g}"
            + _tolerance(budget.tolerance)
        )
    if budget.min_efficiency is not None and report.efficiency * slack < budget.min_efficiency:
        failures.append(
            f"roofline efficiency {report.efficiency:.1%} is below "
            f"min_efficiency={budget.min_efficiency:.1%}" + _tolerance(budget.tolerance)
        )
    if budget.min_coverage is not None:
        if report.coverage is None:
            failures.append(
                f"coverage is unknown, so min_coverage={budget.min_coverage:.1%} can't be checked"
            )
        elif report.coverage.fraction < budget.min_coverage:
            failures.append(
                f"coverage {report.coverage.fraction:.1%} is below "
                f"min_coverage={budget.min_coverage:.1%}"
            )
    if diff is not None:
        allowed = budget.max_regression if budget.max_regression is not None else max_regression
        if diff.is_slower(allowed) and diff.significant is not False:
            failures.append(
                f"{diff.change:.1%} slower than the baseline, more than "
                f"max_regression={allowed:.1%}"
                + ("" if diff.significant else " (noise unknown: a run has fewer than 3 samples)")
            )
    return failures


def _tolerance(tolerance: float) -> str:
    return f" (tolerance {tolerance:.0%})" if tolerance else ""


def _torch_devices() -> set[str]:
    if importlib.util.find_spec("torch") is None:
        return set()
    import torch

    found = set()
    if torch.cuda.is_available():
        found.update({"cuda", "gpu"})
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        found.update({"mps", "gpu"})
    return found


def _jax_devices() -> set[str]:
    if importlib.util.find_spec("jax") is None:
        return set()
    import jax

    found = set()
    for device in jax.devices():
        platform = str(device.platform).lower()
        if platform == "tpu":
            found.add("tpu")
        elif platform in {"gpu", "cuda"}:
            found.update({"cuda", "gpu"})
        elif platform == "rocm":
            found.add("gpu")
        elif platform in {"metal", "mps"}:
            found.update({"mps", "gpu"})
    return found


def device_available(device: str) -> bool:
    """Whether PyTorch or JAX can see a device of this kind.

    Args:
        device: ``"cpu"``, ``"gpu"`` (any GPU), ``"cuda"``, ``"mps"`` or ``"tpu"``.

    Returns:
        ``True`` for ``"cpu"``; otherwise whether an installed framework
        lists such a device.
    """
    if device == "cpu":
        return True
    return device in _torch_devices() or device in _jax_devices()


def report_filename(nodeid: str, call: int = 1) -> str:
    """The file name a test's report is saved under in ``--perf-save``.

    Args:
        nodeid: The pytest node ID, such as ``tests/test_a.py::test_b[cpu]``.
        call: Which ``nc_profile`` call of the test (the second gets ``-2``).

    Returns:
        A file name made of the node ID's safe characters.
    """
    stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", nodeid).strip("_")
    return f"{stem}{'' if call == 1 else f'-{call}'}.json"


def _failure_message(failures: list[str], report: GapAnalysis, diff: ReportDiff | None) -> str:
    lines = ["performance budget missed:"]
    lines.extend(f"  - {failure}" for failure in failures)
    lines.extend(["", str(report)])
    if diff is not None:
        lines.extend(["", diff.render()])
    return "\n".join(lines)


def pytest_addoption(parser: pytest.Parser) -> None:
    """Add the ``--perf-baseline``, ``--perf-save`` and ``--perf-max-regression`` options."""
    group = parser.getgroup("neural-cost", "performance budgets (neural-cost)")
    group.addoption(
        "--perf-baseline",
        metavar="DIR",
        default=None,
        help="Compare each nc_profile report with the one saved for the same test in DIR.",
    )
    group.addoption(
        "--perf-save",
        metavar="DIR",
        default=None,
        help="Save each nc_profile report in DIR, for a later --perf-baseline run.",
    )
    group.addoption(
        "--perf-max-regression",
        metavar="FRACTION",
        type=float,
        default=DEFAULT_MAX_REGRESSION,
        help="Slowdown against the baseline that fails a test (default 0.10, 10%%).",
    )


def pytest_configure(config: pytest.Config) -> None:
    """Register the ``perf_budget`` marker."""
    config.addinivalue_line(
        "markers",
        f"{MARKER}(max_ms=None, min_efficiency=None, min_coverage=None, max_regression=None, "
        "tolerance=0.0, device=None, repeats=None, warmup=None): fail the test when an "
        "nc_profile call misses a budget; skip it when the device is absent.",
    )


def pytest_runtest_setup(item: pytest.Item) -> None:
    """Skip a budgeted test whose device is absent; reject one that can't profile."""
    if item.get_closest_marker(MARKER) is None:
        return
    budget = Budget.from_item(item)
    if "nc_profile" not in getattr(item, "fixturenames", ()):
        pytest.fail(
            f"{item.name} has a {MARKER} marker but doesn't use the nc_profile fixture",
            pytrace=False,
        )
    if budget.device is not None and not device_available(budget.device):
        pytest.skip(f"{MARKER} needs a {budget.device} device")


@pytest.fixture
def nc_profile(request: pytest.FixtureRequest) -> Callable[..., GapAnalysis]:
    """Profile a model and fail the test if it misses its ``perf_budget``.

    Call it as ``nc_profile(model, *inputs, **kwargs)``; the keyword
    arguments go to ``neural_cost.profile``. It returns the report.
    """
    from .api import profile
    from .diff import diff_reports
    from .reports import load_report, save_report

    item = request.node
    budget = Budget.from_item(item)
    config = request.config
    baseline_dir = config.getoption("perf_baseline")
    save_dir = config.getoption("perf_save")
    max_regression = config.getoption("perf_max_regression")
    calls = 0

    def run(model: Any, *inputs: Any, **kwargs: Any) -> GapAnalysis:
        nonlocal calls
        calls += 1
        if budget.repeats is not None:
            kwargs.setdefault("repeats", budget.repeats)
        if budget.warmup is not None:
            kwargs.setdefault("warmup", budget.warmup)
        report = profile(model, *inputs, **kwargs)
        name = report_filename(item.nodeid, calls)
        if save_dir is not None:
            Path(save_dir).mkdir(parents=True, exist_ok=True)
            save_report(report, Path(save_dir) / name)
        diff = None
        if baseline_dir is not None:
            baseline = Path(baseline_dir) / name
            if baseline.exists():
                diff = diff_reports(load_report(baseline), report)
            else:
                warnings.warn(
                    pytest.PytestWarning(f"no performance baseline for {item.nodeid}: {baseline}"),
                    stacklevel=2,
                )
        failures = check_budget(report, budget, diff, max_regression)
        if failures:
            pytest.fail(_failure_message(failures, report, diff), pytrace=False)
        return report

    return run
