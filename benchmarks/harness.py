"""One harness for every benchmark.

Every benchmark in this directory is a *suite* that plans a list of cases. A
case is one point of the grid ``suite × framework × device × workload ×
variant × batch``. Every case on every machine is

* timed by the same function, :func:`measure`, with the same warmup, repeat
  and minimum-sample settings, through the framework adapter's
  ``benchmark()`` (the code path users run);
* scored against the same per-device :class:`~neural_cost.HardwareSpec`,
  which is detected once per run and shared by every framework;
* written as one flat :class:`Result` row with the same columns, whatever
  the suite, so a run on any machine and OS can be compared with any other.

A case that cannot run still gets a row, with ``status`` set to
``skipped``, ``unsupported`` or ``error`` and a ``reason``.

Each (suite, framework, device) group runs in its own Python subprocess
(``benchmarks/worker.py``): a crash, an out-of-memory kill or a profiler that
allows one session per process cannot take other groups down, and JAX and
TensorFlow can be pinned to one device through their environment variables.

Entry points: :func:`run_benchmarks` in Python, or ``python benchmarks/run.py``
(``python -m benchmarks``) on the command line.
"""

from __future__ import annotations

import csv
import dataclasses
import importlib.util
import io
import json
import math
import os
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parent
for _path in (REPO_ROOT, REPO_ROOT / "src"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from benchmarks import run_info

#: Bump when a column is added, removed or changes meaning.
SCHEMA_VERSION = 1

SUITES: tuple[str, ...] = ("models", "llm", "validation")
FRAMEWORKS: tuple[str, ...] = ("torch", "jax", "tensorflow")
FRAMEWORK_LABELS = {"torch": "PyTorch", "jax": "JAX", "tensorflow": "TensorFlow"}
#: Distribution that must be installed for each framework.
FRAMEWORK_PACKAGES = {"torch": "torch", "jax": "jax", "tensorflow": "tensorflow"}
#: Frameworks whose probe measures achievable FLOP/s and bandwidth on each device.
MEASURING_FRAMEWORKS = ("torch", "jax")
#: Canonical device names, in report order.
DEVICES: tuple[str, ...] = ("cpu", "cuda", "rocm", "mps")
VARIANTS: tuple[str, ...] = ("eager", "compiled")

OK, SKIPPED, UNSUPPORTED, ERROR = "ok", "skipped", "unsupported", "error"
STATUSES = (OK, SKIPPED, UNSUPPORTED, ERROR)

#: A row is a bound violation only when it is this much faster than its lower
#: bound.  CPUs without a spec table, and devices scored against an on-device
#: measurement, use an achieved bandwidth: a noisy rate on shared machines, not a
#: datasheet peak, which tuned kernels can pass by a few percent.  Real model errors are far larger (the LLM
#: bugs this check found were 2-400x off).
VIOLATION_TOLERANCE = 0.10

#: Peak allocator memory is about three times neural-cost's estimated
#: footprint (ConvNeXt B=32 holds 6.2 GiB on MPS for a 2.1 GiB estimate).
ALLOCATOR_OVERHEAD = 3.0

#: Columns of every result row, in output order (JSON, CSV and reports).
FIELDS: tuple[str, ...] = (
    "case_id",
    "suite",
    "framework",
    "device",
    "workload",
    "variant",
    "batch",
    "scale",
    "precision",
    "mode",
    "status",
    "reason",
    "warmup",
    "repeats",
    "samples",
    "calls_per_sample",
    "latency_median_ms",
    "latency_mean_ms",
    "latency_stddev_ms",
    "latency_cv_pct",
    "latency_min_ms",
    "latency_p95_ms",
    "latency_max_ms",
    "relative_spread",
    "sync_overhead_us",
    "device_time_ms",
    "throughput_per_s",
    "flops",
    "bytes",
    "param_bytes",
    "arithmetic_intensity",
    "bound_ms",
    "roofline_efficiency",
    "achieved_gflops",
    "achieved_gbps",
    "bottleneck",
    "bound_violation",
    "peak_allocated_bytes",
    "peak_reserved_bytes",
    "extra",
)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class RunConfig:
    """Every setting of a run.  Recorded verbatim in the results.

    ``None`` means "the default": ``warmup``/``repeats`` are 15/40 (5/15 with
    ``quick``), ``batches`` come from the scale tier, ``devices`` are every
    device any installed framework can see.
    """

    suites: tuple[str, ...] = SUITES
    frameworks: tuple[str, ...] = FRAMEWORKS
    devices: tuple[str, ...] | None = None
    scale: str = "standard"
    batches: tuple[int, ...] | None = None
    include_legacy: bool = False
    precision: str = "fp32"
    mode: str = "inference"
    warmup: int | None = None
    repeats: int | None = None
    #: Run each case for at least this long before timing (GPU clocks ramp up).
    min_warmup_seconds: float = 0.25
    #: Batch calls shorter than this into one timed sample (0 disables).
    min_sample_ms: float = 1.0
    quick: bool = False
    seed: int = 0
    #: Kill a (suite, framework, device) group after this long.
    timeout_minutes: float | None = None
    #: ``{"cuda": (peak_flops, memory_bandwidth)}`` overrides the detected spec.
    specs: dict[str, tuple[float, float]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.suites = tuple(self.suites)
        self.frameworks = tuple(self.frameworks)
        for suite in self.suites:
            if suite not in SUITES:
                raise ValueError(f"unknown suite {suite!r}; choose from {SUITES}")
        for framework in self.frameworks:
            if framework not in FRAMEWORKS:
                raise ValueError(f"unknown framework {framework!r}; choose from {FRAMEWORKS}")
        if self.devices is not None:
            self.devices = tuple(self.devices)
            for device in self.devices:
                if device not in DEVICES:
                    raise ValueError(f"unknown device {device!r}; choose from {DEVICES}")
        if self.batches is not None:
            self.batches = tuple(int(b) for b in self.batches)
        if self.warmup is None:
            self.warmup = 5 if self.quick else 15
        if self.repeats is None:
            self.repeats = 15 if self.quick else 40
        if self.repeats < 2:
            raise ValueError("repeats must be at least 2")
        self.specs = {k: (float(v[0]), float(v[1])) for k, v in self.specs.items()}

    def model_batches(self) -> list[int]:
        if self.batches is not None:
            return list(self.batches)
        from benchmarks.models import get_batch_sizes

        return get_batch_sizes(scale=self.scale, quick=self.quick)

    def to_dict(self) -> dict[str, Any]:
        out = dataclasses.asdict(self)
        out["model_batches"] = self.model_batches()
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RunConfig:
        names = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in names})


# ---------------------------------------------------------------------------
# Cases and results
# ---------------------------------------------------------------------------

#: Every float in the output carries this many significant digits, so the same
#: measurement prints the same way on every machine and in every file.
SIGNIFICANT_DIGITS = 6


def _rounded(value: Any) -> Any:
    if isinstance(value, float):
        return float(f"{value:.{SIGNIFICANT_DIGITS}g}") if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: _rounded(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_rounded(v) for v in value]
    return value


@dataclass
class Case:
    """One grid point.  ``params`` carries suite-specific knobs (e.g. prompt length)."""

    suite: str
    framework: str
    device: str
    workload: str
    variant: str
    batch: int
    params: dict[str, Any] = field(default_factory=dict)

    @property
    def case_id(self) -> str:
        return "/".join(
            (self.suite, self.framework, self.device, self.workload, self.variant, f"b{self.batch}")
        )

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Case:
        return cls(**data)


@dataclass
class Result:
    """One row of output.  Every suite fills the same columns (``None`` = not applicable)."""

    case_id: str
    suite: str
    framework: str
    device: str
    workload: str
    variant: str
    batch: int
    scale: str | None = None
    precision: str | None = None
    mode: str | None = None
    status: str = OK
    reason: str | None = None
    warmup: int | None = None
    repeats: int | None = None
    samples: int | None = None
    calls_per_sample: int | None = None
    latency_median_ms: float | None = None
    latency_mean_ms: float | None = None
    latency_stddev_ms: float | None = None
    latency_cv_pct: float | None = None
    latency_min_ms: float | None = None
    latency_p95_ms: float | None = None
    latency_max_ms: float | None = None
    relative_spread: float | None = None
    sync_overhead_us: float | None = None
    device_time_ms: float | None = None
    throughput_per_s: float | None = None
    flops: int | None = None
    bytes: int | None = None
    param_bytes: int | None = None
    arithmetic_intensity: float | None = None
    bound_ms: float | None = None
    roofline_efficiency: float | None = None
    achieved_gflops: float | None = None
    achieved_gbps: float | None = None
    bottleneck: str | None = None
    bound_violation: bool | None = None
    peak_allocated_bytes: int | None = None
    peak_reserved_bytes: int | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def for_case(
        cls, case: Case, config: RunConfig, status: str = OK, reason: str | None = None
    ) -> Result:
        return cls(
            case_id=case.case_id,
            suite=case.suite,
            framework=case.framework,
            device=case.device,
            workload=case.workload,
            variant=case.variant,
            batch=case.batch,
            scale=case.params.get("scale", config.scale if case.suite == "models" else None),
            precision=case.params.get("precision", config.precision),
            mode=case.params.get("mode", config.mode),
            status=status,
            reason=reason,
        )

    def to_dict(self) -> dict[str, Any]:
        """The row with every float rounded to :data:`SIGNIFICANT_DIGITS` significant digits."""
        data = dataclasses.asdict(self)
        return {name: _rounded(data[name]) for name in FIELDS}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Result:
        values = {k: data.get(k) for k in FIELDS}
        values["extra"] = values["extra"] or {}
        return cls(**values)


@dataclass
class Summary:
    """A per-group statistic that is not one case (e.g. a validation error rate)."""

    suite: str
    framework: str
    device: str
    metrics: dict[str, Any]


# ---------------------------------------------------------------------------
# Measuring (runs in the worker)
# ---------------------------------------------------------------------------


def _status_text(exc: BaseException) -> str:
    text = str(exc).strip().splitlines()
    return f"{type(exc).__name__}: {text[0] if text else ''}".strip()[:300]


def is_out_of_memory(exc: BaseException) -> bool:
    """True for a device allocation failure (PyTorch CUDA/MPS, XLA, TensorFlow)."""
    text = f"{type(exc).__name__} {exc}".lower()
    return any(
        token in text
        for token in ("out of memory", "outofmemory", "resource_exhausted", "resource exhausted")
    )


def error_result(case: Case, config: RunConfig, exc: BaseException) -> Result:
    return Result.for_case(case, config, ERROR, _status_text(exc))


def warm_up(adapter: Any, fn: Callable, args: Sequence[Any], seconds: float) -> None:
    """Run ``fn`` until ``seconds`` of work has been done (compiles and ramps clocks)."""
    adapter.benchmark(fn, *args, warmup=1, repeats=2)
    warmed = 0.0
    while warmed < seconds:
        measurement = adapter.benchmark(fn, *args, warmup=0, repeats=5)
        warmed += sum(measurement.samples_seconds) * measurement.calls_per_sample


def measure(
    case: Case,
    config: RunConfig,
    hardware: Any,
    adapter: Any,
    fn: Callable,
    args: Sequence[Any],
    *,
    cost: Any = None,
    operations: Any = None,
    param_bytes: int | None = None,
    items: float | None = None,
    extra: dict[str, Any] | None = None,
) -> Result:
    """Time one case and score it.  Every benchmark goes through here.

    ``cost`` is a :class:`~neural_cost.CostEstimate`; with ``hardware`` it
    gives the roofline columns.  ``items`` is what ``throughput_per_s``
    counts (default: the batch).
    """
    warm_up(adapter, fn, args, config.min_warmup_seconds)
    measurement = adapter.benchmark(
        fn,
        *args,
        warmup=config.warmup,
        repeats=config.repeats,
        min_sample_seconds=config.min_sample_ms / 1e3 if config.min_sample_ms > 0 else None,
    )
    return result_from_measurement(
        case,
        config,
        measurement,
        hardware,
        cost=cost,
        operations=operations,
        param_bytes=param_bytes,
        items=items,
        extra=extra,
    )


def result_from_measurement(
    case: Case,
    config: RunConfig,
    measurement: Any,
    hardware: Any,
    *,
    cost: Any = None,
    operations: Any = None,
    param_bytes: int | None = None,
    items: float | None = None,
    extra: dict[str, Any] | None = None,
) -> Result:
    stats = run_info.timing_stats(measurement)
    result = Result.for_case(case, config)
    result.warmup, result.repeats = config.warmup, config.repeats
    result.samples = stats["samples"]
    result.calls_per_sample = stats["calls_per_sample"]
    result.latency_median_ms = stats["median"]
    result.latency_mean_ms = stats["mean"]
    result.latency_stddev_ms = stats["stddev"]
    result.latency_cv_pct = stats["cv"]
    result.latency_min_ms = stats["min"]
    result.latency_p95_ms = stats["p95"]
    result.latency_max_ms = stats["max"]
    result.relative_spread = stats["relative_spread"]
    result.sync_overhead_us = stats["sync_overhead_us"]
    result.device_time_ms = stats["trace_device_ms"]
    result.throughput_per_s = (items if items is not None else case.batch) / (stats["median"] / 1e3)
    result.peak_allocated_bytes = measurement.peak_memory_bytes
    result.peak_reserved_bytes = measurement.reserved_memory_bytes
    result.param_bytes = param_bytes
    result.extra = dict(extra or {})

    if cost is not None:
        result.flops = int(cost.flops)
        result.bytes = int(cost.total_bytes)
        result.arithmetic_intensity = cost.flops / cost.total_bytes if cost.total_bytes else None
        result.achieved_gflops = cost.flops / (stats["median"] / 1e3) / 1e9
        result.achieved_gbps = cost.total_bytes / (stats["median"] / 1e3) / 1e9
    if cost is not None and hardware is not None:
        from neural_cost import analyze_gap

        gap = analyze_gap(cost, measurement, hardware, operations=operations)
        result.bound_ms = gap.lower_bound_seconds * 1e3
        result.roofline_efficiency = gap.efficiency
        result.bottleneck = gap.bottleneck
        # A cache-resident working set may beat the DRAM roofline legitimately;
        # only beating the smallest valid bound would falsify the model.
        floor = min(
            gap.lower_bound_seconds,
            gap.cache_bound_seconds if gap.cache_bound_seconds is not None else float("inf"),
        )
        result.bound_violation = measurement.median_seconds < floor * (1 - VIOLATION_TOLERANCE)
        if gap.cache_bound_seconds is not None:
            result.extra["cache_bound_ms"] = gap.cache_bound_seconds * 1e3
        if gap.fused_lower_bound_seconds is not None:
            result.extra["fused_bound_ms"] = gap.fused_lower_bound_seconds * 1e3
            result.extra["fused_efficiency"] = gap.fused_efficiency
            if operations:
                from neural_cost import estimate_fused_operations

                fused = estimate_fused_operations(operations)
                result.extra["fused_traffic_reduction"] = fused.traffic_reduction_ratio
        if gap.resident_cache_level is not None:
            result.extra["resident_cache"] = gap.resident_cache_level
        if gap.layer_analyses:
            top = max(gap.layer_analyses, key=lambda layer: layer.time_share_ratio)
            result.extra["top_layer"] = f"{top.name} ({top.kind}, {top.bottleneck}-bound)"
            result.extra["top_layer_share"] = top.time_share_ratio
    return result


def format_row(result: Result) -> str:
    """The one-line console form of a result, shared by every suite."""
    label = f"{result.workload} [{result.variant}] B={result.batch}"
    if result.status != OK:
        return f"  {label:<44} {result.status.upper():>11}  {result.reason or ''}"
    efficiency = (
        f"{result.roofline_efficiency:6.1%}" if result.roofline_efficiency is not None else "     -"
    )
    return (
        f"  {label:<44} {result.latency_median_ms:10.3f} ms ±{result.latency_cv_pct:5.1f}%"
        f"  {efficiency}  {result.bottleneck or ''}"
    )


# ---------------------------------------------------------------------------
# Hardware specs (computed once per run, shared by every framework)
# ---------------------------------------------------------------------------


def cpu_caches() -> tuple[Any, ...]:
    """Largest private/cluster CPU cache from the OS, with unknown (unbounded) bandwidth.

    Datasheets rarely publish peak cache bandwidth, so a cache-resident working
    set is bounded by compute alone: weaker, but never invalid.
    """
    from neural_cost import CacheSpec

    size = 0
    if sys.platform == "darwin":
        for key in ("hw.perflevel0.l2cachesize", "hw.l2cachesize"):
            value = run_info._run(["sysctl", "-n", key])
            if value and value.isdigit():
                size = int(value)
                break
    elif sys.platform.startswith("linux"):
        for index in Path("/sys/devices/system/cpu/cpu0/cache").glob("index*"):
            try:
                text = (index / "size").read_text().strip().upper()
                value = int(text.rstrip("KM")) * (1024 if text.endswith("K") else 1024**2)
                size = max(size, value)
            except (OSError, ValueError):
                continue
    elif sys.platform == "win32":
        try:
            size = max(windows_cache_sizes(), default=0)
        except (OSError, ValueError, AttributeError):  # no cache info: DRAM bound only
            size = 0
    return (CacheSpec("CPU cache", float("inf"), size),) if size > 0 else ()


def windows_cache_sizes(entries: Any = None) -> list[int]:
    """Size in bytes of every CPU cache Windows reports (``GetLogicalProcessorInformation``).

    ``entries`` (for tests) replaces the system call: ``(relationship, size)`` pairs.
    """
    relation_cache = 2  # LOGICAL_PROCESSOR_RELATIONSHIP.RelationCache
    if entries is None:
        entries = _windows_processor_information()
    return [size for relationship, size in entries if relationship == relation_cache and size > 0]


def _windows_processor_information() -> list[tuple[int, int]]:
    import ctypes
    from ctypes import wintypes

    class CacheDescriptor(ctypes.Structure):
        _fields_ = [
            ("Level", ctypes.c_ubyte),
            ("Associativity", ctypes.c_ubyte),
            ("LineSize", wintypes.WORD),
            ("Size", wintypes.DWORD),
            ("Type", ctypes.c_int),
        ]

    class Union(ctypes.Union):
        _fields_ = [("Cache", CacheDescriptor), ("Reserved", ctypes.c_ulonglong * 2)]

    class Info(ctypes.Structure):
        _fields_ = [
            ("ProcessorMask", ctypes.c_size_t),
            ("Relationship", ctypes.c_int),
            ("u", Union),
        ]

    try:
        get_info = ctypes.windll.kernel32.GetLogicalProcessorInformation
    except AttributeError:
        return []
    length = wintypes.DWORD(0)
    get_info(None, ctypes.byref(length))  # fails, but reports the buffer size
    count = length.value // ctypes.sizeof(Info)
    if count == 0:
        return []
    buffer = (Info * count)()
    if not get_info(buffer, ctypes.byref(length)):
        return []
    return [(info.Relationship, info.u.Cache.Size) for info in buffer]


def spec_to_dict(spec: Any, source: str) -> dict[str, Any]:
    return {
        "name": spec.name,
        "peak_flops": spec.peak_flops,
        "memory_bandwidth": spec.memory_bandwidth,
        "ridge_point": spec.ridge_point,
        "device_type": spec.device_type,
        "caches": [
            {"name": c.name, "bandwidth": c.bandwidth, "capacity": c.capacity} for c in spec.caches
        ],
        "source": source,
    }


def spec_from_dict(data: dict[str, Any] | None) -> Any:
    """The :class:`HardwareSpec` back from :func:`spec_to_dict`; None for a device without one."""
    if not data or not data.get("peak_flops"):
        return None
    from neural_cost import CacheSpec, HardwareSpec

    return HardwareSpec(
        data["name"],
        data["peak_flops"],
        data["memory_bandwidth"],
        caches=tuple(CacheSpec(c["name"], c["bandwidth"], c["capacity"]) for c in data["caches"]),
        device_type=data.get("device_type"),
    )


def detect_specs(
    devices: Iterable[str],
    names: dict[str, str],
    config: RunConfig,
    measured: dict[str, dict[str, Any]] | None = None,
) -> dict:
    """One :class:`HardwareSpec` per device, or the reason there is none.

    ``measured`` holds the probe's on-device measurement of each device
    (achievable FLOP/s and bandwidth); the spec reports it, and uses it where
    it exceeds the published figure.  A CPU without one falls back to the
    NumPy STREAM triad.
    """
    from neural_cost import HardwareCalibration, HardwareSpec, detect_hardware

    specs: dict[str, dict[str, Any]] = {}
    for device in devices:
        kind = "cpu" if device == "cpu" else "gpu"
        on_device = (measured or {}).get(device)
        calibration = (
            HardwareCalibration(
                on_device["achievable_flops"],
                on_device["achievable_bandwidth"],
                source=on_device["source"],
            )
            if on_device
            else None
        )
        try:
            spec, info = detect_hardware(
                precision=config.precision, device=kind, measured=calibration
            )
            source = info.source
            if device == "cpu":
                spec = dataclasses.replace(spec, caches=spec.caches + cpu_caches())
        except Exception as exc:  # noqa: BLE001 - no spec table: keep timings, maybe roofline
            # The probe measures FP32 matmuls: a usable spec only for FP32 runs.
            if calibration is not None and config.precision == "fp32":
                spec = calibration.to_hardware_spec(names.get(device, device), kind)
                source = (
                    f"measured on device ({calibration.source}); no spec table "
                    f"({_status_text(exc)})"
                )
            else:
                spec, source = None, f"not detected ({_status_text(exc)})"
        if device in config.specs:
            peak, bandwidth = config.specs[device]
            name = spec.name if spec is not None else names.get(device, device)
            caches = spec.caches if spec is not None else ()
            spec = HardwareSpec(name, peak, bandwidth, caches=caches, device_type=kind)
            source = "command line"
        entry = spec_to_dict(spec, source) if spec is not None else {"name": None, "source": source}
        if on_device:
            entry["measured_flops"] = on_device["achievable_flops"]
            entry["measured_bandwidth"] = on_device["achievable_bandwidth"]
        specs[device] = entry
    return specs


# ---------------------------------------------------------------------------
# Orchestration (runs in the parent process)
# ---------------------------------------------------------------------------

WORKER = BENCH_DIR / "worker.py"


def worker_environment(framework: str, device: str | None, platform: str | None, seed: int) -> dict:
    """Environment for one worker: no memory preallocation, one JAX/TF device.

    ``device=None`` is the probe, which must see every device: the user's
    ``JAX_PLATFORMS`` is dropped (each group sets its own), ``CUDA_VISIBLE_DEVICES`` kept.
    """
    env = dict(os.environ)
    env.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    env.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
    env.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    env["PYTHONHASHSEED"] = str(seed)
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"  # Windows pipes default to the ANSI code page
    paths = [str(REPO_ROOT), str(REPO_ROOT / "src")]
    if env.get("PYTHONPATH"):
        paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(paths)
    if device is None:  # the probe: let JAX see every platform it has
        env.pop("JAX_PLATFORMS", None)
        return env
    if framework == "jax":
        env["JAX_PLATFORMS"] = "cpu" if device == "cpu" else f"{platform or device},cpu"
    if framework == "tensorflow" and device == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = "-1"  # TF would otherwise place ops on a visible GPU
        # The default CPU allocator keeps no statistics; BFC reports a peak.
        env.setdefault("TF_CPU_ALLOCATOR_USE_BFC", "true")
    return env


def _pump(stream: Any, tail: deque, echo: Any) -> None:
    for line in iter(stream.readline, ""):
        if line.startswith("USDT:"):  # PyTorch's MPS profiler logs every start/stop
            continue
        tail.append(line.rstrip())
        echo.write(line)
        echo.flush()


def _run_worker(args: list[str], env: dict, timeout: float | None) -> tuple[int | None, str]:
    """Run a worker, echoing its output; return (exit code or None on timeout, last lines)."""
    tail: deque[str] = deque(maxlen=15)
    process = subprocess.Popen(
        [sys.executable, str(WORKER), *args],
        env=env,
        cwd=str(REPO_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    pump = threading.Thread(target=_pump, args=(process.stdout, tail, sys.stdout), daemon=True)
    pump.start()
    try:
        code: int | None = process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()
        code = None
    pump.join(timeout=5)
    return code, "\n".join(tail)


def probe_framework(framework: str, measure: Iterable[str] = ()) -> dict[str, Any]:
    """Version and visible devices of one framework, read in a subprocess.

    ``measure`` names the devices to measure achievable FLOP/s and bandwidth
    on, through this framework.
    """
    if importlib.util.find_spec(FRAMEWORK_PACKAGES[framework]) is None:
        return {"framework": framework, "installed": False, "devices": []}
    failed = {"framework": framework, "installed": True, "devices": []}
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "probe.json"
        try:
            process = subprocess.run(
                [
                    sys.executable,
                    str(WORKER),
                    "--probe",
                    framework,
                    "--output",
                    str(out),
                    "--measure",
                    ",".join(measure),
                ],
                env=worker_environment(framework, None, None, 0),
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=600,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return failed | {"error": "probe timed out after 10 min"}
        if out.exists():
            return json.loads(out.read_text())
        tail = (process.stdout + process.stderr).strip().splitlines()[-5:]
        return failed | {
            "error": f"probe exited with code {process.returncode}: " + " | ".join(tail)
        }


def _machine_name(environment: dict, devices: dict[str, dict]) -> str:
    names = [environment["cpu"]["model"]]
    for device, info in devices.items():
        if device != "cpu" and info.get("name"):
            names.append(info["name"])
    slugs = list(dict.fromkeys(run_info.device_slug(n) for n in names))
    # Apple's GPU is part of the chip: "apple-m3" for both.
    return "+".join(s for s in slugs if not any(s != o and o.startswith(s) for o in slugs))


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except ValueError:
            continue  # a line cut short by a crash
    return rows


def sort_key(result: dict) -> tuple:
    return (
        SUITES.index(result["suite"]) if result["suite"] in SUITES else 99,
        DEVICES.index(result["device"]) if result["device"] in DEVICES else 99,
        FRAMEWORKS.index(result["framework"]) if result["framework"] in FRAMEWORKS else 99,
        result["workload"],
        result["batch"],
        VARIANTS.index(result["variant"]) if result["variant"] in VARIANTS else 99,
    )


def _group_row(suite: str, framework: str, device: str, status: str, reason: str) -> dict:
    case = Case(suite, framework, device, "*", "*", 0)
    return Result(
        case_id=case.case_id,
        suite=suite,
        framework=framework,
        device=device,
        workload="*",
        variant="*",
        batch=0,
        status=status,
        reason=reason,
    ).to_dict()


def _group_skip(
    suite: str, framework: str, device: str, payload: dict, suite_frameworks: dict
) -> tuple[str, str] | None:
    """Why a whole (suite, framework, device) group cannot run here, or None."""
    label = FRAMEWORK_LABELS[framework]
    info = payload["frameworks"][framework]
    if framework not in suite_frameworks[suite]:
        return UNSUPPORTED, f"the {suite} suite has no {label} implementation"
    if not info["installed"]:
        return SKIPPED, f"{FRAMEWORK_PACKAGES[framework]} is not installed"
    if info.get("error") and not info.get("devices"):
        return ERROR, f"{label} failed to start: {info['error'][:200]}"
    if framework not in payload["devices"].get(device, {}).get("platforms", {}):
        hint = info.get("hints", {}).get(device)
        return SKIPPED, f"{label} cannot use the {device} device" + (f" ({hint})" if hint else "")
    return None


def run_group(
    suite: str,
    framework: str,
    device: str,
    config: RunConfig,
    payload: dict,
    workdir: Path,
) -> tuple[list[dict], list[dict]]:
    """Run one (suite, framework, device) group in a worker and collect its rows."""
    platform = payload["devices"][device]["platforms"].get(framework)
    job = {
        "suite": suite,
        "framework": framework,
        "device": device,
        "platform": platform,
        "config": config.to_dict(),
        "hardware": payload["hardware"].get(device),
        "memory_budget_bytes": payload["devices"][device].get("memory_budget_bytes"),
        "output": str(workdir / f"{suite}-{framework}-{device}.jsonl"),
    }
    job_path = workdir / f"{suite}-{framework}-{device}.job.json"
    job_path.write_text(json.dumps(job))
    timeout = config.timeout_minutes * 60 if config.timeout_minutes else None
    code, tail = _run_worker(
        ["--job", str(job_path)],
        worker_environment(framework, device, platform, config.seed),
        timeout,
    )

    lines = _read_jsonl(Path(job["output"]))
    planned = [Case.from_dict(line["case"]) for line in lines if line["type"] == "plan"]
    results = [line["result"] for line in lines if line["type"] == "result"]
    summaries = [line["summary"] for line in lines if line["type"] == "summary"]
    fatal = next((line["reason"] for line in lines if line["type"] == "fatal"), None)

    done = {r["case_id"] for r in results}
    missing = [c for c in planned if c.case_id not in done]
    if code != 0 or fatal or missing:  # every planned case gets a row, whatever happened
        if code is None:
            reason = f"timed out after {config.timeout_minutes} min"
        elif fatal:
            reason = fatal
        elif code != 0:
            last = tail.strip().splitlines()[-1] if tail.strip() else ""
            reason = f"worker exited with code {code}" + (f": {last[:200]}" if last else "")
        else:
            reason = "the suite returned no result for this case"
        results += [Result.for_case(c, config, ERROR, reason).to_dict() for c in missing]
        if not planned:
            results.append(_group_row(suite, framework, device, ERROR, reason))
    return results, summaries


def results_payload(
    config: RunConfig, environment: dict, git: dict, started: datetime, argv: Sequence[str]
) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "run": {
            "run_id": f"{started:%Y%m%dT%H%M%SZ}-{(git.get('short_commit') or 'nogit')[:7]}",
            "started_utc": started.isoformat(timespec="seconds"),
            "finished_utc": None,
            "duration_seconds": None,
            "local_timezone": run_info.local_timezone(),
            "complete": False,
            "command": [Path(sys.executable).name, *argv],
            "neural_cost_version": run_info.neural_cost_version(),
            "git": git,
        },
        "config": config.to_dict(),
        "environment": environment,
        "frameworks": {},
        "devices": {},
        "hardware": {},
        "summaries": [],
        "results": [],
    }


def write_outputs(payload: dict, out_dir: Path, figures: bool = True) -> dict[str, Path]:
    """Write ``results.json``, ``results.csv`` and ``REPORT.md`` (+ figures) to ``out_dir``."""
    from benchmarks import report

    out_dir.mkdir(parents=True, exist_ok=True)
    payload["results"].sort(key=sort_key)
    paths = {
        "json": out_dir / "results.json",
        "csv": out_dir / "results.csv",
        "report": out_dir / "REPORT.md",
    }
    tmp = paths["json"].with_name(".results.json.tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    os.replace(tmp, paths["json"])
    paths["csv"].write_text(to_csv(payload["results"]), encoding="utf-8", newline="")
    figure_paths = report.write_figures(payload, out_dir / "figures") if figures else {}
    paths["report"].write_text(report.render(payload, figure_paths, out_dir), encoding="utf-8")
    return paths


def to_csv(results: Iterable[dict]) -> str:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=FIELDS, lineterminator="\n")
    writer.writeheader()
    for row in results:
        row = dict(row)
        row["extra"] = json.dumps(row.get("extra") or {}, sort_keys=True, default=str)
        writer.writerow({k: "" if row.get(k) is None else row[k] for k in FIELDS})
    return buffer.getvalue()


def run_benchmarks(
    config: RunConfig | None = None,
    *,
    results_dir: Path | str | None = None,
    argv: Sequence[str] | None = None,
    figures: bool = True,
    **overrides: Any,
) -> dict[str, Any]:
    """Run every selected benchmark on every available device and write the results.

    ``run_benchmarks()`` with no arguments runs all suites, frameworks and
    devices with the default settings.  Pass a :class:`RunConfig` or its
    fields as keywords (``run_benchmarks(quick=True, suites=["models"])``).

    Results go to ``results_dir`` (default
    ``benchmarks/results/<machine>/<run id>/``).  Returns the results payload;
    ``payload["paths"]`` names the files written.
    """
    if config is None:
        config = RunConfig(**overrides)
    elif overrides:
        config = dataclasses.replace(config, **overrides)
    started = datetime.now(UTC)
    clock = time.perf_counter()
    environment = run_info.collect_environment()
    git = run_info.git_info()
    payload = results_payload(config, environment, git, started, argv or sys.argv[1:])

    print(f"neural-cost benchmarks · run {payload['run']['run_id']}", flush=True)
    print(
        f"  {environment['os']['platform']} · {environment['cpu']['model']} · "
        f"Python {environment['python']['version']}",
        flush=True,
    )

    # 1. What can run here: frameworks and the devices each one sees.
    # Measure each device once, through the first framework (in run order) that can.
    unmeasured = set(config.devices if config.devices is not None else DEVICES)
    for framework in config.frameworks:
        info = probe_framework(
            framework, sorted(unmeasured) if framework in MEASURING_FRAMEWORKS else ()
        )
        unmeasured -= {d["device"] for d in info.get("devices", []) if d.get("measured")}
        payload["frameworks"][framework] = info
        seen = ", ".join(d["device"] for d in info.get("devices", [])) or "-"
        state = info.get("version") or ("not installed" if not info["installed"] else "?")
        print(f"  {FRAMEWORK_LABELS[framework]:<10} {state:<24} devices: {seen}", flush=True)
        if info.get("error"):
            print(f"    {info['error']}", flush=True)

    devices: dict[str, dict[str, Any]] = {}
    for framework, info in payload["frameworks"].items():
        for dev in info.get("devices", []):
            entry = devices.setdefault(
                dev["device"], {"name": None, "platforms": {}, "memory_budget_bytes": None}
            )
            entry["platforms"][framework] = dev.get("platform")
            entry["name"] = entry["name"] or dev.get("name")
            budget = dev.get("memory_budget_bytes")
            if budget and (
                entry["memory_budget_bytes"] is None or budget < entry["memory_budget_bytes"]
            ):
                entry["memory_budget_bytes"] = budget
            if dev.get("details"):
                entry.setdefault("details", {})[framework] = dev["details"]
            if dev.get("measured") and not entry.get("measured"):
                entry["measured"] = dev["measured"]
    if "cpu" in devices:
        devices["cpu"]["name"] = environment["cpu"]["model"]
        total = environment.get("memory_bytes")
        if total:
            devices["cpu"]["memory_budget_bytes"] = int(total * 0.8)
    if config.devices is not None:
        devices = {d: v for d, v in devices.items() if d in config.devices}
    devices = {d: devices[d] for d in DEVICES if d in devices}
    payload["devices"] = devices
    payload["hardware"] = detect_specs(
        devices,
        {d: v["name"] for d, v in devices.items()},
        config,
        {d: v["measured"] for d, v in devices.items() if v.get("measured")},
    )
    for device, spec in payload["hardware"].items():
        if spec.get("peak_flops"):
            print(
                f"  {device:<5} {spec['name']}: {spec['peak_flops'] / 1e12:.2f} TFLOP/s, "
                f"{spec['memory_bandwidth'] / 1e9:.1f} GB/s ({spec['source']})",
                flush=True,
            )
        else:
            print(f"  {device:<5} no roofline spec: {spec['source']}", flush=True)

    machine = _machine_name(environment, devices) if devices else "no-devices"
    payload["run"]["machine"] = machine
    out_dir = (
        Path(results_dir)
        if results_dir is not None
        else run_info.RESULTS_ROOT / machine / payload["run"]["run_id"]
    )

    # 2. Every (suite, framework, device) group, each in its own process.
    from benchmarks.suites import SUITE_FRAMEWORKS

    with tempfile.TemporaryDirectory(prefix="neural-cost-bench-") as tmp:
        workdir = Path(tmp)
        for suite in config.suites:
            for framework in config.frameworks:
                for device in list(devices) or ["cpu"]:
                    header = f"── {suite} · {FRAMEWORK_LABELS[framework]} · {device} "
                    print(f"\n{header}{'─' * max(0, 72 - len(header))}", flush=True)
                    skip = _group_skip(suite, framework, device, payload, SUITE_FRAMEWORKS)
                    if skip is not None:
                        status, reason = skip
                        print(f"  {status.upper()}: {reason}", flush=True)
                        rows = [_group_row(suite, framework, device, status, reason)]
                        summaries = []
                    else:
                        rows, summaries = run_group(
                            suite, framework, device, config, payload, workdir
                        )
                    payload["results"].extend(rows)
                    payload["summaries"].extend(summaries)
                    write_outputs(payload, out_dir, figures=False)  # checkpoint

    finished = datetime.now(UTC)
    payload["run"]["finished_utc"] = finished.isoformat(timespec="seconds")
    payload["run"]["duration_seconds"] = round(time.perf_counter() - clock, 1)
    payload["run"]["complete"] = True
    paths = write_outputs(payload, out_dir, figures=figures)
    if results_dir is None:  # benchmarks/results/<machine>/LATEST names the newest run
        (out_dir.parent / "LATEST").write_text(out_dir.name + "\n", encoding="utf-8")

    from benchmarks import report

    print("\n" + report.console_summary(payload), flush=True)
    for kind, path in paths.items():
        print(f"  {kind:<6} {path}", flush=True)
    payload["paths"] = {k: str(v) for k, v in paths.items()}
    return payload
