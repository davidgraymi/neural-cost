"""Provenance for benchmark runs: what ran, where, when, and with which versions.

Everything here works on Linux, macOS and Windows with the standard library
alone. Nothing imports a framework: versions come from package metadata, so
recording them never changes what is measured.
"""

from __future__ import annotations

import json
import os
import platform
import re
import subprocess
import sys
import time
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from statistics import mean, median, stdev
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_ROOT = REPO_ROOT / "benchmarks" / "results"

#: Distributions whose versions are recorded with every run (read from package
#: metadata, so recording them never imports a framework).
FRAMEWORK_DISTRIBUTIONS = ("torch", "jax", "jaxlib", "tensorflow", "keras", "numpy")

#: Every distribution that can change a benchmark number.  Missing ones are left out.
PACKAGE_DISTRIBUTIONS = (
    "neural-cost",
    "torch",
    "jax",
    "jaxlib",
    "jax-metal",
    "jax-mps",
    "jax-cuda12-plugin",
    "jax-cuda12-pjrt",
    "jax-cuda13-plugin",
    "jax-cuda13-pjrt",
    "tensorflow",
    "tensorflow-macos",
    "tensorflow-metal",
    "keras",
    "numpy",
    "flax",
    "matplotlib",
)

#: Environment variables that change how frameworks run.  Only these exact
#: names are recorded (results are published, so no prefix matching: a prefix
#: such as ``TF_`` also matches Terraform's ``TF_VAR_*`` secrets).
RECORDED_ENVIRONMENT_VARIABLES = (
    "JAX_PLATFORMS",
    "JAX_ENABLE_X64",
    "JAX_DEFAULT_MATMUL_PRECISION",
    "XLA_FLAGS",
    "XLA_PYTHON_CLIENT_PREALLOCATE",
    "XLA_PYTHON_CLIENT_MEM_FRACTION",
    "XLA_PYTHON_CLIENT_ALLOCATOR",
    "TF_CPP_MIN_LOG_LEVEL",
    "TF_FORCE_GPU_ALLOW_GROWTH",
    "TF_XLA_FLAGS",
    "TF_ENABLE_ONEDNN_OPTS",
    "TF_GPU_ALLOCATOR",
    "PYTORCH_CUDA_ALLOC_CONF",
    "PYTORCH_MPS_HIGH_WATERMARK_RATIO",
    "PYTORCH_MPS_LOW_WATERMARK_RATIO",
    "PYTORCH_ENABLE_MPS_FALLBACK",
    "TORCHINDUCTOR_MAX_AUTOTUNE",
    "CUDA_VISIBLE_DEVICES",
    "CUDA_LAUNCH_BLOCKING",
    "HIP_VISIBLE_DEVICES",
    "ROCR_VISIBLE_DEVICES",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "PYTHONHASHSEED",
    "NEURAL_COST_COMMIT",
)


def _run(args: list[str], cwd: Path | None = None) -> str | None:
    """stdout of a short command, or None if it is missing or fails."""
    try:
        out = subprocess.run(
            args, cwd=cwd, capture_output=True, text=True, check=True, timeout=10
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    return out or None


# ---------------------------------------------------------------------------
# Source code
# ---------------------------------------------------------------------------


def git_commit() -> tuple[str | None, bool | None]:
    """Commit the benchmarked code came from, and whether it had local changes.

    Tries, in order: ``NEURAL_COST_COMMIT`` (set it when running from a copy
    with no ``.git``), the repository checkout, then the commit pip recorded
    when neural-cost was installed from a git URL.  The dirty flag is ``None``
    when it cannot be known.
    """
    env = os.environ.get("NEURAL_COST_COMMIT")
    if env:
        return env, None
    commit = _run(["git", "rev-parse", "HEAD"], REPO_ROOT)
    if commit:
        status = _run(["git", "status", "--porcelain", "--untracked-files=no"], REPO_ROOT)
        return commit, bool(status)
    try:
        direct_url = metadata.distribution("neural-cost").read_text("direct_url.json")
        commit = json.loads(direct_url or "{}").get("vcs_info", {}).get("commit_id")
        return commit, None
    except (metadata.PackageNotFoundError, ValueError):
        return None, None


def git_describe() -> str | None:
    """``git describe`` of the checkout (``v0.12.2-12-g4f11804-dirty``), if any.

    Editable installs keep the version computed when they were built, so a
    long-lived environment can report a release far older than the code it
    runs; the checkout's own description is the reliable one.
    """
    return _run(["git", "describe", "--tags", "--always", "--dirty"], REPO_ROOT)


def git_info() -> dict[str, Any]:
    """Commit, branch, ``git describe``, dirty flag and remote of the benchmarked code."""
    commit, dirty = git_commit()
    remote = _run(["git", "config", "--get", "remote.origin.url"], REPO_ROOT)
    if remote:
        remote = re.sub(r"//[^@/]+@", "//", remote)  # drop any embedded credentials
    branch = _run(["git", "rev-parse", "--abbrev-ref", "HEAD"], REPO_ROOT)
    return {
        "commit": commit,
        "short_commit": commit[:12] if commit else None,
        "describe": git_describe(),
        "branch": None if branch == "HEAD" else branch,
        "dirty": dirty,
        "remote": remote,
    }


# ---------------------------------------------------------------------------
# Software
# ---------------------------------------------------------------------------


def _version(distribution: str) -> str | None:
    try:
        return metadata.version(distribution)
    except metadata.PackageNotFoundError:
        return None


def neural_cost_version() -> str:
    try:
        from neural_cost import __version__
    except ImportError:
        # An editable install made in an already-running interpreter (a
        # notebook kernel) has not put src/ on the path yet; the package then
        # resolves to the namespace left by its force-included skill file.
        return _version("neural-cost") or "unknown"
    return __version__


def package_versions() -> dict[str, str]:
    """Installed version of every package in :data:`PACKAGE_DISTRIBUTIONS`."""
    return {
        name: version for name in PACKAGE_DISTRIBUTIONS if (version := _version(name)) is not None
    }


def python_info() -> dict[str, Any]:
    return {
        "version": platform.python_version(),
        "implementation": platform.python_implementation(),
        "compiler": platform.python_compiler(),
        "build": " ".join(platform.python_build()),
        "bits": 64 if sys.maxsize > 2**32 else 32,
    }


def environment_variables() -> dict[str, str]:
    """The framework settings in :data:`RECORDED_ENVIRONMENT_VARIABLES` that are set."""
    return {key: os.environ[key] for key in RECORDED_ENVIRONMENT_VARIABLES if key in os.environ}


# ---------------------------------------------------------------------------
# Machine
# ---------------------------------------------------------------------------


def _proc_cpuinfo() -> str:
    try:
        return Path("/proc/cpuinfo").read_text(errors="replace")
    except OSError:
        return ""


def cpu_model() -> str:
    """Marketing name of the CPU on Linux, macOS or Windows."""
    if sys.platform == "darwin":
        name = _run(["sysctl", "-n", "machdep.cpu.brand_string"])
        if name:
            return name
    elif sys.platform.startswith("linux"):
        text = _proc_cpuinfo()
        for key in ("model name", "Hardware", "Model", "cpu model", "Processor"):
            match = re.search(rf"^{key}\s*:\s*(.+)$", text, re.MULTILINE)
            if match and match.group(1).strip():
                return match.group(1).strip()
    elif sys.platform == "win32":
        try:
            import winreg

            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
            ) as key:
                return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
        except OSError:
            pass
    return platform.processor() or platform.machine() or "unknown CPU"


def physical_cores() -> int | None:
    if sys.platform == "darwin":
        value = _run(["sysctl", "-n", "hw.physicalcpu"])
        return int(value) if value and value.isdigit() else None
    if sys.platform.startswith("linux"):
        cores = set()
        for block in _proc_cpuinfo().split("\n\n"):
            package = re.search(r"^physical id\s*:\s*(\d+)", block, re.MULTILINE)
            core = re.search(r"^core id\s*:\s*(\d+)", block, re.MULTILINE)
            if package and core:
                cores.add((package.group(1), core.group(1)))
        return len(cores) or None
    try:
        import psutil  # optional, for Windows

        return psutil.cpu_count(logical=False)
    except ImportError:
        return None


def memory_total_bytes() -> int | None:
    """Installed RAM."""
    if sys.platform == "darwin":
        value = _run(["sysctl", "-n", "hw.memsize"])
        return int(value) if value and value.isdigit() else None
    if sys.platform == "win32":
        import ctypes

        class _MemoryStatus(ctypes.Structure):
            _fields_ = [
                ("length", ctypes.c_ulong),
                ("load", ctypes.c_ulong),
                ("total_phys", ctypes.c_ulonglong),
                ("avail_phys", ctypes.c_ulonglong),
                ("total_page", ctypes.c_ulonglong),
                ("avail_page", ctypes.c_ulonglong),
                ("total_virtual", ctypes.c_ulonglong),
                ("avail_virtual", ctypes.c_ulonglong),
                ("avail_extended", ctypes.c_ulonglong),
            ]

        status = _MemoryStatus()
        status.length = ctypes.sizeof(_MemoryStatus)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return int(status.total_phys)
        return None
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError, AttributeError):
        return None


def os_info() -> dict[str, str]:
    info = {
        "system": platform.system(),
        "release": platform.release(),
        "version": platform.version(),
        "machine": platform.machine(),
        "platform": platform.platform(),
    }
    if sys.platform == "darwin":
        info["macos"] = platform.mac_ver()[0]
    elif sys.platform.startswith("linux"):
        try:
            text = Path("/etc/os-release").read_text()
            match = re.search(r'^PRETTY_NAME="?([^"\n]+)"?', text, re.MULTILINE)
            if match:
                info["distribution"] = match.group(1)
        except OSError:
            pass
    return info


def collect_environment() -> dict[str, Any]:
    """Everything about this machine and its software that can move a result."""
    return {
        "os": os_info(),
        "cpu": {
            "model": cpu_model(),
            "logical_cores": os.cpu_count(),
            "physical_cores": physical_cores(),
        },
        "memory_bytes": memory_total_bytes(),
        "python": python_info(),
        "packages": package_versions(),
        "environment_variables": environment_variables(),
    }


def now_utc() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def local_timezone() -> str:
    return time.strftime("%Z") or "unknown"


# ---------------------------------------------------------------------------
# Compact provenance line (kept for reports and older result files)
# ---------------------------------------------------------------------------


def run_metadata(device: str, **extra: Any) -> dict[str, Any]:
    """Where and with what a result was produced."""
    commit, dirty = git_commit()
    return {
        "neural_cost_version": neural_cost_version(),
        "git_describe": git_describe(),
        "git_commit": commit,
        "git_dirty": dirty,
        "device": device,
        "device_slug": device_slug(device),
        "frameworks": {
            name: version
            for name in FRAMEWORK_DISTRIBUTIONS
            if (version := _version(name)) is not None
        },
        "python": platform.python_version(),
        "platform": f"{platform.system()} {platform.release()} {platform.machine()}",
        "created_utc": now_utc(),
        **extra,
    }


def describe_run(run: dict[str, Any] | None) -> str:
    """One-line provenance for report headers."""
    if not run:
        return "provenance not recorded (results predate run metadata)"
    commit = (run.get("git_commit") or "unknown commit")[:12]
    if run.get("git_dirty"):
        commit += " + local changes"
    elif run.get("git_dirty") is None and run.get("git_commit"):
        commit += " (clean state unknown)"
    version = run.get("git_describe") or run.get("neural_cost_version", "?")
    frameworks = ", ".join(f"{k} {v}" for k, v in sorted(run.get("frameworks", {}).items()))
    return (
        f"neural-cost {version} @ {commit}"
        f" on {run.get('device', '?')}, {run.get('created_utc', '?')}"
        f" (Python {run.get('python', '?')}; {frameworks or 'no frameworks'})"
    )


def device_slug(name: str) -> str:
    """Directory-safe machine name: ``"Apple M3 (8-core GPU)"`` → ``"apple-m3"``.

    Parenthesised details are dropped so the CPU and GPU of one chip share a
    directory, while ``"Intel(R) Xeon(R)"`` keeps its name.
    """
    name = re.sub(r"\s+\([^)]*\)", "", name)
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    return slug or "unknown-device"


def results_dir(device: str, override: Path | None = None) -> Path:
    """``benchmarks/results/<device-slug>/`` (created), or ``override`` when given."""
    path = override if override is not None else RESULTS_ROOT / device_slug(device)
    path.mkdir(parents=True, exist_ok=True)
    return path


def timing_stats(measurement: Any) -> dict[str, float | int | None]:
    """Latency summary in milliseconds from a ``Measurement``."""
    samples = sorted(s * 1e3 for s in measurement.samples_seconds)
    n = len(samples)
    avg = mean(samples)
    sd = stdev(samples) if n > 1 else 0.0
    overhead = getattr(measurement, "sync_overhead_seconds", None)
    # The profiler reports busy time summed over its ``repeats`` iterations
    # (one per sample); on CPU it is host op time under the profiler, not
    # accelerator time, so it is left out.
    device_time = getattr(measurement, "trace_device_time_seconds", None)
    if device_time is not None:
        on_cpu = str(getattr(measurement, "device", "") or "cpu").lower().startswith("cpu")
        device_time = None if on_cpu else device_time / n
    return {
        "median": median(samples),
        "mean": avg,
        "stddev": sd,
        "cv": 100 * sd / avg if avg > 0 else 0.0,
        "p95": samples[min(int(0.95 * n), n - 1)],
        "min": samples[0],
        "max": samples[-1],
        "samples": n,
        "relative_spread": getattr(measurement, "relative_spread", None),
        "calls_per_sample": getattr(measurement, "calls_per_sample", 1),
        "sync_overhead_us": overhead * 1e6 if overhead is not None else None,
        "trace_device_ms": device_time * 1e3 if device_time is not None else None,  # per call
    }
