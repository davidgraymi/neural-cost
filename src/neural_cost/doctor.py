"""Check the environment for setup problems that make measurements wrong or noisy.

``neural-cost doctor`` runs every check in this module. Each check is a function of
plain inputs (installed versions, device lists, power settings), so it can be tested
with the condition mocked; ``run_checks`` gathers those inputs from this machine.
"""

from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from importlib import metadata
from importlib.util import find_spec
from pathlib import Path
from typing import Any

OK, WARN, FAIL, SKIP = "ok", "warn", "fail", "skip"

# jax-metal releases and the one jax/jaxlib version each works with.
_JAX_METAL_PINS = {"0.1.1": "0.4.34"}
_APPLE_PLUGINS = ("jax-mps", "jax-metal")
_CUDA_PLUGIN = re.compile(r"^jax-cuda\d+-(plugin|pjrt)$")
_CALIBRATE_FIX = (
    "measure the device's peaks instead: 'neural-cost hardware --calibrate jax', "
    'or adapter.hardware(measure="auto") in Python'
)


@dataclass(frozen=True)
class Check:
    """The result of one environment check.

    Attributes:
        name: Short identifier of the check, e.g. ``"jax-plugins"``.
        status: ``"ok"``, ``"warn"`` (timing or specs may be off), ``"fail"`` (the
            setup is broken) or ``"skip"`` (not applicable here).
        message: What was found.
        fix: How to fix it, or ``None`` when nothing needs fixing.
    """

    name: str
    status: str
    message: str
    fix: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return the check as a JSON-serializable dict."""
        return asdict(self)


@dataclass(frozen=True)
class FrameworkInfo:
    """An installed framework and the devices it sees.

    Attributes:
        name: ``"torch"``, ``"jax"`` or ``"tensorflow"``.
        version: The installed version, or ``None`` if unknown.
        devices: Device names in the framework's own spelling, default device first
            (``"cpu:0"``, ``"mps:0"``, ``"cuda:0"``, ``"METAL:0"``).
        error: Why importing it or running on its default device failed, or ``None``.
    """

    name: str
    version: str | None
    devices: list[str] = field(default_factory=list)
    error: str | None = None


def _release(version: str | None) -> tuple[int, ...]:
    """Leading numeric components of a version string: ``"0.4.34.dev1"`` -> ``(0, 4, 34)``."""
    if not version:
        return ()
    parts: list[int] = []
    for piece in version.split("."):
        match = re.match(r"\d+", piece)
        if match is None:
            break
        parts.append(int(match.group()))
        if match.group() != piece:
            break
    return tuple(parts)


def _minor(version: str | None) -> tuple[int, ...]:
    return _release(version)[:2]


def installed_versions() -> dict[str, str]:
    """Versions of every installed distribution, keyed by normalized name (``jax-mps``)."""
    versions: dict[str, str] = {}
    for dist in metadata.distributions():
        name = dist.metadata["Name"]
        if name:
            versions[re.sub(r"[-_.]+", "-", name).lower()] = dist.version
    return versions


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------


def check_frameworks(frameworks: Sequence[FrameworkInfo]) -> list[Check]:
    """One check per installed framework: its version and devices, or why it failed."""
    if not frameworks:
        return [
            Check(
                "frameworks",
                WARN,
                "no framework is installed (torch, jax or tensorflow); only the static "
                "estimators and analytical models work",
                'pip install "neural-cost[torch]" (or [jax], [tensorflow])',
            )
        ]
    checks = []
    for info in frameworks:
        label = f"{info.name} {info.version or '(unknown version)'}"
        if info.error is not None:
            checks.append(
                Check(
                    info.name,
                    FAIL,
                    f"{label} is installed but does not work: {info.error}",
                    f"reinstall it with the neural-cost extra: "
                    f'pip install --force-reinstall "neural-cost[{info.name}]"',
                )
            )
        else:
            devices = ", ".join(info.devices) or "no devices"
            checks.append(Check(info.name, OK, f"{label} sees {devices}"))
    return checks


def check_jax_plugins(versions: Mapping[str, str]) -> Check:
    """Fail when both Apple GPU plugins for JAX are installed."""
    found = [name for name in _APPLE_PLUGINS if name in versions]
    if len(found) == 2:
        return Check(
            "jax-plugins",
            FAIL,
            "both jax-mps and jax-metal are installed; they need different jax versions "
            "and register competing GPU backends",
            'keep one: pip uninstall jax-metal (or jax-mps), then pip install "neural-cost[jax-mps]"',
        )
    if found:
        return Check("jax-plugins", OK, f"one Apple GPU plugin installed: {found[0]}")
    return Check("jax-plugins", SKIP, "no Apple GPU plugin for JAX installed")


def check_jax_apple_gpu(
    system: str,
    machine: str,
    versions: Mapping[str, str],
    jax: FrameworkInfo | None,
    jax_platforms: str | None,
) -> Check:
    """Warn when JAX runs on the CPU of an Apple Silicon Mac that has a GPU.

    Args:
        system: ``platform.system()``.
        machine: ``platform.machine()``.
        versions: Installed distribution versions, from ``installed_versions``.
        jax: What JAX sees, or ``None`` when it is not installed.
        jax_platforms: The ``JAX_PLATFORMS`` environment variable.

    Returns:
        The check result.
    """
    if system != "Darwin" or machine != "arm64" or jax is None or jax.error is not None:
        return Check("jax-apple-gpu", SKIP, "not JAX on an Apple Silicon Mac")
    platform_name = jax.devices[0].split(":")[0] if jax.devices else "cpu"
    if platform_name.lower() != "cpu":
        return Check("jax-apple-gpu", OK, f"JAX runs on the Apple GPU ({platform_name})")
    plugins = [name for name in _APPLE_PLUGINS if name in versions]
    if not plugins:
        return Check(
            "jax-apple-gpu",
            WARN,
            "JAX runs on the CPU: no Apple GPU plugin is installed, so it falls back silently",
            'pip install "neural-cost[jax-mps]" (or [jax-metal]), then run with JAX_PLATFORMS=mps',
        )
    wanted = "mps" if plugins[0] == "jax-mps" else "METAL"
    if (jax_platforms or "").strip().lower() == "cpu":
        return Check("jax-apple-gpu", OK, "JAX runs on the CPU because JAX_PLATFORMS=cpu")
    return Check(
        "jax-apple-gpu",
        WARN,
        f"{plugins[0]} is installed but JAX runs on the CPU",
        f"set JAX_PLATFORMS={wanted} before importing jax",
    )


def check_versions(versions: Mapping[str, str]) -> list[Check]:
    """Fail on jax/jaxlib mismatches and plugins pinned to another jax version."""
    jax, jaxlib = versions.get("jax"), versions.get("jaxlib")
    if jax is None and jaxlib is None:
        return [Check("jax-versions", SKIP, "jax is not installed")]
    if jax is None or jaxlib is None:
        missing, present = ("jaxlib", "jax") if jaxlib is None else ("jax", "jaxlib")
        return [
            Check(
                "jax-versions",
                FAIL,
                f"{present} is installed without {missing}",
                f'pip install "neural-cost[jax]" (installs a matching {missing})',
            )
        ]
    checks = []
    if _minor(jax) != _minor(jaxlib) or _release(jaxlib) > _release(jax):
        checks.append(
            Check(
                "jax-versions",
                FAIL,
                f"jax {jax} and jaxlib {jaxlib} do not match",
                f"pip install jaxlib=={jax}",
            )
        )
    else:
        checks.append(Check("jax-versions", OK, f"jax {jax} matches jaxlib {jaxlib}"))

    if "jax-mps" in versions:
        plugin = versions["jax-mps"]
        major, minor = (_minor(plugin) + (0, 0))[:2]
        if _minor(jax) != _minor(plugin) or _minor(jaxlib) != _minor(plugin):
            checks.append(
                Check(
                    "jax-mps-pin",
                    FAIL,
                    f"jax-mps {plugin} needs jax/jaxlib {major}.{minor}.x, found jax {jax} "
                    f"and jaxlib {jaxlib}; JIT compilation fails with deserialization errors",
                    'pip install "neural-cost[jax-mps]" (pins jax to match)',
                )
            )
        else:
            checks.append(Check("jax-mps-pin", OK, f"jax-mps {plugin} matches jax {jax}"))

    if "jax-metal" in versions:
        plugin = versions["jax-metal"]
        pin = _JAX_METAL_PINS.get(plugin)
        if pin is None:
            checks.append(Check("jax-metal-pin", SKIP, f"no known jax pin for jax-metal {plugin}"))
        elif jax != pin or jaxlib != pin:
            checks.append(
                Check(
                    "jax-metal-pin",
                    FAIL,
                    f"jax-metal {plugin} only works with jax/jaxlib {pin}, found jax {jax} "
                    f"and jaxlib {jaxlib}; computations fail with 'unknown attribute code'",
                    'pip install "neural-cost[jax-metal]" (pins jax/jaxlib 0.4.34)',
                )
            )
        else:
            checks.append(Check("jax-metal-pin", OK, f"jax-metal {plugin} matches jax {jax}"))

    for name, plugin in sorted(versions.items()):
        if _CUDA_PLUGIN.match(name) and _release(plugin) != _release(jaxlib):
            checks.append(
                Check(
                    f"{name}-pin",
                    FAIL,
                    f"{name} {plugin} does not match jaxlib {jaxlib}",
                    f'pip install -U "jax[cuda{name.split("-")[1][4:]}]"',
                )
            )
    return checks


def _device_kind(device: str) -> str | None:
    from neural_cost.hardware_detect import normalize_device_type

    return normalize_device_type(device.split(" ")[0])


def check_spec_table(
    frameworks: Sequence[FrameworkInfo],
    detect: Callable[..., Any] | None = None,
) -> list[Check]:
    """Warn when a device a framework sees has no published-spec table entry.

    Args:
        frameworks: What each installed framework sees.
        detect: ``detect_hardware`` or a stand-in with the same signature.

    Returns:
        One check per device kind (``cpu``, ``gpu``, ``tpu``).
    """
    from neural_cost.hardware_detect import _NVIDIA_CHIP_TABLE, detect_hardware

    probe = detect if detect is not None else detect_hardware

    kinds = {"cpu"}
    for info in frameworks:
        kinds.update(kind for kind in map(_device_kind, info.devices) if kind)
    checks = []
    for kind in ("gpu", "tpu", "cpu"):
        if kind not in kinds:
            continue
        name = f"spec-{kind}"
        try:
            spec, result = probe(device=kind, benchmark_memory=False)
        except ValueError as exc:
            checks.append(
                Check(name, WARN, f"no spec table for this {kind}: {exc}", _CALIBRATE_FIX)
            )
            continue
        source = result.source
        if source.startswith("NVIDIA profile") and not any(
            key.upper() in spec.name.upper() for key in _NVIDIA_CHIP_TABLE
        ):
            checks.append(
                Check(
                    name,
                    WARN,
                    f"{spec.name} is not in the NVIDIA spec table; its peaks are a rough "
                    "estimate from clock speeds",
                    _CALIBRATE_FIX,
                )
            )
        elif kind == "cpu" and result.clock_hz is None and "Apple" not in source:
            checks.append(
                Check(
                    name,
                    WARN,
                    f"the CPU clock of {spec.name} is unknown, so its peak assumes 3 GHz",
                    _CALIBRATE_FIX,
                )
            )
        else:
            checks.append(
                Check(name, OK, source if spec.name in source else f"{spec.name}: {source}")
            )
    return checks


def check_power(
    system: str,
    governors: Iterable[str] = (),
    platform_profile: str | None = None,
    pmset: str | None = None,
    battery: str | None = None,
) -> list[Check]:
    """Warn about CPU frequency scaling and power saving that make timing noisy.

    Args:
        system: ``platform.system()``.
        governors: Linux cpufreq scaling governors, one per CPU.
        platform_profile: Linux ``/sys/firmware/acpi/platform_profile``.
        pmset: Output of ``pmset -g`` on macOS.
        battery: Output of ``pmset -g batt`` on macOS.

    Returns:
        The check results.
    """
    checks = []
    if system == "Linux":
        slow = sorted({g for g in governors if g != "performance"})
        if slow:
            checks.append(
                Check(
                    "cpu-governor",
                    WARN,
                    f"CPU frequency governor is {', '.join(slow)}: clocks scale with load, "
                    "so timings vary between runs",
                    "sudo cpupower frequency-set --governor performance",
                )
            )
        elif governors:
            checks.append(Check("cpu-governor", OK, "CPU frequency governor is performance"))
        else:
            checks.append(Check("cpu-governor", SKIP, "no cpufreq interface (VM or container)"))
        if platform_profile in ("low-power", "quiet", "cool"):
            checks.append(
                Check(
                    "power-profile",
                    WARN,
                    f"platform power profile is {platform_profile}",
                    "powerprofilesctl set performance",
                )
            )
    elif system == "Darwin":
        if pmset is not None and re.search(r"\b(lowpowermode|powermode)\s+1\b", pmset):
            checks.append(
                Check(
                    "low-power-mode",
                    WARN,
                    "Low Power Mode is on: the CPU and GPU are throttled",
                    "turn off Low Power Mode in System Settings > Battery, or "
                    "sudo pmset -a lowpowermode 0",
                )
            )
        elif pmset is not None:
            checks.append(Check("low-power-mode", OK, "Low Power Mode is off"))
        if battery is not None and "Battery Power" in battery:
            checks.append(
                Check(
                    "power-source",
                    WARN,
                    "running on battery: macOS may lower clocks, so timings vary",
                    "plug in the power adapter before timing",
                )
            )
    if not checks:
        checks.append(Check("cpu-power", SKIP, f"not checked on {system or 'this OS'}"))
    return checks


# ---------------------------------------------------------------------------
# Probing this machine
# ---------------------------------------------------------------------------


def _probe_torch() -> FrameworkInfo:
    import torch

    devices = ["cpu"]
    if torch.cuda.is_available():
        devices = [
            f"cuda:{i} ({torch.cuda.get_device_name(i)})" for i in range(torch.cuda.device_count())
        ] + devices
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        devices.insert(0, "mps")
    return FrameworkInfo("torch", torch.__version__, devices)


def _probe_jax() -> FrameworkInfo:
    import jax
    import jax.numpy as jnp

    devices = [f"{d.platform}:{d.id}" for d in jax.devices()]
    try:
        # jax-metal with a mismatched jaxlib lists the device, then fails to compute.
        jnp.add(jnp.ones(4), 1.0).block_until_ready()
    except Exception as exc:  # noqa: BLE001
        return FrameworkInfo("jax", jax.__version__, devices, f"computing on {devices[0]}: {exc}")
    return FrameworkInfo("jax", jax.__version__, devices)


def _probe_tensorflow() -> FrameworkInfo:
    import tensorflow as tf

    devices = [
        f"{d.device_type.lower()}:{d.name.rsplit(':', 1)[-1]}"
        for d in tf.config.list_physical_devices()
    ]
    return FrameworkInfo("tensorflow", tf.__version__, devices)


_PROBES: dict[str, Callable[[], FrameworkInfo]] = {
    "torch": _probe_torch,
    "jax": _probe_jax,
    "tensorflow": _probe_tensorflow,
}


def probe_frameworks() -> list[FrameworkInfo]:
    """Import each installed framework and list the devices it sees."""
    found = []
    for name, probe in _PROBES.items():
        if find_spec(name) is None:
            continue
        try:
            found.append(probe())
        except Exception as exc:  # noqa: BLE001
            version = None
            try:
                version = metadata.version(name)
            except metadata.PackageNotFoundError:
                pass
            found.append(FrameworkInfo(name, version, [], f"{type(exc).__name__}: {exc}"))
    return found


def _read(path: Path) -> str | None:
    try:
        return path.read_text().strip()
    except OSError:
        return None


def _governors() -> list[str]:
    paths = Path("/sys/devices/system/cpu").glob("cpu[0-9]*/cpufreq/scaling_governor")
    return [g for g in map(_read, paths) if g]


def _pmset(*args: str) -> str | None:
    if not shutil.which("pmset"):
        return None
    try:
        return subprocess.check_output(["pmset", *args], text=True, timeout=10)
    except (subprocess.SubprocessError, OSError):
        return None


def run_checks() -> list[Check]:
    """Run every check against this machine and return the results in order."""
    system, machine = platform.system(), platform.machine()
    versions = installed_versions()
    frameworks = probe_frameworks()
    jax = next((f for f in frameworks if f.name == "jax"), None)
    checks = check_frameworks(frameworks)
    checks.append(check_jax_plugins(versions))
    checks.append(
        check_jax_apple_gpu(system, machine, versions, jax, os.environ.get("JAX_PLATFORMS"))
    )
    checks += check_versions(versions)
    checks += check_spec_table([f for f in frameworks if f.error is None])
    if system == "Linux":
        checks += check_power(
            system, _governors(), _read(Path("/sys/firmware/acpi/platform_profile"))
        )
    elif system == "Darwin":
        checks += check_power(system, pmset=_pmset("-g"), battery=_pmset("-g", "batt"))
    else:
        checks += check_power(system)
    return checks


def exit_status(checks: Iterable[Check]) -> int:
    """1 if any check failed, else 0."""
    return 1 if any(check.status == FAIL for check in checks) else 0


def render(checks: Sequence[Check]) -> str:
    """One line per check, each problem followed by its fix."""
    lines = []
    for check in checks:
        lines.append(f"{check.status.upper():<5} {check.name}: {check.message}")
        if check.fix and check.status in (WARN, FAIL):
            lines.append(f"      fix: {check.fix}")
    failed = sum(check.status == FAIL for check in checks)
    warned = sum(check.status == WARN for check in checks)
    lines.append(f"{failed} failed, {warned} warnings")
    return "\n".join(lines)
