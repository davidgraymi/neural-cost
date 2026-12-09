"""Automatic hardware detection and memory-bandwidth measurement.

Provides ``detect_hardware`` which returns a ``.hardware.HardwareSpec``
populated with values derived from:

1. On-device microbenchmarks when ``device`` is a framework device object
   (``torch.device``, a JAX device, or a tensor/array on one): a large matmul
   for achievable FLOP/s and a 256 MiB streaming kernel for bandwidth, run
   through that framework (the adapters' ``calibrate()``).
   For CPU specs, a STREAM-style NumPy triad measures *effective* CPU memory
   bandwidth; it is never used for a GPU, whose memory it does not touch.
2. ``system_profiler SPHardwareDataType`` on macOS to identify Apple Silicon
   chips and look up their published peak FP32 compute throughput.
3. ``nvidia-smi`` on systems with NVIDIA GPUs (CUDA peak FLOPs).
4. CPU fallbacks: logical cores × clock × the FP32 FLOP/cycle of the widest
   SIMD unit the CPU reports (AVX-512, AVX2+FMA, AVX, SSE2, NEON, SVE), read
   from ``/proc/cpuinfo`` on Linux and ``sysctl machdep.cpu`` on Intel macOS.

Pass ``device=`` (a string such as ``"cpu"``/``"gpu"``, or a framework device
object such as ``jax.devices()[0]`` or ``torch.device("mps")``) to describe the
device the workload actually runs on.  Without it the fastest detected
accelerator is assumed, which misreports efficiency for CPU runs on a machine
that also has a GPU.

All values are best-effort estimates for roofline purposes.  Pass explicit
``--peak-flops`` / ``--memory-bandwidth`` arguments to the comparison script
to override them with manufacturer data for your exact SKU.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from .hardware import CacheSpec, HardwareSpec

if TYPE_CHECKING:
    from .attribution import HardwareCalibration

# ---------------------------------------------------------------------------
# Apple Silicon chip table
# Published single-chip FP32 peak TFLOP/s, memory bandwidth (GB/s), and SLC caches.
# Sources: Apple Developer documentation and AnandTech / Chips and Cheese.
# ---------------------------------------------------------------------------
_APPLE_CHIP_TABLE: dict[str, tuple[float, float, tuple[CacheSpec, ...]]] = {
    # (peak_tflops_fp32, bandwidth_gb_s, (CacheSpec(...), ...))
    "M1": (2.6, 68.25, (CacheSpec("SLC", 200e9, 8 * 1024 * 1024),)),
    "M1 Pro": (5.2, 200.0, (CacheSpec("SLC", 400e9, 24 * 1024 * 1024),)),
    "M1 Max": (10.4, 400.0, (CacheSpec("SLC", 800e9, 48 * 1024 * 1024),)),
    "M1 Ultra": (21.2, 800.0, (CacheSpec("SLC", 1600e9, 96 * 1024 * 1024),)),
    "M2": (3.6, 100.0, (CacheSpec("SLC", 250e9, 8 * 1024 * 1024),)),
    "M2 Pro": (6.8, 200.0, (CacheSpec("SLC", 450e9, 24 * 1024 * 1024),)),
    "M2 Max": (13.6, 400.0, (CacheSpec("SLC", 900e9, 48 * 1024 * 1024),)),
    "M2 Ultra": (27.2, 800.0, (CacheSpec("SLC", 1800e9, 96 * 1024 * 1024),)),
    "M3": (3.6, 100.0, (CacheSpec("SLC", 250e9, 8 * 1024 * 1024),)),
    "M3 Pro": (7.4, 150.0, (CacheSpec("SLC", 400e9, 24 * 1024 * 1024),)),
    "M3 Max": (14.2, 400.0, (CacheSpec("SLC", 800e9, 48 * 1024 * 1024),)),
    "M3 Ultra": (28.4, 819.0, (CacheSpec("SLC", 1600e9, 96 * 1024 * 1024),)),
    "M4": (4.6, 120.0, (CacheSpec("SLC", 300e9, 8 * 1024 * 1024),)),
    "M4 Pro": (9.2, 273.0, (CacheSpec("SLC", 600e9, 24 * 1024 * 1024),)),
    "M4 Max": (18.4, 546.0, (CacheSpec("SLC", 1200e9, 48 * 1024 * 1024),)),
}

# GPU core count each table row describes (the full, unbinned configuration).
# When system_profiler reports a different core count, the FP32 peak is scaled
# linearly: every Apple GPU core has 128 FP32 ALUs at the generation's clock.
_APPLE_GPU_CORES: dict[str, int] = {
    "M1": 8,
    "M1 Pro": 16,
    "M1 Max": 32,
    "M1 Ultra": 64,
    "M2": 10,
    "M2 Pro": 19,
    "M2 Max": 38,
    "M2 Ultra": 76,
    "M3": 10,
    "M3 Pro": 18,
    "M3 Max": 40,
    "M3 Ultra": 80,
    "M4": 10,
    "M4 Pro": 20,
    "M4 Max": 40,
}

# Binned variants whose memory bus is narrower than the full chip
# (GB/s by GPU core count).  Other variants share one bandwidth.
_APPLE_BINNED_BANDWIDTH: dict[str, dict[int, float]] = {
    "M3 Max": {30: 300.0, 40: 400.0},
    "M4 Max": {32: 410.0, 40: 546.0},
}

# ---------------------------------------------------------------------------
# NVIDIA Datacenter and Desktop GPU Chip Table
# Published peak TFLOP/s (FP32, TF32 Tensor Core, FP16 Tensor Core), bandwidth (GB/s),
# and L2 Cache specs across Ampere, Ada Lovelace, and Hopper architectures.
# ---------------------------------------------------------------------------
_NVIDIA_CHIP_TABLE: dict[str, tuple[float, float, float, float, tuple[CacheSpec, ...]]] = {
    # (peak_tflops_fp32, peak_tflops_tf32, peak_tflops_fp16, bandwidth_gb_s, (CacheSpec(...), ...))
    "A100": (19.5, 312.0, 624.0, 1935.0, (CacheSpec("L2", 4000e9, 40 * 1024 * 1024),)),
    "A100-SXM4-80GB": (19.5, 312.0, 624.0, 2039.0, (CacheSpec("L2", 4000e9, 40 * 1024 * 1024),)),
    "A100-PCIe-80GB": (19.5, 312.0, 624.0, 1935.0, (CacheSpec("L2", 4000e9, 40 * 1024 * 1024),)),
    "L40S": (91.6, 183.0, 366.0, 864.0, (CacheSpec("L2", 2000e9, 96 * 1024 * 1024),)),
    "L40": (90.5, 181.0, 362.0, 864.0, (CacheSpec("L2", 2000e9, 96 * 1024 * 1024),)),
    "H100": (60.0, 756.0, 1513.0, 3350.0, (CacheSpec("L2", 6000e9, 50 * 1024 * 1024),)),
    "H100-SXM": (60.0, 756.0, 1513.0, 3350.0, (CacheSpec("L2", 6000e9, 50 * 1024 * 1024),)),
    "H100-PCIe": (51.0, 640.0, 1280.0, 2000.0, (CacheSpec("L2", 6000e9, 50 * 1024 * 1024),)),
    "L4": (30.3, 60.0, 120.0, 300.0, (CacheSpec("L2", 1000e9, 48 * 1024 * 1024),)),
    "T4": (8.1, 8.1, 65.0, 320.0, (CacheSpec("L2", 500e9, 4 * 1024 * 1024),)),
}


# Device memory of each NVIDIA table row, in GiB.  "A100" is the 80 GB part
# whose bandwidth the row lists.
_NVIDIA_MEMORY_GIB: dict[str, int] = {
    "A100": 80,
    "A100-SXM4-80GB": 80,
    "A100-PCIe-80GB": 80,
    "L40S": 48,
    "L40": 48,
    "H100": 80,
    "H100-SXM": 80,
    "H100-PCIe": 80,
    "L4": 24,
    "T4": 16,
}


def _nvidia_peak_tflops(entry: tuple[float, float, float, float, Any], precision: str) -> float:
    """The table row's peak TFLOP/s at ``precision``."""
    p_fp32, p_tf32, p_fp16, _, _ = entry
    p = precision.lower().strip()
    if p in ("fp16", "bf16"):
        return p_fp16
    if p == "tf32":
        return p_tf32
    if p in ("int8", "fp8", "int4"):
        return p_fp16 * 2.0
    return p_fp32


def _preset_key(name: str) -> str:
    """``"NVIDIA h100_sxm"`` -> ``"h100 sxm"``: lower case, one space between words."""
    key = re.sub(r"[\s_-]+", " ", name.strip().lower())
    for prefix in ("nvidia ", "apple "):
        key = key.removeprefix(prefix)
    return key


def hardware_preset_names() -> tuple[str, ...]:
    """The device names ``get_hardware_preset`` accepts.

    Returns:
        The NVIDIA and Apple Silicon devices in the published-spec tables.
    """
    return (*_NVIDIA_CHIP_TABLE, *_APPLE_CHIP_TABLE)


def get_hardware_preset(name: str, precision: str = "fp32") -> HardwareSpec:
    """A ``HardwareSpec`` for a named device from the published-spec tables.

    No probing or benchmarking happens, so it describes hardware you don't
    have, for example to compare GPUs before renting one.

    Args:
        name: A device such as ``"A100"``, ``"H100-PCIe"``, ``"L4"`` or
            ``"M3 Max"``. Case, spaces, dashes and an ``NVIDIA``/``Apple``
            prefix don't matter.
        precision: ``"fp32"``, ``"tf32"``, ``"fp16"``, ``"bf16"``, ``"fp8"``,
            ``"int8"`` or ``"int4"``. NVIDIA peaks come from the table's
            tensor-core column for that precision; Apple GPU peaks scale the
            FP32 figure (2x for 16-bit, 4x for 8-bit).

    Returns:
        The spec, with the device memory for NVIDIA parts (Apple's unified
        memory depends on the configuration, so it is left unset).

    Raises:
        ValueError: For a device that isn't in the tables.
    """
    key = _preset_key(name)
    for table_name, entry in _NVIDIA_CHIP_TABLE.items():
        if _preset_key(table_name) == key:
            return HardwareSpec(
                table_name,
                _nvidia_peak_tflops(entry, precision) * 1e12,
                entry[3] * 1e9,
                memory_capacity=_NVIDIA_MEMORY_GIB[table_name] * 1024**3,
                caches=entry[4],
                device_type="gpu",
            )
    for table_name, (tflops, bandwidth, caches) in _APPLE_CHIP_TABLE.items():
        if _preset_key(table_name) == key:
            return HardwareSpec(
                table_name,
                tflops * _precision_multiplier(precision) * 1e12,
                bandwidth * 1e9,
                caches=caches,
                device_type="gpu",
            )
    raise ValueError(
        f"unknown device {name!r}; choose from {', '.join(hardware_preset_names())} "
        "or pass a HardwareSpec"
    )


def _precision_multiplier(precision: str) -> float:
    """Return compute acceleration multiplier for precision relative to FP32."""
    p = precision.lower().strip()
    if p in ("fp16", "bf16"):
        return 2.0
    if p in ("int8", "fp8", "int4"):
        return 4.0
    return 1.0


@dataclass
class DetectionResult:
    """Raw values collected during hardware probing.

    ``measured_bandwidth_gb_s`` is the CPU NumPy STREAM triad (``None`` for GPU
    specs and when it was skipped).  ``device_flops`` and ``device_bandwidth``
    are the achievable FLOP/s and bytes/s measured on the device itself
    (``device_measurement`` says how), or ``None`` when no on-device
    measurement ran.  ``source`` names the origin of each number in the spec.
    """

    chip_name: str | None
    logical_cores: int
    clock_hz: float | None
    measured_bandwidth_gb_s: float | None
    peak_flops: float
    memory_bandwidth: float
    source: str  # human-readable description of where values came from
    device_flops: float | None = None
    device_bandwidth: float | None = None
    device_measurement: str | None = None


_GPU_TOKENS = ("gpu", "cuda", "rocm", "mps", "metal", "xpu")


def normalize_device_type(device: Any) -> str | None:
    """Map a device description to ``"cpu"``, ``"gpu"``, ``"tpu"`` or ``None``.

    Accepts strings (``"cpu"``, ``"cuda:0"``, ``"mps"``, ``"METAL"``,
    ``"TFRT_CPU_0"``), JAX devices (``.platform``), torch devices (``.type``)
    and arrays/tensors exposing a ``.device`` attribute.  Returns ``None`` when
    the kind cannot be determined.
    """
    if device is None:
        return None
    if not isinstance(device, str):
        for attribute in ("platform", "type"):
            value = getattr(device, attribute, None)
            if isinstance(value, str):
                return normalize_device_type(value)
        inner = getattr(device, "device", None)
        if inner is not None and inner is not device and not callable(inner):
            return normalize_device_type(inner)
        device = str(device)
    text = device.strip().lower()
    if "tpu" in text:
        return "tpu"
    if "cpu" in text:
        return "cpu"
    if any(token in text for token in _GPU_TOKENS):
        return "gpu"
    return None


# ---------------------------------------------------------------------------
# Bandwidth measurement
# ---------------------------------------------------------------------------


def _measure_bandwidth_gb_s(
    size_mb: int = 256, repeats: int = 5, threads: int | None = None
) -> float | None:
    """Return effective memory bandwidth in GB/s from a NumPy STREAM triad.

    Runs ``c = a + scalar * b`` over float64 buffers large enough to exceed
    typical L3 caches.  Each thread owns a slice and works through it in
    cache-sized blocks (``c = scalar * b`` then ``c += a``), so ``c`` stays in
    cache between the two passes and no temporary is allocated: DRAM traffic
    is the triad's three arrays.  ``threads`` defaults to ``os.cpu_count()``
    (NumPy releases the GIL), since one core cannot saturate a server's memory
    controllers and the bound must hold for multi-threaded BLAS.  Returns
    ``None`` when NumPy (an optional dependency) is not installed.
    """
    import os
    import time
    from concurrent.futures import ThreadPoolExecutor

    try:
        import numpy as np
    except ImportError:
        return None

    n = (size_mb * 1024 * 1024) // 8  # float64 elements
    a = np.random.rand(n)
    b = np.random.rand(n)
    c = np.empty_like(a)  # random.rand already touched a and b; warmup touches c
    scalar = 3.0
    block = 1 << 17  # 1 MiB of float64 per array: three blocks fit any L2
    workers = max(1, threads or os.cpu_count() or 1)
    edges = [n * k // workers for k in range(workers + 1)]

    def triad(lo: int, hi: int) -> None:
        for start in range(lo, hi, block):
            stop = min(start + block, hi)
            out = c[start:stop]
            np.multiply(b[start:stop], scalar, out=out)
            np.add(out, a[start:stop], out=out)

    bytes_moved = 3 * a.nbytes  # read a, read b, write c
    samples: list[float] = []
    with ThreadPoolExecutor(workers) as pool:

        def run() -> float:
            t0 = time.perf_counter_ns()
            list(pool.map(triad, edges[:-1], edges[1:]))
            return (time.perf_counter_ns() - t0) / 1e9

        run()  # warmup: page in c, start the threads
        for _ in range(repeats):
            samples.append(bytes_moved / run() / 1e9)

    samples.sort()
    # Use the median of the top half to reduce OS scheduling noise.
    top_half = samples[len(samples) // 2 :]
    return sum(top_half) / len(top_half)


def _framework_device(device: Any) -> tuple[str, Any] | None:
    """``("torch" | "jax", device)`` for a framework device, tensor or array, else ``None``."""
    module = type(device).__module__.split(".")[0]
    if module == "torch":
        import torch

        if isinstance(device, torch.device):
            return "torch", device
        inner = getattr(device, "device", None)
        return ("torch", inner) if isinstance(inner, torch.device) else None
    if module in ("jax", "jaxlib"):
        devices = getattr(device, "devices", None)
        if callable(devices):  # an array: measure the device that holds it
            found = sorted(devices(), key=lambda d: getattr(d, "id", 0))
            return ("jax", found[0]) if found else None
        return ("jax", device) if hasattr(device, "platform") else None
    return None


def measure_device(device: Any, *, quick: bool = False) -> HardwareCalibration | None:
    """Measure achievable FLOP/s and memory bandwidth on ``device`` itself.

    The measurement runs through the device's framework
    (``TorchAdapter.calibrate`` or ``JaxAdapter.calibrate``): square matmuls up
    to 4096² (2048² on CPU) for FLOP/s and a 256 MiB streaming kernel (one read
    and one write per element) for bandwidth, each timed as the best of several
    synchronized runs.

    Args:
        device: A ``torch.device``, a JAX device, or a tensor or array on one.
        quick: Use smaller sizes (64 MiB, 1024²), which understate both rates.

    Returns:
        The measured rates, or ``None`` for plain strings such as ``"cuda"``
        and other objects that don't name a framework.
    """
    found = _framework_device(device)
    if found is None:
        return None
    framework, target = found
    if framework == "torch":
        from .adapters.torch import TorchAdapter

        return TorchAdapter().calibrate(target, quick=quick)
    from .adapters.jax import JaxAdapter

    return JaxAdapter().calibrate(device=target, quick=quick)


def _at_least(listed: float | None, measured: float | None) -> tuple[float | None, bool]:
    """``(value, measured_won)``: a peak is an upper bound, so a higher measurement wins."""
    if measured is not None and (listed is None or measured > listed):
        return measured, True
    return listed, False


def _provenance(
    peak: str, bandwidth: str, measured: HardwareCalibration | None, triad_gb_s: float | None
) -> str:
    """Spec-source suffix saying which numbers were measured and which estimated."""
    text = f"; peak: {peak}, bandwidth: {bandwidth}"
    if measured is not None:
        text += (
            f"; measured on device: {measured.achievable_flops / 1e12:.2f} TFLOP/s matmul, "
            f"{measured.achievable_bandwidth / 1e9:.1f} GB/s streaming ({measured.source})"
        )
    if triad_gb_s is not None:
        text += f"; NumPy STREAM triad (CPU): {triad_gb_s:.1f} GB/s"
    return text


# ---------------------------------------------------------------------------
# Platform probes
# ---------------------------------------------------------------------------


def _probe_apple_silicon() -> tuple[str | None, float | None, float | None, tuple[CacheSpec, ...]]:
    """Return (chip_name, peak_tflops, bandwidth_gb_s, caches) from system_profiler."""
    if not shutil.which("system_profiler"):
        return None, None, None, ()
    try:
        out = subprocess.check_output(
            ["system_profiler", "SPHardwareDataType", "SPDisplaysDataType"],
            text=True,
            timeout=10,
        )
    except (subprocess.SubprocessError, OSError):
        return None, None, None, ()

    chip_match = re.search(r"Chip:\s+(Apple[^\n\r]+)", out)
    if not chip_match:
        return None, None, None, ()

    chip_raw = chip_match.group(1).strip()
    # Table keys are bare names like "M3 Pro"; chip_raw includes "Apple " prefix.
    chip_bare = chip_raw.removeprefix("Apple ").strip()
    matched_key = None
    for key in sorted(_APPLE_CHIP_TABLE, key=len, reverse=True):
        if chip_bare.startswith(key):
            matched_key = key
            break

    if matched_key is None:
        return chip_raw, None, None, ()

    tflops, bw, caches = _APPLE_CHIP_TABLE[matched_key]
    # SPHardwareDataType also has a "Total Number of Cores" line, for the CPU
    # ("8 (4 Performance and 4 Efficiency)"): read the GPU's from the
    # Graphics/Displays section only.
    _, found, graphics = out.partition("Graphics/Displays:")
    cores_match = re.search(r"Total Number of Cores:\s+(\d+)", graphics) if found else None
    if cores_match:
        gpu_cores = int(cores_match.group(1))
        reference = _APPLE_GPU_CORES.get(matched_key)
        if reference and gpu_cores != reference:
            tflops *= gpu_cores / reference
        binned = _APPLE_BINNED_BANDWIDTH.get(matched_key, {})
        if binned:
            # Nearest listed configuration at or below the reported core count.
            fitting = [cores for cores in binned if cores <= gpu_cores]
            bw = binned[max(fitting) if fitting else min(binned)]
        chip_raw = f"{chip_raw} ({gpu_cores}-core GPU)"
    return chip_raw, tflops * 1e12, bw * 1e9, caches


def _probe_nvidia(
    precision: str = "fp32",
) -> tuple[str | None, float | None, float | None, tuple[CacheSpec, ...]]:
    """Return (chip_name, peak_flops, bandwidth_bytes_s, caches) from nvidia-smi if present."""
    if not shutil.which("nvidia-smi"):
        return None, None, None, ()
    try:
        try:
            gpu_name_out = (
                subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=gpu_name", "--format=csv,noheader"],
                    text=True,
                    timeout=10,
                )
                .strip()
                .splitlines()
            )
            detected_name = gpu_name_out[0].strip() if gpu_name_out else None
        except (subprocess.SubprocessError, OSError, ValueError):
            detected_name = None

        if detected_name:
            for chip_key, entry in _NVIDIA_CHIP_TABLE.items():
                if chip_key.upper() in detected_name.upper():
                    tflops = _nvidia_peak_tflops(entry, precision)
                    return detected_name, tflops * 1e12, entry[3] * 1e9, entry[4]

        # Compute clock (MHz) and memory bandwidth (GB/s) for device 0.
        clock_out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=clocks.max.sm,memory.total,clocks.max.mem",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=10,
        )
        parts = [p.strip() for p in clock_out.strip().split(",")]
        if len(parts) < 3:
            return None, None, None, ()
        sm_mhz = float(parts[0])
        mem_mhz = float(parts[2])
        mult = _precision_multiplier(precision)
        peak_flops = sm_mhz * 1e6 * 2 * 5120 * mult
        bandwidth = mem_mhz * 1e6 * 2 * 256 / 8
        caches = (CacheSpec("L2", bandwidth * 3.0, 40 * 1024 * 1024),)
        return detected_name or "NVIDIA GPU", peak_flops, bandwidth, caches
    except (subprocess.SubprocessError, OSError, ValueError):
        return None, None, None, ()


# Apple Silicon CPU clocks (P-core, E-core) per generation.  Each P-core issues
# four 128-bit FP32 FMAs per cycle (32 FLOP/cycle) and each E-core two
# (16 FLOP/cycle): the NEON peak an XLA/Eigen CPU backend can reach.
# Accelerate (PyTorch's CPU BLAS on macOS) also drives the matrix coprocessor
# (AMX, SME on M4) that each CPU cluster shares, so the CPU peak is whichever
# of the two is higher.
_APPLE_CPU_CLOCKS: dict[str, tuple[float, float]] = {
    "M1": (3.2e9, 2.06e9),
    "M2": (3.5e9, 2.42e9),
    "M3": (4.05e9, 2.75e9),
    "M4": (4.4e9, 2.9e9),
}

# FP32 FLOP/cycle of one cluster's matrix coprocessor: a 16x16 FP32 outer-product
# FMA per cycle (512 FLOP) on a P-cluster; E-clusters carry a quarter-rate unit.
_APPLE_AMX_FLOP_PER_CYCLE = (512.0, 128.0)


def _sysctl_int(key: str) -> int | None:
    if not shutil.which("sysctl"):
        return None
    try:
        out = subprocess.check_output(
            ["sysctl", "-n", key], text=True, timeout=5, stderr=subprocess.DEVNULL
        )
        return int(out.strip())
    except (subprocess.SubprocessError, OSError, ValueError):
        return None


def _apple_cpu_peak_flops(chip_name: str | None) -> float | None:
    """FP32 peak of an Apple Silicon CPU complex (NEON or AMX), or ``None`` if unknown."""
    if not chip_name:
        return None
    match = re.search(r"\b(M\d+)\b", chip_name)
    if match is None or match.group(1) not in _APPLE_CPU_CLOCKS:
        return None
    p_cores = _sysctl_int("hw.perflevel0.physicalcpu")
    e_cores = _sysctl_int("hw.perflevel1.physicalcpu") or 0
    if not p_cores:
        return None
    p_clock, e_clock = _APPLE_CPU_CLOCKS[match.group(1)]
    neon = p_cores * p_clock * 32.0 + e_cores * e_clock * 16.0
    p_clusters = _clusters(p_cores, _sysctl_int("hw.perflevel0.cpusperl2"))
    e_clusters = _clusters(e_cores, _sysctl_int("hw.perflevel1.cpusperl2"))
    p_amx, e_amx = _APPLE_AMX_FLOP_PER_CYCLE
    amx = p_clusters * p_clock * p_amx + e_clusters * e_clock * e_amx
    return max(neon, amx)


def _clusters(cores: int, cores_per_cluster: int | None) -> int:
    """Number of CPU clusters (cores sharing an L2 and a matrix unit)."""
    if cores <= 0:
        return 0
    if not cores_per_cluster:
        return 1
    return -(-cores // cores_per_cluster)


# FP32 FLOP per cycle per core for each SIMD level, assuming two vector FMA (or
# add + multiply) pipes per core: a datasheet-style upper bound, so a roofline
# lower bound built on it holds even for hand-tuned BLAS.
_X86_SIMD_FLOP_PER_CYCLE: tuple[tuple[str, tuple[str, ...], float], ...] = (
    ("AVX-512", ("avx512f",), 64.0),  # 2 x 512-bit FMA: 2 x 16 lanes x 2
    ("AVX2+FMA", ("avx2", "fma"), 32.0),  # 2 x 256-bit FMA
    ("AVX", ("avx",), 16.0),  # 256-bit add + 256-bit multiply
    ("SSE2", ("sse2",), 8.0),  # 128-bit add + 128-bit multiply
)
_ARM_SIMD_FLOP_PER_CYCLE: tuple[tuple[str, tuple[str, ...], float], ...] = (
    ("SVE", ("sve",), 32.0),  # up to 2 x 256-bit FMA (Neoverse V1)
    ("NEON", ("asimd",), 16.0),  # 2 x 128-bit FMA
)
_SCALAR_FLOP_PER_CYCLE = 2.0  # one scalar FP32 FMA


@dataclass(frozen=True)
class CpuInfo:
    """CPU model name and its widest SIMD unit, as reported by the OS."""

    name: str | None
    simd: str
    flop_per_cycle: float  # FP32 FLOP per cycle per core


def _simd_from_flags(flags: set[str]) -> tuple[str, float]:
    for table in (_X86_SIMD_FLOP_PER_CYCLE, _ARM_SIMD_FLOP_PER_CYCLE):
        for label, required, flop in table:
            if all(flag in flags for flag in required):
                return label, flop
    return "scalar", _SCALAR_FLOP_PER_CYCLE


def _parse_proc_cpuinfo(text: str) -> CpuInfo:
    """Read the model name and SIMD flags of the first CPU in ``/proc/cpuinfo``."""
    name: str | None = None
    flags: set[str] = set()
    for line in text.splitlines():
        key, sep, value = line.partition(":")
        if not sep:
            continue
        key = key.strip().lower()
        value = value.strip()
        # x86: "model name" + "flags"; ARM: "Features", and "model name" only on
        # some kernels ("Hardware"/"CPU part" otherwise, which are not names).
        if key == "model name" and name is None and value:
            name = value
        elif key in ("flags", "features") and not flags:
            flags = set(value.lower().split())
    label, flop = _simd_from_flags(flags)
    return CpuInfo(name, label, flop)


def _sysctl_str(key: str) -> str | None:
    if not shutil.which("sysctl"):
        return None
    try:
        out = subprocess.check_output(
            ["sysctl", "-n", key], text=True, timeout=5, stderr=subprocess.DEVNULL
        ).strip()
    except (subprocess.SubprocessError, OSError):
        return None
    return out or None


# Windows ``IsProcessorFeaturePresent`` codes (winnt.h) and the /proc/cpuinfo
# flags each one implies.  Windows has no FMA code; every AVX2 CPU (Haswell,
# Zen and later) also has FMA3, and assuming FMA can only raise the peak, which
# keeps a roofline lower bound valid.
_WINDOWS_CPU_FEATURES: tuple[tuple[int, tuple[str, ...]], ...] = (
    (10, ("sse2",)),  # PF_XMMI64_INSTRUCTIONS_AVAILABLE
    (39, ("avx",)),  # PF_AVX_INSTRUCTIONS_AVAILABLE
    (40, ("avx2", "fma")),  # PF_AVX2_INSTRUCTIONS_AVAILABLE
    (41, ("avx512f",)),  # PF_AVX512F_INSTRUCTIONS_AVAILABLE
    (19, ("asimd",)),  # PF_ARM_NEON_INSTRUCTIONS_AVAILABLE
)


def _windows_registry_cpu() -> tuple[str | None, float | None]:
    """(model name, clock in Hz) of CPU 0 from the Windows registry, or Nones."""
    if sys.platform != "win32":
        return None, None
    import winreg

    try:
        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
        ) as key:
            name = str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip() or None
            try:
                mhz = float(winreg.QueryValueEx(key, "~MHz")[0])
            except (OSError, ValueError):
                mhz = 0.0
    except OSError:
        return None, None
    return name, mhz * 1e6 if mhz > 0 else None


def _windows_cpu_flags(is_present: Any = None) -> set[str]:
    """SIMD flags (in /proc/cpuinfo spelling) that Windows reports for this CPU."""
    if is_present is None:
        if sys.platform != "win32":
            return set()
        import ctypes

        is_present = ctypes.windll.kernel32.IsProcessorFeaturePresent
    flags: set[str] = set()
    for code, implied in _WINDOWS_CPU_FEATURES:
        if is_present(code):
            flags.update(implied)
    return flags


def _probe_cpu_info() -> CpuInfo:
    """Return the CPU's model name and SIMD width (Linux, Windows or Intel macOS)."""
    try:
        with open("/proc/cpuinfo") as fh:
            return _parse_proc_cpuinfo(fh.read())
    except OSError:
        pass
    if sys.platform == "win32":
        name, _ = _windows_registry_cpu()
        try:
            flags = _windows_cpu_flags()
        except (AttributeError, OSError):
            flags = set()
        label, flop = _simd_from_flags(flags)
        return CpuInfo(name, label, flop)
    brand = _sysctl_str("machdep.cpu.brand_string")
    if brand is None:
        return CpuInfo(None, "scalar", _SCALAR_FLOP_PER_CYCLE)
    # Intel macOS lists AVX/SSE in features and AVX2/AVX512F in leaf7_features,
    # in upper case with dots ("SSE4.1", "AVX1.0"); "FMA" is in features.
    words = " ".join(
        _sysctl_str(key) or "" for key in ("machdep.cpu.features", "machdep.cpu.leaf7_features")
    )
    flags = {re.sub(r"1\.0$", "", word.lower()) for word in words.split()}
    label, flop = _simd_from_flags(flags)
    return CpuInfo(brand, label, flop)


def _probe_cpu_flops() -> tuple[int, float | None]:
    """Return (logical_core_count, clock_hz_or_None) from sysctl, the registry or /proc."""
    import os

    cores = os.cpu_count() or 1
    clock_hz: float | None = None

    if shutil.which("sysctl"):
        # Try keys in priority order; Apple Silicon uses perflevel0 (P-core).
        for key in (
            "hw.cpufrequency_max",  # Intel macOS
            "hw.perflevel0.cpufrequency_max",  # Apple Silicon P-core
            "hw.cpufrequency",  # some Linux/BSD
        ):
            try:
                out = subprocess.check_output(
                    ["sysctl", "-n", key],
                    text=True,
                    timeout=5,
                    stderr=subprocess.DEVNULL,
                )
                val = out.strip()
                if val:
                    clock_hz = float(val)
                    break
            except (subprocess.SubprocessError, OSError, ValueError):
                continue

    if clock_hz is None and sys.platform == "win32":
        _, clock_hz = _windows_registry_cpu()  # the rated clock; Windows has no max
    if clock_hz is None:
        clock_hz = _linux_max_clock_hz()

    return cores, clock_hz


def _linux_max_clock_hz() -> float | None:
    """Return the CPU's maximum clock on Linux, or None.

    ``cpu MHz`` in /proc/cpuinfo is the *current* frequency, which frequency
    scaling moves between calls (e.g. 0.8 GHz idle vs 3.1 GHz busy), so a peak
    derived from it is not reproducible. Prefer the cpufreq maximum, then the
    nominal clock in the model name, then the highest current per-core value.
    """
    import re

    try:
        with open("/sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_max_freq") as fh:
            khz = float(fh.read().strip())
        if khz > 0:
            return khz * 1e3
    except (OSError, ValueError):
        pass

    nominal_hz: float | None = None
    current_hz: list[float] = []
    try:
        with open("/proc/cpuinfo") as fh:
            for line in fh:
                key, _, value = line.partition(":")
                key = key.strip()
                if key == "model name" and nominal_hz is None:
                    m = re.search(r"@\s*([\d.]+)\s*GHz", value)
                    if m:
                        nominal_hz = float(m.group(1)) * 1e9
                elif key == "cpu MHz":
                    try:
                        current_hz.append(float(value.strip()) * 1e6)
                    except ValueError:
                        continue
    except OSError:
        return None

    candidates = [hz for hz in (nominal_hz, max(current_hz, default=None)) if hz]
    return max(candidates) if candidates else None


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def detect_hardware(
    bandwidth_benchmark_mb: int = 256,
    precision: str = "fp32",
    benchmark_memory: bool = True,
    device: Any = None,
    measured: HardwareCalibration | None = None,
) -> tuple[HardwareSpec, DetectionResult]:
    """Probe this machine and return a ``HardwareSpec`` for roofline analysis.

    The spec's peak and bandwidth are the published or estimated figures,
    raised to the on-device measurement where that is higher (a roofline peak
    must not sit below a rate the device achieves).  ``DetectionResult.source``
    says for each which one was used, and lists the measured values.

    Args:
        bandwidth_benchmark_mb: Working-set size in MiB for the CPU NumPy
            bandwidth benchmark. Increase it for machines with very large L3
            caches (for example 512 for server CPUs).
        precision: Target precision (``"fp32"``, ``"fp16"``, ``"bf16"`` or
            ``"int8"``). Accelerators report higher peak compute for lower
            precisions.
        benchmark_memory: Whether to run live benchmarks: the NumPy STREAM
            triad for a CPU spec, and ``measure_device`` when ``device`` is
            a framework device object.
        device: The device the workload runs on: ``"cpu"``, ``"gpu"`` or a
            framework device object (``jax.devices()[0]``,
            ``torch.device("mps")``, an array). ``None`` assumes the fastest
            detected accelerator. With ``"cpu"`` the GPU tables are skipped
            even when a GPU is present.
        measured: An on-device measurement of this device (from
            ``measure_device`` or an adapter's ``calibrate()``) to use
            instead of measuring here.

    Returns:
        A ``(spec, result)`` pair: the ``HardwareSpec`` to pass to
        ``analyze_gap``, and a ``DetectionResult`` with every raw
        probed value for display.

    Raises:
        ValueError: If the device type can't be determined, or for TPUs and
            other devices without a spec table. Measure those with
            ``neural_cost.adapters.JaxAdapter.calibrate`` or pass an
            explicit ``HardwareSpec``.
    """
    kind = normalize_device_type(device)
    if device is not None and kind is None:
        raise ValueError(f"cannot determine the device type of {device!r}; use 'cpu' or 'gpu'")
    if kind == "tpu":
        raise ValueError(
            "no published-spec table for TPU devices; pass an explicit HardwareSpec "
            "or measure the device with JaxAdapter().calibrate()"
        )
    if measured is None and benchmark_memory and device is not None:
        measured = measure_device(device)
    device_flops = measured.achievable_flops if measured is not None else None
    device_bw = measured.achievable_bandwidth if measured is not None else None
    device_source = measured.source if measured is not None else None
    mult = _precision_multiplier(precision)
    precision_tag = f"[{precision.upper()}]"

    # --- Apple Silicon ---
    chip_name, apple_peak_flops, apple_bw, apple_caches = _probe_apple_silicon()
    if apple_peak_flops is not None and kind != "cpu":
        peak_flops, flops_won = _at_least(apple_peak_flops * mult, device_flops)
        memory_bandwidth, bw_won = _at_least(apple_bw, device_bw)
        assert peak_flops is not None
        source = f"Apple Silicon table ({chip_name}) {precision_tag}" + _provenance(
            "measured on device" if flops_won else "table",
            "measured on device" if bw_won else "table",
            measured,
            None,
        )
        cores, clock_hz = _probe_cpu_flops()
        return (
            HardwareSpec(
                chip_name or "Apple Silicon",
                peak_flops,
                memory_bandwidth or 0.0,
                caches=apple_caches,
                device_type="gpu",
            ),
            DetectionResult(
                chip_name,
                cores,
                clock_hz,
                None,
                peak_flops,
                memory_bandwidth or 0.0,
                source,
                device_flops,
                device_bw,
                device_source,
            ),
        )

    # --- NVIDIA GPU ---
    gpu_name, nvidia_flops, nvidia_bw, nvidia_caches = (
        _probe_nvidia(precision=precision) if kind != "cpu" else (None, None, None, ())
    )
    if nvidia_flops is not None and nvidia_bw is not None:
        peak_flops, flops_won = _at_least(nvidia_flops, device_flops)
        memory_bandwidth, bw_won = _at_least(nvidia_bw, device_bw)
        assert peak_flops is not None and memory_bandwidth is not None
        source = f"NVIDIA profile ({gpu_name}) {precision_tag}" + _provenance(
            "measured on device" if flops_won else "table",
            "measured on device" if bw_won else "table",
            measured,
            None,
        )
        cores, clock_hz = _probe_cpu_flops()
        return (
            HardwareSpec(
                gpu_name or "NVIDIA GPU",
                peak_flops,
                memory_bandwidth,
                caches=nvidia_caches,
                device_type="gpu",
            ),
            DetectionResult(
                gpu_name,
                cores,
                clock_hz,
                None,
                peak_flops,
                memory_bandwidth,
                source,
                device_flops,
                device_bw,
                device_source,
            ),
        )

    if kind == "gpu":
        raise ValueError(
            "device is a GPU but no GPU could be identified (Apple Silicon or nvidia-smi); "
            "pass an explicit HardwareSpec(peak_flops=..., memory_bandwidth=...) or measure "
            "the device with detect_hardware(measured=adapter.calibrate())"
        )

    # --- CPU fallback ---
    measured_bw = (
        _measure_bandwidth_gb_s(size_mb=bandwidth_benchmark_mb) if benchmark_memory else None
    )
    cores, clock_hz = _probe_cpu_flops()
    apple_cpu_flops = _apple_cpu_peak_flops(chip_name)
    cpu_info = (
        _probe_cpu_info()
        if apple_cpu_flops is None
        else CpuInfo(chip_name, "NEON/AMX", _SCALAR_FLOP_PER_CYCLE)
    )
    if apple_cpu_flops is not None:
        estimated_flops = apple_cpu_flops * mult
    elif clock_hz:
        # Widest SIMD unit the CPU reports (2 FLOP/cycle scalar FMA without one).
        estimated_flops = cores * clock_hz * cpu_info.flop_per_cycle * mult
    else:
        # Unknown clock: assume 3 GHz, an upper bound for most server parts.
        estimated_flops = cores * 3e9 * cpu_info.flop_per_cycle * mult
    peak_flops, flops_won = _at_least(estimated_flops, device_flops)
    assert peak_flops is not None

    # Apple Silicon CPU and GPU share unified memory, so the CPU's bound is the
    # chip's published bandwidth: the NumPy triad reaches well
    # under half of it, while multi-threaded BLAS gets close.  Elsewhere the
    # measurements are the only figures available.
    triad = measured_bw * 1e9 if measured_bw is not None else None
    listed = apple_bw if (apple_bw and apple_cpu_flops is not None) else None
    bandwidth, triad_won = _at_least(listed, triad)
    bandwidth, bw_won = _at_least(bandwidth, device_bw)
    if bw_won:
        bandwidth_label = "measured on device"
    elif triad_won:
        bandwidth_label = "NumPy STREAM triad"
    elif bandwidth is not None:
        bandwidth_label = "table"
    else:
        bandwidth, bandwidth_label = (apple_bw, "table") if apple_bw else (30e9, "default 30 GB/s")
    assert bandwidth is not None
    memory_bandwidth = bandwidth
    source = (
        f"CPU estimate ({cores} cores"
        + (f" @ {clock_hz / 1e9:.2f} GHz" if clock_hz else "")
        + (
            ", Apple NEON/AMX table"
            if apple_cpu_flops is not None
            else f", {cpu_info.simd} {cpu_info.flop_per_cycle:g} FLOP/cycle/core"
        )
        + f" {precision_tag})"
        + _provenance(
            "measured on device" if flops_won else "estimate",
            bandwidth_label,
            measured,
            measured_bw,
        )
    )

    if chip_name:
        cpu_name = f"{chip_name.split(' (')[0]} (CPU)"
    else:
        cpu_name = cpu_info.name or "CPU"
    return (
        HardwareSpec(cpu_name, peak_flops, memory_bandwidth, device_type="cpu"),
        DetectionResult(
            chip_name or cpu_info.name,
            cores,
            clock_hz,
            measured_bw,
            peak_flops,
            memory_bandwidth,
            source,
            device_flops,
            device_bw,
            device_source,
        ),
    )
