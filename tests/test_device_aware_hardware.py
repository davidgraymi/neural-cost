"""Device-aware hardware selection (issue #51)."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from neural_cost import (
    CostEstimate,
    HardwareSpec,
    Measurement,
    analyze_gap,
    detect_hardware,
    device_mismatch,
    normalize_device_type,
)

APPLE_M3 = ("Apple M3", 3.6e12, 100e9, ())


@pytest.mark.parametrize(
    ("device", "expected"),
    [
        ("cpu", "cpu"),
        ("cpu:0", "cpu"),
        ("TFRT_CPU_0", "cpu"),
        ("cuda:0", "gpu"),
        ("mps", "gpu"),
        ("METAL", "gpu"),
        ("MpsDevice(id=0)", "gpu"),
        ("TPU_0", "tpu"),
        (SimpleNamespace(platform="cpu"), "cpu"),
        (SimpleNamespace(type="mps"), "gpu"),
        (SimpleNamespace(device=SimpleNamespace(platform="gpu")), "gpu"),
        ("banana", None),
        (None, None),
    ],
)
def test_normalize_device_type(device, expected):
    assert normalize_device_type(device) == expected


@patch(
    "neural_cost.hardware_detect._sysctl_int",
    side_effect={
        "hw.perflevel0.physicalcpu": 4,
        "hw.perflevel1.physicalcpu": 4,
        "hw.perflevel0.cpusperl2": 4,
        "hw.perflevel1.cpusperl2": 4,
    }.get,
)
@patch("neural_cost.hardware_detect._probe_cpu_flops", return_value=(8, None))
@patch("neural_cost.hardware_detect._probe_nvidia", return_value=(None, None, None, ()))
@patch("neural_cost.hardware_detect._probe_apple_silicon", return_value=APPLE_M3)
def test_cpu_device_skips_apple_gpu_table(_apple, _nvidia, _cpu, _sysctl):
    gpu, _ = detect_hardware(benchmark_memory=False)
    cpu, detection = detect_hardware(benchmark_memory=False, device="cpu")
    assert gpu.device_type == "gpu" and gpu.peak_flops == 3.6e12
    assert cpu.device_type == "cpu"
    assert cpu.name == "Apple M3 (CPU)"
    # The AMX peak (one P- and one E-cluster) beats NEON's 4x4.05x32 + 4x2.75x16.
    assert cpu.peak_flops == pytest.approx(4.05e9 * 512 + 2.75e9 * 128)
    assert cpu.peak_flops > 4 * 4.05e9 * 32 + 4 * 2.75e9 * 16
    # Unified memory: the chip's bandwidth bounds the CPU too.
    assert cpu.memory_bandwidth == 100e9
    assert "CPU estimate" in detection.source


@patch("neural_cost.hardware_detect._sysctl_int", side_effect={"hw.perflevel0.physicalcpu": 4}.get)
@patch("neural_cost.hardware_detect._probe_cpu_flops", return_value=(4, None))
@patch("neural_cost.hardware_detect._probe_nvidia", return_value=(None, None, None, ()))
@patch("neural_cost.hardware_detect._probe_apple_silicon", return_value=APPLE_M3)
@patch("neural_cost.hardware_detect._measure_bandwidth_gb_s", return_value=41.0)
def test_apple_cpu_bandwidth_is_not_the_single_threaded_triad(_bw, _apple, _nvidia, _cpu, _sysctl):
    # A one-thread NumPy triad reaches well under the unified-memory bandwidth
    # that multi-threaded BLAS sustains; a lower bound must use the chip's.
    cpu, detection = detect_hardware(device="cpu")
    assert cpu.memory_bandwidth == 100e9
    assert detection.measured_bandwidth_gb_s == 41.0


@patch("neural_cost.hardware_detect._probe_apple_silicon", return_value=APPLE_M3)
def test_framework_device_objects_select_spec(_apple):
    spec, _ = detect_hardware(benchmark_memory=False, device=SimpleNamespace(platform="METAL"))
    assert spec.device_type == "gpu"


@patch("neural_cost.hardware_detect._probe_nvidia", return_value=(None, None, None, ()))
@patch("neural_cost.hardware_detect._probe_apple_silicon", return_value=(None, None, None, ()))
def test_gpu_without_table_and_tpu_raise(_apple, _nvidia):
    with pytest.raises(ValueError, match="no GPU"):
        detect_hardware(benchmark_memory=False, device="cuda")
    with pytest.raises(ValueError, match="TPU"):
        detect_hardware(benchmark_memory=False, device="tpu")
    with pytest.raises(ValueError, match="device type"):
        detect_hardware(benchmark_memory=False, device="banana")


def test_analyze_gap_warns_on_device_mismatch():
    estimate = CostEstimate(10**9, 10**8, 10**8, 1)
    gpu = HardwareSpec("Apple M3", 3.6e12, 100e9, device_type="gpu")
    cpu_run = Measurement(0.02, (0.02,), device="cpu:0")
    gap = analyze_gap(estimate, cpu_run, gpu)
    assert gap.findings[0].startswith("Device mismatch")
    assert device_mismatch(Measurement(0.02, (0.02,), device="mps:0"), gpu) is None
    # Unknown on either side: no warning.
    assert device_mismatch(cpu_run, HardwareSpec("x", 1e12, 1e11)) is None
    assert device_mismatch(Measurement(0.02, (0.02,)), gpu) is None


def test_jax_adapter_hardware_uses_active_device():
    jax = pytest.importorskip("jax")
    from neural_cost.adapters import JaxAdapter

    spec, _ = JaxAdapter().hardware(benchmark_memory=False)
    assert spec.device_type == normalize_device_type(jax.devices()[0])


def test_jax_benchmark_records_device_from_nested_arguments():
    jax = pytest.importorskip("jax")
    from neural_cost.adapters import JaxAdapter

    variables = {"params": {"w": jax.numpy.ones((4, 4))}}
    measurement = JaxAdapter().benchmark(
        lambda v, x: x @ v["params"]["w"], variables, jax.numpy.ones((2, 4)), warmup=0, repeats=1
    )
    assert normalize_device_type(measurement.device) == normalize_device_type(jax.devices()[0])


# --- On-device measurement (issue #123) ---------------------------------------


def _calibration(flops: float, bandwidth: float):
    from neural_cost import HardwareCalibration

    return HardwareCalibration(flops, bandwidth, source="torch microbenchmarks (mps, float32)")


@patch("neural_cost.hardware_detect._probe_cpu_flops", return_value=(8, None))
@patch("neural_cost.hardware_detect._measure_bandwidth_gb_s")
@patch("neural_cost.hardware_detect._probe_apple_silicon", return_value=APPLE_M3)
def test_gpu_spec_never_uses_the_cpu_triad(_apple, triad, _cpu):
    spec, detection = detect_hardware(device="mps")
    triad.assert_not_called()
    assert detection.measured_bandwidth_gb_s is None
    assert spec.memory_bandwidth == 100e9
    assert "NumPy" not in detection.source
    assert "peak: table, bandwidth: table" in detection.source


@patch("neural_cost.hardware_detect._probe_cpu_flops", return_value=(8, None))
@patch("neural_cost.hardware_detect._probe_apple_silicon", return_value=APPLE_M3)
def test_gpu_spec_reports_the_on_device_measurement(_apple, _cpu):
    spec, detection = detect_hardware(device="mps", measured=_calibration(2.9e12, 91e9))
    # Below the table: the spec keeps the table values and reports the measurement.
    assert (spec.peak_flops, spec.memory_bandwidth) == (3.6e12, 100e9)
    assert (detection.device_flops, detection.device_bandwidth) == (2.9e12, 91e9)
    assert "peak: table, bandwidth: table" in detection.source
    assert "measured on device: 2.90 TFLOP/s matmul, 91.0 GB/s streaming" in detection.source

    # Above the table: a peak must not sit below an achieved rate.
    spec, detection = detect_hardware(device="mps", measured=_calibration(2.9e12, 120e9))
    assert spec.memory_bandwidth == 120e9
    assert "peak: table, bandwidth: measured on device" in detection.source


@patch("neural_cost.hardware_detect._probe_cpu_flops", return_value=(4, 3e9))
@patch("neural_cost.hardware_detect._probe_nvidia", return_value=(None, None, None, ()))
@patch("neural_cost.hardware_detect._probe_apple_silicon", return_value=(None, None, None, ()))
@patch("neural_cost.hardware_detect._measure_bandwidth_gb_s", return_value=20.0)
def test_cpu_spec_names_each_source(_triad, _apple, _nvidia, _cpu):
    spec, detection = detect_hardware(device="cpu")
    assert spec.memory_bandwidth == 20e9
    assert "peak: estimate, bandwidth: NumPy STREAM triad" in detection.source
    spec, detection = detect_hardware(device="cpu", measured=_calibration(1e15, 25e9))
    assert (spec.peak_flops, spec.memory_bandwidth) == (1e15, 25e9)
    assert "peak: measured on device, bandwidth: measured on device" in detection.source
    assert "NumPy STREAM triad (CPU): 20.0 GB/s" in detection.source


def test_measure_device_ignores_strings():
    from neural_cost import measure_device

    assert measure_device("cuda") is None
    assert measure_device(SimpleNamespace(platform="gpu")) is None


def test_measure_device_runs_on_a_torch_device():
    torch = pytest.importorskip("torch")
    from neural_cost import measure_device

    calibration = measure_device(torch.zeros(1).device, quick=True)
    assert calibration is not None
    assert calibration.achievable_flops > 0 and calibration.achievable_bandwidth > 0
    assert "cpu" in calibration.source


def test_measure_device_runs_on_a_jax_array():
    jax = pytest.importorskip("jax")
    from neural_cost import measure_device

    calibration = measure_device(jax.numpy.ones(4), quick=True)
    assert calibration is not None and calibration.achievable_bandwidth > 0
