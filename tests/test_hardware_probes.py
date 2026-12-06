"""Platform probes in ``hardware_detect``, mocked so every OS takes every path."""

from __future__ import annotations

import io
import subprocess
import sys
import types

import pytest

from neural_cost import hardware_detect as hd


def _which(*present):
    return lambda name: f"/usr/bin/{name}" if name in present else None


def _raise(error):
    def fail(*args, **kwargs):
        raise error

    return fail


def _fake_open(files):
    def opener(path, *args, **kwargs):
        if path in files:
            return io.StringIO(files[path])
        raise FileNotFoundError(path)

    return opener


def test_precision_multiplier():
    assert hd._precision_multiplier("int8") == 4.0
    assert hd._precision_multiplier("fp32") == 1.0


def test_normalize_device_type_falls_back_to_str():
    class Opaque:
        device = None

        def __str__(self):
            return "cuda:1"

    assert hd.normalize_device_type(Opaque()) == "gpu"


def test_bandwidth_benchmark_without_numpy(monkeypatch):
    monkeypatch.setitem(sys.modules, "numpy", None)
    assert hd._measure_bandwidth_gb_s(size_mb=1, repeats=1) is None


def test_framework_device_variants():
    torch = pytest.importorskip("torch")
    jax = pytest.importorskip("jax")

    assert hd._framework_device(torch.ones(1)) == ("torch", torch.device("cpu"))
    assert hd._framework_device(torch.nn.Identity()) is None
    device = jax.devices()[0]
    assert hd._framework_device(device) == ("jax", device)

    class NotADevice:
        pass

    NotADevice.__module__ = "jax.fake"
    assert hd._framework_device(NotADevice()) is None


class TestAppleProbe:
    def test_profiler_fails(self, monkeypatch):
        monkeypatch.setattr(hd.shutil, "which", _which("system_profiler"))
        monkeypatch.setattr(hd.subprocess, "check_output", _raise(OSError()))
        assert hd._probe_apple_silicon() == (None, None, None, ())

    def test_no_apple_chip(self, monkeypatch):
        monkeypatch.setattr(hd.shutil, "which", _which("system_profiler"))
        monkeypatch.setattr(hd.subprocess, "check_output", lambda *a, **k: "Processor: Intel\n")
        assert hd._probe_apple_silicon() == (None, None, None, ())


class TestNvidiaProbe:
    def test_no_nvidia_smi(self, monkeypatch):
        monkeypatch.setattr(hd.shutil, "which", _which())
        assert hd._probe_nvidia() == (None, None, None, ())

    @pytest.mark.parametrize(
        ("precision", "tflops"),
        [("fp32", 60.0), ("bf16", 1513.0), ("tf32", 756.0), ("int8", 3026.0)],
    )
    def test_table_lookup(self, monkeypatch, precision, tflops):
        monkeypatch.setattr(hd.shutil, "which", _which("nvidia-smi"))
        monkeypatch.setattr(hd.subprocess, "check_output", lambda *a, **k: "NVIDIA H100 80GB\n")
        name, flops, bandwidth, caches = hd._probe_nvidia(precision)
        assert name == "NVIDIA H100 80GB"
        assert flops == pytest.approx(tflops * 1e12)
        assert bandwidth == pytest.approx(3350e9)
        assert caches

    def _smi(self, monkeypatch, name_output, clock_output):
        def check_output(command, **kwargs):
            if "--query-gpu=gpu_name" in command:
                if isinstance(name_output, Exception):
                    raise name_output
                return name_output
            if isinstance(clock_output, Exception):
                raise clock_output
            return clock_output

        monkeypatch.setattr(hd.shutil, "which", _which("nvidia-smi"))
        monkeypatch.setattr(hd.subprocess, "check_output", check_output)

    def test_clock_estimate_for_unknown_gpu(self, monkeypatch):
        self._smi(monkeypatch, "Some Future GPU\n", "1500, 16000, 1000\n")
        name, flops, bandwidth, _ = hd._probe_nvidia("fp16")
        assert name == "Some Future GPU"
        assert flops == pytest.approx(1500e6 * 2 * 5120 * 2)
        assert bandwidth == pytest.approx(1000e6 * 2 * 256 / 8)

    def test_clock_estimate_without_name(self, monkeypatch):
        self._smi(monkeypatch, OSError(), "1500, 16000, 1000\n")
        assert hd._probe_nvidia()[0] == "NVIDIA GPU"
        self._smi(monkeypatch, "", "1500, 16000, 1000\n")
        assert hd._probe_nvidia()[0] == "NVIDIA GPU"

    def test_short_or_failing_clock_query(self, monkeypatch):
        self._smi(monkeypatch, "X\n", "1500\n")
        assert hd._probe_nvidia() == (None, None, None, ())
        self._smi(monkeypatch, "X\n", subprocess.SubprocessError())
        assert hd._probe_nvidia() == (None, None, None, ())


class TestSysctl:
    def test_missing_sysctl(self, monkeypatch):
        monkeypatch.setattr(hd.shutil, "which", _which())
        assert hd._sysctl_int("hw.ncpu") is None
        assert hd._sysctl_str("hw.model") is None

    def test_failing_sysctl(self, monkeypatch):
        monkeypatch.setattr(hd.shutil, "which", _which("sysctl"))
        monkeypatch.setattr(hd.subprocess, "check_output", lambda *a, **k: "not a number")
        assert hd._sysctl_int("hw.ncpu") is None
        monkeypatch.setattr(hd.subprocess, "check_output", _raise(OSError()))
        assert hd._sysctl_str("hw.model") is None

    def test_apple_cpu_peak_unknown(self, monkeypatch):
        assert hd._apple_cpu_peak_flops("Apple M9") is None
        monkeypatch.setattr(hd, "_sysctl_int", lambda key: None)
        assert hd._apple_cpu_peak_flops("Apple M3") is None


def test_parse_proc_cpuinfo_skips_lines_without_colon():
    info = hd._parse_proc_cpuinfo("processor\nmodel name : Test CPU\nflags : sse2 avx\n")
    assert info == hd.CpuInfo("Test CPU", "AVX", 16.0)


class TestWindows:
    @pytest.fixture
    def winreg(self, monkeypatch):
        values = {"ProcessorNameString": ("  Test CPU  ", 1), "~MHz": (3000, 4)}
        module = types.SimpleNamespace(
            HKEY_LOCAL_MACHINE=0,
            values=values,
            open_error=None,
        )

        class Key:
            def __enter__(self):
                if module.open_error:
                    raise module.open_error
                return self

            def __exit__(self, *exc):
                return False

        def query(key, name):
            value = module.values[name]
            if isinstance(value, Exception):
                raise value
            return value

        module.OpenKey = lambda root, path: Key()
        module.QueryValueEx = query
        monkeypatch.setitem(sys.modules, "winreg", module)
        monkeypatch.setattr(hd.sys, "platform", "win32")
        return module

    def test_registry(self, winreg):
        assert hd._windows_registry_cpu() == ("Test CPU", 3e9)
        winreg.values["~MHz"] = OSError()
        assert hd._windows_registry_cpu() == ("Test CPU", None)
        winreg.open_error = OSError()
        assert hd._windows_registry_cpu() == (None, None)

    def test_registry_off_windows(self, monkeypatch):
        monkeypatch.setattr(hd.sys, "platform", "linux")
        assert hd._windows_registry_cpu() == (None, None)
        assert hd._windows_cpu_flags() == set()

    def test_cpu_flags_from_kernel32(self, monkeypatch, winreg):
        import ctypes

        kernel32 = types.SimpleNamespace(IsProcessorFeaturePresent=lambda code: code in (10, 39))
        monkeypatch.setattr(
            ctypes, "windll", types.SimpleNamespace(kernel32=kernel32), raising=False
        )
        assert hd._windows_cpu_flags() == {"sse2", "avx"}
        monkeypatch.setattr(hd, "open", _fake_open({}), raising=False)
        assert hd._probe_cpu_info() == hd.CpuInfo("Test CPU", "AVX", 16.0)

    def test_cpu_info_without_kernel32(self, monkeypatch, winreg):
        import ctypes

        monkeypatch.delattr(ctypes, "windll", raising=False)
        monkeypatch.setattr(hd, "open", _fake_open({}), raising=False)
        assert hd._probe_cpu_info() == hd.CpuInfo("Test CPU", "scalar", 2.0)

    def test_cpu_flops_reads_registry_clock(self, monkeypatch, winreg):
        monkeypatch.setattr(hd.shutil, "which", _which())
        assert hd._probe_cpu_flops()[1] == 3e9


class TestCpuInfo:
    def test_proc_cpuinfo(self, monkeypatch):
        cpuinfo = "model name : Linux CPU\nflags : sse2 avx avx2 fma\n"
        monkeypatch.setattr(hd, "open", _fake_open({"/proc/cpuinfo": cpuinfo}), raising=False)
        assert hd._probe_cpu_info() == hd.CpuInfo("Linux CPU", "AVX2+FMA", 32.0)

    def test_intel_mac(self, monkeypatch):
        sysctl = {
            "machdep.cpu.brand_string": "Intel(R) Core(TM) i9",
            "machdep.cpu.features": "FPU SSE2 AVX1.0 FMA",
            "machdep.cpu.leaf7_features": "AVX2",
        }
        monkeypatch.setattr(hd, "open", _fake_open({}), raising=False)
        monkeypatch.setattr(hd.sys, "platform", "darwin")
        monkeypatch.setattr(hd, "_sysctl_str", sysctl.get)
        assert hd._probe_cpu_info() == hd.CpuInfo("Intel(R) Core(TM) i9", "AVX2+FMA", 32.0)

    def test_unknown_cpu(self, monkeypatch):
        monkeypatch.setattr(hd, "open", _fake_open({}), raising=False)
        monkeypatch.setattr(hd.sys, "platform", "darwin")
        monkeypatch.setattr(hd, "_sysctl_str", lambda key: None)
        assert hd._probe_cpu_info() == hd.CpuInfo(None, "scalar", 2.0)


class TestLinuxClock:
    def test_zero_cpufreq_and_bad_mhz(self, monkeypatch):
        files = {
            "/sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_max_freq": "0\n",
            "/proc/cpuinfo": "model name : CPU @ 2.00GHz\ncpu MHz : n/a\n",
        }
        monkeypatch.setattr("builtins.open", _fake_open(files))
        assert hd._linux_max_clock_hz() == pytest.approx(2e9)


class TestDetectHardware:
    def test_nvidia(self, monkeypatch):
        monkeypatch.setattr(hd, "_probe_apple_silicon", lambda: (None, None, None, ()))
        monkeypatch.setattr(hd, "_probe_nvidia", lambda precision: ("NVIDIA T4", 8.1e12, 320e9, ()))
        monkeypatch.setattr(hd, "_probe_cpu_flops", lambda: (4, 2e9))
        spec, result = hd.detect_hardware(benchmark_memory=False)
        assert spec.name == "NVIDIA T4" and spec.device_type == "gpu"
        assert result.source.startswith("NVIDIA profile (NVIDIA T4) [FP32]; peak: table")

    def test_cpu_with_unknown_clock(self, monkeypatch):
        monkeypatch.setattr(hd, "_probe_apple_silicon", lambda: (None, None, None, ()))
        monkeypatch.setattr(hd, "_probe_cpu_flops", lambda: (2, None))
        monkeypatch.setattr(hd, "_probe_cpu_info", lambda: hd.CpuInfo(None, "scalar", 2.0))
        spec, result = hd.detect_hardware(benchmark_memory=False, device="cpu")
        assert spec.peak_flops == pytest.approx(2 * 3e9 * 2.0)
        assert spec.memory_bandwidth == 30e9
        assert "@" not in result.source


class TestCpuClockFromSysctl:
    def test_tries_keys_in_order(self, monkeypatch):
        answers = {"hw.cpufrequency_max": OSError(), "hw.perflevel0.cpufrequency_max": ""}
        answers["hw.cpufrequency"] = "2400000000\n"

        def check_output(command, **kwargs):
            answer = answers[command[-1]]
            if isinstance(answer, Exception):
                raise answer
            return answer

        monkeypatch.setattr(hd.shutil, "which", _which("sysctl"))
        monkeypatch.setattr(hd.subprocess, "check_output", check_output)
        assert hd._probe_cpu_flops()[1] == 2.4e9
        assert hd._sysctl_str("hw.cpufrequency") == "2400000000"

    def test_falls_back_when_no_key_answers(self, monkeypatch):
        monkeypatch.setattr(hd.shutil, "which", _which("sysctl"))
        monkeypatch.setattr(hd.subprocess, "check_output", lambda *a, **k: "")
        monkeypatch.setattr(hd.sys, "platform", "linux")
        monkeypatch.setattr(hd, "_linux_max_clock_hz", lambda: 1e9)
        assert hd._probe_cpu_flops()[1] == 1e9
