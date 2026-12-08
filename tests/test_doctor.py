"""neural-cost doctor: each environment check with its condition mocked (issue #185)."""

import json
from types import SimpleNamespace

import pytest

from neural_cost import doctor
from neural_cost.cli.root import build_parser
from neural_cost.doctor import (
    FAIL,
    OK,
    SKIP,
    WARN,
    Check,
    FrameworkInfo,
    check_frameworks,
    check_jax_apple_gpu,
    check_jax_plugins,
    check_power,
    check_spec_table,
    check_versions,
    exit_status,
    render,
)


def _by_name(checks):
    return {check.name: check for check in checks}


# --- frameworks and devices ---------------------------------------------------


def test_no_framework_installed_warns():
    (check,) = check_frameworks([])
    assert check.status == WARN and "neural-cost[torch]" in check.fix


def test_frameworks_list_devices_and_broken_import_fails():
    checks = _by_name(
        check_frameworks(
            [
                FrameworkInfo("torch", "2.5.0", ["cuda:0 (NVIDIA A100)", "cpu"]),
                FrameworkInfo("jax", "0.4.34", ["METAL:0"], "computing on METAL:0: boom"),
            ]
        )
    )
    assert checks["torch"].status == OK and "cuda:0 (NVIDIA A100), cpu" in checks["torch"].message
    assert checks["jax"].status == FAIL and "boom" in checks["jax"].message
    assert "neural-cost[jax]" in checks["jax"].fix


def test_probe_frameworks_reports_import_errors(monkeypatch):
    def broken():
        raise ImportError("libcudart.so not found")

    monkeypatch.setattr(doctor, "_PROBES", {"json": broken})
    (info,) = doctor.probe_frameworks()
    assert info.name == "json" and "libcudart" in info.error


# --- Apple GPU plugins ----------------------------------------------------------


def test_both_apple_plugins_fail():
    assert check_jax_plugins({"jax-mps": "0.11.0", "jax-metal": "0.1.1"}).status == FAIL
    assert check_jax_plugins({"jax-mps": "0.11.0"}).status == OK
    assert check_jax_plugins({}).status == SKIP


MAC = ("Darwin", "arm64")


def test_jax_on_mac_cpu_without_plugin_warns():
    jax = FrameworkInfo("jax", "0.11.0", ["cpu:0"])
    check = check_jax_apple_gpu(*MAC, {"jax": "0.11.0"}, jax, None)
    assert check.status == WARN and "jax-mps" in check.fix


def test_jax_on_mac_cpu_with_plugin_suggests_platform():
    jax = FrameworkInfo("jax", "0.4.34", ["cpu:0"])
    check = check_jax_apple_gpu(*MAC, {"jax-metal": "0.1.1"}, jax, None)
    assert check.status == WARN and "JAX_PLATFORMS=METAL" in check.fix
    assert check_jax_apple_gpu(*MAC, {"jax-metal": "0.1.1"}, jax, "cpu").status == OK


def test_jax_on_mac_gpu_is_ok_and_other_systems_skip():
    on_gpu = FrameworkInfo("jax", "0.11.0", ["mps:0"])
    assert check_jax_apple_gpu(*MAC, {"jax-mps": "0.11.0"}, on_gpu, "mps").status == OK
    on_cpu = FrameworkInfo("jax", "0.11.0", ["cpu:0"])
    assert check_jax_apple_gpu("Linux", "x86_64", {}, on_cpu, None).status == SKIP
    assert check_jax_apple_gpu(*MAC, {}, None, None).status == SKIP


# --- version pins ---------------------------------------------------------------


def test_jax_jaxlib_mismatch_fails():
    (check,) = check_versions({"jax": "0.4.34", "jaxlib": "0.5.0"})
    assert check.status == FAIL and check.fix == "pip install jaxlib==0.4.34"
    (check,) = check_versions({"jax": "0.4.35", "jaxlib": "0.4.34"})
    assert check.status == OK
    (check,) = check_versions({"jax": "0.4.34"})
    assert check.status == FAIL and "without jaxlib" in check.message
    assert check_versions({})[0].status == SKIP


def test_jax_mps_pin():
    checks = _by_name(check_versions({"jax": "0.10.1", "jaxlib": "0.10.1", "jax-mps": "0.11.0"}))
    assert checks["jax-mps-pin"].status == FAIL and "0.11.x" in checks["jax-mps-pin"].message
    checks = _by_name(check_versions({"jax": "0.11.2", "jaxlib": "0.11.2", "jax-mps": "0.11.0"}))
    assert checks["jax-mps-pin"].status == OK


def test_jax_metal_pin():
    checks = _by_name(check_versions({"jax": "0.5.0", "jaxlib": "0.5.0", "jax-metal": "0.1.1"}))
    assert checks["jax-metal-pin"].status == FAIL and "0.4.34" in checks["jax-metal-pin"].message
    checks = _by_name(check_versions({"jax": "0.4.34", "jaxlib": "0.4.34", "jax-metal": "0.1.1"}))
    assert checks["jax-metal-pin"].status == OK
    checks = _by_name(check_versions({"jax": "0.4.34", "jaxlib": "0.4.34", "jax-metal": "9.0"}))
    assert checks["jax-metal-pin"].status == SKIP


def test_cuda_plugin_pin():
    versions = {"jax": "0.5.0", "jaxlib": "0.5.0", "jax-cuda12-plugin": "0.4.38"}
    check = _by_name(check_versions(versions))["jax-cuda12-plugin-pin"]
    assert check.status == FAIL and check.fix == 'pip install -U "jax[cuda12]"'
    versions["jax-cuda12-plugin"] = "0.5.0"
    assert "jax-cuda12-plugin-pin" not in _by_name(check_versions(versions))


# --- spec tables ----------------------------------------------------------------


def _detect(gpu_name=None, gpu_source="NVIDIA profile (x) [FP32]", clock_hz=3e9):
    def detect(device, benchmark_memory):
        assert benchmark_memory is False
        if device == "tpu":
            raise ValueError("no published-spec table for TPU devices")
        if device == "gpu":
            if gpu_name is None:
                raise ValueError("no GPU could be identified")
            return SimpleNamespace(name=gpu_name), SimpleNamespace(source=gpu_source, clock_hz=None)
        return SimpleNamespace(name="Xeon"), SimpleNamespace(
            source="CPU estimate (8 cores)", clock_hz=clock_hz
        )

    return detect


def test_device_missing_from_spec_table_suggests_calibrate():
    frameworks = [FrameworkInfo("jax", "0.5.0", ["tpu:0"])]
    checks = _by_name(check_spec_table(frameworks, _detect()))
    assert checks["spec-tpu"].status == WARN and "--calibrate" in checks["spec-tpu"].fix
    assert 'measure="auto"' in checks["spec-tpu"].fix
    assert checks["spec-cpu"].status == OK


def test_unlisted_nvidia_gpu_warns_and_listed_is_ok():
    frameworks = [FrameworkInfo("torch", "2.5.0", ["cuda:0 (NVIDIA RTX 4090)", "cpu"])]
    check = _by_name(check_spec_table(frameworks, _detect("NVIDIA RTX 4090")))["spec-gpu"]
    assert check.status == WARN and "rough estimate" in check.message
    check = _by_name(check_spec_table(frameworks, _detect("NVIDIA A100-SXM4-80GB")))["spec-gpu"]
    assert check.status == OK
    check = _by_name(check_spec_table(frameworks, _detect(None)))["spec-gpu"]
    assert check.status == WARN


def test_unknown_cpu_clock_warns():
    check = _by_name(check_spec_table([], _detect(clock_hz=None)))["spec-cpu"]
    assert check.status == WARN and "3 GHz" in check.message


# --- power and frequency scaling -----------------------------------------------


def test_linux_governor_and_power_profile():
    checks = _by_name(check_power("Linux", ["powersave", "powersave"], "low-power"))
    assert checks["cpu-governor"].status == WARN and "powersave" in checks["cpu-governor"].message
    assert "cpupower" in checks["cpu-governor"].fix
    assert checks["power-profile"].status == WARN
    assert _by_name(check_power("Linux", ["performance"]))["cpu-governor"].status == OK
    assert _by_name(check_power("Linux", []))["cpu-governor"].status == SKIP


def test_macos_low_power_mode_and_battery():
    pmset = "System-wide power settings:\n lowpowermode         1\n sleep 1\n"
    battery = "Now drawing from 'Battery Power'\n -InternalBattery-0 80%; discharging"
    checks = _by_name(check_power("Darwin", pmset=pmset, battery=battery))
    assert checks["low-power-mode"].status == WARN
    assert checks["power-source"].status == WARN
    checks = _by_name(
        check_power("Darwin", pmset=" lowpowermode 0\n", battery="Now drawing from 'AC Power'")
    )
    assert checks["low-power-mode"].status == OK and "power-source" not in checks


def test_other_systems_skip_power_checks():
    assert [c.status for c in check_power("Windows")] == [SKIP]


# --- output and exit status -----------------------------------------------------


def test_render_and_exit_status():
    checks = [
        Check("a", OK, "fine"),
        Check("b", WARN, "noisy", "plug in"),
        Check("c", FAIL, "broken", "reinstall"),
    ]
    text = render(checks)
    assert "OK    a: fine" in text and "      fix: reinstall" in text
    assert text.endswith("1 failed, 1 warnings")
    assert exit_status(checks) == 1 and exit_status(checks[:2]) == 0


@pytest.mark.parametrize("as_json", [False, True])
def test_cli_exit_status(monkeypatch, capsys, as_json):
    failing = [Check("jax-plugins", FAIL, "both installed", "keep one")]
    monkeypatch.setattr(doctor, "run_checks", lambda: failing)
    args = build_parser().parse_args(["doctor"] + (["--json"] if as_json else []))
    assert args.func(args) == 1
    out = capsys.readouterr().out
    if as_json:
        payload = json.loads(out)
        assert payload["ok"] is False and payload["checks"][0]["fix"] == "keep one"
    else:
        assert "FAIL  jax-plugins: both installed" in out

    monkeypatch.setattr(doctor, "run_checks", lambda: [Check("torch", OK, "fine")])
    assert args.func(args) == 0


def test_run_checks_on_this_machine():
    checks = doctor.run_checks()
    assert checks and all(c.status in (OK, WARN, FAIL, SKIP) for c in checks)
    assert all(c.fix for c in checks if c.status in (WARN, FAIL))
