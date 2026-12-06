"""Text output, flag combinations and error paths of the ``neural-cost`` subcommands."""

from __future__ import annotations

import json
import textwrap

import pytest

from neural_cost.cli import build_parser, main

HW = ["--peak-flops", "1e12", "--memory-bandwidth", "1e11"]


def _exit_code(argv):
    with pytest.raises(SystemExit) as exc:
        main(argv)
    return exc.value.code


def _hf_config(tmp_path, **overrides):
    cfg = {
        "model_type": "llama",
        "hidden_size": 256,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "intermediate_size": 512,
        "torch_dtype": "bfloat16",
        **overrides,
    }
    path = tmp_path / f"{cfg['model_type']}.json"
    path.write_text(json.dumps(cfg), encoding="utf-8")
    return str(path)


MOE_CONFIG = {
    "model_type": "mixtral",
    "num_local_experts": 4,
    "num_experts_per_tok": 2,
    "torch_dtype": "complex64",
}
SSM_CONFIG = {
    "model_type": "mamba",
    "state_size": 16,
    "expand": 2,
    "conv_kernel": 4,
    "torch_dtype": "complex64",
}


class TestLLMText:
    @pytest.mark.parametrize(
        ("argv", "expected"),
        [
            (["moe", *HW], "MoE"),
            (["speculative", *HW], "Speculative"),
            (["paged"], "PagedAttention Gap Analysis"),
            (["continuous", *HW], "Continuous"),
            (["ssm", *HW], "State Space Model Analysis"),
            (["quant", *HW], "Quantiz"),
            (["launch-floor"], "Kernel Launch Floor Analysis"),
            (["checkpointing", *HW], "Checkpointing"),
        ],
    )
    def test_text_report(self, argv, expected, capsys):
        main(["llm", *argv])
        assert expected.lower() in capsys.readouterr().out.lower()

    def test_checkpointing_without_vram(self, capsys):
        args = build_parser().parse_args(["llm", "checkpointing", "--json", *HW])
        args.vram_gb = None
        assert args.func(args) == 0
        assert json.loads(capsys.readouterr().out)


class TestProfileVariants:
    def test_text_with_every_section(self, tmp_path, capsys):
        plot = tmp_path / "roofline.svg"
        argv = ["profile", _hf_config(tmp_path), "-q", "w4a16_awq", "--checkpointing", "full"]
        main([*argv, "--num-kernels", "200", "--plot", str(plot), "--no-bench", *HW])
        out = capsys.readouterr().out
        for text in (
            "Model ID:",
            "Quantization:",
            "Dequant ALU Tax:",
            "Checkpointing:",
            "Recompute FLOPs:",
            "Gradient Memory:",
            "Kernel Launch Floor",
            "Roofline SVG Plot:",
        ):
            assert text in out

    def test_explicit_arch_and_dtype_and_cheap_quantization(self, tmp_path, capsys):
        model = _hf_config(tmp_path)
        main(["profile", model, "--arch", "transformer", "--dtype", "fp32", "-q", "w8a8_fp8", *HW])
        out = capsys.readouterr().out
        assert "dtype: fp32" in out and "Dequant ALU Tax" not in out
        main(["profile", "--dtype", "fp32", "--checkpointing", "none", "--training", *HW])
        out = capsys.readouterr().out
        assert "Checkpointing:" in out and "Recompute FLOPs" not in out

    def test_training_without_checkpointing_and_native_quantization(self, capsys):
        main(["profile", "--training", "-q", "w8a8_fp8", "--json", *HW])
        data = json.loads(capsys.readouterr().out)
        assert data["is_training"] and data["dequant_flops"] == 0

    def test_text_moe_and_paged_attention(self, capsys):
        main(["profile", "--arch", "moe", *HW])
        assert "Active Parameters:" in capsys.readouterr().out
        main(["profile", "--arch", "paged-attention", *HW])
        assert "KV Fragmentation:" in capsys.readouterr().out

    @pytest.mark.parametrize("config", [MOE_CONFIG, SSM_CONFIG])
    def test_hf_moe_and_ssm(self, config, tmp_path, capsys):
        main(["profile", _hf_config(tmp_path, **config), "--json", *HW])
        data = json.loads(capsys.readouterr().out)
        assert data["model_type"] == config["model_type"]
        assert data["dtype"] == "fp16"

    def test_bad_model_and_unknown_architecture(self, tmp_path, capsys):
        assert _exit_code(["profile", str(tmp_path / "missing.json"), *HW]) == 1
        assert "Error loading Hugging Face model" in capsys.readouterr().err
        args = build_parser().parse_args(["profile", *HW])
        args.arch = "rnn"
        assert args.func(args) == 1
        assert "Unknown architecture: rnn" in capsys.readouterr().err

    def test_default_arch_when_omitted(self, capsys):
        args = build_parser().parse_args(["profile", "--json", *HW])
        args.arch = None
        assert args.func(args) == 0
        assert json.loads(capsys.readouterr().out)["architecture"] == "transformer"


class TestAuditVariants:
    def test_every_check_fails_with_recommendations(self, capsys):
        argv = ["audit", "--seq-len", "1", "--max-vram", "1KB", "--max-latency-ms", "1e-9"]
        argv += ["--min-arithmetic-intensity", "1e9", "--max-fragmentation-ratio", "-1"]
        assert _exit_code([*argv, *HW]) == 1
        out = capsys.readouterr().out
        assert "Grouped-Query Attention" in out
        assert "memory-bandwidth bound" in out
        assert "Arithmetic Intensity" in out

    def test_explicit_arch_and_dtype_with_gqa(self, tmp_path, capsys):
        model = _hf_config(tmp_path, num_key_value_heads=1)
        argv = ["audit", "--model", model, "--arch", "transformer", "--dtype", "fp32"]
        assert _exit_code([*argv, "--max-vram", "1KB", *HW]) == 1
        out = capsys.readouterr().out
        assert "(fp32)" in out and "Grouped-Query" not in out
        main(["audit", "--dtype", "int8", "--json", *HW])
        assert json.loads(capsys.readouterr().out)["status"] == "PASS"

    def test_compute_bound_latency_recommendation(self, capsys):
        argv = ["audit", "--arch", "mlp", "--batch-size", "4096", "--max-latency-ms", "1e-9"]
        assert _exit_code([*argv, "--peak-flops", "1e3", "--memory-bandwidth", "1e15"]) == 1
        assert "compute-bound" in capsys.readouterr().out

    def test_passing_checks_and_no_checks(self, capsys):
        argv = ["audit", "--arch", "paged-attention", "--min-arithmetic-intensity", "0"]
        main([*argv, "--max-fragmentation-ratio", "1", "--json", *HW])
        report = json.loads(capsys.readouterr().out)
        assert report["status"] == "PASS" and len(report["checks"]) == 2
        main(["audit", "--arch", "convnet", *HW])
        assert "No assertions specified" in capsys.readouterr().out

    @pytest.mark.parametrize("config", [MOE_CONFIG, SSM_CONFIG])
    def test_hf_moe_and_ssm(self, config, tmp_path, capsys):
        main(["audit", "--model", _hf_config(tmp_path, **config), "--json", *HW])
        assert json.loads(capsys.readouterr().out)["status"] == "PASS"

    def test_bad_model_unknown_and_default_architecture(self, tmp_path, capsys):
        assert _exit_code(["audit", "--model", str(tmp_path / "missing.json"), *HW]) == 1
        assert "Error loading Hugging Face model" in capsys.readouterr().err
        args = build_parser().parse_args(["audit", *HW])
        args.arch = "rnn"
        assert args.func(args) == 1
        args = build_parser().parse_args(["audit", "--json", *HW])
        args.arch = None
        assert args.func(args) == 0
        assert json.loads(capsys.readouterr().out)["workload"] == "transformer"


class TestHardwareCommand:
    @pytest.fixture
    def calibration(self, monkeypatch):
        pytest.importorskip("jax")
        from neural_cost.adapters import JaxAdapter
        from neural_cost.attribution import HardwareCalibration

        cal = HardwareCalibration(1e11, 1e10, dispatch_seconds=1e-6, source="fake sweep")
        monkeypatch.setattr(JaxAdapter, "calibrate", lambda self, **kwargs: cal)
        return cal

    def test_calibrated_text_and_json(self, calibration, capsys):
        main(["hardware", "--calibrate", "jax", "--quick", "--no-bench"])
        out = capsys.readouterr().out
        assert "Calibration:        fake sweep" in out
        assert "Dispatch / call:    1.0 µs" in out
        main(["hardware", "--calibrate", "jax", "--no-bench", "--json"])
        assert json.loads(capsys.readouterr().out)["calibration"]["source"] == "fake sweep"

    def test_calibration_stands_in_for_an_unknown_device(self, calibration, capsys):
        main(["hardware", "--calibrate", "jax", "--device", "tpu", "--no-bench", "--json"])
        data = json.loads(capsys.readouterr().out)
        assert data["device_name"] == "tpu (measured)"
        assert data["detection_source"] == "on-device calibration"

    def test_unknown_device_without_calibration(self, capsys):
        assert _exit_code(["hardware", "--device", "tpu", "--no-bench"]) == 1
        assert "TPU" in capsys.readouterr().err

    def test_stream_bandwidth_line(self, monkeypatch, capsys):
        from neural_cost.cli import hardware_cmd
        from neural_cost.hardware import HardwareSpec
        from neural_cost.hardware_detect import DetectionResult

        hw = HardwareSpec("Fake", 1e12, 1e11)
        detection = DetectionResult(None, 1, None, 12.5, 1e12, 1e11, "test")
        monkeypatch.setattr(hardware_cmd, "detect_hardware", lambda **_: (hw, detection))
        main(["hardware"])
        assert "STREAM Triad Live:  12.50 GB/s" in capsys.readouterr().out


def test_distributed_unknown_fabrics_and_explicit_dp(capsys):
    main(["distributed", "--intra-node", "carrier-pigeon", "--inter-node", "smoke-signals"])
    out = capsys.readouterr().out
    assert "Intra-Node Fabric" not in out and "Inter-Node Fabric" not in out
    main(["distributed", "--dp", "2", "--json"])
    assert json.loads(capsys.readouterr().out)


PIPELINE = """
from neural_cost import Pipeline, Stage

def build():
    return Pipeline({"a": Stage(lambda: None)})

not_a_pipeline = 42
"""


class TestPipelineCommand:
    @pytest.fixture
    def script(self, tmp_path):
        path = tmp_path / "pipe.py"
        path.write_text(textwrap.dedent(PIPELINE))
        return path

    def test_text_report(self, script, capsys):
        main(["pipeline", f"{script}:build", "--warmup", "0", "--repeats", "1"])
        assert "a" in capsys.readouterr().out

    def test_not_a_pipeline(self, script, capsys):
        assert _exit_code(["pipeline", f"{script}:not_a_pipeline"]) == 1
        assert "is not a Pipeline" in capsys.readouterr().err

    def test_roofline_needs_framework(self, script, capsys):
        assert _exit_code(["pipeline", f"{script}:build", "--roofline"]) == 1
        assert "--roofline needs --framework" in capsys.readouterr().err

    @pytest.mark.parametrize("framework", ["jax", "torch"])
    def test_roofline_hardware(self, framework, script, monkeypatch, capsys):
        pytest.importorskip(framework)
        from neural_cost.hardware import HardwareSpec
        from neural_cost.hardware_detect import DetectionResult

        hw = HardwareSpec("Fake", 1e12, 1e11)
        monkeypatch.setattr(
            "neural_cost.hardware_detect.detect_hardware",
            lambda **_: (hw, DetectionResult(None, 1, None, None, 1e12, 1e11, "test")),
        )
        if framework == "jax":
            from neural_cost.adapters import JaxAdapter

            monkeypatch.setattr(JaxAdapter, "hardware", lambda self, **_: (hw, None))
        argv = ["pipeline", f"{script}:build", "--framework", framework, "--roofline"]
        main([*argv, "--warmup", "0", "--repeats", "1", "--json"])
        assert json.loads(capsys.readouterr().out)["stages"][0]["name"] == "a"


class TestRootErrors:
    def test_keyboard_interrupt(self, monkeypatch, capsys):
        def interrupt(args):
            raise KeyboardInterrupt

        parser = build_parser()
        monkeypatch.setattr("neural_cost.cli.root.build_parser", lambda: parser)
        parser.set_defaults(func=interrupt)
        assert _exit_code([]) == 130
        assert "Interrupted by user" in capsys.readouterr().err


class TestSkillCommand:
    def test_print_and_install(self, tmp_path, capsys):
        main(["skill"])
        assert capsys.readouterr().out.startswith("---")
        main(["skill", "--install", str(tmp_path)])
        assert (tmp_path / "neural-cost" / "SKILL.md").is_file()
        assert "Installed" in capsys.readouterr().out


class TestLoadTarget:
    def test_errors(self, tmp_path):
        from neural_cost.cli.helpers import load_target

        with pytest.raises(ValueError, match="expected"):
            load_target("no_colon")
        with pytest.raises(FileNotFoundError, match="no such script"):
            load_target(f"{tmp_path / 'missing.py'}:f")
        directory = tmp_path / "pkg"
        directory.mkdir()
        with pytest.raises(FileNotFoundError):
            load_target(f"{directory}:f")
        broken = tmp_path / "broken.py"
        broken.write_text("raise RuntimeError('boom')\n")
        with pytest.raises(RuntimeError, match="boom"):
            load_target(f"{broken}:f")
        with pytest.raises(AttributeError, match="has no attribute 'nope'"):
            load_target("json:nope")
        assert load_target("json:dumps") is json.dumps

    def test_unloadable_spec(self, tmp_path, monkeypatch):
        import importlib.util

        from neural_cost.cli.helpers import load_target

        script = tmp_path / "ok.py"
        script.write_text("x = 1\n")
        monkeypatch.setattr(importlib.util, "spec_from_file_location", lambda *a, **k: None)
        with pytest.raises(ImportError, match="cannot import"):
            load_target(f"{script}:x")
