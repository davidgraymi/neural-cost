"""Tests for ``neural-cost benchmark`` and the PyTorch LLM micro-benchmarks it runs."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from neural_cost.cli import main
from neural_cost.hardware import HardwareSpec

torch = pytest.importorskip("torch")

HW = ["--peak-flops", "1e12", "--memory-bandwidth", "1e11"]
FAST = ["--warmup", "1", "--repeats", "2"]


def _fake_detect(**_):
    return HardwareSpec("Fake", peak_flops=1e12, memory_bandwidth=1e11), SimpleNamespace(
        measured_bandwidth_gb_s=42.0
    )


class TestLLMBenchmarks:
    """Run each PyTorch micro-benchmark at a tiny size."""

    def test_prefill(self):
        from neural_cost.benchmarks.llm import benchmark_prefill

        m = benchmark_prefill(
            prompt_len=8, embed_dim=16, num_heads=2, num_layers=2, warmup=1, repeats=1
        )
        assert m.prompt_len == 8
        assert m.ttft_ms >= 0

    @pytest.mark.parametrize("hardware", [None, HardwareSpec("X", 1e12, 1e11)])
    def test_decode(self, hardware, monkeypatch):
        from neural_cost.benchmarks import llm

        monkeypatch.setattr(llm, "detect_hardware", _fake_detect)
        m = llm.benchmark_decode(
            prompt_len=8,
            gen_tokens=2,
            embed_dim=16,
            num_heads=2,
            num_layers=2,
            warmup=1,
            repeats=1,
            hardware=hardware,
        )
        assert m.gen_tokens == 2

    def test_moe_detects_hardware(self, monkeypatch):
        from neural_cost.benchmarks import llm

        monkeypatch.setattr(llm, "detect_hardware", _fake_detect)
        m = llm.benchmark_moe_decode(
            embed_dim=16, expert_hidden_dim=32, num_experts=4, top_k=2, warmup=1, repeats=1
        )
        assert m.batch_size == 1

    def test_paged_attention_gqa_detects_hardware(self, monkeypatch):
        from neural_cost.benchmarks import llm

        monkeypatch.setattr(llm, "detect_hardware", _fake_detect)
        m = llm.benchmark_paged_attention(
            context_len=20,
            embed_dim=16,
            num_heads=4,
            num_kv_heads=2,
            block_size=8,
            num_layers=1,
            warmup=1,
            repeats=1,
        )
        assert m.allocated_kv_bytes >= m.compulsory_kv_bytes


class TestBenchmarkCommand:
    """Drive every ``--arch`` in text and JSON mode."""

    def test_stream(self, monkeypatch, capsys):
        from neural_cost.cli import benchmark_cmd

        monkeypatch.setattr(benchmark_cmd, "detect_hardware", _fake_detect)
        main(["benchmark", "--arch", "stream", *HW])
        assert "42.00 GB/s" in capsys.readouterr().out
        main(["benchmark", "--arch", "stream", "--json", *HW])
        assert json.loads(capsys.readouterr().out)["device"] == "Custom_Hardware"

    @pytest.mark.parametrize(
        ("arch", "extra", "heading", "key"),
        [
            (
                "moe",
                ["-d", "16", "--expert-hidden-dim", "32", "--num-experts", "4"],
                "MoE Empirical",
                "latency_ms",
            ),
            ("speculative", ["--gamma", "2", "-s", "16"], "Speculative", "speedup"),
            (
                "paged-attention",
                ["-d", "16", "--num-heads", "2", "-s", "20", "--block-size", "8"],
                "PagedAttention",
                "fragmentation_ratio",
            ),
        ],
    )
    def test_llm_arches(self, arch, extra, heading, key, capsys):
        args = ["benchmark", "--arch", arch, "-b", "1", *extra, *FAST, *HW]
        main(args)
        assert heading in capsys.readouterr().out
        main([*args, "--json"])
        assert key in json.loads(capsys.readouterr().out)

    @pytest.mark.parametrize("framework", ["auto", "torch", "jax", "tensorflow"])
    def test_linear(self, framework, capsys):
        from neural_cost.adapters import available_adapters

        if framework != "auto" and framework not in available_adapters():
            pytest.skip(f"{framework} not installed")
        args = ["benchmark", "--framework", framework, "-b", "2", "-k", "8", "-n", "8"]
        main([*args, *FAST, *HW, "--json"])
        result = json.loads(capsys.readouterr().out)
        assert result["workload"] == "linear"
        assert result["repeats"] == 2

    def test_linear_text_with_min_sample(self, capsys):
        main(
            ["benchmark", "--framework", "torch", "-b", "2", "-k", "8", "-n", "8"]
            + ["--min-sample-ms", "1", *FAST, *HW]
        )
        out = capsys.readouterr().out
        assert "calls per sample" in out
        assert "Roofline Efficiency" in out

    def test_linear_prints_warnings(self, monkeypatch, capsys):
        from neural_cost.profiler import Measurement

        monkeypatch.setattr(Measurement, "noise_warning", lambda self: "noisy")
        monkeypatch.setattr(Measurement, "relative_spread", property(lambda self: None))
        main(["benchmark", "--framework", "torch", "-b", "2", "-k", "8", "-n", "8", *FAST, *HW])
        out = capsys.readouterr().out
        assert "Warning:            noisy" in out
        assert "IQR" not in out

    def test_no_framework(self, monkeypatch, capsys):
        from neural_cost.cli import benchmark_cmd

        monkeypatch.setattr(benchmark_cmd, "available_adapters", list)
        with pytest.raises(SystemExit) as exc:
            main(["benchmark", *HW])
        assert exc.value.code == 1
        assert "No deep learning framework" in capsys.readouterr().err

    def test_framework_not_installed(self, monkeypatch, capsys):
        from neural_cost.cli import benchmark_cmd

        monkeypatch.setattr(benchmark_cmd, "available_adapters", lambda: ["jax"])
        with pytest.raises(SystemExit):
            main(["benchmark", "--framework", "torch", *HW])
        assert "'torch' is not installed" in capsys.readouterr().err
