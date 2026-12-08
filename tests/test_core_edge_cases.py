"""Validation errors and rarely taken branches across the core library modules."""

from __future__ import annotations

import sys

import pytest

from neural_cost import Measurement, Operation, benchmark, estimate_memory
from neural_cost.hardware import CacheSpec, ClusterTopology, HardwareSpec

HW = HardwareSpec("test", peak_flops=1e12, memory_bandwidth=1e11)


def test_operation_and_memory_validation():
    with pytest.raises(ValueError, match="non-positive dimension; use concrete sizes"):
        Operation("x", "elementwise", ((4, 0),), (4, 0))
    bad_bytes = Operation("x", "elementwise", ((4,),), (4,), attrs={"parameter_bytes": -1})
    with pytest.raises(ValueError, match="parameter_bytes"):
        estimate_memory([bad_bytes])
    bad_id = Operation(
        "x", "elementwise", ((4,),), (4,), attrs={"parameter_bytes": 8, "parameter_id": 1.5}
    )
    with pytest.raises(ValueError, match="parameter_id"):
        estimate_memory([bad_id])


def test_measurement_and_benchmark_validation():
    with pytest.raises(ValueError, match="sync_overhead_seconds"):
        Measurement(1.0, (1.0,), sync_overhead_seconds=-1.0)
    with pytest.raises(ValueError, match="min_sample_seconds"):
        benchmark(lambda: None, min_sample_seconds=-1.0)


def test_hardware_spec_accepts_cache_list_and_topology_without_capacity():
    spec = HardwareSpec("c", 1e12, 1e11, caches=[CacheSpec("L2", 1e12, 1024)])
    assert isinstance(spec.caches, tuple)
    assert ClusterTopology(HW, devices_per_node=2).total_memory_capacity is None


class TestCheckpointing:
    def test_enum_strategy_and_none(self):
        from neural_cost.checkpointing import (
            CheckpointingStrategy,
            estimate_activation_checkpointing,
        )

        args = {"batch_size": 1, "seq_len": 16, "embed_dim": 64, "num_layers": 2, "num_heads": 4}
        for strategy in CheckpointingStrategy:
            estimate = estimate_activation_checkpointing(**args, strategy=strategy)
            assert estimate.strategy is strategy

    def test_analysis_with_parameter_count_and_no_capacity(self):
        from neural_cost.checkpointing import (
            analyze_activation_checkpointing,
            estimate_activation_checkpointing,
        )

        estimate = estimate_activation_checkpointing(1, 16, 64, 2, 4, strategy="full")
        analysis = analyze_activation_checkpointing(estimate, HW, parameter_count=1000)
        assert analysis.static_model_bytes > 0
        assert "GB capacity" not in analysis.render()


class TestPipelineReport:
    def _report(self, **kwargs):
        from neural_cost.pipeline import PipelineReport, StageResult

        stage = StageResult("s", 2, Measurement(1e-3, (1e-3,)), 1.0, **kwargs)
        return PipelineReport((stage,), Measurement(3e-3, (3e-3,), device="cpu:0"))

    def test_reference_seconds(self):
        from neural_cost.pipeline import PipelineReport

        report = self._report()
        assert report.reference_seconds == 3e-3
        assert PipelineReport(report.stages).reference_seconds == pytest.approx(2e-3)
        no_device = PipelineReport(report.stages, Measurement(3e-3, (3e-3,)))
        assert "measured total 3.000 ms)" in no_device.render()

    def test_render_note_and_coverage(self):
        from neural_cost.analysis import analyze_gap
        from neural_cost.coverage import Coverage
        from neural_cost.estimate import CostEstimate

        assert "skipped: no trace" in self._report(note="skipped: no trace").render()
        gap = analyze_gap(
            CostEstimate(10**6, 10**6, 10**6, 1),
            Measurement(1e-3, (1e-3,)),
            HW,
            coverage=Coverage.from_counts(3, 0, ["custom_call"]),
        )
        text = self._report(gap=gap).render()
        assert "75% coverage" in text and "on cpu:0" in text

    def test_stage_requires_callable(self):
        from neural_cost.pipeline import Stage

        with pytest.raises(TypeError, match="callable"):
            Stage(42)


class TestRooflinePlot:
    def test_extreme_points(self):
        from neural_cost.plot import RooflinePoint, generate_roofline_svg

        points = [
            RooflinePoint(arithmetic_intensity=0.0, flops=0.0, label="idle", bottleneck="memory"),
            RooflinePoint(arithmetic_intensity=0.001, flops=10.0, label="tiny"),
            RooflinePoint(arithmetic_intensity=1e4, flops=6.6e12, label="top"),
        ]
        svg = generate_roofline_svg(HW, points)
        assert svg.startswith("<svg") and ">101<" in svg


class TestQuantization:
    def test_aliases(self):
        from neural_cost.quantization import get_precision_format, get_quantization_preset

        assert get_precision_format("bfloat16") == get_precision_format("bf16")
        assert get_quantization_preset("awq").name == get_quantization_preset("w4a16_awq").name
        assert get_quantization_preset("int8").name == get_quantization_preset("w8a8_int8").name

    def test_large_batch_has_small_dequant_tax(self):
        from neural_cost.quantization import analyze_quantization_gap, estimate_quantized_linear

        cost = estimate_quantized_linear(4096, 256, 256, "w4a16_awq")
        findings = " ".join(analyze_quantization_gap(cost, HW).findings)
        assert "Dequantization unpacking tax" not in findings


class TestXSpace:
    def test_device_plane_without_kernel_lines(self):
        from neural_cost.xspace import device_time

        assert device_time([("/device:GPU:0", "XLA Modules", 0.0, 10.0)]) is None

    def test_no_protobuf_module(self, monkeypatch):
        from neural_cost import xspace

        for name in (
            "tensorflow.tsl.profiler.protobuf.xplane_pb2",
            "tsl.profiler.protobuf.xplane_pb2",
        ):
            monkeypatch.setitem(sys.modules, name, None)
        assert xspace._xplane_proto() is None


def test_sdpa_attrs_for_unbatched_and_flat_queries():
    from neural_cost.adapters._torch_shapes import _sdpa_attrs

    three_d = _sdpa_attrs((2, 5, 8), (2, 7, 8), is_causal=False)
    assert three_d["num_heads"] == 1 and three_d["kv_len"] == 7
    flat = _sdpa_attrs((8,), (8,), is_causal=False)
    assert flat["num_heads"] == 1 and flat["kv_len"] == 1
