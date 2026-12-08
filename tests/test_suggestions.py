"""Each suggestion rule, on a workload that triggers it and one that doesn't."""

from __future__ import annotations

import dataclasses
import json
import math

import pytest

import neural_cost as nc
from neural_cost import HardwareSpec, Measurement, Operation, Suggestion, suggest

GPU = HardwareSpec("gpu", peak_flops=100e12, memory_bandwidth=1e12)


def analyze(ops, seconds, hardware=GPU, input_shapes=()):
    gap = nc.analyze_gap(
        nc.estimate_operations(ops), Measurement(seconds, (seconds,) * 5), hardware, operations=ops
    )
    return dataclasses.replace(gap, input_shapes=input_shapes)


def rules(gap):
    return [s.rule for s in gap.suggestions]


def by_rule(gap, rule):
    (suggestion,) = [s for s in gap.suggestions if s.rule == rule]
    return suggestion


def mlp(batch, dtype_bytes=4, width=1024, blocks=2):
    ops = []
    for i in range(blocks):
        ops += [
            Operation(
                f"block_{i}/fc1",
                "linear",
                ((batch, width), (width, 4 * width)),
                (batch, 4 * width),
                dtype_bytes,
            ),
            Operation(
                f"block_{i}/fc2",
                "linear",
                ((batch, 4 * width), (4 * width, width)),
                (batch, width),
                dtype_bytes,
            ),
        ]
    return ops


def norm_chain(n=4, size=1 << 20):
    """A matmul followed by norms and elementwise ops: fusion keeps big intermediates on chip."""
    shape = (size // 256, 256)
    ops = [Operation("proj", "matmul", (shape, (256, 256)), shape, 2)]
    ops += [Operation(f"ln_{i}", "layernorm", (shape,), shape, 2) for i in range(n)]
    return ops


class TestFusion:
    def test_triggers_on_chain_with_intermediates(self):
        ops = norm_chain()
        gap = analyze(ops, 3e-5)
        fusion = by_rule(gap, "fusion")
        assert fusion.operations == ("proj", "ln_0", "ln_1", "ln_2", "ln_3")
        assert "`proj` and the 4 operations after it" in fusion.message
        assert fusion.estimated_seconds < fusion.baseline_seconds == gap.lower_bound_seconds
        # The chain's estimate matches the analysis's fused bound (it is the only chain).
        assert fusion.estimated_seconds == pytest.approx(gap.fused_lower_bound_seconds)

    def test_silent_when_the_bound_already_assumes_fusion(self):
        ops = norm_chain()
        fused = nc.estimate_fused_operations(ops)
        gap = nc.analyze_gap(fused, Measurement(3e-5, (3e-5,)), GPU, operations=ops)
        assert "fusion" not in rules(gap)

    def test_silent_without_fusible_chains(self):
        assert "fusion" not in rules(analyze(mlp(256), 0.01))


class TestDispatch:
    def small_ops(self, n=200):
        return [Operation(f"op{i}", "elementwise", ((64,),), (64,)) for i in range(n)]

    def test_triggers_when_launches_explain_the_time(self):
        gap = analyze(self.small_ops(), 2e-3, input_shapes=((1, 64),))
        dispatch = by_rule(gap, "dispatch")
        assert gap.suggestions[0] == dispatch  # far more time than any bound saving
        assert "At batch size 1" in dispatch.message and "200 kernels" in dispatch.message
        assert dispatch.baseline_seconds == gap.observed_seconds
        assert dispatch.estimated_seconds == pytest.approx(2e-3 - 199 * 5e-6)

    def test_counts_repeated_kernels_and_custom_launch_cost(self):
        ops = [Operation("scan", "elementwise", ((64,),), (64,), attrs={"repeat": 100})]
        gap = analyze(ops, 1e-3)
        (dispatch,) = suggest(gap, launch_seconds=4e-6)
        assert "100 kernels × 4 µs" in dispatch.message
        assert "At batch size" not in dispatch.message

    def test_silent_when_launches_exceed_the_measured_time(self):
        # 200 × 5 µs = 1 ms > 0.1 ms measured: the step can't be paying a launch per op.
        assert "dispatch" not in rules(analyze(self.small_ops(), 1e-4))

    def test_silent_when_launches_are_a_small_share(self):
        assert "dispatch" not in rules(analyze(self.small_ops(10), 1e-2))


class TestPrecision:
    def test_triggers_on_memory_bound_fp32(self):
        gap = analyze(mlp(1), 1e-4)
        precision = by_rule(gap, "precision")
        assert "fp32" in precision.message and "of weights" in precision.message
        # All traffic is fp32: the memory bound halves (it stays above compute).
        assert precision.estimated_seconds == pytest.approx(gap.bandwidth_bound_seconds / 2)

    def test_silent_for_bf16(self):
        assert "precision" not in rules(analyze(mlp(1, dtype_bytes=2), 1e-4))

    def test_silent_when_compute_bound(self):
        gap = analyze(mlp(4096), 1.0)
        assert gap.bottleneck == "compute"
        assert "precision" not in rules(gap)


class TestBatch:
    def test_triggers_when_weights_dominate(self):
        gap = analyze(mlp(8), 1e-4, input_shapes=((8, 1024),))
        batch = by_rule(gap, "batch")
        assert "the ridge is 100.0" in batch.message
        # Intensity of k×batch: k·F / (W + k·A) reaches the ridge.
        flops = sum(layer.flops for layer in gap.layer_analyses)
        total = sum(layer.total_bytes for layer in gap.layer_analyses)
        weights = 2 * 2 * 1024 * 4096 * 4
        factor = 100 * weights / (flops - 100 * (total - weights))
        assert f"a batch of about {math.ceil(factor * 8)} (now 8)" in batch.message
        assert batch.estimated_seconds == pytest.approx(flops / GPU.peak_flops)

    def test_without_input_shapes_states_a_factor(self):
        assert "× larger" in by_rule(analyze(mlp(8), 1e-4), "batch").message

    def test_silent_without_weights(self):
        assert "batch" not in rules(analyze(norm_chain(), 3e-5))

    def test_silent_when_already_compute_bound(self):
        assert "batch" not in rules(analyze(mlp(4096), 1.0))

    def test_silent_when_the_factor_is_unreasonable(self):
        slow_memory = HardwareSpec("slow", peak_flops=100e12, memory_bandwidth=1e9)
        assert "batch" not in rules(analyze(mlp(1), 1.0, hardware=slow_memory))


class TestReport:
    def test_ranked_by_seconds_saved(self):
        gap = analyze(mlp(8), 1e-4, input_shapes=((8, 1024),))
        saved = [s.saved_seconds for s in gap.suggestions]
        assert len(saved) >= 2 and saved == sorted(saved, reverse=True)

    def test_render_and_html(self):
        gap = analyze(mlp(1), 1e-4)
        text = gap.render()
        assert "suggestions (hypotheses, ranked by estimated time saved):" in text
        assert "1. [precision" in text or "1. [batch" in text
        assert "<b>Suggestions</b>" in gap._repr_html_()

    def test_omitted_without_operations(self):
        ops = mlp(1)
        gap = nc.analyze_gap(nc.estimate_operations(ops), Measurement(1e-4, (1e-4,)), GPU)
        assert gap.suggestions == ()
        assert "suggestions" not in gap.render()
        assert "Suggestions" not in gap._repr_html_()

    def test_saved_report_recomputes_suggestions(self, tmp_path):
        gap = analyze(mlp(8), 1e-4, input_shapes=((8, 1024),))
        data = json.loads(json.dumps(gap.to_dict()))
        assert [s["rule"] for s in data["suggestions"]] == rules(gap)
        assert data["suggestions"][0]["saved_seconds"] > 0
        loaded = nc.GapAnalysis.load(gap.save(tmp_path / "r.json"))
        assert loaded.suggestions == gap.suggestions

    def test_suggestion_ratios(self):
        s = Suggestion("x", "m", 2.0, 0.5)
        assert (s.saving, s.saved_seconds, s.speedup) == (0.75, 1.5, 4.0)
        zero = Suggestion("x", "m", 0.0, 0.0)
        assert zero.saving == 0.0 and zero.speedup == math.inf

    def test_needs_hardware(self):
        gap = dataclasses.replace(analyze(mlp(1), 1e-4), hardware=None)
        assert gap.suggestions == ()


def test_byte_and_time_units():
    from neural_cost.suggestions import _mb, _ms, _names

    assert [_mb(512), _mb(2e3), _mb(3e6), _mb(4e9)] == ["512 B", "2.00 KB", "3.00 MB", "4.00 GB"]
    assert [_ms(2e-3), _ms(3e-6), _ms(4e-9)] == ["2.000 ms", "3.00 µs", "4.0 ns"]
    assert _names(["a", "b"]) == "`a`, `b`"
    assert _names(["a", "b", "c", "d", "e"]) == "`a`, `b`, `c`, 2 more"
