"""Each regime-specific finding of the LLM and distributed gap analyses."""

from __future__ import annotations

import dataclasses

import pytest

from neural_cost import Measurement
from neural_cost.analysis import (
    analyze_continuous_batch_iteration,
    analyze_distributed_gap,
    analyze_memory_gap,
    analyze_moe_gap,
    analyze_paged_attention_gap,
    analyze_speculative_decoding,
    analyze_ssm_gap,
    render_layer_table,
)
from neural_cost.estimate import (
    CostEstimate,
    estimate_continuous_batch_iteration,
    estimate_moe,
    estimate_paged_attention,
    estimate_parallelism,
    estimate_ssm,
)
from neural_cost.hardware import ClusterTopology, HardwareSpec, InterconnectSpec
from neural_cost.memory import MemoryEstimate

FAST_COMPUTE = HardwareSpec("fast-compute", peak_flops=1e20, memory_bandwidth=1e9)
FAST_MEMORY = HardwareSpec("fast-memory", peak_flops=1e3, memory_bandwidth=1e20)


def joined(analysis):
    return " ".join(analysis.findings)


def test_empty_layer_table():
    assert render_layer_table([]) == []


def test_memory_gap_without_static_storage():
    estimate = MemoryEstimate(0, 0, 0, 0)
    measurement = Measurement(1e-3, (1e-3,), peak_memory_bytes=1024)
    assert "No tensor storage" in " ".join(analyze_memory_gap(estimate, measurement).findings)


def test_speculative_decoding_validation_and_regression():
    cost = CostEstimate(10**6, 10**6, 10**6, 1)
    with pytest.raises(ValueError, match="gamma"):
        analyze_speculative_decoding(cost, cost, cost, FAST_MEMORY, gamma=0)
    huge = CostEstimate(10**12, 10**12, 10**12, 1)
    analysis = analyze_speculative_decoding(huge, huge, cost, FAST_MEMORY, gamma=2)
    assert "regresses latency" in joined(analysis)


class TestMoE:
    def test_decode_loads_most_experts(self):
        cost = estimate_moe(64, 1, 64, 128, num_experts=8, top_k=2, is_decode=True)
        assert "dispersion" in joined(analyze_moe_gap(cost, FAST_COMPUTE))

    def test_decode_compute_bound_and_prefill_memory_bound(self):
        decode = estimate_moe(1, 1, 64, 128, is_decode=True)
        analysis = analyze_moe_gap(decode, FAST_MEMORY, observed_seconds=0.0)
        assert analysis.efficiency is None and "observed" in analysis.render()
        assert "roofline efficiency" not in analysis.render()
        prefill = estimate_moe(1, 16, 64, 128)
        assert "Prefill phase remains memory-bound" in joined(
            analyze_moe_gap(prefill, FAST_COMPUTE)
        )


def test_paged_attention_fragmentation_finding():
    cost = estimate_paged_attention(2, 5, embed_dim=64, num_heads=4, block_size=64)
    analysis = analyze_paged_attention_gap(cost, 5, 2, 64, 4)
    assert "Internal fragmentation" in joined(analysis)


def test_continuous_batch_memory_bound_with_prefill():
    iteration = estimate_continuous_batch_iteration(
        decode_context_lens=(128,) * 4, prefill_chunk_lens=(8,), embed_dim=256, num_heads=4
    )
    analysis = analyze_continuous_batch_iteration(iteration, FAST_COMPUTE)
    assert "Increase prefill chunk budget" in joined(analysis)


class TestSSM:
    def test_decode_compute_bound_and_short_context(self):
        cost = estimate_ssm(64, 1, 64, is_decode=True)
        analysis = analyze_ssm_gap(cost, FAST_MEMORY, equivalent_transformer_bound_seconds=1.0)
        assert analysis.speedup_vs_transformer is not None
        assert "compute roofline thanks to batching" in joined(analysis)

    def test_prefill_memory_bound(self):
        analysis = analyze_ssm_gap(estimate_ssm(1, 64, 64), FAST_COMPUTE)
        assert "Prefill is memory-bound" in joined(analysis)

    def test_render_without_transformer_kv(self):
        cost = dataclasses.replace(estimate_ssm(1, 64, 64), equivalent_transformer_kv_bytes=0)
        assert "KV" not in analyze_ssm_gap(cost, FAST_COMPUTE).render()


PARALLELISM_ARGS = {"total_parameters": 10**9, "batch_size": 8, "seq_len": 128} | {
    "embed_dim": 1024,
    "num_layers": 8,
}


class TestDistributed:
    slow = InterconnectSpec("slow", bandwidth=1e3)

    def test_overlap_validation(self):
        topology = ClusterTopology(FAST_COMPUTE, devices_per_node=1)
        with pytest.raises(ValueError, match="overlap_efficiency"):
            analyze_distributed_gap(estimate_parallelism(**PARALLELISM_ARGS), topology, 1.5)

    def test_pipeline_bubble(self):
        device = HardwareSpec("d", 1e12, 1e12)
        cost = estimate_parallelism(**PARALLELISM_ARGS, pp_degree=4, num_microbatches=1)
        analysis = analyze_distributed_gap(cost, ClusterTopology(device, devices_per_node=4))
        assert analysis.bottleneck == "pipeline_bubble"

    def test_inter_node_fabric(self):
        cost = estimate_parallelism(**PARALLELISM_ARGS, tp_degree=16, devices_per_node=8)
        topology = ClusterTopology(FAST_COMPUTE, num_nodes=2, inter_node=self.slow)
        analysis = analyze_distributed_gap(cost, topology)
        assert analysis.bottleneck == "network_inter_node"
        assert "(slow)" in joined(analysis)
        default = analyze_distributed_gap(cost, ClusterTopology(FAST_COMPUTE, num_nodes=2))
        assert "InfiniBand" in joined(default)

    def test_intra_node_fabric(self):
        cost = estimate_parallelism(**PARALLELISM_ARGS, tp_degree=8)
        analysis = analyze_distributed_gap(
            cost, ClusterTopology(FAST_COMPUTE, intra_node=self.slow)
        )
        assert analysis.bottleneck == "nvlink_intra_node"
        default = analyze_distributed_gap(cost, ClusterTopology(FAST_COMPUTE))
        assert "NVLink" in joined(default)


def test_memory_gap_near_static_bound():
    estimate = MemoryEstimate(1000, 1000, 500, 1000)
    measurement = Measurement(
        1e-3, (1e-3,), peak_memory_bytes=estimate.inference_conservative_bytes
    )
    analysis = analyze_memory_gap(estimate, measurement)
    assert "near the conservative static" in joined(analysis)
