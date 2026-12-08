"""Input validation and rarely used branches of the analytical estimators."""

from __future__ import annotations

import pytest

from neural_cost import Operation, estimate_operation
from neural_cost.estimate import (
    CostEstimate,
    estimate_fused_operations,
    estimate_moe,
    estimate_paged_attention,
    estimate_parallelism,
)
from neural_cost.estimate.core import (
    attention_visible_pairs,
    estimate_conv,
    estimate_conv2d,
)
from neural_cost.estimate.decoding import (
    _acceptance_profile,
    _expected_speculative_tokens,
    _uniform_equivalent_alpha,
    acceptance_profile_from_lengths,
    estimate_speculative_decoding,
)


def op(kind, inputs, output, **attrs):
    return Operation("op", kind, inputs, output, attrs=attrs)


def test_cost_estimate_addition():
    total = CostEstimate(1, 2, 3, 1) + CostEstimate(10, 20, 30, 2)
    assert total == CostEstimate(11, 22, 33, 3)


@pytest.mark.parametrize(
    ("call", "message"),
    [
        (lambda: estimate_conv(op("conv", ((1, 3, 8, 8),), (1, 4, 6, 6))), "input and kernel"),
        (
            lambda: estimate_conv2d(op("conv", ((1, 3, 8, 8),), (1, 4, 6, 6))),
            "input and kernel",
        ),
        (lambda: estimate_conv2d((1, 3, 8, 8)), "explicit shapes"),
        (lambda: estimate_conv2d((1, 3, 8), (4, 3, 3), (1, 4, 6)), "NCHW"),
        (lambda: estimate_conv2d((1, 3, 8, 8), (4, 3, 3, 3), (1, 4, 6, 6), groups=0), "positive"),
        (lambda: attention_visible_pairs(-1, 4), "non-negative"),
        (lambda: estimate_operation(op("matmul", ((2, 4),), (2, 4))), "input and weight"),
        (lambda: estimate_operation(op("linear", ((4,), (4, 4)), (4,))), r"\[\.\.\., M, K\]"),
        (
            lambda: estimate_operation(op("moe", ((2, 8),), (2, 8), num_experts=2, top_k=3)),
            "invalid experts",
        ),
        (
            lambda: estimate_operation(op("paged_attention", ((1, 8),), (1, 8), block_size=0)),
            "must be positive",
        ),
        (
            lambda: estimate_operation(op("elementwise", ((4,),), (4,), repeat=0)),
            "repeat",
        ),
        (lambda: estimate_fused_operations([op("gather", (), (4,))]), "operand shape"),
    ],
)
def test_core_validation(call, message):
    with pytest.raises(ValueError, match=message):
        call()


def test_unknown_kind_is_rejected_even_if_validation_was_bypassed():
    operation = op("elementwise", ((4,),), (4,))
    object.__setattr__(operation, "kind", "teleport")
    with pytest.raises(ValueError, match="unsupported operation kind"):
        estimate_operation(operation)


def test_rare_operation_variants():
    assert estimate_operation(op("embedding", ((2, 3),), (2, 3, 8))).flops == 2 * 3 * 8
    assert estimate_operation(op("attention", ((8,),), (8,))).flops > 0
    mlp = estimate_operation(op("moe", ((2, 8),), (2, 8), expert_type="mlp", expert_hidden_dim=16))
    swiglu = estimate_operation(op("moe", ((2, 8),), (2, 8), expert_hidden_dim=16))
    assert mlp.flops < swiglu.flops
    decode = estimate_operation(op("state_space_model", ((4, 1, 16),), (4, 1, 16), is_decode=True))
    prefill = estimate_operation(op("state_space_model", ((4, 1, 16),), (4, 1, 16)))
    assert decode.write_bytes > prefill.write_bytes  # decode writes the recurrent state back


def test_fused_estimate_properties():
    ops = [op("elementwise", ((4, 4),), (4, 4)), op("elementwise", ((4, 4),), (4, 4))]
    fused = estimate_fused_operations(ops)
    assert fused.read_bytes == fused.fused_read_bytes
    assert fused.write_bytes == fused.fused_write_bytes
    assert fused.operations == 2


class TestDecoding:
    def test_acceptance_validation(self):
        with pytest.raises(ValueError, match="between 0.0 and 1.0"):
            _acceptance_profile(4, 1.5)
        with pytest.raises(ValueError, match="gamma"):
            acceptance_profile_from_lengths([1, 2], gamma=0)
        cost = CostEstimate(1, 1, 1, 1)
        with pytest.raises(ValueError, match="gamma"):
            estimate_speculative_decoding(cost, cost, cost, gamma=0)

    def test_degenerate_profiles(self):
        assert _expected_speculative_tokens(0, 0.5) == 1.0
        assert _uniform_equivalent_alpha(3, (1.0, 1.0, 1.0)) == 1.0

    @pytest.mark.parametrize(
        ("kwargs", "message"),
        [
            ({"num_layers": 0}, "num_layers"),
            ({"shared_prefix_len": -1}, "negative"),
            ({"context_lens": 0}, "context_lens must be positive"),
            ({"context_lens": [4, 0]}, "all context lengths"),
        ],
    )
    def test_paged_attention_validation(self, kwargs, message):
        args = {"batch_size": 2, "context_lens": 4, "embed_dim": 8, "num_heads": 2, **kwargs}
        with pytest.raises(ValueError, match=message):
            estimate_paged_attention(**args)


def test_moe_validation():
    with pytest.raises(ValueError, match="dtype_bytes"):
        estimate_moe(1, 1, 8, 16, dtype_bytes=0)


PARALLELISM_ARGS = {"total_parameters": 10**9, "batch_size": 8, "seq_len": 128} | {
    "embed_dim": 1024,
    "num_layers": 4,
}


class TestParallelism:
    @pytest.mark.parametrize(
        ("kwargs", "message"),
        [
            ({"total_parameters": 0}, "total_parameters, batch_size"),
            ({"tp_degree": 0}, "parallelism degrees"),
            ({"devices_per_node": 0}, "devices_per_node"),
            ({"dp_mode": "zero9"}, "unsupported dp_mode"),
        ],
    )
    def test_validation(self, kwargs, message):
        with pytest.raises(ValueError, match=message):
            estimate_parallelism(**(PARALLELISM_ARGS | kwargs))

    def test_zero2_and_cross_node_tensor_parallelism(self):
        zero2 = estimate_parallelism(**PARALLELISM_ARGS, dp_degree=4, dp_mode="zero2")
        ddp = estimate_parallelism(**PARALLELISM_ARGS, dp_degree=4, dp_mode="ddp")
        assert 0 < zero2.dp_bytes_per_step < ddp.dp_bytes_per_step
        wide = estimate_parallelism(**PARALLELISM_ARGS, tp_degree=16, devices_per_node=8)
        assert wide.inter_node_comm_bytes >= wide.tp_bytes_per_step > 0


def test_canonical_cross_check_edge_cases():
    from neural_cost.canonical import _deviation, cross_check, flop_breakdown

    ops = [op("linear", ((2, 4), (4, 4)), (2, 4)), op("elementwise", ((2, 4),), (2, 4))]
    breakdown = flop_breakdown(ops)
    assert breakdown.total_flops == breakdown.dense_flops + breakdown.auxiliary_flops
    assert _deviation(0, 0) == 0.0 and _deviation(1, 0) == float("inf")
    with pytest.raises(ValueError, match="at least one"):
        cross_check({})
    with pytest.raises(ValueError, match="rtol"):
        cross_check({"a": ops}, rtol=-1)
