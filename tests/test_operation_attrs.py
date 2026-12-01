"""Tests for the typed attribute accessors in neural_cost.operations."""

from __future__ import annotations

import pytest

from neural_cost import Operation, estimate_operation
from neural_cost.operations import int_attr, number_attr


def _op(**attrs: int | float | tuple[int, ...]) -> Operation:
    return Operation("op", "elementwise", ((4, 4),), (4, 4), attrs=attrs)


def test_present_attribute_wins_over_default():
    op = _op(groups=4)
    assert int_attr(op, "groups", 1) == 4
    assert number_attr(op, "groups", 1) == 4


def test_absent_attribute_uses_default():
    assert int_attr(_op(), "groups", 2) == 2
    assert number_attr(_op(), "scale", 0.5) == 0.5


def test_absent_attribute_without_default_raises_key_error():
    with pytest.raises(KeyError, match="flops"):
        int_attr(_op(), "flops")


def test_int_attr_truncates_floats_and_number_attr_keeps_them():
    op = _op(flops_per_element=2.5)
    assert number_attr(op, "flops_per_element") == 2.5
    assert int_attr(op, "flops_per_element") == 2


def test_shape_tuple_is_rejected():
    with pytest.raises(TypeError, match="'kernel_size' must be a number"):
        int_attr(_op(kernel_size=(3, 3)), "kernel_size")


def test_estimates_use_float_flops_per_element():
    est = estimate_operation(_op(flops_per_element=1.5))
    assert est.flops == int(1.5 * 16)


def test_custom_operation_reports_bad_flops_type():
    op = Operation("c", "custom", ((2,),), (2,), attrs={"flops": (1, 2)})
    with pytest.raises(TypeError, match="'flops' must be a number"):
        estimate_operation(op)
