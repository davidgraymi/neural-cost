"""JAX adapter internals: loop trip counts, jaxpr edge cases, fusion guards and measurement helpers."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")

from jax import lax

from neural_cost.adapters import JaxAdapter
from neural_cost.adapters import jax as jax_adapter


def _while_equation(function, *args):
    jaxpr = jax.make_jaxpr(function)(*args).jaxpr
    return next(eqn for eqn in jaxpr.eqns if eqn.primitive.name == "while")


def _count(function, *args):
    return jax_adapter._infer_while_trip_count(_while_equation(function, *args))


class TestWhileTripCount:
    def test_counted_loop(self):
        assert _count(lambda x: lax.while_loop(lambda i: i < 10, lambda i: i + 3, 1), 0) == 3

        # Other carried values are updated before the counter.
        def body(carry):
            doubled = carry[1] * 2
            return carry[0] + 1, doubled

        loop = lambda x: lax.while_loop(lambda c: c[0] < 4, body, (0, x))
        assert _count(loop, 1.0) == 4

    def test_data_dependent_loops_are_unknown(self):
        # The bound is a traced value.
        assert _count(lambda n: lax.while_loop(lambda i: i < n, lambda i: i + 1, 0), 5) is None
        # The condition reads a constant, not the carry.
        assert _count(lambda x: lax.while_loop(lambda i: x < 10, lambda i: i + 1, 0), 5) is None
        # The counter starts from a traced value.
        assert _count(lambda s: lax.while_loop(lambda i: i < 10, lambda i: i + 1, s), 0) is None
        # The counter is not advanced by an addition.
        assert _count(lambda x: lax.while_loop(lambda i: i < 10, lambda i: i * 2, 1), 0) is None
        # The counter steps backwards.
        assert _count(lambda x: lax.while_loop(lambda i: i < 10, lambda i: i + -1, 0), 0) is None
        # The counter is never updated.
        assert _count(lambda x: lax.while_loop(lambda i: i < 10, lambda i: i, 0), 0) is None
        # A bound that is not an integer.
        nan_loop = lambda x: lax.while_loop(lambda i: i < jnp.nan, lambda i: i + 1.0, 0.0)
        assert _count(nan_loop, 0.0) is None


def test_small_helpers():
    assert jax_adapter._aval_bytes(SimpleNamespace()) == 0
    assert jax_adapter._common_scope("a/b", "a") == "a"
    assert jax_adapter._common_scope("a", "") == ""


class TestMeasurementHelpers:
    def test_benchmark_validation(self):
        with pytest.raises(ValueError, match="warmup"):
            JaxAdapter().benchmark(lambda: None, repeats=0)

    def test_block_skips_non_arrays(self):
        assert jax_adapter._block(jax, (1, "x")) == (1, "x")

    def test_first_device(self):
        class Broken:
            def devices(self):
                raise RuntimeError("deleted")

        class Sharded:
            def devices(self):
                return {"a", "b"}

        x = jnp.ones(2)
        leaves = [7, Broken(), Sharded(), x]
        assert jax_adapter._first_device(jax, leaves) == next(iter(x.devices()))

    def test_allocator_stats_errors(self):
        def unsupported():
            raise NotImplementedError

        assert jax_adapter._allocator_stats(SimpleNamespace(memory_stats=unsupported)) is None

    def test_compiled_peak_without_analysis(self):
        class Lowered:
            def __init__(self, analysis):
                self.analysis = analysis

            def compile(self):
                return self

            def memory_analysis(self):
                if isinstance(self.analysis, Exception):
                    raise self.analysis
                return self.analysis

        failing = SimpleNamespace(lower=lambda *a, **k: Lowered(RuntimeError("no backend")))
        assert jax_adapter.compiled_peak_bytes(failing) is None
        empty = SimpleNamespace(lower=lambda *a, **k: Lowered(None))
        assert jax_adapter.compiled_peak_bytes(empty) is None

    def test_profiled_device_time(self, monkeypatch, tmp_path):
        from neural_cost import xspace

        busy = xspace.DeviceTime({"/device:GPU:0": 0.5}, 3)
        monkeypatch.setattr(xspace, "read_trace_dir", lambda log_dir, parser: busy)
        traced = jax_adapter._profile_device_time(jax, lambda x: x + 1, (jnp.ones(2),), {}, 1)
        assert traced is busy


ACTIVATIONS = JaxAdapter(parameter_argnums=())
Q, K, V = jnp.ones((2, 4, 8)), jnp.ones((2, 6, 8)), jnp.ones((2, 6, 8))


def _kinds(function, *args, adapter=ACTIVATIONS):
    return [op.kind for op in adapter.operations(function, args)]


def _scores(q, k):
    return jax.nn.softmax(jnp.einsum("bqd,bkd->bqk", q, k), axis=-1)


class TestAttentionCollapse:
    def test_inside_scan_keeps_the_repeat(self):
        def scanned(q, k, v):
            def step(carry, _):
                return carry, jnp.einsum("bqk,bkd->bqd", _scores(q, k), v)

            return lax.scan(step, 0, None, length=3)[1]

        (op,) = ACTIVATIONS.operations(scanned, (Q, K, V))
        assert op.kind == "attention" and op.attrs["repeat"] == 3

    def test_patterns_that_are_not_attention(self):
        def scores_reused(q, k, v):
            s = jnp.einsum("bqd,bkd->bqk", q, k)
            return jnp.einsum("bqk,bkd->bqd", jax.nn.softmax(s, axis=-1), v) + s.sum()

        def unbatched_values(q, k, v):
            return jnp.einsum("bqk,kd->bqd", _scores(q, k), v[0])

        def weighted(q, k, w):
            return _scores(q, k) @ w

        assert "attention" not in _kinds(scores_reused, Q, K, V)
        assert "attention" not in _kinds(unbatched_values, Q, K, V)
        weights = JaxAdapter(parameter_argnums=(2,))
        assert "attention" not in _kinds(weighted, Q, K, jnp.ones((6, 3)), adapter=weights)


class TestElementwiseFusion:
    def test_unused_value_ends_a_chain(self):
        def dead_end(x):
            a = jnp.exp(x)
            a * 2  # computed but never used
            return x.sum()

        assert _kinds(dead_end, jnp.ones(4)).count("elementwise") == 2

    def test_inner_value_read_elsewhere_blocks_fusion(self):
        def escapes(x):
            a = jnp.exp(x)
            b = a * 2
            return a + b, b

        assert _kinds(escapes, jnp.ones(4)).count("elementwise") == 3


class TestWalkerEdgeCases:
    def test_jit_returning_a_literal(self):
        fn = lambda x: jax.jit(lambda y: (y * 2, 1.0))(x)[0] + 1
        assert _kinds(fn, jnp.ones(3)) == ["elementwise"]

    def test_empty_arrays_and_effects_are_free(self):
        adapter = JaxAdapter()
        assert adapter.operations(lambda x: (x + 1).sum(), (jnp.ones((0, 4)),)) == []
        assert adapter.coverage.free >= 1
        effect = lambda x: (jax.debug.callback(lambda y: None, x), x * 2)[1]
        assert _kinds(effect, jnp.ones(2)) == ["elementwise"]

    def test_convolutions(self):
        four_d = lambda x, w: lax.conv_general_dilated(x, w, (1, 1, 1, 1), "VALID")
        assert _kinds(four_d, jnp.ones((1, 1, 3, 3, 3, 3)), jnp.ones((1, 1, 2, 2, 2, 2))) == []
        computed = lambda x, w: lax.conv_general_dilated(x, w * 2, (1, 1), "VALID")
        ops = JaxAdapter().operations(computed, (jnp.ones((1, 1, 4, 4)), jnp.ones((1, 1, 2, 2))))
        conv = next(op for op in ops if op.kind == "conv2d")
        assert "parameter_id" not in conv.attrs  # the kernel is computed, not a weight

    def test_data_movement(self):
        assert (
            _kinds(lambda x: jnp.flip(jnp.concatenate([jnp.pad(x, 1), x])), jnp.ones(3))
            == ["elementwise"] * 3
        )


def _fake_sdpa(multiple_results=False):
    """A stand-in for jax-mps's fused ``mps.sdpa`` primitive."""
    from jax.extend.core import Primitive

    prim = Primitive("mps.sdpa")
    prim.multiple_results = multiple_results
    if multiple_results:
        prim.def_abstract_eval(lambda q, k, v, **_: (q, q))
    else:
        prim.def_abstract_eval(lambda q, k, v, **_: q)
    return prim


def test_fused_attention_primitive_variants():
    q = jnp.ones((1, 2, 8, 16))
    windowed = _fake_sdpa(multiple_results=True)
    fn = lambda q, k, v: windowed.bind(q, k, v, is_causal=True, sliding_window_length=4)[0]
    (op,) = ACTIVATIONS.operations(fn, (q, q, q))
    assert op.attrs["window"] == 4 and op.attrs["causal"] is True
    flat = _fake_sdpa()
    q3 = jnp.ones((2, 8, 16))
    assert ACTIVATIONS.operations(lambda q, k, v: flat.bind(q, k, v), (q3, q3, q3)) == []
    assert ACTIVATIONS.coverage.unmodeled == 1
