"""JAX elementwise fusion: byte counts comparable to the PyTorch and TensorFlow adapters (#148)."""

import sys
from pathlib import Path

import pytest

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")

from jax import lax

from neural_cost.adapters import JaxAdapter
from neural_cost.estimate import estimate_operation, estimate_operations

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

F32 = 4


def _layer_norm(x, g, b):
    mean = x.mean(axis=-1, keepdims=True)
    var = jnp.square(x - mean).mean(axis=-1, keepdims=True)
    return (x - mean) * lax.rsqrt(var + 1e-5) * g + b


def test_layer_norm_and_gelu_become_one_read_and_one_write_each():
    def model(x, w, bias, g, b):
        h = _layer_norm(x, g, b)
        return jax.nn.gelu(h @ w + bias, approximate=False)

    x = jnp.ones((4, 16, 32))
    args = (x, jnp.ones((32, 64)), jnp.ones(64), jnp.ones(32), jnp.ones(32))
    ops = JaxAdapter().operations(model, args)
    assert [op.kind for op in ops] == ["elementwise", "matmul", "elementwise"]
    norm, dense, gelu = ops

    # LayerNorm reads x and its two parameters once and writes its output once.
    assert estimate_operation(norm).read_bytes == (4 * 16 * 32 + 2 * 32) * F32
    assert estimate_operation(norm).write_bytes == 4 * 16 * 32 * F32
    assert norm.attrs["parameter_bytes"] == 2 * 32 * F32
    # The bias is folded into the matmul, as nn.Linear counts it.
    assert dense.attrs["parameter_bytes"] == (32 * 64 + 64) * F32
    assert estimate_operation(dense).read_bytes == (4 * 16 * 32 + 32 * 64 + 64) * F32
    # GELU (a nested jit) reads the matmul output once and writes once.
    assert estimate_operation(gelu).total_bytes == 2 * 4 * 16 * 64 * F32

    unfused = JaxAdapter(fuse_elementwise=False).operations(model, args)
    assert len(unfused) > 10
    # Fusion moves bytes, not FLOPs (the folded bias add is dropped, as for nn.Linear).
    assert estimate_operations(ops).flops == estimate_operations(unfused).flops - 4 * 16 * 64
    assert estimate_operations(ops).total_bytes < estimate_operations(unfused).total_bytes / 3


def test_values_used_outside_a_chain_are_still_written():
    def model(x):
        y = jnp.exp(x)
        return y, y * 2.0 + 1.0

    x = jnp.ones((8, 8))
    ops = JaxAdapter().operations(model, (x,))
    # ``y`` is a model output, so the chain is cut after it.
    assert estimate_operations(ops).write_bytes == 2 * 64 * F32
    assert estimate_operations(ops).read_bytes == 2 * 64 * F32


def test_fusion_does_not_cross_loops():
    def model(xs, w):
        def step(h, x):
            h = jnp.tanh(x @ w + h) * 0.5
            return h, h

        return lax.scan(step, jnp.zeros((2, 4)), xs)[1] + 1.0

    ops = JaxAdapter().operations(model, (jnp.ones((7, 2, 3)), jnp.ones((3, 4))))
    inner = [op for op in ops if op.kind == "elementwise" and op.attrs.get("repeat") == 7]
    assert len(inner) == 1 and inner[0].attrs["fused_ops"] == 3
    assert any(op.kind == "elementwise" and "repeat" not in op.attrs for op in ops)


def test_dot_product_attention_is_one_attention_operation():
    b, t, h, d = 2, 16, 4, 8
    q = jnp.ones((b, t, h, d))
    # k and v are activations, not parameters.
    ops = JaxAdapter(parameter_argnums=()).operations(
        lambda q, k, v: jax.nn.dot_product_attention(q, k, v), (q, q, q)
    )
    assert [op.kind for op in ops] == ["attention"]
    attention = ops[0]
    assert attention.attrs["num_heads"] == h and attention.attrs["head_dim"] == d
    cost = estimate_operation(attention)
    assert cost.read_bytes == 3 * b * t * h * d * F32
    assert cost.write_bytes == b * t * h * d * F32
    pairs = b * h * t * t
    assert cost.flops == 4 * pairs * d + 5 * pairs


def test_hand_written_attention_with_parameters_is_not_collapsed():
    # An MLP is also matmul -> elementwise -> matmul; parameter weights keep it apart.
    def mlp(x, w1, w2):
        return jax.nn.softmax(x @ w1) @ w2

    ops = JaxAdapter().operations(mlp, (jnp.ones((4, 8)), jnp.ones((8, 16)), jnp.ones((16, 8))))
    assert [op.kind for op in ops] == ["matmul", "elementwise", "matmul"]


@pytest.mark.parametrize("name", ["vit", "convnext", "transformer"])
def test_benchmark_models_match_pytorch_traffic(name):
    pytest.importorskip("torch")
    from benchmarks.models import jax_models, torch_models
    from neural_cost.adapters import TorchFxAdapter

    jax_model, jax_args = getattr(jax_models, f"build_jax_{name}")("micro", 2)
    torch_model, torch_args = getattr(torch_models, f"build_torch_{name}")("micro", 2)
    jax_cost = estimate_operations(JaxAdapter().operations(jax_model, jax_args))
    torch_cost = estimate_operations(TorchFxAdapter().operations(torch_model, torch_args))
    # JAX may fuse a residual add into the LayerNorm after it, which PyTorch
    # counts as two modules: at micro scale that is a few percent of ConvNeXt.
    assert jax_cost.total_bytes == pytest.approx(torch_cost.total_bytes, rel=0.08)
    # JAX counts each normalization primitive; PyTorch uses 5 FLOPs per element.
    assert jax_cost.flops == pytest.approx(torch_cost.flops, rel=0.05)
