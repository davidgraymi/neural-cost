"""Keras layer capture and measurement paths of the TensorFlow adapter."""

from __future__ import annotations

import types

import pytest

tf = pytest.importorskip("tensorflow")

from neural_cost.adapters import TensorFlowAdapter
from neural_cost.adapters import tensorflow as tf_adapter

layers = tf.keras.layers


def test_layer_kinds():
    shared = layers.Dense(8)
    inner = tf.keras.Sequential([shared])
    tokens = tf.keras.Input(shape=(5,), dtype="int32")
    x = layers.Embedding(20, 8)(tokens)
    x = layers.Softmax()(x)
    x = layers.LayerNormalization(center=False, scale=False)(x)
    x = layers.BatchNormalization()(x)
    x = inner(shared(x))  # the shared layer is listed twice once the model is walked
    x = layers.GRU(8, return_sequences=True)(x)
    x = layers.SimpleRNN(8, return_sequences=True)(x)
    x = layers.MultiHeadAttention(2, 4)(x, layers.Dense(8)(x[:, :3]))  # cross-attention
    model = tf.keras.Model(tokens, x)
    ops = TensorFlowAdapter().operations(model, (tf.zeros((2, 5), dtype="int32"),))
    kinds = [op.kind for op in ops]
    for kind in ("embedding", "softmax", "layernorm", "batchnorm", "attention"):
        assert kind in kinds
    norm = next(op for op in ops if op.kind == "layernorm")
    assert "parameter_bytes" not in norm.attrs
    attention = next(op for op in ops if op.kind == "attention")
    assert attention.attrs["kv_len"] == 3
    batchnorm = next(op for op in ops if op.kind == "batchnorm")
    assert batchnorm.attrs["parameter_bytes"] == 2 * 8 * 4  # gamma and beta, no moving stats


def test_single_step_rnn_has_no_repeat():
    model = tf.keras.Sequential([layers.LSTM(4)])
    ops = TensorFlowAdapter().operations(model, (tf.zeros((2, 1, 3)),))
    assert all("repeat" not in op.attrs for op in ops)


class _Dynamic(tf.keras.Model):
    """Calls its layers inside ``tf.function``s whose signatures leave dimensions unknown."""

    def __init__(self):
        super().__init__()
        self.unknown_query = layers.MultiHeadAttention(2, 4)
        self.unknown_value = layers.MultiHeadAttention(2, 4)
        spec = tf.TensorSpec
        self.f1 = tf.function(
            lambda q: self.unknown_query(q, q), input_signature=[spec([None, 4, 8])]
        )
        self.f2 = tf.function(
            lambda q, v: self.unknown_value(q, v),
            input_signature=[spec([2, 4, 8]), spec([2, None, 8])],
        )

    def call(self, x):
        return self.f1(x) + self.f2(x, x)


def test_attention_with_unknown_dimensions_is_skipped_or_assumes_self_attention():
    model = _Dynamic()  # not called yet: its tf.functions trace inside operations()
    x = tf.zeros((2, 4, 8))
    ops = TensorFlowAdapter().operations(model, (x,))
    assert [op.name for op in ops] == [model.unknown_value.name]
    assert "kv_len" not in ops[0].attrs


def test_dense_with_unknown_dimensions_raises():
    dense = layers.Dense(4)

    class Wrapper(tf.keras.Model):
        def __init__(self):
            super().__init__()
            self.dense = dense
            self.f = tf.function(
                lambda x: self.dense(x), input_signature=[tf.TensorSpec([None, 3])]
            )

        def call(self, x):
            return self.f(x)

    model = Wrapper()
    with pytest.raises(ValueError, match="concrete TensorFlow shapes"):
        TensorFlowAdapter().operations(model, (tf.zeros((2, 3)),))


def test_conv_helpers():
    layer = types.SimpleNamespace(data_format="channels_first")
    assert tf_adapter._channels_first(layer, (1, 3, 8, 8)) == (1, 3, 8, 8)
    depthwise = layers.DepthwiseConv2D(3)
    depthwise.build((1, 8, 8, 2))
    depthwise.depthwise_kernel = depthwise.kernel  # the Keras 2 attribute name
    (op,) = tf_adapter._keras_conv_operations(tf, depthwise, (1, 2, 8, 8), (1, 2, 6, 6), 4)
    assert op.attrs["groups"] == 2


def test_benchmark_validation_and_unreadable_memory(monkeypatch):
    adapter = TensorFlowAdapter()
    with pytest.raises(ValueError, match="warmup"):
        adapter.benchmark(lambda: None, warmup=-1)

    def unreadable(device):
        raise ValueError("no statistics")

    monkeypatch.setattr(tf_adapter, "_input_gpu", lambda tf, a, k: None)
    monkeypatch.setattr(tf.config.experimental, "reset_memory_stats", lambda device: None)
    monkeypatch.setattr(tf.config.experimental, "get_memory_info", unreadable)
    measurement = adapter.benchmark(lambda: tf.ones(2), warmup=0, repeats=1)
    assert measurement.peak_memory_bytes is None


def test_input_gpu_skips_values_without_a_device(monkeypatch):
    monkeypatch.setattr(tf.config, "list_logical_devices", lambda kind: ["GPU:0"])
    with tf.device("CPU:0"):
        on_cpu = tf.ones(1)
    assert tf_adapter._input_gpu(tf, (1, on_cpu), {}) is None


def test_profiled_device_time(monkeypatch):
    from neural_cost import xspace

    busy = xspace.DeviceTime({"/device:GPU:0": 0.25}, 7)
    monkeypatch.setattr(tf.profiler.experimental, "start", lambda log_dir: None)
    monkeypatch.setattr(tf.profiler.experimental, "stop", lambda: None)
    monkeypatch.setattr(xspace, "read_trace_dir", lambda log_dir, parser: busy)
    traced = tf_adapter._profile_device_time(tf, lambda: None, (), {}, 2, lambda out: None)
    assert traced is busy


class _Weighted(layers.Layer):
    """A custom layer the adapter has no formula for, with a weight that changes the shape."""

    def build(self, input_shape):
        self.w = self.add_weight(shape=(input_shape[-1],), initializer="ones")

    def call(self, x):
        return tf.reduce_sum(x * self.w, axis=-1, keepdims=True)


class _Weightless(layers.Layer):
    def call(self, x):
        return x * 2


def test_untracked_custom_layers():
    model = tf.keras.Sequential([_Weightless(), _Weighted()])
    model(tf.ones((2, 4)))
    ops = TensorFlowAdapter().operations(model, (tf.ones((2, 4)),))
    (custom,) = ops
    assert custom.kind == "custom" and custom.attrs["flops"] == 0
    assert custom.attrs["parameter_bytes"] == 4 * 4


def test_unbuilt_custom_layer_without_weights_is_not_recorded():
    model = tf.keras.Sequential([_Weightless()])  # unbuilt, so its weights are not known yet
    assert TensorFlowAdapter().operations(model, (tf.ones((2, 4)),)) == []


def test_weighted_layer_without_compute_output_spec_keeps_only_call_wrapped():
    # Keras 2 layers have no ``compute_output_spec``, so only ``call`` is replaced.
    layer = types.SimpleNamespace(call=lambda x: x, weights=[])
    originals = []
    tf_adapter._record_weighted_layer(layer, [], tuple, originals)
    assert [name for _, name, _ in originals] == ["call"]


def test_unbuilt_model_records_each_custom_layer_once():
    # Building calls a custom layer once more on symbolic tensors (issue #192).
    x = tf.ones((2, 4))
    unbuilt = tf.keras.Sequential([layers.Dense(4), _Weighted()])
    built = tf.keras.Sequential([layers.Dense(4), _Weighted()])
    built(x)
    expected = [(op.kind, op.attrs) for op in TensorFlowAdapter().operations(built, (x,))]
    ops = TensorFlowAdapter().operations(unbuilt, (x,))
    assert [op.kind for op in ops] == ["linear", "custom"]
    assert [op.attrs.get("parameter_bytes") for op in ops] == [
        attrs.get("parameter_bytes") for _, attrs in expected
    ]
