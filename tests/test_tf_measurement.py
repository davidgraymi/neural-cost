"""Precision of TensorFlowAdapter.benchmark synchronisation and telemetry."""

import types

import pytest

from neural_cost.adapters import tensorflow as tf_adapter
from neural_cost.adapters.tensorflow import TensorFlowAdapter


@pytest.fixture
def tf():
    # Import inside the test, never at collection: loading TensorFlow before
    # torch._dynamo imports Triton aborts the interpreter on Linux CI.
    return pytest.importorskip("tensorflow")


def test_every_sample_waits_for_the_device(monkeypatch, tf):
    calls = []
    monkeypatch.setattr(tf.test.experimental, "sync_devices", lambda: calls.append(1))
    x = tf.ones((8, 8))
    meas = TensorFlowAdapter().benchmark(lambda a: tf.matmul(a, a), x, warmup=2, repeats=3)
    # Each warmup call, the five single-call probes, the three back-to-back
    # probe batches and each timed sample end with one device sync.
    assert len(calls) == 2 + 5 + 3 + 3
    assert meas.calls_per_sample == 1 and meas.sync_overhead_seconds is not None
    assert len(meas.samples_seconds) == 3


def test_falls_back_to_waiting_on_outputs_without_sync_devices(monkeypatch, tf):
    monkeypatch.setattr(tf.test, "experimental", types.SimpleNamespace())
    waited = []
    real_reshape = tf.reshape

    def spy(value, shape):
        waited.append(value.shape)
        return real_reshape(value, shape)

    monkeypatch.setattr(tf, "reshape", spy)
    sync = tf_adapter._device_sync(tf)
    sync({"a": tf.ones((2, 3)), "b": tf.zeros((0,)), "c": 4})
    assert waited == [tf.TensorShape((2, 3))]  # empty tensors and non-tensors skipped


def test_memory_device_follows_the_inputs(monkeypatch, tf):
    gpu = types.SimpleNamespace(name="/device:GPU:0")
    monkeypatch.setattr(tf.config, "list_logical_devices", lambda kind: [gpu, gpu])
    on_gpu1 = types.SimpleNamespace(device="/job:localhost/replica:0/task:0/device:GPU:1")
    on_cpu = types.SimpleNamespace(device="/job:localhost/replica:0/task:0/device:CPU:0")
    assert tf_adapter._input_gpu(tf, (on_gpu1,), {}) == "GPU:1"
    assert tf_adapter._input_gpu(tf, (on_cpu,), {}) is None
    assert tf_adapter._input_gpu(tf, (), {}) == "GPU:0"
    monkeypatch.setattr(tf.config, "list_logical_devices", lambda kind: [])
    assert tf_adapter._input_gpu(tf, (on_gpu1,), {}) is None


def test_peak_reset_after_warmup(monkeypatch, tf):
    events = []
    monkeypatch.setattr(tf_adapter, "_input_gpu", lambda tf, a, k: "GPU:0")
    monkeypatch.setattr(
        tf.config.experimental, "reset_memory_stats", lambda d: events.append("reset")
    )
    monkeypatch.setattr(
        tf.config.experimental,
        "get_memory_info",
        lambda d: events.append("read") or {"peak": 10, "current": 4},
    )

    def run(a):
        events.append("call")
        return a

    meas = TensorFlowAdapter(trace_device_time=False).benchmark(
        run, tf.ones(2), warmup=2, repeats=2
    )
    # Reset once, after the two warmup calls and before any probe or timed call.
    assert events[:3] == ["call", "call", "reset"]
    assert events.count("reset") == 1 and events[-1] == "read"
    assert set(events[3:-1]) == {"call"}
    assert (meas.peak_memory_bytes, meas.allocated_memory_bytes, meas.device) == (10, 4, "GPU:0")


def test_cpu_peak_comes_from_the_cpu_allocator_when_it_keeps_statistics(monkeypatch, tf):
    devices = []
    monkeypatch.setattr(tf_adapter, "_input_gpu", lambda tf, a, k: None)
    monkeypatch.setattr(tf.config.experimental, "reset_memory_stats", devices.append)
    monkeypatch.setattr(
        tf.config.experimental, "get_memory_info", lambda d: {"peak": 30, "current": 8}
    )
    meas = TensorFlowAdapter().benchmark(lambda a: a, tf.ones(2), warmup=1, repeats=2)
    assert devices == ["CPU:0"]
    assert (meas.peak_memory_bytes, meas.allocated_memory_bytes, meas.device) == (30, 8, "cpu")
    assert meas.trace_device_time_seconds is None  # no GPU, no profiler pass


def test_cpu_peak_is_unknown_with_the_default_allocator(monkeypatch, tf):
    monkeypatch.setattr(tf_adapter, "_input_gpu", lambda tf, a, k: None)

    def refuse(device):
        raise ValueError(f"Cannot reset memory stats for device '{device}'")

    def unread(device):
        raise AssertionError("statistics read after the reset was refused")

    monkeypatch.setattr(tf.config.experimental, "reset_memory_stats", refuse)
    monkeypatch.setattr(tf.config.experimental, "get_memory_info", unread)
    meas = TensorFlowAdapter().benchmark(lambda a: a, tf.ones(2), warmup=1, repeats=2)
    assert (meas.peak_memory_bytes, meas.allocated_memory_bytes, meas.device) == (None, None, "cpu")


def test_bfc_cpu_allocator_reports_a_real_peak(tf):
    # The allocator is chosen when TensorFlow starts, so this runs in a fresh process.
    import os
    import subprocess
    import sys

    script = """
import tensorflow as tf
from neural_cost.adapters.tensorflow import TensorFlowAdapter
with tf.device("CPU:0"):
    x = tf.random.normal((512, 512))
meas = TensorFlowAdapter().benchmark(lambda a: tf.matmul(tf.matmul(a, a), a), x, repeats=2)
print(meas.peak_memory_bytes, meas.allocated_memory_bytes, x.shape.num_elements() * 4)
"""
    env = dict(os.environ, TF_CPU_ALLOCATOR_USE_BFC="true", CUDA_VISIBLE_DEVICES="-1")
    env["TF_CPP_MIN_LOG_LEVEL"] = "2"
    done = subprocess.run(
        [sys.executable, "-c", script], env=env, capture_output=True, text=True, check=True
    )
    peak, current, nbytes = (int(v) for v in done.stdout.split()[-3:])
    # The input, the intermediate product and the output are live together.
    assert peak >= 3 * nbytes
    assert 0 < current <= peak
