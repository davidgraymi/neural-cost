"""PyTorch adapter internals: op replay, device sync/timing helpers and device-specific paths.

CUDA and MPS paths are driven with stand-in devices and allocator counters, so
they run (and count toward coverage) on any machine.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from neural_cost import Operation

torch = pytest.importorskip("torch")

from neural_cost.adapters import TorchAdapter, _torch_replay, _torch_timing
from neural_cost.adapters import torch as torch_adapter


def op(kind, inputs, output, dtype_bytes=4, **attrs):
    return Operation(kind, kind, inputs, output, dtype_bytes, attrs)


class TestReplay:
    def test_every_supported_kind(self):
        ops = [
            op("matmul", ((2, 3), (3, 4)), (2, 4)),
            op("elementwise", ((2, 4),), (2, 4), dtype_bytes=8),
            op("softmax", ((2, 4),), (2, 4)),
            op("layernorm", ((2, 4),), (2, 4)),
            op("rmsnorm", ((2, 4),), (2, 4)),
            op("embedding", ((2, 3),), (2, 3, 4), parameter_bytes=10 * 4 * 4),
            op("attention", ((1, 4, 8),), (1, 4, 8), num_heads=2),
            op("attention", ((1, 4, 8),), (1, 4, 8), num_heads=2, causal=True, kv_len=6),
        ]
        seconds = _torch_replay.replay_operations(ops, target_seconds=1e-5)
        assert all(s is not None and s > 0 for s in seconds)

    def test_unsupported_shapes_and_kinds(self):
        ops = [
            op("matmul", ((2, 3), (4, 5)), (2, 5)),  # incompatible: torch raises
            op("conv", ((1, 3, 8, 8), (4, 3, 3)), (1, 4, 6, 6)),  # kernel rank mismatch
            op("conv", ((1, 3, 3, 3), (4, 3, 1, 1)), (1, 4, 4, 4), transposed=True),
            op("attention", ((8,),), (8,)),
            op("gather", ((4, 4),), (2, 4)),
        ]
        assert _torch_replay.replay_operations(ops, target_seconds=1e-5) == [None] * len(ops)

    def test_identical_operations_are_timed_once(self, monkeypatch):
        calls = []
        real = _torch_replay.per_call
        monkeypatch.setattr(
            _torch_replay, "per_call", lambda *a, **k: calls.append(1) or real(*a, **k)
        )
        same = op("elementwise", ((2, 4),), (2, 4))
        seconds = _torch_replay.replay_operations([same, same], target_seconds=1e-5)
        assert seconds[0] == seconds[1] and len(calls) == 1

    def test_builder_errors_become_none(self, monkeypatch):
        def broken(torch, op, device):
            raise ValueError("cannot build")

        monkeypatch.setattr(_torch_replay, "_builder", broken)
        assert _torch_replay.replay_operations([op("elementwise", ((2,),), (2,))]) == [None]

    def test_make_sync_per_device(self):
        calls = []
        fake = SimpleNamespace(
            cuda=SimpleNamespace(synchronize=lambda device: calls.append(("cuda", device))),
            mps=SimpleNamespace(synchronize=lambda: calls.append("mps")),
        )
        cuda = SimpleNamespace(type="cuda")
        _torch_replay.make_sync(fake, cuda)()
        _torch_replay.make_sync(fake, SimpleNamespace(type="mps"))()
        _torch_timing._synchronizer(fake, cuda)()
        _torch_timing._synchronizer(fake, SimpleNamespace(type="mps"))()
        assert calls == [("cuda", cuda), "mps", ("cuda", cuda), "mps"]


def test_calibrate_on_an_accelerator_adds_the_largest_matmul():
    # The meta device runs no kernels, so a full (non-quick) sweep is instant.
    calibration = TorchAdapter().calibrate("meta")
    assert len(calibration.flops_curve) == 8
    assert "meta" in calibration.source


def test_timing_argument_validation():
    adapter = TorchAdapter()
    with pytest.raises(ValueError, match="warmup"):
        adapter._time(lambda: None, warmup=-1)
    with pytest.raises(ValueError, match="warmup"):
        adapter.trace(lambda: None, repeats=0)


class _FakeEvent:
    def __init__(self, enable_timing=False):
        pass

    def record(self):
        pass

    def synchronize(self):
        pass

    def elapsed_time(self, other):
        return 2.0  # milliseconds


@pytest.fixture
def fake_cuda(monkeypatch):
    """Pretend tensors live on a CUDA device with allocator counters."""
    device = SimpleNamespace(type="cuda", __str__=lambda self: "cuda:0")
    for name, value in (
        ("reset_peak_memory_stats", None),
        ("max_memory_allocated", 300),
        ("memory_allocated", 100),
        ("max_memory_reserved", 400),
    ):
        monkeypatch.setattr(torch.cuda, name, lambda device=None, value=value: value)
    monkeypatch.setattr(torch_adapter, "_tensor_device", lambda torch, args, kwargs: device)
    monkeypatch.setattr(torch_adapter, "_synchronizer", lambda torch, device: lambda: None)
    return device


@pytest.fixture
def fake_mps(monkeypatch):
    """Pretend tensors live on an MPS device."""
    device = SimpleNamespace(type="mps")
    monkeypatch.setattr(torch.mps, "Event", _FakeEvent, raising=False)
    monkeypatch.setattr(torch.mps, "current_allocated_memory", lambda: 100, raising=False)
    monkeypatch.setattr(torch.mps, "driver_allocated_memory", lambda: 500, raising=False)
    monkeypatch.setattr(torch_adapter, "_tensor_device", lambda torch, args, kwargs: device)
    monkeypatch.setattr(torch_adapter, "_synchronizer", lambda torch, device: lambda: None)
    return device


class _FakeProfile:
    def __init__(self, activities, profile_memory):
        self.activities = activities

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def events(self):
        return [SimpleNamespace(self_cpu_time_total=1000.0)]


def _work(x):
    return x * 2


def test_cuda_timing_and_trace(fake_cuda, monkeypatch):
    adapter = TorchAdapter()
    timed = adapter._time(_work, torch.ones(4), warmup=1, repeats=2)
    assert (timed.peak_memory_bytes, timed.allocated_memory_bytes) == (300, 100)
    assert timed.reserved_memory_bytes == 400

    monkeypatch.setattr(torch.profiler, "profile", _FakeProfile)
    monkeypatch.setattr(torch_adapter, "_trace_device_totals", lambda events: (0.5, 3))
    traced = adapter.trace(_work, torch.ones(4), warmup=1, repeats=2)
    assert traced.trace_device_time_seconds == 0.5 and traced.trace_event_count == 3
    assert traced.peak_memory_bytes == 300


def test_mps_timing_and_trace(fake_mps, monkeypatch):
    adapter = TorchAdapter()
    monkeypatch.setattr(torch_adapter, "_mps_high_water", lambda *args: 250)
    timed = adapter._time(_work, torch.ones(4), warmup=1, repeats=2)
    assert timed.peak_memory_bytes == 250 and timed.reserved_memory_bytes == 500
    assert timed.trace_device_time_seconds == pytest.approx(2 * 2e-3)

    monkeypatch.setattr(torch.profiler, "profile", _FakeProfile)
    traced = adapter.trace(_work, torch.ones(4), warmup=0, repeats=1)
    assert traced.allocated_memory_bytes == 100 and traced.trace_event_count == 1
    assert traced.trace_device_time_seconds is None  # the profiler sees only host dispatch


def test_mps_high_water(monkeypatch):
    readings = iter([10, 40, 20, 30])
    monkeypatch.setattr(
        torch.mps, "current_allocated_memory", lambda: next(readings), raising=False
    )
    peak = _torch_timing._mps_high_water(
        torch, lambda x: (x + 1) * 2, (torch.ones(2),), {}, lambda: None
    )
    assert peak == 40

    def fails(x):
        raise RuntimeError("not replayable")

    monkeypatch.setattr(torch.mps, "current_allocated_memory", lambda: 0, raising=False)
    assert _torch_timing._mps_high_water(torch, fails, (torch.ones(2),), {}, lambda: None) is None


def test_tensor_lookup_in_nested_arguments():
    x = torch.ones(2)
    assert _torch_timing._tensor_device(torch, ([1, {"a": x}],), {}) == x.device
    assert _torch_timing._tensor_device(torch, (1, "s"), {}) is None
    module = torch.nn.Linear(2, 2)
    expected = sum(p.untyped_storage().nbytes() for p in module.parameters())
    nested = ({"a": [x, x]}, "not a tensor")
    total = _torch_timing._live_bytes(torch, module, nested, {"y": (x,)})
    assert total == expected + x.untyped_storage().nbytes()  # x counted once


def test_cpu_allocation_high_water_without_memory_events():
    trace = SimpleNamespace(profiler=SimpleNamespace(kineto_results=SimpleNamespace(events=list)))
    assert _torch_timing._cpu_allocation_high_water(trace) is None


def test_trace_device_totals_skips_kernels_and_reads_old_fields():
    cpu = torch.autograd.DeviceType.CPU
    events = [
        SimpleNamespace(device_type=cpu, self_device_time_total=2_000_000),
        SimpleNamespace(device_type=cpu, self_device_time_total=None, self_cuda_time_total=0),
        SimpleNamespace(device_type=torch.autograd.DeviceType.CUDA, self_device_time_total=9),
    ]
    assert _torch_timing._trace_device_totals(events) == (2.0, 1)


def _returns_tuple(cls):
    """A subclass of a tracked module whose forward wraps its output in a tuple."""
    return type(
        f"Tuple{cls.__name__}", (cls,), {"forward": lambda self, x: (cls.forward(self, x),)}
    )


class _SelfAttention(torch.nn.MultiheadAttention):
    """Self-attention wrapper: ``key`` defaults to the query, so the pre-hook sees no key."""

    def forward(self, query, key=None, value=None, **kwargs):
        return super().forward(query, query, query, **kwargs)


class _BareOutput(torch.nn.Module):
    """Tracked modules whose outputs are not what the adapter expects are skipped."""

    def __init__(self):
        super().__init__()
        self.linear = _returns_tuple(torch.nn.Linear)(4, 4)
        self.conv = _returns_tuple(torch.nn.Conv1d)(4, 4, 1)
        self.pool = _returns_tuple(torch.nn.MaxPool1d)(1)
        self.embedding = _returns_tuple(torch.nn.Embedding)(10, 4)
        self.norm = _returns_tuple(torch.nn.LayerNorm)(4)
        self.rnn = torch.nn.RNN(4, 4)
        self.kwargs_linear = torch.nn.Linear(4, 4)

    def forward(self, x):
        self.linear(x)
        self.conv(x.unsqueeze(-1))
        self.pool(x.unsqueeze(-1))
        self.embedding(torch.zeros(2, dtype=torch.long))
        self.norm(x)
        self.kwargs_linear(input=x)  # forward hooks see no positional inputs
        packed = torch.nn.utils.rnn.pack_sequence([x])
        self.rnn(packed)  # a PackedSequence is not a tensor
        return x


def test_unexpected_module_outputs_and_inputs_are_skipped():
    assert TorchAdapter().operations(_BareOutput(), (torch.ones(2, 4),)) == []


def test_mha_and_rnn_output_shapes(monkeypatch):
    class Odd(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.rnn = torch.nn.RNN(4, 4)
            self.mha_a = torch.nn.MultiheadAttention(4, 1)
            self.mha_b = torch.nn.MultiheadAttention(4, 1)

        def forward(self, x):
            self.rnn(x)
            self.mha_a(x, x, x)
            self.mha_b(x, x, x)
            return x

    model = Odd()
    monkeypatch.setattr(model.rnn, "forward", lambda x: torch.ones(1))
    monkeypatch.setattr(model.mha_a, "forward", lambda *a, **k: {"out": 1})
    monkeypatch.setattr(model.mha_b, "forward", lambda *a, **k: (None, None))
    assert TorchAdapter().operations(model, (torch.ones(3, 4),)) == []


def test_unbatched_rnn_and_attention_and_self_attention_wrapper():
    class Unbatched(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.gru = torch.nn.GRU(4, 4)
            self.mha = torch.nn.MultiheadAttention(4, 2)
            self.self_attention = _SelfAttention(4, 2)
            self.norm = torch.nn.LayerNorm(4, elementwise_affine=False)
            self.embedding = torch.nn.Embedding(10, 4)

        def forward(self, x):
            self.gru(x)
            self.mha(x, x, x, need_weights=False)  # runs SDPA inside; counted once
            self.self_attention(x)
            self.embedding(torch.zeros(3, dtype=torch.long))
            return self.norm(x)

    ops = TorchAdapter().operations(Unbatched(), (torch.ones(3, 4),))
    kinds = [o.kind for o in ops]
    assert kinds.count("attention") == 2 and "layernorm" in kinds and "embedding" in kinds
    norm = next(o for o in ops if o.kind == "layernorm")
    assert "parameter_bytes" not in norm.attrs


def test_tracing_without_sdpa_or_rmsnorm(monkeypatch):
    monkeypatch.delattr(torch.nn.functional, "scaled_dot_product_attention")
    monkeypatch.delattr(torch.nn, "RMSNorm", raising=False)
    ops = TorchAdapter().operations(torch.nn.Linear(4, 4), (torch.ones(2, 4),))
    assert [o.kind for o in ops] == ["linear"]


def test_live_bytes_follows_wrappers_buffers_and_empty_cells():
    import functools

    norm = torch.nn.BatchNorm1d(4)

    def make():
        def inner(x):
            return norm(x) + later

        return inner
        later = 1  # makes ``later`` a (never filled) closure cell

    @functools.wraps(make())
    def wrapper(x):
        return x

    expected = sum(t.untyped_storage().nbytes() for t in (*norm.parameters(), *norm.buffers()))
    assert _torch_timing._live_bytes(torch, wrapper, (), {}) >= expected
