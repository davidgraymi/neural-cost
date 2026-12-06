"""Functional and module operations the torch.fx adapter reads from the traced graph."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from neural_cost.adapters import get_adapter

F = torch.nn.functional


class Functional(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(8, 8))
        self.embedding = torch.nn.Embedding(16, 8)
        self.rms = torch.nn.RMSNorm(8)
        self.bare_norm = torch.nn.LayerNorm(8, elementwise_affine=False)
        self.bare_rms = torch.nn.RMSNorm(8, elementwise_affine=False)
        self.linear = torch.nn.Linear(8, 8)
        self.conv = torch.nn.Conv1d(8, 8, 1)

    def forward(self, tokens):
        x = self.embedding(tokens)
        x = torch.matmul(x, self.weight)
        x = x @ self.weight
        x = F.layer_norm(x, (8,))
        x = F.softmax(x, dim=-1)
        x = F.rms_norm(x, (8,))
        x = self.rms(x)
        x = self.bare_norm(x)
        x = self.bare_rms(x)
        # Called with keyword arguments only: the graph node has no positional inputs.
        self.linear(input=x)
        F.linear(input=x, weight=self.weight)
        self.conv(input=x.transpose(1, 2))
        return x


def test_functional_and_module_operations():
    ops = get_adapter("torch-fx").operations(Functional(), (torch.zeros(2, 4, dtype=torch.long),))
    kinds = [op.kind for op in ops]
    assert kinds.count("matmul") == 2
    for kind in ("embedding", "layernorm", "softmax", "rmsnorm"):
        assert kind in kinds
    assert kinds.count("rmsnorm") == 3
    bare = [op for op in ops if op.kind == "layernorm" and op.name == "bare_norm"]
    assert bare and "parameter_bytes" not in bare[0].attrs
    bare_rms = [op for op in ops if op.name == "bare_rms"]
    assert bare_rms and "parameter_bytes" not in bare_rms[0].attrs
    assert "linear" not in kinds and "conv" not in kinds


class AttributeParameters(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.pos = torch.nn.Parameter(torch.ones(4, 8))
        self.scale = torch.nn.Parameter(torch.ones(8))
        self.register_buffer("offset", torch.zeros(8))
        self.lin = torch.nn.Linear(8, 8)

    def forward(self, x):
        y = self.lin(self.pos.reshape(4, 8))  # reaches the weighted module through a view
        y = y + self.lin.bias  # already counted by the module
        # Two uncaptured paths from one parameter that meet again before the output.
        z = torch.cat((self.scale.reshape(8), self.scale.view(8)))
        return y, z, self.offset  # a buffer, not a parameter


def test_parameters_read_through_get_attr():
    ops = get_adapter("torch-fx").operations(AttributeParameters(), (torch.ones(2, 4, 8),))
    (linear,) = [op for op in ops if op.kind == "linear"]
    assert linear.attrs["parameter_bytes"] == (8 * 8 + 8) * 4 + 4 * 8 * 4


def test_graph_without_captured_operations_falls_back_to_hooks():
    assert get_adapter("torch-fx").operations(torch.nn.Identity(), (torch.ones(2, 3),)) == []
