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
