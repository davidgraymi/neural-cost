"""LLM kernels and estimates used by the ``llm`` suite (``benchmarks/suites/llm.py``).

The ``benchmark_*`` functions are standalone helpers for notebooks and tests.
Run the suite with the other benchmarks::

    python benchmarks/run.py --suites llm

``python benchmarks/llm_bench.py [args]`` is the same command.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Ensure repo root and src/ are importable
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from neural_cost import (
    HardwareSpec,
    detect_hardware,
    estimate_moe,
    estimate_paged_attention,
)


def _median_ms(fn: Any, warmup: int, repeats: int) -> float:
    """Median latency of ``fn()`` in ms, timed exactly as users time models.

    ``TorchAdapter.benchmark`` (no profiler pass) handles warmup, device sync,
    and batches calls too short for one clock read into longer samples.
    """
    from neural_cost.adapters import TorchAdapter

    measurement = TorchAdapter(use_profiler=False).benchmark(
        fn, warmup=warmup, repeats=max(3, repeats), min_sample_seconds=1e-3
    )
    return measurement.median_seconds * 1e3


def _sdpa_layers(
    batch: int,
    heads: int,
    q_len: int,
    kv_len: int,
    head_dim: int,
    num_layers: int,
    kv_heads: int | None = None,
) -> tuple[Any, int]:
    """Build ``num_layers`` independent attention calls and the bytes they move.

    The timed workload is exactly ``num_layers`` ``scaled_dot_product_attention``
    calls (separate q/k/v per layer, so layers do not reuse one cached tensor).
    Weights and projections are NOT executed, so they are not counted. Returns
    ``(callable, bytes)`` where bytes = q + k + v reads + output write at the
    actual (fp32) element size, summed over layers.
    """
    import torch

    kv_heads = heads if kv_heads is None else kv_heads
    layers = [
        (
            torch.randn(batch, heads, q_len, head_dim),
            torch.randn(batch, kv_heads, kv_len, head_dim),
            torch.randn(batch, kv_heads, kv_len, head_dim),
        )
        for _ in range(num_layers)
    ]
    gqa = kv_heads != heads

    def run() -> Any:
        out = None
        for q, k, v in layers:
            out = torch.nn.functional.scaled_dot_product_attention(q, k, v, enable_gqa=gqa)
        return out

    q0, k0, v0 = layers[0]
    per_layer = (q0.numel() * 2 + k0.numel() + v0.numel()) * q0.element_size()  # q + out + k + v
    return run, per_layer * num_layers


@dataclass
class PrefillMetrics:
    """Performance metrics for prompt prefill phase."""

    prompt_len: int
    batch_size: int
    latency_ms: float
    ttft_ms: float
    gflops: float
    achieved_gflops: float
    throughput_tokens_s: float
    memory_traffic_bytes: int


@dataclass
class DecodeMetrics:
    """Performance metrics for autoregressive decoding phase."""

    prompt_len: int
    gen_tokens: int
    batch_size: int
    latency_ms: float
    tokens_per_sec: float
    throughput_tokens_s: float
    achieved_gbw: float
    memory_bw_util: float
    kv_cache_bytes: int


def estimate_llm_decode_step_bytes(
    batch: int,
    seq_len: int,
    embed_dim: int,
    num_layers: int = 12,
    dtype_bytes: int = 2,
) -> int:
    """Model memory traffic per autoregressive decode token step.

    T_step = Weights read (12 * D^2 * num_layers * dtype_bytes)
           + KV cache history read (2 * B * L * D * num_layers * dtype_bytes)
           + New KV token write (2 * B * 1 * D * num_layers * dtype_bytes).
    """
    weight_bytes = 12 * (embed_dim**2) * num_layers * dtype_bytes
    kv_read_bytes = 2 * batch * seq_len * embed_dim * num_layers * dtype_bytes
    kv_write_bytes = 2 * batch * 1 * embed_dim * num_layers * dtype_bytes
    return weight_bytes + kv_read_bytes + kv_write_bytes


def benchmark_llm_prefill(
    model: Any = None,
    prompt_len: int = 128,
    batch_size: int = 1,
    embed_dim: int = 1024,
    num_heads: int = 8,
    num_layers: int = 4,
    warmup: int = 5,
    repeats: int = 15,
) -> PrefillMetrics:
    """Benchmark LLM prefill phase across prompt context."""

    head_dim = embed_dim // num_heads

    # Timed workload: num_layers attention calls. Projections are not run, so
    # their FLOPs are not counted (attention-only: 4 * B * L^2 * D per layer).
    run, mem_traffic = _sdpa_layers(
        batch_size, num_heads, prompt_len, prompt_len, head_dim, num_layers
    )
    latency_ms = _median_ms(run, warmup, repeats)
    total_flops = 4 * batch_size * (prompt_len**2) * embed_dim * num_layers
    achieved_gflops = (total_flops / (latency_ms / 1e3)) / 1e9 if latency_ms > 0 else 0.0

    throughput_tokens_s = (batch_size * prompt_len) / (latency_ms / 1e3) if latency_ms > 0 else 0.0

    return PrefillMetrics(
        prompt_len=prompt_len,
        batch_size=batch_size,
        latency_ms=latency_ms,
        ttft_ms=latency_ms,
        gflops=achieved_gflops,
        achieved_gflops=achieved_gflops,
        throughput_tokens_s=throughput_tokens_s,
        memory_traffic_bytes=mem_traffic,
    )


def benchmark_llm_decode(
    model: Any = None,
    prompt_len: int = 128,
    gen_tokens: int = 16,
    batch_size: int = 1,
    embed_dim: int = 1024,
    num_heads: int = 8,
    num_layers: int = 4,
    warmup: int = 3,
    repeats: int = 5,
    hardware: HardwareSpec | None = None,
) -> DecodeMetrics:
    """Benchmark token-by-token autoregressive decoding with KV cache."""

    head_dim = embed_dim // num_heads

    # Timed workload: one decode step = attention over the KV cache for each of
    # num_layers layers, repeated gen_tokens times. Weights are not read, so the
    # traffic is q + k_cache + v_cache + output at the actual (fp32) dtype.
    step, step_traffic = _sdpa_layers(batch_size, num_heads, 1, prompt_len, head_dim, num_layers)

    def generate() -> Any:
        out = None
        for _ in range(gen_tokens):
            out = step()
        return out

    latency_ms = _median_ms(generate, warmup, repeats) / gen_tokens
    tokens_per_sec = batch_size * 1e3 / latency_ms if latency_ms > 0 else 0.0

    # KV cache bytes at starting prompt length (fp32 tensors actually allocated)
    kv_cache_bytes = 2 * batch_size * prompt_len * embed_dim * 4 * num_layers
    achieved_gbw = (step_traffic / (latency_ms / 1e3)) / 1e9 if latency_ms > 0 else 0.0

    if hardware is None:
        hardware, _ = detect_hardware(device="cpu")  # the models run on CPU tensors

    bw_util = (
        (achieved_gbw * 1e9) / hardware.memory_bandwidth if hardware.memory_bandwidth > 0 else 0.0
    )

    return DecodeMetrics(
        prompt_len=prompt_len,
        gen_tokens=gen_tokens,
        batch_size=batch_size,
        latency_ms=latency_ms,
        tokens_per_sec=tokens_per_sec,
        throughput_tokens_s=tokens_per_sec,
        achieved_gbw=achieved_gbw,
        memory_bw_util=bw_util,
        kv_cache_bytes=kv_cache_bytes,
    )


@dataclass
class MoEDecodeMetrics:
    """Performance metrics for Mixture-of-Experts decode step."""

    batch_size: int
    num_experts: int
    top_k: int
    embed_dim: int
    expert_hidden_dim: int
    latency_ms: float
    tokens_per_sec: float
    expected_loaded_experts: float
    total_params: int
    active_params: int
    achieved_gbw: float
    memory_bw_util: float
    arithmetic_intensity: float


# build_moe's experts are two-matrix SiLU MLPs, not SwiGLU (estimate_moe's default).
# Pass this to estimate_moe so the byte count, and so the roofline bound, matches.
MOE_EXPERT_TYPE = "mlp"


def build_moe(
    embed_dim: int, expert_hidden_dim: int, num_experts: int, top_k: int, device: Any = None
) -> Any:
    """A top-k routed mixture-of-experts layer (router + SiLU MLP experts).

    Routing never reads a value back to the host, so the layer runs without
    device syncs and compiles to a single graph.  Token copies are sorted by
    expert and run through ``torch._grouped_mm``, which reads only the weights
    of experts that received tokens.  Where that operator is missing or does
    not support the device, each copy runs a batched matmul against its
    expert's gathered weights instead.

    Estimate it with ``estimate_moe(..., expert_type=MOE_EXPERT_TYPE)``.
    """
    import torch
    import torch.nn.functional as F
    from torch import nn

    def grouped_mm_works() -> bool:
        if not hasattr(torch, "_grouped_mm"):
            return False
        try:
            a = torch.zeros(2, 4, device=device)
            b = torch.zeros(2, 4, 4, device=device)
            offs = torch.tensor([1, 2], dtype=torch.int32, device=device)
            torch._grouped_mm(a, b, offs=offs)
        except (RuntimeError, NotImplementedError, TypeError):
            return False
        return True

    class SyntheticMoE(nn.Module):
        def __init__(self, d: int, h: int, e: int, k: int, grouped: bool):
            super().__init__()
            self.router = nn.Linear(d, e, bias=False)
            # Stacked expert weights in nn.Linear layout: (experts, out, in).
            self.w_in = nn.Parameter(torch.empty(e, h, d))
            self.w_out = nn.Parameter(torch.empty(e, d, h))
            for w in (self.w_in, self.w_out):
                for expert in w:
                    nn.init.kaiming_uniform_(expert, a=5**0.5)  # nn.Linear's default
            self.k = k
            self.grouped = grouped

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            b, s, d = x.shape
            x_flat = x.reshape(-1, d)
            logits = self.router(x_flat)
            weights, indices = torch.topk(F.softmax(logits, dim=-1), self.k, dim=-1)
            expert_idx = indices.reshape(-1)  # one entry per (token, slot) copy
            gates = weights.reshape(-1, 1)
            if self.grouped:
                # Sort the copies by expert; offs[e] is where expert e's rows end.
                order = torch.argsort(expert_idx)
                counts = torch.zeros(
                    self.w_in.shape[0], dtype=torch.int32, device=x.device
                ).scatter_add_(0, expert_idx, torch.ones_like(expert_idx, dtype=torch.int32))
                offs = torch.cumsum(counts, 0, dtype=torch.int32)
                token = order // self.k
                hidden = F.silu(
                    torch._grouped_mm(x_flat[token], self.w_in.transpose(1, 2), offs=offs)
                )
                y = torch._grouped_mm(hidden, self.w_out.transpose(1, 2), offs=offs)
                y = y * gates[order]
            else:
                token = torch.arange(x_flat.shape[0], device=x.device).repeat_interleave(self.k)
                w_in = self.w_in.index_select(0, expert_idx)
                w_out = self.w_out.index_select(0, expert_idx)
                hidden = F.silu(torch.bmm(w_in, x_flat[token].unsqueeze(-1)))
                y = torch.bmm(w_out, hidden).squeeze(-1) * gates
            return torch.zeros_like(x_flat).index_add_(0, token, y).view(b, s, d)

    module = SyntheticMoE(
        embed_dim, expert_hidden_dim, num_experts, top_k, grouped=grouped_mm_works()
    )
    return module.to(device).eval()


def benchmark_moe_decode(
    batch_size: int = 1,
    embed_dim: int = 1024,
    expert_hidden_dim: int = 2048,
    num_experts: int = 8,
    top_k: int = 2,
    warmup: int = 3,
    repeats: int = 10,
    hardware: HardwareSpec | None = None,
) -> MoEDecodeMetrics:
    """Benchmark a single token decode step across an MoE layer."""
    import torch

    model = build_moe(embed_dim, expert_hidden_dim, num_experts, top_k)
    x = torch.randn(batch_size, 1, embed_dim)

    with torch.no_grad():
        latency_ms = _median_ms(lambda: model(x), warmup, repeats)

    tokens_per_sec = (batch_size / (latency_ms / 1e3)) if latency_ms > 0 else 0.0

    moe_est = estimate_moe(
        batch_size=batch_size,
        seq_len=1,
        embed_dim=embed_dim,
        expert_hidden_dim=expert_hidden_dim,
        num_experts=num_experts,
        top_k=top_k,
        expert_type=MOE_EXPERT_TYPE,
        dtype_bytes=4,
        is_decode=True,
    )

    achieved_gbw = (moe_est.total_bytes / (latency_ms / 1e3)) / 1e9 if latency_ms > 0 else 0.0
    if hardware is None:
        hardware, _ = detect_hardware(device="cpu")  # the models run on CPU tensors
    bw_util = (
        (achieved_gbw * 1e9) / hardware.memory_bandwidth if hardware.memory_bandwidth > 0 else 0.0
    )

    return MoEDecodeMetrics(
        batch_size=batch_size,
        num_experts=num_experts,
        top_k=top_k,
        embed_dim=embed_dim,
        expert_hidden_dim=expert_hidden_dim,
        latency_ms=latency_ms,
        tokens_per_sec=tokens_per_sec,
        expected_loaded_experts=moe_est.expected_loaded_experts,
        total_params=moe_est.total_parameters,
        active_params=moe_est.active_parameters,
        achieved_gbw=achieved_gbw,
        memory_bw_util=bw_util,
        arithmetic_intensity=moe_est.arithmetic_intensity,
    )


@dataclass
class SpeculativeDecodeMetrics:
    """Performance metrics for speculative decoding execution."""

    gamma: int
    acceptance_rate: float
    expected_tokens_per_step: float
    draft_latency_ms: float
    verify_latency_ms: float
    spec_step_latency_ms: float
    effective_ms_per_token: float
    baseline_ms_per_token: float
    speedup: float
    breakeven_acceptance_rate: float


def benchmark_speculative_decoding(
    gamma: int = 4,
    acceptance_rate: float = 0.7,
    batch_size: int = 1,
    target_embed_dim: int = 1024,
    draft_embed_dim: int = 512,
    prompt_len: int = 128,
    warmup: int = 3,
    repeats: int = 10,
) -> SpeculativeDecodeMetrics:
    """Benchmark empirical latency of speculative decode cycle vs baseline autoregressive decode."""
    import torch

    draft_head_dim = draft_embed_dim // 8
    q_draft = torch.randn(batch_size, 8, 1, draft_head_dim)
    k_draft = torch.randn(batch_size, 8, prompt_len, draft_head_dim)
    v_draft = torch.randn(batch_size, 8, prompt_len, draft_head_dim)

    target_head_dim = target_embed_dim // 8
    q_verify = torch.randn(batch_size, 8, gamma + 1, target_head_dim)
    k_verify = torch.randn(batch_size, 8, prompt_len + gamma + 1, target_head_dim)
    v_verify = torch.randn(batch_size, 8, prompt_len + gamma + 1, target_head_dim)

    q_target = torch.randn(batch_size, 8, 1, target_head_dim)
    k_target = torch.randn(batch_size, 8, prompt_len, target_head_dim)
    v_target = torch.randn(batch_size, 8, prompt_len, target_head_dim)

    sdpa = torch.nn.functional.scaled_dot_product_attention

    def draft() -> Any:
        out = None
        for _ in range(gamma):
            out = sdpa(q_draft, k_draft, v_draft)
        return out

    draft_ms = _median_ms(draft, warmup, repeats)
    verify_ms = _median_ms(lambda: sdpa(q_verify, k_verify, v_verify), warmup, repeats)
    baseline_ms = _median_ms(lambda: sdpa(q_target, k_target, v_target), warmup, repeats)

    spec_step_ms = draft_ms + verify_ms

    from neural_cost.estimate.decoding import _expected_speculative_tokens, _find_breakeven_alpha

    e_tokens = _expected_speculative_tokens(gamma, acceptance_rate)
    eff_ms_per_token = spec_step_ms / e_tokens if e_tokens > 0 else float("inf")
    speedup = baseline_ms / eff_ms_per_token if eff_ms_per_token > 0 else 0.0

    ratio = spec_step_ms / baseline_ms if baseline_ms > 0 else float("inf")
    breakeven_alpha = _find_breakeven_alpha(gamma, ratio)

    return SpeculativeDecodeMetrics(
        gamma=gamma,
        acceptance_rate=acceptance_rate,
        expected_tokens_per_step=e_tokens,
        draft_latency_ms=draft_ms,
        verify_latency_ms=verify_ms,
        spec_step_latency_ms=spec_step_ms,
        effective_ms_per_token=eff_ms_per_token,
        baseline_ms_per_token=baseline_ms,
        speedup=speedup,
        breakeven_acceptance_rate=breakeven_alpha,
    )


@dataclass
class PagedAttentionMetrics:
    """Benchmark metrics for PagedAttention execution."""

    batch_size: int
    context_len: int
    block_size: int
    allocated_kv_bytes: int
    compulsory_kv_bytes: int
    fragmentation_bytes: int
    fragmentation_ratio: float
    total_blocks: int
    latency_ms: float
    achieved_gbw: float
    memory_bw_util: float


def benchmark_paged_attention(
    batch_size: int = 1,
    context_len: int = 512,
    embed_dim: int = 1024,
    num_heads: int = 8,
    num_kv_heads: int | None = None,
    block_size: int = 16,
    num_layers: int = 4,
    warmup: int = 3,
    repeats: int = 10,
    hardware: HardwareSpec | None = None,
) -> PagedAttentionMetrics:
    """Benchmark empirical latency and memory traffic of a PagedAttention decode step."""

    head_dim = embed_dim // num_heads
    kv_heads = num_heads if num_kv_heads is None else int(num_kv_heads)

    run, kernel_bytes = _sdpa_layers(
        batch_size, num_heads, 1, context_len, head_dim, num_layers, kv_heads=kv_heads
    )
    latency_ms = _median_ms(run, warmup, repeats)

    paged_est = estimate_paged_attention(
        batch_size=batch_size,
        context_lens=context_len,
        embed_dim=embed_dim,
        num_heads=num_heads,
        num_kv_heads=kv_heads,
        block_size=block_size,
        num_layers=num_layers,
        dtype_bytes=4,
    )

    # Bandwidth uses bytes the timed dense kernel moves; paged_est describes
    # the paged layout (allocated blocks, fragmentation) and is reported as such.
    achieved_gbw = (kernel_bytes / (latency_ms / 1e3)) / 1e9 if latency_ms > 0 else 0.0
    if hardware is None:
        hardware, _ = detect_hardware(device="cpu")  # the models run on CPU tensors
    bw_util = (
        (achieved_gbw * 1e9) / hardware.memory_bandwidth if hardware.memory_bandwidth > 0 else 0.0
    )

    return PagedAttentionMetrics(
        batch_size=batch_size,
        context_len=context_len,
        block_size=block_size,
        allocated_kv_bytes=paged_est.allocated_kv_bytes,
        compulsory_kv_bytes=paged_est.compulsory_kv_bytes,
        fragmentation_bytes=paged_est.fragmentation_bytes,
        fragmentation_ratio=paged_est.fragmentation_ratio,
        total_blocks=paged_est.total_blocks,
        latency_ms=latency_ms,
        achieved_gbw=achieved_gbw,
        memory_bw_util=bw_util,
    )


def main() -> None:
    """``llm_bench.py [args]`` is ``run.py --suites llm [args]``."""
    from benchmarks.run import main as run_main

    raise SystemExit(run_main(["--suites", "llm", *sys.argv[1:]]))


if __name__ == "__main__":
    main()
