"""LLM serving kernels: prefill, KV-cache decode, paged attention, MoE and speculative decoding.

Each workload is one timed call, so its latency, roofline columns and
throughput mean the same thing as in every other suite:

* ``prefill L=…``: attention over an L-token prompt for every layer
  (throughput = prompt tokens/s, i.e. the time to first token);
* ``decode L=…``: one generated token attending to an L-token KV cache in
  every layer (throughput = tokens/s);
* ``paged-decode L=…``: the same step, reported with the paged-KV layout
  (allocated blocks, fragmentation) in ``extra``;
* ``moe-decode``: one token through a top-2-of-8 mixture-of-experts layer;
* ``spec-draft`` / ``spec-verify`` / ``spec-target``: the three kernels of a
  speculative decoding step.  The group summary combines them into the
  expected speedup and break-even acceptance rate.  The target is a deep,
  wide model over a long context, so its decode step is memory-bound and
  much more expensive than a draft step (about 1:30 in KV bytes); with a
  draft as costly as the target, speculation could never win.

Only the projections-free attention and MoE kernels run, so the FLOP and byte
counts are exactly what is timed.  PyTorch only.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from benchmarks.harness import (
    OK,
    VARIANTS,
    Case,
    Result,
    Summary,
    error_result,
    measure,
)
from benchmarks.suites import Context, release_memory

SUITE = "llm"

EMBED_DIM = 1024
NUM_HEADS = 8
NUM_LAYERS = 4
BLOCK_SIZE = 16
BATCH = 1
MOE = {"experts": 8, "top_k": 2, "hidden": 2048}
SPECULATIVE = {
    "gamma": 4,
    "acceptance_rate": 0.7,
    "prompt_len": 1024,
    # Target: EMBED_DIM wide, ``target_layers`` deep; its KV cache (64 MiB at
    # fp32) is larger than any on-chip cache, so a decode step is memory-bound.
    "target_layers": 8,
    # Draft: one narrow layer, ~1/32 of the target's KV bytes per step.
    "draft_layers": 1,
    "draft_embed_dim": 256,
}
PROMPT_LENGTHS = (128, 512, 2048)
QUICK_PROMPT_LENGTHS = (128, 512)


def _workloads(quick: bool) -> list[tuple[str, dict[str, Any]]]:
    lengths = QUICK_PROMPT_LENGTHS if quick else PROMPT_LENGTHS
    out: list[tuple[str, dict[str, Any]]] = []
    for length in lengths:
        out.append((f"prefill L={length}", {"kind": "prefill", "prompt_len": length}))
        out.append((f"decode L={length}", {"kind": "decode", "prompt_len": length}))
        out.append((f"paged-decode L={length}", {"kind": "paged", "prompt_len": length}))
    out.append(("moe-decode", {"kind": "moe"}))
    length, gamma = SPECULATIVE["prompt_len"], SPECULATIVE["gamma"]
    for kind in ("draft", "verify", "target"):
        out.append((f"spec-{kind} L={length} gamma={gamma}", {"kind": f"spec-{kind}"}))
    return out


def plan(ctx: Context) -> list[Case]:
    return [
        Case(SUITE, ctx.framework, ctx.device, name, variant, BATCH, {**params, "scale": None})
        for name, params in _workloads(ctx.config.quick)
        for variant in VARIANTS
    ]


def _attention_cost(batch: int, heads: int, q_len: int, kv_len: int, head_dim: int, calls: int):
    """FLOPs and bytes of ``calls`` fp32 ``scaled_dot_product_attention`` calls."""
    from neural_cost import CostEstimate

    q = batch * heads * q_len * head_dim
    kv = batch * heads * kv_len * head_dim
    return CostEstimate(
        flops=4 * batch * heads * q_len * kv_len * head_dim * calls,
        read_bytes=(q + 2 * kv) * 4 * calls,
        write_bytes=q * 4 * calls,
        operations=calls,
    )


def _attention_calls(
    device: Any, batch: int, heads: int, q_len: int, kv_len: int, head_dim: int, calls: int
):
    """``calls`` attention calls, each on its own q/k/v, as ``(fn, args, cost)``.

    The tensors are passed as arguments, so the adapter sees the device and
    synchronises it, and every call's output is returned, so a compiler cannot
    drop all but the last call as dead code.
    """
    import torch

    tensors = []
    for _ in range(calls):
        tensors += [
            torch.randn(batch, heads, q_len, head_dim, device=device),
            torch.randn(batch, heads, kv_len, head_dim, device=device),
            torch.randn(batch, heads, kv_len, head_dim, device=device),
        ]

    def attention(*qkv: Any) -> tuple:
        sdpa = torch.nn.functional.scaled_dot_product_attention
        return tuple(sdpa(qkv[i], qkv[i + 1], qkv[i + 2]) for i in range(0, len(qkv), 3))

    return attention, tuple(tensors), _attention_cost(batch, heads, q_len, kv_len, head_dim, calls)


def _build(ctx: Context, params: dict[str, Any]) -> tuple[Any, tuple, Any, float, dict[str, Any]]:
    """(callable, its tensor arguments, cost, items per call, extra) for one workload."""
    import torch

    from neural_cost import CostEstimate, estimate_moe, estimate_paged_attention

    device = ctx.torch_device
    kind = params["kind"]
    head_dim = EMBED_DIM // NUM_HEADS
    if kind == "prefill":
        length = params["prompt_len"]
        fn, args, cost = _attention_calls(
            device, BATCH, NUM_HEADS, length, length, head_dim, NUM_LAYERS
        )
        return fn, args, cost, BATCH * length, {"layers": NUM_LAYERS, "embed_dim": EMBED_DIM}
    if kind in ("decode", "paged"):
        length = params["prompt_len"]
        fn, args, cost = _attention_calls(device, BATCH, NUM_HEADS, 1, length, head_dim, NUM_LAYERS)
        extra = {
            "layers": NUM_LAYERS,
            "embed_dim": EMBED_DIM,
            "kv_cache_bytes": 2 * BATCH * length * EMBED_DIM * 4 * NUM_LAYERS,
        }
        if kind == "paged":
            paged = estimate_paged_attention(
                batch_size=BATCH,
                context_lens=length,
                embed_dim=EMBED_DIM,
                num_heads=NUM_HEADS,
                num_kv_heads=NUM_HEADS,
                block_size=BLOCK_SIZE,
                num_layers=NUM_LAYERS,
                dtype_bytes=4,
            )
            extra |= {
                "block_size": BLOCK_SIZE,
                "allocated_kv_bytes": paged.allocated_kv_bytes,
                "compulsory_kv_bytes": paged.compulsory_kv_bytes,
                "fragmentation_ratio": paged.fragmentation_ratio,
                "total_blocks": paged.total_blocks,
            }
        return fn, args, cost, BATCH, extra
    if kind == "moe":
        from benchmarks.llm_bench import MOE_EXPERT_TYPE, build_moe

        model = build_moe(EMBED_DIM, MOE["hidden"], MOE["experts"], MOE["top_k"], device=device)
        x = torch.randn(BATCH, 1, EMBED_DIM, device=device)
        est = estimate_moe(
            batch_size=BATCH,
            seq_len=1,
            embed_dim=EMBED_DIM,
            expert_hidden_dim=MOE["hidden"],
            num_experts=MOE["experts"],
            top_k=MOE["top_k"],
            expert_type=MOE_EXPERT_TYPE,
            dtype_bytes=4,
            is_decode=True,
        )
        cost = CostEstimate(
            flops=est.total_flops,
            read_bytes=est.total_bytes - est.token_write_bytes,
            write_bytes=est.token_write_bytes,
            operations=1,
        )

        def moe(tokens: Any) -> Any:
            with torch.no_grad():
                return model(tokens)

        return (
            moe,
            (x,),
            cost,
            BATCH,
            {
                "experts": MOE["experts"],
                "top_k": MOE["top_k"],
                "expected_loaded_experts": est.expected_loaded_experts,
                "active_parameters": est.active_parameters,
                "total_parameters": est.total_parameters,
            },
        )
    length, gamma = SPECULATIVE["prompt_len"], SPECULATIVE["gamma"]
    target_layers = SPECULATIVE["target_layers"]
    target = {"layers": target_layers, "embed_dim": EMBED_DIM}
    if kind == "spec-draft":
        draft_layers, draft_embed = SPECULATIVE["draft_layers"], SPECULATIVE["draft_embed_dim"]
        fn, args, cost = _attention_calls(
            device, BATCH, NUM_HEADS, 1, length, draft_embed // NUM_HEADS, gamma * draft_layers
        )
        extra = {"gamma": gamma, "layers": draft_layers, "embed_dim": draft_embed}
        return fn, args, cost, BATCH * gamma, extra
    if kind == "spec-verify":
        fn, args, cost = _attention_calls(
            device, BATCH, NUM_HEADS, gamma + 1, length + gamma + 1, head_dim, target_layers
        )
        return fn, args, cost, BATCH * (gamma + 1), {"gamma": gamma} | target
    fn, args, cost = _attention_calls(device, BATCH, NUM_HEADS, 1, length, head_dim, target_layers)
    return fn, args, cost, BATCH, target


def _speculative_summary(ctx: Context, results: list[Result]) -> Summary | None:
    """Speedup of draft-γ-then-verify over plain decoding, per variant."""
    from neural_cost.estimate.decoding import _expected_speculative_tokens, _find_breakeven_alpha

    gamma, alpha = SPECULATIVE["gamma"], SPECULATIVE["acceptance_rate"]
    metrics: dict[str, Any] = {"gamma": gamma, "acceptance_rate": alpha}
    for variant in VARIANTS:
        ms = {
            r.workload.split()[0]: r.latency_median_ms
            for r in results
            if r.variant == variant and r.status == OK and r.workload.startswith("spec-")
        }
        if len(ms) < 3:
            continue
        step = ms["spec-draft"] + ms["spec-verify"]
        tokens = _expected_speculative_tokens(gamma, alpha)
        per_token = step / tokens
        metrics[variant] = {
            # One draft step relative to one target step; speculation needs this
            # well below 1 to pay off.
            "draft_target_ratio": ms["spec-draft"] / gamma / ms["spec-target"],
            "speculative_step_ms": step,
            "effective_ms_per_token": per_token,
            "baseline_ms_per_token": ms["spec-target"],
            "speedup": ms["spec-target"] / per_token,
            "breakeven_acceptance_rate": _find_breakeven_alpha(gamma, step / ms["spec-target"]),
        }
    if not any(v in metrics for v in VARIANTS):
        return None
    return Summary(SUITE, ctx.framework, ctx.device, {"speculative_decoding": metrics})


def run(ctx: Context, cases: list[Case]) -> Iterator[Result | Summary]:
    import torch

    from neural_cost.adapters import TorchAdapter

    config = ctx.config
    adapter = TorchAdapter()
    results: list[Result] = []
    built: dict[str, Any] = {}
    for case in cases:
        try:
            if case.workload not in built:
                release_memory()
                built = {case.workload: _build(ctx, case.params)}
            fn, args, cost, items, extra = built[case.workload]
            target = fn if case.variant == "eager" else torch.compile(fn)
            result = measure(
                case,
                config,
                ctx.hardware,
                adapter,
                target,
                args,
                cost=cost,
                items=items,
                extra=extra,
            )
        except Exception as exc:  # noqa: BLE001
            result = error_result(case, config, exc)
        results.append(result)
        yield result
    summary = _speculative_summary(ctx, results)
    if summary is not None:
        yield summary
