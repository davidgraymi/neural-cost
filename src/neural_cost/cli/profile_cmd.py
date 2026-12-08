"""Model and architecture static profiling subcommand."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from neural_cost.cli.architectures import (
    profile_convnet,
    profile_mlp,
    profile_moe,
    profile_paged_attention,
    profile_ssm,
    profile_transformer,
)
from neural_cost.cli.helpers import (
    format_bytes,
    format_flops,
    parse_dtype_bytes,
    resolve_hardware,
)

if TYPE_CHECKING:
    from neural_cost.hub import HFModelConfig

#: ``--arch`` choice -> the function that profiles it.
ARCHITECTURES: dict[str, Callable[[argparse.Namespace, int], dict[str, Any]]] = {
    "transformer": profile_transformer,
    "moe": profile_moe,
    "paged-attention": profile_paged_attention,
    "mlp": profile_mlp,
    "convnet": profile_convnet,
    "ssm": profile_ssm,
    "mamba": profile_ssm,
}


def register_profile_parser(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    """Add the ``profile`` command to the ``neural-cost`` parser."""
    parser = subparsers.add_parser(
        "profile",
        help=(
            "Profile real code (script.py:build) against the roofline, or the theoretical "
            "compute, memory and roofline bounds of an architecture."
        ),
        description=(
            "With 'script.py:build' (or 'module:build'), call build() to get (fn, args), then "
            "trace, time and roofline-score fn(*args) like neural_cost.profile. Otherwise compute "
            "forward FLOPs, parameter count, KV cache/activations, arithmetic intensity and "
            "latency floors for an architecture (--arch) or a Hugging Face config."
        ),
    )
    _add_profile_arguments(parser)
    parser.set_defaults(func=run_profile)


def _add_profile_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "model",
        nargs="?",
        default=None,
        help=(
            "script.py:build (or module:build) of a zero-argument function returning "
            "(fn, args) to profile; or a Hugging Face model ID (e.g. "
            "'meta-llama/Meta-Llama-3-8B', 'hf:mistralai/Mistral-7B-v0.1') or path to "
            "config.json for a static profile."
        ),
    )
    add_architecture_arguments(parser)
    _add_profile_options(parser)


def add_architecture_arguments(parser: argparse.ArgumentParser, *, batch_size: bool = True) -> None:
    """Add the options that describe an architecture (``--arch``, ``--model`` and dimensions).

    Args:
        parser: The command's parser.
        batch_size: Also add ``--batch-size`` as a single integer.
    """
    parser.add_argument(
        "--model",
        "-m",
        type=str,
        default=None,
        dest="model_flag",
        help="Hugging Face model ID or path to config.json.",
    )
    parser.add_argument(
        "--arch",
        choices=list(ARCHITECTURES),
        default=None,
        help="Architecture family to profile (default: transformer or inferred from model).",
    )
    # General dimensions
    if batch_size:
        parser.add_argument(
            "--batch-size", "-b", type=int, default=1, help="Batch size (default: 1)."
        )
    parser.add_argument(
        "--seq-len", "-s", type=int, default=2048, help="Sequence length (default: 2048)."
    )
    parser.add_argument(
        "--embed-dim",
        "-d",
        type=int,
        default=4096,
        help="Hidden/embedding dimension (default: 4096).",
    )
    parser.add_argument(
        "--num-heads", type=int, default=32, help="Number of query attention heads (default: 32)."
    )
    parser.add_argument(
        "--num-kv-heads",
        type=int,
        default=None,
        help="Number of KV heads for GQA/MQA (default: same as num-heads).",
    )
    parser.add_argument(
        "--num-layers",
        "-l",
        type=int,
        default=32,
        help="Number of transformer layers (default: 32).",
    )
    parser.add_argument(
        "--intermediate-dim",
        type=int,
        default=None,
        help="FFN/MLP intermediate dimension (default: ~8/3 * embed_dim for SwiGLU or 4 * embed_dim).",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default=None,
        choices=["fp32", "fp16", "bf16", "int8", "fp8", "int4"],
        help="Data precision (default: fp16 or inferred from model).",
    )

    # MoE specific
    parser.add_argument(
        "--num-experts", type=int, default=8, help="Total number of experts in MoE (default: 8)."
    )
    parser.add_argument(
        "--top-k", type=int, default=2, help="Number of active experts per token (default: 2)."
    )
    parser.add_argument(
        "--expert-hidden-dim", type=int, default=None, help="MoE expert hidden dimension."
    )
    parser.add_argument(
        "--expert-type",
        choices=["swiglu", "mlp"],
        default="swiglu",
        help="MoE expert FFN structure.",
    )
    parser.add_argument(
        "--decode", action="store_true", help="Profile token-by-token autoregressive decode step."
    )

    # PagedAttention specific
    parser.add_argument(
        "--block-size",
        type=int,
        default=16,
        help="PagedAttention block size in tokens (default: 16).",
    )
    parser.add_argument(
        "--max-model-len",
        type=int,
        default=None,
        help="Max sequence length for contiguous reservation comparison.",
    )
    parser.add_argument(
        "--shared-prefix-tokens",
        type=int,
        default=0,
        help="Number of shared prompt tokens for prefix caching.",
    )

    # State Space Model (SSM / Mamba) specific
    parser.add_argument(
        "--state-dim",
        type=int,
        default=16,
        help="SSM recurrent state dimension N (default: 16).",
    )
    parser.add_argument(
        "--expand-factor",
        type=int,
        default=2,
        help="SSM hidden expansion factor E (default: 2).",
    )
    parser.add_argument(
        "--conv-kernel-size",
        type=int,
        default=4,
        help="SSM 1D depthwise convolution filter width (default: 4).",
    )

    # MLP / Convnet specific
    parser.add_argument(
        "--in-features", type=int, default=1024, help="Input feature dimension for MLP."
    )
    parser.add_argument(
        "--out-features", type=int, default=1024, help="Output feature dimension for MLP."
    )
    parser.add_argument("--in-channels", type=int, default=3, help="Input channels for ConvNet.")
    parser.add_argument("--out-channels", type=int, default=64, help="Output channels for ConvNet.")
    parser.add_argument("--height", type=int, default=224, help="Image height for ConvNet.")
    parser.add_argument("--width", type=int, default=224, help="Image width for ConvNet.")
    parser.add_argument("--kernel-size", type=int, default=3, help="Kernel size for ConvNet.")

    # Quantization
    parser.add_argument(
        "--quantization",
        "-q",
        type=str,
        default=None,
        choices=["w4a16_awq", "w4a16_gptq", "w8a16", "w8a8_fp8", "w8a8_int8", "w4a4_fp4"],
        help="Quantization scheme (e.g. w4a16_awq, w8a8_fp8). Models weight compression and dequantization tax.",
    )

    # Training & Checkpointing
    parser.add_argument(
        "--checkpointing",
        type=str,
        default=None,
        choices=["none", "full", "selective"],
        help="Activation checkpointing policy (none, full, selective) for training memory modeling.",
    )
    parser.add_argument(
        "--training",
        action="store_true",
        help="Model training pass (forward + backward + Adam moments) instead of inference only.",
    )


def _add_profile_options(parser: argparse.ArgumentParser) -> None:
    # Kernel launch floor
    parser.add_argument(
        "--num-kernels",
        type=int,
        default=None,
        help="Number of dispatched kernels to model host CPU launch overhead floor.",
    )
    parser.add_argument(
        "--launch-overhead-us",
        type=float,
        default=5.0,
        help="Host CPU launch overhead per kernel in microseconds (default: 5.0 us).",
    )

    # Hardware & output
    parser.add_argument(
        "--peak-flops", type=float, default=None, help="Target peak FLOP/s override."
    )
    parser.add_argument(
        "--memory-bandwidth",
        type=float,
        default=None,
        help="Target memory bandwidth in bytes/s override.",
    )
    parser.add_argument("--device-name", type=str, default=None, help="Target device name label.")
    parser.add_argument(
        "--no-bench",
        action="store_true",
        help="Skip live STREAM memory benchmark if detecting hardware.",
    )
    parser.add_argument("--json", action="store_true", help="Output profile report as JSON.")

    # Real code (script.py:build)
    parser.add_argument(
        "--framework",
        default=None,
        help="With script.py:build: adapter to use (torch, jax, tensorflow); default: inferred.",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=10,
        help="With script.py:build: untimed calls before timing (default: 10).",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=30,
        help="With script.py:build: timed samples (default: 30).",
    )
    parser.add_argument(
        "--min-sample-seconds",
        type=float,
        default=None,
        help=(
            "With script.py:build: time back-to-back calls until each sample lasts this long "
            "(e.g. 1e-3), to amortize device sync for short calls."
        ),
    )
    parser.add_argument(
        "--save",
        default=None,
        metavar="PATH",
        help="With script.py:build: also save the report as JSON for 'neural-cost diff'.",
    )
    parser.add_argument(
        "--top",
        type=int,
        default=5,
        help="With script.py:build: operations in the report's table (default: 5; 0 hides it).",
    )
    parser.add_argument(
        "--plot",
        type=str,
        default=None,
        help="Export publication-quality vector SVG roofline diagram to file path.",
    )
    parser.add_argument(
        "--plot-theme",
        type=str,
        default="dark",
        choices=["dark", "light"],
        help="Color theme for SVG plot: 'dark' or 'light' (default: dark).",
    )


def is_code_target(value: str | None) -> bool:
    """Whether ``value`` names code (``script.py:build``) rather than a model or config."""
    if not value or value.startswith("hf:"):
        return False
    module_ref, sep, attribute = value.rpartition(":")
    return bool(sep and module_ref and attribute.isidentifier())


def run_code_profile(args: argparse.Namespace, target: str) -> int:
    """Profile the ``(fn, args)`` that ``target``'s factory returns."""
    from neural_cost.api import profile
    from neural_cost.cli.helpers import load_target

    built = load_target(target)()
    if not isinstance(built, tuple) or len(built) not in (2, 3):
        raise TypeError(
            f"{target} must return (fn, args), got {type(built).__name__}; e.g. return model, (x,)"
        )
    if len(built) == 3 and built[2]:
        raise TypeError(f"{target}: keyword arguments are not supported; close over them")
    function, inputs = built[0], built[1]
    inputs = tuple(inputs) if isinstance(inputs, (list, tuple)) else (inputs,)
    hardware = None
    if args.peak_flops is not None and args.memory_bandwidth is not None:
        hardware, _ = resolve_hardware(
            peak_flops=args.peak_flops,
            memory_bandwidth=args.memory_bandwidth,
            device_name=args.device_name,
        )
    elif args.peak_flops is not None or args.memory_bandwidth is not None:
        raise ValueError("with script.py:build, pass both --peak-flops and --memory-bandwidth")
    report = profile(
        function,
        *inputs,
        adapter=args.framework,
        hardware=hardware,
        warmup=args.warmup,
        repeats=args.repeats,
        min_sample_seconds=args.min_sample_seconds,
        benchmark_memory=not args.no_bench,
    )
    if args.save:
        report.save(args.save)
    if args.json:
        print(json.dumps(report.to_dict(), indent=2, allow_nan=False))
    else:
        print(report.render(top=args.top))
        if args.save:
            print(f"saved: {args.save}")
    return 0


def apply_model_config(args: argparse.Namespace) -> HFModelConfig | None:
    """Load ``args.model`` (a Hugging Face ID or config.json) onto ``args`` and set defaults.

    Args:
        args: Parsed architecture arguments. ``model_flag`` or ``model`` names
            the model; without one, ``--arch`` defaults to transformer.

    Returns:
        The model's config, or ``None`` when no model was named.
    """
    target_model = getattr(args, "model_flag", None) or args.model
    if not target_model:
        if args.arch is None:
            args.arch = "transformer"
        if args.dtype is None:
            args.dtype = "fp16"
        return None

    from neural_cost.hub import from_huggingface

    hf_cfg = from_huggingface(target_model)
    if args.arch is None:
        args.arch = hf_cfg.architecture
    args.embed_dim = hf_cfg.embed_dim
    args.num_layers = hf_cfg.num_layers
    args.num_heads = hf_cfg.num_heads
    args.num_kv_heads = hf_cfg.num_kv_heads
    args.intermediate_dim = hf_cfg.intermediate_dim
    if hf_cfg.num_experts is not None:
        args.num_experts = hf_cfg.num_experts
        args.expert_hidden_dim = hf_cfg.intermediate_dim
    if hf_cfg.top_k is not None:
        args.top_k = hf_cfg.top_k
    if hf_cfg.state_dim is not None:
        args.state_dim = hf_cfg.state_dim
    if hf_cfg.expand_factor is not None:
        args.expand_factor = hf_cfg.expand_factor
    if hf_cfg.conv_kernel_size is not None:
        args.conv_kernel_size = hf_cfg.conv_kernel_size
    if args.dtype is None:
        args.dtype = (
            hf_cfg.dtype
            if hf_cfg.dtype in ["fp32", "fp16", "bf16", "int8", "fp8", "int4"]
            else "fp16"
        )
    return hf_cfg


def profile_architecture(args: argparse.Namespace) -> dict[str, Any]:
    """The static profile of ``args.arch`` at ``args.batch_size``, from ``architectures``.

    Args:
        args: Parsed architecture arguments, after ``apply_model_config``.

    Returns:
        The profile dict, with at least ``flops``, ``total_bytes`` and
        ``arithmetic_intensity``.

    Raises:
        ValueError: For an unknown architecture.
    """
    if args.arch not in ARCHITECTURES:
        raise ValueError(f"unknown architecture: {args.arch}")
    return ARCHITECTURES[args.arch](args, parse_dtype_bytes(args.dtype))


_MODEL_LOAD_ERRORS = (
    FileNotFoundError,
    PermissionError,
    ConnectionError,
    ValueError,
    RuntimeError,
    OSError,
)


def run_profile(args: argparse.Namespace) -> int:
    """Run ``neural-cost profile`` and return its exit status."""
    target_model = getattr(args, "model_flag", None) or args.model
    if is_code_target(target_model):
        return run_code_profile(args, target_model)
    try:
        hf_cfg = apply_model_config(args)
    except _MODEL_LOAD_ERRORS as e:
        sys.stderr.write(f"Error loading Hugging Face model '{target_model}': {e}\n")
        return 1

    # 1. Profile architecture
    if args.arch not in ARCHITECTURES:
        sys.stderr.write(f"Unknown architecture: {args.arch}\n")
        return 1
    res = profile_architecture(args)

    if hf_cfg:
        res["model_id"] = hf_cfg.model_id
        res["model_type"] = hf_cfg.model_type

    # 2. Hardware roofline analysis
    hw, _ = resolve_hardware(
        peak_flops=args.peak_flops,
        memory_bandwidth=args.memory_bandwidth,
        device_name=args.device_name,
        benchmark_memory=not args.no_bench,
    )

    flops = res["flops"]
    total_bytes = res["total_bytes"]
    ai = res["arithmetic_intensity"]

    compute_sec = flops / hw.peak_flops if hw.peak_flops > 0 else 0.0
    bandwidth_sec = total_bytes / hw.memory_bandwidth if hw.memory_bandwidth > 0 else 0.0
    lower_bound_sec = max(compute_sec, bandwidth_sec)
    bottleneck = "compute" if ai >= hw.ridge_point else "memory"

    res["hardware"] = {
        "name": hw.device_name,
        "peak_flops": hw.peak_flops,
        "memory_bandwidth": hw.memory_bandwidth,
        "ridge_point": hw.ridge_point,
    }
    res["roofline"] = {
        "lower_bound_seconds": lower_bound_sec,
        "lower_bound_ms": lower_bound_sec * 1e3,
        "compute_bound_seconds": compute_sec,
        "bandwidth_bound_seconds": bandwidth_sec,
        "bottleneck": bottleneck,
    }

    if getattr(args, "num_kernels", None) and args.num_kernels > 0:
        from neural_cost.analysis import analyze_kernel_launch_floor

        kl_analysis = analyze_kernel_launch_floor(
            num_kernels=args.num_kernels,
            model_arithmetic_floor_seconds=lower_bound_sec,
            launch_overhead_seconds=args.launch_overhead_us * 1e-6,
        )
        res["kernel_launch"] = {
            "num_kernels": kl_analysis.num_kernels,
            "total_launch_floor_ms": kl_analysis.total_launch_floor_seconds * 1e3,
            "effective_lower_bound_ms": kl_analysis.effective_lower_bound_seconds * 1e3,
            "is_launch_bound": kl_analysis.is_launch_bound,
            "cuda_graph_potential_speedup": kl_analysis.cuda_graph_potential_speedup,
        }

    # 3. Export SVG roofline diagram if requested
    if getattr(args, "plot", None):
        from neural_cost.plot import RooflinePoint, save_roofline_svg

        achieved_flops = flops / lower_bound_sec if lower_bound_sec > 0 else 0.0
        model_label = res.get("model_id") or args.arch.upper()
        label_text = f"{model_label} (b={args.batch_size}, s={args.seq_len})"

        point = RooflinePoint(
            arithmetic_intensity=ai,
            flops=achieved_flops,
            label=label_text,
            bottleneck=bottleneck,
            latency_ms=lower_bound_sec * 1e3,
        )
        saved_path = save_roofline_svg(
            filepath=args.plot,
            hardware=hw,
            points=point,
            theme=getattr(args, "plot_theme", "dark"),
        )
        res["plot_path"] = str(saved_path)

    if args.json:
        print(json.dumps(res, indent=2))
        return 0

    print("┌─ Neural Cost Static Profile ───────────────────────────────────────────────")
    if "model_id" in res:
        print(f"│  Model ID:            {res['model_id']} ({res['model_type']})")
    print(f"│  Architecture:        {res['architecture']} (dtype: {res['dtype']})")
    if "quantization" in res:
        print(f"│  Quantization:        {res['quantization']}")
        if res.get("dequant_flops", 0) > 0:
            print(f"│  Dequant ALU Tax:     {format_flops(res['dequant_flops'])}")
    if "total_parameters" in res:
        print(f"│  Total Parameters:    {res['total_parameters']:,}")
    if "active_parameters" in res:
        print(f"│  Active Parameters:   {res['active_parameters']:,}")
    print(f"│  Total Compute:       {format_flops(flops)} ({flops / 1e12:.3f} TFLOP)")
    print(f"│  DRAM Traffic:        {format_bytes(total_bytes)} ({total_bytes / 1e9:.3f} GB)")
    if "kv_cache_bytes" in res:
        print(f"│  KV Cache Footprint:  {format_bytes(res['kv_cache_bytes'])}")
    if "activation_bytes" in res:
        print(f"│  Activation Memory:   {format_bytes(res['activation_bytes'])}")
    if "checkpointing" in res:
        ck = res["checkpointing"]
        print(
            f"│  Checkpointing:       {ck['strategy'].upper()} ({ck['activation_savings_ratio']:.1%} memory saved)"
        )
        if ck.get("recompute_flops", 0) > 0:
            print(
                f"│  Recompute FLOPs:     {format_flops(ck['recompute_flops'])} (+{ck['compute_overhead_ratio']:.1%})"
            )
    if res.get("is_training"):
        print(f"│  Gradient Memory:     {format_bytes(res['gradient_bytes'])}")
        print(f"│  Optimizer Moments:   {format_bytes(res['optimizer_bytes'])}")
    if "state_bytes" in res:
        print(f"│  Recurrent State:     {format_bytes(res['state_bytes'])} (O(1) in seq_len)")
    if res.get("memory_savings_ratio_vs_transformer", 0.0) > 0:
        print(
            f"│  KV Elimination:      {res['memory_savings_ratio_vs_transformer']:.1%} savings vs Transformer KV ({format_bytes(res['equivalent_transformer_kv_bytes'])})"
        )
    if "fragmentation_ratio" in res:
        print(
            f"│  KV Fragmentation:    {res['fragmentation_ratio']:.1%} ({format_bytes(res['fragmentation_bytes'])})"
        )
        print(
            f"│  Paged VRAM Saved:    {res['memory_savings_ratio']:.1%} ({res['concurrency_multiplier']:.2f}x concurrency)"
        )
    print(f"│  Arithmetic Intensity:{ai:.2f} FLOP/byte")
    print("├─ Roofline Projection ──────────────────────────────────────────────────────")
    print(f"│  Target Device:       {hw.device_name}")
    print(f"│  Hardware Ridge:      {hw.ridge_point:.1f} FLOP/byte")
    print(f"│  Bottleneck Regime:   {bottleneck.upper()}-BOUND")
    print(f"│  Lower-Bound Latency: {lower_bound_sec * 1e3:.3f} ms")
    print(f"│    Compute bound:     {compute_sec * 1e3:.3f} ms")
    print(f"│    Bandwidth bound:   {bandwidth_sec * 1e3:.3f} ms")
    if "kernel_launch" in res:
        kl = res["kernel_launch"]
        print("├─ Kernel Launch Floor ──────────────────────────────────────────────────────")
        print(f"│  Dispatched Kernels:  {kl['num_kernels']}")
        print(f"│  Host Dispatch Floor: {kl['total_launch_floor_ms']:.3f} ms")
        print(
            f"│  Launch Bound:        {'YES (STARVED)' if kl['is_launch_bound'] else 'NO (HIDDEN)'}"
        )
        print(f"│  Effective Floor:     {kl['effective_lower_bound_ms']:.3f} ms")
        print(f"│  CUDA Graph Speedup:  {kl['cuda_graph_potential_speedup']:.2f}x")
    if "plot_path" in res:
        print(f"│  Roofline SVG Plot:   {res['plot_path']}")
    print("└────────────────────────────────────────────────────────────────────────────")
    return 0
