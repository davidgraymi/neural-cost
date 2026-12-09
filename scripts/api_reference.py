"""Generate the API reference pages in docs/reference/api/ from the public API.

    python scripts/api_reference.py          # rewrite the pages
    python scripts/api_reference.py --check  # exit 1 if a page is out of date

Each page lists its names as mkdocstrings directives (``::: neural_cost.name``); the
docs build renders them from the docstrings. tests/test_api_reference.py checks that
every name in ``neural_cost.__all__`` and ``neural_cost.adapters.__all__`` is on
exactly one page, so a new export fails CI until it is placed in ``PAGES``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

API_DIR = Path(__file__).resolve().parents[1] / "docs" / "reference" / "api"

# slug -> (title, description, intro, names). Names without a dot are in
# ``neural_cost``; ``adapters.X`` is ``neural_cost.adapters.X``.
PAGES: dict[str, tuple[str, str, str, list[str]]] = {
    "estimate-and-analyze": (
        "Estimate and analyze",
        "Describe a workload as operations, estimate its cost, and compare a measurement with the roofline.",
        (
            "The core workflow: operations in, a cost estimate and a gap analysis out. "
            "`profile` runs every step in one call."
        ),
        [
            "profile",
            "infer_framework",
            "Operation",
            "estimate_operations",
            "estimate_operation",
            "estimate_model",
            "CostEstimate",
            "estimate_fused_operations",
            "FusedCostEstimate",
            "analyze_gap",
            "GapAnalysis",
            "analyze_layers_gap",
            "LayerGapAnalysis",
            "device_mismatch",
            "Coverage",
            "save_report",
            "load_report",
            "read_report",
            "SavedReport",
            "diff_reports",
            "ReportDiff",
            "DiffRow",
            "estimate_conv",
            "estimate_conv2d",
            "attention_visible_pairs",
            "estimate_adamw_traffic",
        ],
    ),
    "adapters": (
        "Adapters",
        "Framework adapters that trace a model into operations and time it.",
        (
            "Each adapter needs its framework's extra. The "
            "[adapters reference](../adapters.md) summarizes what each one captures."
        ),
        [
            "adapters.FrameworkAdapter",
            "adapters.TorchAdapter",
            "adapters.TorchFxAdapter",
            "adapters.JaxAdapter",
            "adapters.TensorFlowAdapter",
            "adapters.available_adapters",
            "adapters.get_adapter",
        ],
    ),
    "measure": (
        "Measure",
        "Time functions, multi-stage pipelines and JAX platforms.",
        "Adapters' `benchmark` methods return the same `Measurement` as `benchmark`.",
        [
            "benchmark",
            "Measurement",
            "Pipeline",
            "Stage",
            "PipelineReport",
            "StageResult",
            "compare_backends",
            "BackendComparison",
            "BackendResult",
        ],
    ),
    "hardware": (
        "Hardware",
        "Describe, detect and measure the hardware a workload runs on, and project it onto other devices.",
        (
            "See also [Detect or measure hardware](../../how-to/hardware.md) and "
            "[Compare hardware and batch sizes before you run](../../how-to/what-if.md)."
        ),
        [
            "HardwareSpec",
            "CacheSpec",
            "detect_hardware",
            "DetectionResult",
            "measure_device",
            "normalize_device_type",
            "get_hardware_preset",
            "hardware_preset_names",
            "what_if",
            "WhatIfReport",
            "WhatIfRow",
            "RidgeCrossing",
            "scale_batch",
        ],
    ),
    "attribution-and-validation": (
        "Attribution and validation",
        "Split a gap into causes, check that adapters agree, and validate predictions.",
        "",
        [
            "attribute_gap",
            "GapAttribution",
            "GapComponent",
            "HardwareCalibration",
            "cross_check",
            "ConsistencyReport",
            "FrameworkCount",
            "flop_breakdown",
            "FlopBreakdown",
            "validate_lower_bound",
            "validate_predictor",
            "fit_cost_model",
            "CostModel",
            "run_validation_suite",
            "ValidationCase",
            "ValidationReport",
            "Workload",
        ],
    ),
    "memory": (
        "Memory",
        "Static memory bounds for inference and training, and activation checkpointing.",
        "",
        [
            "profile_model",
            "ModelProfile",
            "analyze_model_gap",
            "ModelGapAnalysis",
            "estimate_memory",
            "MemoryEstimate",
            "analyze_memory_gap",
            "MemoryGapAnalysis",
            "estimate_activation_checkpointing",
            "ActivationCheckpointingEstimate",
            "analyze_activation_checkpointing",
            "ActivationCheckpointingGapAnalysis",
            "CheckpointingStrategy",
        ],
    ),
    "llm-serving": (
        "LLM serving",
        "Analytical cost models for Mixture-of-Experts, speculative decoding, paged attention, continuous batching, state space models, quantization and kernel launches.",
        "See also [Model LLM serving costs](../../how-to/llm-serving.md).",
        [
            "estimate_moe",
            "MoECostEstimate",
            "analyze_moe_gap",
            "MoEGapAnalysis",
            "estimate_speculative_decoding",
            "SpeculativeCostEstimate",
            "analyze_speculative_decoding",
            "SpeculativeDecodingAnalysis",
            "acceptance_profile_from_lengths",
            "estimate_paged_attention",
            "PagedAttentionCostEstimate",
            "analyze_paged_attention_gap",
            "PagedAttentionGapAnalysis",
            "estimate_continuous_batch_iteration",
            "ContinuousBatchIterationEstimate",
            "analyze_continuous_batch_iteration",
            "ContinuousBatchGapAnalysis",
            "estimate_ssm",
            "SSMCostEstimate",
            "analyze_ssm_gap",
            "SSMGapAnalysis",
            "estimate_quantized_linear",
            "DequantizationCostEstimate",
            "analyze_quantization_gap",
            "QuantizationGapAnalysis",
            "QuantizationSpec",
            "PrecisionFormat",
            "get_quantization_preset",
            "get_precision_format",
            "QUANTIZATION_PRESETS",
            "PRECISION_FORMATS",
            "analyze_kernel_launch_floor",
            "KernelLaunchAnalysis",
        ],
    ),
    "distributed": (
        "Distributed training",
        "3D parallelism cost estimates and cluster topologies.",
        "See also [Model distributed training](../../how-to/distributed.md).",
        [
            "estimate_parallelism",
            "ParallelismCostEstimate",
            "analyze_distributed_gap",
            "DistributedGapAnalysis",
            "ClusterTopology",
            "InterconnectSpec",
            "get_interconnect_preset",
            "INTERCONNECT_PRESETS",
        ],
    ),
    "export": (
        "Export",
        "Send reports to Perfetto, TensorBoard, Weights & Biases and MLflow.",
        (
            "Each logger imports its library only when called. See "
            "[Export reports to other tools](../../how-to/export.md)."
        ),
        [
            "chrome_trace",
            "save_chrome_trace",
            "log_to_tensorboard",
            "log_to_wandb",
            "log_to_mlflow",
            "report_metrics",
            "report_tags",
            "write_artifacts",
            "roofline_figure",
        ],
    ),
    "huggingface-and-plots": (
        "Hugging Face and plots",
        "Read model configs from the Hugging Face Hub and draw roofline charts.",
        "See also [Profile Hugging Face models](../../how-to/huggingface.md).",
        [
            "from_huggingface",
            "HFModelConfig",
            "fetch_hf_config",
            "parse_hf_config",
            "RooflinePoint",
            "save_roofline_svg",
            "generate_roofline_svg",
        ],
    ),
}

#: Public names that are not API objects and get no entry.
UNDOCUMENTED = {"__version__"}


def identifier(name: str) -> str:
    """The full import path mkdocstrings resolves for a name in ``PAGES``."""
    return f"neural_cost.{name}"


def render(slug: str) -> str:
    """Return the Markdown for one API page."""
    title, description, intro, names = PAGES[slug]
    lines = [
        "---",
        f'title: "{title}"',
        f'description: "{description}"',
        "---",
        "",
        "<!-- Generated by scripts/api_reference.py. Do not edit by hand. -->",
        "",
    ]
    if intro:
        lines += [intro, ""]
    for name in names:
        lines += [f"::: {identifier(name)}", ""]
    return "\n".join(lines).rstrip() + "\n"


def render_index() -> str:
    """Return the Markdown for the API reference's landing page."""
    lines = [
        "---",
        'title: "Python API"',
        'description: "Every public class and function in neural_cost and neural_cost.adapters."',
        "---",
        "",
        "<!-- Generated by scripts/api_reference.py. Do not edit by hand. -->",
        "",
        "Everything below is importable from `neural_cost`, except the adapters, which are",
        "in `neural_cost.adapters`. Pages are generated from the docstrings.",
        "",
        "| Page | Contents |",
        "|---|---|",
    ]
    for slug, (title, description, _, _) in PAGES.items():
        lines.append(f"| [{title}]({slug}.md) | {description} |")
    return "\n".join(lines) + "\n"


def expected_files() -> dict[Path, str]:
    """Every generated file and its content."""
    files = {API_DIR / f"{slug}.md": render(slug) for slug in PAGES}
    files[API_DIR / "index.md"] = render_index()
    return files


def main(argv: list[str] | None = None) -> int:
    """Write the pages, or check them with ``--check``."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--check", action="store_true", help="Fail if a page is out of date.")
    check = parser.parse_args(argv).check
    files = expected_files()
    if check:
        stale = [p for p, text in files.items() if not p.exists() or p.read_text("utf-8") != text]
        for path in stale:
            print(f"{path} is out of date; run python scripts/api_reference.py", file=sys.stderr)
        return 1 if stale else 0
    API_DIR.mkdir(parents=True, exist_ok=True)
    for path, text in files.items():
        path.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
