"""Project a workload onto other hardware and batch sizes: ``neural-cost what-if``."""

from __future__ import annotations

import argparse
import copy
import inspect
import json
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from neural_cost.cli.profile_cmd import (
    add_architecture_arguments,
    apply_model_config,
    is_code_target,
    profile_architecture,
)

if TYPE_CHECKING:
    from neural_cost.operations import Operation
    from neural_cost.whatif import WhatIfReport


def _positive_ints(value: str) -> list[int]:
    try:
        sizes = [int(part) for part in value.split(",") if part.strip()]
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected batch sizes such as 1,8,32, got {value!r}")
    if not sizes or any(size <= 0 for size in sizes):
        raise argparse.ArgumentTypeError("batch sizes must be positive integers")
    return sizes


def _names(value: str) -> list[str]:
    names = [part.strip() for part in value.split(",") if part.strip()]
    if not names:
        raise argparse.ArgumentTypeError("name at least one device, e.g. A100,H100")
    return names


def register_whatif_parser(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    """Add the ``what-if`` command to the ``neural-cost`` parser."""
    from neural_cost.hardware_detect import hardware_preset_names

    parser = subparsers.add_parser(
        "what-if",
        help="Project the roofline bound onto other GPUs and batch sizes, without running.",
        description=(
            "Project a workload's roofline lower bound, regime and memory footprint onto "
            "other devices and batch sizes, from the published hardware tables and the "
            "analytical estimates; nothing runs on a GPU. The workload is code "
            "(script.py:build, traced once), a report saved with --save or report.save(), "
            "a Hugging Face model ID or config.json, or an architecture (--arch). The "
            "numbers are lower bounds, not predicted runtimes."
        ),
    )
    parser.add_argument(
        "model",
        nargs="?",
        default=None,
        help=(
            "script.py:build (or module:build) returning (fn, args); a saved report (.json); "
            "or a Hugging Face model ID or path to config.json. Omit it to use --arch. If "
            "build() takes a batch_size argument, it is re-traced at each batch size; "
            "otherwise the traced operations are rescaled."
        ),
    )
    parser.add_argument(
        "--hardware",
        type=_names,
        required=True,
        metavar="DEVICES",
        help=(
            "Comma-separated devices to compare, e.g. A100,H100,L4. "
            f"Known: {', '.join(hardware_preset_names())}."
        ),
    )
    parser.add_argument(
        "--batch-size",
        "-b",
        type=_positive_ints,
        default=None,
        metavar="SIZES",
        help=(
            "Comma-separated batch sizes, e.g. 1,8,32 (default: the batch as traced or "
            "saved; 1 for an architecture)."
        ),
    )
    parser.add_argument(
        "--precision",
        default=None,
        choices=["fp32", "tf32", "fp16", "bf16", "fp8", "int8", "int4"],
        help=(
            "Precision whose peak FLOP/s to use (default: the workload's element size, or "
            "--dtype for an architecture)."
        ),
    )
    parser.add_argument(
        "--framework",
        default=None,
        help="With script.py:build: adapter to use (torch, jax, tensorflow); default: inferred.",
    )
    parser.add_argument("--json", action="store_true", help="Output the projection as JSON.")
    add_architecture_arguments(parser, batch_size=False)
    parser.set_defaults(func=run_whatif)


def _leading_batch(inputs: tuple[Any, ...]) -> int | None:
    from neural_cost.api import _input_shapes

    shapes = _input_shapes(inputs)
    return shapes[0][0] if shapes and shapes[0] else None


def _code_projection(args: argparse.Namespace, target: str) -> WhatIfReport:
    """Trace ``target``'s (fn, args) (re-tracing per batch if build takes ``batch_size``)."""
    from neural_cost.adapters import get_adapter
    from neural_cost.api import infer_framework
    from neural_cost.cli.helpers import load_target
    from neural_cost.whatif import what_if

    build = load_target(target)

    def unpack(built: Any) -> tuple[Any, tuple[Any, ...]]:
        if not isinstance(built, tuple) or len(built) not in (2, 3):
            raise TypeError(f"{target} must return (fn, args)")
        if len(built) == 3 and built[2]:
            raise TypeError(f"{target}: keyword arguments are not supported; close over them")
        inputs = built[1]
        return built[0], tuple(inputs) if isinstance(inputs, (list, tuple)) else (inputs,)

    try:
        takes_batch = "batch_size" in inspect.signature(build).parameters
    except (TypeError, ValueError):
        takes_batch = False
    function, inputs = unpack(build())
    adapter = get_adapter(args.framework or infer_framework(function, inputs))
    operations = tuple(adapter.operations(function, inputs))

    if takes_batch and args.batch_size is not None:

        def trace(batch: int) -> tuple[Operation, ...]:
            fn, batch_inputs = unpack(build(batch_size=batch))
            return tuple(adapter.operations(fn, batch_inputs))

        report = what_if(trace, args.hardware, args.batch_size, precision=args.precision)
    else:
        report = what_if(
            operations,
            args.hardware,
            args.batch_size,
            current_batch_size=_leading_batch(inputs),
            precision=args.precision,
        )
    return replace(report, coverage=adapter.coverage)


_ARCHITECTURE_MEMORY_NOTE = (
    "memory is the modeled resident footprint (weights, KV cache, activations); "
    "fits compares it with device memory."
)


def _architecture_projection(args: argparse.Namespace) -> WhatIfReport:
    """Re-run the analytical architecture profile at each batch size."""
    from neural_cost.whatif import WorkloadPoint, crossing_pair, project, resolve_hardware_list

    apply_model_config(args)
    sizes = args.batch_size or [1]
    precision = args.precision or args.dtype

    def evaluate(batch: int | None) -> WorkloadPoint:
        batch_args = copy.copy(args)
        batch_args.batch_size = batch or sizes[0]
        result = profile_architecture(batch_args)
        footprint = int(result["total_bytes"])
        return WorkloadPoint(
            batch_args.batch_size, result["flops"], result["total_bytes"], footprint, footprint
        )

    return project(
        evaluate,
        resolve_hardware_list(args.hardware, precision),
        sizes,
        crossing_batches=crossing_pair(sizes),
        precision=precision,
        method="architecture",
        notes=(_ARCHITECTURE_MEMORY_NOTE,),
    )


def _saved_projection(args: argparse.Namespace, path: str) -> WhatIfReport:
    from neural_cost.analysis import GapAnalysis
    from neural_cost.reports import load_report

    report = load_report(path)
    if not isinstance(report, GapAnalysis):
        raise TypeError(f"{path} holds a {type(report).__name__}; what-if needs a GapAnalysis")
    return report.what_if(args.hardware, args.batch_size, precision=args.precision)


def run_whatif(args: argparse.Namespace) -> int:
    """Run ``neural-cost what-if`` and return its exit status."""
    target = args.model_flag or args.model
    if is_code_target(target):
        report = _code_projection(args, target)
    elif target and target.endswith(".json") and _is_saved_report(target):
        report = _saved_projection(args, target)
    else:
        report = _architecture_projection(args)
    if args.json:
        print(json.dumps(report.to_dict(), indent=2, allow_nan=False))
    else:
        print(report.render())
    return 0


def _is_saved_report(path: str) -> bool:
    from neural_cost.reports import FORMAT

    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(data, dict) and data.get("format") == FORMAT
