#!/usr/bin/env python3
"""Run every neural-cost benchmark with one command.

    python benchmarks/run.py                 # everything, every device found
    python benchmarks/run.py --quick         # smaller grid, fewer repeats
    python benchmarks/run.py --suites models --frameworks torch jax --devices cpu mps
    python benchmarks/run.py --list          # print the plan, run nothing
    python benchmarks/run.py --report benchmarks/results/<machine>/<run>/results.json

``python -m benchmarks`` is the same command, and ``benchmarks.run_benchmarks()``
the same thing from Python.  Works from any directory on Linux, macOS and
Windows.  Results go to ``benchmarks/results/<machine>/<UTC time>-<commit>/``:

    results.json   run metadata + one row per case (schema in benchmarks/harness.py)
    results.csv    the same rows, flat
    REPORT.md      the same tables for every run, plus figures/ if matplotlib is installed
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
for _path in (REPO_ROOT, REPO_ROOT / "src"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from benchmarks.harness import DEVICES, FRAMEWORKS, SUITES, RunConfig


def _spec(text: str) -> tuple[str, tuple[float, float]]:
    try:
        device, peak, bandwidth = text.split(":")
        if device not in DEVICES:
            raise ValueError
        return device, (float(peak), float(bandwidth))
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"expected DEVICE:PEAK_FLOPS:BANDWIDTH with DEVICE in {DEVICES}, e.g. cuda:312e12:2.0e12"
        ) from None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run.py",
        description="Run every neural-cost benchmark on every available device.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    what = parser.add_argument_group("what to run")
    what.add_argument("--suites", nargs="+", choices=SUITES, default=list(SUITES))
    what.add_argument("--frameworks", nargs="+", choices=FRAMEWORKS, default=list(FRAMEWORKS))
    what.add_argument(
        "--devices",
        nargs="+",
        choices=DEVICES,
        default=None,
        help="default: every device an installed framework can use",
    )
    what.add_argument("--quick", action="store_true", help="smaller grid, 5 warmup / 15 repeats")

    models = parser.add_argument_group("models suite")
    models.add_argument("--scale", choices=["micro", "standard", "production"], default="standard")
    models.add_argument(
        "--batches", nargs="+", type=int, default=None, help="default: the scale tier's batches"
    )
    models.add_argument("--include-legacy", action="store_true", help="add CNN, RNN and LSTM")
    models.add_argument("--precision", choices=["fp32", "fp16", "bf16"], default="fp32")
    models.add_argument(
        "--mode", choices=["inference", "backward_only", "train_step"], default="inference"
    )

    timing = parser.add_argument_group("timing (identical for every case)")
    timing.add_argument("--warmup", type=int, default=None, help="default: 15 (5 with --quick)")
    timing.add_argument("--repeats", type=int, default=None, help="default: 40 (15 with --quick)")
    timing.add_argument("--min-warmup-seconds", type=float, default=0.25)
    timing.add_argument("--min-sample-ms", type=float, default=1.0)
    timing.add_argument("--seed", type=int, default=0)
    timing.add_argument(
        "--timeout-minutes",
        type=float,
        default=None,
        help="kill a framework/device group after this",
    )
    timing.add_argument(
        "--spec",
        type=_spec,
        action="append",
        default=[],
        metavar="DEVICE:PEAK:BW",
        help="override a device's roofline spec, e.g. cuda:312e12:2.0e12 (repeatable)",
    )

    output = parser.add_argument_group("output")
    output.add_argument(
        "--results-dir",
        "--out",
        type=Path,
        default=None,
        help="default: benchmarks/results/<machine>/<run id>/",
    )
    output.add_argument("--no-figures", action="store_true")
    output.add_argument(
        "--fail-on-violation",
        action="store_true",
        help="exit 1 if any measurement beat its roofline lower bound",
    )
    output.add_argument("--fail-on-error", action="store_true", help="exit 1 if any case errored")

    other = parser.add_argument_group("other")
    other.add_argument("--list", action="store_true", help="print every planned case and exit")
    other.add_argument(
        "--report",
        type=Path,
        metavar="RESULTS_JSON",
        help="rebuild REPORT.md, results.csv and figures from a results.json and exit",
    )
    return parser


def config_from_args(args: argparse.Namespace) -> RunConfig:
    return RunConfig(
        suites=tuple(args.suites),
        frameworks=tuple(args.frameworks),
        devices=tuple(args.devices) if args.devices else None,
        scale=args.scale,
        batches=tuple(args.batches) if args.batches else None,
        include_legacy=args.include_legacy,
        precision=args.precision,
        mode=args.mode,
        warmup=args.warmup,
        repeats=args.repeats,
        min_warmup_seconds=args.min_warmup_seconds,
        min_sample_ms=args.min_sample_ms,
        quick=args.quick,
        seed=args.seed,
        timeout_minutes=args.timeout_minutes,
        specs=dict(args.spec),
    )


def list_cases(config: RunConfig, devices: list[str]) -> list[str]:
    """Every case id the run would plan on ``devices`` (no framework needed)."""
    import importlib

    from benchmarks.suites import SUITE_FRAMEWORKS, Context

    lines = []
    for suite in config.suites:
        module = importlib.import_module(f"benchmarks.suites.{suite}")
        for framework in config.frameworks:
            if framework not in SUITE_FRAMEWORKS[suite]:
                continue
            for device in devices:
                ctx = Context(framework, device, None, config, None)
                lines += [case.case_id for case in module.plan(ctx)]
    return lines


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):  # a redirected Windows console is not UTF-8
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    args = build_parser().parse_args(argv)
    if args.report:
        from benchmarks.report import regenerate

        for kind, path in regenerate(args.report, figures=not args.no_figures).items():
            print(f"{kind:<6} {path}")
        return 0

    config = config_from_args(args)
    if args.list:
        cases = list_cases(config, list(config.devices or ("cpu",)))
        print("\n".join(cases))
        print(f"{len(cases)} cases per listed device set", file=sys.stderr)
        return 0

    from benchmarks.harness import ERROR, run_benchmarks

    payload = run_benchmarks(
        config,
        results_dir=args.results_dir,
        argv=["benchmarks/run.py", *(argv if argv is not None else sys.argv[1:])],
        figures=not args.no_figures,
    )
    violations = [r for r in payload["results"] if r.get("bound_violation")]
    errors = [r for r in payload["results"] if r["status"] == ERROR]
    if args.fail_on_violation and violations:
        print(f"FAIL: {len(violations)} measurement(s) beat their lower bound", file=sys.stderr)
        return 1
    if args.fail_on_error and errors:
        print(f"FAIL: {len(errors)} case(s) errored", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
