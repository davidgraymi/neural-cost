"""Compare two saved reports: ``neural-cost diff baseline.json candidate.json``."""

from __future__ import annotations

import argparse
import json


def parse_threshold(value: str) -> float:
    """Parse ``5%`` or ``0.05`` into a fraction (0.05)."""
    text = value.strip()
    try:
        number = float(text[:-1]) / 100 if text.endswith("%") else float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"expected a percentage such as 5% or 0.05, got {value!r}"
        ) from None
    if number < 0:
        raise argparse.ArgumentTypeError("the threshold must not be negative")
    return number


def register_diff_parser(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    """Add the ``diff`` command to the ``neural-cost`` parser."""
    parser = subparsers.add_parser(
        "diff",
        help="Compare two saved reports: did the change make it faster, and why?",
        description=(
            "Compare a candidate report with a baseline (both saved with report.save() or "
            "'neural-cost profile ... --save'): the change in median time and whether it "
            "exceeds the timing noise, per-operation changes in share, FLOPs and bytes, "
            "regime and efficiency changes, coverage, and warnings when the device or "
            "hardware spec differs. With --fail-if-slower, exit with status 1 on a regression."
        ),
    )
    parser.add_argument("baseline", help="The reference report (JSON).")
    parser.add_argument("candidate", help="The report to judge (JSON).")
    parser.add_argument(
        "--fail-if-slower",
        type=parse_threshold,
        default=None,
        metavar="PERCENT",
        help=(
            "Exit with status 1 if the candidate's median time is more than this much slower "
            "than the baseline's, e.g. 5%% or 0.05."
        ),
    )
    parser.add_argument(
        "--top",
        type=int,
        default=10,
        help="Changed operations or stages to list (default: 10; 0 hides them).",
    )
    parser.add_argument("--json", action="store_true", help="Output the comparison as JSON.")
    parser.set_defaults(func=run_diff)


def run_diff(args: argparse.Namespace) -> int:
    """Run ``neural-cost diff`` and return its exit status."""
    from neural_cost.diff import diff_reports
    from neural_cost.reports import read_report

    baseline = read_report(args.baseline)
    candidate = read_report(args.candidate)
    diff = diff_reports(baseline.report, candidate.report)
    versions = (baseline.neural_cost_version, candidate.neural_cost_version)
    version_note = None
    if all(versions) and versions[0] != versions[1]:
        version_note = (
            f"Saved by different neural-cost versions ({versions[0]} and {versions[1]}); "
            "counting rules may differ."
        )
    regressed = args.fail_if_slower is not None and diff.is_slower(args.fail_if_slower)
    if args.json:
        payload = diff.to_dict()
        payload["neural_cost_versions"] = list(versions)
        if version_note:
            payload["warnings"].append(version_note)
        payload["fail_if_slower"] = args.fail_if_slower
        payload["regression"] = regressed
        print(json.dumps(payload, indent=2, allow_nan=False))
    else:
        print(diff.render(top=args.top))
        if version_note:
            print(f"  note: {version_note}")
        if args.fail_if_slower is not None:
            limit = f"{args.fail_if_slower:.1%}"
            print(
                f"  REGRESSION: {diff.change:.1%} slower, past the {limit} limit"
                if regressed
                else f"  ok: within the {limit} limit"
            )
    return 1 if regressed else 0
