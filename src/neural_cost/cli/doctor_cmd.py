"""Check the environment for setup problems: ``neural-cost doctor``."""

from __future__ import annotations

import argparse
import json


def register_doctor_parser(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    """Add the ``doctor`` command to the ``neural-cost`` parser."""
    parser = subparsers.add_parser(
        "doctor",
        help="Check the environment for setup problems and print how to fix each.",
        description=(
            "Check the installed frameworks and the devices each sees, JAX GPU plugins on "
            "Apple Silicon, jax/jaxlib and plugin version pins, devices missing from the "
            "spec tables, and CPU frequency scaling or power saving that makes timing "
            "noisy. Prints one line per check and a fix for each problem. Exits with "
            "status 1 if any check fails."
        ),
    )
    parser.add_argument("--json", action="store_true", help="Output the checks as JSON.")
    parser.set_defaults(func=run_doctor)


def run_doctor(args: argparse.Namespace) -> int:
    """Run ``neural-cost doctor`` and return its exit status."""
    from neural_cost.doctor import exit_status, render, run_checks

    checks = run_checks()
    status = exit_status(checks)
    if args.json:
        payload = {"ok": status == 0, "checks": [check.to_dict() for check in checks]}
        print(json.dumps(payload, indent=2))
    else:
        print(render(checks))
    return status
