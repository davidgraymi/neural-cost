#!/usr/bin/env python3
"""Turn ``coverage json`` output into the README's shields.io coverage badge.

CI publishes the result to the ``badges`` branch on every push to main.

Usage: python scripts/coverage_badge.py coverage.json badge.json
"""

import json
import sys
from pathlib import Path


def badge(report: dict) -> dict:
    """Return a shields.io endpoint badge for a ``coverage json`` report."""
    totals = report["totals"]
    percent = totals["percent_covered"]
    color = "brightgreen" if percent >= 90 else "green" if percent >= 80 else "red"
    return {
        "schemaVersion": 1,
        "label": "coverage",
        "message": f"{totals['percent_covered_display']}%",
        "color": color,
    }


def main(source: str, destination: str) -> None:
    """Read the coverage report at ``source`` and write the badge to ``destination``."""
    report = json.loads(Path(source).read_text(encoding="utf-8"))
    Path(destination).write_text(json.dumps(badge(report)) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(*sys.argv[1:])
