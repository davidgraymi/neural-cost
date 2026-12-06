"""Generate the tutorials' Colab notebooks from their docs pages.

    python scripts/notebooks.py          # rewrite examples/notebooks/*.ipynb
    python scripts/notebooks.py --check  # exit 1 if a notebook is out of date

Each page in docs/tutorials/ becomes examples/notebooks/<page>.ipynb: Python blocks
become code cells, ``pip install`` commands become ``%pip install`` cells, and
everything else (prose, sample output) becomes Markdown with absolute links.
The tutorial page is the source; never edit a notebook by hand.
tests/test_notebooks.py fails when a notebook is stale.
"""

from __future__ import annotations

import argparse
import json
import posixpath
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TUTORIALS = ROOT / "docs" / "tutorials"
NOTEBOOKS = ROOT / "examples" / "notebooks"
SITE = "https://davidmgray.com/neural-cost/docs/"

FRONTMATTER = re.compile(r"\A---\n(.*?)\n---\n", re.DOTALL)
FENCE = re.compile(r"^```(\w*)\n(.*?)^```\n?", re.DOTALL | re.MULTILINE)
BADGE = re.compile(r"^\[!\[Open in Colab\]\([^)]*\)\]\([^)]*\)\n\n?", re.MULTILINE)
LINK = re.compile(r"(\]\()([^)#\s]+?\.(?:md|svg|png))(#[^)\s]*)?\)")


def _strip_test_markers(text: str) -> str:
    """Drop the test-only lines: skip markers and hidden ``test: run`` blocks.

    These are the docs' own markers (see tests/test_docs.py), matched line by line.
    """
    kept: list[str] = []
    in_hidden_block = False
    for line in text.splitlines(keepends=True):
        stripped = line.strip()
        if in_hidden_block:
            in_hidden_block = stripped != "-->"
        elif stripped == "<!-- test: run":
            in_hidden_block = True
        elif not stripped.startswith("<!-- test: skip ("):
            kept.append(line)
    return "".join(kept)


def _field(frontmatter: str, name: str) -> str:
    match = re.search(rf'^{name}: "?(.*?)"?$', frontmatter, flags=re.MULTILINE)
    return match.group(1) if match else ""


def _absolute_links(text: str, page: str) -> str:
    """Point relative links at the published site; a notebook has no neighbours."""

    def replace(match: re.Match[str]) -> str:
        target = posixpath.normpath(posixpath.join(posixpath.dirname(page), match.group(2)))
        if target.endswith(".md"):
            target = target.removesuffix(".md").removesuffix("index") + "/"
            target = target.replace("//", "/")
        return f"{match.group(1)}{SITE}{target}{match.group(3) or ''})"

    return LINK.sub(replace, text)


def _source(text: str) -> list[str]:
    lines = text.strip("\n").split("\n")
    return [line + "\n" for line in lines[:-1]] + [lines[-1]]


def _markdown(text: str) -> dict[str, object] | None:
    if not text.strip():
        return None
    return {"cell_type": "markdown", "metadata": {}, "source": _source(text)}


def _code(text: str) -> dict[str, object]:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": _source(text),
    }


def convert(path: Path) -> dict[str, object]:
    """Return the notebook for one tutorial page."""
    text = path.read_text("utf-8")
    front = FRONTMATTER.match(text)
    assert front is not None, f"{path} has no frontmatter"
    page = path.relative_to(ROOT / "docs").as_posix()
    url = f"{SITE}{page.removesuffix('.md')}/"
    body = BADGE.sub("", _strip_test_markers(text[front.end() :]))
    body = _absolute_links(body, page)

    cells: list[dict[str, object]] = []
    header = (
        f"# {_field(front.group(1), 'title')}\n\n"
        f"{_field(front.group(1), 'description')}\n\n"
        f"This notebook is generated from the [tutorial]({url}). Run the cells in order; "
        "where the tutorial says to create or run a file, run the cell instead."
    )
    cells.append(_markdown(header))  # type: ignore[arg-type]

    pending = ""
    position = 0
    for match in FENCE.finditer(body):
        language, code = match.group(1), match.group(2)
        pending += body[position : match.start()]
        position = match.end()
        if language == "python":
            cells.append(_markdown(pending))  # type: ignore[arg-type]
            cells.append(_code(code))
            pending = ""
        elif language == "bash" and all(
            line.startswith("pip install") for line in code.strip().splitlines()
        ):
            cells.append(_markdown(pending))  # type: ignore[arg-type]
            cells.append(_code("".join(f"%{line}\n" for line in code.strip().splitlines())))
            pending = ""
        else:
            pending += match.group(0)
    pending += body[position:]
    cells.append(_markdown(pending))  # type: ignore[arg-type]

    return {
        "cells": [cell for cell in cells if cell is not None],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 4,
    }


def expected_files() -> dict[Path, str]:
    """Every generated notebook and its JSON."""
    return {
        NOTEBOOKS / f"{path.stem}.ipynb": json.dumps(convert(path), indent=1, ensure_ascii=False)
        + "\n"
        for path in sorted(TUTORIALS.glob("*.md"))
    }


def main(argv: list[str] | None = None) -> int:
    """Write the notebooks, or check them with ``--check``."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--check", action="store_true", help="Fail if a notebook is stale.")
    check = parser.parse_args(argv).check
    files = expected_files()
    if check:
        stale = [p for p, text in files.items() if not p.exists() or p.read_text("utf-8") != text]
        for path in stale:
            print(f"{path} is out of date; run python scripts/notebooks.py", file=sys.stderr)
        return 1 if stale else 0
    NOTEBOOKS.mkdir(parents=True, exist_ok=True)
    for path, text in files.items():
        path.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
