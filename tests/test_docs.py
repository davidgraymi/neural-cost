"""The documentation's and README's examples work (issue #166).

Every page's ```python blocks run in order in one namespace, like a notebook, so a
later block can use names an earlier one defined. A block preceded by
``<!-- test: skip (reason) -->`` is not run; use it only for fragments and for
examples that need hardware or network access CI doesn't have. Code in a hidden
``<!-- test: run ... -->`` comment runs in its place in the sequence, for example an
offline stand-in for a download that later blocks depend on. A page whose blocks
import a framework that isn't installed is skipped.

Every ``neural-cost`` command in a ```bash block must parse with the real CLI.
"""

import os
import re
import shlex
from pathlib import Path

import pytest

from neural_cost.cli.root import build_parser

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
PAGES = [ROOT / "README.md", *sorted(DOCS.rglob("*.md"))]

SKIP = r"<!-- test: skip \((?P<reason>[^)]*)\) -->\n"
PYTHON = re.compile(
    rf"(?P<skip>{SKIP})?```python\n(?P<code>.*?)```|^<!-- test: run\n(?P<hidden>.*?)^-->",
    re.DOTALL | re.MULTILINE,
)
BASH = re.compile(r"```bash\n(.*?)```", re.DOTALL)
FRAMEWORKS = {"torch": "torch", "jax": "jax", "tensorflow": "tensorflow", "flax": "flax"}


def _python_blocks(page):
    return [
        (match["hidden"], None) if match["hidden"] is not None else (match["code"], match["reason"])
        for match in PYTHON.finditer(page.read_text("utf-8"))
    ]


def _commands(page):
    for block in BASH.findall(page.read_text("utf-8")):
        for line in block.replace("\\\n", " ").splitlines():
            line = line.split(" #", 1)[0].strip()
            if line.startswith("neural-cost "):
                yield line


RUNNABLE = [page for page in PAGES if any(reason is None for _, reason in _python_blocks(page))]
WITH_COMMANDS = [page for page in PAGES if any(_commands(page))]


def _id(page):
    return page.relative_to(DOCS if page.is_relative_to(DOCS) else ROOT).as_posix()


@pytest.mark.parametrize("page", RUNNABLE, ids=_id)
def test_python_examples_run(page, tmp_path, monkeypatch):
    blocks = [code for code, reason in _python_blocks(page) if reason is None]
    source = "\n".join(blocks)
    for module, extra in FRAMEWORKS.items():
        if re.search(rf"^\s*(import|from) {module}\b", source, flags=re.MULTILINE):
            pytest.importorskip(module, reason=f"needs {extra}")
    monkeypatch.chdir(tmp_path)  # examples may write files
    monkeypatch.setenv("JAX_PLATFORMS", os.environ.get("JAX_PLATFORMS", "cpu"))
    namespace = {"__name__": "docs_example"}
    for index, code in enumerate(blocks):
        exec(compile(code, f"{_id(page)} (block {index + 1})", "exec"), namespace)  # noqa: S102


@pytest.mark.parametrize("page", WITH_COMMANDS, ids=_id)
def test_cli_commands_parse(page):
    for command in _commands(page):
        args = shlex.split(command)[1:]
        if "--help" in args or "-h" in args:
            continue
        try:
            build_parser().parse_args(args)
        except SystemExit:
            pytest.fail(f"{_id(page)}: `{command}` does not parse")


def test_skip_markers_give_a_reason():
    for page in PAGES:
        text = page.read_text("utf-8")
        markers = re.findall(r"^<!-- test: skip", text, flags=re.MULTILINE)
        assert len(markers) == len(re.findall(SKIP + "```python", text)), (
            f"{_id(page)}: write skip markers as <!-- test: skip (reason) --> "
            "directly above a ```python block"
        )
