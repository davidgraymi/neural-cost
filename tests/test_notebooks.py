"""The tutorials' Colab notebooks are generated from the docs pages and must match them."""

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _script():
    path = ROOT / "scripts" / "notebooks.py"
    spec = importlib.util.spec_from_file_location("notebooks", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_every_tutorial_has_a_current_notebook():
    files = _script().expected_files()
    assert files, "no tutorials found"
    for path, text in files.items():
        assert path.exists() and path.read_text("utf-8") == text, (
            f"{path.name} is stale; run: python scripts/notebooks.py"
        )


def test_tutorials_link_to_their_notebook():
    for path in _script().expected_files():
        page = ROOT / "docs" / "tutorials" / f"{path.stem}.md"
        badge = (
            "https://colab.research.google.com/github/davidgraymi/neural-cost/blob/main/"
            f"examples/notebooks/{path.name}"
        )
        assert badge in page.read_text("utf-8"), f"{page.name} has no Open in Colab link"


def test_notebooks_are_valid():
    for path in (ROOT / "examples" / "notebooks").glob("*.ipynb"):
        notebook = json.loads(path.read_text("utf-8"))
        assert notebook["nbformat"] == 4
        assert any(cell["cell_type"] == "code" for cell in notebook["cells"])
