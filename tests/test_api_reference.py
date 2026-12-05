"""The API reference pages cover the public API exactly once and are current."""

import importlib.util
from collections import Counter
from pathlib import Path

import neural_cost
from neural_cost import adapters

ROOT = Path(__file__).resolve().parents[1]


def _script():
    path = ROOT / "scripts" / "api_reference.py"
    spec = importlib.util.spec_from_file_location("api_reference", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_every_public_name_is_on_exactly_one_page():
    script = _script()
    listed = Counter(name for *_, names in script.PAGES.values() for name in names)
    # Names exported from both packages are documented once, under adapters.
    public = {
        name
        for name in neural_cost.__all__
        if name not in script.UNDOCUMENTED and name not in adapters.__all__
    }
    public |= {f"adapters.{name}" for name in adapters.__all__}
    assert sorted(public - set(listed)) == [], "add these to PAGES in scripts/api_reference.py"
    assert sorted(set(listed) - public) == [], "these are not public; remove them from PAGES"
    assert [name for name, count in listed.items() if count > 1] == []


def test_api_pages_are_current():
    for path, text in _script().expected_files().items():
        assert path.exists() and path.read_text("utf-8") == text, (
            f"{path.name} is stale; run: python scripts/api_reference.py"
        )
