"""What a new user sees first: README, badges, typing marker and docstrings (issue #160)."""

import importlib.util
import inspect
import re
import tomllib
from pathlib import Path

import neural_cost

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text(encoding="utf-8")
PYPROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))


def test_core_has_no_dependencies():
    assert PYPROJECT["project"]["dependencies"] == []


def test_package_is_marked_typed():
    assert (Path(neural_cost.__file__).parent / "py.typed").is_file()


def test_coverage_badge_shows_the_measured_figure():
    path = ROOT / "scripts" / "coverage_badge.py"
    spec = importlib.util.spec_from_file_location("coverage_badge", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    totals = {"percent_covered": 83.44, "percent_covered_display": "83.4"}
    assert module.badge({"totals": totals})["message"] == "83.4%"
    assert "neural-cost/badges/coverage.json" in README


def test_readme_links_work_on_pypi():
    """PyPI renders the README, where relative links are broken."""
    targets = re.findall(r"\]\(([^)]+)\)", README)
    assert targets
    assert [t for t in targets if not t.startswith(("https://", "#"))] == []


def test_readme_docs_links_name_existing_pages():
    docs = ROOT / "docs"
    pages = {p.relative_to(docs).with_suffix("").as_posix() for p in docs.rglob("*.md")}
    pages |= {page.removesuffix("/index") for page in pages}  # a folder's index.md
    linked = set(re.findall(r"davidmgray\.com/neural-cost/docs/([\w-]+(?:/[\w-]+)+)/", README))
    assert linked and linked <= pages, linked - pages


def _undocumented(name, obj):
    doc = obj.__doc__
    # dataclasses without a docstring get their signature as one
    if not doc or doc.startswith(f"{obj.__name__}("):
        yield name
    if not inspect.isclass(obj):
        return
    for attr, member in vars(obj).items():
        if attr.startswith("_"):
            continue
        if isinstance(member, property):
            member = member.fget
        elif isinstance(member, (classmethod, staticmethod)):
            member = member.__func__
        if inspect.isfunction(member) and not inspect.getdoc(getattr(obj, attr)):
            yield f"{name}.{attr}"


def test_public_api_has_docstrings():
    """IDE tooltips come from these."""
    from neural_cost import adapters

    missing = []
    for module in (neural_cost, adapters):
        for name in module.__all__:
            obj = getattr(module, name)
            if inspect.isclass(obj) or inspect.isfunction(obj):
                missing.extend(_undocumented(name, obj))
    assert sorted(set(missing)) == []
