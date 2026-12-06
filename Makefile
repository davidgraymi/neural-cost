.PHONY: format check lint typecheck test coverage bench bench-quick docs docs-serve

format:
	uv run --extra dev python scripts/format.py

check: lint typecheck

lint:
	uv run --extra dev python scripts/format.py --check

typecheck:
	uv run --extra dev mypy

test:
	uv run --extra dev python -m pytest tests/

# Install the frameworks first (uv sync --extra dev --extra torch --extra jax --extra tensorflow).
coverage:
	uv run --extra dev python -m pytest tests/ --cov --cov-report=term-missing:skip-covered

# Every benchmark suite, framework and device (see docs/how-to/benchmarks.md).
bench:
	uv run python benchmarks/run.py

bench-quick:
	uv run python benchmarks/run.py --quick

# Documentation site (zensical.toml). Zensical runs from uvx, not uv.lock; keep this
# version in step with .github/workflows/pages.yml.
ZENSICAL = uvx --from zensical==0.1.5 --with mkdocstrings-python==2.0.11 zensical

docs:
	$(ZENSICAL) build --clean --strict

docs-serve:
	$(ZENSICAL) serve
