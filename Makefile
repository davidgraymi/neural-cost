.PHONY: format check lint typecheck test coverage bench bench-quick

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

# Every benchmark suite, framework and device (see docs/src/content/docs/benchmarks.md).
bench:
	uv run python benchmarks/run.py

bench-quick:
	uv run python benchmarks/run.py --quick
