.PHONY: format check lint typecheck test bench bench-quick

format:
	uv run --extra dev python scripts/format.py

check: lint typecheck

lint:
	uv run --extra dev python scripts/format.py --check

typecheck:
	uv run --extra dev mypy

test:
	uv run --extra dev python -m pytest tests/

# Every benchmark suite, framework and device (see docs/src/content/docs/benchmarks.md).
bench:
	uv run python benchmarks/run.py

bench-quick:
	uv run python benchmarks/run.py --quick
