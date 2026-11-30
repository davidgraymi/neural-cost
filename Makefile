.PHONY: format check lint test bench bench-quick

format:
	uv run --extra dev python scripts/format.py

check:
	uv run --extra dev python scripts/format.py --check

lint:
	uv run --extra dev python scripts/format.py --check

test:
	uv run --extra dev python -m pytest tests/

# Every benchmark suite, framework and device (see docs/src/content/docs/benchmarks.md).
bench:
	uv run python benchmarks/run.py

bench-quick:
	uv run python benchmarks/run.py --quick
