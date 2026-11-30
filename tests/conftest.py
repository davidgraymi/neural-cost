import os

# Ensure JAX uses CPU platform by default during test execution to avoid
# experimental jax-metal plugin incompatibilities on macOS.
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import pytest


@pytest.fixture
def bench_payload():
    """Build a minimal benchmark results payload (``results.json``) around some rows."""

    def make(rows: list[dict], summaries: list[dict] | None = None) -> dict:
        from benchmarks.harness import FIELDS, RunConfig

        return {
            "schema_version": 1,
            "run": {
                "run_id": "20260101T000000Z-abcdef0",
                "started_utc": "2026-01-01T00:00:00+00:00",
                "finished_utc": "2026-01-01T00:01:00+00:00",
                "duration_seconds": 60.0,
                "complete": True,
                "command": ["python", "benchmarks/run.py"],
                "neural_cost_version": "0.0.0",
                "git": {"commit": "abcdef0123456789", "dirty": False, "branch": "main"},
                "machine": "test-machine",
            },
            "config": RunConfig().to_dict(),
            "environment": {
                "os": {"system": "Linux", "platform": "Linux-6.0-x86_64", "machine": "x86_64"},
                "cpu": {"model": "Test CPU", "logical_cores": 8, "physical_cores": 4},
                "memory_bytes": 16 * 2**30,
                "python": {"implementation": "CPython", "version": "3.12.0"},
                "packages": {"torch": "2.0.0"},
                "environment_variables": {},
            },
            "frameworks": {},
            "devices": {"cpu": {"name": "Test CPU", "platforms": {"torch": "cpu"}}},
            "hardware": {
                "cpu": {
                    "name": "Test CPU",
                    "peak_flops": 1e12,
                    "memory_bandwidth": 1e11,
                    "ridge_point": 10.0,
                    "device_type": "cpu",
                    "caches": [],
                    "source": "test",
                }
            },
            "summaries": summaries or [],
            "results": [
                {name: row.get(name) for name in FIELDS} | {"extra": row.get("extra") or {}}
                for row in rows
            ],
        }

    return make
