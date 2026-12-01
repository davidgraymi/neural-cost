"""Subprocess side of the benchmark harness (see ``harness.py``).

Not meant to be run by hand.  Two modes:

``worker.py --probe <framework> --output probe.json [--measure cpu,mps|all]``
    Import one framework and record its version and the devices it can use,
    and measure achievable FLOP/s and bandwidth on the listed ones.

``worker.py --job job.json``
    Run one (suite, framework, device) group.  Every line written to the
    job's output file is a JSON object: one ``plan`` line per case before
    anything runs, then a ``result`` line as each case finishes and any
    ``summary`` lines.  If the process dies, the parent marks every planned
    case without a result as an error.
"""

from __future__ import annotations

import argparse
import dataclasses
import importlib
import json
import random
import sys
import traceback
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
for _path in (REPO_ROOT, REPO_ROOT / "src"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from benchmarks import harness, run_info

# ---------------------------------------------------------------------------
# Probes
# ---------------------------------------------------------------------------


def probe_torch() -> dict[str, Any]:
    import torch

    devices: list[dict[str, Any]] = [{"device": "cpu", "platform": "cpu"}]
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        devices.append(
            {
                "device": "rocm" if getattr(torch.version, "hip", None) else "cuda",
                "platform": "cuda",
                "name": torch.cuda.get_device_name(0),
                "memory_budget_bytes": int(props.total_memory),
                "details": {
                    "cuda": torch.version.cuda,
                    "hip": getattr(torch.version, "hip", None),
                    "cudnn": torch.backends.cudnn.version(),
                    "compute_capability": f"{props.major}.{props.minor}",
                    "multiprocessors": props.multi_processor_count,
                    "device_count": torch.cuda.device_count(),
                },
            }
        )
    hints = {}
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        devices.append(
            {
                "device": "mps",
                "platform": "mps",
                "name": run_info.cpu_model(),
                "memory_budget_bytes": int(torch.mps.recommended_max_memory()),
            }
        )
    return {
        "version": torch.__version__,
        "devices": devices,
        "hints": hints,
        "details": {
            "threads": torch.get_num_threads(),
            "mkldnn": torch.backends.mkldnn.is_available(),
            "cuda_built": torch.version.cuda,
        },
    }


def probe_jax() -> dict[str, Any]:
    import jax

    devices: list[dict[str, Any]] = []
    seen: set[str] = set()
    errors: dict[str, str] = {}
    for platform in ("cpu", "cuda", "rocm", "gpu", "METAL", "mps"):
        try:
            found = jax.devices(platform)
        except Exception as exc:  # noqa: BLE001 - an absent or broken plugin
            errors[platform] = str(exc).splitlines()[0] if str(exc) else type(exc).__name__
            continue
        if not found:
            continue
        device = found[0]
        version = str(getattr(device.client, "platform_version", "")).lower()
        canonical = {
            "cpu": "cpu",
            "cuda": "cuda",
            "rocm": "rocm",
            "gpu": "rocm" if "rocm" in version else "cuda",
            "METAL": "mps",
            "mps": "mps",
        }[platform]
        if canonical in seen:
            continue
        seen.add(canonical)
        try:
            budget = (device.memory_stats() or {}).get("bytes_limit")
        except Exception:  # noqa: BLE001 - not every backend reports memory
            budget = None
        devices.append(
            {
                "device": canonical,
                "platform": platform,
                "name": run_info.cpu_model() if canonical in ("cpu", "mps") else device.device_kind,
                "memory_budget_bytes": int(budget) if budget else None,
                "details": {"device_kind": device.device_kind, "platform_version": version},
            }
        )
    hints = {}
    if sys.platform == "darwin" and "mps" not in seen:
        hints["mps"] = (
            "install a JAX Metal plugin: pip install 'neural-cost[jax-mps]' or 'neural-cost[jax-metal]'"
        )
    return {
        "version": jax.__version__,
        "devices": devices,
        "hints": hints,
        "details": {"default_backend": jax.default_backend(), "platform_errors": errors},
    }


def probe_tensorflow() -> dict[str, Any]:
    import tensorflow as tf

    devices: list[dict[str, Any]] = [{"device": "cpu", "platform": "/CPU:0"}]
    hints = {}
    gpus = tf.config.list_physical_devices("GPU")
    build = dict(tf.sysconfig.get_build_info())
    if gpus and sys.platform != "darwin":
        details = tf.config.experimental.get_device_details(gpus[0])
        devices.append(
            {
                "device": "rocm" if tf.test.is_built_with_rocm() else "cuda",
                "platform": "/GPU:0",
                "name": details.get("device_name", gpus[0].name),
                "details": {"compute_capability": str(details.get("compute_capability"))},
            }
        )
    if sys.platform == "darwin":
        hints["mps"] = "tensorflow-metal is unmaintained, so TensorFlow runs on the CPU on macOS"
    return {
        "version": tf.__version__,
        "devices": devices,
        "hints": hints,
        "details": {
            "keras": getattr(tf.keras, "__version__", None),
            "cuda_build": build.get("cuda_version"),
            "cudnn_build": build.get("cudnn_version"),
        },
    }


PROBES = {"torch": probe_torch, "jax": probe_jax, "tensorflow": probe_tensorflow}


def _framework_device(framework: str, entry: dict[str, Any]) -> Any:
    """The framework's device object for one probed device, or None (TensorFlow)."""
    if framework == "torch":
        import torch

        return torch.device("cuda" if entry["platform"] == "cuda" else entry["platform"])
    if framework == "jax":
        import jax

        return jax.devices(entry["platform"])[0]
    return None


def measure_devices(framework: str, devices: list[dict[str, Any]], only: set[str] | None) -> None:
    """Measure achievable FLOP/s and bandwidth on each device, through ``framework``.

    Adds ``measured`` (or ``measured_error``) to each device entry (those
    named in ``only``, or every one when it is ``None``), so each device's
    roofline spec reports a bandwidth measured on that device rather than a
    CPU NumPy triad.
    """
    from neural_cost import measure_device

    for entry in devices:
        if only is not None and entry["device"] not in only:
            continue
        try:
            device = _framework_device(framework, entry)
            calibration = measure_device(device) if device is not None else None
        except Exception as exc:  # noqa: BLE001 - keep the table values
            entry["measured_error"] = f"{type(exc).__name__}: {exc}"[:300]
            continue
        if calibration is not None:
            entry["measured"] = {
                "achievable_flops": calibration.achievable_flops,
                "achievable_bandwidth": calibration.achievable_bandwidth,
                "source": calibration.source,
            }


def probe(framework: str, output: Path, measure: set[str] | None = None) -> None:
    """Write the framework's probe; ``measure`` names the devices to measure ("all": every one)."""
    info: dict[str, Any] = {"framework": framework, "installed": True}
    try:
        info |= PROBES[framework]()
    except Exception as exc:  # noqa: BLE001 - report, never crash the run
        info |= {"devices": [], "error": f"{type(exc).__name__}: {exc}"[:500]}
    if measure:
        measure_devices(framework, info["devices"], None if "all" in measure else measure)
    output.write_text(json.dumps(info, default=str))


# ---------------------------------------------------------------------------
# Jobs
# ---------------------------------------------------------------------------


def seed_everything(seed: int, framework: str) -> None:
    random.seed(seed)
    try:
        import numpy

        numpy.random.seed(seed)
    except ImportError:
        pass
    if framework == "torch":
        import torch

        torch.manual_seed(seed)
    elif framework == "tensorflow":
        import tensorflow as tf

        tf.random.set_seed(seed)


def run_job(job_path: Path) -> int:
    from benchmarks.suites import Context

    job = json.loads(job_path.read_text())
    output = open(job["output"], "a", encoding="utf-8")  # noqa: SIM115 - closed below

    def emit(kind: str, **payload: Any) -> None:
        output.write(json.dumps({"type": kind, **payload}, default=str) + "\n")
        output.flush()

    config = harness.RunConfig.from_dict(job["config"])
    ctx = Context(
        framework=job["framework"],
        device=job["device"],
        platform=job["platform"],
        config=config,
        hardware=harness.spec_from_dict(job["hardware"]),
        memory_budget_bytes=job["memory_budget_bytes"],
    )
    try:
        seed_everything(config.seed, ctx.framework)
        suite = importlib.import_module(f"benchmarks.suites.{job['suite']}")
        cases = suite.plan(ctx)
        for case in cases:
            emit("plan", case=case.to_dict())
        for item in suite.run(ctx, cases):
            if isinstance(item, harness.Result):
                emit("result", result=item.to_dict())
                print(harness.format_row(item), flush=True)
            else:
                emit("summary", summary=harness._rounded(dataclasses.asdict(item)))
    except Exception as exc:  # noqa: BLE001 - recorded on every unfinished case
        traceback.print_exc()
        emit("fatal", reason=f"{type(exc).__name__}: {exc}"[:300])
    finally:
        output.close()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--probe", choices=sorted(PROBES))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--job", type=Path)
    parser.add_argument(
        "--measure", default="", help="comma-separated devices to measure on, or 'all'"
    )
    args = parser.parse_args(argv)
    if args.probe:
        probe(args.probe, args.output, measure=set(filter(None, args.measure.split(","))))
        return 0
    if args.job:
        return run_job(args.job)
    parser.error("pass --probe or --job")
    return 2


if __name__ == "__main__":
    sys.exit(main())
