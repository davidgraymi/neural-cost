"""The benchmark harness: one schema, one timing path, one entry point for every suite."""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import pytest

from neural_cost.estimate import estimate_operations
from neural_cost.hardware import CacheSpec, HardwareSpec
from neural_cost.operations import Operation
from neural_cost.profiler import Measurement

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks import harness, run
from benchmarks.harness import FIELDS, Case, Result, RunConfig
from benchmarks.suites import SUITE_FRAMEWORKS, Context

FAST = {"warmup": 1, "repeats": 3, "min_warmup_seconds": 0.0}


def _ops():
    return [
        Operation("fc1", "linear", ((32, 128), (128, 64)), (32, 64), dtype_bytes=4),
        Operation("relu", "elementwise", ((32, 64),), (32, 64), dtype_bytes=4),
        Operation("fc2", "linear", ((32, 64), (64, 10)), (32, 10), dtype_bytes=4),
    ]


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------


def test_every_row_has_the_same_columns():
    case = Case("models", "torch", "cpu", "FF DNN", "eager", 4, {"scale": "micro"})
    config = RunConfig()
    skipped = Result.for_case(case, config, harness.SKIPPED, "too big").to_dict()
    measured = harness.result_from_measurement(
        case, config, Measurement(1e-3, (1e-3, 1.1e-3, 0.9e-3)), None
    ).to_dict()
    assert list(skipped) == list(measured) == list(FIELDS)
    assert skipped["scale"] == "micro" and skipped["status"] == "skipped"
    assert Result.from_dict(measured).to_dict() == measured


def test_result_from_measurement_scores_against_the_spec():
    ops = _ops()
    hardware = HardwareSpec(
        "TestHW",
        peak_flops=1e12,
        memory_bandwidth=1e11,
        caches=(CacheSpec("L1", bandwidth=1e12, capacity=128 * 1024),),
    )
    case = Case("models", "torch", "cpu", "FF DNN", "compiled", 32)
    row = harness.result_from_measurement(
        case,
        RunConfig(**FAST),
        Measurement(1e-3, (1e-3, 1e-3, 1e-3)),
        hardware,
        cost=estimate_operations(ops),
        operations=ops,
        param_bytes=1234,
    )
    assert row.latency_median_ms == pytest.approx(1.0)
    assert row.throughput_per_s == pytest.approx(32_000)
    assert row.flops == estimate_operations(ops).flops
    assert 0 < row.roofline_efficiency < 1 and row.bound_violation is False
    assert row.param_bytes == 1234
    assert (row.warmup, row.repeats, row.samples) == (1, 3, 3)
    assert row.extra["resident_cache"] == "L1"
    assert row.extra["fused_traffic_reduction"] > 0
    assert "fc" in row.extra["top_layer"]


def test_a_measurement_below_the_bound_is_a_violation():
    ops = _ops()
    hardware = HardwareSpec("Slow", peak_flops=1e6, memory_bandwidth=1e6)
    row = harness.result_from_measurement(
        Case("models", "torch", "cpu", "FF DNN", "eager", 1),
        RunConfig(),
        Measurement(1e-6, (1e-6, 1e-6)),
        hardware,
        cost=estimate_operations(ops),
    )
    assert row.bound_violation is True


def test_floats_are_rounded_the_same_everywhere():
    row = Result.for_case(Case("models", "torch", "cpu", "FF DNN", "eager", 4), RunConfig())
    row.latency_median_ms = 1.23456789123
    row.extra = {"nested": [0.1 + 0.2]}
    data = row.to_dict()
    assert data["latency_median_ms"] == 1.23457
    assert data["extra"]["nested"] == [0.3]


def test_csv_has_the_schema_columns():
    row = Result.for_case(Case("llm", "torch", "cpu", "decode L=128", "eager", 1), RunConfig())
    row.extra = {"a": 1}
    lines = harness.to_csv([row.to_dict()]).splitlines()
    assert lines[0].split(",") == list(FIELDS)
    assert '"{""a"": 1}"' in lines[1]


# ---------------------------------------------------------------------------
# Configuration and planning
# ---------------------------------------------------------------------------


def test_run_config_defaults_and_validation():
    assert (RunConfig().warmup, RunConfig().repeats) == (15, 40)
    assert (RunConfig(quick=True).warmup, RunConfig(quick=True).repeats) == (5, 15)
    assert RunConfig(batches=[2, 8]).model_batches() == [2, 8]
    assert RunConfig.from_dict(RunConfig(quick=True).to_dict()) == RunConfig(quick=True)
    with pytest.raises(ValueError):
        RunConfig(suites=["nope"])
    with pytest.raises(ValueError):
        RunConfig(devices=["tpu"])
    with pytest.raises(ValueError):
        RunConfig(repeats=1)


@pytest.mark.parametrize("suite", harness.SUITES)
def test_every_device_plans_the_same_grid(suite):
    module = importlib.import_module(f"benchmarks.suites.{suite}")
    config = RunConfig(quick=True)
    for framework in SUITE_FRAMEWORKS[suite]:
        grids = {
            device: [
                (c.workload, c.variant, c.batch)
                for c in module.plan(Context(framework, device, None, config, None))
            ]
            for device in harness.DEVICES
        }
        assert grids["cpu"], f"{suite}/{framework} plans nothing"
        assert all(grid == grids["cpu"] for grid in grids.values())


def test_models_suite_is_the_same_grid_for_every_framework():
    from benchmarks.suites.models import plan

    config = RunConfig(include_legacy=True)
    grids = [
        [(c.workload, c.variant, c.batch) for c in plan(Context(f, "cpu", None, config, None))]
        for f in SUITE_FRAMEWORKS["models"]
    ]
    assert grids[0] == grids[1] == grids[2]
    expected = {"FF DNN", "ConvNeXt", "ViT", "Transformer", "CNN", "RNN", "LSTM"}
    assert {g[0] for g in grids[0]} == expected


def test_validation_grid_matches_the_workloads():
    pytest.importorskip("torch")
    from benchmarks import validate

    names = [w.name for w in validate.torch_workloads("cpu", quick=True)]
    assert names == [f"{w} b={b}" for w, b in validate.validation_grid("torch", quick=True)]


def test_cli_lists_the_plan(capsys):
    argv = ["--list", "--quick", "--suites", "models", "--frameworks", "torch", "--devices", "cpu"]
    assert run.main(argv) == 0
    lines = capsys.readouterr().out.splitlines()
    assert "models/torch/cpu/FF DNN/compiled/b16" in lines
    assert len(lines) == 4 * 2 * 2  # 4 architectures × quick batches [4, 16] × 2 variants


def test_cli_spec_override():
    args = run.build_parser().parse_args(["--spec", "cuda:312e12:2e12"])
    assert run.config_from_args(args).specs == {"cuda": (312e12, 2e12)}
    with pytest.raises(SystemExit):
        run.build_parser().parse_args(["--spec", "gpu:1:2"])


# ---------------------------------------------------------------------------
# Worker isolation
# ---------------------------------------------------------------------------


def test_worker_environment_pins_each_framework_to_its_device(monkeypatch):
    for name in (
        "XLA_PYTHON_CLIENT_PREALLOCATE",
        "TF_FORCE_GPU_ALLOW_GROWTH",
        "CUDA_VISIBLE_DEVICES",
        "TF_CPU_ALLOCATOR_USE_BFC",
    ):
        monkeypatch.delenv(name, raising=False)
    env = harness.worker_environment("jax", "cpu", "cpu", 7)
    assert env["JAX_PLATFORMS"] == "cpu"
    assert env["XLA_PYTHON_CLIENT_PREALLOCATE"] == "false"
    assert env["TF_FORCE_GPU_ALLOW_GROWTH"] == "true"
    assert env["PYTHONHASHSEED"] == "7"
    assert harness.worker_environment("jax", "cuda", "cuda", 0)["JAX_PLATFORMS"] == "cuda,cpu"
    assert harness.worker_environment("jax", "mps", "METAL", 0)["JAX_PLATFORMS"] == "METAL,cpu"
    assert (
        harness.worker_environment("tensorflow", "cpu", "/CPU:0", 0)["CUDA_VISIBLE_DEVICES"] == "-1"
    )
    assert "CUDA_VISIBLE_DEVICES" not in harness.worker_environment(
        "tensorflow", "cuda", "/GPU:0", 0
    )
    # TensorFlow CPU workers use the BFC allocator so they report a peak.
    tf_cpu = harness.worker_environment("tensorflow", "cpu", "/CPU:0", 0)
    assert tf_cpu["TF_CPU_ALLOCATOR_USE_BFC"] == "true"
    assert "TF_CPU_ALLOCATOR_USE_BFC" not in env
    assert "TF_CPU_ALLOCATOR_USE_BFC" not in harness.worker_environment(
        "tensorflow", "cuda", "/GPU:0", 0
    )
    monkeypatch.setenv("TF_CPU_ALLOCATOR_USE_BFC", "false")  # the user's choice wins
    tf_cpu = harness.worker_environment("tensorflow", "cpu", "/CPU:0", 0)
    assert tf_cpu["TF_CPU_ALLOCATOR_USE_BFC"] == "false"


def _payload():
    return {
        "devices": {"cpu": {"platforms": {"torch": "cpu"}, "memory_budget_bytes": None}},
        "hardware": {},
    }


def _fake_worker(lines, code):
    def fake(args, env, timeout):
        job = json.loads(Path(args[1]).read_text())
        with open(job["output"], "w") as out:
            out.writelines(json.dumps(line) + "\n" for line in lines)
        return code, "Killed: out of memory"

    return fake


def test_a_crashed_worker_leaves_error_rows_for_unfinished_cases(monkeypatch, tmp_path):
    config = RunConfig(**FAST)
    cases = [Case("models", "torch", "cpu", "FF DNN", v, 1) for v in ("eager", "compiled")]
    done = Result.for_case(cases[0], config).to_dict()
    lines = [{"type": "plan", "case": c.to_dict()} for c in cases]
    lines.append({"type": "result", "result": done})
    monkeypatch.setattr(harness, "_run_worker", _fake_worker(lines, -9))
    rows, _ = harness.run_group("models", "torch", "cpu", config, _payload(), tmp_path)
    assert [r["status"] for r in rows] == ["ok", "error"]
    assert "code -9" in rows[1]["reason"] and rows[1]["case_id"] == cases[1].case_id


def test_a_worker_that_dies_before_planning_leaves_one_group_row(monkeypatch, tmp_path):
    monkeypatch.setattr(harness, "_run_worker", _fake_worker([], 1))
    rows, _ = harness.run_group("llm", "torch", "cpu", RunConfig(), _payload(), tmp_path)
    assert len(rows) == 1 and rows[0]["workload"] == "*" and rows[0]["status"] == "error"


# ---------------------------------------------------------------------------
# Timing and the whole pipeline
# ---------------------------------------------------------------------------


def test_measure_times_through_the_adapter():
    torch = pytest.importorskip("torch")
    from neural_cost.adapters import TorchAdapter

    model = torch.nn.Linear(16, 4).eval()
    case = Case("models", "torch", "cpu", "toy", "eager", 2)
    row = harness.measure(
        case, RunConfig(**FAST), None, TorchAdapter(), model, (torch.randn(2, 16),)
    )
    assert row.status == "ok" and row.samples == 3 and row.latency_median_ms > 0
    assert row.roofline_efficiency is None  # no spec, no roofline columns


def test_torch_fx_adapter_integration():
    torch = pytest.importorskip("torch")
    from neural_cost.adapters import TorchAdapter, TorchFxAdapter
    from neural_cost.model import profile_model

    model = torch.nn.Sequential(torch.nn.Linear(32, 64), torch.nn.ReLU(), torch.nn.Linear(64, 10))
    x = torch.randn(4, 32)
    fx_prof = profile_model(model, (x,), TorchFxAdapter())
    std_prof = profile_model(model, (x,), TorchAdapter())
    assert len(fx_prof.operations) >= len(std_prof.operations)
    assert any(op.kind == "elementwise" for op in fx_prof.operations)


def test_detect_specs_reports_the_on_device_measurement(monkeypatch):
    from neural_cost import hardware_detect

    monkeypatch.setattr(hardware_detect, "_probe_cpu_flops", lambda: (8, None))
    monkeypatch.setattr(hardware_detect, "_probe_nvidia", lambda precision: (None, None, None, ()))
    monkeypatch.setattr(
        hardware_detect, "_probe_apple_silicon", lambda: ("Apple M3", 3.6e12, 100e9, ())
    )
    measured = {"achievable_flops": 2.9e12, "achievable_bandwidth": 91e9, "source": "torch (mps)"}
    specs = harness.detect_specs(["mps"], {"mps": "Apple M3"}, RunConfig(), {"mps": measured})
    spec = specs["mps"]
    assert spec["memory_bandwidth"] == 100e9
    assert (spec["measured_flops"], spec["measured_bandwidth"]) == (2.9e12, 91e9)
    assert "measured on device: 2.90 TFLOP/s matmul, 91.0 GB/s" in spec["source"]
    assert "NumPy" not in spec["source"]

    from benchmarks import report

    assert report._measured(spec) == "2.90 TFLOP/s, 91.00 GB/s"
    assert report._measured({}) == "–"


def test_detect_specs_uses_the_measurement_when_no_table_applies(monkeypatch):
    from neural_cost import hardware_detect

    monkeypatch.setattr(hardware_detect, "_probe_nvidia", lambda precision: (None, None, None, ()))
    monkeypatch.setattr(hardware_detect, "_probe_apple_silicon", lambda: (None, None, None, ()))
    measured = {"achievable_flops": 1e14, "achievable_bandwidth": 1e12, "source": "torch (cuda)"}
    spec = harness.detect_specs(["rocm"], {"rocm": "MI300"}, RunConfig(), {"rocm": measured})[
        "rocm"
    ]
    assert (spec["name"], spec["peak_flops"], spec["memory_bandwidth"]) == ("MI300", 1e14, 1e12)
    assert spec["source"].startswith("measured on device (torch (cuda))")
    assert harness.detect_specs(["rocm"], {}, RunConfig())["rocm"]["name"] is None


def test_run_benchmarks_end_to_end(tmp_path):
    pytest.importorskip("torch")
    payload = harness.run_benchmarks(
        suites=["models"],
        frameworks=["torch"],
        devices=["cpu"],
        scale="micro",
        batches=[1],
        results_dir=tmp_path,
        figures=False,
        **FAST,
    )
    assert payload["paths"]["json"] == str(tmp_path / "results.json")
    assert {p.name for p in tmp_path.iterdir()} >= {"results.json", "results.csv", "REPORT.md"}
    saved = json.loads((tmp_path / "results.json").read_text())
    assert saved["schema_version"] == harness.SCHEMA_VERSION
    assert saved["run"]["complete"] is True
    assert saved["run"]["git"]["commit"]
    assert saved["environment"]["packages"]["torch"]
    assert saved["environment"]["cpu"]["model"]
    assert saved["hardware"]["cpu"]["peak_flops"] > 0
    assert saved["hardware"]["cpu"]["measured_bandwidth"] > 0  # measured through torch
    rows = saved["results"]
    assert len(rows) == 8  # 4 architectures × 1 batch × 2 variants
    assert all(list(r) == list(FIELDS) for r in rows)
    assert all(r["status"] == "ok" for r in rows), [r["reason"] for r in rows]


def test_a_case_the_suite_forgot_still_gets_a_row(monkeypatch, tmp_path):
    case = Case("models", "torch", "cpu", "FF DNN", "eager", 1)
    monkeypatch.setattr(
        harness, "_run_worker", _fake_worker([{"type": "plan", "case": case.to_dict()}], 0)
    )
    (row,), _ = harness.run_group("models", "torch", "cpu", RunConfig(), _payload(), tmp_path)
    assert row["status"] == "error" and "no result" in row["reason"]


def test_only_listed_environment_variables_are_recorded(monkeypatch):
    from benchmarks import run_info

    monkeypatch.setenv("XLA_FLAGS", "--xla_cpu_fast_math")
    monkeypatch.setenv("TF_VAR_db_pass", "hunter2")
    monkeypatch.setenv("CUDA_SOMETHING_URL", "https://user:pw@example.com")
    recorded = run_info.environment_variables()
    assert recorded["XLA_FLAGS"] == "--xla_cpu_fast_math"
    assert set(recorded) <= set(run_info.RECORDED_ENVIRONMENT_VARIABLES)
    assert "hunter2" not in str(recorded) and "pw@" not in str(recorded)


def test_windows_caches_are_read_from_processor_information():
    # RelationProcessorCore (0) and RelationCache (2) entries: only caches count.
    entries = [(0, 0), (2, 32 * 1024), (2, 512 * 1024), (2, 32 * 2**20), (1, 0)]
    assert max(harness.windows_cache_sizes(entries)) == 32 * 2**20
    assert harness.windows_cache_sizes([]) == []


def test_noise_just_under_the_bound_is_not_a_violation():
    ops = _ops()
    cost = estimate_operations(ops)
    hardware = HardwareSpec("Spec", peak_flops=1e15, memory_bandwidth=1e9)
    bound = cost.total_bytes / 1e9
    case = Case("models", "torch", "cpu", "FF DNN", "eager", 1)

    def violation(seconds):
        measurement = Measurement(seconds, (seconds, seconds))
        return harness.result_from_measurement(
            case, RunConfig(), measurement, hardware, cost=cost
        ).bound_violation

    assert violation(bound * 0.97) is False  # within the STREAM-noise tolerance
    assert violation(bound * 0.5) is True


@pytest.mark.parametrize("grouped", [True, False])
def test_moe_routes_tokens_to_their_top_k_experts(grouped):
    torch = pytest.importorskip("torch")
    from benchmarks.llm_bench import build_moe

    torch.manual_seed(0)
    moe = build_moe(embed_dim=16, expert_hidden_dim=32, num_experts=4, top_k=2)
    if grouped and not moe.grouped:
        pytest.skip("torch._grouped_mm is not available")
    moe.grouped = grouped
    x = torch.randn(3, 2, 16)

    # Reference: run every token through each of its chosen experts one at a time.
    flat = x.reshape(-1, 16)
    probs = torch.softmax(moe.router(flat), dim=-1)
    weights, indices = torch.topk(probs, 2, dim=-1)
    expected = torch.zeros_like(flat)
    for t in range(flat.shape[0]):
        for slot in range(2):
            e = int(indices[t, slot])
            hidden = torch.nn.functional.silu(moe.w_in[e] @ flat[t])
            expected[t] += weights[t, slot] * (moe.w_out[e] @ hidden)

    with torch.no_grad():
        out = moe(x)
    assert out.shape == x.shape
    torch.testing.assert_close(out, expected.view_as(x).detach(), rtol=1e-5, atol=1e-5)


def test_speculative_summary_reports_the_draft_target_ratio():
    from benchmarks.suites import llm

    gamma = llm.SPECULATIVE["gamma"]
    ms = {"spec-draft": 0.1 * gamma, "spec-verify": 1.2, "spec-target": 1.0}
    rows = []
    for kind, latency in ms.items():
        row = Result.for_case(
            Case("llm", "torch", "cpu", f"{kind} L=1024 gamma={gamma}", "eager", 1), RunConfig()
        )
        row.latency_median_ms = latency
        rows.append(row)
    ctx = Context("torch", "cpu", "cpu", RunConfig(), None)
    summary = llm._speculative_summary(ctx, rows)
    assert summary is not None
    eager = summary.metrics["speculative_decoding"]["eager"]
    assert eager["draft_target_ratio"] == pytest.approx(0.1)
    assert eager["speedup"] > 1
    assert "compiled" not in summary.metrics["speculative_decoding"]


def test_speculative_target_is_much_larger_than_a_draft_step():
    from benchmarks.suites import llm

    spec = llm.SPECULATIVE
    draft = spec["draft_layers"] * spec["draft_embed_dim"]
    target = spec["target_layers"] * llm.EMBED_DIM
    assert target >= 10 * draft
    target_kv_bytes = 2 * spec["prompt_len"] * llm.EMBED_DIM * 4 * spec["target_layers"]
    assert target_kv_bytes >= 32 * 2**20  # larger than on-chip caches: memory-bound


# ---------------------------------------------------------------------------
# Peak memory on a process-wide counter (jax-mps, issue #142)
# ---------------------------------------------------------------------------


def test_by_expected_memory_is_stable_and_runs_unknown_footprints_last():
    from benchmarks.suites import by_expected_memory

    sizes = {"a": 30, "b": None, "c": 10, "d": 30, "e": 20}
    assert by_expected_memory("abcde", sizes.get) == ["c", "e", "a", "d", "b"]


def test_only_jax_mps_has_a_process_wide_peak():
    config = RunConfig()
    assert Context("jax", "mps", "mps", config, None).peak_is_process_wide
    assert not Context("jax", "cuda", "cuda", config, None).peak_is_process_wide
    assert not Context("torch", "mps", "mps", config, None).peak_is_process_wide


def test_a_jax_mps_case_without_a_peak_says_why():
    from benchmarks.suites import PROCESS_WIDE_PEAK_NOTE, note_missing_peak

    case = Case("models", "jax", "mps", "FF DNN", "eager", 4, {"scale": "micro"})
    config = RunConfig()
    mps = Context("jax", "mps", "mps", config, None)
    missing = harness.result_from_measurement(case, config, Measurement(1e-3, (1e-3,)), None)
    assert note_missing_peak(mps, missing).extra["peak_memory_note"] == PROCESS_WIDE_PEAK_NOTE
    present = harness.result_from_measurement(
        case, config, Measurement(1e-3, (1e-3,), peak_memory_bytes=10), None
    )
    assert "peak_memory_note" not in note_missing_peak(mps, present).extra
    cpu = Context("jax", "cpu", "cpu", config, None)
    other = harness.result_from_measurement(case, config, Measurement(1e-3, (1e-3,)), None)
    assert "peak_memory_note" not in note_missing_peak(cpu, other).extra


def test_jax_mps_models_run_smallest_first_and_keep_per_architecture_stops(monkeypatch):
    from types import SimpleNamespace

    from benchmarks.suites import models

    footprints = {"Small": (10, 1), "Large": (100, 1)}  # (params, bytes per sample)
    monkeypatch.setattr(models, "_expected_footprints", lambda ctx, archs: footprints)
    memory = SimpleNamespace(
        parameter_bytes=1,
        conservative_peak_activation_bytes=1,
        inference_minimum_bytes=1,
        inference_conservative_bytes=1,
    )

    def build(ctx, arch, batch):
        if (arch, batch) == ("Large", 1):
            raise RuntimeError("RESOURCE_EXHAUSTED: out of memory")
        profile = SimpleNamespace(memory=memory, operations=[])
        return models.Built(lambda variant: None, (), profile, None)

    timed = []

    def fake_measure(case, config, *args, **kwargs):
        timed.append((case.workload, case.batch, case.variant))
        return Result.for_case(case, config)

    monkeypatch.setitem(models.BUILDERS, "jax", build)
    monkeypatch.setattr(models, "measure", fake_measure)
    config = RunConfig()
    cases = [
        Case("models", "jax", "mps", arch, variant, batch, {"scale": "micro"})
        for arch in ("Large", "Small")
        for batch in (1, 200)
        for variant in ("eager", "compiled")
    ]
    results = list(models.run(Context("jax", "mps", "mps", config, None), cases))

    assert timed == [
        ("Small", 1, "compiled"),
        ("Small", 1, "eager"),
        ("Small", 200, "compiled"),
        ("Small", 200, "eager"),
    ]
    status = {(r.workload, r.batch, r.variant): r.status for r in results}
    assert len(status) == len(cases)
    assert status[("Large", 1, "eager")] == harness.ERROR
    assert status[("Large", 200, "eager")] == harness.SKIPPED
    assert all("peak_memory_note" in r.extra for r in results if r.status == harness.OK)


def test_validation_times_jax_mps_cases_smallest_first():
    from types import SimpleNamespace

    from benchmarks.suites.validation import _planned

    def ops(width):
        return [Operation("fc", "linear", ((1, width), (width, width)), (1, width))]

    by_name = {
        "big b=1": SimpleNamespace(model=512, inputs=()),
        "broken b=1": SimpleNamespace(model=None, inputs=()),
        "small b=1": SimpleNamespace(model=8, inputs=()),
    }

    class Adapter:
        def operations(self, model, inputs):
            if model is None:
                raise ValueError("cannot trace")
            return ops(model)

    cases = [
        Case("validation", "jax", "mps", name.split(" b=")[0], "compiled", 1, {})
        for name in by_name
    ]
    config = RunConfig()
    mps = _planned(Context("jax", "mps", "mps", config, None), Adapter(), cases, by_name)
    assert [case.workload for case, _, _ in mps] == ["small", "big", "broken"]
    assert isinstance(mps[-1][2], ValueError)
    cpu = _planned(Context("jax", "cpu", "cpu", config, None), Adapter(), cases, by_name)
    assert [case.workload for case, _, _ in cpu] == ["big", "broken", "small"]


def test_coverage_says_why_a_group_lacks_a_peak():
    from benchmarks.report import _coverage
    from benchmarks.suites import PROCESS_WIDE_PEAK_NOTE

    def row(device, peak, note=None):
        return {
            "suite": "models",
            "framework": "jax",
            "device": device,
            "workload": "FF DNN",
            "status": "ok",
            "peak_allocated_bytes": peak,
            "extra": {"peak_memory_note": note} if note else {},
        }

    assert "issue #142" not in _coverage([row("cpu", 10)])
    text = _coverage([row("mps", 10), row("mps", None, PROCESS_WIDE_PEAK_NOTE)])
    line = next(line for line in text.splitlines() if "`mps`" in line)
    assert "1/2" in line and "issue #142" in line


def test_coverage_counts_cases_with_a_measured_peak():
    from benchmarks import report

    def row(framework, device, peak, status=harness.OK):
        result = Result.for_case(
            Case("models", framework, device, "mlp", "eager", 1), RunConfig(), status=status
        )
        result.peak_allocated_bytes = peak
        return result.to_dict()

    rows = [
        row("torch", "mps", 1_000),
        row("torch", "mps", None),
        row("tensorflow", "cpu", None),
        row("tensorflow", "cpu", None, status=harness.SKIPPED),
    ]
    coverage = report._coverage(rows)
    assert "| models | PyTorch | `mps` | 2 | 0 | 0 | 0 | 1/2 |" in coverage
    assert "| 0/1 |" in coverage
    assert "not measured, not zero" in coverage
    # An empty peak is written as an empty cell, never as 0.
    csv_rows = harness.to_csv(rows).splitlines()
    header = csv_rows[0].split(",")
    assert csv_rows[2].split(",")[header.index("peak_allocated_bytes")] == ""


# ---------------------------------------------------------------------------
# Memory-budget skips are the same in every framework (issue #149)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("scale", ["micro", "standard", "production"])
@pytest.mark.parametrize("arch", ["FF DNN", "ConvNeXt", "ViT", "Transformer"])
def test_inference_footprint_counts_the_torch_models_parameters(arch, scale):
    pytest.importorskip("torch")
    from benchmarks.models import configs, get_model

    model, _ = get_model(arch, framework="torch", scale=scale)
    params, activations = configs.inference_footprint(arch, scale, 1, 4)
    assert params == 4 * sum(p.numel() for p in model.parameters())
    assert configs.inference_footprint(arch, scale, 8, 2) == (params // 2, 4 * activations)


def test_inference_footprint_is_none_for_legacy_architectures():
    from benchmarks.models import configs

    assert configs.inference_footprint("LSTM", "standard", 1, 4) is None


def test_every_framework_skips_the_same_configurations(monkeypatch):
    from types import SimpleNamespace

    from benchmarks.models import configs
    from benchmarks.suites import models

    # Traced estimates disagree by framework; the skip must not depend on them.
    traced = {"torch": 1, "jax": 10**12, "tensorflow": 1}
    built_batches = []

    def build(ctx, arch, batch):
        built_batches.append((ctx.framework, batch))
        memory = SimpleNamespace(
            parameter_bytes=0,
            conservative_peak_activation_bytes=traced[ctx.framework],
            inference_minimum_bytes=1,
            inference_conservative_bytes=1,
        )
        profile = SimpleNamespace(memory=memory, operations=[])
        return models.Built(lambda variant: None, (), profile, None)

    def fake_measure(case, config, *args, **kwargs):
        return Result.for_case(case, config)

    monkeypatch.setattr(models, "measure", fake_measure)
    config = RunConfig(scale="standard")
    params, per_sample = configs.inference_footprint("ConvNeXt", "standard", 1, 4)
    budget = int((params + 16 * per_sample) * harness.ALLOCATOR_OVERHEAD)  # fits b16, not b64
    statuses = {}
    for framework in ("torch", "jax", "tensorflow"):
        monkeypatch.setitem(models.BUILDERS, framework, build)
        cases = [
            Case("models", framework, "cpu", "ConvNeXt", "eager", batch, {"scale": "standard"})
            for batch in (1, 4, 16, 64)
        ]
        ctx = Context(framework, "cpu", "cpu", config, None, memory_budget_bytes=budget)
        statuses[framework] = [r.status for r in models.run(ctx, cases)]

    assert statuses["torch"] == [harness.OK, harness.OK, harness.OK, harness.SKIPPED]
    assert statuses["jax"] == statuses["torch"] == statuses["tensorflow"]
    assert (("jax", 64)) not in built_batches  # skipped before it is built
