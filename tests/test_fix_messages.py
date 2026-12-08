"""Every warning, error and report finding names its fix (issue #186)."""

from __future__ import annotations

import re
import urllib.error
from dataclasses import replace
from typing import Any
from unittest.mock import patch

import pytest

import neural_cost as nc
from neural_cost import skill
from neural_cost._links import OPERATIONS_REFERENCE_URL
from neural_cost.adapters._errors import annotate_trace_error, describe_input, describe_inputs
from neural_cost.analysis import analyze_gap, analyze_kernel_launch_floor, device_mismatch
from neural_cost.attribution import HardwareCalibration, attribute_gap
from neural_cost.backends import compare_backends
from neural_cost.canonical import cross_check
from neural_cost.checkpointing import estimate_activation_checkpointing
from neural_cost.cli.helpers import load_target, parse_bytes
from neural_cost.coverage import Coverage
from neural_cost.diff import diff_reports
from neural_cost.estimate import estimate_operation, estimate_operations
from neural_cost.estimate.decoding import (
    acceptance_profile_from_lengths,
    estimate_continuous_batch_iteration,
    estimate_paged_attention,
    estimate_speculative_decoding,
)
from neural_cost.estimate.moe import estimate_moe
from neural_cost.estimate.parallelism import estimate_parallelism
from neural_cost.estimate.ssm import estimate_ssm
from neural_cost.hardware import CacheSpec, ClusterTopology, HardwareSpec, InterconnectSpec
from neural_cost.hub import fetch_hf_config
from neural_cost.memory import estimate_memory
from neural_cost.operations import Operation, number_attr
from neural_cost.pipeline import Pipeline, PipelineReport, Stage, StageResult
from neural_cost.profiler import Measurement, benchmark
from neural_cost.quantization import estimate_quantized_linear
from neural_cost.reports import read_report
from neural_cost.validation import ValidationCase, fit_cost_model, validate_lower_bound

CPU = HardwareSpec("Fake CPU", peak_flops=1e12, memory_bandwidth=1e11, device_type="cpu")
GPU = HardwareSpec("Fake GPU", peak_flops=1e14, memory_bandwidth=1e12, device_type="gpu")
MM = Operation("mm", "matmul", ((4, 8), (8, 16)), (4, 16))


def _with_kind(operation: Operation, kind: str) -> Operation:
    """Bypass ``Operation`` validation to reach the estimator's own check."""
    copy = replace(operation)
    object.__setattr__(copy, "kind", kind)
    return copy


def _steady(median: float = 1e-3, **kwargs: Any) -> Measurement:
    return Measurement(median, tuple(median * (1 + 0.01 * k) for k in (-2, -1, 0, 1, 2)), **kwargs)


# --- Report findings -------------------------------------------------------


def test_noise_warning_names_rerun_settings() -> None:
    noisy = Measurement(1.0, (0.7, 1.0, 1.4, 0.8, 1.3))
    warning = noisy.noise_warning()
    assert warning is not None
    assert "(above 10%" in warning
    assert "Rerun with warmup=10, repeats=50" in warning
    many = Measurement(1.0, tuple([0.7, 1.4] * 40))
    assert "repeats=160" in (many.noise_warning() or "")


def test_sync_overhead_warning_names_min_sample_seconds() -> None:
    short = Measurement(1e-5, (1e-5,) * 5, sync_overhead_seconds=5e-6)
    warning = short.sync_overhead_warning()
    assert warning is not None
    assert "mostly device-sync latency" in warning
    assert "Rerun with min_sample_seconds=1e-3" in warning


def test_low_coverage_lists_unmodeled_share_and_links_reference() -> None:
    coverage = Coverage.from_counts(4, 0, ["sort", "sort", "cumsum", "top_k", "scan"], unit="ops")
    warning = coverage.warning()
    assert warning is not None
    assert "Unmodeled: sort x2 (22%), cumsum x1 (11%), scan x1 (11%), +1 more." in warning
    assert "portable Operation entries" in warning
    assert OPERATIONS_REFERENCE_URL in warning
    # Without names there is nothing to list, but the fix is still there.
    bare = Coverage(1, 0, 9)
    assert "Unmodeled:" not in (bare.warning() or "")
    assert OPERATIONS_REFERENCE_URL in (bare.warning() or "")


def test_device_mismatch_names_device_and_detect_hardware_call() -> None:
    message = device_mismatch(_steady(device="cuda:0"), CPU)
    assert message is not None
    assert "ran on gpu (cuda:0)" in message
    assert "detect_hardware(device='cuda:0')[0]" in message


def test_while_loop_warning_shows_trip_counts_argument() -> None:
    jax = pytest.importorskip("jax")
    from neural_cost.adapters import JaxAdapter

    def loop(x):
        return jax.lax.while_loop(lambda c: c[1].sum() < 10.0, lambda c: (c[0] + 1, c[1] * 2), x)

    adapter = JaxAdapter()
    adapter.operations(loop, ((jax.numpy.int32(0), jax.numpy.ones(4)),))
    assert any("JaxAdapter(trip_counts={0: n})" in w for w in adapter.warnings)
    assert any("default_trip_count=n" in w for w in adapter.warnings)


def test_device_trace_warning_names_fix() -> None:
    from neural_cost.xspace import warn_no_device_time

    with pytest.warns(RuntimeWarning, match="benchmark each framework in its own process"):
        warn_no_device_time("JAX", "CUPTI busy")


def test_attribution_clamp_warning_names_fix() -> None:
    cal = HardwareCalibration(1e15, 1e15)
    attribution = attribute_gap([MM], _steady(), CPU, cal)
    assert any("detect_hardware(measured=calibration)" in w for w in attribution.warnings)


def test_diff_warnings_name_fixes() -> None:
    a = analyze_gap(estimate_operations([MM]), _steady(device="cpu"), CPU, operations=[MM])
    a = replace(a, input_shapes=((1, 8),))
    b = analyze_gap(estimate_operations([MM]), _steady(device="cuda:0"), GPU, operations=[MM])
    b = replace(b, input_shapes=((2, 8),))
    text = diff_reports(a, b).render()
    assert "Rerun both on the same device" in text
    assert "same HardwareSpec" in text
    assert "Profile both with the same inputs" in text

    stage = StageResult("s", 1, _steady(), 1.0)
    one_total = PipelineReport((stage,), _steady(device="cpu"))
    no_total = PipelineReport((stage,), None)
    assert "Pass total= to both pipelines" in diff_reports(one_total, no_total).render()
    other = PipelineReport((stage,), _steady(device="cuda:0"))
    assert "Rerun both on the same device" in diff_reports(one_total, other).render()


def test_pipeline_overlap_note_names_fix() -> None:
    stage = StageResult("s", 1, _steady(2e-3), 1.0)
    report = PipelineReport((stage,), _steady(1e-3))
    assert "Check each Stage's calls=" in report.render()
    assert "Check each Stage&#x27;s calls=" in report._repr_html_()


# --- Raised exceptions -----------------------------------------------------


ERRORS: list[tuple[str, Any, type[BaseException], str]] = [
    (
        "memory multiplier",
        lambda: estimate_memory([], optimizer_state_multiplier=-1),
        ValueError,
        "use 2 for Adam",
    ),
    (
        "memory parameter_bytes",
        lambda: estimate_memory([replace(MM, attrs={"parameter_bytes": -1})]),
        ValueError,
        "operation 'mm'.*non-negative number of bytes, got -1",
    ),
    (
        "memory parameter_id",
        lambda: estimate_memory([replace(MM, attrs={"parameter_bytes": 1, "parameter_id": "w"})]),
        ValueError,
        r"such as id\(weight\)",
    ),
    ("quantized linear", lambda: estimate_quantized_linear(0, 1, 1), ValueError, "got 0, 1, 1"),
    ("coverage counts", lambda: Coverage(-1, 0, 0), ValueError, r"Coverage\.from_counts\(\)"),
    (
        "dtype_bytes",
        lambda: Operation("x", "matmul", ((1,),), (1,), 0),
        ValueError,
        "4 for float32",
    ),
    (
        "missing attr",
        lambda: number_attr(MM, "flops"),
        KeyError,
        r"needs attrs\['flops'\]; set it on the Operation",
    ),
    (
        "gamma",
        lambda: estimate_speculative_decoding(None, None, None, gamma=0),
        ValueError,  # type: ignore[arg-type]
        "at least 1, got 0",
    ),
    (
        "accepted lengths",
        lambda: acceptance_profile_from_lengths([], gamma=2),
        ValueError,
        "accepted draft tokens of each",
    ),
    (
        "acceptance profile",
        lambda: estimate_speculative_decoding(
            None,
            None,
            None,
            gamma=2,  # type: ignore[arg-type]
            acceptance_rate=(0.5,),
        ),
        ValueError,
        "one acceptance rate per draft position",
    ),
    ("stage function", lambda: Stage(1), TypeError, r"Stage\(model, \(x,\)\)"),  # type: ignore[arg-type]
    ("stage calls", lambda: Stage(print, calls=-1), ValueError, "calls per end-to-end run"),
    ("stage form", lambda: Pipeline({"a": 3}), TypeError, r"\(fn, args, calls\)"),  # type: ignore[dict-item]
    ("empty pipeline", lambda: Pipeline({}), ValueError, "Pipeline"),
    ("cross_check empty", lambda: cross_check({}), ValueError, "operations} for each"),
    ("cross_check rtol", lambda: cross_check({"a": [MM]}, rtol=-1), ValueError, "0.05 for 5%"),
    ("median", lambda: Measurement(0, ()), ValueError, r"benchmark\(\)"),
    ("calls_per_sample", lambda: Measurement(1, (1,), calls_per_sample=0), ValueError, "got 0"),
    (
        "sync overhead",
        lambda: Measurement(1, (1,), sync_overhead_seconds=-1),
        ValueError,
        "or None, got -1",
    ),
    (
        "memory field",
        lambda: Measurement(1, (1,), peak_memory_bytes=-1),
        ValueError,
        "peak_memory_bytes must be non-negative or None, got -1",
    ),
    ("warmup", lambda: benchmark(print, warmup=-1), ValueError, "defaults are warmup=3"),
    (
        "min sample",
        lambda: benchmark(print, min_sample_seconds=-1),
        ValueError,
        "1e-3 times back-to-back",
    ),
    (
        "checkpoint dtype",
        lambda: estimate_activation_checkpointing(1, 1, 1, 1, 1, dtype_bytes=0),
        ValueError,
        "4 for float32",
    ),
    ("calibration rates", lambda: HardwareCalibration(0, 1), ValueError, r"adapter\.calibrate\(\)"),
    (
        "calibration overheads",
        lambda: HardwareCalibration(1, 1, dispatch_seconds=-1),
        ValueError,
        "call_overhead_seconds must be non-negative, got -1",
    ),
    (
        "calibration curve",
        lambda: HardwareCalibration(1, 1, flops_curve=((0, 1),)),
        ValueError,
        "e.g.",
    ),
    (
        "kernel count",
        lambda: attribute_gap([MM], _steady(), CPU, kernel_count=-1),
        ValueError,
        r"adapter\.count_kernels",
    ),
    (
        "isolated without calibration",
        lambda: attribute_gap([MM], _steady(), CPU, isolated_seconds=[1.0]),
        ValueError,
        r"calibration=adapter\.calibrate\(\)",
    ),
    (
        "isolated length",
        lambda: attribute_gap(
            [MM], _steady(), CPU, HardwareCalibration(1e12, 1e11), isolated_seconds=[1.0, 2.0]
        ),
        ValueError,
        "2 entries for 1 operations; time each operation",
    ),
    ("parse empty bytes", lambda: parse_bytes(""), ValueError, "80GB"),
    ("parse bad bytes", lambda: parse_bytes("lots"), ValueError, "80GB"),
    ("parse bad unit", lambda: parse_bytes("3 parsecs"), ValueError, "use one of"),
    (
        "missing script",
        lambda: load_target("no_such_script.py:build"),
        FileNotFoundError,
        "check the path",
    ),
    (
        "missing attribute",
        lambda: load_target("neural_cost.skill:nope"),
        AttributeError,
        "pick one of: .*skill_text",
    ),
    ("no platforms", lambda: compare_backends("x:y", ()), ValueError, "platforms="),
    ("hardware peaks", lambda: HardwareSpec("x", 0, 1), ValueError, r"detect_hardware\(\)"),
    ("cluster", lambda: ClusterTopology(CPU, 0, 1), ValueError, "got 0 and 1"),
    ("interconnect bandwidth", lambda: InterconnectSpec("x", 0), ValueError, "bytes/s, got 0"),
    ("interconnect latency", lambda: InterconnectSpec("x", 1, -1), ValueError, "got -1"),
    ("cache bandwidth", lambda: CacheSpec("L2", 0, 1), ValueError, "bytes/s, got 0"),
    ("cache capacity", lambda: CacheSpec("L2", 1, 0), ValueError, "bytes, got 0"),
    (
        "conv missing shapes",
        lambda: estimate_operation(Operation("c", "conv", ((1, 1, 2),), (1, 1, 2))),
        ValueError,
        r"inputs=\(data_shape, kernel_shape\)",
    ),
    (
        "conv rank",
        lambda: estimate_operation(Operation("c", "conv", ((1, 1), (1, 1)), (1, 1))),
        ValueError,
        "channels-last shapes to channels-first",
    ),
    (
        "conv channels",
        lambda: estimate_operation(Operation("c", "conv", ((1, 3, 8), (4, 2, 3)), (1, 4, 6))),
        ValueError,
        r"kernel_shape\[1\] \* groups",
    ),
    (
        "conv groups",
        lambda: estimate_operation(
            Operation("c", "conv", ((1, 4, 8), (3, 2, 3)), (1, 3, 6), attrs={"groups": 2})
        ),
        ValueError,
        r"output channels \(3\) must be divisible by groups \(2\)",
    ),
    (
        "conv2d channels",
        lambda: estimate_operation(
            Operation("c", "conv2d", ((1, 3, 8, 8), (4, 2, 3, 3)), (1, 4, 6, 6))
        ),
        ValueError,
        r"kernel_shape\[1\] \* groups",
    ),
    (
        "conv2d layout",
        lambda: estimate_operation(Operation("c", "conv2d", ((1, 3, 8), (4, 3, 3)), (1, 4, 6))),
        ValueError,
        "kind='conv' for 1D or 3D",
    ),
    (
        "matmul shapes",
        lambda: estimate_operation(Operation("m", "matmul", ((4,),), (4,))),
        ValueError,
        r"inputs=\(\(\.\.\., M, K\), \(K, N\)\)",
    ),
    (
        "matmul rank",
        lambda: estimate_operation(Operation("m", "matmul", ((4, 8), (2, 8, 4)), (4, 4))),
        ValueError,
        "set attrs\\['flops'\\] explicitly",
    ),
    (
        "matmul inner",
        lambda: estimate_operation(Operation("m", "matmul", ((4, 8), (7, 4)), (4, 4))),
        ValueError,
        "the last input dimension must equal the weight's first",
    ),
    ("repeat", lambda: estimate_operation(replace(MM, attrs={"repeat": 0})), ValueError, "got 0"),
    (
        "gather",
        lambda: estimate_operation(Operation("g", "gather", (), (1,))),
        ValueError,
        r"inputs=\(operand_shape, indices_shape\)",
    ),
    (
        "scatter",
        lambda: estimate_operation(Operation("s", "scatter", ((4,),), (4,))),
        ValueError,
        "got 1",
    ),
    (
        "pooling",
        lambda: estimate_operation(Operation("p", "pooling", ((1, 1, 4, 4),), (1, 1, 2, 2))),
        ValueError,
        r"\{'kernel_size': \(2, 2\)\}",
    ),
    (
        "moe op",
        lambda: estimate_operation(
            Operation(
                "m",
                "moe",
                ((1, 4, 8),),
                (1, 4, 8),
                attrs={"num_experts": 2, "top_k": 3, "expert_hidden_dim": 8},
            )
        ),
        ValueError,
        "top_k at most num_experts",
    ),
    ("moe dims", lambda: estimate_moe(0, 1, 8, 8, 2, 1), ValueError, "expert_hidden_dim"),
    ("moe experts", lambda: estimate_moe(1, 1, 8, 8, 2, 3), ValueError, "top_k at most"),
    ("moe shared", lambda: estimate_moe(1, 1, 8, 8, 2, 1, shared_experts=-1), ValueError, "got -1"),
    (
        "moe dtype",
        lambda: estimate_moe(1, 1, 8, 8, 2, 1, dtype_bytes=0),
        ValueError,
        "4 for float32",
    ),
    ("ssm dtype", lambda: estimate_ssm(1, 1, 8, dtype_bytes=0), ValueError, "4 for float32"),
    (
        "paged prefix",
        lambda: estimate_paged_attention(1, 4, 8, 2, shared_prefix_len=-1),
        ValueError,
        "got -1",
    ),
    (
        "paged lengths",
        lambda: estimate_paged_attention(2, [4], 8, 2),
        ValueError,
        "one per sequence in the batch",
    ),
    (
        "batch iteration empty",
        lambda: estimate_continuous_batch_iteration(),
        ValueError,
        "decode_context_lens or prefill_chunk_lens",
    ),
    (
        "batch iteration dims",
        lambda: estimate_continuous_batch_iteration((4,), embed_dim=0),
        ValueError,
        "got 0",
    ),
    (
        "dp mode",
        lambda: estimate_parallelism(1, 1, 1, 8, 2, dp_mode="nope"),  # type: ignore[arg-type]
        ValueError,
        "'zero3_fsdp'",
    ),
    ("parallelism dims", lambda: estimate_parallelism(0, 1, 1, 8, 2), ValueError, "got 0"),
    ("fit no cases", lambda: fit_cost_model([]), ValueError, "build ValidationCase"),
    ("validate no cases", lambda: validate_lower_bound([]), ValueError, "build ValidationCase"),
    (
        "validation measured",
        lambda: ValidationCase.from_operations("x", [MM], 0, CPU),
        ValueError,
        r"median of a benchmark\(\)",
    ),
    ("launch overhead", lambda: analyze_kernel_launch_floor(1, 1.0, -1.0), ValueError, "got -1"),
    (
        "overlap",
        lambda: nc.analyze_distributed_gap(None, None, overlap_efficiency=2.0),  # type: ignore[arg-type]
        ValueError,
        r"0\.0 \(no overlap\)",
    ),
    (
        "operation kind",
        lambda: replace(MM, kind="weird"),
        ValueError,  # type: ignore[arg-type]
        "use kind='custom' with attrs\\['flops'\\]",
    ),
    (
        "unknown kind",
        lambda: estimate_operation(_with_kind(MM, "weird")),
        ValueError,
        re.escape(OPERATIONS_REFERENCE_URL),
    ),
]


@pytest.mark.parametrize(
    ("factory", "error", "fix"),
    [pytest.param(f, e, m, id=name) for name, f, e, m in ERRORS],
)
def test_error_names_its_fix(factory: Any, error: type[BaseException], fix: str) -> None:
    with pytest.raises(error, match=fix):
        factory()


def test_roofline_without_hardware_names_fix() -> None:
    from neural_cost.export import roofline_figure

    gap = replace(analyze_gap(estimate_operations([MM]), _steady(), CPU), hardware=None)
    with pytest.raises(ValueError, match=r"rerun analyze_gap with a HardwareSpec"):
        roofline_figure(gap)


def test_report_load_errors_name_fixes(tmp_path) -> None:
    junk = tmp_path / "junk.json"
    junk.write_text("[]")
    with pytest.raises(ValueError, match=r"report\.save\(path\)"):
        read_report(junk)
    odd = tmp_path / "odd.json"
    odd.write_text('{"format": "neural-cost-report", "schema_version": 1, "kind": "x"}')
    with pytest.raises(ValueError, match="upgrade neural-cost"):
        read_report(odd)
    gap = analyze_gap(estimate_operations([MM]), _steady(), CPU)
    path = gap.save(tmp_path / "gap.json")
    with pytest.raises(TypeError, match=r"load_report\(path\)"):
        PipelineReport.load(path)
    pipeline = PipelineReport((StageResult("s", 1, _steady(), 1.0),), None).save(
        tmp_path / "p.json"
    )
    with pytest.raises(TypeError, match=r"load_report\(path\)"):
        nc.GapAnalysis.load(pipeline)


def test_skill_missing_names_reinstall(monkeypatch, tmp_path) -> None:
    class Missing:
        def joinpath(self, *_: str) -> Missing:
            return self

        def is_file(self) -> bool:
            return False

    monkeypatch.setattr(skill.resources, "files", lambda _name: Missing())
    monkeypatch.setattr(skill, "__file__", str(tmp_path / "a" / "b" / "skill.py"))
    with pytest.raises(FileNotFoundError, match="pip install --force-reinstall neural-cost"):
        skill.skill_text()


@pytest.mark.parametrize(
    ("code", "error", "fix"),
    [
        (404, FileNotFoundError, "Check the repository id"),
        (500, RuntimeError, "Retry later, or pass a local config.json"),
    ],
)
def test_hub_http_errors_name_fixes(tmp_path, code, error, fix) -> None:
    http_error = urllib.error.HTTPError(url="http://t", code=code, msg="x", hdrs={}, fp=None)  # type: ignore[arg-type]
    with patch("urllib.request.urlopen", side_effect=http_error), pytest.raises(error, match=fix):
        fetch_hf_config("org/model", cache_dir=tmp_path)


def test_hub_network_error_names_fix(tmp_path) -> None:
    with (
        patch("urllib.request.urlopen", side_effect=urllib.error.URLError("offline")),
        pytest.raises(ConnectionError, match="Check your connection"),
    ):
        fetch_hf_config("org/model", cache_dir=tmp_path)


# --- Adapter tracing failures ----------------------------------------------


class _Shaped:
    def __init__(self, shape: Any, dtype: Any = None) -> None:
        self.shape, self.dtype = shape, dtype


def test_describe_inputs() -> None:
    float32 = type("DType", (), {"name": "float32"})()
    assert describe_input(_Shaped((1, None, 3), float32)) == "float32[1, ?, 3]"
    assert describe_input(_Shaped("dynamic")) == "[dynamic]"
    assert describe_input((1, [2.0])) == "(int, [float])"
    assert describe_input(list(range(6))) == "[int, int, int, int, ...]"
    assert describe_input({"x": 1}) == "{'x': int}"
    assert describe_inputs(()) == "no inputs"


def test_annotate_trace_error_adds_a_note() -> None:
    def model(x):
        return x

    error = ValueError("bad")
    annotate_trace_error(error, "jax", model, (1,), "module 'fc'", hint="Do this.")
    assert error.__notes__ == [
        (
            "neural-cost: tracing test_annotate_trace_error_adds_a_note.<locals>.model with the "
            "jax adapter failed inside module 'fc' on inputs (int). Do this."
        )
    ]


def test_torch_trace_failure_names_module_and_inputs() -> None:
    torch = pytest.importorskip("torch")
    from neural_cost.adapters import TorchAdapter

    model = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.Linear(16, 2))
    with pytest.raises(RuntimeError) as caught:
        TorchAdapter().operations(model, (torch.ones(3, 4),))
    note = caught.value.__notes__[-1]
    assert "inside module '1' (Linear)" in note
    assert "float32[3, 4]" in note
    assert "Call the model on these inputs directly" in note


def test_jax_trace_failure_names_inputs_and_control_flow_fix() -> None:
    jax = pytest.importorskip("jax")
    from neural_cost.adapters import JaxAdapter

    def branchy(x):
        return x if x.sum() > 0 else -x

    with pytest.raises(Exception) as caught:
        JaxAdapter().operations(branchy, (jax.numpy.ones(3),))
    note = caught.value.__notes__[-1]
    assert "float32[3]" in note and "jax.lax.cond" in note

    def wrong(x):
        return x @ jax.numpy.ones((5, 2))

    with pytest.raises(TypeError) as caught:
        JaxAdapter().operations(wrong, (jax.numpy.ones((2, 3)),))
    assert "check that each input's shape" in caught.value.__notes__[-1]


def test_tensorflow_trace_failure_names_inputs() -> None:
    tf = pytest.importorskip("tensorflow")
    from neural_cost.adapters import TensorFlowAdapter

    model = tf.keras.Sequential([tf.keras.Input((4,)), tf.keras.layers.Dense(2)])
    with pytest.raises(Exception) as caught:
        TensorFlowAdapter().operations(model, (tf.ones((3, 5)),))
    assert "float32[3, 5]" in caught.value.__notes__[-1]
