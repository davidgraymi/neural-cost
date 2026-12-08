"""What-if projections across hardware and batch sizes."""

from __future__ import annotations

import json
import math

import pytest

import neural_cost as nc
from neural_cost import HardwareSpec, Operation, estimate_operations, scale_batch, what_if
from neural_cost.cli.root import main


def mlp(batch: int, dtype_bytes: int = 2) -> list[Operation]:
    """Two linear layers and an activation at ``batch``."""
    weight = 512 * 2048 * dtype_bytes
    return [
        Operation(
            "fc1",
            "linear",
            ((batch, 512), (512, 2048)),
            (batch, 2048),
            dtype_bytes,
            {"parameter_bytes": weight, "parameter_id": 1},
        ),
        Operation("act", "elementwise", ((batch, 2048),), (batch, 2048), dtype_bytes),
        Operation(
            "fc2",
            "linear",
            ((batch, 2048), (2048, 512)),
            (batch, 512),
            dtype_bytes,
            {"parameter_bytes": weight, "parameter_id": 2},
        ),
    ]


# -- hardware presets ---------------------------------------------------------


def test_hardware_preset_names_and_normalization():
    assert {"A100", "H100", "L4", "M3 Max"} <= set(nc.hardware_preset_names())
    spec = nc.get_hardware_preset("nvidia h100_pcie", "fp16")
    assert spec.name == "H100-PCIe"
    assert spec.memory_capacity == 80 * 1024**3
    assert spec.device_type == "gpu"
    assert nc.get_hardware_preset("M3-Max").name == "M3 Max"


def test_hardware_preset_precision():
    fp32 = nc.get_hardware_preset("A100", "fp32")
    fp16 = nc.get_hardware_preset("A100", "bf16")
    assert fp16.peak_flops > fp32.peak_flops
    assert fp16.memory_bandwidth == fp32.memory_bandwidth
    apple32 = nc.get_hardware_preset("M3 Max", "fp32")
    apple16 = nc.get_hardware_preset("M3 Max", "fp16")
    assert apple16.peak_flops == pytest.approx(2 * apple32.peak_flops)
    assert apple32.memory_capacity is None


def test_unknown_hardware_preset():
    with pytest.raises(ValueError, match="unknown device 'B9000'"):
        nc.get_hardware_preset("B9000")


# -- batch rescaling ----------------------------------------------------------


@pytest.mark.parametrize("target", [1, 3, 32, 256])
def test_scale_batch_matches_a_fresh_trace(target):
    scaled = estimate_operations(scale_batch(mlp(8), 8, target))
    exact = estimate_operations(mlp(target))
    assert (scaled.flops, scaled.total_bytes) == (exact.flops, exact.total_bytes)


def test_scale_batch_keeps_weights_fixed():
    ops = scale_batch(mlp(8), 8, 64)
    assert ops[0].inputs == ((64, 512), (512, 2048))
    assert ops[0].attrs["parameter_bytes"] == 512 * 2048 * 2
    weights = nc.estimate_memory(ops).parameter_bytes
    assert weights == nc.estimate_memory(mlp(8)).parameter_bytes


def test_scale_batch_matmul_weight_and_flops_attr():
    # A JAX-style matmul: exact FLOPs in attrs, the weight identified by parameter_bytes,
    # with a leading dimension that equals the batch by coincidence.
    op = Operation(
        "dot",
        "matmul",
        ((8, 8), (8, 16)),
        (8, 16),
        4,
        {"flops": 2 * 8 * 8 * 16, "parameter_bytes": 8 * 16 * 4},
    )
    (scaled,) = scale_batch([op], 8, 32)
    assert scaled.inputs == ((32, 8), (8, 16))
    assert scaled.output == (32, 16)
    assert scaled.attrs["flops"] == 2 * 32 * 8 * 16


def test_scale_batch_leaves_batch_free_operations_alone():
    op = Operation("custom", "custom", ((5, 7),), (5, 7), 4, {"flops": 100})
    assert scale_batch([op], 8, 16) == (op,)


def test_scale_batch_validation():
    with pytest.raises(ValueError, match="positive"):
        scale_batch(mlp(8), 0, 8)
    assert scale_batch(mlp(8), 8, 8) == tuple(mlp(8))


# -- projection ---------------------------------------------------------------


def test_what_if_rows_and_bounds():
    report = what_if(mlp(8), ["A100", "H100"], [1, 8, 64], current_batch_size=8)
    assert report.precision == "fp16"
    assert report.method == "rescaled"
    assert [(r.hardware.name, r.batch_size) for r in report.rows] == [
        ("A100", 1),
        ("A100", 8),
        ("A100", 64),
        ("H100", 1),
        ("H100", 8),
        ("H100", 64),
    ]
    row = report.row("H100", 64)
    exact = estimate_operations(mlp(64))
    assert row.flops == exact.flops
    assert row.bound_seconds == pytest.approx(
        max(
            exact.flops / row.hardware.peak_flops, exact.total_bytes / row.hardware.memory_bandwidth
        )
    )
    assert row.samples_per_second == pytest.approx(64 / row.bound_seconds)
    assert row.regime == "memory"
    assert row.fits is True
    # The same workload is faster on the faster device.
    assert report.row("H100", 8).bound_seconds < report.row("A100", 8).bound_seconds


def test_what_if_ridge_crossing_matches_the_rows():
    slow = HardwareSpec("slow", peak_flops=1e12, memory_bandwidth=1e11)  # ridge 10
    report = what_if(mlp(8), [slow], [1, 8, 64], current_batch_size=8)
    (crossing,) = report.crossings
    assert crossing.hardware == "slow" and crossing.ridge_point == 10
    batch = crossing.batch_size
    assert batch is not None and batch > 1
    below = estimate_operations(mlp(batch - 1))
    at = estimate_operations(mlp(batch))
    assert below.flops / below.total_bytes < 10 <= at.flops / at.total_bytes
    assert crossing.limit_intensity == pytest.approx(
        (estimate_operations(mlp(2)).flops - estimate_operations(mlp(1)).flops)
        / (estimate_operations(mlp(2)).total_bytes - estimate_operations(mlp(1)).total_bytes)
    )


def test_what_if_never_and_already_compute_bound():
    huge_ridge = HardwareSpec("huge", peak_flops=1e18, memory_bandwidth=1e9)
    tiny_ridge = HardwareSpec("tiny", peak_flops=1e9, memory_bandwidth=1e12)
    report = what_if(mlp(8), [huge_ridge, tiny_ridge], [1, 64], current_batch_size=8)
    never, already = report.crossings
    assert never.batch_size is None and never.limit_intensity is not None
    assert already.batch_size == 1
    text = report.render()
    assert "never; intensity levels off" in text
    assert "already at batch 1" in text


def test_what_if_retraces_a_function():
    calls = []

    def trace(batch):
        calls.append(batch)
        return mlp(batch, dtype_bytes=4)

    report = what_if(trace, "L4", [4, 16])
    assert report.method == "re-traced" and report.precision == "fp32"
    assert sorted(set(calls)) == [4, 16]
    assert report.row("L4", 16).flops == estimate_operations(mlp(16, 4)).flops
    assert len(report.crossings) == 1


def test_what_if_retrace_needs_batch_sizes():
    with pytest.raises(ValueError, match="batch_size"):
        what_if(lambda batch: mlp(batch), "A100")


def test_what_if_rescale_needs_current_batch():
    with pytest.raises(ValueError, match="current_batch_size"):
        what_if(mlp(8), "A100", [1, 2])


def test_what_if_needs_hardware_and_operations():
    with pytest.raises(ValueError, match="hardware"):
        what_if(mlp(8))
    with pytest.raises(ValueError, match="no operations"):
        what_if([], "A100")
    with pytest.raises(ValueError, match="at least one device"):
        what_if(mlp(8), [])
    with pytest.raises(ValueError, match="positive"):
        what_if(mlp(8), "A100", [0], current_batch_size=8)


def test_what_if_precision_override_and_unknown_memory():
    report = what_if(mlp(8), "M3 Max", precision="fp32", current_batch_size=8)
    assert report.precision == "fp32"
    (row,) = report.rows
    assert row.batch_size == 8 and row.fits is None
    assert report.method == "as traced"


def test_what_if_fits_reports_a_footprint_too_large():
    tiny = HardwareSpec("tiny", 1e12, 1e11, memory_capacity=1024)
    (row,) = what_if(mlp(8), tiny, current_batch_size=8).rows
    assert row.fits is False
    roomy = HardwareSpec("roomy", 1e12, 1e11, memory_capacity=10**12)
    (row,) = what_if(mlp(8), roomy, current_batch_size=8).rows
    assert row.fits is True


def test_what_if_from_batch_one_warns():
    report = what_if(mlp(1), "A100", [1, 8], current_batch_size=1)
    assert any("rescaled from batch 1" in note for note in report.notes)


def test_what_if_to_dict_is_json():
    report = what_if(mlp(8), ["A100", "M3 Max"], [1, 32], current_batch_size=8)
    data = json.loads(json.dumps(report.to_dict(), allow_nan=False))
    assert data["kind"].startswith("projected roofline bound")
    assert data["rows"][0]["hardware"] == "A100"
    assert data["rows"][0]["regime"] in {"compute", "memory"}
    assert len(data["ridge_crossings"]) == 2
    assert str(report) == report.render()


def _gap_report() -> nc.GapAnalysis:
    from dataclasses import replace

    ops = mlp(8)
    hardware = nc.get_hardware_preset("A100", "fp16")
    measurement = nc.Measurement(1e-3, samples_seconds=(1e-3,) * 5)
    report = nc.analyze_gap(estimate_operations(ops), measurement, hardware, operations=ops)
    return replace(report, input_shapes=((8, 512),))


def test_gap_analysis_what_if_uses_its_batch_and_hardware(tmp_path):
    report = _gap_report()
    projected = report.what_if()
    (row,) = projected.rows
    assert row.hardware.name == "A100" and row.batch_size == 8
    assert projected.measured_efficiency == report.efficiency
    assert "measured run reached" in projected.render()

    swept = report.what_if(["H100", "L4"], [1, 64])
    assert swept.base_batch_size == 8 and swept.method == "rescaled"
    assert swept.row("L4", 64).flops == estimate_operations(mlp(64)).flops

    # A saved and reloaded report projects the same way.
    path = report.save(tmp_path / "report.json")
    reloaded = nc.GapAnalysis.load(path).what_if(["H100", "L4"], [1, 64])
    assert reloaded.to_dict() == swept.to_dict()


def test_gap_analysis_without_operations():
    report = nc.analyze_gap(
        estimate_operations(mlp(8)), nc.Measurement(1e-3, (1e-3,)), nc.get_hardware_preset("A100")
    )
    with pytest.raises(ValueError, match="no operations"):
        report.what_if("H100")


# -- command line -------------------------------------------------------------


def test_cli_architecture(capsys):
    main(["what-if", "--hardware", "A100,L4", "-b", "1,8", "--arch", "mlp"])
    out = capsys.readouterr().out
    assert "roofline lower bounds, not predicted runtimes" in out
    assert "analytical architecture model" in out
    assert "A100" in out and "L4" in out


def test_cli_architecture_json_matches_profile(capsys):
    main(["what-if", "--hardware", "H100", "-b", "4", "--arch", "transformer", "--json"])
    data = json.loads(capsys.readouterr().out)
    main(
        [
            "profile",
            "--arch",
            "transformer",
            "-b",
            "4",
            "--json",
            "--peak-flops",
            "1",
            "--memory-bandwidth",
            "1",
        ]
    )
    profile = json.loads(capsys.readouterr().out)
    (row,) = data["rows"]
    assert row["flops"] == profile["flops"] and row["total_bytes"] == profile["total_bytes"]
    assert data["precision"] == "fp16" and data["method"] == "architecture"
    assert math.isclose(row["batch_size"], 4)


def test_cli_huggingface_config(tmp_path, capsys):
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps(
            {
                "model_type": "llama",
                "hidden_size": 256,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "intermediate_size": 512,
                "torch_dtype": "bfloat16",
            }
        )
    )
    main(["what-if", str(config), "--hardware", "A100", "-b", "1,2", "--seq-len", "16", "--json"])
    data = json.loads(capsys.readouterr().out)
    assert data["precision"] == "bf16"
    assert [row["batch_size"] for row in data["rows"]] == [1, 2]


def test_cli_saved_report(tmp_path, capsys):
    path = _gap_report().save(tmp_path / "run.json")
    main(["what-if", str(path), "--hardware", "H100,M3 Max", "-b", "1,32"])
    out = capsys.readouterr().out
    assert "rescaled to each batch size" in out and "M3 Max" in out


def test_cli_saved_pipeline_report_is_rejected(tmp_path, capsys):
    from neural_cost.pipeline import PipelineReport

    path = tmp_path / "pipe.json"
    nc.save_report(PipelineReport(()), path)
    with pytest.raises(SystemExit):
        main(["what-if", str(path), "--hardware", "H100"])
    assert "GapAnalysis" in capsys.readouterr().err


def test_cli_rejects_bad_arguments(capsys):
    with pytest.raises(SystemExit):
        main(["what-if", "--hardware", "A100", "-b", "1,x"])
    with pytest.raises(SystemExit):
        main(["what-if", "--hardware", "A100", "-b", "0"])
    with pytest.raises(SystemExit):
        main(["what-if", "--hardware", ","])
    with pytest.raises(SystemExit):
        main(["what-if", "--hardware", "B9000", "--arch", "mlp"])
    assert "unknown device" in capsys.readouterr().err


BENCH = """
import torch

def model():
    torch.manual_seed(0)
    return torch.nn.Sequential(torch.nn.Linear(64, 128), torch.nn.ReLU(), torch.nn.Linear(128, 8))

def build(batch_size=4):
    return model(), (torch.randn(batch_size, 64),)

def build_fixed():
    return model(), (torch.randn(4, 64),)
"""


@pytest.mark.parametrize(
    ("factory", "method"), [("build", "re-traced"), ("build_fixed", "rescaled")]
)
def test_cli_code_target(tmp_path, capsys, factory, method):
    pytest.importorskip("torch")
    bench = tmp_path / "bench.py"
    bench.write_text(BENCH)
    main(["what-if", f"{bench}:{factory}", "--hardware", "A100", "-b", "2,16", "--json"])
    data = json.loads(capsys.readouterr().out)
    assert data["method"] == method
    assert data["coverage_fraction"] is not None
    flops = {row["batch_size"]: row["flops"] for row in data["rows"]}
    assert flops[16] == pytest.approx(8 * flops[2])
