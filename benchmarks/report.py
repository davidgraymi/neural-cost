"""Render a benchmark run (``results.json``) as Markdown, figures and a console summary.

The same tables in the same order come out of every run, whatever the
machine or the suites selected.  Regenerate a report with::

    python benchmarks/run.py --report benchmarks/results/<machine>/<run>/results.json
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from benchmarks.harness import (
    DEVICES,
    FRAMEWORK_LABELS,
    FRAMEWORKS,
    OK,
    STATUSES,
    SUITES,
    VARIANTS,
    sort_key,
)

# ---------------------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------------------


def _num(value: Any, digits: int = 3) -> str:
    if value is None:
        return "–"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, int):
        return f"{value:,}"
    return f"{value:,.{digits}f}"


def _si(value: float | None, unit: str) -> str:
    if value is None:
        return "–"
    for factor, prefix in ((1e12, "T"), (1e9, "G"), (1e6, "M"), (1e3, "k")):
        if abs(value) >= factor:
            return f"{value / factor:.2f} {prefix}{unit}"
    return f"{value:.2f} {unit}"


def _bytes(value: float | None) -> str:
    if value is None:
        return "–"
    for factor, unit in ((2**40, "TiB"), (2**30, "GiB"), (2**20, "MiB"), (2**10, "KiB")):
        if value >= factor:
            return f"{value / factor:.1f} {unit}"
    return f"{value:.0f} B"


def _pct(value: float | None) -> str:
    return "–" if value is None else f"{100 * value:.1f}%"


def table(headers: list[str], rows: list[list[str]], align: str | None = None) -> str:
    """A Markdown table; ``align`` is one ``l``/``r`` per column (default: first left)."""
    align = align or "l" + "r" * (len(headers) - 1)
    rule = ["---:" if a == "r" else "---" for a in align]
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(rule) + " |"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def _ordered(values: Any, order: tuple[str, ...]) -> list[str]:
    return sorted(set(values), key=lambda v: (order.index(v) if v in order else 99, v))


# ---------------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------------


def _header(payload: dict) -> str:
    run, env, config = payload["run"], payload["environment"], payload["config"]
    git = run.get("git", {})
    commit = git.get("commit") or "unknown"
    state = {True: "with local changes", False: "clean", None: "clean state unknown"}[
        git.get("dirty")
    ]
    os_info = env["os"]
    os_name = os_info.get("distribution") or (
        f"macOS {os_info['macos']}" if os_info.get("macos") else os_info["system"]
    )
    cpu = env["cpu"]
    cores = f"{cpu.get('physical_cores') or '?'} cores / {cpu.get('logical_cores') or '?'} threads"
    packages = env.get("packages", {})
    frameworks = " · ".join(
        f"{name} {packages[name]}"
        for name in (
            "torch",
            "jax",
            "jaxlib",
            "jax-metal",
            "jax-mps",
            "tensorflow",
            "keras",
            "numpy",
        )
        if name in packages
    )
    duration = run.get("duration_seconds")
    when = run["started_utc"].replace("T", " ").replace("+00:00", " UTC")
    if run.get("finished_utc"):
        when += f" → {run['finished_utc'].split('T')[1].replace('+00:00', ' UTC')}"
    if duration is not None:
        when += f" ({duration / 60:.1f} min)"
    settings = (
        f"warmup {config['warmup']} · repeats {config['repeats']} · "
        f"warm-up ≥ {config['min_warmup_seconds']} s · min sample {config['min_sample_ms']} ms · "
        f"seed {config['seed']} · scale {config['scale']} · precision {config['precision']} · "
        f"mode {config['mode']} · model batches {config['model_batches']}"
        + (" · quick" if config["quick"] else "")
    )
    rows = [
        ["Run", f"`{run['run_id']}`" + ("" if run.get("complete") else " **(incomplete)**")],
        ["Date", when],
        [
            "Code",
            f"neural-cost {run['neural_cost_version']} · `{commit}` ({state})"
            + (f" · {git['describe']}" if git.get("describe") else "")
            + (f" · branch `{git['branch']}`" if git.get("branch") else ""),
        ],
        ["OS", f"{os_name} · {os_info['platform']}"],
        ["CPU", f"{cpu['model']} · {cores} · {_bytes(env.get('memory_bytes'))} RAM"],
        ["Python", f"{env['python']['implementation']} {env['python']['version']}"],
        ["Packages", frameworks or "–"],
        ["Command", f"`{' '.join(run.get('command', []))}`"],
        ["Settings", settings],
    ]
    return "# neural-cost benchmark report\n\n" + table(["", ""], rows, "ll")


def _measured(spec: dict) -> str:
    """Achievable FLOP/s and bandwidth measured on the device, or a dash."""
    if not spec.get("measured_flops"):
        return "–"
    return f"{_si(spec['measured_flops'], 'FLOP/s')}, {_si(spec.get('measured_bandwidth'), 'B/s')}"


def _devices(payload: dict) -> str:
    rows = []
    for device in _ordered(payload["devices"], DEVICES):
        info = payload["devices"][device]
        spec = payload["hardware"].get(device, {})
        frameworks = ", ".join(
            f"{FRAMEWORK_LABELS[f]} ({p})" for f, p in sorted(info["platforms"].items())
        )
        rows.append(
            [
                f"`{device}`",
                info.get("name") or spec.get("name") or "–",
                _si(spec.get("peak_flops"), "FLOP/s"),
                _si(spec.get("memory_bandwidth"), "B/s"),
                _measured(spec),
                _num(spec.get("ridge_point"), 1),
                _bytes(info.get("memory_budget_bytes")),
                spec.get("source", "–"),
                frameworks,
            ]
        )
    headers = [
        "Device",
        "Name",
        "Peak",
        "Bandwidth",
        "Measured on device",
        "Ridge (FLOP/B)",
        "Memory budget",
        "Spec source",
        "Frameworks",
    ]
    return "## Devices\n\n" + table(headers, rows, "llrrrrrll")


def _group_key(key: tuple) -> tuple:
    suite, framework, device = key[:3]
    return sort_key(
        {
            "suite": suite,
            "framework": framework,
            "device": device,
            "workload": "",
            "batch": 0,
            "variant": "",
        }
    )


def _groups(results: list[dict]) -> dict[tuple, tuple[Counter, str | None]]:
    """(suite, framework, device) → (status counts of its cases, group-level reason)."""
    rows: dict[tuple, list[dict]] = defaultdict(list)
    for r in results:
        rows[(r["suite"], r["framework"], r["device"])].append(r)
    out = {}
    for key in sorted(rows, key=_group_key):
        cases = [r for r in rows[key] if r["workload"] != "*"]
        group = [r for r in rows[key] if r["workload"] == "*"]
        reason = f"{group[0]['status']}: {group[0]['reason']}" if group else None
        out[key] = (Counter(r["status"] for r in cases), reason)
    return out


def _memory_coverage(results: list[dict]) -> dict[tuple, str]:
    """(suite, framework, device) → "measured/ok" count of cases with a peak memory."""
    ok: Counter = Counter()
    measured: Counter = Counter()
    for r in results:
        if r["workload"] == "*" or r["status"] != "ok":
            continue
        key = (r["suite"], r["framework"], r["device"])
        ok[key] += 1
        measured[key] += r.get("peak_allocated_bytes") is not None
    return {key: f"{measured[key]}/{ok[key]}" for key in ok}


def _peak_notes(results: list[dict]) -> dict[tuple, str]:
    """(suite, framework, device) → why its ``ok`` cases have no peak memory, where recorded."""
    notes: dict[tuple, set[str]] = defaultdict(set)
    for r in results:
        note = (r.get("extra") or {}).get("peak_memory_note")
        if note and r["status"] == OK and r.get("peak_allocated_bytes") is None:
            notes[(r["suite"], r["framework"], r["device"])].add(note)
    return {key: "; ".join(sorted(found)) for key, found in notes.items()}


def _coverage(results: list[dict]) -> str:
    memory = _memory_coverage(results)
    peak_notes = _peak_notes(results)
    rows = [
        [suite, FRAMEWORK_LABELS.get(framework, framework), f"`{device}`"]
        + [str(counts[s]) for s in STATUSES]
        + [
            memory.get((suite, framework, device), "–"),
            "; ".join(filter(None, (reason, peak_notes.get((suite, framework, device))))),
        ]
        for (suite, framework, device), (counts, reason) in _groups(results).items()
    ]
    note = (
        "*Peak memory* counts the `ok` cases with a measured `peak_allocated_bytes`."
        " An empty value in `results.csv` means not measured, not zero."
    )
    return (
        "## Coverage\n\n"
        + table(
            ["Suite", "Framework", "Device", *STATUSES, "Peak memory", "Note"],
            rows,
            "lll" + "r" * (len(STATUSES) + 1) + "l",
        )
        + "\n\n"
        + note
    )


RESULT_HEADERS = [
    "Workload",
    "Batch",
    "Framework",
    "Variant",
    "Median ms",
    "CV %",
    "p95 ms",
    "Throughput /s",
    "GFLOP/s",
    "GB/s",
    "Roofline eff.",
    "Bound",
]


def _result_row(r: dict) -> list[str]:
    violation = " ⚠ below bound" if r.get("bound_violation") else ""
    return [
        r["workload"],
        str(r["batch"]),
        FRAMEWORK_LABELS.get(r["framework"], r["framework"]),
        r["variant"],
        _num(r["latency_median_ms"]),
        _num(r["latency_cv_pct"], 1),
        _num(r["latency_p95_ms"]),
        _num(r["throughput_per_s"], 1),
        _num(r["achieved_gflops"], 1),
        _num(r["achieved_gbps"], 1),
        _pct(r["roofline_efficiency"]) + violation,
        r.get("bottleneck") or "–",
    ]


def _results(payload: dict) -> str:
    out = []
    results = payload["results"]
    for suite in _ordered((r["suite"] for r in results), SUITES):
        out.append(f"## Results: `{suite}`")
        rows_by_device: dict[str, list[dict]] = defaultdict(list)
        for r in results:
            if r["suite"] == suite and r["workload"] != "*":  # group rows are in Coverage
                rows_by_device[r["device"]].append(r)
        for device in _ordered(rows_by_device, DEVICES):
            rows = sorted(
                rows_by_device[device],
                key=lambda r: (
                    r["workload"],
                    r["batch"],
                    FRAMEWORKS.index(r["framework"]) if r["framework"] in FRAMEWORKS else 9,
                    VARIANTS.index(r["variant"]) if r["variant"] in VARIANTS else 9,
                ),
            )
            measured = [r for r in rows if r["status"] == OK]
            missing = [r for r in rows if r["status"] != OK]
            out.append(f"### `{device}`")
            if measured:
                out.append(
                    table(
                        RESULT_HEADERS, [_result_row(r) for r in measured], "lrll" + "r" * 7 + "l"
                    )
                )
            else:
                out.append("No measurements.")
            if missing:
                lines = [
                    f"- {r['workload']} · {FRAMEWORK_LABELS.get(r['framework'], r['framework'])} · "
                    f"{r['variant']} · B={r['batch']}: **{r['status']}**, {r['reason'] or 'no reason given'}"
                    for r in missing
                ]
                out.append(
                    f"<details><summary>{len(missing)} not measured</summary>\n\n"
                    + "\n".join(lines)
                    + "\n\n</details>"
                )
    return "\n\n".join(out)


def compiled_speedups(results: list[dict]) -> list[list[str]]:
    """Eager / compiled median latency for every (suite, device, framework, workload, batch)."""
    pairs: dict[tuple, dict[str, float]] = defaultdict(dict)
    for r in results:
        if r["status"] == OK:
            key = (r["suite"], r["device"], r["framework"], r["workload"], r["batch"])
            pairs[key][r["variant"]] = r["latency_median_ms"]
    rows = []
    for key in sorted(pairs, key=lambda k: (_group_key((k[0], k[2], k[1])), k[3], k[4])):
        v = pairs[key]
        if "eager" in v and "compiled" in v:
            suite, device, framework, workload, batch = key
            rows.append(
                [
                    suite,
                    f"`{device}`",
                    FRAMEWORK_LABELS[framework],
                    workload,
                    str(batch),
                    f"{v['eager'] / v['compiled']:.2f}×",
                ]
            )
    return rows


def crossover(results: list[dict]) -> list[list[str]]:
    """Smallest batch at which an accelerator beats the CPU (fastest variant on each)."""
    best: dict[tuple, float] = {}
    for r in results:
        if r["status"] == OK and r["suite"] == "models":
            key = (r["framework"], r["workload"], r["batch"], r["device"])
            best[key] = min(best.get(key, float("inf")), r["latency_median_ms"])
    rows = []
    accelerators = _ordered({k[3] for k in best} - {"cpu"}, DEVICES)
    for framework in FRAMEWORKS:
        for workload in sorted({k[1] for k in best if k[0] == framework}):
            for device in accelerators:
                batches = sorted({k[2] for k in best if k[0] == framework and k[1] == workload})
                compared = [
                    (
                        b,
                        best[(framework, workload, b, "cpu")],
                        best[(framework, workload, b, device)],
                    )
                    for b in batches
                    if (framework, workload, b, "cpu") in best
                    and (framework, workload, b, device) in best
                ]
                if not compared:
                    continue
                wins = [(b, cpu / acc) for b, cpu, acc in compared if acc < cpu]
                rows.append(
                    [
                        FRAMEWORK_LABELS[framework],
                        workload,
                        f"`{device}`",
                        f"B={wins[0][0]}" if wins else "never",
                        f"{wins[0][1]:.2f}×" if wins else "–",
                        ", ".join(f"B={b}: {cpu / acc:.2f}×" for b, cpu, acc in compared),
                    ]
                )
    return rows


def _summaries(payload: dict) -> str:
    out = ["## Summaries"]
    speedups = compiled_speedups(payload["results"])
    if speedups:
        out.append(
            "### Compiled vs eager (eager median ÷ compiled median; above 1× compiling helps)"
        )
        out.append(
            table(
                ["Suite", "Device", "Framework", "Workload", "Batch", "Speedup"], speedups, "lllllr"
            )
        )
    cross = crossover(payload["results"])
    if cross:
        out.append("### Accelerator vs CPU crossover (`models`, fastest variant on each device)")
        out.append(
            table(
                [
                    "Framework",
                    "Workload",
                    "Accelerator",
                    "First batch faster than CPU",
                    "Speedup there",
                    "All batches (CPU ÷ accelerator)",
                ],
                cross,
                "lllrrl",
            )
        )
    validation = [s for s in payload["summaries"] if s["suite"] == "validation"]
    if validation:
        out.append("### Validation (lower-bound validity and prediction error)")
        rows = []
        for s in sorted(
            validation, key=lambda s: _group_key((s["suite"], s["framework"], s["device"]))
        ):
            m = s["metrics"]
            rows.append(
                [
                    FRAMEWORK_LABELS[s["framework"]],
                    f"`{s['device']}`",
                    str(m.get("bound_violations")),
                    _num(m.get("tightness_median"), 2),
                    _pct(m.get("zero_shot_mape")),
                    _pct(m.get("replay_mape")),
                    _pct(m.get("loo_mape")),
                    _pct(m.get("roofline_only_mape")),
                    _num(m.get("loo_rank_correlation"), 2),
                ]
            )
        out.append(
            table(
                [
                    "Framework",
                    "Device",
                    "Bound violations",
                    "Tightness (median)",
                    "Zero-shot MAPE",
                    "Op-replay MAPE",
                    "LOO fit MAPE",
                    "Roofline-only MAPE",
                    "LOO rank corr.",
                ],
                rows,
                "llrrrrrrr",
            )
        )
    llm = [
        s
        for s in payload["summaries"]
        if s["suite"] == "llm" and "speculative_decoding" in s["metrics"]
    ]
    if llm:
        out.append("### Speculative decoding (from the `spec-*` kernels)")
        rows = []
        for s in llm:
            spec = s["metrics"]["speculative_decoding"]
            for variant in VARIANTS:
                if variant in spec:
                    v = spec[variant]
                    rows.append(
                        [
                            FRAMEWORK_LABELS[s["framework"]],
                            f"`{s['device']}`",
                            variant,
                            f"gamma={spec['gamma']}, alpha={spec['acceptance_rate']}",
                            _num(v.get("draft_target_ratio"), 2),
                            _num(v["effective_ms_per_token"]),
                            _num(v["baseline_ms_per_token"]),
                            f"{v['speedup']:.2f}×",
                            _num(v["breakeven_acceptance_rate"], 2),
                        ]
                    )
        out.append(
            table(
                [
                    "Framework",
                    "Device",
                    "Variant",
                    "Setting",
                    "Draft/target step",
                    "ms/token (speculative)",
                    "ms/token (plain)",
                    "Speedup",
                    "Break-even alpha",
                ],
                rows,
                "llllrrrrr",
            )
        )
    return "\n\n".join(out) if len(out) > 1 else ""


def _columns() -> str:
    return """## Columns

Every row of `results.csv` / `results.json` has the same columns in every suite:
latency statistics over `repeats` timed samples (each sample is
`calls_per_sample` back-to-back calls, divided back to one call), throughput
(`batch` items, prompt tokens for `prefill`), the static cost neural-cost
traced (`flops`, `bytes`), and the roofline score against the device spec above:
`bound_ms` is the time the device could not beat, `roofline_efficiency` is
bound ÷ measured. `bound_violation` marks a measurement more than 10% faster
than its lowest valid bound (cache-aware when the working set fits in cache),
which would falsify the model. Suite-specific values are in `extra`.

`peak_allocated_bytes` is the most memory the framework's allocator had
allocated during the timed calls, and `peak_reserved_bytes` what it held from
the device. Where a backend exposes no such counter the value is empty, not
zero; the Coverage table counts the cases that have one. How each is measured:

- PyTorch CUDA: the allocator's peak counters, reset after warmup.
- PyTorch CPU: the high-water mark of the profiler's allocation timeline plus
  the parameters and inputs live before it.
- PyTorch MPS: MPS has no peak counter, so the peak is sampled with
  `torch.mps.current_allocated_memory()` after every op of one extra, untimed
  call. Memory freed inside a single op is missed, and a compiled function
  runs eagerly while sampled, so its figure is the eager peak. Reserved is the
  largest `torch.mps.driver_allocated_memory()` sampled before timing and after
  each timed sample.
- JAX: the device allocator's `peak_bytes_in_use` (GPU, TPU, jax-mps). The
  counter cannot be reset, so it counts only when this case raised it, falling
  back to XLA's compiled memory plan, which exists only for jitted functions.
  Eager cases on the CPU (no allocator statistics) therefore have no value.
  The compiled plan of an eager function would understate it, since compiling
  fuses away intermediates, and the process's resident set size does not grow
  once warmup has sized the heap, so neither stands in for it.
  jax-mps gives no compiled plan, so its cases run from the smallest estimated
  footprint to the largest; one that still does not raise the counter has no
  value, and the Coverage table's Note says why.
- TensorFlow: the allocator's peak, reset after warmup. TensorFlow's default
  CPU allocator keeps no statistics, so CPU workers run with
  `TF_CPU_ALLOCATOR_USE_BFC=true`, the BFC allocator the GPU uses. CPU timings
  are therefore taken with that allocator, not TensorFlow's default."""


#: Hand-written notes kept next to ``results.json`` (diagnoses of anomalies, upstream
#: issues). ``render`` copies them into ``REPORT.md`` so ``regenerate`` keeps them.
NOTES_FILE = "NOTES.md"


def render(
    payload: dict, figure_paths: dict[str, Path] | None = None, out_dir: Path | None = None
) -> str:
    """The full Markdown report, including ``out_dir/NOTES.md`` when it exists."""
    parts = [
        _header(payload),
        _devices(payload),
        _coverage(payload["results"]),
    ]
    violations = [r for r in payload["results"] if r.get("bound_violation")]
    if violations:
        parts.append(
            f"> **{len(violations)} measurement(s) beat their lower bound:** "
            + ", ".join(f"`{r['case_id']}`" for r in violations)
        )
    if figure_paths:
        figures = ["## Figures"]
        for title, path in figure_paths.items():
            rel = path.relative_to(out_dir) if out_dir is not None else path
            figures.append(f"![{title}]({rel.as_posix()})")
        parts.append("\n\n".join(figures))
    notes = out_dir / NOTES_FILE if out_dir is not None else None
    if notes is not None and notes.is_file():
        parts.append("## Notes\n\n" + notes.read_text(encoding="utf-8").strip())
    parts += [_summaries(payload), _results(payload), _columns()]
    return "\n\n".join(p for p in parts if p) + "\n"


def console_summary(payload: dict) -> str:
    """Fixed-width summary printed at the end of every run."""
    run = payload["run"]
    lines = [
        f"Run {run['run_id']} · {run.get('duration_seconds', '?')} s · "
        f"{run.get('machine', '?')} · commit {(run['git'].get('commit') or 'unknown')[:12]}"
        + (" (+ local changes)" if run["git"].get("dirty") else ""),
        f"  {'suite':<11}{'framework':<12}{'device':<7}" + "".join(f"{s:>12}" for s in STATUSES),
    ]
    for (suite, framework, device), (counts, reason) in _groups(payload["results"]).items():
        cells = f"  {reason}" if reason else "".join(f"{counts[s]:>12}" for s in STATUSES)
        lines.append(f"  {suite:<11}{FRAMEWORK_LABELS[framework]:<12}{device:<7}{cells}")
    violations = sum(1 for r in payload["results"] if r.get("bound_violation"))
    lines.append(f"  bound violations: {violations}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Figures (optional: need matplotlib)
# ---------------------------------------------------------------------------

_COLORS = {"torch": "#1f77b4", "jax": "#2ca02c", "tensorflow": "#ff7f0e"}
_MARKERS = {"models": "o", "llm": "s", "validation": "^"}


def write_figures(payload: dict, fig_dir: Path) -> dict[str, Path]:
    """Roofline and batch-scaling figures; nothing (and no error) without matplotlib."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return {}
    measured = [r for r in payload["results"] if r["status"] == OK]
    if not measured:
        return {}
    fig_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    devices = [
        d
        for d in _ordered((r["device"] for r in measured), DEVICES)
        if payload["hardware"].get(d, {}).get("peak_flops")
    ]
    if devices:
        fig, axes = plt.subplots(1, len(devices), figsize=(6 * len(devices), 4.5), squeeze=False)
        for ax, device in zip(axes[0], devices, strict=True):
            spec = payload["hardware"][device]
            rows = [r for r in measured if r["device"] == device and r["arithmetic_intensity"]]
            intensities = [r["arithmetic_intensity"] for r in rows] or [1.0]
            lo, hi = (
                min(intensities + [spec["ridge_point"]]) / 4,
                max(intensities + [spec["ridge_point"]]) * 4,
            )
            xs = [lo * (hi / lo) ** (i / 200) for i in range(201)]
            ax.plot(
                xs,
                [min(spec["peak_flops"], x * spec["memory_bandwidth"]) / 1e9 for x in xs],
                "k-",
                lw=1.2,
                label="roofline",
            )
            for r in rows:
                ax.scatter(
                    r["arithmetic_intensity"],
                    r["achieved_gflops"],
                    s=22,
                    alpha=0.75,
                    color=_COLORS.get(r["framework"], "grey"),
                    marker=_MARKERS.get(r["suite"], "x"),
                    facecolors="none" if r["variant"] == "eager" else None,
                )
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_title(f"{device}: {spec['name']}")
            ax.set_xlabel("Arithmetic intensity (FLOP/byte)")
            ax.set_ylabel("Achieved GFLOP/s")
            ax.grid(True, which="both", alpha=0.2)
        handles = [
            plt.Line2D([], [], color=c, marker="o", ls="", label=FRAMEWORK_LABELS[f])
            for f, c in _COLORS.items()
        ]
        handles += [
            plt.Line2D([], [], color="grey", marker=m, ls="", label=s) for s, m in _MARKERS.items()
        ]
        fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False)
        fig.suptitle("Roofline (hollow = eager, filled = compiled)")
        fig.tight_layout(rect=(0, 0.08, 1, 1))
        paths["Roofline"] = fig_dir / "roofline.png"
        fig.savefig(paths["Roofline"], dpi=130)
        plt.close(fig)

    models = [r for r in measured if r["suite"] == "models"]
    workloads = sorted({r["workload"] for r in models})
    if workloads and len({r["batch"] for r in models}) > 1:
        fig, axes = plt.subplots(
            1, len(workloads), figsize=(4.2 * len(workloads), 4), squeeze=False
        )
        styles = {d: s for d, s in zip(DEVICES, ("-", "--", "-.", ":"), strict=True)}
        for ax, workload in zip(axes[0], workloads, strict=True):
            series: dict[tuple, list] = defaultdict(list)
            for r in models:
                if r["workload"] == workload:
                    series[(r["framework"], r["variant"], r["device"])].append(
                        (r["batch"], r["latency_median_ms"])
                    )
            for (framework, variant, device), points in sorted(series.items()):
                points.sort()
                ax.plot(
                    [p[0] for p in points],
                    [p[1] for p in points],
                    styles.get(device, "-"),
                    marker="o" if variant == "compiled" else "x",
                    color=_COLORS.get(framework, "grey"),
                    label=f"{FRAMEWORK_LABELS[framework]} {variant} {device}",
                    ms=4,
                )
            ax.set_xscale("log", base=2)
            ax.set_yscale("log")
            ax.set_title(workload)
            ax.set_xlabel("Batch")
            ax.set_ylabel("Median latency (ms)")
            ax.grid(True, which="both", alpha=0.2)
        handles, labels = axes[0][0].get_legend_handles_labels()
        fig.legend(
            handles, labels, loc="lower center", ncol=min(6, len(labels)), frameon=False, fontsize=8
        )
        fig.tight_layout(rect=(0, 0.14, 1, 1))
        paths["Latency vs batch (models)"] = fig_dir / "models_batch_scaling.png"
        fig.savefig(paths["Latency vs batch (models)"], dpi=130)
        plt.close(fig)
    return paths


def regenerate(results_json: Path, figures: bool = True) -> dict[str, Path]:
    """Rewrite ``results.csv``, ``REPORT.md`` and figures next to ``results_json``."""
    from benchmarks.harness import write_outputs

    payload = json.loads(Path(results_json).read_text(encoding="utf-8"))
    return write_outputs(payload, Path(results_json).parent, figures=figures)
