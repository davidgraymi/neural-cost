---
title: "Gate CI on a performance budget"
description: "Fail a build when a model's memory footprint or latency floor exceeds a budget."
---

`neural-cost audit` checks an architecture against budgets you set, prints a pass or
fail for each, and exits with status `1` if any budget is exceeded. A CI step that runs
it fails the build when a change makes the model too big or too slow.

The latency it checks is the **theoretical latency floor**: the roofline lower bound
on the target hardware, not a measured time. It needs no GPU, so it runs on any CI
runner. To gate on a *measured* regression instead, see
[Compare two runs](compare-runs.md); to check measured budgets inside your test
suite, see [Check performance budgets in pytest](pytest-budgets.md).

## Set the budgets

Pass the architecture (or a Hugging Face model ID) and one or more budgets:

| Budget | Option |
|---|---|
| Memory footprint | `--max-vram 16GB` |
| Latency floor | `--max-latency-ms 50` |
| Arithmetic intensity | `--min-arithmetic-intensity 100` |
| KV cache fragmentation (paged attention) | `--max-fragmentation-ratio 0.1` |

```bash
neural-cost audit mistralai/Mistral-7B-v0.1 --max-vram 16GB --max-latency-ms 25.0
```

## Fix the target hardware

Without hardware options, `audit` detects the machine it runs on, and CI runners vary.
Pass the peak FLOP/s and memory bandwidth of the device you deploy to, so every run
checks against the same hardware:

```bash
neural-cost audit \
    --arch transformer --batch-size 1 --seq-len 2048 \
    --embed-dim 4096 --num-heads 32 --num-layers 32 \
    --max-vram 16GB --max-latency-ms 50 \
    --peak-flops 312e12 --memory-bandwidth 2.0e12 --device-name A100
```

```text
AUDIT FAILED: 1 constraint(s) violated.
┌─ Neural Cost Performance Audit Gate ───────────────────────────────────────
│  Architecture:   transformer (fp16)
│  Target Device:  A100 (ridge: 156.0 FLOP/B)
│  Regime:         COMPUTE-BOUND
├─ Budget Assertions ────────────────────────────────────────────────────────
│  [✓ PASS] VRAM Footprint         target: <= 16.00 GB     actual: 13.00 GB     (OK)
│  [✗ FAIL] Latency Floor          target: <= 50.00 ms     actual: 91.63 ms     (Exceeded by 41.63 ms)
├─ Recommendations ──────────────────────────────────────────────────────────
│  • Workload is compute-bound; consider pruning, quantization, or higher TFLOP/s hardware.
└────────────────────────────────────────────────────────────────────────────
```

This exits with status `1`, so the CI step fails.

## Add the step to CI

In GitHub Actions:

```yaml
- run: pip install neural-cost
- name: Performance budget
  run: |
    neural-cost audit --arch transformer --seq-len 2048 --embed-dim 4096 \
      --num-heads 32 --num-layers 32 --max-vram 16GB --max-latency-ms 100 \
      --peak-flops 312e12 --memory-bandwidth 2.0e12 --device-name A100
```

The core package has no dependencies, so the install is fast.

## Read the result in a script

`--json` prints the status, the metrics and each check:

```bash
neural-cost audit --arch mlp --in-features 1024 --out-features 1024 --max-vram 1GB --json
```

The top-level `status` is `PASS` or `FAIL`, and `checks` lists each budget with its
target, actual value and whether it passed. The exit status is the same as without
`--json`.

Every option is listed in the [CLI reference](../reference/cli.md#neural-cost-audit).
