# Benchmark results

`python benchmarks/run.py` writes each run to its own folder,
`<machine>/<UTC time>-<commit>/`, with the same three files every time:

| File | Contents |
|---|---|
| `results.json` | Run metadata (time, commit, branch, dirty flag, versions of every framework and plugin, CUDA/cuDNN, OS, CPU, RAM, command line, settings), each device's roofline spec, and one row per case |
| `results.csv` | The same rows, one column each |
| `REPORT.md` | The same tables for every run (plus `figures/` when matplotlib is installed) |

An optional hand-written `NOTES.md` in a run folder (diagnoses of anomalies,
upstream issues) is copied into that run's `REPORT.md`.

`<machine>/LATEST` names the newest run. See
`docs/src/content/docs/benchmarks.md` for the schema and how to produce new
results, including free CUDA runs on Colab or Kaggle.

## Current results

| Run | Contents |
|---|---|
| `apple-m3/20261130T234313Z-28daa39/` | Full `run.py` (models, llm, validation) for PyTorch, JAX and TensorFlow on an Apple M3 CPU and GPU (MPS) at `28daa39`: 275 cases ran, 0 errors, 0 bound violations |

## Archived results (old format)

These predate the unified runner. They were produced by the separate CPU, GPU,
LLM and validation scripts, which used different models, batch sizes and file
formats, so they are not directly comparable with `run.py` output. Rerun them
before comparing.

| Directory | Contents | Produced |
|---|---|---|
| `apple-m3/` (the top-level files, not the timestamped run folder) | Validation (torch CPU/MPS, JAX CPU/MPS, TF CPU), CPU sweep (torch, JAX, TF), MPS sweep (torch, JAX; batches that do not fit in 16 GB skipped) and the LLM benchmark, with reports and figures | 2026-11-23: validation, CPU and LLM at `cb36a1c`; MPS sweep with the memory fix in `5b8cbb1`. The JAX and TensorFlow CPU records and the JAX MPS records predate the shared model configs (#86) and ran smaller networks than PyTorch |
| `tesla-t4/` | Quick validation (torch CUDA/CPU, JAX GPU/CPU, TF GPU) on a Colab T4 | 2026-11-24 at `fa0e978` |
