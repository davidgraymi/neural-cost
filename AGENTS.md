# AGENTS.md

Guidance for AI coding agents working in this repository, and for agents
*using* neural-cost elsewhere.

## Using neural-cost (any project)

The full usage guide is the agent skill at
[`skills/neural-cost/SKILL.md`](skills/neural-cost/SKILL.md). It is also bundled
with the installed package:

```bash
neural-cost skill --install ~/.claude/skills   # Claude Code (personal); or .claude/skills
neural-cost skill --agents-md >> AGENTS.md     # paste-able section for other agents
```

In Claude Code you can also install it as a plugin:
`/plugin marketplace add davidgraymi/neural-cost`, then
`/plugin install neural-cost@neural-cost`.

Reporting rule: always state the device, batch size, number of timed runs, timing
spread and coverage. Never quote a roofline efficiency without saying how much of the
workload it covers.

## Working on this repository

- Layout: library in `src/neural_cost/` (adapters in `adapters/`, CLI in `cli/`),
  tests in `tests/`, examples in `examples/`, documentation in `docs/` (built by
  Zensical from `zensical.toml`), and the Astro landing page in `website/`.
- The core package must keep **zero mandatory dependencies**. Import torch, jax,
  tensorflow and numpy lazily, and guard tests with `pytest.importorskip`.
- Format and lint: `uv run --extra dev python scripts/format.py` (CI runs it with `--check`).
- Type check: `uv run --extra dev mypy` (CI runs it). `src/neural_cost` has no mypy
  exemptions; fix type errors instead of adding `[[tool.mypy.overrides]]` or bare ignores.
- Tests: `uv run --extra dev --extra torch --extra jax python -m pytest tests/`. Add `--cov`
  for coverage; CI's coverage job (all frameworks) fails below `fail_under` in `pyproject.toml`.
- Benchmarks: `python benchmarks/run.py` (or `make bench`) runs every suite. A new
  benchmark is a suite module in `benchmarks/suites/` that plans cases and times them
  with `harness.measure()`, so it gets the same timing, columns and metadata as the rest.
- When you change a public API, update `skills/neural-cost/SKILL.md` and the matching page
  in `docs/`. Keep `README.md` short: change it only when the install or quickstart changes.
  `tests/test_skill.py` executes the skill's Python examples and checks its CLI
  commands exist, so a stale skill fails CI.
- Docs follow [Diátaxis](https://diataxis.fr/): put a page in `docs/tutorials/` (a
  lesson for newcomers), `docs/how-to/` (steps for one task), `docs/reference/` (what
  each option does) or `docs/explanation/` (why and how it works), add it to `nav` in
  `zensical.toml`, and link pages by relative `.md` path. A moved page gets an entry in
  `redirect_maps`. `make docs` builds with `--strict`, as CI does, so broken links fail.
- `docs/reference/cli.md` is generated from the argparse parser. After changing a command
  or option, run `python scripts/cli_reference.py`; `tests/test_cli_reference.py` fails
  until you do, and also requires help text on every option.
- Docstrings in `src/neural_cost` use Google style (`Args:`, `Returns:`, `Raises:`,
  `Attributes:`), enforced by ruff's `D` rules, and plain ``code`` rather than Sphinx
  roles such as `:func:`. They render as the Python API reference. A new public name
  goes on a page in `PAGES` in `scripts/api_reference.py`; run it to regenerate
  `docs/reference/api/`. `tests/test_api_reference.py` fails until you do.
- `tests/test_docs.py` runs every ```python block in `docs/` and `README.md` (each page in
  order, like a notebook) and parses every `neural-cost` command in ```bash blocks. Write
  complete examples; mark a block that can't run in CI with
  `<!-- test: skip (reason) -->` on the line above it.
- Commit messages and PR titles follow Conventional Commits (`feat:`, `fix:`, `docs:`).
  PRs are squash-merged, so the PR title is what release-please reads to choose the
  next version and write `CHANGELOG.md`. Never bump the version in `pyproject.toml`,
  edit `CHANGELOG.md` or push tags by hand: merging release-please's release PR does that.
