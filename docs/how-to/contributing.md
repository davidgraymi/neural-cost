---
title: "Contribute"
description: "Development setup, formatting and the release-please release pipeline."
---

For local development or running benchmarks directly from the source repository:

```bash
git clone https://github.com/davidgraymi/neural-cost.git
cd neural-cost
pip install -e '.[dev,torch,jax,tensorflow]'
```

## Development

Format and lint the codebase with a single command:

```bash
# Auto-format and fix linting in place:
python scripts/format.py
# Or using the shell wrapper:
./scripts/format.sh
# Or via Make:
make format

# Check formatting and linting without modifying files:
python scripts/format.py --check

# Type check src/neural_cost with mypy:
mypy
# Or run both checks, as CI does:
make check

# Test coverage (install torch, jax and tensorflow first, as CI's coverage job does):
make coverage
```

The formatter and linter cover `src`, `tests`, `scripts`, `benchmarks` and `examples`.
mypy checks all of `src/neural_cost` with no per-module exemptions. Fix type errors rather
than silencing them; a `# type: ignore[code]` needs a comment saying why.

CI measures coverage on every pull request. On each push to `main` it also writes the
figure to `coverage.json` on the `badges` branch, which the README badge reads. Don't
edit that branch by hand.

## Documentation

The docs are built with [Zensical](https://zensical.org/) from `docs/` and
`zensical.toml`, and published at `/neural-cost/docs/` next to the Astro landing page
in `website/`.

```bash
make docs-serve   # live preview
make docs         # strict build into site/, as CI runs it
```

Pages are grouped by [Diátaxis](https://diataxis.fr/). Give each page one job:

| Section | The reader wants to | Write |
|---|---|---|
| Tutorials | learn by doing | one guided path with output at each step |
| How-to guides | finish a task | the steps, assuming they know the basics |
| Reference | look something up | complete, neutral facts |
| Explanation | understand why | background, trade-offs and limits |

To add a page, create it in the matching `docs/` folder (`tutorials/`, `how-to/`,
`reference/` or `explanation/`), add it to `nav` in `zensical.toml`, and link other
pages by relative path (`../reference/cli.md`). If you move a page, add its old path to
`redirect_maps` so existing links keep working.

CI runs every Python example in the docs and README, each page's blocks in order in one
namespace, and checks that every `neural-cost` command parses. Write examples a reader
can paste and run. If one can't run in CI (it needs a GPU or the network, or it's a
fragment), put `<!-- test: skip (reason) -->` on the line above it. If later blocks
depend on it, add a hidden `<!-- test: run ... -->` comment with an offline stand-in,
which CI runs in its place.

Each tutorial has a Colab notebook in `examples/notebooks/`, generated from the
tutorial page. After editing a tutorial, regenerate them:

```bash
python scripts/notebooks.py
```

The [Python API reference](../reference/api/index.md) is rendered from the docstrings,
which use Google style (`Args:`, `Returns:`, `Raises:`, `Attributes:`); ruff enforces
it. When you add a public name, place it on a page in `PAGES` in
`scripts/api_reference.py` and regenerate the pages:

```bash
python scripts/api_reference.py
```

The [CLI reference](../reference/cli.md) is generated from the command-line parser.
After changing a command or option, regenerate it:

```bash
python scripts/cli_reference.py
```

## Versioning & Releases

Releases are automated with [release-please](https://github.com/googleapis/release-please)
(`.github/workflows/publish.yml`) and published to PyPI with trusted publishing. The version
lives in `pyproject.toml`. Never edit it, `CHANGELOG.md` or the tags by hand.

1. PRs are squash-merged and **the PR title becomes the commit message**, so it must follow
   [Conventional Commits](https://www.conventionalcommits.org/). The `Conventional PR title`
   CI check enforces this.
2. On every push to `main`, release-please opens or updates a `chore: release X.Y.Z` PR. That
   PR bumps the version in `pyproject.toml`, `uv.lock` and `.release-please-manifest.json`,
   and adds the release notes to [`CHANGELOG.md`](https://github.com/davidgraymi/neural-cost/blob/main/CHANGELOG.md).
3. Merging the release PR tags `vX.Y.Z` and creates the GitHub release. The release is then
   built once and the test suite runs against the built wheel, not the source tree, on
   Python 3.11 and 3.14. Only if it passes are the sdist and wheel published to PyPI. Then
   the website is deployed from the release tag, and the benchmark lower-bound validation
   runs against the published wheel as a report. Merge the release PR when you want to
   ship. Until then, further changes just accumulate in it.

The website only changes with a release, so it always matches the version on PyPI. To fix
the docs between releases, merge the fix and run the *Pages* workflow by hand from `main`
(Actions > Pages > Run workflow).

| Commit type | Version bump | In the changelog? |
|---|---|---|
| `feat!:`, `fix!:` or a `BREAKING CHANGE:` footer | Major (`X.0.0`) | Yes |
| `feat:` | Minor (`0.X.0`) | Yes, under Features |
| `fix:`, `perf:`, `revert:` | Patch (`0.0.X`) | Yes |
| `docs:` | Patch, when it is the only change type | Yes, under Documentation |
| `refactor:`, `style:`, `test:`, `build:`, `ci:`, `chore:` | None by themselves | No |

Commits that only touch `.github/`, `benchmarks/`, `docs/`, `website/`, `zensical.toml`, `examples/` or `tests/` are left out
of releases entirely, because they don't change the published package.

