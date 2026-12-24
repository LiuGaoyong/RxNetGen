# AGENTS.md

Guidance for AI coding agents working in this repository.

## Ground rules

- **Never commit.** Do not run `git commit`, `git push`, `git rebase`,
  `git merge`, `git stash`, `git reset --hard` or anything else that creates
  commits or rewrites history, unless the user explicitly asks for it in the
  current conversation. Leave changes as uncommitted edits for the user to
  review.
- **Reply in Chinese.** Answer the user in Simplified Chinese by default,
  unless they write in another language or ask for one. Code, identifiers,
  comments, docstrings, commit messages, `docs/en/`, and this file stay in
  English, while Simplified Chinese user documentation lives under `docs/zh/`.
- **Environments: uv first.** Create and manage the virtual environment with
  `uv`. Use `pixi` only to refresh `pixi.lock` (`pixi lock`); do not use
  `pixi install`, `pixi run` or `pixi shell` to run code. Whenever
  `pyproject.toml` is modified — including updating `version` or changing
  dependencies / build metadata — run **both** `uv lock` and `pixi lock` in
  the same change so `uv.lock` and `pixi.lock` stay synchronized with the
  workspace. Do not bump `version` in `pyproject.toml` unless the user
  explicitly asks for it.
- **Changelog linked to PyPI.** Keep `CHANGELOG.md` synchronized with actual
  published releases on PyPI (`https://pypi.org/pypi/rxnetgen/json` /
  `https://pypi.org/project/rxnetgen/#history`). Published version headings,
  release dates (`YYYY-MM-DD`), and bottom reference links
  (`https://pypi.org/project/rxnetgen/<version>/`) must match PyPI releases,
  while unpublished changes stay under the planned next version heading
  (e.g., `## [0.1.0] - Unreleased`).

## Project overview

RxNetGen builds reaction networks for kinetic Monte Carlo (KMC) simulations of
catalytic systems: it explores events (reactions, adsorption, desorption) on
the fly with dimer / NEB searches, stores them in a reaction network, and runs
OTF-KMC or a reaction-network generator on top of it.

```
src/rxnetgen/
├── analysis/     # Post-processing: multi-(T,P) pathways, pykmclib export, MKM/DRC/UQ, dynamics
├── config/       # Hydra/OmegaConf config dataclasses + YAML groups
├── network/      # ReactionNetwork: databases, metadata table, recorder,
│                 # scheduler, ITLEE equivalence registry, superbasin, `rxnetgen-network`
├── parallel/     # Unified `arrayff.parallel` adapter & `parallel="auto"` resolver
├── reaction/     # EventBase, Reaction, ReactionER, Adsorption, ActivatedAdsorption, Desorption
├── runner/
│   ├── common/   # RunnerABC, unified `_RxNetComputeWorker`, `_substrate`, `_orchestrator`
│   ├── base/     # Unified OTF-KMC (`otfkmc.py`) & RxnGen (`rxngen.py`) runners
│   └── exploration.py  # Exploration engine (surface/bulk/adsorption + parallel vib)
└── utils/        # asetools (opt/NEB/vib), saddle_search, adsorption (Adsorption 0.4), aseqhull
tests/
├── unit/         # pytest suite (`testpaths`)
├── benchmark/    # Slow/manual scripts, not run by default
└── data/         # Test datasets (large; do not regenerate casually)
examples/         # Catalytic workflows (Pd-Cluster, PdZn-MSR, Pd2Cu-CO2-Ethanol)
```

Entry points (`[project.scripts]`): `rxnetgen-config`
(`rxnetgen.config:print_config`), `rxnetgen-network`
(`rxnetgen.network:main`), `rxnetgen-run` (`rxnetgen.runner:run`).

## Environment and commands

```bash
uv sync                       # project + dev group (includes the ray extra)
uv sync --extra nequip        # add the NequIP calculator (pulls in torch)
uv sync --group notebook      # jupyterlab / chemiscope / nglview
uv run ruff check src tests examples
uv run ruff format --check src tests examples
uv run pyright
uv run pytest -k "not ray_daemon"   # runs tests/unit (run ray_daemon tests per process)
pixi lock                           # after any version or dependency change in pyproject.toml
```

Whenever `pyproject.toml` changes (including bumping `version` or modifying
dependencies), run `uv lock` **and** `pixi lock` (verify with
`uv lock --check` and `pixi lock --check`); never hand-edit either lock file
or resolve their merge conflicts by hand. Keep `pyproject.toml` and `uv.lock`
pinned to official PyPI (`https://pypi.org/simple`) rather than local mirrors.

## Testing notes

- On some machines a single pytest session that starts Ray several times
  hangs (Ray workers fail to register). Run `ray_daemon` tests one per process
  with `RAY_USAGE_STATS_ENABLED=0` and run `uv run ray stop --force` between
  runs.
- Tests find data via `Path(__file__).parent.parent / "data"`.
- Add a targeted test under `tests/unit/` for every bug fix, and name test
  files and functions after the behavior under test (never include specific
  version numbers or `regression`/`regressions` wording in test file or
  function names).

## Code conventions

- Python >= 3.12, ruff with line length 80, Google-style docstrings.
- Distributed backends (`rxnetgen[ray]`, `rxnetgen[mpi]`, `rxnetgen[dask]`,
  `rxnetgen[dask-mpi]`) are optional: import them lazily or behind
  `try/except ImportError`; `import rxnetgen.runner` and `import rxnetgen.parallel`
  must work with both `ray` and `mpi4py` absent, and `parallel="auto"` must not
  call `MPI_Init()` when `world_size <= 1`.
- All unified runners keep a single-writer rule: only the driver process
  mutates `ReactionNetwork` storage, while worker pools run pure compute tasks.
- Use `graphatoms.utils.*` (bytestool, parser); `rxnetgen.utils.bytestool`
  and `rxnetgen.utils.parser` no longer exist.
- Build calculators with `rxnetgen.runner.common._helper.get_calculator`
  (per-process cache) instead of calling `hydra_parse` on
  `config.calculator`.
- Changes that alter numerical results (energies, rates, convergence or
  termination criteria) need the user's explicit approval; say so up front.
