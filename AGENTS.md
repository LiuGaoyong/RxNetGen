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
  comments, docstrings, commit messages and this file stay in English.
- **Environments: uv first.** Create and manage the virtual environment with
  `uv`. Use `pixi` only to refresh `pixi.lock` (`pixi lock`); do not use
  `pixi install`, `pixi run` or `pixi shell` to run code.

## Project overview

RxNetGen builds reaction networks for kinetic Monte Carlo (KMC) simulations of
catalytic systems: it explores events (reactions, adsorption, desorption) on
the fly with dimer / NEB searches, stores them in a reaction network, and runs
OTF-KMC or a reaction-network generator on top of it.

```
src/rxnetgen/
├── config/       # Hydra/OmegaConf config dataclasses + YAML groups
├── network/      # ReactionNetwork: databases, metadata table, recorder,
│                 # scheduler, ITLEE equivalence registry, `rxnetgen-network`
├── parallel/     # Executors: serial, multiprocessing, joblib, ray
├── reaction/     # EventBase, Reaction, Adsorption, Desorption
├── runner/
│   ├── common/   # RunnerABC, task helpers (`_helper.py`, `_helper_tasks.py`)
│   ├── base/     # Base exploration / OTF-KMC / RxnGen classes
│   ├── exploration.py, otfkmc.py, rxngen.py   # Runners used by `rxnetgen-run`
│   ├── ray/      # Ray-native runners (actor owns the network)
│   └── v2/, general/   # Deprecated import aliases only, do not add code
└── utils/        # asetools (opt/dimer/NEB/vib), adsorption, aseqhull
tests/
├── unit/         # pytest suite (`testpaths`)
├── benchmark/    # Slow/manual scripts, not run by default
└── data/         # Test datasets (large; do not regenerate casually)
examples/         # Slurm/run scripts for real systems
```

Entry points (`[project.scripts]`): `rxnetgen-config`
(`rxnetgen.config:print_config`), `rxnetgen-network`
(`rxnetgen.network:main`), `rxnetgen-run` (`rxnetgen.runner:run`).

## Environment and commands

```bash
uv sync                       # project + dev group (includes the ray extra)
uv sync --extra nequip        # add the NequIP calculator (pulls in torch)
uv sync --group notebook      # jupyterlab / chemiscope / nglview
uv run ruff check src tests
uv run ruff format src tests
uv run pytest                 # runs tests/unit
pixi lock                     # only after changing dependencies
```

After changing dependencies in `pyproject.toml`, run `uv lock` **and**
`pixi lock`; never hand-edit either lock file or resolve their merge
conflicts by hand.

## Testing notes

- On some machines a single pytest session that starts Ray several times
  hangs (Ray workers fail to register). If that happens, run the Ray tests
  one per process, e.g.
  `uv run pytest tests/unit/test_runner_ray_integration.py::<name>`, and run
  `uv run ray stop --force` between runs.
- Tests find data via `Path(__file__).parent.parent / "data"`.
- Add a regression test under `tests/unit/` for every bug fix.

## Code conventions

- Python >= 3.12, ruff with line length 80, Google-style docstrings.
- Ray is optional (`rxnetgen[ray]`): import it lazily or behind
  `try/except ImportError`; `import rxnetgen.runner` must work without Ray.
- The Ray runner keeps a single-writer rule: only the network actor touches
  the network storage, and actor methods must not `await`.
- Use `graphatoms.utils.*` (bytestool, parser); `rxnetgen.utils.bytestool`
  and `rxnetgen.utils.parser` no longer exist.
- Build calculators with `rxnetgen.runner.common._helper.get_calculator`
  (per-process cache) instead of calling `hydra_parse` on
  `config.calculator`.
- Changes that alter numerical results (energies, rates, convergence or
  termination criteria) need the user's explicit approval; say so up front.
