# RxNetGen

The reaction network generator & event table exploration.

RxNetGen builds reaction networks and explores event tables for KMC
simulation.  The chemical core (systems, graphs, geometry, dataclasses and
array-api helpers) is provided by the
[`graphatoms`](https://github.com/LiuGaoyong/GraphAtoms) package; RxNetGen
depends on it and provides the application layer: configuration, reaction
network storage/commands, runners, parallel executors, reaction/event classes
and the CLI entry points.

## Installation

```bash
pip install -e .
```

Or with `uv` / `pixi`:

```bash
uv sync
pixi install
```

## CLI entry points

| Command | Description |
| --- | --- |
| `rxnetgen-config` | Resolve and print the Hydra/OmegaConf run configuration |
| `rxnetgen-run` | Launch a run (`run_type=otfkmc` or `run_type=rxngen`) |
| `rxnetgen-network` | Inspect and visualize a stored reaction network |

## Module structure

```
src/rxnetgen/
├── config/       # Hydra/OmegaConf configuration (atoms, bonds, calculator)
├── network/      # Reaction network: scheduler, recorder, metadata, ITLEE registry
├── parallel/     # Executors (serial, multiprocessing, joblib, ray)
├── reaction/     # Reaction classes and KMC events
├── runner/
│   ├── common/   # Runner base class and the task helpers run by workers
│   ├── base/     # Base exploration / OTF-KMC / RxnGen classes
│   ├── exploration.py, otfkmc.py, rxngen.py   # The runners used by `rxnetgen-run`
│   └── ray/      # Ray-native runners (needs the `ray` extra)
└── utils/        # ASE helpers, adsorption sites, Voronoi candidates
tests/
├── unit/         # pytest suite (default `testpaths`)
├── benchmark/    # Slow, manual benchmark / debug scripts
└── data/         # Test datasets
```

`rxnetgen.runner.v2.*` and `rxnetgen.runner.general.*` still import, as
deprecated aliases of the new paths.

## Running tests

```bash
uv sync
uv run pytest
```

Install optional backends with `uv sync --extra nequip` (NequIP calculator,
pulls in torch). Ray comes with the `dev` group; for a runtime install use
`pip install 'rxnetgen[ray]'`.
