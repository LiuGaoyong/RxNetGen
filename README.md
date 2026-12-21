# RxNetGen

[![Conda Version](https://img.shields.io/conda/vn/conda-forge/rxnetgen.svg)](https://anaconda.org/conda-forge/rxnetgen)
[![Conda Downloads](https://img.shields.io/conda/dn/conda-forge/rxnetgen.svg)](https://anaconda.org/conda-forge/rxnetgen)
[![PyPI version](https://img.shields.io/pypi/v/rxnetgen)](https://pypi.org/project/rxnetgen/)
[![PyPI Downloads](https://static.pepy.tech/badge/rxnetgen)](https://pepy.tech/projects/rxnetgen)

On-the-fly reaction network exploration and kinetic Monte Carlo (OTF-KMC) simulation for catalytic systems.

RxNetGen discovers surface reactions, bulk diffusion events, adsorption, and desorption on the fly using minimum-mode saddle-point and NEB searches, stores them in a reusable graph-indexed reaction network, and runs either **OTF-KMC** (`run_type=otfkmc`) or **reaction-network generation** (`run_type=rxngen`). The core chemical graph and geometry primitives are provided by [`graphatoms`](https://github.com/LiuGaoyong/GraphAtoms); RxNetGen builds the application layer on top of it: Hydra/OmegaConf configuration, persistent network storage, exploration orchestration, parallel/Ray execution, rate models, local saddle recycling, superbasin acceleration, and CLI entry points.

## Key Capabilities

- **On-the-fly event discovery & graph reuse**:
  - Surface saddle searches, Voronoi-guided bulk NEB searches, and automated gas adsorption/desorption discovery.
  - Supports both local-environment reuse (`exploration.search_mode=cluster`, `event.reuse_mode=subgraph`) and full-system graph isomorphism reuse (`exploration.search_mode=system`, `event.reuse_mode=graph`), with optional ITLEE geometric tolerance (`geometry.tolerance`) and automatic `delta_halving` on reconstruction drift.
  - Deterministic prefix-ordered stopping (`legacy` Xu-Henkelman / Williams, `batch_plateau`, `fixed_budget`), IP-SPS early pruning, and pre-vibration deduplication.
- **Thermally Accessible Window (TAW) stopping & worker pre-screening**:
  - Optional `exploration.taw_kbt`, `exploration.taw_buffer_kbt`, and `exploration.taw_zpe_margin_ev` keep high-barrier events outside the thermally relevant window from resetting consecutive-old streaks or wasting TS/product vibration calculations.
- **Flexible rate & prefactor models (optional vibration)**:
  - `event.check_frequency=false` skips finite-difference Hessian evaluations entirely and validates TS/minima via force and minimum-mode curvature checks.
  - `event.prefactor_mode` supports `harmonic_tst` (default), `fixed` (constant Arrhenius prefactor `event.default_prefactor`), `lazy_harmonic` (defer TS/P vibrations until an event is newly accepted), and `vineyard` (classical harmonic TST frequency-product ratio).
- **Native saddle-point search backends (`saddle.method`)**:
  - `ase_dimer` (default): ASE `DimerControl` + `MinModeAtoms`.
  - `lanczos`: pure NumPy/SciPy matrix-free Lanczos minimum-mode search with L-BFGS or FIRE translation.
  - `gpr_dimer`: derivative-enhanced Gaussian Process (GP) surrogate saddle search with exact-PES verification, trust-radius / uncertainty guardrails, and automatic Lanczos fallback for large active subspaces (`saddle.gpr_max_dof`).
  - `artn`: Activation-Relaxation Technique nouveau (ARTn / r-ARTn, Jay et al. 2020/2022, Poberžnik et al. 2024 pARTn) with smooth reorientation, warm-started Lanczos, adaptive eigenvector climbing, and progressive perpendicular FIRE relaxation.
- **Local approximation guardrails & on-demand saddle recycling (`recycling.*`, `geometry.steric_clash_*`)**:
  - Pre-BKL steric clash filtering (`geometry.steric_clash_check`) drops candidate Kabsch-mapped events that collide with surrounding atoms.
  - On-demand local saddle recycling (`recycling.mode`: `off | rmsd_triggered | top_k | all`) re-converges matched saddle points in the current system environment and corrects rates via a thermodynamic-cycle electronic shift (or full local harmonic vibrations with `recycling.recompute_vib=true`), backed by an LRU cache.
  - Supports both **Method A** (full `System` with `FixAtoms` outside `recycling.active_radius`, selected when `recycling.cluster_cutoff_radius <= 0` or `inf`, default `-1.0`) and **Method B** (carved non-periodic local super-cluster when `0 < recycling.cluster_cutoff_radius < inf`).
  - Optional `recycling.verify_connectivity` (FIRE downhill probes from the recycled saddle) and `recycling.verify_product_graph` (post-apply product topology check with bounded resampling).
- **Superbasin / fast-slow KMC acceleration (`superbasin.scheme`)**:
  - `none` (default): standard BKL kinetics.
  - `askmc`: Accelerated Superbasin KMC with symmetric forward/reverse rate damping, separation-ratio floor (`askmc_gamma`), optional barrier cap, and reset on escape.
  - `reaction_scaling`: catalytic quasi-equilibrium reaction-channel scaling across distinct surface configurations (well suited for fast adsorbate diffusion).
  - `mcamc`: exact Absorbing Markov Chain superbasin escape (computing analytical mean first-passage escape times and exit probabilities, treating all gas-exchange channels strictly as absorbing exits to preserve open-system gas conservation).
  - State persists to `superbasin.json` for seamless restarts in both local `OTFKMC` and `RayOTFKMC`.
- **Parallel & distributed execution**:
  - `parallel=serial`, `multiprocessing`, or `ray` (persistent compute-worker actor pool with a single-writer `RayNetworkActor` owning all storage).

> **Backward compatibility**: All newly added features (`taw_kbt`, `check_frequency`, `prefactor_mode`, `saddle.method`, `steric_clash_check`, `recycling.mode`, `superbasin.scheme`) default to their original behavior (`off` / `none` / `ase_dimer` / `harmonic_tst`), preserving existing numerical results unless explicitly enabled.

## Installation

Python >= 3.12 is required. Environment management is `uv`-first:

```bash
uv sync                       # core + dev group (includes ray, pytest, ruff)
uv sync --extra nequip        # add NequIP MLIP calculator (pulls in torch)
uv sync --group notebook      # add jupyterlab, chemiscope, nglview
```

For standard `pip` installs:

```bash
pip install -e .
pip install -e '.[ray]'       # optional Ray backend
pip install -e '.[nequip]'    # optional NequIP backend
```

## CLI Entry Points

| Command | Description |
| --- | --- |
| `rxnetgen-config` | Resolve and print the Hydra/OmegaConf run configuration |
| `rxnetgen-run` | Launch a simulation (`run_type=otfkmc` or `run_type=rxngen`) |
| `rxnetgen-network` | Inspect, summarize, and visualize a stored reaction network |

### Quickstart Examples

Print the full resolved default configuration (including `saddle`, `recycling`, and `superbasin` sections):

```bash
uv run rxnetgen-config calculator=emt atoms=octahedron
```

Run an OTF-KMC simulation with native Lanczos saddle search, fixed prefactors, TAW stopping, Method A local recycling, and MCAMC superbasin acceleration:

```bash
uv run rxnetgen-run \
  calculator=emt \
  atoms=octahedron \
  run_type=otfkmc \
  parallel=serial \
  outputs=./kmc_out \
  event.temperature=500 \
  event.check_frequency=false \
  event.prefactor_mode=fixed \
  exploration.taw_kbt=15.0 \
  exploration.taw_buffer_kbt=3.0 \
  saddle.method=lanczos \
  geometry.steric_clash_check=true \
  recycling.mode=rmsd_triggered \
  recycling.cluster_cutoff_radius=-1.0 \
  superbasin.scheme=mcamc
```

Run with Ray distributed workers:

```bash
uv run rxnetgen-run \
  calculator=emt \
  atoms=octahedron \
  run_type=otfkmc \
  parallel=ray \
  parallel_workers=4 \
  outputs=./kmc_ray_out
```

## Configuration Reference (New Feature Groups)

| Config Group / Key | Default | Description |
| --- | --- | --- |
| `exploration.taw_kbt` | `-1.0` | Thermally accessible window in units of $k_B T$ (`<= 0` disables TAW). |
| `exploration.taw_buffer_kbt` | `0.0` | Buffer width above TAW (stored in catalog without resetting stopping streaks). |
| `exploration.taw_zpe_margin_ev` | `0.25` | Conservative ZPE safety margin (eV) for worker-side pre-vibration pruning. |
| `event.check_frequency` | `true` | Compute/validate vibrational frequencies (`false` uses force + curvature checks). |
| `event.prefactor_mode` | `harmonic_tst` | `harmonic_tst`, `fixed`, `lazy_harmonic`, or `vineyard`. |
| `event.default_prefactor` | `1e13` | Constant prefactor ($\text{s}^{-1}$) for `fixed` (and unvibrated fallback). |
| `saddle.method` | `ase_dimer` | Saddle search backend: `ase_dimer`, `lanczos`, `gpr_dimer`, or `artn`. |
| `saddle.lanczos_translator` | `lbfgs` | Translation optimizer for Lanczos/GPR-Dimer: `lbfgs` or `fire`. |
| `saddle.gpr_max_dof` | `45` | Max free DOFs (`3 * n_free`) for GP surrogate before auto-falling back to Lanczos. |
| `geometry.steric_clash_check` | `false` | Filter Kabsch-applied match rows that produce short atomic contacts. |
| `geometry.steric_clash_scale` | `0.6` | Minimum allowed interatomic distance as fraction of covalent radii sum. |
| `recycling.mode` | `off` | On-demand local saddle recycling: `off`, `rmsd_triggered`, `top_k`, or `all`. |
| `recycling.active_radius` | `6.0` | Free-atom radius ($\text{\AA}$) around the reaction core during recycling. |
| `recycling.cluster_cutoff_radius` | `-1.0` | `<= 0` or `inf` uses Method A (full system + `FixAtoms`); positive finite uses Method B (carved super-cluster). |
| `recycling.recompute_vib` | `false` | `false` uses thermodynamic-cycle PES shift; `true` recomputes local vibrations. |
| `recycling.verify_connectivity` | `false` | Run $\pm$ FIRE downhill probes from the recycled saddle to verify reactant connectivity. |
| `recycling.verify_product_graph` | `false` | Verify post-apply product subgraph matches expected product (retries on mismatch). |
| `superbasin.scheme` | `none` | Fast-slow acceleration: `none`, `askmc`, `reaction_scaling`, or `mcamc`. |
| `superbasin.mcamc_grouping` | `transition_counting` | MCAMC basin merge criterion: `transition_counting`, `energy_level`, or `rate`. |

## Module Structure

```text
src/rxnetgen/
├── config/       # Hydra/OmegaConf dataclasses & YAML groups (atoms, bonds, calculator, saddle, recycling, superbasin)
├── network/      # ReactionNetwork: databases, metadata/BKL, recorder, scheduler, stopping, ITLEE registry, SuperbasinManager, CLI
├── parallel/     # Executors: serial, multiprocessing, joblib, ray
├── reaction/     # EventBase, Reaction, Adsorption, Desorption, ApplyPayload, rate/prefactor models
├── runner/
│   ├── common/   # RunnerABC, orchestrator, task helpers (_helper.py, _helper_tasks.py), _recycling.py
│   ├── base/     # Base exploration / OTF-KMC / RxnGen classes
│   ├── exploration.py, otfkmc.py, rxngen.py   # Local runners used by `rxnetgen-run`
│   └── ray/      # Ray-native runners (single-writer RayNetworkActor + RayComputeWorkerPool)
└── utils/        # asetools (opt/dimer/NEB/vib), saddle_search (Lanczos & GPR-Dimer), adsorption, aseqhull
tests/
├── unit/         # pytest unit & integration suite (`testpaths`)
├── benchmark/    # Manual performance & scaling benchmarks
└── data/         # Reference datasets
examples/         # Slurm and runnable workflow scripts
```

## Development & Testing

```bash
uv run ruff check src tests
uv run ruff format --check src tests
uv run pytest
```

If running multiple Ray tests in a single pytest session hangs on worker registration on some machines, run Ray integration tests one per process with `uv run ray stop --force` between runs:

```bash
uv run pytest tests/unit/test_runner_ray_actor.py
uv run pytest tests/unit/test_runner_ray_integration.py
uv run ray stop --force
```

## Version Compatibility

`RxNetGen` depends on [`adsorption`](https://pypi.org/project/adsorption/#history), [`graphatoms`](https://pypi.org/project/graphatoms/#history), and [`arrayff`](https://pypi.org/project/arrayff/#history). Verified [PyPI](https://pypi.org/project/rxnetgen/#history) version combinations:

| [`rxnetgen`](https://pypi.org/project/rxnetgen/#history) | Python | [`adsorption`](https://pypi.org/project/adsorption/#history) | [`graphatoms`](https://pypi.org/project/graphatoms/#history) | [`arrayff`](https://pypi.org/project/arrayff/#history) | Notes |
| --- | --- | --- | --- | --- | --- |
| `>0.0.2` (`HEAD`, Unreleased) | `3.12 - 3.13` | `>0.3.3` (`HEAD`) | `>4.1.0` (`HEAD`) | `>0.3.0` (`HEAD`) | Delegates parallel/opt to `arrayff`, adsorption poses to `adsorption`, public `graphatoms` APIs, `calculator=arrayff` preset |
| `0.0.2` (Latest PyPI) | `3.12 - 3.13` | `0.3.3` | `4.1.0` | `0.2.0 - 0.3.0` | First release depending on `adsorption>=0.3.3` and `graphatoms>=4.1.0` (`arrayff` pulled transitively) |
| `0.0.1` | `3.12 - 3.13` | — | `3.0.0 - 3.1.1` | `0.0.1 - 0.1.0` (`graphatoms>=3.1`) | Initial release (no `adsorption` dependency); incompatible with `graphatoms>=4.0` |

## License

GPL-3.0-or-later
