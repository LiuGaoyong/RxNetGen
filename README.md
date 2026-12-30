# RxNetGen

[![Conda Version](https://img.shields.io/conda/vn/conda-forge/rxnetgen.svg)](https://anaconda.org/conda-forge/rxnetgen)
[![Conda Downloads](https://img.shields.io/conda/dn/conda-forge/rxnetgen.svg)](https://anaconda.org/conda-forge/rxnetgen)
[![PyPI version](https://img.shields.io/pypi/v/rxnetgen)](https://pypi.org/project/rxnetgen/)
[![PyPI Downloads](https://static.pepy.tech/badge/rxnetgen)](https://pepy.tech/projects/rxnetgen)

On-the-fly reaction network exploration and kinetic Monte Carlo (OTF-KMC) simulation for catalytic systems.

RxNetGen discovers surface reactions, bulk diffusion events, adsorption, and desorption on the fly using minimum-mode saddle-point and NEB searches, stores them in a reusable graph-indexed reaction network, and runs either **OTF-KMC** (`run_type=otfkmc`) or **reaction-network generation** (`run_type=rxngen`). It builds on two independent foundation libraries — [`graphatoms`](https://github.com/LiuGaoyong/GraphAtoms) (chemical graphs, canonical keys, and structure persistence) and [`arrayff`](https://github.com/LiuGaoyong/ArrayFF) (multi-backend HPC parallelism, ASE optimization, and optional interatomic potentials) — together with [`adsorption`](https://github.com/LiuGaoyong/Adsorption) for adsorption site and pose generation, adding Hydra/OmegaConf configuration, persistent network storage, exploration orchestration, rate models, local saddle recycling, superbasin acceleration, and CLI entry points.

## Key Capabilities

- **On-the-fly event discovery, direct `Adsorption 0.4` reuse & graph reuse**:
  - Surface saddle searches (with mandatory bidirectional TS quenching and $O(3)$ parity-invariant symmetry coset counting), Voronoi-guided bulk NEB searches (with `ArrayFF` `BatchedNEB` acceleration), and automated gas adsorption/desorption directly powered by `adsorption >= 0.4` (`GraphAtomsSites(reduce_method="bliss", exclude_adsorbate_atoms=True)`, `RotamerEnsemble(dihedrals="auto")`, `Sampling.from_ladder`, zero-`Atoms` `GeometryFilter`, `AdsorbateStrainFilter`, and `local_bliss_key`).
  - Supports both local-environment reuse (`exploration.search_mode=cluster`, `event.reuse_mode=subgraph`) and full-system graph isomorphism reuse (`exploration.search_mode=system`, `event.reuse_mode=graph`), with `GraphAtoms.CatalogMatcher` batch matching, optional ITLEE geometric tolerance (`geometry.tolerance`), and sliding-window `delta_halving` on reconstruction drift.
  - Exact gas-phase `IdealGasThermo` adsorption/desorption detailed balance, `ReactionER` detailed balance, optional Wigner & Eckart quantum tunneling (`event.tunneling_mode`), Truhlar `clamp` Vineyard prefactor continuity, conformer multi-pathway retention (`#p1`), and rate-weighted Boltzmann Good-Turing stopping (`rate_weighted_coverage`) with Williams (2024) $S=1$ guard & reverse `hint` seeds.
- **Fixed-substrate catalysis (`substrate.*`) & catalytic examples**:
  - First-class rigid/fixed-slab support (`substrate.fix_mode=from_atoms|all|z_below|indices|none`, `use_rigid_substrate_key=true`, `allow_adsorbate_substrate_bond_changes=true`) with 0-DOF clean-slab single-point fast path, 1-hop adsorbate freedom on fixed slabs, strict `0.0 Å` substrate drift during reaction application, and microsecond `SubstrateReference` O(1) hot-revisit keys.
  - Bundled catalytic fixed-substrate examples: `examples/PdZn-MSR` (ordered $L1_0$ `PdZn(111)`) and `examples/Pd2Cu-CO2-Ethanol` (ordered `Pd2Cu(110)`).
- **Thermally Accessible Window (TAW) stopping & worker pre-screening**:
  - Optional `exploration.taw_kbt`, `exploration.taw_buffer_kbt`, and `exploration.taw_zpe_margin_ev` keep high-barrier events outside the thermally relevant window from resetting consecutive-old streaks or wasting TS/product vibration calculations.
- **Flexible rate & prefactor models (optional vibration)**:
  - `event.check_frequency=false` skips finite-difference Hessian evaluations entirely and validates TS/minima via force and minimum-mode curvature checks.
  - `event.prefactor_mode` supports `harmonic_tst` (default), `fixed` (constant Arrhenius prefactor `event.default_prefactor`), `lazy_harmonic` (defer TS/P vibrations until an event is newly accepted), and `vineyard` (classical harmonic TST frequency-product ratio).
- **Native saddle-point search backends (`saddle.method`)**:
  - `ase_dimer` (default): ASE `DimerControl` + `MinModeAtoms`.
  - `lanczos`: pure NumPy/SciPy matrix-free Lanczos minimum-mode search with L-BFGS, FIRE, or trust-radius RFO (`lanczos_translator=rfo`) translation and central-difference end-phase polish.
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
  - State persists to `superbasin.json` for seamless restarts across all unified backends (`serial`, `multiprocessing`, `ray`, `dask`, `dask-mpi`, `mpi`).
- **Post-processing, UQ & dynamic catalyst evolution (`rxnetgen.analysis`)**:
  - Multi-`(T, P)` rate recalculation, Dijkstra/Yen $k$-shortest bottleneck paths, dead-end pruning, portable JSON & `pykmclib` mechanism export, stiff steady-state MKM solver, Campbell DRC/DSC, hierarchical Bayesian UQ & selectivity error cancellation, dynamic catalyst observables (CN/GCN, segregation, Warren-Cowley SRO, Steinhardt $Q_4/Q_6$, oxide slow variables, Welch PSD & $Q$, event-category ablation replay), and MLIP OOD quarantine (`uncertainty.*`).
- **Unified 6-backend parallel execution & differentiated OTF-KMC vs RxnGen scheduling**:
  - Default `parallel=auto`: uses local multicore `multiprocessing` on laptops/workstations, automatically selects native RDMA `mpi` (`MPIWorkerPoolSession`) when `mpi4py` is installed under multi-rank `mpirun`/`srun` (`world_size >= 2`), and safely falls back to `multiprocessing` without calling `MPI_Init()` on single-rank launches.
  - Supports `serial`, `multiprocessing`, `ray`, `dask`, `dask-mpi`, and `mpi` through a single unified runner architecture (with round-robin multi-GPU `CUDA_VISIBLE_DEVICES` worker pinning).
  - Differentiated scheduling profiles: `otfkmc` maximizes single-state depth across all `P` workers plus parallel finite-difference vibrations (`run_parallel_vib_on_pool`), while `rxngen` balances breadth across active frontier states (`rxngen.frontier_mode=wave|streaming`) with combinatorial-explosion pruning guardrails.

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
pip install -e '.[mpi]'       # optional native RDMA MPI backend (mpi4py)
pip install -e '.[ray]'       # optional Ray backend
pip install -e '.[dask]'      # optional Dask backend
pip install -e '.[dask-mpi]'  # optional Dask-MPI multi-node Slurm HPC backend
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

## Multi-Node Slurm HPC Execution & Parallel Efficiency

For multi-node OTF-KMC (`run_type=otfkmc`) and reaction-network exploration
(`run_type=rxngen`) on Slurm HPC clusters, use `parallel=dask-mpi` (or
`parallel=dask` against an existing Dask scheduler via `parallel_address` /
`parallel_scheduler_file`):

```bash
#!/bin/bash
#SBATCH -J rxnetgen-otfkmc
#SBATCH -p <partition>
#SBATCH -N 4
#SBATCH --ntasks-per-node=32
#SBATCH -t 02:00:00

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

mpirun -np "$SLURM_NTASKS" rxnetgen-run \
  calculator=emt \
  run_type=otfkmc \
  parallel=dask-mpi \
  parallel_workers=0 \
  parallel_interface=<iface> \
  exploration.batch_size=64 \
  outputs=./kmc_4n_out
```

### Architecture & Measured Scaling (1–4 Nodes)

Under `parallel=mpi` (or `parallel=auto` launched under `mpirun -np >= 2`),
`MPIWorkerPoolSession` runs Rank 0 as the single-writer `OTFKMC` /
`ReactionNetworkGenerator` driver and Ranks `1..N-1` as persistent
`_RxNetComputeWorker` processes over non-blocking RDMA `MPI_Isend` / `Mprobe`
with hierarchical `MPI_Bcast`. Under `parallel=dask-mpi`, `bootstrap_dask_mpi()`
runs Rank 0 as the Dask scheduler, Rank 1 as the single-writer driver, and
Ranks `2..N-1` as persistent `_RxNetComputeWorker` workers caching the
calculator, current system, known-event catalog, and gas cache via
`WorkerCacheMixin` (`CACHE_SENTINEL`).

Measured on dual-socket 128-core NUMA Slurm HPC nodes (3 OTF-KMC steps on
`Cu(111) + Cu` adatom, Lanczos/EMT, `OMP/OPENBLAS_NUM_THREADS=1`):

| Backend & Topology | Workload (`maxtry` / `batch`) | Pool Init | Run Wall Time | Throughput | Cache Hit Rate |
| --- | --- | ---: | ---: | ---: | ---: |
| `multiprocessing` (1n, 16w) | `128 / 32` | 3.05 s *(down from 37.89 s)* | 112.1 s *(1,024 dimers)* | 9.1 dimers/s | 79.5% |
| `multiprocessing` (1n, 32w) | `128 / 32` | 3.47 s *(down from 74.14 s)* | 64.9 s *(1,024 dimers)* | 15.8 dimers/s | 67.1% |
| `multiprocessing` (1n, 60w) | `128 / 32` | **4.95 s** *(down from 139.21 s, **28.1×**)* | 27.5 s *(768 dimers)* | 27.9 dimers/s | 54.7% |
| `ray` (1n, 60w) | `128 / 32` | — | 54.1 s *(~2× slower than `dask-mpi`)* | 14.2 dimers/s | — |
| `dask-mpi` (1n, 64r = 62w) | `128 / 32` | 1.93 s | 27.7 s *(768 dimers)* | 27.8 dimers/s | 54.5% |
| `dask-mpi` (2n, 128r = 126w) | `128 / 32` | 2.43 s | 27.2 s *(1,024 dimers)* | 37.7 dimers/s | 47.2% |
| `dask-mpi` (2n, 128r = 126w) | `256 / 64` | 2.09 s | 34.5 s *(2,048 dimers)* | **59.4 dimers/s** | 53.0% |
| `dask-mpi` (4n, 128r = 126w) | `128 / 32` | 2.16 s | 26.4 s *(1,024 dimers)* | 38.8 dimers/s | 44.7% |
| `dask-mpi` (4n, 128r = 126w) | `256 / 64` | 2.04 s | 35.2 s *(2,048 dimers)* | **58.2 dimers/s** | 53.6% |

Key scaling and tuning takeaways:

- **Scale `exploration.batch_size` and `maxtry` with worker count:** at 126
  workers across 2–4 nodes, raising `maxtry/batch_size` from `128/32` to
  `256/64` lifts throughput from `37.7–38.8` to **`58.2–59.4 dimers/s`**
  (**~89–90% weak-scaling efficiency** across 4 physical nodes, with Rank-1
  driver matching/dispatch/persistence accounting for `< 5%` of total wall time).
  Keep `batch_size >= 0.5 × n_workers` so workers do not starve on small
  speculative windows.
- **Avoid `RayNetworkActor` overhead on pure-CPU multi-node Slurm jobs:**
  `dask-mpi` runs ~2× faster than `RayOTFKMC` at 60+ workers on identical CPU
  hardware because the driver mutates `ReactionNetwork` directly in-process
  while workers use `WorkerCacheMixin` (`CACHE_SENTINEL`) with size-thresholded
  broadcasts (skipping blocking scatter round-trips on tiny early-step caches).
- **Use high-speed interconnect & single-threaded BLAS:** always pass
  `parallel_interface=<high-speed-iface>` (IPoIB/RoCE) on multi-node jobs and
  pin `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`.
- **Single-node `multiprocessing` startup:** `LocalWorkerPool`'s parallel
  two-phase boot handshake plus lazy `rxnetgen.runner` / deferred `pandas`
  imports cut 60-worker pool initialization from `139.2 s` to `4.95 s`
  (**28.1×**), making single-node `parallel=multiprocessing` competitive with
  `dask-mpi` (`27.5 s` vs `27.7 s`) without requiring MPI.

## Configuration Reference (New Feature Groups)

| Config Group / Key | Default | Description |
| --- | --- | --- |
| `exploration.taw_kbt` | `-1.0` | Thermally accessible window in units of $k_B T$ (`<= 0` disables TAW). |
| `exploration.taw_buffer_kbt` | `0.0` | Buffer width above TAW (stored in catalog without resetting stopping streaks). |
| `exploration.taw_zpe_margin_ev` | `0.25` | Conservative ZPE safety margin (eV) for worker-side pre-vibration pruning. |
| `event.check_frequency` | `true` | Compute/validate vibrational frequencies (`false` uses force + curvature checks). |
| `event.prefactor_mode` | `harmonic_tst` | `harmonic_tst`, `fixed`, `lazy_harmonic`, or `vineyard`. |
| `event.default_prefactor` | `1e13` | Constant prefactor ($\text{s}^{-1}$) for `fixed` (and unvibrated fallback). |
| `event.simplified_threshold` | `7.0` | Local environment cutoff ($\text{\AA}$) for subgraph simplification; preflight-validated against $[r_{\text{1-hop}}, h_{\min}/2)$. |
| `saddle.method` | `ase_dimer` | Saddle search backend: `ase_dimer`, `lanczos`, `gpr_dimer`, or `artn`. |
| `saddle.lanczos_translator` | `lbfgs` | Translation optimizer for Lanczos/GPR-Dimer: `lbfgs`, `fire`, or `rfo`. |
| `saddle.gpr_max_dof` | `45` | Max free DOFs (`3 * n_free`) for GP surrogate before auto-falling back to Lanczos. |
| `geometry.relax_coordination` | `false` | Allow element-only fallback when host coordination mismatches during tolerant subgraph matching. |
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
├── analysis/     # Post-processing: multi-(T,P) pathways, pykmclib export, MKM/DRC/UQ, dynamics
├── config/       # Hydra/OmegaConf config dataclasses, preflight cell validation & YAML groups
├── network/      # ReactionNetwork: databases, metadata/BKL, recorder, scheduler, ITLEE registry, superbasin, CLI
├── parallel/     # Unified `arrayff.parallel` adapter & `parallel="auto"` resolver
├── reaction/     # EventBase, Reaction, ReactionER, Adsorption, ActivatedAdsorption, Desorption
├── runner/
│   ├── common/   # RunnerABC, unified `_RxNetComputeWorker`, `_substrate`, `_orchestrator`, `_recycling`
│   ├── base/     # Unified OTF-KMC (`otfkmc.py`) & RxnGen (`rxngen.py`) runners
│   └── exploration.py  # Exploration engine (surface/bulk/adsorption + parallel vib)
└── utils/        # asetools (opt/NEB/vib), saddle_search, adsorption (Adsorption 0.4), aseqhull
tests/
├── unit/         # pytest unit & integration suite (`testpaths`)
├── benchmark/    # Manual performance & scaling benchmarks
└── data/         # Reference datasets
examples/         # Catalytic workflows (Pd-Cluster, PdZn-MSR, Pd2Cu-CO2-Ethanol)
```

## Development & Testing

```bash
uv run ruff check src tests examples
uv run ruff format --check src tests examples
uv run pyright
uv run pytest -k "not ray_daemon"
```

If running multiple Ray tests in a single pytest session hangs on worker registration on some machines, run Ray integration tests one per process with `uv run ray stop --force` between runs:

```bash
RAY_USAGE_STATS_ENABLED=0 uv run pytest tests/unit/test_parallel.py::test_ray_daemon_executor_map
uv run ray stop --force
RAY_USAGE_STATS_ENABLED=0 uv run pytest tests/unit/test_system_mode_and_graph_iso.py::test_system_mode_ray_daemon_otfkmc_integration
uv run ray stop --force
```

## Version Compatibility

`RxNetGen` depends directly on [`adsorption`](https://pypi.org/project/adsorption/#history) and on the two independent foundation libraries [`graphatoms`](https://pypi.org/project/graphatoms/#history) (which optionally prefers `arrayff>=0.4.0` when installed) and [`arrayff`](https://pypi.org/project/arrayff/#history). Verified [PyPI](https://pypi.org/project/rxnetgen/#history) version combinations:

| [`rxnetgen`](https://pypi.org/project/rxnetgen/#history) | Python | [`adsorption`](https://pypi.org/project/adsorption/#history) | [`graphatoms`](https://pypi.org/project/graphatoms/#history) | [`arrayff`](https://pypi.org/project/arrayff/#history) | Notes |
| --- | --- | --- | --- | --- | --- |
| `0.1.1` | `3.12 - 3.13` | `>=0.4.0` | `>=4.2.0` | `>=0.4.1` | Preflight cell-cutoff guardrails, strict host-CN matching, log-space tunneling, per-coset superbasin/recycling, conservation-invariant stiff MKM & random-effects ANOVA UQ |
| `0.1.0` | `3.12 - 3.13` | `>=0.3.3` (`0.4` pipeline) | `>=4.2.0` | `>=0.4.1` | Unified 6-backend `arrayff.parallel`, direct `Adsorption 0.4` reuse, fixed-substrate catalysis, `parallel=auto`, `rxnetgen.analysis` |
| `0.0.2` | `3.12 - 3.13` | `0.3.3` | `4.1.0` | `0.2.0 - 0.3.0` | First release integrating `adsorption>=0.3.3` and `graphatoms>=4.1.0` |
| `0.0.1` | `3.12 - 3.13` | — | `3.0.0 - 3.1.1` | `0.0.1 - 0.1.0` (`graphatoms>=3.1`) | Initial release (no `adsorption` dependency); incompatible with `graphatoms>=4.0` |

## License

GPL-3.0-or-later
