# Changelog

All notable releases of `rxnetgen` are linked to their corresponding
[PyPI release history](https://pypi.org/project/rxnetgen/#history).

## [0.1.1] - 2026-12-30

- **PyPI**: <https://pypi.org/project/rxnetgen/0.1.1/>

### Changed

- Upgraded the minimum `adsorption` dependency to `adsorption>=0.4.0`, updated `ArrayFFCalculator` / `NequIP` Hydra configs and `event.simplified_threshold` values in `examples/PdZn-MSR` and `examples/Pd2Cu-CO2-Ethanol`, and restricted `ci.yml` `test_macos` to manual `workflow_dispatch` runs so hosted macOS runner queue cancellations cannot block tag releases.

### Fixes

- **Thermodynamics, tunneling & periodic unwrapping**:
  - Switched asymmetric 1D Eckart transmission and quadrature to overflow-free log-domain evaluation (`_eckart_log_transmission`, `_logsumexp_1d`) and guarded low-temperature Bell crossover behavior down to $20\text{ K}$ while preserving exact forward/reverse symmetry.
  - Aligned `ReactionER` with `ActivatedAdsorption` under `prefactor_mode="vineyard"` for strict thermodynamic detailed balance, checked polyatomic `Gas.frequencies` in `_lazy_vib_missing()`, added Prim-MST MIC unwrapping for periodic gas molecules plus BFS + nearest-host MIC unwrapping for multi-component/bidentate adsorbates and disconnected pattern spanning trees, and constructed symmetric `3x3x3` periodic image clouds with deterministic key ordering in `aseqhull.get_voronoi_edge_positions`.
- **Superbasin, per-coset recycling & BKL robustness**:
  - Preserved ordered reaction-pathway coset identity via `canonical_site_signature`, resolved `AS-KMC` destination scaling across per-coset `site_signature` records in `OTFKMC`, routed per-coset `rmsd_triggered` recycled rates directly into rate-weighted BKL site sampling and `MCAMC` micro-channels, and added cyclic fractional periodic quantization (`mod N_axis`) in `state_key_for_superbasin` plus stiffness bounds in `sample_phase_type_escape_time`.
  - Preserved `FixAtoms` constraints and substrate metadata across `_MCAMCAnchor` / `_AtomsDeltaPatch` reconstruction and JSON restart, persisted `reaction_scaling` sliding windows and directional rates, hardened `MetaData.bkl_solver` against non-finite or zero-rate channels, and prevented `BatchPlateauRule` from stopping on zero-discovery all-fail batches.
- **Saddle validation, exploration, matching & fixed substrates**:
  - Added two-sided preflight validation of `event.simplified_threshold` against first-neighbor bond length and periodic half-cell heights (`r_1hop <= simplified_threshold < h_min / 2` in `rxnetgen.config._cell_check`), enforced strict default host-coordination matching (`geometry.relax_coordination = False`) during tolerant subgraph matching, and added explicit periodic-vs-finite ITLEE domain guards (`_supports_itlee_equiv`).
  - Refined bidirectional quench reactant reconnection (`_endpoint_matches_reactant`) to accept flat-well intramolecular rotations while preserving lattice self-diffusion hops, switched TAW barrier recording to electronic PES barriers $E(\mathrm{TS}) - E(R)$ (skipping IP-SPS false-positive attribution on TAW-pruned attempts), enforced NEB interior energy maxima, and fixed epoch-lagged Hayakawa `thetacutoff` auto-halving and `min_l0_l1_complete` floors.
  - Propagated `SubstratePolicy` consistently across dimer, NEB, adsorption, incremental KMC, `RxnGen`, and `MCAMC` exit states; preserved user gas names (e.g. `"CH3OH"`, `"H2O"`) instead of SMILES (`"CO"`, `"O"`) across restarts and `examples/PdZn-MSR` with backward-compatible canonical resolution of legacy SMILES `gas_sticking` keys; added comprehensive `Config` section boundary validation and dirty-flag / fail persistence fixes in `ReactionNetwork`; preserved MLIP committee `energy_std` / `forces_std` across ASE `SinglePointCalculator` with `fcntl.flock` OOD quarantine writes; and removed the `SLURM_NTASKS` false-positive MPI world-size hint.
- **Stiff MKM, hierarchical UQ, dynamics & export**:
  - Replaced `solve_steady_state_mkm` coverage renormalization with SVD + pivoted-QR exact linear conservation invariants and analytic-Jacobian dimensionless PTC + damped Newton polish + bounded stiff BDF fallback.
  - Adopted unbiased random-effects one-way ANOVA with non-converged/zero-TOF masking and isolated multi-worker batch evaluation in `hierarchical_bayesian_variance_decomposition`, safe $P = 0\text{ Pa}$ thermodynamic reference handling in `recalculate_rate_table`, strict `allow_nan=False` JSON / `pykmclib` wildcard & self-flip sanitization with `group_by_topology` conformer state grouping in `export.py`, right-continuous Zero-Order Hold (ZOH) Welch PSD + interpolated FWHM, and local-cylinder subsurface oxygen classification on stepped surfaces in `dynamics.py`.

### Performance

- Vectorized periodic spanning-tree coordinate unwrapping (`_unwrap_coords_batch_along_tree`) and batched $O(3)$/`SO(3)` SVD alignment (`_orthogonal_rmsd_batch`), cached per-event `Aut_R(R -> T -> P)` generators on `ReactionNetwork` to avoid repeated `db_ts` reads, added `CatalogMatcher` batch prefill and incremental `System` updates in `compute_apply_chunk`, added component-bounded `AdsorptionConfigurationPipeline.run_screened` early-stop pose scanning, BLISS substrate-only site discovery (`exclude_adsorbate_atoms=True`) with stratified core capping, and precomputed `SubstrateReference` reuse in `rxnetgen.utils.adsorption`, shared a single calculator proxy across NEB images, bounded `OTFKMC` and `SuperbasinManager` LRU caches, and deferred single-cluster minima vibrations onto multi-worker pools.

## [0.1.0] - 2026-12-24

- **PyPI**: <https://pypi.org/project/rxnetgen/0.1.0/>

### Breaking changes

- Removed legacy duplicated `runner/ray/`, `parallel/_base.py`, `parallel/_ray.py`, `asetools.call_dimer_displace`, and legacy `RawAdsorption`/`DirectAdsorption` wrappers; unified all 6 parallel backends (`serial`, `multiprocessing`, `ray`, `dask`, `dask-mpi`, `mpi`) on `arrayff.parallel` and directly reused `adsorption >= 0.4` primitives.
- Changed default `Config.parallel` to `"auto"` (local multicore `multiprocessing`, auto-selecting RDMA `"mpi"` when `mpi4py` is installed under multi-rank `mpirun`/`srun` with `world_size >= 2`, and safely falling back to `multiprocessing` without calling `MPI_Init()` on single-rank launches).
- Fixed adsorption/desorption standard-state thermodynamics, `ReactionER` detailed balance, Truhlar `clamp` Vineyard prefactor continuity, and mandatory bidirectional saddle-point quenching (`TS ± kick`).

### Added

- **Scientific P0 correctness & symmetry guarantees**:
  - Exact gas-phase `IdealGasThermo` standard-state adsorption/desorption detailed balance (`K_eq = k_ads / k_des`), exact `ReactionER` (`ActivatedAdsorption` ↔ `ReactionER`) detailed balance, optional Wigner & Eckart quantum tunneling (`tunneling_mode="wigner"|"eckart"`), and exact $O(3)$ parity-invariant symmetry coset counting & isotropic sampling (`allow_reflection=True`) restoring all 6 symmetry-equivalent pathways on $C_{3v}$ `fcc(111)` surfaces.
  - Mandatory bidirectional TS validation (rejecting disconnected saddles and $E(\mathrm{TS}) < \max(E(R), E(P))$), concave-saddle `FIRE` quench safeguard, Trust-Radius RFO (`lanczos_translator="rfo"`) and central-difference Lanczos end-phase polish, exact analytical `DerivativeGP.hessian`, and full PBC/MIC consistency across guardrails, vibrations, NEB, IP-SPS, graph ops, and matching.
  - Rate-weighted Boltzmann Good-Turing stopping rule (`rate_weighted_coverage`), Williams (2024) $S=1$ guard & reverse `hint` seeds, per-site MCAMC superbasin tracking with phase-type escape times, certified-basin gating, sliding-window equilibrium scaling, per-site RMSD recycling triggers, and conformer multi-pathway retention (`#p1`).
- **Fixed-substrate catalysis (`SubstrateConfig` & `SubstratePolicy`)**:
  - Full rigid/fixed-slab support (`fix_mode="from_atoms"|"all"|"z_below"|"indices"|"none"`, `use_rigid_substrate_key=True`, `allow_adsorbate_substrate_bond_changes=True`) with 0-DOF clean-slab SP fast path, 1-hop adsorbate freedom on fixed slabs, guaranteed `0.0 Å` substrate drift during reaction application, and microsecond `SubstrateReference` O(1) hot-revisit keys.
  - Added two catalytic fixed-substrate examples: `examples/PdZn-MSR` (ordered $L1_0$ `PdZn(111)`) and `examples/Pd2Cu-CO2-Ethanol` (ordered `Pd2Cu(110)`).
- **Direct `Adsorption 0.4` integration (`AdsorptionSearchConfig`)**:
  - Rewrote `rxnetgen.utils.adsorption` directly over `GraphAtomsSites(reduce_method="bliss", exclude_adsorbate_atoms=True)`, `RotamerEnsemble(dihedrals="auto")`, `Sampling.from_ladder`, zero-`Atoms` `GeometryFilter`, `AdsorbateStrainFilter`, and `local_bliss_key`.
- **Differentiated `OTF-KMC` vs `RxnGen` scheduling, `mpi` backend, and GPU workers**:
  - Added `GlobalExplorationScheduler(profile="otfkmc"|"rxngen")`: `otfkmc` maximizes single-state depth across all `P` workers + parallel finite-difference vibrations (`run_parallel_vib_on_pool`), while `rxngen` balances breadth across active frontier states (`RxnGenConfig` with `frontier_mode="wave"|"streaming"` and combinatorial pruning guardrails).
  - Added SPMD `MPIWorkerPoolSession` integration (`parallel="mpi"` / `"auto"` under `mpirun`) with `rxnetgen[mpi]` extra, multi-GPU round-robin `CUDA_VISIBLE_DEVICES` pinning, `ArrayFF.optimize.BatchedNEB` wiring in `run_neb`, and `GraphAtoms.CatalogMatcher` batch matching.
- **Post-processing, UQ & dynamic catalyst evolution (`rxnetgen.analysis`)**:
  - Added `network_analysis` (multi-`(T, P)` rate recalculation, Dijkstra/Yen $k$-shortest bottleneck paths, dead-end pruning), `export` (portable JSON & `pykmclib` mechanism export), `kinetics_uq` (stiff steady-state MKM solver, Campbell DRC/DSC sum rules, hierarchical Bayesian variance decomposition & selectivity error cancellation), `dynamics` (CN/GCN, segregation, Warren-Cowley SRO, Steinhardt $Q_4/Q_6$, oxide slow variables, Welch PSD & $Q$, event-category ablation replay), and `UncertaintyConfig` OOD quarantine (`ood_active_learning.xyz`).
- Added Hydra calculator preset `calculator=arrayff` (`ArrayFFCalcConfig` / `config/calculator/arrayff.yaml`) and declared explicit `arrayff>=0.4.1` dependency.
- Added authoritative ARTn / r-ARTn saddle-point search backend (`saddle.method="artn"`, `call_artn_saddle`) implementing Jay et al. (*JCTC* 2020, *CMS* 2022) and Poberžnik et al. (*CPC* 2024 pARTn): isotropic/cone/guess harmonic-basin escape, warm-started Lanczos, smooth linear reorientation, adaptive eigenvector climbing, progressive perpendicular FIRE relaxation, and IP-SPS early pruning.
- Added backend-agnostic persistent compute worker (`_RxNetComputeWorker`, `RXNETGEN_METHOD_CACHE_SPECS`, `WorkerPoolAdapter`) and multi-node `dask` / `dask-mpi` execution support for `OTFKMC` and `ReactionNetworkGenerator` (plus persistent `LocalWorkerPool` caching for `multiprocessing`), along with early `bootstrap_dask_mpi()` SPMD entry, size-thresholded scatter broadcasts for small early-step caches, optional `dask` / `dask-mpi` extras, and `parallel_address` / `parallel_scheduler_file` / `parallel_interface` configuration fields.

### Changed

- Delegated `rxnetgen.parallel` executors, thread pinning, Ray runtime initialization, worker slot budgeting, local actor placement, and POSIX `SharedSystemHandle` to `arrayff.parallel`.
- Converted `rxnetgen.runner` top-level exports to PEP 562 lazy loading and deferred `pandas` import to KMC log persistence to cut worker cold-start overhead.
- Replaced all private `GraphAtoms` calls (`_get_neighbor_igraph`, `_save`, manual SHM reflection, manual WL state keys, custom algorithm selector) with official public `GraphAtoms` APIs (`get_neighbors(hop=...)`, `DatabaseABC.put`, `to_array_bundle`/`from_array_bundle`, `get_key_for_metadata(..., method="auto")`, `select_subgraph_algorithm`).
- Consolidated `rxnetgen.utils.adsorption` fallback onto `adsorption.geometry.{compute_site_frame, generate_adsorption_poses}` and delegated `asetools.call_optimization` to `arrayff.optimize.call_optimization`.
- Removed dead code (`runner/_compat.py`, `RecorderV2`, unused `allow_multiple_adsorption`), adopted dynamic `__version__` (`0.1.0`), added ASE 3.30 `BaseNEB` fallback compatibility in `rxnetgen.utils.asetools`, fixed all `exclude_bond_attributes` typos, and achieved `0 errors, 0 warnings` under strict Pyright.

## [0.0.2] - 2026-12-21

- **PyPI**: <https://pypi.org/project/rxnetgen/0.0.2/>

### Breaking changes

- Upgraded minimum `graphatoms` dependency to `graphatoms[hdf5,hydra]>=4.1`,
  adopted `adsorption>=0.3.3` for multi-site adaptive adsorption placement and
  steric screening, and required `ase>=3.28` (`Python >=3.12, <3.14`), adopting
  compact `int32` `(N_match, N_pattern)` subgraph match arrays across all
  reaction, recycling, and KMC pipelines.
- `Adsorption.get_rate` now computes local PBC-aware contact area changes via
  `graphatoms.geometry.adsorption_contact_area`, removing non-periodic cell-edge
  artifacts and large-area floating-point cancellation on periodic slabs.
- `EventInfo.from_event` now honours `EventConfig.min_frequency` instead of a
  hardcoded `30.0 cm^-1` floor.

### Added

- Reusable GitHub Actions `ci.yml` workflow (Ruff + multi-OS Python 3.12/3.13
  pytest gate) wired as a prerequisite (`needs: ci`) for `publish.yml`.
- Multi-format (`dir`, `h5`, `sqlite`) support across `rxnetgen-network` CLI
  subcommands (`summary`, `show`, `view`, `merge`).
- Incremental $10^4$-atom KMC state engine (`IncrementalKMCState`,
  `advance_system_incrementally`) maintaining exact compact `int32` pattern-match
  tables across reaction, adsorption, and desorption steps via local geometry
  updates, `old_to_new` compaction remapping, and `(Z, CN)` coordination +
  bond-XOR + displacement closure invalidation.
- Epoch-lagged double-buffered IP-SPS Known-SP pruning across `serial`,
  `multiprocessing`, and `ray` backends (`epoch_lagged_ip_sps=True`),
  bounded LRU `SysGraph` read caching and `ReactionNetwork.batch_io()` journal/DB
  session batching, `SharedSystemHandle` POSIX `SharedMemory` transport for
  `MultiprocessingExecutor`, single-calculator `_SharedCalculatorProxy` `DyNEB`,
  and local-shell relaxation + automatic Method B local super-cluster recycling
  for large systems (`N > 500`).
- Unified exploration/KMC orchestration helpers (`runner/common/_engine.py`),
  thin `graphatoms.geometry`-backed `rxnetgen.utils.adsorption` pose wrapper,
  and strict Ruff (`B`, `SIM`, `C901 <= 15`) and `ResourceWarning` quality gates.

### Fixes

- Synchronized `pyproject.toml`, `uv.lock` (official PyPI index), and
  `pixi.lock` (`pixi-build-python` `uv-build` host dependency + `graphatoms`
  version constraint) to fix conda package build and lockfile verification in
  GitHub Actions CI.
- Fixed `graph_isomorphism_match` mapping direction (`row[pat_idx] = sys_idx`),
  `ApplyPayload` / `EventBase` `check_frequency=False` propagation and caller
  `atoms.info` immutability, Hydra `DictConfig` multi-frame trajectory loading,
  and `RayExecutor` multi-node cluster attach behavior (`ray_address="auto"`).

### Performance

- Adopted `graphatoms 4.1.0` zero-cache-bloat `OurBaseModel` pickling, sparse
  site-core enumeration, reusable `SpatialNeighborIndex`, native `DatabaseABC`
  `get_graph` / `session()`, local Voronoi convex-hull pruning (`aseqhull`), and
  incremental local graph/matching primitives for $10^3$–$3\times 10^4$-atom
  catalytic systems.

## [0.0.1] - 2026-10-30

Initial public release of `rxnetgen` on PyPI:

- On-the-fly event exploration (dimer, NEB, adsorption, desorption) with
  `ReactionNetwork` metadata, recorder, and scheduler storage.
- On-the-fly KMC (`OTFKMC`) and reaction-network generator (`RxnGen`) runners
  with serial, multiprocessing, joblib, and Ray parallel executors.
- CLI entry points `rxnetgen-config`, `rxnetgen-network`, and `rxnetgen-run`.

## Release history

| Version | Release date (PyPI) |
| ------- | ------------------- |
| [0.1.1] | 2026-12-30          |
| [0.1.0] | 2026-12-24          |
| [0.0.2] | 2026-12-21          |
| [0.0.1] | 2026-10-30          |

[0.1.1]: https://pypi.org/project/rxnetgen/0.1.1/
[0.1.0]: https://pypi.org/project/rxnetgen/0.1.0/
[0.0.2]: https://pypi.org/project/rxnetgen/0.0.2/
[0.0.1]: https://pypi.org/project/rxnetgen/0.0.1/
