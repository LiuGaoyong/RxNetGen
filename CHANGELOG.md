# Changelog

All notable releases of `rxnetgen` are linked to their corresponding
[PyPI release history](https://pypi.org/project/rxnetgen/#history).

## [Unreleased]

### Added

- Added Hydra calculator preset `calculator=arrayff` (`ArrayFFCalcConfig` / `config/calculator/arrayff.yaml`) and declared explicit `arrayff>=0.2` dependency.
- Added authoritative ARTn / r-ARTn saddle-point search backend (`saddle.method="artn"`, `call_artn_saddle`) implementing Jay et al. (*JCTC* 2020, *CMS* 2022) and Poberžnik et al. (*CPC* 2024 pARTn): isotropic/cone/guess harmonic-basin escape, warm-started Lanczos, smooth linear reorientation, adaptive eigenvector climbing, progressive perpendicular FIRE relaxation, and IP-SPS early pruning.

### Changed

- Delegated `rxnetgen.parallel` executors, thread pinning, Ray runtime initialization, worker slot budgeting, local actor placement, and POSIX `SharedSystemHandle` to `arrayff.parallel`.
- Replaced all private `GraphAtoms` calls (`_get_neighbor_igraph`, `_save`, manual SHM reflection, manual WL state keys, custom algorithm selector) with official public `GraphAtoms` APIs (`get_neighbors(hop=...)`, `DatabaseABC.put`, `to_array_bundle`/`from_array_bundle`, `get_key_for_metadata(..., method="auto")`, `select_subgraph_algorithm`).
- Consolidated `rxnetgen.utils.adsorption` fallback onto `adsorption.geometry.{compute_site_frame, generate_adsorption_poses}` and delegated `asetools.call_optimization` to `arrayff.optimize.call_optimization`.
- Removed dead code (`runner/_compat.py`, `RecorderV2`, unused `allow_multiple_adsorption`), synchronized `__version__ = "0.0.2"`, and updated `model_fields` usage for Pydantic v2.11+.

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
| [0.0.2] | 2026-12-21          |
| [0.0.1] | 2026-10-30          |

[0.0.2]: https://pypi.org/project/rxnetgen/0.0.2/
[0.0.1]: https://pypi.org/project/rxnetgen/0.0.1/
