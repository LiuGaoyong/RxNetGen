# CLI & Hydra Configuration

`rxnetgen` provides three CLI commands backed by Hydra/OmegaConf structured
configuration dataclasses in `rxnetgen.config`:

| Command | Entry Point | Purpose |
| --- | --- | --- |
| `rxnetgen-config` | `rxnetgen.config:print_config` | Resolve and print the effective YAML configuration |
| `rxnetgen-run` | `rxnetgen.runner:run` | Launch `otfkmc` or `rxngen` on any unified parallel backend |
| `rxnetgen-network` | `rxnetgen.network:main` | Inspect, summarize, and query a persisted `ReactionNetwork` |

## Configuration Groups

Structured configs live in `rxnetgen.config` and can be composed via Hydra YAML
groups (`atoms=`, `bonds=`, `calculator=`) or dotted overrides:

| Group | Dataclass | Key Responsibilities |
| --- | --- | --- |
| `site` | `SiteConfig` | Local cluster extraction (`method=distance|hop`, `env_threshold`, `max_moved_threshold`) |
| `geometry` | `GeometryConfig` | ITLEE geometric tolerance (`tolerance`, `allow_reflection`, `relax_coordination`, `delta_halving`, `steric_clash_check`) |
| `exploration` | `ExplConfig` | Search mode (`cluster`/`system`), stopping rule, `batch_size`, IP-SPS, TAW (`taw_kbt`, `taw_buffer_kbt`) |
| `event` | `EventConfig` | Database format, `reuse_mode` (`subgraph`/`graph`), `simplified_threshold` (preflight cell-height check), `check_frequency`, `prefactor_mode`, `tunneling_mode` |
| `saddle` | `SaddleConfig` | Saddle backend (`ase_dimer`, `lanczos`, `gpr_dimer`, `artn`), translator (`lbfgs`, `fire`, `rfo`), `gpr_max_dof` |
| `recycling` | `RecyclingConfig` | On-demand saddle recycling (`mode`, `active_radius`, `cluster_cutoff_radius`, `recompute_vib`, verification) |
| `superbasin` | `SuperbasinConfig` | Fast-slow KMC (`scheme=none|askmc|reaction_scaling|mcamc`, `mcamc_grouping`, persistence) |
| `opt` | `OptConfig` | Geometry optimization & NEB convergence tolerances |
| `adsorption_search` | `AdsorptionSearchConfig` | Direct `Adsorption 0.4` ladder, rotamers, site reduction, and local BLISS parameters |
| `substrate` | `SubstrateConfig` | Fixed-substrate catalysis (`fix_mode`, `use_rigid_substrate_key`, `allow_adsorbate_substrate_bond_changes`) |
| `rxngen` | `RxnGenConfig` | Frontier scheduling (`frontier_mode=wave|streaming`), depth/energy/branch pruning guardrails |
| `uncertainty` | `UncertaintyConfig` | MLIP ensemble uncertainty thresholds and OOD structure quarantine |

## Key Override Reference

| Key | Default | Description |
| --- | --- | --- |
| `parallel` | `auto` | `auto`, `serial`, `multiprocessing`, `ray`, `dask`, `dask-mpi`, or `mpi` |
| `exploration.stopping_rule` | `legacy` | `legacy`, `batch_plateau`, `fixed_budget`, `good_turing`, or `rate_weighted` |
| `exploration.taw_kbt` | `-1.0` | Thermally accessible window in $k_B T$ (`<= 0` disables TAW) |
| `event.prefactor_mode` | `harmonic_tst` | `harmonic_tst`, `fixed`, `lazy_harmonic`, or `vineyard` |
| `saddle.method` | `ase_dimer` | `ase_dimer`, `lanczos`, `gpr_dimer`, or `artn` |
| `recycling.mode` | `off` | `off`, `rmsd_triggered`, `top_k`, or `all` |
| `superbasin.scheme` | `none` | `none`, `askmc`, `reaction_scaling`, or `mcamc` |

!!! tip "Backward-compatible defaults"
    Every advanced feature (`taw_kbt`, `saddle.method`, `steric_clash_check`,
    `recycling.mode`, `superbasin.scheme`, `uncertainty`) defaults to its
    baseline setting, preserving exact reference numerical behavior until
    explicitly enabled.
