# Analysis, UQ & Dynamic Evolution

`rxnetgen.analysis` transforms raw explored reaction networks and OTF-KMC
trajectories into mechanistic pathways, steady-state microkinetic predictions,
uncertainty decompositions, and dynamic catalyst-evolution diagnostics.

## Multi-`(T, P)` Pathway Analysis & Mechanism Export

- **`recalculate_rate_table`**: re-evaluates forward/reverse elementary rates
  across arbitrary $(T, P_i)$ grids directly from stored energies and
  vibrations without re-running saddle searches.
- **`build_reaction_graph` & `find_bottleneck_pathways`**: constructs directed
  reaction graphs and enumerates Dijkstra / Yen $k$-shortest rate-limiting
  pathways between target reactants and products.
- **`prune_dead_end_branches`**: removes kinetically disconnected or
  non-productive side branches.
- **`export_network_json` & `export_to_pykmclib`**: exports mechanisms into
  portable JSON or ready-to-run `pykmclib` lattice-KMC scripts.

## Steady-State MKM, Campbell DRC/DSC & Bayesian UQ

`rxnetgen.analysis.kinetics_uq` bridges reaction-network discovery with
mean-field microkinetic modeling and rigorous uncertainty quantification:

- **`solve_steady_state_mkm`**: stiff ODE/algebraic solver computing steady-state
  surface coverages and turnover frequencies (TOF) from `ElementaryStep` tables.
- **`compute_campbell_drc_dsc`**: computes Campbell Degree of Rate Control
  ($X_{\mathrm{RC}, i}$) and Degree of Selectivity Control ($X_{\mathrm{SC}, i}$)
  across transition states and intermediates.
- **`hierarchical_bayesian_variance_decomposition`**: propagates correlated
  DFT/MLIP functional errors (global systematic shifts + species-correlated
  offsets + independent step errors) to decompose TOF and selectivity variance
  and quantify systematic error cancellation across competing pathways.

## Dynamic Catalyst Evolution Observables & MLIP OOD Quarantine

For mobile nanoparticles, segregating alloys, and reducible oxides under
reaction conditions, `rxnetgen.analysis.dynamics` tracks structural slow
variables along OTF-KMC trajectories:

- **Coordination & alloy order**: `compute_coordination_and_gcn` (CN and
  generalized coordination number), `compute_segregation_fractions`,
  `compute_warren_cowley_sro` (short-range order), and
  `compute_steinhardt_q4_q6` (bond-orientational order).
- **Oxide & oscillatory kinetics**: `compute_oxide_slow_variables` (oxygen
  vacancy / redox state metrics) and `compute_welch_oscillation_q` (Welch PSD
  spectral quality factor $Q$ for autonomous chemical oscillations).
- **Causal ablation**: `DynamicEvolutionObserver` records online observables
  along trajectories, and `replay_with_category_ablation` selectively disables
  event categories (e.g., metal diffusion vs. surface reaction) to isolate
  structural-evolution feedback loops.
- **MLIP OOD quarantine (`uncertainty.*`)**: monitors ensemble force/energy
  uncertainties during exploration and quarantines out-of-distribution
  structures for active-learning DFT relabeling.
