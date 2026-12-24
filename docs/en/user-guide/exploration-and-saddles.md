# Exploration, Saddles & Stopping

During each exploration phase, `rxnetgen` enumerates active surface clusters
(or full systems), launches minimum-mode saddle searches, optional bulk NEB
searches, and automated `Adsorption 0.4` gas-placement sweeps, and terminates
using principled statistical stopping criteria.

## Four Native Saddle-Point Backends (`saddle.method`)

| Backend | Implementation | Strengths |
| --- | --- | --- |
| `ase_dimer` (default) | ASE `DimerControl` + `MinModeAtoms` | Battle-tested baseline compatible with all ASE calculators. |
| `lanczos` | Matrix-free NumPy/SciPy Lanczos minimum-mode search with `lbfgs`, `fire`, or trust-radius `rfo` (`lanczos_translator=rfo`) translation and central-difference polish | Fast, low-overhead pure-Python engine; avoids dimer finite-difference rotation drift. |
| `gpr_dimer` | Derivative-enhanced Gaussian Process surrogate (`DerivativeGP`) with exact-PES verification, trust-radius / variance guardrails, and auto-fallback to Lanczos when `3 * n_free > saddle.gpr_max_dof` | Cuts DFT/MLIP force evaluations dramatically on medium active subspaces. |
| `artn` | Activation-Relaxation Technique nouveau (ARTn / r-ARTn) with smooth reorientation, warm-started Lanczos, adaptive climbing, and progressive perpendicular FIRE | Robust escaping from complex disordered/alloy local minima. |

For subsurface and bulk vacancy/interstitial hops (`allow_explore_bulk=true`),
Voronoi-guided NEB searches are accelerated through `ArrayFF` `BatchedNEB`.

## Direct `Adsorption 0.4` Integration

Gas-phase adsorption candidates (`rxnetgen.utils.adsorption`) delegate directly
to `adsorption >= 0.4`:

- Symmetry-reduced vacant site enumeration via
  `GraphAtomsSites(reduce_method="bliss", exclude_adsorbate_atoms=True)`
- Hybridization-aware flexible conformers via `RotamerEnsemble(dihedrals="auto")`
- Balanced angular/radial coverage via `Sampling.from_ladder`
- Zero-`Atoms` `GeometryFilter`, `AdsorbateStrainFilter`, and `local_bliss_key`
  deduplication before MLIP/DFT relaxation.

## Graph Reuse, `CatalogMatcher` & ITLEE Equivalence

`ReactionNetwork` supports both local subgraph reuse
(`exploration.search_mode=cluster`, `event.reuse_mode=subgraph`) and full-system
graph reuse (`search_mode=system`, `reuse_mode=graph`), backed by
`GraphAtoms.CatalogMatcher` batch matching:

- Optional **ITLEE geometric tolerance** (`geometry.tolerance > 0`) separates
  topologically identical but geometrically distinct isomers (e.g., strained
  facets or tilted adsorbates), with sliding-window `delta_halving` guarding
  against gradual surface reconstruction drift.
- **Deterministic epoch-lagged IP-SPS** (`thetacutoff > 0`,
  `ip_sps_epoch_lag=true`) aborts saddle searches early when trajectories align
  with already-cataloged saddles from frozen prior epochs.

## Adaptive Stopping & Thermally Accessible Window (TAW)

Choose the exploration stopping rule via `exploration.stopping_rule`:

- `legacy` (`LegacyXuWilliamsRule`): consecutive known-event confidence streak.
- `batch_plateau` (`BatchPlateauRule`): stops after `plateau_batches` batches
  with zero newly discovered events.
- `fixed_budget` (`FixedBudgetRule`): exact deterministic trial budget.
- `good_turing` (`GoodTuringStoppingRule`): unseen probability-mass upper bound
  $\le \delta$.
- `rate_weighted` (`RateWeightedCoverageRule`): Boltzmann rate-weighted
  Good–Turing unseen escape-flux bound with Williams (2024) $S = 1$ small-sample
  guard and reverse `hint` seeds.

Pairing any rule with **Thermally Accessible Window** (`exploration.taw_kbt`,
`taw_buffer_kbt`, `taw_zpe_margin_ev`) prevents kinetically irrelevant
high-barrier events from resetting stopping streaks or wasting TS/product
vibration evaluations.
