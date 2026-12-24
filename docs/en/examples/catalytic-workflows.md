# Catalytic Workflows

## Fixed-Substrate Catalysis: `PdZn-MSR` & `Pd2Cu-CO2-Ethanol`

Both `examples/PdZn-MSR/` (ordered $L1_0$ `PdZn(111)`) and
`examples/Pd2Cu-CO2-Ethanol/` (ordered `Pd2Cu(110)`) illustrate how to freeze
the catalytic slab while exploring complex multi-step reaction networks and
running off-lattice KMC:

- **Fixed-slab configuration**:
  - `substrate.fix_mode=from_atoms` (or `all` / `z_below`) locks substrate
    coordinates (`0.0 Å` drift during event application);
  - `substrate.use_rigid_substrate_key=true` accelerates state revisiting with
    `GraphAtoms.SubstrateReference`;
  - `substrate.allow_adsorbate_substrate_bond_changes=true` tracks chemisorption
    and dissociation across surface alloy sites.
- **Two complementary run modes on the same surface**:
  - Use `run_type=rxngen` with `rxngen.frontier_mode=wave` (or `streaming`) to
    systematically enumerate intermediates and competing C–O / C–H / C–C
    pathways across the frontier.
  - Use `run_type=otfkmc` (optionally with `superbasin.scheme=mcamc` or
    `reaction_scaling`) to sample finite-temperature kinetic trajectories and
    export the discovered mechanism to `pykmclib` via `export_to_pykmclib`.

## Dynamic Nanoparticle Evolution: `Pd-Cluster` & `PdAu-Cluster`

For unsupported nanoparticles and bimetallic clusters where metal atoms reconstruct
alongside surface reactions:

- Leave `substrate.fix_mode=none` so metal diffusion, edge-to-terrace migration,
  and segregation events are discovered alongside adsorbate chemistry.
- Enable `geometry.tolerance > 0` (ITLEE) with `geometry.delta_halving=true`
  and `recycling.mode=rmsd_triggered` to guard against local approximation
  drift as facets reshape.
- Attach `DynamicEvolutionObserver` (from `rxnetgen.analysis.dynamics`) to track
  generalized coordination numbers (GCN), alloy segregation fractions,
  Warren–Cowley short-range order, and Steinhardt $Q_4/Q_6$ order parameters.

## Post-Processing & Mechanism Export

```python
from rxnetgen.analysis import (
    build_reaction_graph,
    export_network_json,
    find_bottleneck_pathways,
    recalculate_rate_table,
)
```

After a `rxngen` or `otfkmc` campaign finishes, use `recalculate_rate_table` to
sweep $(T, P)$ conditions, identify rate-controlling paths with
`find_bottleneck_pathways`, solve steady-state microkinetics via
`solve_steady_state_mkm`, and quantify barrier-error propagation with
`hierarchical_bayesian_variance_decomposition`.
