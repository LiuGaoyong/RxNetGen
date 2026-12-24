# Fixed Substrates, Recycling & Superbasins

Real catalytic simulations span both rigid-slab surface chemistry and dynamic
nanoparticle/oxide evolution with wide timescale separation. `rxnetgen 0.1`
provides dedicated machinery for all three regimes.

## First-Class Fixed-Substrate Catalysis (`substrate.*`)

For periodic surface slabs where metal/oxide substrate atoms remain fixed (or
partially constrained) while adsorbates diffuse and react:

- **Flexible constraint modes** (`substrate.fix_mode`):
  - `from_atoms`: honor `FixAtoms` already attached to the input structure;
  - `all`: freeze all clean-substrate atoms;
  - `z_below`: freeze substrate atoms below a $z$-coordinate cutoff;
  - `indices`: explicit atom-index list;
  - `none`: fully mobile substrate (default).
- **Zero-drift rigid-slab guarantees**:
  - 0-DOF clean-slab single-point fast path skips redundant relaxations;
  - 1-hop adsorbate degrees of freedom remain active during saddle searches;
  - Reaction application enforces strict `0.0 Å` substrate coordinate drift;
  - `substrate.use_rigid_substrate_key=true` unlocks microsecond
    `GraphAtoms.SubstrateReference` $O(1)$ hot-revisit keys while
    `allow_adsorbate_substrate_bond_changes=true` tracks chemisorption bond
    making/breaking.

## Local Approximation Guardrails & On-Demand Saddle Recycling

When reusing cataloged local-cluster events in crowded or evolving environments:

1. **Pre-BKL steric clash filter (`geometry.steric_clash_check=true`)**: drops
   Kabsch-mapped candidate events whose product coordinates produce interatomic
   contacts shorter than `steric_clash_scale` times the covalent radii sum.
2. **On-demand local saddle recycling (`recycling.mode`)**: re-converges
   matched saddles inside the exact current atomic environment (`off`,
   `rmsd_triggered`, `top_k`, or `all`), backed by an LRU cache:
   - **Method A** (`cluster_cutoff_radius <= 0` or `inf`, default `-1.0`): runs
     on the full `System` with `FixAtoms` outside `recycling.active_radius`.
   - **Method B** (`0 < cluster_cutoff_radius < inf`): carves a non-periodic
     local super-cluster for localized evaluation.
   - Corrects rates via a thermodynamic-cycle electronic shift (or full local
     harmonic vibrations with `recycling.recompute_vib=true`).
   - Optional `verify_connectivity` ($\pm$ FIRE downhill probes) and
     `verify_product_graph` (post-apply product topology check with bounded
     resampling) prevent silent topology drift.

## Fast–Slow Superbasin Acceleration (`superbasin.scheme`)

Low-barrier surface diffusion or fast conformer flips can trap standard BKL
KMC in flickering basins. `SuperbasinManager` implements three complementary
acceleration schemes with persistent `superbasin.json` restart state:

| Scheme | Method & Best Use Case |
| --- | --- |
| `none` (default) | Standard exact Bortz–Kalos–Lebowitz (BKL) kinetics. |
| `askmc` | Accelerated Superbasin KMC: symmetric forward/reverse rate damping with separation-ratio floor (`askmc_gamma`), optional barrier cap, and automatic reset upon basin escape. |
| `reaction_scaling` | Catalytic quasi-equilibrium reaction-channel scaling across distinct surface configurations, tailored to rapid adsorbate surface diffusion. |
| `mcamc` | Exact Absorbing Markov Chain superbasin escape (`MCAMCJump`), analytically computing mean first-passage escape times and exit probabilities over transient states while treating all open-system gas-exchange channels strictly as absorbing exits to conserve gas-phase stoichiometry. |
