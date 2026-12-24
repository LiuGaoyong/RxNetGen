# Quick Start

`rxnetgen` operates in two primary simulation modes sharing the same persistent
graph-indexed `ReactionNetwork`:

- **`run_type=otfkmc`**: off-lattice kinetic Monte Carlo advancing one atomic
  state per KMC step, committing all workers to explore the active state and
  parallelize finite-difference vibrations.
- **`run_type=rxngen`**: automated reaction-network generation exploring a
  frontier of undiscovered intermediate states in waves or streaming batches.

## Inspecting the Default Configuration

Print the resolved Hydra/OmegaConf schema for any calculator and initial
structure:

```bash
uv run rxnetgen-config calculator=emt atoms=octahedron
```

## Running Your First OTF-KMC Simulation

Run an EMT nanoparticle OTF-KMC trajectory with native Lanczos saddle search,
fixed Arrhenius prefactors, Thermally Accessible Window (TAW) pruning, Method A
local saddle recycling, and exact MCAMC superbasin escape:

```bash
uv run rxnetgen-run \
  calculator=emt \
  atoms=octahedron \
  run_type=otfkmc \
  parallel=auto \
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

## Automated Reaction-Network Generation (`run_type=rxngen`)

To map out an elementary reaction network across a fixed catalytic slab (for
example, an ordered alloy surface with gas-phase reactants), enable
`run_type=rxngen` and `substrate.fix_mode`:

```bash
uv run rxnetgen-run \
  calculator=emt \
  run_type=rxngen \
  parallel=auto \
  substrate.fix_mode=from_atoms \
  substrate.use_rigid_substrate_key=true \
  rxngen.frontier_mode=wave \
  outputs=./rxngen_out
```

## Inspecting a Stored Reaction Network

Summarize states, elementary reactions, barrier distributions, and export
tables directly from the persisted network directory:

```bash
uv run rxnetgen-network ./kmc_out
```

Next steps:

- Explore Hydra configuration groups and CLI options in
  [CLI & Hydra Configuration](cli-and-config.md).
- Learn about rate models, tunneling, and detailed balance in
  [Events, Rates & Thermodynamics](../user-guide/events-and-kinetics.md).
