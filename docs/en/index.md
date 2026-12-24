# RxNetGen

**Automated reaction network exploration and off-lattice kinetic Monte Carlo
(OTF-KMC) simulation for heterogeneous catalysis.**

`rxnetgen` discovers surface reactions, bulk diffusion events, molecular
adsorption, and desorption on the fly using minimum-mode saddle searches and
NEB paths, indexes them in a reusable chemical-graph reaction network, and runs
either **off-lattice OTF-KMC** (`run_type=otfkmc`) or **breadth-first reaction
network generation** (`run_type=rxngen`). It builds directly on
[`GraphAtoms`](https://liugaoyong.github.io/GraphAtoms/) (`>=4.2.0`),
[`ArrayFF`](https://liugaoyong.github.io/ArrayFF/) (`>=0.4.1`), and
[`Adsorption`](https://liugaoyong.github.io/Adsorption/) (`>=0.4.0`).

<div class="grid cards" markdown>

-   :material-chemical-weapon:{ .lg .middle } **Events, Kinetics & Thermodynamics**

    ---

    Surface & Eley–Rideal reactions, `IdealGasThermo` adsorption/desorption
    detailed balance, Wigner/Eckart tunneling, harmonic/Vineyard/fixed
    prefactors, and conformer multi-pathway retention (`#p1`).

    [:octicons-arrow-right-24: Events, Rates & Thermodynamics](user-guide/events-and-kinetics.md)

-   :material-compass-rose:{ .lg .middle } **Saddle Backends & Adaptive Stopping**

    ---

    Four native saddle-search backends (`ase_dimer`, `lanczos` with RFO/L-BFGS/FIRE,
    `gpr_dimer`, and `artn`), Voronoi-guided `BatchedNEB` bulk diffusion,
    Thermally Accessible Window (TAW), and rate-weighted Good–Turing stopping.

    [:octicons-arrow-right-24: Exploration, Saddles & Stopping](user-guide/exploration-and-saddles.md)

-   :material-layers-outline:{ .lg .middle } **Fixed Substrates, Recycling & Superbasins**

    ---

    First-class fixed-slab catalysis (`substrate.*`) with `0.0 Å` drift and
    `SubstrateReference` keys, Method A/B on-demand local saddle recycling,
    and `askmc`, `reaction_scaling`, and exact `mcamc` superbasin escape.

    [:octicons-arrow-right-24: Fixed Substrates, Recycling & Superbasins](user-guide/fixed-substrate-and-recycling.md)

-   :material-server-network:{ .lg .middle } **Auto-Parallel HPC & Scientific Analysis**

    ---

    Default `parallel=auto` (local multicore or automatic RDMA `mpi` under
    `mpirun`/`srun`), unified `serial`/`multiprocessing`/`ray`/`dask`/`dask-mpi`/`mpi`
    runners, multi-`(T, P)` pathways, MKM/DRC/Bayesian UQ, and dynamic
    evolution observables.

    [:octicons-arrow-right-24: Parallelism & Multi-Node HPC](user-guide/parallel-and-hpc.md)

</div>

## Quick Install

```bash
pip install rxnetgen                 # Core reaction network & OTF-KMC
pip install "rxnetgen[mpi]"          # Native RDMA MPI backend (mpi4py)
pip install "rxnetgen[dask-mpi]"     # Multi-node Slurm Dask-MPI backend
pip install "rxnetgen[ray]"          # Ray distributed backend
pip install "rxnetgen[nequip]"       # NequIP MLIP calculator
```

## Ecosystem Role

`RxNetGen` integrates the full catalytic simulation stack — reusing
`Adsorption` for site/pose generation, `GraphAtoms` for bond graphs,
`CatalogMatcher`, ITLEE equivalence, and persistence, and `ArrayFF` for
multi-backend HPC parallelism, `BatchedNEB`, and force fields:

```mermaid
flowchart LR
    A["ArrayFF (Potentials · BatchedNEB · Parallel Engine)"] --> R["RxNetGen (Reaction Network · OTF-KMC · UQ)"]
    G["GraphAtoms (Bond Graphs · CatalogMatcher · ITLEE · DB)"] --> R
    AD["Adsorption (Sites · Rotamers · Ladder · Local BLISS)"] --> R
    A --> AD
    G --> AD
```
