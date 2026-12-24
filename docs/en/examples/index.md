# Examples Overview

The `examples/` directory in `RxNetGen` showcases both dynamic nanoparticle
evolution and fixed-substrate heterogeneous catalysis workflows:

<div class="grid cards" markdown>

-   :material-cube-outline:{ .lg .middle } **`examples/Pd-Cluster/` & `PdAu-Cluster/`**

    ---

    Mobile metal and bimetallic nanoparticle OTF-KMC trajectories demonstrating
    surface diffusion, alloy segregation, and dynamic coordination observables.

-   :material-layers-outline:{ .lg .middle } **`examples/Pd-Surface/`**

    ---

    Periodic metal surface reaction network exploration with local-cluster
    reuse and Slurm HPC submission templates.

-   :material-molecule:{ .lg .middle } **`examples/PdZn-MSR/`**

    ---

    Fixed-substrate ordered $L1_0$ `PdZn(111)` methanol steam reforming (MSR)
    workflow exercising `substrate.fix_mode`, `SubstrateReference` keys, and
    direct `Adsorption 0.4` gas placement.

-   :material-flask-outline:{ .lg .middle } **`examples/Pd2Cu-CO2-Ethanol/`**

    ---

    Fixed-substrate ordered `Pd2Cu(110)` $\text{CO}_2$-to-ethanol reaction
    network and OTF-KMC workflow combining co-adsorption, C–C coupling paths,
    and post-processing analysis.

</div>

See [Catalytic Workflows](catalytic-workflows.md) for runnable command lines
and configuration highlights.
