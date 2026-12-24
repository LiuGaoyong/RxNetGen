# $\text{CO}_2$ Hydrogenation to Ethanol on Fixed $\text{Pd}_2\text{Cu}(110)$

Fixed-substrate reaction-network search (`rxngen`) and off-lattice KMC
(`otfkmc`) benchmark for $\text{CO}_2$ hydrogenation to ethanol on ordered
$\text{Pd}_2\text{Cu}(110)$, cross-referenced against:

- H. Guo, H. Zhu, G.-Y. Liu, and Z.-X. Chen,
  *ACS Catal.* **14**, 5720–5734 (2024).
  DOI: [10.1021/acscatal.4c00067](https://doi.org/10.1021/acscatal.4c00067)
- Y. Jiang, H. Guo, F. Cheng, and Z.-X. Chen,
  *J. Phys. Chem. C* **129**, 8096–8105 (2025).
  DOI: [10.1021/acs.jpcc.4c08652](https://doi.org/10.1021/acs.jpcc.4c08652)

## Quick Start

```bash
# 1. Build the ordered 4-layer Pd2Cu(110) slab
python build.py --fix-mode all --out rxngen/slab.traj
python build.py --fix-mode all --out otfkmc/slab.traj

# 2. Automatic reaction network search (C2 stoichiometric pruning, auto parallel)
cd rxngen
rxnetgen-run --config-path . --config-name run

# 3. Off-lattice KMC at 440 K, 32 atm (H2:CO2 = 3:1)
cd ../otfkmc
rxnetgen-run --config-path . --config-name run
```

For fast local smoke runs without GPU/MLIP weights, override the calculator on
the command line with `calculator._target_=ase.calculators.emt.EMT`.
