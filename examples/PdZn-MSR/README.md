# Methanol Steam Reforming (MSR) on Fixed L10 PdZn(111)

Fixed-substrate reaction-network generation (`rxngen`) and off-lattice KMC
(`otfkmc`) benchmark for methanol steam reforming
($\text{CH}_3\text{OH} + \text{H}_2\text{O} \to \text{CO}_2 + 3\text{H}_2$)
on ordered L10 $\text{PdZn}(111)$, cross-referenced against:

> Y. Jiang, Y. Huang, H. Guo, H. Zhu, and Z.-X. Chen,
> *"Comparative simulations of methanol steam reforming on PdZn alloy using
> kinetic Monte Carlo and mean-field microkinetic model,"*
> **J. Chem. Phys.** **161**, 024701 (2024).
> DOI: [10.1063/5.0206139](https://doi.org/10.1063/5.0206139)

## Quick Start

```bash
# 1. Build the 4-layer L10 PdZn(111) slab (all substrate atoms fixed or bottom 2 layers)
python build.py --fix-mode all --out rxngen/slab.traj
python build.py --fix-mode all --out otfkmc/slab.traj

# 2. Automatic reaction network generation (auto-selects multicore or MPI)
cd rxngen
rxnetgen-run --config-path . --config-name run

# 3. Off-lattice KMC at 523 K, 1 atm (CH3OH:H2O = 1:2) with reaction scaling
cd ../otfkmc
rxnetgen-run --config-path . --config-name run
```

To relax the top two slab layers while keeping the bottom two fixed, pass
`--fix-mode bottom2` to `build.py` and set `substrate.fix_mode=from_atoms`.
