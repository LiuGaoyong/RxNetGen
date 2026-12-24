# Events, Rates & Thermodynamics

`rxnetgen.reaction` models elementary catalytic transformations as validated
graph-indexed events supporting both forward execution and rigorous microscopic
reversibility.

## Elementary Event Hierarchy

- **`Reaction`**: Langmuir–Hinshelwood surface reaction or bulk diffusion event
  linking reactant (`IS`), transition state (`TS`), and product (`FS`) graphs.
  Mandatory bidirectional TS quenching verifies connectivity to both basins.
- **`ReactionER`**: Eley–Rideal reaction coupling a gas-phase species directly
  with an adsorbed or surface site while preserving gas-phase chemical
  potential detailed balance.
- **`Adsorption` / `ActivatedAdsorption` / `Desorption`**: open-system gas
  exchange events using collision-theory Hertz–Knudsen sticking rates (or
  explicit transition-state barriers for activated adsorption) paired with
  `IdealGasThermo` desorption rates so $k_{\mathrm{ads}} / k_{\mathrm{des}}$
  satisfies exact thermodynamic detailed balance at $(T, P_i)$.

## Symmetry Cosets & Conformer Multi-Pathways

- **$O(3)$ parity-invariant symmetry factors**: `reaction_automorphism_order`
  and `count_distinct_reaction_pathways` compute exact reaction path
  degeneracies from reactant/TS automorphism groups so chiral and mirror
  enantiomer pathways are counted without double-counting.
- **Multi-pathway conformer retention (`#p1`)**: when distinct transition-state
  conformers share identical reactant and product bond graphs, `ReactionNetwork`
  retains distinct pathways via canonical pathway suffixes rather than silently
  overwriting competing channels.

## Prefactor Models & Optional Vibrations

Configure vibrational evaluation cost and transition-state rate formulas via
`event.check_frequency` and `event.prefactor_mode`:

| `prefactor_mode` | Behavior |
| --- | --- |
| `harmonic_tst` (default) | Full finite-difference harmonic TST partition ratios (with ZPE and vibrational entropy). |
| `vineyard` | Classical harmonic Vineyard frequency-product ratio with Truhlar low-frequency `clamp` continuity to prevent divergence on soft frustrated modes. |
| `lazy_harmonic` | Defers expensive TS/product Hessian calculations until a saddle passes deduplication and is newly accepted into the catalog. |
| `fixed` | Uses constant Arrhenius prefactor `event.default_prefactor` (default $10^{13}\,\text{s}^{-1}$); when combined with `event.check_frequency=false`, validates minima and saddles solely via force and minimum-mode curvature checks. |

## Quantum Tunneling (`event.tunneling_mode`)

`compute_tunneling_kappa` provides optional quantum tunneling corrections for
light-atom transfers (such as H/D spillover, C–H activation, and O–H cleavage):

- `none` (default): classical $\kappa(T) = 1$.
- `wigner`: leading-order Wigner transmission factor
  $\kappa_{\mathrm{W}}(T) = 1 + \frac{1}{24}\left(\frac{h|\nu^\ddagger|}{k_B T}\right)^2$.
- `eckart`: asymmetric 1D Eckart barrier numerical quadrature over the thermal
  Boltzmann distribution using forward/reverse barriers and imaginary TS
  frequency $|\nu^\ddagger|$.
