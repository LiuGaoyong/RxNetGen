"""Fixed and rigid substrate policies for RxnGen and OTF-KMC.

Provides :class:`SubstratePolicy` so fixed-slab catalysis simulations (such as
``PdZn(111)`` MSR or ``Pd2Cu(110)`` CO2-to-ethanol) keep substrate atoms
strictly fixed (0.0 A drift) without violating ``graphatoms 4.2`` ``AtomTag``
invariants, while:

* Allowing 0-DOF clean rigid substrates to skip redundant relaxation/vibration
  and evaluate single-point electronic energy directly (``F = E_elec``);
* Keeping 1-hop adsorbate atoms bonded to fixed substrate atoms FREE during
  dimer/saddle exploration;
* Permitting adsorbate–substrate bond formation/cleavage while forbidding
  fixed–fixed substrate bond changes;
* Broadcasting a compact ``SubstrateReference`` via ``SharedArrayBundle`` for
  microsecond canonical rigid-substrate keys via ``graphatoms >= 4.2``.
"""

from __future__ import annotations

import dataclasses as dc
from typing import Any

import numpy as np
from ase import Atoms
from ase.constraints import FixAtoms
from graphatoms.system import SysGraph

from rxnetgen.config import Config, SubstrateConfig

__all__ = [
    "SubstratePolicy",
    "apply_substrate_policy_to_atoms",
    "apply_substrate_policy_to_graph",
    "bond_change_violates_fixed_policy",
    "build_substrate_reference",
    "canonical_rigid_substrate_key",
    "infer_n_clean_substrate",
    "is_fully_fixed_clean_substrate",
    "resolve_substrate_policy",
    "strip_all_fixed_for_graphatoms",
]


@dc.dataclass(frozen=True, slots=True)
class SubstratePolicy:
    """Resolved fixed-substrate policy derived from :class:`SubstrateConfig`."""

    fix_mode: str = "from_atoms"
    fix_z_below: float | None = None
    fix_indices: tuple[int, ...] = ()
    n_clean_substrate: int | None = None
    use_rigid_substrate_key: bool = False
    allow_adsorbate_substrate_bond_changes: bool = True

    @classmethod
    def from_config(cls, config: Config | None) -> SubstratePolicy:
        """Build a :class:`SubstratePolicy` from ``config.substrate``."""
        sub_cfg = getattr(config, "substrate", None)
        if sub_cfg is None:
            sub_cfg = SubstrateConfig()
        raw_idx = getattr(sub_cfg, "fix_indices", ()) or ()
        z_raw = getattr(sub_cfg, "fix_z_below", None)
        n_clean_raw = getattr(sub_cfg, "n_clean_substrate", None)
        return cls(
            fix_mode=str(getattr(sub_cfg, "fix_mode", "from_atoms")).lower(),
            fix_z_below=None if z_raw is None else float(z_raw),
            fix_indices=tuple(int(i) for i in raw_idx),
            n_clean_substrate=(
                None if n_clean_raw is None else int(n_clean_raw)
            ),
            use_rigid_substrate_key=bool(
                getattr(sub_cfg, "use_rigid_substrate_key", False)
            ),
            allow_adsorbate_substrate_bond_changes=bool(
                getattr(sub_cfg, "allow_adsorbate_substrate_bond_changes", True)
            ),
        )

    def _resolve_adsorbate_mask(
        self,
        atoms: Atoms,
        is_adsorbate: np.ndarray | None,
    ) -> np.ndarray:
        n = len(atoms)
        if is_adsorbate is not None and len(is_adsorbate) == n:
            return np.asarray(is_adsorbate, dtype=bool)
        if "is_adsorbate" in atoms.info:
            arr = np.asarray(atoms.info["is_adsorbate"], dtype=bool)
            if len(arr) == n:
                return arr
        ads_mask = np.zeros(n, dtype=bool)
        n_clean = self.n_clean_substrate
        if n_clean is None and "n_clean_substrate" in atoms.info:
            raw_nc = atoms.info.get("n_clean_substrate")
            if raw_nc is not None:
                n_clean = int(raw_nc)
        if n_clean is not None and 0 < n_clean < n:
            ads_mask[n_clean:] = True
        return ads_mask

    @staticmethod
    def _mask_from_atoms(atoms: Atoms) -> np.ndarray:
        n = len(atoms)
        mask = np.zeros(n, dtype=bool)
        for con in atoms.constraints or ():
            if isinstance(con, FixAtoms):
                idx_arr = np.asarray(con.get_indices(), dtype=int)
                mask[idx_arr[(idx_arr >= 0) & (idx_arr < n)]] = True
        if not np.any(mask) and "is_fix" in atoms.info:
            arr_f = np.asarray(atoms.info["is_fix"], dtype=bool)
            if len(arr_f) == n:
                mask = arr_f.copy()
        return mask

    def fixed_mask_for_atoms(
        self,
        atoms: Atoms,
        *,
        is_adsorbate: np.ndarray | None = None,
    ) -> np.ndarray:
        """Return boolean mask of length ``len(atoms)`` marking fixed atoms."""
        n = len(atoms)
        if n == 0 or self.fix_mode == "none":
            return np.zeros(n, dtype=bool)

        ads_mask = self._resolve_adsorbate_mask(atoms, is_adsorbate)
        mode = self.fix_mode
        if mode == "all":
            n_clean = self.n_clean_substrate
            if n_clean is None and "n_clean_substrate" in atoms.info:
                raw_nc = atoms.info.get("n_clean_substrate")
                if raw_nc is not None:
                    n_clean = int(raw_nc)
            if n_clean is not None:
                n_sub = min(n, max(0, int(n_clean)))
                mask = np.zeros(n, dtype=bool)
                mask[:n_sub] = True
                mask[ads_mask] = False
                return mask
            return ~ads_mask

        if mode == "z_below":
            z_thr = (
                float(self.fix_z_below)
                if self.fix_z_below is not None
                else -np.inf
            )
            pos = np.asarray(atoms.get_positions(), dtype=float)
            return (pos[:, 2] <= z_thr) & (~ads_mask)

        if mode == "indices":
            mask = np.zeros(n, dtype=bool)
            valid = [i for i in self.fix_indices if 0 <= i < n]
            if valid:
                mask[valid] = True
            mask[ads_mask] = False
            return mask

        return self._mask_from_atoms(atoms)

    def apply_to_atoms(
        self,
        atoms: Atoms,
        *,
        is_adsorbate: np.ndarray | None = None,
    ) -> Atoms:
        """Return a copy of ``atoms`` with consistent ``FixAtoms``."""
        out = atoms.copy()
        if self.fix_mode == "from_atoms":
            return out
        mask = self.fixed_mask_for_atoms(out, is_adsorbate=is_adsorbate)
        kept_cons = [
            c for c in (out.constraints or ()) if not isinstance(c, FixAtoms)
        ]
        if bool(np.any(mask)):
            kept_cons.append(FixAtoms(mask=mask.tolist()))
        out.set_constraint(kept_cons)
        out.info["is_fix"] = mask.copy()
        return out

    def apply_to_graph[GraphT: SysGraph](self, graph: GraphT) -> GraphT:
        """Apply substrate fixed mask onto ``graph.is_fix`` when valid.

        Preserves ``graphatoms 4.2`` ``AtomTag`` invariants: when EVERY atom in
        a clean rigid substrate is fixed (0 adsorbates yet), ``graph.is_fix``
        is left ``None`` on the graph object and ``FixAtoms`` is enforced at
        the ASE/calculator layer via :meth:`apply_to_atoms`.
        """
        if self.fix_mode == "from_atoms":
            return graph
        atoms = graph.to_ase(
            exclude_bond_attributes=True, exclude_energetics=True
        )
        mask = self.fixed_mask_for_atoms(
            atoms, is_adsorbate=getattr(graph, "is_adsorbate", None)
        )
        update: dict[str, Any] = {
            "is_fix": None if bool(np.all(mask)) else mask
        }
        if (
            self.n_clean_substrate is not None
            and getattr(graph, "is_adsorbate", None) is None
            and 0 < self.n_clean_substrate < len(graph)
        ):
            ads = np.zeros(len(graph), dtype=bool)
            ads[self.n_clean_substrate :] = True
            update["is_adsorbate"] = ads
        return graph.model_copy(update=update, deep=False)


def strip_all_fixed_for_graphatoms(atoms: Atoms) -> Atoms:
    """Strip all-atom ``FixAtoms`` / ``is_fix`` before ``System.from_ase``.

    ``graphatoms 4.2`` ``AtomTag`` validates that not all atoms carry
    ``is_fix=True`` simultaneously; for clean fully-fixed substrates, fixed
    constraints are applied at the calculator/ASE layer via
    :class:`SubstratePolicy`.
    """
    n = len(atoms)
    if n == 0:
        return atoms
    fixed = np.zeros(n, dtype=bool)
    for con in atoms.constraints or ():
        if isinstance(con, FixAtoms):
            idx = np.asarray(con.get_indices(), dtype=int)
            fixed[idx[(idx >= 0) & (idx < n)]] = True
    if not np.any(fixed) and "is_fix" in atoms.info:
        arr = np.asarray(atoms.info["is_fix"], dtype=bool)
        if len(arr) == n:
            fixed = arr
    if not bool(np.all(fixed)):
        return atoms
    cleaned = atoms.copy()
    kept_cons = [
        c for c in (cleaned.constraints or ()) if not isinstance(c, FixAtoms)
    ]
    cleaned.set_constraint(kept_cons)
    cleaned.info.pop("is_fix", None)
    return cleaned


def infer_n_clean_substrate(
    obj: Atoms | SysGraph,
    *,
    policy: SubstratePolicy | None = None,
) -> int | None:
    """Infer clean substrate atom count from policy, ``info``, or tags."""
    if policy is not None and policy.n_clean_substrate is not None:
        return int(policy.n_clean_substrate)
    if isinstance(obj, Atoms):
        raw_nc = obj.info.get("n_clean_substrate")
        if raw_nc is not None and int(raw_nc) > 0:
            return int(raw_nc)
        raw_ads = obj.info.get("is_adsorbate")
        if raw_ads is not None and len(raw_ads) == len(obj):
            n_sub = int(np.count_nonzero(~np.asarray(raw_ads, dtype=bool)))
            return n_sub if n_sub > 0 else None
        if policy is not None and policy.fix_mode == "all" and len(obj) > 0:
            return len(obj)
        return None
    is_ads = getattr(obj, "is_adsorbate", None)
    if is_ads is not None and len(is_ads) == len(obj):
        n_sub = int(np.count_nonzero(~np.asarray(is_ads, dtype=bool)))
        return n_sub if n_sub > 0 else None
    if policy is not None and policy.fix_mode == "all" and len(obj) > 0:
        return len(obj)
    return None


def resolve_substrate_policy(config: Config | None) -> SubstratePolicy:
    """Shortcut returning :meth:`SubstratePolicy.from_config`."""
    return SubstratePolicy.from_config(config)


def apply_substrate_policy_to_atoms(
    config: Config | None,
    atoms: Atoms,
    *,
    is_adsorbate: np.ndarray | None = None,
) -> Atoms:
    """Apply ``config.substrate`` fixed constraints to ``atoms``."""
    return SubstratePolicy.from_config(config).apply_to_atoms(
        atoms, is_adsorbate=is_adsorbate
    )


def apply_substrate_policy_to_graph[GraphT: SysGraph](
    config: Config | None,
    graph: GraphT,
) -> GraphT:
    """Apply ``config.substrate`` fixed flags onto ``graph``."""
    return SubstratePolicy.from_config(config).apply_to_graph(graph)


def is_fully_fixed_clean_substrate(
    graph: SysGraph | Atoms,
    *,
    policy: SubstratePolicy | None = None,
) -> bool:
    """Return True when EVERY atom in ``graph`` is fixed (0 free DOFs)."""
    if isinstance(graph, Atoms):
        n = len(graph)
        if n == 0:
            return False
        if policy is not None and policy.fix_mode != "from_atoms":
            mask = policy.fixed_mask_for_atoms(graph)
            return bool(np.all(mask))
        fixed = np.zeros(n, dtype=bool)
        for con in graph.constraints or ():
            if isinstance(con, FixAtoms):
                idx = np.asarray(con.get_indices(), dtype=int)
                fixed[idx[(idx >= 0) & (idx < n)]] = True
        return bool(np.all(fixed))

    if not hasattr(graph, "__len__"):
        return False
    n = len(graph)
    if n == 0:
        return False
    is_fix = getattr(graph, "is_fix", None)
    if is_fix is not None and len(is_fix) == n and bool(np.all(is_fix)):
        return True
    if policy is not None and policy.fix_mode == "all":
        is_ads = getattr(graph, "is_adsorbate", None)
        if (is_ads is None or not bool(np.any(is_ads))) and (
            policy.n_clean_substrate is None
            or n <= int(policy.n_clean_substrate)
        ):
            return True
    return False


def bond_change_violates_fixed_policy(
    reactant: SysGraph,
    other: SysGraph,
    *,
    allow_fixed_bonds_change: bool = False,
    allow_adsorbate_substrate_bond_changes: bool = True,
) -> bool:
    """Return True if bond changes between structures violate policy.

    When ``allow_adsorbate_substrate_bond_changes=True`` (default for catalysis
    on fixed slabs), forming or breaking a bond between a FREE adsorbate atom
    and a FIXED substrate atom is **permitted**; only bonds between two FIXED
    atoms (or bonds involving fixed non-adsorbate boundary atoms in a cluster
    cut when neither endpoint is an adsorbate) are forbidden.
    """
    if allow_fixed_bonds_change:
        return False
    idx_fix = np.asarray(getattr(reactant, "idx_fix", []), dtype=int)
    if idx_fix.size == 0:
        return False
    fixed_set = set(idx_fix.tolist())
    break_bonds, make_bonds = reactant.bond_difference(other)
    if not break_bonds and not make_bonds:
        return False

    is_ads = getattr(reactant, "is_adsorbate", None)
    ads_set = (
        set(np.flatnonzero(np.asarray(is_ads, dtype=bool)).tolist())
        if is_ads is not None
        else set()
    )
    for pair in (*break_bonds, *make_bonds):
        u, v = int(pair[0]), int(pair[1])
        u_fix = u in fixed_set
        v_fix = v in fixed_set
        if not (u_fix or v_fix):
            continue
        if u_fix and v_fix:
            return True
        # Exactly one endpoint is fixed.
        free_end = v if u_fix else u
        if allow_adsorbate_substrate_bond_changes and free_end in ads_set:
            continue
        return True
    return False


def build_substrate_reference(
    atoms: Atoms | SysGraph,
    *,
    n_clean_substrate: int | None = None,
    parse_bonds: Any = None,
) -> Any:
    """Build a ``graphatoms.system.SubstrateReference`` for rigid-slab keys."""
    from graphatoms.system import SubstrateReference

    if isinstance(atoms, SysGraph):
        ase_at = atoms.to_ase(
            exclude_bond_attributes=True, exclude_energetics=True
        )
    else:
        ase_at = atoms.copy()
    if n_clean_substrate is not None and 0 < int(n_clean_substrate) < len(
        ase_at
    ):
        ase_at = ase_at[: int(n_clean_substrate)].copy()
    return SubstrateReference.from_substrate(ase_at, parse_bonds=parse_bonds)


def canonical_rigid_substrate_key(
    atoms: Atoms | SysGraph,
    *,
    n_clean_substrate: int,
    reference_substrate: Any = None,
    bonds: Any = None,
) -> str:
    """Return microsecond canonical key for a rigid-substrate configuration."""
    from adsorption.dedup import local_bliss_key

    ase_at = (
        atoms.to_ase(exclude_bond_attributes=True, exclude_energetics=True)
        if isinstance(atoms, SysGraph)
        else atoms
    )
    n_sub = int(n_clean_substrate)
    if len(ase_at) <= n_sub:
        return f"clean_substrate:{n_sub}:{ase_at.get_chemical_formula()}"
    return local_bliss_key(
        ase_at,
        n_substrate=n_sub,
        reference_substrate=reference_substrate,
        bonds=bonds,
    )
