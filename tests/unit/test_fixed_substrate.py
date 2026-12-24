# ruff: noqa: D100, D101, D102, D103, D104
"""Tests for fixed-substrate policies, 0-DOF, and slab builders."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
from ase.build import add_adsorbate, fcc100, molecule
from ase.constraints import FixAtoms
from graphatoms.system import System
from omegaconf import OmegaConf

from rxnetgen.config import Config, OptConfig, SubstrateConfig
from rxnetgen.config.bonds import RawBondsConfig
from rxnetgen.config.calculator import EMTCalcConfig
from rxnetgen.network._attempt import compute_dimer_mask
from rxnetgen.reaction._geometry_apply import (
    apply_reaction_once,
)
from rxnetgen.runner.common._dimer_search import helper_dimer_detailed
from rxnetgen.runner.common._opt_vib import helper_optimization_detailed
from rxnetgen.runner.common._substrate import (
    SubstratePolicy,
    bond_change_violates_fixed_policy,
    build_substrate_reference,
    canonical_rigid_substrate_key,
    is_fully_fixed_clean_substrate,
    strip_all_fixed_for_graphatoms,
)


def _load_example_module(rel_path: str):
    root = Path(__file__).resolve().parents[2]
    p = root / rel_path
    spec = importlib.util.spec_from_file_location(p.stem, p)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_substrate_policy_modes_and_0_dof_clean_slab() -> None:
    """Verify 5 fix_modes, 0-DOF SP+empty vib, and 0-DOF dimer skip."""
    slab = fcc100("Cu", size=(2, 2, 2), vacuum=10.0)
    bonds = OmegaConf.structured(RawBondsConfig())

    p_all = SubstratePolicy(fix_mode="all")
    a_all = p_all.apply_to_atoms(slab)
    assert is_fully_fixed_clean_substrate(a_all, policy=p_all) is True

    z_mid = float(np.median(slab.positions[:, 2]))
    p_z = SubstratePolicy(fix_mode="z_below", fix_z_below=z_mid)
    mask_z = p_z.fixed_mask_for_atoms(slab)
    assert int(np.count_nonzero(mask_z)) == 4

    p_idx = SubstratePolicy(fix_mode="indices", fix_indices=(0, 1))
    assert np.flatnonzero(p_idx.fixed_mask_for_atoms(slab)).tolist() == [0, 1]

    p_none = SubstratePolicy(fix_mode="none")
    assert int(np.count_nonzero(p_none.fixed_mask_for_atoms(slab))) == 0

    # 0-DOF clean fixed slab optimizes via direct SP (fmax=0, empty freqs)
    cfg = Config(
        atoms=None,
        bonds=bonds,
        system=None,
        calculator=OmegaConf.structured(EMTCalcConfig()),
        optimizer=OptConfig(fmax=0.05, steps=20),
        substrate=SubstrateConfig(fix_mode="all", n_clean_substrate=len(slab)),
    )
    sys_clean = p_all.apply_to_graph(
        System.from_ase(
            strip_all_fixed_for_graphatoms(a_all),
            parse_bonds=bonds,
            parse_atoms_is_outer_or_not=True,
        )
    )
    detail = helper_optimization_detailed(
        cfg, sys_clean, run_vibration=True, raise_when_fail=True
    )
    assert isinstance(detail.graph_or_msg, System)
    assert detail.graph_or_msg.energy is not None
    assert detail.graph_or_msg.fmax == 0.0
    assert detail.graph_or_msg.frequencies is not None
    assert len(detail.graph_or_msg.frequencies) == 0

    # 0-DOF clean fixed slab gracefully skips dimer search instead of raising
    dim_det = helper_dimer_detailed(
        cfg, detail.graph_or_msg, allow_network_read=False
    )
    assert isinstance(dim_det.event_or_msg, str)
    assert "no free atoms" in dim_det.event_or_msg.lower()


def test_fixed_slab_keeps_1hop_adsorbate_free_and_zero_drift_on_apply() -> None:
    """Verify adsorbate stays free on fixed slab with 0.0 A drift."""
    bonds = OmegaConf.structured(RawBondsConfig())
    slab = fcc100("Cu", size=(2, 2, 2), vacuum=10.0)
    n_sub = len(slab)
    co = molecule("CO")
    add_adsorbate(slab, co, 1.85, "ontop")
    is_ads = np.zeros(len(slab), dtype=bool)
    is_ads[n_sub:] = True
    slab.info["is_adsorbate"] = is_ads
    policy = SubstratePolicy(fix_mode="all", n_clean_substrate=n_sub)
    slab_fix = policy.apply_to_atoms(slab, is_adsorbate=is_ads)

    sys_r = policy.apply_to_graph(
        System.from_ase(
            slab_fix, parse_bonds=bonds, parse_atoms_is_outer_or_not=True
        )
    )
    mask = compute_dimer_mask(sys_r)
    # Substrate fixed, 1-hop CO adsorbate strictly FREE!
    assert not np.any(mask[:n_sub])
    assert np.all(mask[n_sub:])

    # Adsorbate-substrate bond changes allowed; fixed-fixed forbidden.
    pos_p = sys_r.positions.copy()
    pos_p[n_sub:, 0] += 1.2
    sys_p = sys_r.update_geometry(pos_p, parse_bonds=bonds, deep=True)
    assert (
        bond_change_violates_fixed_policy(
            sys_r,
            sys_p,
            allow_fixed_bonds_change=False,
            allow_adsorbate_substrate_bond_changes=True,
        )
        is False
    )

    # Deliberately introduce tiny noise into pattern substrate coords and apply:
    # fixed substrate atoms MUST exhibit exact 0.0 A drift!
    sys_r.positions.copy()
    p_noisy_pos = sys_p.positions.copy()
    p_noisy_pos[0] += np.array([0.05, -0.04, 0.03])
    sys_p_noisy = sys_p.model_copy(update={"positions": p_noisy_pos}, deep=True)
    applied, _ = apply_reaction_once(
        sys_r,
        sys_p_noisy,
        slab_fix,
        np.arange(len(slab_fix), dtype=int),
    )
    drift = np.max(
        np.abs(applied.positions[:n_sub] - slab_fix.positions[:n_sub])
    )
    assert float(drift) == 0.0
    assert any(isinstance(c, FixAtoms) for c in applied.constraints)

    # Rigid-substrate canonical key via SubstrateReference (clean & adsorbed)
    ref = build_substrate_reference(
        slab_fix, n_clean_substrate=n_sub, parse_bonds=bonds
    )
    k_clean = canonical_rigid_substrate_key(
        slab_fix[:n_sub],
        n_clean_substrate=n_sub,
        reference_substrate=ref,
        bonds=bonds,
    )
    assert k_clean.startswith(f"clean_substrate:{n_sub}:")
    k1 = canonical_rigid_substrate_key(
        slab_fix, n_clean_substrate=n_sub, reference_substrate=ref, bonds=bonds
    )
    k2 = canonical_rigid_substrate_key(
        slab_fix.copy(),
        n_clean_substrate=n_sub,
        reference_substrate=ref,
        bonds=bonds,
    )
    assert isinstance(k1, str) and len(k1) > 0 and k1 == k2


def test_pdzn_and_pd2cu_example_builders() -> None:
    """Verify PdZn(111) and Pd2Cu(110) example slab builders & stoichiometry."""
    mod_pdzn = _load_example_module("examples/PdZn-MSR/build.py")
    slab_pdzn = mod_pdzn.build_pdzn111_slab(
        repeat=(1, 1), layers=4, fix_mode="all", adsorbate="CH3OH"
    )
    syms_pz = slab_pdzn.get_chemical_symbols()
    assert syms_pz.count("Pd") == syms_pz.count("Zn")
    assert int(np.count_nonzero(slab_pdzn.info["is_adsorbate"])) == 6
    assert int(np.count_nonzero(slab_pdzn.info["is_fix"])) == len(slab_pdzn) - 6

    mod_pdcu = _load_example_module("examples/Pd2Cu-CO2-Ethanol/build.py")
    slab_pdcu = mod_pdcu.build_pd2cu110_slab(
        repeat=(1, 2), layers=4, fix_mode="bottom2", adsorbate="CO2"
    )
    syms_pc = slab_pdcu.get_chemical_symbols()
    assert syms_pc.count("Pd") == 2 * syms_pc.count("Cu")
    assert int(np.count_nonzero(slab_pdcu.info["is_adsorbate"])) == 3
    n_fix = int(np.count_nonzero(slab_pdcu.info["is_fix"]))
    assert 0 < n_fix < len(slab_pdcu) - 3
