# ruff: noqa: D100, D101, D102, D103, D104
"""Unit tests for steric filtering, Method A/B recycling, and guardrails."""

from __future__ import annotations

import math

import numpy as np
import pytest
from ase import Atoms
from ase.build import add_adsorbate, fcc100
from ase.constraints import FixAtoms
from ase.units import kB
from graphatoms.system import Cluster, System
from omegaconf import OmegaConf

from rxnetgen.config import Config, EMTCalcConfig, RecyclingConfig
from rxnetgen.config.bonds import RawBondsConfig
from rxnetgen.reaction import EventInfo, Reaction
from rxnetgen.runner.common._helper import (
    helper_dimer_detailed,
    helper_optimization,
)
from rxnetgen.runner.common._recycling import (
    RecycleCache,
    best_match_rmsd,
    build_local_recycle_domain,
    filter_steric_clashes,
    recycle_event_on_system,
    verify_applied_product,
)


def _make_pt100_hop_event() -> tuple[Config, System, Reaction, EventInfo]:
    """Create a real EMT Pt(100) adatom hopping reaction and system."""
    atoms = fcc100("Pt", size=(4, 4, 2), vacuum=12.0)
    add_adsorbate(atoms, "Pt", 1.611, "hollow")
    atoms.set_constraint(FixAtoms(mask=[a.tag > 1 for a in atoms]))
    cfg: Config = OmegaConf.structured(  # type: ignore[assignment]
        Config(
            calculator=EMTCalcConfig(),
            bonds=RawBondsConfig(),
            system={},
        )
    )
    cfg.event.check_frequency = False
    cfg.event.prefactor_mode = "fixed"
    cfg.event.temperature = 500.0
    cfg.saddle.method = "lanczos"

    sys_raw = System.from_ase(
        atoms=atoms,
        parse_bonds=cfg.bonds,  # type: ignore[arg-type]
        parse_atoms_is_outer_or_not=True,
    )
    sys_opt, _, _ = helper_optimization(
        config=cfg,
        graph=sys_raw,
        allow_hash_change=True,
        allow_not_connected=False,
        raise_when_fail=True,
        run_vibration=False,
        deep_copy=True,
    )
    assert isinstance(sys_opt, System)

    cluster = Cluster.from_select(
        sys_opt,
        np.array([len(atoms) - 1], dtype=int),
        env_threshold=8.0,
        max_moved_threshold=5.5,
        method="distance",
    )
    opt_cluster, _, _ = helper_optimization(
        config=cfg,
        graph=cluster,
        allow_hash_change=True,
        allow_not_connected=False,
        raise_when_fail=True,
        run_vibration=False,
        deep_copy=True,
    )
    assert isinstance(opt_cluster, Cluster)

    disp = np.zeros((len(opt_cluster), 3), dtype=float)
    core_i = int(np.flatnonzero(opt_cluster.is_core)[0])
    disp[core_i] = np.array([0.45, 0.0, 0.10])

    detail = helper_dimer_detailed(
        config=cfg,
        graph=opt_cluster,
        deep_copy=True,
        displacement=disp,
    )
    assert isinstance(detail.event_or_msg, Reaction)
    rxn = detail.event_or_msg.simplify(
        env_radius=cfg.event.simplified_threshold
    )
    assert isinstance(rxn, Reaction)
    info = EventInfo.from_event(
        event=rxn,
        for_system=sys_opt.hash,
        for_cluster=opt_cluster.hash,
        temperature=float(cfg.event.temperature),
        prefactor_mode="fixed",
        default_prefactor=float(cfg.event.default_prefactor),
    )
    return cfg, sys_opt, rxn, info


# ----------------------------------------------------------------------
#  Steric clash filtering
# ----------------------------------------------------------------------
def test_filter_steric_clashes_removes_blocked_sites() -> None:
    cfg, sys_opt, rxn, _ = _make_pt100_hop_event()
    mm = sys_opt.get_match_mode(rxn.R)
    assert mm is not None
    rows = mm.reshape(1, -1) if mm.ndim == 1 else mm
    assert len(rows) >= 2

    # Clean system: physically valid match rows survive steric clash check
    kept_clean = filter_steric_clashes(sys_opt, rxn, rows, scale=0.6)
    assert kept_clean is not None
    assert len(kept_clean) >= 2

    # Apply kept_clean[0] to find where the adatom lands, then place a spectator
    # Pt atom directly on top of that landing site to force a steric clash.
    base_at = sys_opt.to_ase(
        exclude_energetics=True, exclude_bond_attributes=True
    )
    cand0, _ = rxn.apply_once(base_at.copy(), kept_clean[0])
    disp0 = np.linalg.norm(cand0.positions - base_at.positions, axis=1)
    moved_idx = int(np.argmax(disp0))
    landing_pos = cand0.positions[moved_idx].copy()

    blocked_at = base_at.copy()
    blocked_at.info.clear()
    blocked_at.append("Pt")
    blocked_at.positions[-1] = landing_pos + np.array([0.05, 0.0, 0.0])
    blocked_sys = System.from_ase(
        atoms=blocked_at,
        parse_bonds=cfg.bonds,  # type: ignore[arg-type]
        parse_atoms_is_outer_or_not=True,
    )
    # Compact match rows (M, n_r) map pat_idx -> sys_idx directly (no padding
    # needed when a spectator atom is appended); blocking kept_clean[0]'s
    # landing site drops kept_clean[0] (and blocking all landing sites drops
    # every row).
    assert (
        filter_steric_clashes(blocked_sys, rxn, kept_clean[0], scale=0.6)
        is None
    )
    kept_partial = filter_steric_clashes(
        blocked_sys, rxn, kept_clean, scale=0.6
    )
    assert kept_partial is None or len(kept_partial) < len(kept_clean)

    all_blocked_at = base_at.copy()
    all_blocked_at.info.clear()
    seen_landings: list[np.ndarray] = []
    for r_row in kept_clean:
        cand_r, _ = rxn.apply_once(base_at.copy(), r_row)
        d_r = np.linalg.norm(cand_r.positions - base_at.positions, axis=1)
        lp = cand_r.positions[int(np.argmax(d_r))].copy()
        if all(float(np.linalg.norm(lp - p0)) > 0.2 for p0 in seen_landings):
            seen_landings.append(lp)
            all_blocked_at.append("Pt")
            all_blocked_at.positions[-1] = lp + np.array([0.05, 0.0, 0.0])
    all_blocked_sys = System.from_ase(
        atoms=all_blocked_at,
        parse_bonds=cfg.bonds,  # type: ignore[arg-type]
        parse_atoms_is_outer_or_not=True,
    )
    assert (
        filter_steric_clashes(all_blocked_sys, rxn, kept_clean, scale=0.6)
        is None
    )

    # Moving the spectator far away (no steric overlap) keeps all clean rows.
    far_at = base_at.copy()
    far_at.info.clear()
    far_at.append("Pt")
    far_at.positions[-1] = landing_pos + np.array([0.0, 0.0, 5.0])
    far_sys = System.from_ase(
        atoms=far_at,
        parse_bonds=cfg.bonds,  # type: ignore[arg-type]
        parse_atoms_is_outer_or_not=True,
    )
    kept_far = filter_steric_clashes(far_sys, rxn, kept_clean, scale=0.6)
    assert kept_far is not None
    assert len(kept_far) == len(kept_clean)


# ----------------------------------------------------------------------
#  Method A vs Method B domain construction
# ----------------------------------------------------------------------
@pytest.mark.parametrize("cutoff", [-1.0, 0.0, math.inf])
def test_build_local_recycle_domain_method_a(cutoff: float) -> None:
    _, sys_opt, _, _ = _make_pt100_hop_event()
    core = np.array([len(sys_opt) - 1], dtype=int)
    dom = build_local_recycle_domain(
        sys_opt,
        core_sys_indices=core,
        matched_sys_indices=core,
        active_radius=4.0,
        cluster_cutoff_radius=cutoff,
    )
    assert dom.method == "A"
    assert len(dom.atoms) == len(sys_opt)
    assert dom.reused_sys_energy == pytest.approx(float(sys_opt.energy))  # type: ignore[arg-type]
    assert bool(dom.free_mask[core[0]]) is True
    # Atoms beyond active_radius (or originally fixed) are constrained
    assert len(dom.atoms.constraints) > 0


def test_build_local_recycle_domain_method_b() -> None:
    # Larger slab so Method B strictly carves a smaller local super-cluster
    atoms = fcc100("Pt", size=(5, 5, 3), vacuum=12.0)
    add_adsorbate(atoms, "Pt", 1.611, "hollow")
    atoms.set_constraint(FixAtoms(mask=[a.tag > 1 for a in atoms]))
    cfg: Config = OmegaConf.structured(  # type: ignore[assignment]
        Config(
            calculator=EMTCalcConfig(),
            bonds=RawBondsConfig(),
            system={},
        )
    )
    sys_big = System.from_ase(
        atoms=atoms,
        parse_bonds=cfg.bonds,  # type: ignore[arg-type]
        parse_atoms_is_outer_or_not=True,
    )
    core = np.array([len(sys_big) - 1], dtype=int)
    dom_b = build_local_recycle_domain(
        sys_big,
        core_sys_indices=core,
        matched_sys_indices=core,
        active_radius=3.5,
        cluster_cutoff_radius=6.0,
    )
    assert dom_b.method == "B"
    assert len(dom_b.atoms) < len(sys_big)
    assert dom_b.reused_sys_energy is None
    assert not bool(np.any(dom_b.atoms.get_pbc()))
    assert int(core[0]) in dom_b.sys_to_work
    assert bool(dom_b.free_mask[dom_b.sys_to_work[int(core[0])]]) is True


# ----------------------------------------------------------------------
#  End-to-end EMT recycling: Method A, Method B, vib, connectivity, cache
# ----------------------------------------------------------------------
def test_recycle_event_method_a_and_b_under_strain() -> None:
    cfg, sys_opt, rxn, info = _make_pt100_hop_event()
    # Apply 2.5% lateral tensile strain to perturb the local barrier while
    # preserving the exact bond graph topology.
    strained_at = sys_opt.to_ase(
        exclude_energetics=True, exclude_bond_attributes=True
    ).copy()
    strained_at.info.clear()
    if sys_opt.idx_fix is not None and len(sys_opt.idx_fix) > 0:
        strained_at.set_constraint(
            FixAtoms(indices=np.asarray(sys_opt.idx_fix, dtype=int).tolist())
        )
    cell = strained_at.get_cell().copy()
    cell[0] *= 1.025
    cell[1] *= 1.025
    strained_at.set_cell(cell, scale_atoms=True)

    strained_raw = System.from_ase(
        atoms=strained_at,
        parse_bonds=cfg.bonds,  # type: ignore[arg-type]
        parse_atoms_is_outer_or_not=True,
    )
    strained_sys, _, _ = helper_optimization(
        config=cfg,
        graph=strained_raw,
        allow_hash_change=True,
        allow_not_connected=False,
        raise_when_fail=True,
        run_vibration=False,
        deep_copy=True,
    )
    assert isinstance(strained_sys, System)

    mm = strained_sys.get_match_mode(rxn.R)
    assert mm is not None
    row, _ = best_match_rmsd(strained_sys, rxn, mm)

    # Method A (cluster_cutoff_radius = -1.0, thermodynamic cycle)
    cfg.recycling = RecyclingConfig(
        mode="all",
        active_radius=5.0,
        cluster_cutoff_radius=-1.0,
        max_steps=80,
        recompute_vib=False,
        verify_connectivity=True,
    )
    res_a = recycle_event_on_system(
        cfg, strained_sys, rxn, row, info, is_forward=True
    )
    assert res_a.success, res_a.message
    assert res_a.method == "A"
    assert res_a.ea_local_pes is not None and res_a.ea_stored_pes is not None
    assert res_a.rate_corrected is not None and res_a.rate_corrected > 0.0
    # Strain must measurably shift the local PES barrier relative to catalog
    assert abs(res_a.ea_local_pes - res_a.ea_stored_pes) > 1e-2

    kbt = kB * float(cfg.event.temperature)
    expected_rate = info.rate_forword * math.exp(
        -(res_a.ea_local_pes - res_a.ea_stored_pes) / kbt
    )
    assert res_a.rate_corrected == pytest.approx(expected_rate, rel=1e-9)

    # Method B (carved super-cluster with frozen boundary shell 3.5..7.0 A)
    cfg.recycling = RecyclingConfig(
        mode="all",
        active_radius=3.5,
        cluster_cutoff_radius=7.0,
        max_steps=80,
        recompute_vib=False,
        verify_connectivity=False,
    )
    res_b = recycle_event_on_system(
        cfg, strained_sys, rxn, row, info, is_forward=True
    )
    assert res_b.success, res_b.message
    assert res_b.method == "B"
    assert res_b.ea_local_pes is not None and res_b.ea_local_pes > 0.0

    # Local vibration recomputation mode (recompute_vib=True vs False at same
    # active_radius & verify_connectivity=False)
    cfg.recycling = RecyclingConfig(
        mode="all",
        active_radius=3.0,
        cluster_cutoff_radius=-1.0,
        max_steps=80,
        recompute_vib=False,
        verify_connectivity=False,
    )
    res_novib = recycle_event_on_system(
        cfg, strained_sys, rxn, row, info, is_forward=True
    )
    assert res_novib.success, res_novib.message

    cfg.recycling = RecyclingConfig(
        mode="all",
        active_radius=3.0,
        cluster_cutoff_radius=-1.0,
        max_steps=80,
        recompute_vib=True,
        verify_connectivity=False,
    )
    res_vib = recycle_event_on_system(
        cfg, strained_sys, rxn, row, info, is_forward=True
    )
    assert res_vib.success, res_vib.message
    assert res_vib.rate_corrected is not None and res_vib.rate_corrected > 0.0
    assert res_vib.n_force_calls > res_novib.n_force_calls

    # RecycleCache LRU hit & eviction behavior
    cache = RecycleCache(max_entries=16)
    cache.put("sysA", info.key_rxn, True, res_a)
    assert cache.get("sysA", info.key_rxn, True) is res_a
    for i in range(20):
        cache.put(f"sys_{i}", info.key_rxn, True, res_a)
    assert len(cache) == 16
    assert cache.get("sysA", info.key_rxn, True) is None


# ----------------------------------------------------------------------
#  Post-apply product-graph verification
# ----------------------------------------------------------------------
def test_verify_applied_product_detects_basin_jump() -> None:
    cfg, sys_opt, rxn, _ = _make_pt100_hop_event()
    mm = sys_opt.get_match_mode(rxn.R)
    assert mm is not None
    applied, _ = rxn.apply(sys_opt, matched_indxs=mm)
    assert isinstance(applied, Atoms)
    assert verify_applied_product(cfg, applied, rxn.P, tolerance=0.0) is True

    # Pull the adatom far into vacuum so it breaks all bonds (basin jump)
    broken = applied.copy()
    broken.positions[-1, 2] += 5.0
    assert verify_applied_product(cfg, broken, rxn.P, tolerance=0.0) is False
