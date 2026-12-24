# ruff: noqa: D100, D101, D102, D103, D104
"""Tests for stopping rules, MCAMC, recycling, and journal replay."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from graphatoms.system import System
from omegaconf import OmegaConf
from scipy.linalg import expm

from rxnetgen.config import EventConfig, RecyclingConfig, SuperbasinConfig
from rxnetgen.config.bonds import RawBondsConfig
from rxnetgen.network import ReactionNetwork
from rxnetgen.network._recorder import OldNewRecorder4Confidence
from rxnetgen.network._stopping import (
    GoodTuringStoppingRule,
    RateWeightedCoverageRule,
    compute_rate_weighted_unseen_bound,
)
from rxnetgen.network._superbasin import (
    ChannelRate,
    SuperbasinManager,
    sample_phase_type_escape_time,
    state_key_for_superbasin,
)
from rxnetgen.reaction import Reaction
from rxnetgen.runner.common._recycling import (
    _per_site_rmsds,
    select_recycle_candidates,
)


def test_good_turing_rate_weighted_and_williams_s1_guard() -> None:
    """Verify rate-weighted coverage, Good-Turing, Williams S=1 guard."""
    # 1) Equal barriers -> matches unweighted Good-Turing upper bound closely
    hits = {"e1": 10, "e2": 8, "e3": 1}
    b_eq = {"e1": 0.5, "e2": 0.5, "e3": 0.5}
    ub_eq = compute_rate_weighted_unseen_bound(hits, b_eq, temperature=500.0)
    # (1 + 2*sqrt(2)) / 19 ~= 0.2015
    assert ub_eq == pytest.approx(
        (1.0 + 2.0 * math.sqrt(2.0)) / 19.0, rel=1e-10
    )

    # 2) High-barrier singleton (1.8 eV) has tiny Boltzmann weight.
    b_hi = {"e1": 0.5, "e2": 0.5, "e3": 1.8}
    ub_hi = compute_rate_weighted_unseen_bound(hits, b_hi, temperature=500.0)
    assert ub_hi < 0.13

    # 3) GoodTuringStoppingRule & RateWeightedCoverageRule respect min_dir_id
    rec = OldNewRecorder4Confidence()
    for _ in range(40):
        rec.record_hit("e1", ea_ev=0.5)
    rec.next_dir_id = 10
    gt_blocked = GoodTuringStoppingRule(delta=0.10, min_dir_id=20)
    assert gt_blocked.should_stop(rec) is False
    rec.next_dir_id = 25
    assert gt_blocked.should_stop(rec) is True

    rw = RateWeightedCoverageRule(delta=0.15, temperature=500.0, min_dir_id=20)
    rec.record_hit("e_high", ea_ev=2.0)
    assert rw.should_stop(rec) is True

    # 4) Williams S=1 guard prevents premature stop when n_succ < 4
    rec_w = OldNewRecorder4Confidence()
    rec_w.record_hit("only_one")
    rec_w.record_hit("only_one")
    assert (
        rec_w.exploration_can_be_finished(confidence=0.95, min_found=2) is False
    )


def test_phase_type_escape_time_matches_exact_matrix_exponential() -> None:
    """Verify sample_phase_type_escape_time solves e_0^T exp(Q t) 1 = 1 - u."""
    # Asymmetric 2-state superbasin with fast internal exchange and slow exits
    q_mat = np.array([[-12.0, 10.0], [5.0, -6.0]], dtype=float)
    inv_neg_q = np.linalg.inv(-q_mat)
    mean_t = float(np.sum(inv_neg_q[0]))
    for u in (0.15, 0.5, 0.85):
        t_sample = sample_phase_type_escape_time(q_mat, 0, mean_t, u)
        surv = float(np.sum(expm(q_mat * t_sample)[0]))
        assert surv == pytest.approx(1.0 - u, abs=1e-6)


def test_superbasin_per_site_mcamc_certified_gate_and_persistence(
    tmp_path: Path,
) -> None:
    """Verify per-site channels, certified gate, energy, save/load."""
    cfg = SuperbasinConfig(
        scheme="mcamc",
        mcamc_transition_threshold=2,
        require_certified_basin=True,
    )
    mgr = SuperbasinManager(cfg)
    a0 = Atoms("H2", positions=[[0, 0, 0], [0, 0, 1.0]])
    a1 = Atoms("H2", positions=[[0, 0, 0], [0, 0, 1.2]])

    # Two distinct sites (siteA vs siteB) share the SAME rxn_key "diff".
    ch_s0 = [
        ChannelRate("diff", True, 1, 1e6, site_signature="siteA"),
        ChannelRate("diff", True, 1, 1e2, site_signature="siteB"),
    ]
    ch_s1 = [
        ChannelRate("diff", False, 1, 1e6, site_signature="siteA"),
        ChannelRate("escape", True, 1, 1e1, site_signature="siteE"),
    ]
    # Initially uncertified: require_certified_basin=True must NOT accelerate!
    mgr.register_state(
        "s0",
        energy=-10.0,
        atoms=a0,
        channels=ch_s0,
        match_modes={
            ("diff", True): np.array([[0, 1], [1, 0]], dtype=np.int32)
        },
        rate_overrides={("diff", True): 9e5},
        certified=False,
    )
    mgr.register_state(
        "s1",
        energy=-9.9,
        atoms=a1,
        channels=ch_s1,
        match_modes={
            ("diff", False): np.array([[0, 1]], dtype=np.int32),
            ("escape", True): np.array([[0, 1]], dtype=np.int32),
        },
        certified=False,
    )
    for _ in range(3):
        mgr.record_transition(
            prev_state="s0",
            next_state="s1",
            rxn_key="diff",
            is_forward=True,
            has_gas=False,
            site_signature="siteA",
        )
        mgr.record_transition(
            prev_state="s1",
            next_state="s0",
            rxn_key="diff",
            is_forward=False,
            has_gas=False,
            site_signature="siteA",
        )
    # Record siteB destination outside basin (must not overwrite siteA -> s1!)
    mgr.record_transition(
        prev_state="s0",
        next_state="s_other",
        rxn_key="diff",
        is_forward=True,
        has_gas=False,
        site_signature="siteB",
    )

    # Uncertified -> stays on BKL!
    dec_uncert = mgr.prepare_step("s0", ch_s0, {}, rng=np.random.default_rng(1))
    assert dec_uncert.kmc_mode == "bkl"

    # Certify both basin states -> MCAMC fires & preserves exit_state_energy!
    mgr.register_state(
        "s0",
        energy=-10.0,
        atoms=a0,
        channels=ch_s0,
        match_modes={
            ("diff", True): np.array([[0, 1], [1, 0]], dtype=np.int32)
        },
        rate_overrides={("diff", True): 9e5},
        certified=True,
    )
    mgr.register_state(
        "s1",
        energy=-9.9,
        atoms=a1,
        channels=ch_s1,
        match_modes={
            ("diff", False): np.array([[0, 1]], dtype=np.int32),
            ("escape", True): np.array([[0, 1]], dtype=np.int32),
        },
        certified=True,
    )
    dec = mgr.prepare_step("s0", ch_s0, {}, rng=np.random.default_rng(2))
    assert dec.kmc_mode == "mcamc"
    assert dec.mcamc_jump is not None
    assert dec.mcamc_jump.superbasin_size == 2
    assert dec.mcamc_jump.exit_state_key in ("s0", "s1")
    if dec.mcamc_jump.exit_state_key == "s0":
        assert dec.mcamc_jump.exit_state_energy == pytest.approx(-10.0)
        assert dec.mcamc_jump.site_signature == "siteB"
    else:
        assert dec.mcamc_jump.exit_state_energy == pytest.approx(-9.9)
        assert dec.mcamc_jump.site_signature == "siteE"

    # Save/load preserves full MCAMC cache and certified states.
    save_path = tmp_path / "sb.json"
    mgr.save(save_path)
    mgr2 = SuperbasinManager(cfg)
    mgr2.load(save_path)
    dec2 = mgr2.prepare_step("s0", ch_s0, {}, rng=np.random.default_rng(2))
    assert dec2.kmc_mode == "mcamc"
    assert dec2.mcamc_jump is not None
    assert dec2.mcamc_jump.exit_state_energy == pytest.approx(
        dec.mcamc_jump.exit_state_energy
    )

    # Joint state key distinguishes same-topology reconstructions.
    bonds = OmegaConf.structured(RawBondsConfig())
    cu_a = Atoms("Cu2", positions=[[0, 0, 0], [0, 0, 2.50]])
    cu_b = Atoms("Cu2", positions=[[0, 0, 0], [0, 0, 2.75]])
    s_a = System.from_ase(cu_a, parse_bonds=bonds)
    s_b = System.from_ase(cu_b, parse_bonds=bonds)
    assert s_a.hash == s_b.hash
    assert state_key_for_superbasin(
        s_a, include_geometry=True
    ) != state_key_for_superbasin(s_b, include_geometry=True)


def test_reaction_scaling_auto_unscales_on_broken_equilibrium() -> None:
    """Verify sliding-window reaction_scaling damps and unscales."""
    cfg = SuperbasinConfig(
        scheme="reaction_scaling",
        askmc_nf=4,
        askmc_alpha=0.5,
        askmc_gamma=5.0,
        qe_flux_tol=0.1,
    )
    mgr = SuperbasinManager(cfg)
    ch_fast = [
        ChannelRate("r1", True, 1, 1e6),
        ChannelRate("r_slow", True, 1, 1e1),
    ]
    ch_rev = [
        ChannelRate("r1", False, 1, 1e6),
        ChannelRate("r_slow", True, 1, 1e1),
    ]
    # Reach quasi-equilibrium (4 fwd, 4 rev)
    for _ in range(4):
        mgr.record_transition(
            prev_state="a",
            next_state="b",
            rxn_key="r1",
            is_forward=True,
            has_gas=False,
            prev_channels=ch_fast,
        )
        mgr.record_transition(
            prev_state="b",
            next_state="a",
            rxn_key="r1",
            is_forward=False,
            has_gas=False,
            prev_channels=ch_rev,
        )
    assert mgr._rxn_scales.get("r1", 1.0) < 1.0
    # Push directional events through sliding window -> auto-unscales
    for _ in range(20):
        mgr.record_transition(
            prev_state="a",
            next_state="b",
            rxn_key="r1",
            is_forward=True,
            has_gas=False,
            prev_channels=ch_fast,
        )
    assert mgr._rxn_scales.get("r1", 1.0) == pytest.approx(1.0)


def test_per_site_recycling_catches_defect_masked_by_terrace() -> None:
    """Verify per-site RMSD recycling triggers with 1 defect site."""
    bonds = OmegaConf.structured(RawBondsConfig())
    atoms_ref = Atoms(
        "Cu2",
        positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]],
        cell=[20.0, 20.0, 20.0],
        pbc=False,
    )
    atoms_p = Atoms(
        "Cu2",
        positions=[[0.0, 0.0, 0.0], [2.6, 0.0, 0.0]],
        cell=[20.0, 20.0, 20.0],
        pbc=False,
    )
    sys_ref = System.from_ase(atoms_ref, parse_bonds=bonds).update_energetics(
        energy=0.0, fmax=0.0, frequencies=None
    )
    sys_p = System.from_ase(atoms_p, parse_bonds=bonds).update_energetics(
        energy=-0.1, fmax=0.0, frequencies=None
    )
    rxn = Reaction(
        R=sys_ref,
        T=sys_ref.update_energetics(energy=0.5, fmax=0.0, frequencies=None),
        P=sys_p,
        check_frequency=False,
    )

    atoms_two = Atoms(
        "Cu4",
        positions=[
            [0.0, 0.0, 0.0],
            [2.5, 0.0, 0.0],  # site 0: pristine (RMSD = 0.0)
            [10.0, 0.0, 0.0],
            [12.95, 0.0, 0.0],  # site 1: stretched by 0.45 A (RMSD ~ 0.225 A)
        ],
        cell=[20.0, 20.0, 20.0],
        pbc=False,
    )
    sys_two = System.from_ase(atoms_two, parse_bonds=bonds)
    mm = np.array([[0, 1], [1, 0], [2, 3], [3, 2]], dtype=int)
    per_site = _per_site_rmsds(sys_two, rxn, mm)
    rmsds = sorted(r for _, r in per_site)
    assert rmsds[0] < 1e-6
    assert rmsds[-1] > 0.2

    rec_cfg = RecyclingConfig(mode="rmsd_triggered", rmsd_threshold=0.15)
    cands = select_recycle_candidates(
        rec_cfg,
        sys_two,
        [ChannelRate("r_dimer", True, 2, 1e4)],
        {("r_dimer", True): mm},
        lambda _k: rxn,
        {},
    )
    assert len(cands) == 1
    assert set(int(x) for x in cands[0][2].tolist()) == {2, 3}


def test_journal_replay_preserves_known_sps_and_soft_modes(
    tmp_path: Path,
) -> None:
    """Verify known_sps and soft_modes survive journal replay after restart."""
    bonds = OmegaConf.structured(RawBondsConfig())
    a_r = Atoms("Cu2", positions=[[0, 0, 0], [2.5, 0, 0]])
    a_p = Atoms("Cu2", positions=[[0, 0, 0], [2.7, 0, 0]])
    r = System.from_ase(a_r, parse_bonds=bonds).update_energetics(
        energy=0.0, fmax=0.0, frequencies=None
    )
    p = System.from_ase(a_p, parse_bonds=bonds).update_energetics(
        energy=-0.1, fmax=0.0, frequencies=None
    )
    rxn = Reaction(
        R=r,
        T=r.update_energetics(energy=0.4, fmax=0.0, frequencies=None),
        P=p,
        check_frequency=False,
    )
    net = ReactionNetwork(
        tmp_path / "net",
        restart=False,
        config=EventConfig(check_frequency=False),
    )
    net.persistence()  # baseline before un-persisted journal entries
    sp_disp = np.array([1.0, 0.0, 0.0], dtype=float)
    sp_mode = np.array([0.0, 1.0, 0.0], dtype=float)
    sm = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]], dtype=float)
    net.found(
        rxn,
        for_gas=None,
        for_cluster="ck1",
        for_system="s1",
        kind="dimer",
        already_simplified=True,
        ts_disp_flat=sp_disp,
        ts_mode_flat=sp_mode,
        persist=False,
    )
    net.set_cluster_soft_modes("ck1", sm, persist=False)

    # Restart directly from journal replay (without calling net.persistence())!
    net2 = ReactionNetwork(
        tmp_path / "net",
        restart=True,
        config=EventConfig(check_frequency=False),
    )
    sps = net2.scheduler.get_known_sps("ck1")
    assert sps is not None
    assert sps[0] == [rxn.hash]
    np.testing.assert_allclose(sps[1][0], sp_disp, atol=1e-12)
    assert sps[2] is not None
    np.testing.assert_allclose(sps[2][0], sp_mode, atol=1e-12)
    sm_loaded = net2.scheduler.get_soft_modes("ck1")
    assert sm_loaded is not None
    np.testing.assert_allclose(sm_loaded, sm, atol=1e-12)
