# ruff: noqa: D100, D101, D102, D103, D104
"""Tests for in-memory vibrations, matching prefilters, and local banks."""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pytest
from ase import Atoms
from ase.build import add_adsorbate, fcc100, molecule
from ase.calculators.emt import EMT
from ase.calculators.singlepoint import SinglePointCalculator as SPC
from ase.cluster import Octahedron
from ase.constraints import FixAtoms
from ase.units import invcm
from ase.vibrations import Vibrations
from graphatoms.system import Cluster, Gas, SysGraph, System
from omegaconf import OmegaConf

from rxnetgen.config import Config, EventConfig, ExplConfig, OptConfig
from rxnetgen.config.bonds import RawBondsConfig
from rxnetgen.config.calculator import EMTCalcConfig
from rxnetgen.network import ReactionNetwork
from rxnetgen.network._attempt import (
    AttemptSpec,
    KnownEventFingerprint,
    compute_dimer_mask,
    compute_event_fingerprint,
    compute_vib_indices,
    extract_soft_modes,
    generate_initial_displacement,
)
from rxnetgen.network._recorder import OldNewRecorder4Confidence
from rxnetgen.network._scheduler import Scheduler
from rxnetgen.parallel import pin_worker_threads
from rxnetgen.reaction import ApplyPayload, Reaction
from rxnetgen.runner.common import _helper
from rxnetgen.utils import asetools

DATA = Path(__file__).parent.parent / "data"


def _reference_ase_vib(atoms: Atoms, calc, ignore_fqmin: float = 10.0):
    a = atoms.copy()
    a.calc = calc
    a.calc.reset()
    with TemporaryDirectory() as tmpdir:
        vib = Vibrations(a, name=tmpdir)
        vib.run()
        vd = vib.get_vibrations()
    eng, modes = vd.get_energies_and_modes(all_atoms=True)
    freq = np.asarray(eng / invcm, dtype=complex)
    freq = np.real(freq) - np.imag(freq)
    return freq, modes


def test_in_memory_call_vib_matches_ase_vibrations_and_zero_extra_eq_call() -> (
    None
):
    # 1. Gas molecule (no constraints)
    h2o = molecule("H2O")
    h2o.center(vacuum=6.0)
    f_ref_gas, _ = _reference_ase_vib(h2o, EMT(), ignore_fqmin=10.0)
    f_mem_gas, _ = asetools.call_vib(h2o.copy(), EMT(), ignore_fqmin=10.0)
    np.testing.assert_allclose(f_mem_gas, f_ref_gas, atol=1e-10)

    # 2. Constrained Cu cluster (FixAtoms)
    atoms = Octahedron("Cu", length=3, cutoff=1)
    atoms.set_constraint(FixAtoms(indices=list(range(8))))  # 5 free atoms
    f_ref, _ = _reference_ase_vib(atoms, EMT(), ignore_fqmin=10.0)
    calc = EMT()
    with asetools._count_calculator_calls(calc) as calls:
        f_mem, modes = asetools.call_vib(atoms.copy(), calc, ignore_fqmin=10.0)
    np.testing.assert_allclose(f_mem, f_ref, atol=1e-10)
    assert modes.shape == (3 * 5, len(atoms), 3)
    # Strictly 6 * N_free = 30 calls (no wasted eq force call)
    assert calls[0] == 30

    # 3. __helper_vibration reuses cached SPC energy/forces without extra call
    a_spc = atoms.copy()
    calc2 = EMT()
    a_spc.calc = calc2
    e0 = a_spc.get_potential_energy()
    f0 = a_spc.get_forces()
    a_spc.calc = SPC(a_spc, energy=e0, forces=f0)

    cfg = Config(
        atoms=None,
        bonds=OmegaConf.structured(RawBondsConfig()),
        system=None,
        calculator=OmegaConf.structured(EMTCalcConfig()),
        exploration=ExplConfig(),
        event=EventConfig(min_frequency=10.0, max_force=100.0),
        optimizer=OptConfig(),
    )
    sys_g = SysGraph.from_ase(a_spc, parse_bonds=cfg.bonds)
    calc_cached = _helper.get_calculator(cfg)
    with asetools._count_calculator_calls(calc_cached) as h_calls:
        out_g, _ = _helper.__helper_vibration(
            config=cfg,
            result=sys_g,
            result_atoms=a_spc,
            check_minima=False,
            check_ts=False,
        )
    assert out_g.energy == pytest.approx(e0)
    assert h_calls[0] == 30  # exactly 6 * N_free, zero extra equilibrium call!


def test_downhill_kick_orients_away_from_reactant_first(monkeypatch) -> None:
    d = DATA / "for-match"
    r = SysGraph.read_npz(d / "minima" / "Pd236" / "1824a8.npz")
    p = SysGraph.read_npz(d / "minima" / "Pd236" / "515f12.npz")
    ts = SysGraph.read_npz(d / "ts" / "Pd236" / "1824a8.npz")

    cfg = Config(
        atoms=None,
        bonds=OmegaConf.structured(RawBondsConfig()),
        system=None,
        calculator=None,
        exploration=ExplConfig(
            downhill_kick_step=0.15,
            skip_product_vib_on_known=False,
        ),
        event=EventConfig(simplified_threshold=7.0),
        optimizer=OptConfig(),
    )
    ts_ref = r.update_geometry(
        ts.positions, parse_bonds=cfg.bonds
    ).update_energetics(
        energy=float(ts.energy), fmax=0.0, frequencies=ts.frequencies
    )
    p_ref = r.update_geometry(
        p.positions, parse_bonds=cfg.bonds
    ).update_energetics(
        energy=float(p.energy), fmax=0.0, frequencies=p.frequencies
    )

    # Deliberately supply an imaginary mode pointing BACK toward R!
    disp_ts = ts_ref.positions - r.positions
    if len(r.idx_fix) > 0:
        disp_ts[r.idx_fix] = 0.0
    anti_mode = -disp_ts.copy()
    anti_modes = np.array([anti_mode])

    ts_atoms = ts_ref.to_ase()
    p_atoms = p_ref.to_ase()
    p_atoms.calc = SPC(
        p_atoms,
        energy=float(p_ref.energy),
        forces=np.zeros((len(p_atoms), 3)),
    )
    r_atoms = r.to_ase()
    r_atoms.calc = SPC(
        r_atoms,
        energy=float(r.energy),
        forces=np.zeros((len(r_atoms), 3)),
    )

    opt_calls = 0
    kick_dots: list[float] = []

    def fake_opt(*, atoms, **kw):
        nonlocal opt_calls
        opt_calls += 1
        delta = atoms.positions - ts_atoms.positions
        dot_val = float(np.dot(delta.ravel(), disp_ts.ravel()))
        kick_dots.append(dot_val)
        # Moving along +disp_ts leads to P; moving along -disp_ts returns to R
        if dot_val > 0.0:
            return [p_atoms], True
        return [r_atoms], True

    monkeypatch.setattr(_helper, "get_calculator", lambda _c: EMT())
    monkeypatch.setattr(
        asetools,
        "call_dimer_extended",
        lambda **kw: asetools.DimerRunResult(
            trajectory=[r_atoms, ts_atoms],
            final_atoms=ts_atoms,
            converged=True,
            eigenmode=anti_mode,
            curvature=-1.0,
            n_steps=4,
            n_force_calls=12,
        ),
    )
    monkeypatch.setattr(
        _helper,
        "__helper_vibration",
        lambda *, check_ts, result, **kw: (
            (
                result.update_energetics(
                    energy=float(ts_ref.energy),
                    fmax=0.0,
                    frequencies=ts_ref.frequencies,
                ),
                anti_modes,
            )
            if check_ts
            else (
                result.update_energetics(
                    energy=float(p_ref.energy),
                    fmax=0.0,
                    frequencies=p_ref.frequencies,
                ),
                anti_modes,
            )
        ),
    )
    monkeypatch.setattr(asetools, "call_optimization", fake_opt)

    detail = _helper.helper_dimer_detailed(
        config=cfg,
        graph=r,
        allow_fixed_bonds_change=True,
        allow_network_read=False,
    )
    assert isinstance(detail.event_or_msg, Reaction)
    # Mandatory bidirectional quench runs both ends; 1st end went away from R!
    assert opt_calls == 2
    assert kick_dots[0] > 0.0 and kick_dots[1] < 0.0


def test_matching_prefilter_dedup_cache_and_ts_free_apply(
    tmp_path: Path, monkeypatch
) -> None:
    d = DATA / "for-match"
    r = SysGraph.read_npz(d / "minima" / "Pd236" / "1824a8.npz")
    p = SysGraph.read_npz(d / "minima" / "Pd236" / "515f12.npz")
    ts = SysGraph.read_npz(d / "ts" / "Pd236" / "1824a8.npz")
    rxn = Reaction(R=r, T=ts, P=p).simplify(env_radius=7.0)
    sys_obj = System.from_ase(Octahedron("Pd", 8))

    # 1. Zero-false-negative pre-filter on real Pd system (tol=0 and tol=0.2)
    sig = _helper.system_match_signature(sys_obj)
    assert _helper.pattern_can_match_system(sig, rxn.R, tolerance=0.0) is True
    assert _helper.pattern_can_match_system(sig, rxn.R, tolerance=0.2) is True

    # Rejects impossible element composition (Cu system cannot match Pd pattern)
    cu_sys = System.from_ase(Octahedron("Cu", 4, cutoff=1))
    cu_sig = _helper.system_match_signature(cu_sys)
    assert _helper.pattern_can_match_system(cu_sig, rxn.R, tolerance=0.0) is (
        False
    )
    assert _helper.pattern_can_match_system(cu_sig, rxn.R, tolerance=0.5) is (
        False
    )

    # 2. ApplyPayload matches EventBase.apply bit-for-bit without TS
    cfg = Config(
        atoms=None,
        bonds=OmegaConf.structured(RawBondsConfig()),
        system=None,
        calculator=None,
        event=EventConfig(),
    )
    net = ReactionNetwork(
        path=tmp_path / "event", restart=False, config=cfg.event
    )
    net.found(rxn, for_gas=None, for_cluster="c1", for_system="s1")

    # Verify read_event_for_apply never touches db_ts
    def _forbid_ts(*a, **k):
        raise AssertionError("db_ts should not be accessed by apply!")

    monkeypatch.setattr(net.db_ts, "__getitem__", _forbid_ts)
    _, payload = net.read_event_for_apply(rxn.hash)
    assert isinstance(payload, ApplyPayload)

    # Verify in-memory SysGraph cache returns the identical object on 2nd read
    r_first = net.read_sysgraph(
        net.read_event_info(rxn.hash).key_r, "minima", True
    )
    r_second = net.read_sysgraph(
        net.read_event_info(rxn.hash).key_r, "minima", True
    )
    assert r_first is r_second

    # Verify compute_apply with ApplyPayload matches Reaction.apply bit-for-bit
    _, _, match_arr = _helper.compute_match(
        cfg, sys_obj, True, rxn.hash, rxn.R, tolerance=0.0
    )
    assert match_arr is not None
    atoms_ev, rmsd_ev = rxn.apply(sys_obj, matched_indxs=match_arr)
    _, _, atoms_pl, rmsd_pl = _helper.compute_apply(
        cfg,
        sys_obj,
        rxn.hash,
        True,
        match_arr,
        payload,
        raise_when_fail=True,
        tolerance=0.0,
    )
    assert isinstance(atoms_pl, Atoms)
    assert rmsd_pl == pytest.approx(rmsd_ev)
    np.testing.assert_allclose(atoms_pl.positions, atoms_ev.positions)

    # 3. compute_apply_chunk reuses LAD match across duplicate patterns
    lad_calls = 0
    orig_match = System.get_match_mode

    def _counting_match(self, *a, **kw):
        nonlocal lad_calls
        lad_calls += 1
        return orig_match(self, *a, **kw)

    monkeypatch.setattr(System, "get_match_mode", _counting_match)
    chunk_out = _helper.compute_apply_chunk(
        cfg,
        sys_obj,
        [("r1", True, None), ("r2", True, None), ("r3", True, None)],
        {"r1": payload, "r2": payload, "r3": payload},
        {"r1": 0.0, "r2": 0.0, "r3": 0.0},
        parse_new_system=True,
    )
    assert lad_calls == 1
    assert len(chunk_out) == 3
    assert all(isinstance(item[2], System) for item in chunk_out)


def test_thread_pinning_and_neb_calc_pool_and_skip_init_opt(
    monkeypatch,
) -> None:
    prev = os.environ.get("OMP_NUM_THREADS")
    try:
        pin_worker_threads(2)
        assert os.environ["OMP_NUM_THREADS"] == "2"
        assert os.environ["MKL_NUM_THREADS"] == "2"
        assert os.environ["OPENBLAS_NUM_THREADS"] == "2"
    finally:
        if prev is None:
            os.environ.pop("OMP_NUM_THREADS", None)
        else:
            os.environ["OMP_NUM_THREADS"] = prev

    cfg = Config(
        atoms=None,
        bonds=OmegaConf.structured(RawBondsConfig()),
        system=None,
        calculator=OmegaConf.structured(EMTCalcConfig()),
        parallel="serial",
    )
    pool1 = _helper.get_neb_calculators(cfg, nimages=5)
    pool2 = _helper.get_neb_calculators(cfg, nimages=5)
    assert len(pool1) == 5
    assert pool1 is pool2
    assert pool1[0] is _helper.get_calculator(cfg)

    # Verify build_neb_images(initial_optimized=True) optimizes only final
    opt_targets: list[int] = []
    orig_opt = asetools.call_optimization

    def _spy_opt(atoms, *a, **kw):
        opt_targets.append(len(atoms))
        return orig_opt(atoms, *a, **kw)

    monkeypatch.setattr(asetools, "call_optimization", _spy_opt)
    a0 = fcc100("Cu", size=(2, 2, 1), vacuum=10.0)
    add_adsorbate(a0, "Cu", 1.5, "hollow")
    a0.set_constraint(FixAtoms(indices=[0, 1, 2, 3]))
    a1 = a0.copy()
    a1.positions[-1, 0] += 0.3
    imgs = asetools.build_neb_images(
        a0,
        EMT(),
        a1,
        nimages=3,
        max_steps=30,
        fmax=0.2,
        initial_optimized=True,
    )
    assert len(imgs) == 3
    assert len(opt_targets) == 1  # only final endpoint optimized!


def test_pre_ts_vib_dedup_fallback_and_audit(monkeypatch) -> None:
    d = DATA / "for-match"
    r = SysGraph.read_npz(d / "minima" / "Pd236" / "1824a8.npz")
    p = SysGraph.read_npz(d / "minima" / "Pd236" / "515f12.npz")
    ts = SysGraph.read_npz(d / "ts" / "Pd236" / "1824a8.npz")

    cfg = Config(
        atoms=None,
        bonds=OmegaConf.structured(RawBondsConfig()),
        system=None,
        calculator=None,
        exploration=ExplConfig(
            skip_ts_vib_on_known_sp=True,
            pre_ts_vib_angle_deg=5.0,
            pre_ts_vib_mode_cos=0.95,
            pre_vib_energy_tol=0.05,
        ),
        event=EventConfig(simplified_threshold=7.0),
        optimizer=OptConfig(),
    )
    ts_ref = r.update_geometry(
        ts.positions, parse_bonds=cfg.bonds
    ).update_energetics(
        energy=float(ts.energy), fmax=0.0, frequencies=ts.frequencies
    )
    p_ref = r.update_geometry(
        p.positions, parse_bonds=cfg.bonds
    ).update_energetics(
        energy=float(p.energy), fmax=0.0, frequencies=p.frequencies
    )
    rxn_simp = Reaction(R=r, T=ts_ref, P=p_ref).simplify(env_radius=7.0)
    fp = compute_event_fingerprint(rxn_simp.hash, r=r, p=p_ref, t=ts_ref)

    mask = compute_dimer_mask(r)
    sp_disp = (ts_ref.positions - r.positions)[mask].reshape(-1)
    sp_disp_unit = (sp_disp / np.linalg.norm(sp_disp)).reshape(1, -1)
    fake_mode = np.zeros((len(r), 3), dtype=float)
    free_i = int(np.flatnonzero(mask)[0])
    fake_mode[free_i] = [1.0, 0.0, 0.0]
    mode_flat = fake_mode[mask].reshape(-1)
    mode_unit = (mode_flat / np.linalg.norm(mode_flat)).reshape(1, -1)
    known_sps = ([rxn_simp.hash], sp_disp_unit, mode_unit)

    ts_atoms = ts_ref.to_ase()
    ts_atoms.calc = SPC(
        ts_atoms,
        energy=float(ts_ref.energy),
        forces=np.zeros((len(ts_atoms), 3)),
    )
    p_atoms = p_ref.to_ase()
    p_atoms.calc = SPC(
        p_atoms,
        energy=float(p_ref.energy),
        forces=np.zeros((len(p_atoms), 3)),
    )

    vib_calls: list[str] = []
    monkeypatch.setattr(_helper, "get_calculator", lambda _c: EMT())
    monkeypatch.setattr(
        asetools,
        "call_dimer_extended",
        lambda **kw: asetools.DimerRunResult(
            trajectory=[r.to_ase(), ts_atoms],
            final_atoms=ts_atoms,
            converged=True,
            eigenmode=fake_mode,
            curvature=-1.0,
            n_steps=4,
            n_force_calls=12,
        ),
    )
    monkeypatch.setattr(
        _helper,
        "__helper_vibration",
        lambda *, check_ts, result, **kw: (
            vib_calls.append("ts" if check_ts else "minima")
            or (
                result.update_energetics(
                    energy=float(ts_ref.energy if check_ts else p_ref.energy),
                    fmax=0.0,
                    frequencies=(
                        ts_ref.frequencies if check_ts else p_ref.frequencies
                    ),
                ),
                np.array([fake_mode]),
            )
        ),
    )
    r_atoms = r.to_ase()
    r_atoms.calc = SPC(
        r_atoms,
        energy=float(r.energy),
        forces=np.zeros((len(r_atoms), 3)),
    )
    monkeypatch.setattr(
        asetools,
        "call_optimization",
        lambda *, atoms, **kw: (
            (
                [p_atoms]
                if float(
                    np.dot(
                        (atoms.positions - ts_atoms.positions).ravel(),
                        fake_mode.ravel(),
                    )
                )
                >= 0.0
                else [r_atoms]
            ),
            True,
        ),
    )

    # 1. Normal step: matches known SP & downhill P -> skips BOTH TS and P vib!
    spec = AttemptSpec(
        cluster_key="c1",
        dir_id=1,
        batch_id=0,
        seed=42,
        audit_no_ip_sps=False,
    )
    det = _helper.helper_dimer_detailed(
        config=cfg,
        graph=r,
        allow_fixed_bonds_change=True,
        known_events={rxn_simp.hash: fp},
        known_sps=known_sps,
        attempt_spec=spec,
        allow_network_read=False,
    )
    assert det.is_pre_ts_vib_old is True
    assert det.is_pre_vib_old is True
    assert det.matched_event_hash == rxn_simp.hash
    assert vib_calls == []  # ZERO vibration calls!

    # 2. Audit stride: records candidate hash AND runs full TS vibration!
    vib_calls.clear()
    audit_spec = AttemptSpec(
        cluster_key="c1",
        dir_id=16,
        batch_id=1,
        seed=42,
        audit_no_ip_sps=True,
    )
    det_audit = _helper.helper_dimer_detailed(
        config=cfg,
        graph=r,
        allow_fixed_bonds_change=True,
        known_events={rxn_simp.hash: fp},
        known_sps=known_sps,
        attempt_spec=audit_spec,
        allow_network_read=False,
    )
    assert det_audit.is_pre_ts_vib_old is False
    assert det_audit.pre_ts_vib_audit_candidate_hash == rxn_simp.hash
    assert "ts" in vib_calls

    # 3. Mismatch on energy tolerance -> falls back cleanly to full TS+P vib!
    vib_calls.clear()
    bad_fp = KnownEventFingerprint(
        event_hash=rxn_simp.hash,
        dE_elec=(fp.dE_elec or 0.0) + 2.0,
        Ea_elec=fp.Ea_elec,
    )
    det_fb = _helper.helper_dimer_detailed(
        config=cfg,
        graph=r,
        allow_fixed_bonds_change=True,
        known_events={rxn_simp.hash: bad_fp},
        known_sps=known_sps,
        attempt_spec=spec,
        allow_network_read=False,
    )
    assert det_fb.is_pre_ts_vib_old is False
    assert isinstance(det_fb.event_or_msg, Reaction)
    assert vib_calls == ["ts", "minima"]

    # 4. Recorder circuit-breaker disables pre-TS-vib on FP > 2%
    rec = OldNewRecorder4Confidence()
    assert rec.record_pre_ts_vib_audit(is_false_positive=False) is False
    assert rec.record_pre_ts_vib_audit(is_false_positive=True) is True
    assert rec.pre_ts_vib_disabled is True


def test_local_bank_l0_l3_determinism_and_scheduler_round_trip(
    tmp_path: Path,
) -> None:
    d = DATA / "for-match" / "desorption"
    cluster = Cluster.read_npz(d / "Pd49.npz")
    mask = compute_dimer_mask(cluster)
    n_free = int(np.count_nonzero(mask))
    assert n_free > 0

    # Synthetic soft modes extracted & cached in Scheduler
    fake_freqs = np.array([-5.0, 25.0, 40.0, 80.0])
    fake_modes = np.zeros((4, cluster.natoms, 3), dtype=float)
    free_idx = np.flatnonzero(mask)
    fake_modes[1, free_idx[0]] = [1.0, 0.0, 0.0]
    fake_modes[2, free_idx[0]] = [0.0, 1.0, 0.0]
    fake_modes[3, free_idx[0]] = [0.0, 0.0, 1.0]
    sm = extract_soft_modes(
        cluster, fake_freqs, fake_modes, mask=mask, max_modes=2, fqmin=10.0
    )
    assert sm is not None
    assert sm.shape == (2, 3 * n_free)

    # Scheduler round-trip with allow_pickle=False + legacy compat
    sched = Scheduler()
    ck = cluster.get_key_for_metadata(False)
    assert sched.set_soft_modes(ck, sm) is True
    npz_path = tmp_path / "scheduler.npz"
    sched.write_npz(npz_path)
    reloaded = Scheduler.read_npz(npz_path)
    sm_loaded = reloaded.get_soft_modes(ck)
    assert sm_loaded is not None
    np.testing.assert_allclose(sm_loaded, sm)

    # Verify L0 (+/-), L1, L2, L3 across dir_id = 0..80 are strictly masked
    # and deterministic across repeated calls.
    for dir_id in (0, 1, 2, 3, 4, 5, 10, 40, 80):
        spec = AttemptSpec(
            cluster_key=ck,
            dir_id=dir_id,
            batch_id=dir_id // 16,
            seed=100 + dir_id,
            strategy="local_bank",
        )
        d1 = generate_initial_displacement(
            cluster, spec, soft_modes=sm_loaded, local_bank_gauss_ratio=0.25
        )
        d2 = generate_initial_displacement(
            cluster, spec, soft_modes=sm_loaded, local_bank_gauss_ratio=0.25
        )
        assert d1 is not None and d2 is not None
        np.testing.assert_allclose(d1, d2)
        assert np.all(d1[~mask] == 0.0)
        assert np.linalg.norm(d1[mask]) > 0.0

    # L0 opposite-sign check: dir_id=0 and dir_id=1 must be +v0 and -v0
    s0 = AttemptSpec(
        cluster_key=ck, dir_id=0, batch_id=0, seed=1, strategy="local_bank"
    )
    s1 = AttemptSpec(
        cluster_key=ck, dir_id=1, batch_id=0, seed=2, strategy="local_bank"
    )
    disp0 = generate_initial_displacement(cluster, s0, soft_modes=sm_loaded)
    disp1 = generate_initial_displacement(cluster, s1, soft_modes=sm_loaded)
    assert disp0 is not None and disp1 is not None
    np.testing.assert_allclose(disp0, -disp1)

    # Graceful degradation when soft_modes=None (legacy cluster without cache)
    disp_no_l0 = generate_initial_displacement(cluster, s0, soft_modes=None)
    assert disp_no_l0 is not None
    assert np.all(disp_no_l0[~mask] == 0.0)
    assert np.linalg.norm(disp_no_l0[mask]) > 0.0


def test_cluster_consistent_local_vib_and_metadata_guard(
    tmp_path: Path,
) -> None:
    # 1. Build a Cu38 cluster and compare vib_mode="all" vs "dimer_mask"
    atoms = Octahedron("Cu", length=4, cutoff=1)
    bonds = OmegaConf.structured(RawBondsConfig())
    sys_obj = System.from_ase(
        atoms, parse_bonds=bonds, parse_atoms_is_outer_or_not=True
    )
    core = [i for i, o in enumerate(sys_obj.is_outer) if o][0]
    cluster = Cluster.from_select(
        sys_obj,
        [core],
        env_threshold=7.5,
        max_moved_threshold=5.0,
        method="distance",
    )

    assert compute_vib_indices(cluster, vib_mode="all") is None
    idx_dm = compute_vib_indices(cluster, vib_mode="dimer_mask")
    assert idx_dm is not None
    assert len(idx_dm) == int(np.count_nonzero(compute_dimer_mask(cluster)))
    assert len(idx_dm) < cluster.natoms - cluster.nfix

    idx_rad = compute_vib_indices(cluster, vib_mode="radius", vib_radius=3.5)
    assert idx_rad is not None
    assert core in idx_rad or int(cluster.idx_core[0]) in idx_rad

    # Gas always ignores local vib pruning
    gas = Gas.from_ase(molecule("CO"), parse_bonds=bonds)
    assert compute_vib_indices(gas, vib_mode="dimer_mask") is None

    # 2. Verify cluster optimization with vib_mode="dimer_mask" produces
    #    exactly 3 * len(idx_dm) frequencies and soft_modes!
    cfg_dm = Config(
        atoms=None,
        bonds=bonds,
        system=None,
        calculator=OmegaConf.structured(EMTCalcConfig()),
        exploration=ExplConfig(local_bank_soft_modes=4),
        event=EventConfig(
            min_frequency=10.0,
            max_force=0.05,
            vib_mode="dimer_mask",
        ),
        optimizer=OptConfig(steps=80, fmax=0.05),
    )
    opt_det = _helper.helper_optimization_detailed(
        config=cfg_dm,
        graph=cluster,
        allow_hash_change=True,
        run_vibration=True,
    )
    assert isinstance(opt_det.graph_or_msg, Cluster)
    assert opt_det.graph_or_msg.frequencies is not None
    assert len(opt_det.graph_or_msg.frequencies) == 3 * len(idx_dm)
    assert opt_det.soft_modes is not None
    assert opt_det.soft_modes.shape[1] == 3 * len(idx_dm)

    # 3. Verify MetaDataBasic legacy reload works & vib_mode switch is blocked!
    legacy_dir = tmp_path / "legacy_net"
    shutil.copytree(DATA / "for-rxnet", legacy_dir)
    from rxnetgen.network._recorder import RecorderInfo

    (legacy_dir / "exploration.csv").write_text(
        RecorderInfo.get_csv_title() + "\n"
    )
    # Default EventConfig (vib_mode="all") reloads legacy network cleanly
    net_ok = ReactionNetwork(
        path=legacy_dir,
        restart=True,
        config=EventConfig(),
    )
    assert net_ok.metadata.basic.vib_mode == "all"

    # Switching vib_mode on an existing network MUST fail consistency check
    with pytest.raises(AssertionError):
        ReactionNetwork(
            path=legacy_dir,
            restart=True,
            config=EventConfig(vib_mode="dimer_mask"),
        )
