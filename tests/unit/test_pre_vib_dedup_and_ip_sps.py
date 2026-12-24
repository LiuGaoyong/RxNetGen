# ruff: noqa: D100, D101, D102, D103, D104
"""Unit tests for pre-product-vib dedup, downhill kick fix & IP-SPS pruning."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from ase.build import add_adsorbate, fcc100
from ase.calculators.emt import EMT
from ase.constraints import FixAtoms
from graphatoms.system import Cluster, Gas, SysGraph
from omegaconf import OmegaConf

from rxnetgen.config import Config, EventConfig, ExplConfig, OptConfig
from rxnetgen.config.bonds import RawBondsConfig
from rxnetgen.network._attempt import (
    AttemptSpec,
    KnownEventFingerprint,
    compute_event_fingerprint,
    derive_attempt_seed,
    generate_initial_displacement,
)
from rxnetgen.reaction import (
    Adsorption,
    Desorption,
    Reaction,
    compute_event_hash,
    simplify_rtgp_graphs,
)
from rxnetgen.runner.common import _helper
from rxnetgen.runner.common._orchestrator import ClusterPrefixState
from rxnetgen.utils import asetools

DATA = Path(__file__).parent.parent / "data"


def test_simplify_rtgp_graphs_matches_event_simplify_bit_for_bit() -> None:
    d = DATA / "for-match"
    r = SysGraph.read_npz(d / "minima" / "Pd236" / "1824a8.npz")
    p = SysGraph.read_npz(d / "minima" / "Pd236" / "515f12.npz")
    ts = SysGraph.read_npz(d / "ts" / "Pd236" / "1824a8.npz")
    rxn = Reaction(R=r, T=ts, P=p)
    rxn_s = rxn.simplify(env_radius=7.0)

    # Strip frequencies from P to simulate pre-product-vib state.
    p_no_freq = p.model_copy(update={"frequencies": None}, deep=True)
    r_sub, t_sub, g_sub, p_sub = simplify_rtgp_graphs(
        r=r, p=p_no_freq, t=ts, g=None, env_radius=7.0
    )
    assert compute_event_hash(r=r_sub, p=p_sub, t=t_sub, g=g_sub) == rxn_s.hash

    # Adsorption & Desorption parity
    da = d / "adsorption"
    ra = SysGraph.read_npz(da / "Pd58.npz")
    pa = SysGraph.read_npz(da / "Pd58CO.npz")
    ga = Gas.read_npz(da / "CO.npz")
    ads = Adsorption(R=ra, G=ga, P=pa).simplify(env_radius=7.0)
    des = Desorption(R=pa, G=ga, P=ra).simplify(env_radius=7.0)
    pa_no_freq = pa.model_copy(update={"frequencies": None}, deep=True)
    ra_s, ta_s, ga_s, pa_s = simplify_rtgp_graphs(
        r=ra, p=pa_no_freq, t=None, g=ga, env_radius=7.0
    )
    h_ads = compute_event_hash(r=ra_s, p=pa_s, t=ta_s, g=ga_s)
    assert h_ads == ads.hash == des.hash


def test_event_fingerprint_is_direction_symmetric() -> None:
    d = DATA / "for-match"
    r = SysGraph.read_npz(d / "minima" / "Pd236" / "1824a8.npz")
    p = SysGraph.read_npz(d / "minima" / "Pd236" / "515f12.npz")
    ts = SysGraph.read_npz(d / "ts" / "Pd236" / "1824a8.npz")
    fp_fwd = compute_event_fingerprint("h1", r=r, p=p, t=ts)
    fp_rev = compute_event_fingerprint("h1", r=p, p=r, t=ts)
    assert fp_fwd.dE_elec == pytest.approx(fp_rev.dE_elec)
    assert fp_fwd.Ea_elec == pytest.approx(fp_rev.Ea_elec)

    da = d / "adsorption"
    ra = SysGraph.read_npz(da / "Pd58.npz")
    pa = SysGraph.read_npz(da / "Pd58CO.npz")
    ga = Gas.read_npz(da / "CO.npz")
    fp_a = compute_event_fingerprint("h2", r=ra, p=pa, g=ga)
    fp_d = compute_event_fingerprint("h2", r=pa, p=ra, g=ga)
    assert fp_a.dE_elec == pytest.approx(fp_d.dE_elec)


def test_deterministic_seed_and_masked_displacement() -> None:
    d = DATA / "for-match" / "desorption"
    cluster = Cluster.read_npz(d / "Pd49.npz")
    s1 = derive_attempt_seed(42, "ck-1", 7)
    s2 = derive_attempt_seed(42, "ck-1", 7)
    s3 = derive_attempt_seed(42, "ck-1", 8)
    assert s1 == s2
    assert s1 != s3

    spec = AttemptSpec(cluster_key="ck-1", dir_id=7, batch_id=0, seed=s1)
    d1 = generate_initial_displacement(cluster, spec)
    d2 = generate_initial_displacement(cluster, spec)
    assert d1 is not None and d2 is not None
    np.testing.assert_array_equal(d1, d2)
    if len(cluster.idx_fix) > 0:
        np.testing.assert_array_equal(d1[cluster.idx_fix], 0.0)


def test_downhill_kick_direction_and_pre_product_vib_dedup(monkeypatch) -> None:
    """Verify normalized downhill kick and skipping product vib on known."""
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
            skip_product_vib_on_known=True,
            pre_vib_energy_tol=0.05,
        ),
        event=EventConfig(simplified_threshold=7.0),
        optimizer=OptConfig(),
    )

    # Ensure TS and P share the exact same bond perception as cfg.bonds.
    ts_ref = r.update_geometry(
        ts.positions, parse_bonds=cfg.bonds
    ).update_energetics(
        energy=float(ts.energy),
        fmax=0.0,
        frequencies=ts.frequencies,
    )
    p_ref = r.update_geometry(
        p.positions, parse_bonds=cfg.bonds
    ).update_energetics(
        energy=float(p.energy),
        fmax=0.0,
        frequencies=p.frequencies,
    )
    rxn_simp = Reaction(R=r, T=ts_ref, P=p_ref).simplify(env_radius=7.0)

    ts_atoms = ts_ref.to_ase()
    p_atoms = p_ref.to_ase()
    # Attach deterministic energies to p_atoms via SinglePointCalculator.
    from ase.calculators.singlepoint import SinglePointCalculator as SPC

    p_atoms.calc = SPC(
        p_atoms,
        energy=float(p_ref.energy),
        forces=np.zeros((len(p_atoms), 3)),
    )

    # Synthetic TS imaginary mode along x on atom 0 & y on atom 1 (unnormed).
    fake_mode = np.zeros((len(r), 3), dtype=float)
    fake_mode[0] = [3.0, 0.0, 0.0]
    fake_mode[1] = [0.0, 4.0, 0.0]
    fake_modes = np.array([fake_mode])

    vib_calls: list[str] = []
    kick_vectors: list[np.ndarray] = []

    def fake_get_calculator(_cfg):
        return EMT()

    def fake_call_dimer_extended(**kw):
        return asetools.DimerRunResult(
            trajectory=[r.to_ase(), ts_atoms],
            final_atoms=ts_atoms,
            converged=True,
            eigenmode=fake_mode,
            curvature=-1.0,
            n_steps=5,
            n_force_calls=15,
        )

    def fake_helper_vib(*, check_ts, check_minima, result, **kw):
        vib_calls.append("ts" if check_ts else "minima")
        if check_ts:
            return (
                result.update_energetics(
                    energy=float(ts_ref.energy),
                    fmax=0.0,
                    frequencies=ts_ref.frequencies,
                ),
                fake_modes,
            )
        return (
            result.update_energetics(
                energy=float(p_ref.energy),
                fmax=0.0,
                frequencies=p_ref.frequencies,
            ),
            fake_modes,
        )

    r_atoms = r.to_ase()
    r_atoms.calc = SPC(
        r_atoms,
        energy=float(r.energy),
        forces=np.zeros((len(r_atoms), 3)),
    )

    def fake_call_opt(*, atoms, **kw):
        delta = atoms.positions - ts_atoms.positions
        kick_vectors.append(delta)
        if float(np.dot(delta.ravel(), fake_mode.ravel())) >= 0.0:
            return [p_atoms], True
        return [r_atoms], True

    monkeypatch.setattr(_helper, "get_calculator", fake_get_calculator)
    monkeypatch.setattr(
        asetools, "call_dimer_extended", fake_call_dimer_extended
    )
    monkeypatch.setattr(_helper, "__helper_vibration", fake_helper_vib)
    monkeypatch.setattr(asetools, "call_optimization", fake_call_opt)

    # 1. Known event matches hash & electronic energy -> skip product vib!
    fp = compute_event_fingerprint(rxn_simp.hash, r=r, p=p_ref, t=ts_ref)
    detail_known = _helper.helper_dimer_detailed(
        config=cfg,
        graph=r,
        allow_fixed_bonds_change=True,
        known_events={rxn_simp.hash: fp},
        allow_network_read=False,
    )
    assert detail_known.is_pre_vib_old is True
    assert detail_known.matched_event_hash == rxn_simp.hash
    # Only TS vibration ran; product vibration was skipped!
    assert vib_calls == ["ts"]
    # Verify bidirectional quench kicks along +0.15 and -0.15 * mode_unit
    assert len(kick_vectors) == 2
    expected_kick = (fake_mode / np.linalg.norm(fake_mode)) * 0.15
    np.testing.assert_allclose(kick_vectors[0], expected_kick, atol=1e-12)
    np.testing.assert_allclose(kick_vectors[1], -expected_kick, atol=1e-12)

    # 2. If energy differs beyond pre_vib_energy_tol -> MUST NOT skip P vib!
    vib_calls.clear()
    bad_fp = KnownEventFingerprint(
        event_hash=rxn_simp.hash,
        dE_elec=(fp.dE_elec or 0.0) + 1.0,
        Ea_elec=fp.Ea_elec,
    )
    detail_mismatch = _helper.helper_dimer_detailed(
        config=cfg,
        graph=r,
        allow_fixed_bonds_change=True,
        known_events={rxn_simp.hash: bad_fp},
        allow_network_read=False,
    )
    assert detail_mismatch.is_pre_vib_old is False
    assert isinstance(detail_mismatch.event_or_msg, Reaction)
    assert vib_calls == ["ts", "minima"]


def test_ip_sps_signed_cone_pruning_and_audit_mode() -> None:
    """Verify Batch-Frozen Known-SP IP-SPS prunes same dir, not opposite."""
    atoms = fcc100("Pt", size=(2, 2, 1), vacuum=10.0)
    add_adsorbate(atoms, "Pt", 1.611, "hollow")
    fixed_mask = [atom.tag > 0 for atom in atoms]
    atoms.set_constraint(FixAtoms(mask=fixed_mask))
    move_mask = np.array([not f for f in fixed_mask], dtype=bool)
    calc = EMT()

    # First run an unpruned dimer to obtain a real saddle displacement & mode.
    disp = np.zeros((len(atoms), 3), dtype=float)
    disp[-1] = [0.25, 0.05, 0.02]
    base_res = asetools.call_dimer_extended(
        atoms=atoms.copy(),
        calc=calc,
        displacement=disp,
        mask=move_mask,
        max_steps=80,
        fmax=0.05,
        random_seed=7,
    )
    assert base_res.converged
    sp_dR = (base_res.final_atoms.positions - atoms.positions)[
        move_mask
    ].reshape(-1)
    sp_dR_unit = (sp_dR / np.linalg.norm(sp_dR)).reshape(1, -1)
    sp_mode_unit = None
    if base_res.eigenmode is not None:
        m = base_res.eigenmode[move_mask].reshape(-1)
        sp_mode_unit = (m / np.linalg.norm(m)).reshape(1, -1)

    known_sps = (["sp-known-1"], sp_dR_unit, sp_mode_unit)

    # Same direction with thetacutoff=20 deg -> early-pruned before convergence!
    pruned_res = asetools.call_dimer_extended(
        atoms=atoms.copy(),
        calc=calc,
        displacement=disp,
        mask=move_mask,
        max_steps=80,
        fmax=0.05,
        random_seed=7,
        known_sps=known_sps,
        thetacutoff=20.0,
        ip_sps_interval=2,
        ip_sps_min_disp=0.1,
        ip_sps_min_neg_steps=1,
    )
    assert pruned_res.early_matched_hash == "sp-known-1"
    assert pruned_res.early_angle_deg is not None
    assert pruned_res.early_angle_deg <= 20.0
    assert pruned_res.n_steps < base_res.n_steps

    # Opposite Known-SP (-sp_dR_unit) MUST NOT prune (signed cosine!)
    opp_known_sps = (["sp-opp"], -sp_dR_unit, sp_mode_unit)
    opp_res = asetools.call_dimer_extended(
        atoms=atoms.copy(),
        calc=calc,
        displacement=disp,
        mask=move_mask,
        max_steps=80,
        fmax=0.05,
        random_seed=7,
        known_sps=opp_known_sps,
        thetacutoff=20.0,
        ip_sps_interval=2,
        ip_sps_min_disp=0.1,
        ip_sps_min_neg_steps=1,
    )
    assert opp_res.early_matched_hash is None
    assert opp_res.converged

    # Audit mode (`audit_no_ip_sps=True`): logs candidate, runs to convergence
    audit_res = asetools.call_dimer_extended(
        atoms=atoms.copy(),
        calc=calc,
        displacement=disp,
        mask=move_mask,
        max_steps=80,
        fmax=0.05,
        random_seed=7,
        known_sps=known_sps,
        thetacutoff=20.0,
        ip_sps_interval=2,
        ip_sps_min_disp=0.1,
        ip_sps_min_neg_steps=1,
        audit_no_ip_sps=True,
    )
    assert audit_res.early_matched_hash is None
    assert audit_res.audit_candidate_hash == "sp-known-1"
    assert audit_res.converged


def test_ip_sps_auto_halve_and_fp_disable() -> None:
    st = ClusterPrefixState(
        cluster_key="c1",
        cluster=None,  # type: ignore[arg-type]
        for_system="s1",
        maxtry=100,
        batch_size=4,
        rng_seed=42,
        seed_strategy="gauss_seeded",
        thetacutoff=16.0,
        ip_sps_auto_halve=True,
    )
    assert st.maybe_halve_thetacutoff(new_in_batch=1) is False
    assert st.effective_thetacutoff == 16.0
    assert st.maybe_halve_thetacutoff(new_in_batch=0) is True
    assert st.effective_thetacutoff == 8.0
    assert st.maybe_halve_thetacutoff(new_in_batch=0) is True
    assert st.effective_thetacutoff == 4.0
    assert st.maybe_halve_thetacutoff(new_in_batch=0) is True
    assert st.effective_thetacutoff == 2.0
    assert st.maybe_halve_thetacutoff(new_in_batch=0) is False

    # Audit FP rate > 2% automatically disables IP-SPS
    from rxnetgen.network._recorder import OldNewRecorder4Confidence

    rec = OldNewRecorder4Confidence()
    assert rec.record_ip_sps_audit(is_false_positive=False) is False
    assert rec.record_ip_sps_audit(is_false_positive=True) is True
    assert rec.ip_sps_disabled is True
