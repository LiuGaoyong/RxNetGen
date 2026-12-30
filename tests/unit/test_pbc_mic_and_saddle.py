# ruff: noqa: D100, D101, D102, D103, D104
"""Regression tests for PBC/MIC fixes, saddle search backends, and seed bank."""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms
from ase.build import add_adsorbate, fcc100, molecule
from ase.calculators.emt import EMT
from ase.constraints import FixAtoms
from graphatoms.system import Cluster, SysGraph, System
from omegaconf import OmegaConf

from rxnetgen.config import Config, GeometryConfig
from rxnetgen.config.bonds import RawBondsConfig
from rxnetgen.network._attempt import (
    AttemptSpec,
    compute_dimer_mask,
    compute_vib_indices,
)
from rxnetgen.network._seed_bank import (
    _active_free_atoms,
    _stratify_l1_bonds,
    build_reverse_hint_displacement,
    generate_local_bank_displacement,
)
from rxnetgen.reaction import Reaction, moved_reactant_atoms
from rxnetgen.runner.common._guardrails import best_match_rmsd
from rxnetgen.runner.common._matching import _match_graph_isomorphism
from rxnetgen.utils import asetools
from rxnetgen.utils.saddle_search import (
    DerivativeGP,
    _check_ip_sps_match,
    _mic_diff,
    call_artn_saddle,
    call_lanczos_saddle,
)


def _make_periodic_slab() -> Atoms:
    slab = fcc100("Pt", size=(3, 3, 2), vacuum=10.0)
    add_adsorbate(slab, "Pt", 1.611, "hollow")
    slab.set_constraint(FixAtoms(mask=[atom.tag > 1 for atom in slab]))
    return slab


def test_pbc_mic_six_audit_fixes() -> None:
    """Verify PBC/MIC fixes across guardrails, vib, NEB, IP-SPS, ops."""
    bonds = OmegaConf.structured(RawBondsConfig())
    slab = _make_periodic_slab()
    cell = np.asarray(slab.get_cell(), dtype=float)
    sys_obj = System.from_ase(slab, parse_bonds=bonds)

    # 1) best_match_rmsd with wrapped atoms across periodic x boundary
    wrapped = slab.copy()
    wrapped.positions[0] += cell[0]
    wrapped.positions[-1] -= cell[0]
    sys_wrap = System.from_ase(wrapped, parse_bonds=bonds)
    n_at = len(slab)
    row = np.arange(n_at, dtype=int)
    slab_p = slab.copy()
    slab_p.positions[-1, 0] += 0.2
    sys_p = System.from_ase(slab_p, parse_bonds=bonds)
    rxn_dummy = Reaction(
        R=sys_obj.update_energetics(energy=0.0, fmax=0.0, frequencies=None),
        T=sys_obj.update_energetics(energy=0.5, fmax=0.0, frequencies=None),
        P=sys_p.update_energetics(energy=0.0, fmax=0.0, frequencies=None),
        check_frequency=False,
    )
    _, rmsd = best_match_rmsd(sys_wrap, rxn_dummy, row.reshape(1, -1))
    assert rmsd < 1e-8

    # 2) compute_vib_indices(vib_mode="radius") sees atoms across PBC boundary
    p_box = Atoms(
        "Cu2",
        positions=[[0.2, 5.0, 5.0], [9.8, 5.0, 5.0]],
        cell=[10.0, 10.0, 10.0],
        pbc=[True, True, True],
    )
    g_box = SysGraph.from_ase(p_box, parse_bonds=bonds)
    g_box = g_box.model_copy(
        update={"is_core": np.array([True, False], dtype=bool)}
    )
    vib_idx = compute_vib_indices(g_box, vib_mode="radius", vib_radius=1.0)
    assert vib_idx is not None
    assert set(vib_idx.tolist()) == {0, 1}

    # 3) build_neb_images with periodic wrapping stays on short MIC path
    a_init = Atoms(
        "Cu2",
        positions=[[0.3, 5.0, 5.0], [5.0, 5.0, 5.0]],
        cell=[10.0, 10.0, 10.0],
        pbc=[True, True, True],
    )
    a_init.set_constraint(FixAtoms(indices=[1]))
    a_final = a_init.copy()
    a_final.positions[0, 0] = 9.7  # 0.6 A across boundary, not 9.4 A!
    imgs = asetools.build_neb_images(
        a_init,
        EMT(),
        a_final,
        nimages=3,
        max_steps=5,
        fmax=10.0,
        method4interpolate="linear",
        initial_optimized=True,
    )
    mid_x = float(imgs[1].positions[0, 0]) % 10.0
    assert min(mid_x, 10.0 - mid_x) < 0.25

    # 4) _mic_diff and _check_ip_sps_match under periodic wrap
    init_pos = slab.positions.copy()
    cur_pos = init_pos.copy()
    cur_pos[-1, 0] += 0.5
    cur_pos_wrap = cur_pos.copy()
    cur_pos_wrap[-1] += cell[0]
    mask = np.zeros(len(slab), dtype=bool)
    mask[-1] = True
    diff_raw = _mic_diff(cur_pos, init_pos, slab)
    diff_wrap = _mic_diff(cur_pos_wrap, init_pos, slab)
    np.testing.assert_allclose(diff_wrap, diff_raw, atol=1e-10)
    sp_dir = (
        diff_raw[mask].reshape(-1) / np.linalg.norm(diff_raw[mask])
    ).reshape(1, -1)
    m_hash, m_ang = _check_ip_sps_match(
        cur_pos_wrap,
        init_pos,
        mask,
        None,
        (["ev1"], sp_dir, None),
        cos_thresh=float(np.cos(np.deg2rad(5.0))),
        ip_sps_min_disp=0.1,
        ip_sps_mode_cos_min=0.0,
        atoms=slab,
    )
    assert m_hash == "ev1"
    assert m_ang is not None and m_ang < 1e-6

    # 5) moved_reactant_atoms ignores pure lattice-vector wraps
    moved_reactant_atoms(sys_obj, sys_wrap, min_distance=0.1)
    # No atom actually moved under MIC, so fallback returns all indices;
    # moving only atom -1 by 0.5 A + cell wrap must isolate atom -1!
    shifted = wrapped.copy()
    shifted.positions[-1, 0] += 0.5
    sys_shift = System.from_ase(shifted, parse_bonds=bonds)
    moved_one = moved_reactant_atoms(sys_obj, sys_shift, min_distance=0.2)
    assert len(slab) - 1 in moved_one

    # 6) periodic _match_graph_isomorphism with ITLEE tolerance > 0
    cfg_match = Config(
        atoms=None,
        bonds=bonds,
        system=None,
        calculator=None,
        geometry=GeometryConfig(tolerance=0.05),
    )
    matched = _match_graph_isomorphism(
        cfg_match, sys_wrap, sys_obj, tolerance=0.05
    )
    assert matched is not None
    assert matched.shape[0] >= 1


def test_derivative_gp_analytical_hessian_and_min_eigenpair() -> None:
    """Verify analytical DerivativeGP.hessian matches FD < 1e-6."""
    rng = np.random.default_rng(7)
    d = 9
    gp = DerivativeGP(length_scale=1.2, noise=1e-5)
    xs = rng.normal(scale=0.4, size=(5, d))
    for x in xs:
        # Smooth harmonic + quartic test potential
        e = float(0.5 * np.sum(x**2) + 0.1 * np.sum(x**4))
        f = -(x + 0.4 * (x**3))
        gp.add(x, e, f)
    gp.fit()

    x0 = rng.normal(scale=0.2, size=d)
    h_ana = gp.hessian(x0)
    np.testing.assert_allclose(h_ana, h_ana.T, atol=1e-12)

    eps = 1e-5
    h_fd = np.zeros((d, d), dtype=float)
    for j in range(d):
        dx = np.zeros(d, dtype=float)
        dx[j] = eps
        _, fp, _ = gp.predict(x0 + dx)
        _, fm, _ = gp.predict(x0 - dx)
        # H_{:, j} = d(grad E)/dx_j = -dF/dx_j
        h_fd[:, j] = -(fp - fm) / (2.0 * eps)
    np.testing.assert_allclose(h_ana, h_fd, atol=1e-6, rtol=1e-5)

    # With 1 fixed atom (natoms=4, free_idx=[0,1,2]), no translation projection:
    curv, mode_full = gp.min_eigenpair(
        x0, natoms=4, free_idx=np.array([0, 1, 2], dtype=int)
    )
    vec = mode_full[:3].reshape(-1)
    evals, evecs = np.linalg.eigh(h_ana)
    assert curv == pytest.approx(float(evals[0]), rel=1e-10, abs=1e-10)
    assert abs(float(np.dot(vec, evecs[:, 0]))) == pytest.approx(1.0, abs=1e-10)


def test_artn_respects_thetacutoff_zero_and_lanczos_rfo_converges() -> None:
    """Verify ARTn disables IP-SPS when thetacutoff<=0 and RFO works."""
    slab = fcc100("Pt", size=(2, 2, 1), vacuum=10.0)
    add_adsorbate(slab, "Pt", 1.611, "hollow")
    slab.set_constraint(FixAtoms(mask=[atom.tag > 0 for atom in slab]))
    calc = EMT()
    disp = np.zeros((len(slab), 3), dtype=float)
    disp[-1] = [0.35, 0.0, 0.05]

    # 1) RFO translator converges to the negative-curvature bridge saddle
    rfo_res = call_lanczos_saddle(
        atoms=slab.copy(),
        calc=calc,
        displacement=disp,
        max_steps=120,
        fmax=0.05,
        lanczos_translator="rfo",
    )
    assert rfo_res.converged is True
    assert rfo_res.curvature < -0.1

    # 2) ARTn with thetacutoff <= 0 must NOT trigger IP-SPS early stop even with
    # a matching known_sps entry, and random_seed gives deterministic results.
    mask = np.array([atom.tag == 0 for atom in slab], dtype=bool)
    sp_dir = (disp[mask].reshape(-1) / np.linalg.norm(disp[mask])).reshape(
        1, -1
    )
    artn1 = call_artn_saddle(
        atoms=slab.copy(),
        calc=EMT(),
        displacement=disp,
        max_steps=30,
        fmax=0.05,
        known_sps=(["fake-sp"], sp_dir, None),
        thetacutoff=-1.0,
        random_seed=99,
    )
    artn2 = call_artn_saddle(
        atoms=slab.copy(),
        calc=EMT(),
        displacement=disp,
        max_steps=30,
        fmax=0.05,
        known_sps=(["fake-sp"], sp_dir, None),
        thetacutoff=-1.0,
        random_seed=99,
    )
    assert artn1.early_matched_hash is None
    np.testing.assert_allclose(
        artn1.final_atoms.positions, artn2.final_atoms.positions, atol=1e-10
    )


def test_local_bank_adsorbate_first_stratified_bonds_and_hint_vector() -> None:
    """Verify adsorbate ordering, stratified L1 bonds, Williams hint."""
    bonds = OmegaConf.structured(RawBondsConfig())
    slab = fcc100("Pt", size=(2, 2, 2), vacuum=10.0)
    add_adsorbate(slab, molecule("CO"), 1.85, "ontop")
    # Tag bottom layer fixed, CO atoms as adsorbates
    slab.set_constraint(FixAtoms(mask=[a.tag == 2 for a in slab]))
    slab.info["is_adsorbate"] = np.array(
        [a.symbol in ("C", "O") for a in slab], dtype=bool
    )

    sys_obj = System.from_ase(slab, parse_bonds=bonds)
    cluster = Cluster.from_select(
        sys_obj,
        np.array([len(slab) - 2, len(slab) - 1], dtype=int),
        env_threshold=6.0,
        max_moved_threshold=4.0,
        method="distance",
    )
    mask = compute_dimer_mask(cluster)
    ordered = _active_free_atoms(cluster, mask)
    ads_indices = set(
        np.flatnonzero(np.asarray(cluster.is_adsorbate, dtype=bool)).tolist()
    )
    assert len(ads_indices) == 2
    # All free adsorbate atoms appear strictly before substrate atoms.
    assert set(ordered[: len(ads_indices)].tolist()) == ads_indices

    # Stratified bonds include ads-ads first before purely sub-sub bonds.
    fake_bonds = [
        (1.15, int(ordered[0]), int(ordered[1]), np.array([0.0, 0.0, 1.0])),
        (2.75, 0, 1, np.array([1.0, 0.0, 0.0])),
        (2.76, 1, 2, np.array([0.0, 1.0, 0.0])),
    ]
    strat = _stratify_l1_bonds(cluster, fake_bonds, max_bonds=2)
    assert strat[0][1] in ads_indices and strat[0][2] in ads_indices

    # Reverse hint vector is scheduled strictly at dir_id == 0.
    p_shift = cluster.positions.copy()
    p_shift[int(ordered[0]), 0] += 0.8
    hint = build_reverse_hint_displacement(
        cluster,
        p_shift,
        disp_std=0.12,
    )
    spec0 = AttemptSpec(
        cluster_key=cluster.hash,
        dir_id=0,
        batch_id=0,
        seed=1,
        strategy="local_bank",
    )
    d0 = generate_local_bank_displacement(
        cluster, spec0, disp_std=0.12, hint_vector=hint
    )
    np.testing.assert_allclose(d0, hint, atol=1e-12)


def test_bidirectional_quench_reactant_matching_and_failure_reasons(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify reactant-matching allows rotations while flagging hops/errors."""
    from ase.calculators.singlepoint import SinglePointCalculator

    from rxnetgen.runner.common import _dimer_search as ds
    from rxnetgen.runner.common._errors import (
        HelperException,
        OptimizationFailed,
    )

    bonds = OmegaConf.structured(RawBondsConfig())

    # 1) Polyatomic adsorbate methyl rotation: identical bonds, H moves >0.35 A
    slab = fcc100("Pt", size=(3, 3, 2), vacuum=10.0)
    n_sub = len(slab)
    add_adsorbate(slab, molecule("CH3OH"), 2.1, "ontop")
    is_ads = np.zeros(len(slab), dtype=bool)
    is_ads[n_sub:] = True
    slab.info["is_adsorbate"] = is_ads
    slab.set_constraint(FixAtoms(indices=list(range(n_sub))))
    sys_r = System.from_ase(
        slab, parse_bonds=bonds, is_adsorbate=is_ads
    ).update_energetics(energy=-10.0, fmax=0.01, frequencies=None)

    # Rotate the three methyl H atoms around the C-O axis by 60 degrees (~1.0 A)
    rot_atoms = slab.copy()
    c_idx = next(i for i in range(n_sub, len(slab)) if slab[i].symbol == "C")
    o_idx = next(i for i in range(n_sub, len(slab)) if slab[i].symbol == "O")
    axis = rot_atoms.positions[c_idx] - rot_atoms.positions[o_idx]
    axis = axis / np.linalg.norm(axis)
    theta = np.deg2rad(60.0)
    c_pos = rot_atoms.positions[c_idx]
    for i in range(n_sub, len(slab)):
        if rot_atoms[i].symbol != "H":
            continue
        vec = rot_atoms.positions[i] - c_pos
        if np.linalg.norm(vec) < 1.35:
            # Rodrigues rotation of methyl H around C-O axis
            v_rot = (
                vec * np.cos(theta)
                + np.cross(axis, vec) * np.sin(theta)
                + axis * float(np.dot(axis, vec)) * (1.0 - np.cos(theta))
            )
            rot_atoms.positions[i] = c_pos + v_rot
    rot_atoms.calc = SinglePointCalculator(rot_atoms, energy=-10.01)
    cand_rot = sys_r.update_geometry(
        rot_atoms.positions, parse_bonds=bonds, deep=True
    )
    h_shift = float(
        np.max(np.linalg.norm(cand_rot.positions - sys_r.positions, axis=1))
    )
    assert h_shift > 0.8
    assert ds._endpoint_matches_reactant(sys_r, cand_rot, rot_atoms)

    # Energy mismatch beyond tolerance still fails even with identical bonds
    rot_hi = rot_atoms.copy()
    rot_hi.calc = SinglePointCalculator(rot_hi, energy=-9.5)
    assert not ds._endpoint_matches_reactant(sys_r, cand_rot, rot_hi)

    # 2) Physisorbed/molecular translation by one lattice spacing is a hop
    hop_mol = slab.copy()
    a_step = float(slab.cell[0, 0]) / 3.0
    hop_mol.positions[n_sub:, 0] += a_step
    hop_mol.calc = SinglePointCalculator(hop_mol, energy=-10.0)
    cand_mol_hop = sys_r.update_geometry(
        hop_mol.positions, parse_bonds=bonds, deep=True
    )
    assert not ds._endpoint_matches_reactant(sys_r, cand_mol_hop, hop_mol)

    # 3) Symmetry-equivalent single-adatom self-diffusion hop remains P != R
    ad_slab = _make_periodic_slab()
    ad_r = System.from_ase(ad_slab, parse_bonds=bonds).update_energetics(
        energy=-5.0, fmax=0.01, frequencies=None
    )
    ad_hop = ad_slab.copy()
    ad_hop.positions[-1, 0] += float(ad_slab.cell[0, 0]) / 3.0
    ad_hop.calc = SinglePointCalculator(ad_hop, energy=-5.0)
    cand_ad_hop = ad_r.update_geometry(
        ad_hop.positions, parse_bonds=bonds, deep=True
    )
    assert cand_ad_hop.hash == ad_r.hash
    assert not ds._endpoint_matches_reactant(ad_r, cand_ad_hop, ad_hop)

    # 4) Failure reason reporting distinguishes same_basin/disconnected/opt
    cfg = Config(atoms=None, bonds=bonds, system=None, calculator=None)
    dummy_mode = np.zeros_like(sys_r.positions)
    dummy_calc = EMT()
    for reason, exc_cls, substr in [
        ("same_basin", HelperException, "both sides"),
        ("disconnected", HelperException, "did not reconnect"),
        ("not_converged", OptimizationFailed, "not coveraged"),
    ]:
        monkeypatch.setattr(
            ds,
            "_quench_downhill_product",
            lambda *_a, _r=reason, **_kw: (None, None, [], 2, _r),
        )
        with pytest.raises(exc_cls, match=substr):
            ds._quench_and_validate_product(
                cfg,
                sys_r,
                slab.copy(),
                dummy_mode,
                dummy_calc,
                allow_fixed_bonds_change=False,
                allow_desorption="all",
                allow_metal_element_in_gas=False,
                gas_lookup=None,
                allow_network_read=False,
                deep_copy=True,
                record_trajectory=False,
                run_gas_vib=False,
                graph_label="test",
                extra_kwargs={},
            )


def test_periodic_full_system_match_respects_itlee_domain() -> None:
    """Periodic full-cell matching skips ITLEE cleanly without raising."""
    from rxnetgen.runner.common._matching import (
        _supports_itlee_equiv,
        pattern_can_match_system,
        system_match_signature,
    )

    bonds = OmegaConf.structured(RawBondsConfig())
    slab_a = _make_periodic_slab()
    sys_a = System.from_ase(slab_a, parse_bonds=bonds)

    # Distinct bond graph (move adatom far from surface so bonds break)
    slab_b = slab_a.copy()
    slab_b.positions[-1, 2] += 3.5
    sys_b = System.from_ase(slab_b, parse_bonds=bonds)
    assert sys_a.hash != sys_b.hash

    # Explicit domain predicate: periodic Systems disallow ITLEE; finite
    # Clusters allow ITLEE.
    assert _supports_itlee_equiv(sys_a, sys_b) is False
    c_a = Cluster.from_select(
        sys_a,
        [len(slab_a) - 1],
        env_threshold=4.0,
        max_moved_threshold=3.0,
        method="distance",
    )
    assert _supports_itlee_equiv(c_a, c_a) is True

    # O(1) periodic full-graph prefilter rejects mismatched periodic pair even
    # when tolerance > 0, and _match_graph_isomorphism returns None cleanly.
    sig_a = system_match_signature(sys_a)
    assert (
        pattern_can_match_system(
            sig_a, sys_b, tolerance=0.20, reuse_mode="graph"
        )
        is False
    )
    cfg = Config(
        atoms=None,
        bonds=bonds,
        system=None,
        calculator=None,
        geometry=GeometryConfig(tolerance=0.20),
    )
    assert _match_graph_isomorphism(cfg, sys_a, sys_b, tolerance=0.20) is None
    # Identical periodic graphs still match via VF2 + MIC-unwrap + Kabsch RMSD.
    matched = _match_graph_isomorphism(cfg, sys_a, sys_a, tolerance=0.20)
    assert matched is not None and matched.shape[0] >= 1


def test_simplified_threshold_preflight_two_sided_cell_validation(
    tmp_path,
) -> None:
    """Preflight rejects infeasible cells, too-small, and too-large cutoffs."""
    from ase.io import write as ase_write

    from rxnetgen.config import (
        AseReadAtomsConfig,
        EMTCalcConfig,
        EventConfig,
        validate_simplified_threshold_for_structures,
    )
    from rxnetgen.runner import OTFKMC

    slab_4x4 = fcc100("Pt", size=(4, 4, 2), vacuum=10.0)
    # Pt fcc100 4x4: h_min ~= 11.09 A (h_min/2 ~= 5.54 A), r_1hop ~= 2.77 A.
    slab_path = tmp_path / "slab4x4.traj"
    ase_write(str(slab_path), slab_4x4)

    def _cfg(
        *,
        path: str,
        thresh: float,
        reuse_mode: str = "subgraph",
    ) -> Config:
        return OmegaConf.structured(  # type: ignore[return-value]
            Config(
                atoms=AseReadAtomsConfig(filename=path),
                bonds=RawBondsConfig(),
                system={"_target_": "ase.io.read", "filename": path},
                calculator=EMTCalcConfig(),
                outputs=str(tmp_path / f"out_{reuse_mode}_{thresh}"),
                max_steps=0,
                run_type="otfkmc",
                parallel="serial",
                restart=False,
                logfile="-",
                event=EventConfig(
                    reuse_mode=reuse_mode,
                    simplified_threshold=thresh,
                    check_frequency=False,
                    prefactor_mode="fixed",
                ),
            )
        )

    # 1) Cutoff >= h_min / 2 -> ValueError with suggested threshold
    with pytest.raises(ValueError, match=r"too large.*Recommended"):
        OTFKMC(config=_cfg(path=str(slab_path), thresh=6.5))

    # 2) Cutoff < r_1hop -> ValueError mentioning 1-hop shell & recommendation
    with pytest.raises(ValueError, match=r"too small.*Recommended"):
        OTFKMC(config=_cfg(path=str(slab_path), thresh=1.5))

    # 3) Cell too small (2x2 fcc100 Pt: h_min/2 ~= 2.77 <= r_1hop ~= 2.77)
    slab_2x2 = fcc100("Pt", size=(2, 2, 2), vacuum=10.0)
    slab_2x2_path = tmp_path / "slab2x2.traj"
    ase_write(str(slab_2x2_path), slab_2x2)
    with pytest.raises(ValueError, match=r"Periodic simulation cell.*enlarge"):
        OTFKMC(config=_cfg(path=str(slab_2x2_path), thresh=3.0))

    # 4) Valid cutoff inside [r_1hop, h_min / 2) succeeds
    validate_simplified_threshold_for_structures(
        _cfg(path=str(slab_path), thresh=4.0), [slab_4x4]
    )

    # 5) reuse_mode='graph' bypasses check even on 2x2 slab with thresh=7.0
    validate_simplified_threshold_for_structures(
        _cfg(path=str(slab_2x2_path), thresh=7.0, reuse_mode="graph"),
        [slab_2x2],
    )

    # 6) Non-periodic cluster ignores upper cell bound but still enforces r_1hop
    from ase.cluster import Octahedron

    np_cluster = Octahedron("Pd", 3)
    validate_simplified_threshold_for_structures(
        _cfg(path=str(slab_path), thresh=7.0), [np_cluster]
    )
    with pytest.raises(ValueError, match=r"too small"):
        validate_simplified_threshold_for_structures(
            _cfg(path=str(slab_path), thresh=1.5), [np_cluster]
        )


def test_restart_matches_legacy_smiles_gas_sticking_keys(tmp_path) -> None:
    """Restart accepts legacy SMILES gas_sticking aliases without duplicates."""
    import json

    from ase.io import write as ase_write

    from rxnetgen.config import (
        AseReadAtomsConfig,
        EMTCalcConfig,
        EventConfig,
    )
    from rxnetgen.network._metadata import _MetaDataBasic
    from rxnetgen.runner import OTFKMC

    meta_basic = _MetaDataBasic(gas_sticking={"[C-]#[O+]": 0.8, "O=O": 1.0})
    meta_basic.check_consistency(
        EventConfig(gas_sticking={"CO": 0.8, "O2": 1.0})
    )
    with pytest.raises(AssertionError, match=r"gas_sticking\.\[C-\]#\[O\+\]"):
        meta_basic.check_consistency(
            EventConfig(gas_sticking={"CO": 0.5, "O2": 1.0})
        )
    with pytest.raises(AssertionError, match=r"gas_sticking\.O=O"):
        meta_basic.check_consistency(EventConfig(gas_sticking={"CO": 0.8}))

    slab = fcc100("Pt", size=(4, 4, 2), vacuum=10.0)
    slab_path = tmp_path / "slab_restart.traj"
    ase_write(str(slab_path), slab)
    out_dir = tmp_path / "otfkmc_restart"

    def _cfg(*, restart: bool, sticking: dict[str, float]) -> Config:
        return OmegaConf.structured(  # type: ignore[return-value]
            Config(
                atoms=AseReadAtomsConfig(filename=str(slab_path)),
                bonds=RawBondsConfig(),
                system={"_target_": "ase.io.read", "filename": str(slab_path)},
                calculator=EMTCalcConfig(),
                outputs=str(out_dir),
                max_steps=0,
                run_type="otfkmc",
                parallel="serial",
                restart=restart,
                logfile="-",
                initial_gas_pressure={"CO": 100.0, "O2": 200.0},
                event=EventConfig(
                    reuse_mode="subgraph",
                    simplified_threshold=4.0,
                    check_frequency=False,
                    prefactor_mode="fixed",
                    gas_sticking=sticking,
                ),
            )
        )

    with OTFKMC(
        config=_cfg(restart=False, sticking={"[C-]#[O+]": 1.0, "O=O": 1.0})
    ):
        pass

    meta_path = out_dir / "event" / "metadata-basic.json"
    saved = json.loads(meta_path.read_text(encoding="utf-8"))
    saved["gas_sticking"] = {"[C-]#[O+]": 1.0, "O=O": 1.0}
    meta_path.write_text(json.dumps(saved, indent=2), encoding="utf-8")

    with OTFKMC(
        config=_cfg(restart=True, sticking={"CO": 1.0, "O2": 1.0})
    ) as runner:
        assert set(runner.network.metadata.basic.gas_sticking.keys()) == {
            "CO",
            "O2",
        }
        assert len(runner.gas_number_dct) == 2
        assert len(runner.config.event.gas_sticking) == 2
