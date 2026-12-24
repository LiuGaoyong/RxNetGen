# ruff: noqa: D100, D101, D102, D103, D104
"""Tests for detailed balance, symmetry, tunneling, and TS guards."""

from __future__ import annotations

import math
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from ase.build import add_adsorbate, fcc111, molecule
from ase.calculators.emt import EMT
from ase.calculators.singlepoint import SinglePointCalculator as SPC
from ase.units import kB
from graphatoms.system import Cluster, Gas, SysGraph, System
from omegaconf import OmegaConf

from rxnetgen.config import Config, EventConfig, ExplConfig, OptConfig
from rxnetgen.config.bonds import RawBondsConfig
from rxnetgen.network import ReactionNetwork
from rxnetgen.reaction import (
    ActivatedAdsorption,
    Adsorption,
    Desorption,
    Reaction,
    ReactionER,
    compute_tunneling_kappa,
    count_distinct_reaction_pathways,
    partition_reaction_pathway_cosets,
    reaction_automorphism_order,
)
from rxnetgen.reaction._graph_ops import _select_match_row
from rxnetgen.reaction.xxsorption import (
    STANDARD_PRESSURE_PA,
    _gas_ideal_free_energy,
)
from rxnetgen.runner.common import _helper
from rxnetgen.utils import asetools

DATA = Path(__file__).parent.parent / "data"


def _make_adsorption_pair(
    *,
    with_freqs: bool = True,
    sticking: float = 0.75,
) -> tuple[Adsorption, Desorption]:
    d = DATA / "for-match" / "desorption"
    slab_raw = Cluster.read_npz(d / "Pd49.npz")
    co_ase = molecule("CO")
    co_ase.center(vacuum=6.0)
    co_gas = Gas.from_ase(
        co_ase,
        parse_bonds=OmegaConf.structured(RawBondsConfig()),
        sticking=sticking,
    ).update_energetics(
        energy=-14.8,
        fmax=0.0,
        frequencies=np.array([2140.0]) if with_freqs else None,
        deep=True,
    )
    slab_r = SysGraph.from_ase(
        slab_raw.to_ase(exclude_energetics=True, exclude_bond_attributes=True),
        parse_bonds=OmegaConf.structured(RawBondsConfig()),
    ).update_energetics(
        energy=-100.0,
        fmax=0.0,
        frequencies=(np.linspace(60.0, 260.0, 12) if with_freqs else None),
        deep=True,
    )
    # Attach CO onto top-most Pd atom
    a_p = slab_r.to_ase(exclude_energetics=True, exclude_bond_attributes=True)
    a_p.info.clear()
    a_p.arrays.pop("is_adsorbate", None)
    a_p.arrays.pop("is_core", None)
    a_p.arrays.pop("is_fix", None)
    a_p.arrays.pop("is_outer", None)
    top_idx = int(np.argmax(a_p.positions[:, 2]))
    top_pos = a_p.positions[top_idx]
    c_atom = co_ase.copy()
    c_atom.positions = (
        c_atom.positions
        - c_atom.positions.mean(axis=0)
        + (top_pos + np.array([0.0, 0.0, 2.40]))
    )
    a_p.extend(c_atom)
    slab_p = SysGraph.from_ase(
        a_p,
        parse_bonds=OmegaConf.structured(RawBondsConfig()),
    ).update_energetics(
        energy=-116.1,
        fmax=0.0,
        frequencies=(
            np.concatenate(
                [
                    np.linspace(55.0, 260.0, 12),
                    [200.0, 220.0, 420.0, 450.0, 480.0, 2050.0],
                ]
            )
            if with_freqs
            else None
        ),
        deep=True,
    )
    ads = Adsorption(
        R=slab_r,
        G=co_gas,
        P=slab_p,
        check_frequency=with_freqs,
    )
    des = ads.reversed
    assert isinstance(des, Desorption)
    return ads, des


@pytest.mark.parametrize("prefactor_mode", ["harmonic_tst", "fixed"])
@pytest.mark.parametrize("temperature", [300.0, 500.0, 800.0])
@pytest.mark.parametrize("pressure", [100.0, 101325.0, 5.0e5])
def test_adsorption_desorption_exact_detailed_balance(
    prefactor_mode: str,
    temperature: float,
    pressure: float,
) -> None:
    """Verify k_ads(T, P) / k_des(T) == K_eq(T, P) across T, P, S, and modes."""
    with_freqs = prefactor_mode == "harmonic_tst"
    ads, des = _make_adsorption_pair(with_freqs=with_freqs, sticking=0.4)

    k_ads_per_pa = ads.get_rate(
        temperature,
        prefactor_mode=prefactor_mode,
    )
    k_des = des.get_rate(
        temperature,
        prefactor_mode=prefactor_mode,
    )
    # Desorption rate must be strictly invariant to reference pressure P0.
    k_des_alt_p0 = des.get_rate(
        temperature,
        pressure=1.0e5,
        prefactor_mode=prefactor_mode,
    )
    assert k_des == pytest.approx(k_des_alt_p0, rel=1e-12)

    # Thermodynamic equilibrium constant K_eq(T, P) = exp(-dG_ads(T, P) / kBT)
    dg_ads_p = ads.get_dE(
        temperature,
        pressure=pressure,
        prefactor_mode=prefactor_mode,
    )
    k_eq_p = math.exp(-dg_ads_p / (float(kB) * temperature))
    assert (k_ads_per_pa * pressure) / k_des == pytest.approx(k_eq_p, rel=1e-11)

    # Ideal-gas entropy is retained even in fixed mode (dG_ads >> dE_elec)
    if prefactor_mode == "fixed":
        g_gas = _gas_ideal_free_energy(
            ads.G,  # type: ignore[arg-type]
            temperature=temperature,
            pressure=STANDARD_PRESSURE_PA,
            include_vibrations=False,
        )
        assert g_gas < float(ads.G.energy) - 0.3  # type: ignore[arg-type]


def test_activated_adsorption_and_reaction_er_detailed_balance() -> None:
    """Verify ActivatedAdsorption <-> ReactionER balance & tunneling."""
    ads, _ = _make_adsorption_pair(with_freqs=True, sticking=1.0)
    assert ads.G is not None
    ts_graph = ads.P.update_energetics(
        energy=-114.2,
        fmax=0.0,
        frequencies=np.concatenate(
            [
                [-450.0],
                np.linspace(55.0, 260.0, 12),
                [250.0, 400.0, 420.0, 460.0, 2100.0],
            ]
        ),
        deep=True,
    )
    act_ads = ActivatedAdsorption(
        R=ads.R,
        G=ads.G,
        T=ts_graph,
        P=ads.P,
        check_frequency=True,
    )
    er_des = act_ads.reversed
    assert isinstance(er_des, ReactionER)
    assert er_des.is_gas_uptake is False
    er_up = er_des.reversed
    assert isinstance(er_up, ReactionER)
    assert er_up.is_gas_uptake is True

    temp = 450.0
    pressure = 2.0e4
    for tmode in ("none", "wigner", "eckart"):
        k_fwd = act_ads.get_rate(temp, tunneling_mode=tmode) * pressure
        k_rev = er_des.get_rate(temp, tunneling_mode=tmode)
        k_up = er_up.get_rate(temp, tunneling_mode=tmode) * pressure
        assert k_up == pytest.approx(k_fwd, rel=1e-12)
        dg_p = act_ads.get_dE(temp, pressure=pressure)
        k_eq = math.exp(-dg_p / (float(kB) * temp))
        assert k_fwd / k_rev == pytest.approx(k_eq, rel=1e-10)


def test_tunneling_kappa_microscopic_reversibility_and_order() -> None:
    """Verify kappa_fwd == kappa_rev identically for Wigner, Bell, Eckart."""
    temp = 200.0
    nu = 1200.0
    ea_f, ea_r = 0.65, 1.15

    assert compute_tunneling_kappa(nu, temp, mode="none") == 1.0
    for mode in ("wigner", "bell", "eckart"):
        kf = compute_tunneling_kappa(
            nu, temp, mode=mode, ea_fwd_ev=ea_f, ea_rev_ev=ea_r
        )
        kr = compute_tunneling_kappa(
            nu, temp, mode=mode, ea_fwd_ev=ea_r, ea_rev_ev=ea_f
        )
        assert kf > 1.0
        assert kf == pytest.approx(kr, rel=1e-12)

    # Full Reaction forward/reverse rate ratio preserves exact K_eq under Eckart
    d = DATA / "for-match"
    r = SysGraph.read_npz(d / "minima" / "Pd236" / "1824a8.npz")
    p = SysGraph.read_npz(d / "minima" / "Pd236" / "515f12.npz")
    t = SysGraph.read_npz(d / "ts" / "Pd236" / "1824a8.npz")
    rxn = Reaction(R=r, T=t, P=p)
    kf = rxn.get_rate(300.0, tunneling_mode="eckart")
    kr = rxn.reversed.get_rate(300.0, tunneling_mode="eckart")
    dg = rxn.get_dE(300.0)
    assert kf / kr == pytest.approx(
        math.exp(-dg / (float(kB) * 300.0)), rel=1e-10
    )


def test_fcc111_top_bridge_pathway_symmetry_and_isotropic_sampling() -> None:
    """Verify fcc(111) top<->bridge 6x/2x pathways & isotropy."""
    bonds = OmegaConf.structured(RawBondsConfig())
    slab_top = fcc111("Cu", size=(3, 3, 2), vacuum=10.0)
    add_adsorbate(slab_top, "H", 1.55, "ontop")
    sys_top = System.from_ase(slab_top, parse_bonds=bonds)

    # Find top Cu atom and one of its 6 surface NN Cu atoms to form a bridge H.
    h_idx = len(slab_top) - 1
    g_top = sys_top.get_igraph()
    top_cu = g_top.neighbors(h_idx)[0]
    surf_nns = [
        j
        for j in g_top.neighbors(top_cu)
        if j != h_idx
        and slab_top.positions[j, 2] > slab_top.positions[top_cu, 2] - 0.5
    ]
    assert len(surf_nns) == 6
    nb_cu = surf_nns[0]

    slab_br = slab_top.copy()
    mid = 0.5 * (slab_top.positions[top_cu] + slab_top.positions[nb_cu])
    slab_br.positions[h_idx] = mid + np.array([0.0, 0.0, 1.30])
    sys_br = System.from_ase(slab_br, parse_bonds=bonds)

    slab_ts = slab_top.copy()
    slab_ts.positions[h_idx] = 0.5 * (
        slab_top.positions[h_idx] + slab_br.positions[h_idx]
    )
    sys_ts = System.from_ase(slab_ts, parse_bonds=bonds)

    # Local top->bridge pattern on top_cu + 6 surface NNs + H
    rxn_full = Reaction(
        R=sys_top.update_energetics(energy=0.0, fmax=0.0, frequencies=None),
        T=sys_ts.update_energetics(energy=0.3, fmax=0.0, frequencies=None),
        P=sys_br.update_energetics(energy=-0.2, fmax=0.0, frequencies=None),
        check_frequency=False,
    )
    rxn_simp = rxn_full.simplify(env_radius=3.5)

    mm_fwd = sys_top.get_match_mode(rxn_simp.R)
    mm_rev = sys_br.get_match_mode(rxn_simp.P)
    assert mm_fwd is not None and mm_rev is not None

    n_fwd = count_distinct_reaction_pathways(
        mm_fwd, r=rxn_simp.R, p=rxn_simp.P, t=rxn_simp.T
    )
    n_rev = count_distinct_reaction_pathways(
        mm_rev, r=rxn_simp.P, p=rxn_simp.R, t=rxn_simp.T
    )
    assert n_fwd == 6
    assert n_rev == 2

    aut_fwd = reaction_automorphism_order(rxn_simp.R, rxn_simp.P, rxn_simp.T)
    assert aut_fwd >= 1
    cosets = partition_reaction_pathway_cosets(
        mm_fwd, r=rxn_simp.R, p=rxn_simp.P, t=rxn_simp.T
    )
    assert len(cosets) == 6

    # Random sampling over cosets must visit all 6 bridge directions uniformly.
    np.random.seed(12345)
    hits: Counter[int] = Counter()
    # Identify which coset index each selected row belongs to.
    row_to_coset: dict[tuple[int, ...], int] = {}
    rows_2d = mm_fwd.reshape(1, -1) if mm_fwd.ndim == 1 else mm_fwd
    for c_id, comp in enumerate(cosets):
        for r_i in comp:
            row_to_coset[tuple(int(x) for x in rows_2d[r_i])] = c_id
    for _ in range(600):
        chosen = _select_match_row(
            rxn_simp.R,
            sys_top,
            rows_2d,
            select_mode="random",
            p_graph=rxn_simp.P,
            t_graph=rxn_simp.T,
        )
        hits[row_to_coset[tuple(int(x) for x in chosen)]] += 1
    assert len(hits) == 6
    for c_id in range(6):
        assert 65 <= hits[c_id] <= 135


def test_bidirectional_quench_rejects_phantom_and_negative_barrier(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject disconnected saddles or E(TS) < max(E(R), E(P))."""
    d = DATA / "for-match"
    r = SysGraph.read_npz(d / "minima" / "Pd236" / "1824a8.npz")
    p = SysGraph.read_npz(d / "minima" / "Pd236" / "515f12.npz")
    ts = SysGraph.read_npz(d / "ts" / "Pd236" / "1824a8.npz")

    cfg = Config(
        atoms=None,
        bonds=OmegaConf.structured(RawBondsConfig()),
        system=None,
        calculator=None,
        exploration=ExplConfig(downhill_kick_step=0.15),
        event=EventConfig(check_frequency=False, prefactor_mode="fixed"),
        optimizer=OptConfig(),
    )
    ts_atoms = ts.to_ase()
    ts_atoms.calc = SPC(
        ts_atoms, energy=float(ts.energy), forces=np.zeros((len(ts_atoms), 3))
    )
    p_atoms = p.to_ase()
    p_atoms.calc = SPC(
        p_atoms, energy=float(p.energy), forces=np.zeros((len(p_atoms), 3))
    )
    r_atoms = r.to_ase()
    r_atoms.calc = SPC(
        r_atoms, energy=float(r.energy), forces=np.zeros((len(r_atoms), 3))
    )
    fake_mode = np.zeros((len(r), 3), dtype=float)
    fake_mode[0] = [1.0, 0.0, 0.0]

    monkeypatch.setattr(_helper, "get_calculator", lambda _c: EMT())
    monkeypatch.setattr(
        asetools,
        "call_dimer_extended",
        lambda **kw: asetools.DimerRunResult(
            trajectory=[r_atoms, ts_atoms],
            final_atoms=ts_atoms,
            converged=True,
            eigenmode=fake_mode,
            curvature=-1.0,
            n_steps=4,
            n_force_calls=10,
        ),
    )

    # 1) Phantom saddle: BOTH +mode and -mode quench to P (neither returns to R)
    monkeypatch.setattr(
        asetools,
        "call_optimization",
        lambda **kw: ([p_atoms], True),
    )
    det_phantom = _helper.helper_dimer_detailed(
        config=cfg,
        graph=r,
        allow_fixed_bonds_change=True,
        allow_network_read=False,
    )
    assert not isinstance(det_phantom.event_or_msg, Reaction)

    # 2) Negative-barrier saddle: E(TS) < max(E(R), E(P)) - 0.02 eV -> rejected!
    ts_low = ts_atoms.copy()
    ts_low.calc = SPC(
        ts_low,
        energy=min(float(r.energy), float(p.energy)) - 0.5,
        forces=np.zeros((len(ts_low), 3)),
    )
    monkeypatch.setattr(
        asetools,
        "call_dimer_extended",
        lambda **kw: asetools.DimerRunResult(
            trajectory=[r_atoms, ts_low],
            final_atoms=ts_low,
            converged=True,
            eigenmode=fake_mode,
            curvature=-1.0,
            n_steps=4,
            n_force_calls=10,
        ),
    )
    monkeypatch.setattr(
        asetools,
        "call_optimization",
        lambda *, atoms, **kw: (
            (
                [p_atoms]
                if float(
                    np.dot(
                        (atoms.positions - ts_low.positions).ravel(),
                        fake_mode.ravel(),
                    )
                )
                >= 0.0
                else [r_atoms]
            ),
            True,
        ),
    )
    det_neg = _helper.helper_dimer_detailed(
        config=cfg,
        graph=r,
        allow_fixed_bonds_change=True,
        allow_network_read=False,
    )
    assert isinstance(det_neg.event_or_msg, str)
    assert "negative" in det_neg.event_or_msg.lower()


def test_truhlar_clamping_continuity_and_conformer_multipathway_retention(
    tmp_path: Path,
) -> None:
    """Verify Truhlar clamp continuity & #p1 conformer retention."""
    d = DATA / "for-match"
    r = SysGraph.read_npz(d / "minima" / "Pd236" / "1824a8.npz")
    p = SysGraph.read_npz(d / "minima" / "Pd236" / "515f12.npz")
    t = SysGraph.read_npz(d / "ts" / "Pd236" / "1824a8.npz")

    # 1) Continuity across fqmin=50 cm^-1 under default Truhlar clamp
    base_f = np.array([49.99, 120.0, 240.0, 360.0])
    above_f = np.array([50.01, 120.0, 240.0, 360.0])
    g_lo = r.update_energetics(
        energy=float(r.energy), fmax=0.0, frequencies=base_f, deep=True
    )
    g_hi = r.update_energetics(
        energy=float(r.energy), fmax=0.0, frequencies=above_f, deep=True
    )
    fe_lo = g_lo.get_free_energy(
        fqmin=50.0, temp=500.0, low_freq_treatment="clamp"
    )
    fe_hi = g_hi.get_free_energy(
        fqmin=50.0, temp=500.0, low_freq_treatment="clamp"
    )
    assert abs(fe_hi - fe_lo) < 1e-4

    # 2) Conformer retention (#p1) for same topology with distinct Ea
    cfg_ev = EventConfig(
        check_frequency=False,
        prefactor_mode="fixed",
        conformer_energy_tol=0.05,
    )
    net = ReactionNetwork(tmp_path / "net", restart=False, config=cfg_ev)
    r_nf = r.update_energetics(
        energy=0.0, fmax=0.0, frequencies=None, deep=True
    )
    p_nf = p.update_energetics(
        energy=-0.1, fmax=0.0, frequencies=None, deep=True
    )
    t_high = t.update_energetics(
        energy=0.80, fmax=0.0, frequencies=None, deep=True
    )
    t_low_pos = np.asarray(t.positions, dtype=float).copy()
    t_low_pos[:, 2] += (
        0.05  # distinct 3D conformer geometry, identical bond graph
    )
    t_low = t.model_copy(
        update={
            "positions": t_low_pos,
            "energy": 0.45,
            "fmax": 0.0,
            "frequencies": None,
        },
        deep=True,
    )
    rxn_high = Reaction(R=r_nf, T=t_high, P=p_nf, check_frequency=False)
    rxn_low = Reaction(R=r_nf, T=t_low, P=p_nf, check_frequency=False)
    assert rxn_high.hash == rxn_low.hash

    ok1 = net.write_event(rxn_high, for_system="s1", for_cluster="c1")
    ok2 = net.write_event(rxn_low, for_system="s1", for_cluster="c1")
    assert ok1 is True and ok2 is True
    k1 = rxn_high.hash
    k2 = f"{rxn_high.hash}#p1"
    assert k1 in net and k2 in net
    info1, ev1 = net.read_event(k1)
    info2, ev2 = net.read_event(k2)
    assert info1.Ea_forword == pytest.approx(0.80)
    assert info2.Ea_forword == pytest.approx(0.45)
    assert ev1.T is not None and ev2.T is not None
    assert float(ev1.T.energy) == pytest.approx(0.80)
    assert float(ev2.T.energy) == pytest.approx(0.45)
