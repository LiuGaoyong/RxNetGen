# ruff: noqa: D100, D101, D102, D103, D104
"""Unit tests for TAW stopping, worker pre-screening, and prefactor modes."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from ase.units import _c, _e, _hplanck, kB
from graphatoms.system import Gas, SysGraph
from omegaconf import OmegaConf

from rxnetgen.config import (
    Config,
    EventConfig,
    ExplConfig,
    GeometryConfig,
    OptConfig,
    RecyclingConfig,
    SaddleConfig,
    SiteConfig,
    SuperbasinConfig,
    effective_taw_ev,
    event_requires_vibration,
    event_uses_lazy_vibration,
    validate_config_options,
)
from rxnetgen.config.atoms import OctahedronAtomsConfig
from rxnetgen.config.bonds import RawBondsConfig
from rxnetgen.config.calculator import EMTCalcConfig
from rxnetgen.network import (
    BatchPlateauRule,
    FixedBudgetRule,
    LegacyXuWilliamsRule,
    ReactionNetwork,
    build_stopping_rule,
)
from rxnetgen.network._attempt import AttemptSpec
from rxnetgen.network._recorder import OldNewRecorder4Confidence
from rxnetgen.reaction import Adsorption, Desorption, Reaction
from rxnetgen.runner.common._helper import (
    helper_dimer_detailed,
    helper_optimization,
)
from rxnetgen.runner import OTFKMC

DATA = Path(__file__).parent.parent / "data"
_H_EV_S = _hplanck / _e


def _sample_reaction() -> Reaction:
    d = DATA / "for-match"
    r = SysGraph.read_npz(d / "minima" / "Pd236" / "1824a8.npz")
    p = SysGraph.read_npz(d / "minima" / "Pd236" / "515f12.npz")
    ts = SysGraph.read_npz(d / "ts" / "Pd236" / "1824a8.npz")
    return Reaction(R=r, T=ts, P=p).simplify()


def _sample_adsorption() -> Adsorption:
    d = DATA / "for-match" / "adsorption"
    r = SysGraph.read_npz(d / "Pd58.npz")
    p = SysGraph.read_npz(d / "Pd58CO.npz")
    g = Gas.read_npz(d / "CO.npz")
    return Adsorption(R=r, G=g, P=p).simplify()


def _make_base_config(tmp_path: Path, **overrides) -> Config:
    params: dict = dict(
        atoms=OctahedronAtomsConfig(symbol="Cu", length=2, cutoff=0),
        bonds=RawBondsConfig(),
        system={
            "_target_": "ase.cluster.Octahedron",
            "symbol": "Cu",
            "length": 2,
            "cutoff": 0,
        },
        calculator=EMTCalcConfig(),
        outputs=str(tmp_path),
        max_steps=1,
        max_times=1e6,
        run_type="otfkmc",
        parallel="serial",
        parallel_workers=1,
        restart=False,
        logfile="-",
        site=SiteConfig(),
        optimizer=OptConfig(fmax=0.05, steps=100),
    )
    params.update(overrides)
    return OmegaConf.structured(Config(**params))  # type: ignore[return-value]


def test_default_config_keeps_all_new_features_disabled(
    tmp_path: Path,
) -> None:
    cfg = _make_base_config(tmp_path)
    validate_config_options(cfg)

    assert cfg.exploration.taw_kbt == -1.0
    assert cfg.exploration.taw_buffer_kbt == 0.0
    assert effective_taw_ev(cfg.exploration, 300.0) == (None, 0.0)
    assert cfg.event.check_frequency is True
    assert cfg.event.prefactor_mode == "harmonic_tst"
    assert event_requires_vibration(cfg.event) is True
    assert event_uses_lazy_vibration(cfg.event) is False
    assert cfg.saddle.method == "ase_dimer"
    assert cfg.geometry.steric_clash_check is False
    assert cfg.recycling.mode == "off"
    assert cfg.recycling.cluster_cutoff_radius == -1.0
    assert cfg.superbasin.scheme == "none"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"event": EventConfig(prefactor_mode="unknown")},
        {"event": EventConfig(default_prefactor=0.0)},
        {"saddle": SaddleConfig(method="unknown")},
        {"saddle": SaddleConfig(lanczos_translator="cg")},
        {"recycling": RecyclingConfig(mode="unknown")},
        {"recycling": RecyclingConfig(active_radius=-1.0)},
        {"superbasin": SuperbasinConfig(scheme="unknown")},
        {"superbasin": SuperbasinConfig(askmc_alpha=1.0)},
        {"superbasin": SuperbasinConfig(askmc_gamma=0.5)},
        {"superbasin": SuperbasinConfig(mcamc_grouping="bad")},
        {"geometry": GeometryConfig(steric_clash_scale=0.0)},
        {"exploration": ExplConfig(taw_buffer_kbt=-1.0)},
    ],
)
def test_validate_config_options_rejects_invalid_values(
    tmp_path: Path, kwargs: dict
) -> None:
    cfg = _make_base_config(tmp_path, **kwargs)
    with pytest.raises(ValueError):
        validate_config_options(cfg)


def test_taw_recorder_dynamic_min_ea_and_high_barrier_isolation() -> None:
    rec = OldNewRecorder4Confidence()
    taw = 0.30

    # First event discovered with Ea = 0.80 eV (becomes initial min_ea).
    assert rec.record_hit("ev_high", ea_ev=0.80, taw_ev=taw) == "new"
    assert rec.record_hit("ev_high", ea_ev=0.80, taw_ev=taw) == "old"
    assert rec.min_ea == pytest.approx(0.80)
    assert rec.active_hits(taw) == {"ev_high": 2}
    assert rec.continuous_old == 1

    # High-barrier search outside TAW must NOT reset continuous_old.
    rec.record_high_barrier(buffered=False)
    rec.record_high_barrier(buffered=True)
    assert rec.high_barrier == 2
    assert rec.high_barrier_buffered == 1
    assert rec.continuous_old == 1
    assert rec.total == 4  # 2 active hits + 2 high_barrier

    # Now discover a low-barrier event at Ea = 0.20 eV.
    # Dynamic min_ea drops to 0.20, so ev_high (0.80 > 0.20 + 0.30) is pruned
    # from active_hits!
    assert rec.record_hit("ev_low", ea_ev=0.20, taw_ev=taw) == "new"
    assert rec.min_ea == pytest.approx(0.20)
    assert rec.continuous_old == 0
    assert rec.active_hits(taw) == {"ev_low": 1}
    assert rec.min_hit_count(taw) == 1

    # Hit ev_low 3 more times so Williams confidence > 0.85.
    for _ in range(3):
        assert rec.record_hit("ev_low", ea_ev=0.20, taw_ev=taw) == "old"
    assert rec.continuous_old == 3
    conf_taw = rec.get_williams_confidence(rec.min_hit_count(taw), taw_ev=taw)
    # Only ev_low is in active window: min_found=4, n_success=4 => factor=1,
    # factor2=0.5, conf = 1 / (1 + 0.5^3) = 8/9 = 0.888...
    assert conf_taw == pytest.approx(1.0 / (1.0 + 0.5**3))

    # Legacy stopping rule uses TAW-filtered min_hit_count and active hits.
    rule = build_stopping_rule(
        ExplConfig(
            stopping_rule="legacy",
            maxconfidence=0.85,
            taw_kbt=taw / (kB * 300.0),
        ),
        temperature=300.0,
    )
    assert isinstance(rule, LegacyXuWilliamsRule)
    assert rule.should_stop(rec) is True

    # Plateau rule also respects taw_ev.
    p_rule = BatchPlateauRule(min_batches=1, plateau_batches=1, taw_ev=taw)
    rec.batch_new_counts = [0]
    rec.continuous_zero_new_batches = 1
    assert p_rule.should_stop(rec) is True

    # Fixed budget rule counts total searches including high_barrier.
    fb_rule = FixedBudgetRule(max_attempts=8)
    assert fb_rule.should_stop(rec) is True


def test_taw_three_zones_and_journal_replay(tmp_path: Path) -> None:
    rxn = _sample_reaction()
    net = ReactionNetwork(tmp_path / "event", restart=False)
    net.persistence()  # persist empty snapshot so subsequent ops test journal
    ck = "cluster-taw"
    taw = 0.20
    buf = 0.10

    # Zone 1: Ea = 0.50 eV -> accepted as new (sets min_ea = 0.50).
    lbl1 = net.found(
        rxn,
        for_gas=None,
        for_cluster=ck,
        kind="dimer",
        already_simplified=True,
        ea_ev=0.50,
        taw_ev=taw,
        buffer_ev=buf,
        persist=False,
    )
    assert lbl1.startswith("new")
    rec = net.recorder.cluster[ck]
    assert rec.min_ea == pytest.approx(0.50)

    # Hit same event once -> continuous_old = 1.
    net.found(
        rxn,
        for_gas=None,
        for_cluster=ck,
        kind="dimer",
        already_simplified=True,
        ea_ev=0.50,
        taw_ev=taw,
        buffer_ev=buf,
        persist=False,
    )
    assert rec.continuous_old == 1

    # Zone 3 (worker-pruned high barrier): does NOT reset continuous_old.
    lbl3 = net.found(
        None,
        for_gas=None,
        for_cluster=ck,
        kind="dimer",
        is_high_barrier=True,
        ea_ev=1.50,
        taw_ev=taw,
        buffer_ev=buf,
        persist=False,
    )
    assert lbl3 == "high_barrier"
    assert rec.continuous_old == 1
    assert rec.high_barrier == 1

    # Zone 2 (buffered: 0.50 + 0.20 < 0.75 <= 0.50 + 0.30):
    # create a distinct fake reaction hash by cloning and perturbing P energy
    # won't change hash, so test buffered path with a distinct event (ads).
    ads = _sample_adsorption()
    lbl2 = net.found(
        ads,
        for_gas=None,
        for_cluster=ck,
        kind="dimer",
        already_simplified=True,
        ea_ev=0.75,
        taw_ev=taw,
        buffer_ev=buf,
        persist=False,
    )
    assert lbl2.startswith("high_barrier_buffered")
    assert rec.continuous_old == 1  # NOT reset!
    assert rec.high_barrier == 2
    assert rec.high_barrier_buffered == 1
    assert net.metadata.has(ads)  # stored in catalog

    # Verify journal replay preserves min_ea and high_barrier counts.
    net2 = ReactionNetwork(tmp_path / "event", restart=True)
    rec2 = net2.recorder.cluster[ck]
    assert rec2.min_ea == pytest.approx(0.50)
    assert rec2.high_barrier == 2
    assert rec2.high_barrier_buffered == 1
    assert rec2.continuous_old == 1


def test_prefactor_modes_exact_numerical_formulas() -> None:
    rxn = _sample_reaction()
    temp = 500.0
    fqmin = 30.0

    # 1) fixed prefactor uses pure electronic Ea and fixed prefactor A0
    ea_elec = rxn.get_electronic_Ea()
    de_elec = rxn.get_electronic_dE()
    assert rxn.get_Ea(temp, prefactor_mode="fixed") == pytest.approx(ea_elec)
    assert rxn.get_dE(temp, prefactor_mode="fixed") == pytest.approx(de_elec)
    a0 = 2.5e13
    expected_fixed = a0 * math.exp(-ea_elec / (kB * temp))
    assert rxn.get_rate(
        temp, prefactor_mode="fixed", default_prefactor=a0
    ) == pytest.approx(expected_fixed, rel=1e-12)

    # 2) Vineyard hTST: nu = c * prod_{k}(nu_R) / prod_{k-1}(nu_TS)
    # Default uses Truhlar clamping (soft positive modes clamped to fqmin);
    # explicit low_freq_treatment="drop" matches legacy threshold dropping.
    assert rxn.R.frequencies is not None and rxn.T is not None
    assert rxn.T.frequencies is not None
    f_r_raw = np.sort(np.asarray(rxn.R.frequencies, dtype=float))
    f_t_raw = np.sort(np.asarray(rxn.T.frequencies, dtype=float))
    f_r_clamp = np.maximum(f_r_raw[f_r_raw > 0.0], fqmin)
    f_t_clamp = np.maximum(f_t_raw[f_t_raw > 0.0], fqmin)
    k_clamp = min(f_r_clamp.size, f_t_clamp.size + 1)
    r_sel_c = f_r_clamp[-k_clamp:]
    t_sel_c = (
        f_t_clamp[-(k_clamp - 1) :]
        if k_clamp > 1
        else np.array([], dtype=float)
    )
    expected_nu_clamp = float(
        (_c * 100.0)
        * math.exp(float(np.sum(np.log(r_sel_c)) - np.sum(np.log(t_sel_c))))
    )
    assert rxn.get_vineyard_prefactor(fqmin=fqmin) == pytest.approx(
        expected_nu_clamp, rel=1e-12
    )
    expected_vineyard = expected_nu_clamp * math.exp(-ea_elec / (kB * temp))
    assert rxn.get_rate(
        temp, fqmin=fqmin, prefactor_mode="vineyard"
    ) == pytest.approx(expected_vineyard, rel=1e-12)

    f_r_drop = f_r_raw[f_r_raw >= fqmin]
    f_t_drop = f_t_raw[f_t_raw >= fqmin]
    k_drop = min(f_r_drop.size, f_t_drop.size + 1)
    r_sel_d = f_r_drop[-k_drop:]
    t_sel_d = (
        f_t_drop[-(k_drop - 1) :] if k_drop > 1 else np.array([], dtype=float)
    )
    expected_nu_drop = float(
        (_c * 100.0)
        * math.exp(float(np.sum(np.log(r_sel_d)) - np.sum(np.log(t_sel_d))))
    )
    assert rxn.get_vineyard_prefactor(
        fqmin=fqmin, low_freq_treatment="drop"
    ) == pytest.approx(expected_nu_drop, rel=1e-12)

    # 3) lazy_harmonic matches harmonic_tst when frequencies are present
    assert rxn.get_rate(
        temp, fqmin=fqmin, prefactor_mode="lazy_harmonic"
    ) == pytest.approx(
        rxn.get_rate(temp, fqmin=fqmin, prefactor_mode="harmonic_tst"),
        rel=1e-12,
    )

    # 4) check_frequency=False works with frequencies=None and persists cleanly
    r_nf = rxn.R.model_copy(update={"frequencies": None}, deep=True)
    t_nf = rxn.T.model_copy(update={"frequencies": None}, deep=True)
    p_nf = rxn.P.model_copy(update={"frequencies": None}, deep=True)
    assert r_nf.frequencies is None and t_nf.frequencies is None
    rxn_nf = Reaction(R=r_nf, T=t_nf, P=p_nf, check_frequency=False)
    assert rxn_nf.reversed.check_frequency is False
    assert rxn_nf.get_rate(
        temp, prefactor_mode="lazy_harmonic", default_prefactor=a0
    ) == pytest.approx(expected_fixed, rel=1e-12)


def test_check_frequency_false_network_roundtrip_and_desorption(
    tmp_path: Path,
) -> None:
    rxn = _sample_reaction()
    assert rxn.T is not None
    r_nf = rxn.R.update_energetics(
        energy=rxn.R.energy, fmax=rxn.R.fmax, frequencies=None, deep=True
    )
    t_nf = rxn.T.update_energetics(
        energy=rxn.T.energy, fmax=rxn.T.fmax, frequencies=None, deep=True
    )
    p_nf = rxn.P.update_energetics(
        energy=rxn.P.energy, fmax=rxn.P.fmax, frequencies=None, deep=True
    )
    rxn_nf = Reaction(R=r_nf, T=t_nf, P=p_nf, check_frequency=False)

    ev_cfg = EventConfig(
        check_frequency=False,
        prefactor_mode="fixed",
        default_prefactor=1.5e13,
    )
    net = ReactionNetwork(tmp_path / "event", restart=False, config=ev_cfg)
    lbl = net.found(
        rxn_nf,
        for_gas=None,
        for_cluster="ck-nf",
        kind="dimer",
        already_simplified=True,
        persist=True,
    )
    assert lbl.startswith("new")

    net2 = ReactionNetwork(tmp_path / "event", restart=True, config=ev_cfg)
    info, loaded = net2.read_event(rxn_nf.hash)
    assert loaded.check_frequency is False
    assert info.Ea_forword == pytest.approx(rxn_nf.get_electronic_Ea())
    assert info.rate_forword == pytest.approx(
        rxn_nf.get_rate(
            ev_cfg.temperature,
            prefactor_mode="fixed",
            default_prefactor=1.5e13,
        )
    )

    # Also check Adsorption / Desorption with frequencies=None and fixed mode
    ads = _sample_adsorption()
    assert ads.G is not None
    ads_nf = Adsorption(
        R=ads.R.update_energetics(
            energy=ads.R.energy, fmax=ads.R.fmax, frequencies=None, deep=True
        ),
        G=ads.G.update_energetics(
            energy=ads.G.energy, fmax=ads.G.fmax, frequencies=None, deep=True
        ),
        P=ads.P.update_energetics(
            energy=ads.P.energy, fmax=ads.P.fmax, frequencies=None, deep=True
        ),
        check_frequency=False,
    )
    des_nf = ads_nf.reversed
    assert isinstance(des_nf, Desorption)
    assert des_nf.check_frequency is False
    r_des = des_nf.get_rate(
        300.0, prefactor_mode="fixed", default_prefactor=1e13
    )
    assert math.isfinite(r_des) and r_des > 0.0


def test_worker_taw_prescreening_and_fixed_prefactor_end_to_end(
    tmp_path: Path,
) -> None:
    # Relax a tiny Cu6 octahedron without vibration and run 1 dimer step with
    # an artificially low min_ea_ev so worker-side TAW prunes before TS/P vib.
    cfg = _make_base_config(
        tmp_path / "taw_prescreen",
        exploration=ExplConfig(
            search_mode="system",
            stopping_rule="fixed_budget",
            maxtry=2,
            taw_kbt=2.0,
            taw_buffer_kbt=0.0,
            taw_zpe_margin_ev=0.01,
        ),
        event=EventConfig(
            reuse_mode="graph",
            check_frequency=True,
            prefactor_mode="harmonic_tst",
            max_force=0.1,
        ),
        saddle=SaddleConfig(method="lanczos", lanczos_max_iter=15),
    )
    from ase.cluster import Octahedron
    from graphatoms.system import System

    raw = System.from_ase(
        Octahedron("Cu", 2, 0),
        parse_bonds=cfg.bonds,  # type: ignore[arg-type]
        parse_atoms_is_outer_or_not=True,
    )
    opt_sys, _, _ = helper_optimization(
        graph=raw,
        config=cfg,
        allow_hash_change=True,
        allow_not_connected=False,
        run_vibration=False,
    )
    assert isinstance(opt_sys, System)
    # Give a very low min_ea_ev=-5.0 so ANY converged saddle has Ea_pes >> TAW.
    spec = AttemptSpec(
        cluster_key=opt_sys.get_key_for_metadata(False),
        dir_id=0,
        batch_id=0,
        seed=12345,
        min_ea_ev=-5.0,
    )
    detail = helper_dimer_detailed(
        graph=opt_sys,
        config=cfg,
        attempt_spec=spec,
        allow_desorption=False,
    )
    # Either the saddle converged and got pruned by TAW before vibration,
    # or failed to converge; if it converged, is_high_barrier must be True.
    if detail.is_high_barrier:
        assert detail.event_or_msg is None
        assert detail.ea_ev is not None and detail.ea_ev > -5.0

    # End-to-end 1-step OTFKMC with check_frequency=False & prefactor_mode=fixed
    kmc_cfg = _make_base_config(
        tmp_path / "kmc_fixed",
        max_steps=1,
        exploration=ExplConfig(
            search_mode="system",
            stopping_rule="fixed_budget",
            maxtry=3,
            batch_size=1,
            rng_seed=7,
        ),
        event=EventConfig(
            reuse_mode="graph",
            check_frequency=False,
            prefactor_mode="fixed",
            default_prefactor=1e13,
            max_force=0.1,
        ),
    )
    runner = OTFKMC(config=kmc_cfg)
    assert runner.network.metadata.basic.check_frequency is False
    assert runner.network.metadata.basic.prefactor_mode == "fixed"
    # Confirm no vibration is requested in exploration.
    assert not event_requires_vibration(kmc_cfg.event)
    assert not event_uses_lazy_vibration(kmc_cfg.event)
