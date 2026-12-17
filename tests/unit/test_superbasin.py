# ruff: noqa: D100, D101, D102, D103, D104
"""Unit tests for Superbasin acceleration (AS-KMC, reaction_scaling, MCAMC)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from ase import Atoms
from ase.build import add_adsorbate, fcc100
from ase.constraints import FixAtoms
from ase.units import kB
from omegaconf import OmegaConf

from rxnetgen.config import Config, EMTCalcConfig, SuperbasinConfig
from rxnetgen.config.atoms import AseReadAtomsConfig
from rxnetgen.config.bonds import RawBondsConfig
from rxnetgen.network import ChannelRate, SuperbasinManager
from rxnetgen.runner.otfkmc import OTFKMC


def _dummy_atoms(x: float = 0.0) -> Atoms:
    return Atoms("H", positions=[[x, 0.0, 0.0]])


# ----------------------------------------------------------------------
#  MCAMC: exact analytical validation on 3-state & 4-state Markov networks
# ----------------------------------------------------------------------
def test_mcamc_exact_analytical_3state_and_monte_carlo_ensemble() -> None:
    # Two-state fast basin {A, B} with fast internal exchange k_f, k_r
    # and slow absorbing exits A -> C (k_1) and B -> D (k_2).
    k_f = 2.0e11  # A -> B
    k_r = 1.0e11  # B -> A (so equilibrium p_B / p_A = 2)
    k_1 = 1.0e3  # A -> C
    k_2 = 3.0e3  # B -> D

    denom = k_1 * k_r + k_1 * k_2 + k_f * k_2
    p_exit_c_exact = k_1 * (k_r + k_2) / denom
    p_exit_d_exact = (k_f * k_2) / denom
    tau_exact = (k_r + k_2 + k_f) / denom

    sb = SuperbasinManager(
        SuperbasinConfig(
            scheme="mcamc",
            mcamc_grouping="transition_counting",
            mcamc_transition_threshold=2,
        ),
        temperature=300.0,
    )
    ch_a = [
        ChannelRate("fast", True, 1, k_f),
        ChannelRate("slow_c", True, 1, k_1),
    ]
    ch_b = [
        ChannelRate("fast", False, 1, k_r),
        ChannelRate("slow_d", True, 1, k_2),
    ]
    mm_a = {
        ("fast", True): np.array([0]),
        ("slow_c", True): np.array([0]),
    }
    mm_b = {
        ("fast", False): np.array([0]),
        ("slow_d", True): np.array([0]),
    }
    sb.register_state(
        "A",
        energy=0.0,
        atoms=_dummy_atoms(0.0),
        channels=ch_a,
        match_modes=mm_a,
    )
    sb.register_state(
        "B",
        energy=-0.02,
        atoms=_dummy_atoms(1.0),
        channels=ch_b,
        match_modes=mm_b,
    )

    # Before threshold crossings, basin size = 1 -> falls back to BKL
    dec0 = sb.prepare_step("A", ch_a, {})
    assert dec0.kmc_mode == "bkl" and dec0.mcamc_jump is None

    # Record 2 fast A <-> B transitions to trigger basin merge
    sb.record_transition(
        prev_state="A",
        next_state="B",
        rxn_key="fast",
        is_forward=True,
        has_gas=False,
    )
    sb.record_transition(
        prev_state="B",
        next_state="A",
        rxn_key="fast",
        is_forward=False,
        has_gas=False,
    )

    # Check exact analytical mean escape time & exit probabilities
    rng = np.random.default_rng(2026)
    n_samples = 30000
    n_exit_c = 0
    dts = np.empty(n_samples, dtype=float)
    for idx in range(n_samples):
        dec = sb.prepare_step("A", ch_a, {}, rng=rng)
        assert dec.kmc_mode == "mcamc"
        jump = dec.mcamc_jump
        assert jump is not None
        assert jump.superbasin_size == 2
        assert jump.mean_escape_time == pytest.approx(tau_exact, rel=1e-6)
        if jump.rxn_key == "slow_c":
            assert jump.exit_state_key == "A"
            assert jump.exit_probability == pytest.approx(
                p_exit_c_exact, rel=1e-6
            )
            n_exit_c += 1
        else:
            assert jump.rxn_key == "slow_d"
            assert jump.exit_state_key == "B"
            assert jump.exit_probability == pytest.approx(
                p_exit_d_exact, rel=1e-6
            )
        dts[idx] = jump.dt

    # Monte Carlo ensemble agrees with exact analytical values within 3%
    assert n_exit_c / n_samples == pytest.approx(p_exit_c_exact, rel=0.03)
    assert float(np.mean(dts)) == pytest.approx(tau_exact, rel=0.03)


def test_mcamc_4state_asymmetric_and_ill_conditioned_fallback() -> None:
    # 3-state internal superbasin {S0, S1, S2} with asymmetric rates and exits
    k01, k10 = 1e10, 2e10
    k12, k21 = 5e10, 1e10
    k0e, k1e, k2e = 10.0, 20.0, 50.0

    # Exact linear algebra reference
    K_out = np.array([k01 + k0e, k10 + k12 + k1e, k21 + k2e], dtype=float)
    T = np.array(
        [
            [0.0, k01 / K_out[0], 0.0],
            [k10 / K_out[1], 0.0, k12 / K_out[1]],
            [0.0, k21 / K_out[2], 0.0],
        ]
    )
    n_ref = np.linalg.solve((np.eye(3) - T).T, np.array([1.0, 0.0, 0.0]))
    t_res_ref = n_ref / K_out
    tau_ref = float(np.sum(t_res_ref))
    p_ref = {
        "e0": float(t_res_ref[0] * k0e),
        "e1": float(t_res_ref[1] * k1e),
        "e2": float(t_res_ref[2] * k2e),
    }

    sb = SuperbasinManager(
        SuperbasinConfig(
            scheme="mcamc",
            mcamc_grouping="transition_counting",
            mcamc_transition_threshold=1,
        ),
        temperature=300.0,
    )
    specs = {
        "S0": [
            ChannelRate("r01", True, 1, k01),
            ChannelRate("e0", True, 1, k0e),
        ],
        "S1": [
            ChannelRate("r01", False, 1, k10),
            ChannelRate("r12", True, 1, k12),
            ChannelRate("e1", True, 1, k1e),
        ],
        "S2": [
            ChannelRate("r12", False, 1, k21),
            ChannelRate("e2", True, 1, k2e),
        ],
    }
    for i, (sk, chs) in enumerate(specs.items()):
        sb.register_state(
            sk,
            energy=0.0,
            atoms=_dummy_atoms(float(i)),
            channels=chs,
            match_modes={(c.rxn_key, c.is_forward): np.array([0]) for c in chs},
        )
    sb.record_transition(
        prev_state="S0",
        next_state="S1",
        rxn_key="r01",
        is_forward=True,
        has_gas=False,
    )
    sb.record_transition(
        prev_state="S1",
        next_state="S2",
        rxn_key="r12",
        is_forward=True,
        has_gas=False,
    )

    dec = sb.prepare_step("S0", specs["S0"], {}, rng=np.random.default_rng(1))
    assert dec.kmc_mode == "mcamc" and dec.mcamc_jump is not None
    assert dec.mcamc_jump.superbasin_size == 3
    assert dec.mcamc_jump.mean_escape_time == pytest.approx(tau_ref, rel=1e-6)
    assert dec.mcamc_jump.exit_probability == pytest.approx(
        p_ref[dec.mcamc_jump.rxn_key], rel=1e-6
    )

    # Ill-conditioned matrix (condition number exceeds mcamc_cond_limit) ->
    # must safely fall back to BKL rather than raising or returning NaNs.
    sb_bad = SuperbasinManager(
        SuperbasinConfig(
            scheme="mcamc",
            mcamc_grouping="transition_counting",
            mcamc_transition_threshold=1,
            mcamc_cond_limit=1e6,
        ),
        temperature=300.0,
    )
    ch_x = [ChannelRate("f", True, 1, 1e14), ChannelRate("ex", True, 1, 1.0)]
    ch_y = [ChannelRate("f", False, 1, 1e14)]
    sb_bad.register_state(
        "X",
        energy=0.0,
        atoms=_dummy_atoms(0.0),
        channels=ch_x,
        match_modes={("f", True): np.array([0]), ("ex", True): np.array([0])},
    )
    sb_bad.register_state(
        "Y",
        energy=0.0,
        atoms=_dummy_atoms(1.0),
        channels=ch_y,
        match_modes={("f", False): np.array([0])},
    )
    sb_bad.record_transition(
        prev_state="X",
        next_state="Y",
        rxn_key="f",
        is_forward=True,
        has_gas=False,
    )
    dec_bad = sb_bad.prepare_step("X", ch_x, {})
    assert dec_bad.kmc_mode == "bkl" and dec_bad.mcamc_jump is None


# ----------------------------------------------------------------------
#  Open-system MCAMC gas-conservation safety
# ----------------------------------------------------------------------
def test_mcamc_gas_exchange_always_absorbing_never_merged() -> None:
    sb = SuperbasinManager(
        SuperbasinConfig(
            scheme="mcamc",
            mcamc_grouping="transition_counting",
            mcamc_transition_threshold=1,
        ),
        temperature=400.0,
    )
    ch_a = [
        ChannelRate("hop", True, 1, 1e10),
        ChannelRate("ads_co", True, 1, 10.0, has_gas=True, gas_key="CO"),
    ]
    ch_b = [
        ChannelRate("hop", False, 1, 1e10),
        ChannelRate("ads_co", False, 1, 50.0, has_gas=True, gas_key="CO"),
    ]
    sb.register_state(
        "A",
        energy=0.0,
        atoms=_dummy_atoms(0.0),
        channels=ch_a,
        match_modes={
            ("hop", True): np.array([0]),
            ("ads_co", True): np.array([0]),
        },
    )
    sb.register_state(
        "B",
        energy=0.0,
        atoms=_dummy_atoms(1.0),
        channels=ch_b,
        match_modes={
            ("hop", False): np.array([0]),
            ("ads_co", False): np.array([0]),
        },
    )
    sb.register_state(
        "C_ads",
        energy=-0.5,
        atoms=_dummy_atoms(2.0),
        channels=[],
        match_modes={},
    )

    # Gas transition A -> C_ads must NEVER merge C_ads into A's basin
    for _ in range(5):
        sb.record_transition(
            prev_state="A",
            next_state="C_ads",
            rxn_key="ads_co",
            is_forward=True,
            has_gas=True,
        )
    assert sb._basin_members("A") == ["A"]

    # Non-gas surface hop merges {A, B}
    sb.record_transition(
        prev_state="A",
        next_state="B",
        rxn_key="hop",
        is_forward=True,
        has_gas=False,
    )
    assert sb._basin_members("A") == ["A", "B"]

    # Even if dest_map had an entry for ads_co, has_gas=True forces it to be an
    # absorbing exit whose rate scales with env_pressure["CO"]!
    pres = {"CO": 5.0}  # adsorption rate = 10 * 5 = 50 1/s, desorption = 50 1/s
    dec = sb.prepare_step("A", ch_a, pres, rng=np.random.default_rng(42))
    assert dec.kmc_mode == "mcamc" and dec.mcamc_jump is not None
    assert dec.mcamc_jump.rxn_key == "ads_co"
    # Symmetric basin (k_hop=1e10, k_exit_A=50, k_exit_B=50) -> tau = 1/50 s
    assert dec.mcamc_jump.mean_escape_time == pytest.approx(
        1.0 / 50.0, rel=1e-6
    )


# ----------------------------------------------------------------------
#  AS-KMC: symmetric damping, gamma floor, barrier cap, reset on escape
# ----------------------------------------------------------------------
def test_askmc_detailed_balance_floor_cap_and_reset() -> None:
    temp = 300.0
    kbt = kB * temp
    sb = SuperbasinManager(
        SuperbasinConfig(
            scheme="askmc",
            askmc_nf=4,
            askmc_alpha=0.5,
            askmc_gamma=10.0,
            askmc_barrier_cap_ev=0.10,
            askmc_reset_on_escape=True,
        ),
        temperature=temp,
    )
    k_ab, k_ba = 1.0e10, 2.0e10
    k_slow = 1.0e3
    ch_a = [
        ChannelRate("fast", True, 1, k_ab),
        ChannelRate("slow", True, 1, k_slow),
    ]
    ch_b = [
        ChannelRate("fast", False, 1, k_ba),
        ChannelRate("slow", True, 1, k_slow),
    ]

    # Cross A <-> B 4 times (nf=4)
    for step in range(4):
        if step % 2 == 0:
            sb.prepare_step("A", ch_a, {})
            sb.record_transition(
                prev_state="A",
                next_state="B",
                rxn_key="fast",
                is_forward=True,
                has_gas=False,
                prev_channels=ch_a,
            )
        else:
            sb.prepare_step("B", ch_b, {})
            sb.record_transition(
                prev_state="B",
                next_state="A",
                rxn_key="fast",
                is_forward=False,
                has_gas=False,
                prev_channels=ch_b,
            )

    dec_a = sb.prepare_step("A", ch_a, {})
    dec_b = sb.prepare_step("B", ch_b, {})
    assert dec_a.kmc_mode == "askmc"
    assert dec_b.kmc_mode == "askmc"
    assert dec_a.rate_overrides is not None and dec_b.rate_overrides is not None

    # Exact detailed balance: both directions scaled by identical factor 0.5
    r_ab_scaled = dec_a.rate_overrides[("fast", True)]
    r_ba_scaled = dec_b.rate_overrides[("fast", False)]
    assert r_ab_scaled == pytest.approx(0.5 * k_ab)
    assert r_ba_scaled == pytest.approx(0.5 * k_ba)
    assert (r_ab_scaled / r_ba_scaled) == pytest.approx(k_ab / k_ba)

    # Keep crossing many times -> must respect askmc_barrier_cap_ev floor
    cap_alpha = math.exp(-0.10 / kbt)
    for step in range(80):
        s_from, s_to, fwd, chs = (
            ("A", "B", True, ch_a) if step % 2 == 0 else ("B", "A", False, ch_b)
        )
        sb.prepare_step(s_from, chs, {})
        sb.record_transition(
            prev_state=s_from,
            next_state=s_to,
            rxn_key="fast",
            is_forward=fwd,
            has_gas=False,
            prev_channels=chs,
        )
    dec_floor = sb.prepare_step("A", ch_a, {})
    assert dec_floor.rate_scale >= cap_alpha - 1e-12

    # Escaping via slow event to C resets scales back to 1.0
    sb.record_transition(
        prev_state="A",
        next_state="C",
        rxn_key="slow",
        is_forward=True,
        has_gas=False,
        prev_channels=ch_a,
    )
    dec_reset = sb.prepare_step("A", ch_a, {})
    assert dec_reset.kmc_mode == "bkl"
    assert dec_reset.rate_scale == pytest.approx(1.0)


# ----------------------------------------------------------------------
#  reaction_scaling: diffusion across distinct state hashes + QE scaling
# ----------------------------------------------------------------------
def test_reaction_scaling_accelerates_surface_diffusion_and_resets() -> None:
    sb = SuperbasinManager(
        SuperbasinConfig(
            scheme="reaction_scaling",
            askmc_nf=4,
            askmc_alpha=0.5,
            askmc_gamma=10.0,
            qe_flux_tol=0.1,
            askmc_reset_on_escape=True,
        ),
        temperature=300.0,
    )
    k_diff = 1.0e10
    k_rxn = 1.0e3
    channels = [
        ChannelRate("diff", True, 2, k_diff),
        ChannelRate("diff", False, 2, k_diff),
        ChannelRate("slow_rxn", True, 1, k_rxn),
    ]

    # Hop across 8 DISTINCT state keys (S0..S8) with balanced fwd/rev counts
    for i in range(8):
        fwd = (i % 2) == 0
        sb.prepare_step(f"S{i}", channels, {})
        sb.record_transition(
            prev_state=f"S{i}",
            next_state=f"S{i + 1}",
            rxn_key="diff",
            is_forward=fwd,
            has_gas=False,
            prev_channels=channels,
        )

    dec = sb.prepare_step("S8", channels, {})
    assert dec.kmc_mode == "reaction_scaling"
    assert dec.rate_scale == pytest.approx(0.5)
    assert dec.rate_overrides is not None
    assert dec.rate_overrides[("diff", True)] == pytest.approx(0.5 * k_diff)
    assert dec.rate_overrides[("diff", False)] == pytest.approx(0.5 * k_diff)

    # Slow reaction fires -> resets scaling window
    sb.record_transition(
        prev_state="S8",
        next_state="S9_prod",
        rxn_key="slow_rxn",
        is_forward=True,
        has_gas=False,
        prev_channels=channels,
    )
    dec_after = sb.prepare_step("S9_prod", channels, {})
    assert dec_after.kmc_mode == "bkl"
    assert dec_after.rate_scale == pytest.approx(1.0)


# ----------------------------------------------------------------------
#  JSON persistence round-trip for all 3 schemes
# ----------------------------------------------------------------------
@pytest.mark.parametrize("scheme", ["askmc", "reaction_scaling", "mcamc"])
def test_superbasin_json_persistence_roundtrip(
    tmp_path: Path, scheme: str
) -> None:
    cfg = SuperbasinConfig(
        scheme=scheme,
        askmc_nf=2,
        mcamc_transition_threshold=1,
    )
    sb1 = SuperbasinManager(cfg, temperature=300.0)
    chs = [
        ChannelRate("fast", True, 1, 1e10),
        ChannelRate("fast", False, 1, 1e10),
        ChannelRate("slow", True, 1, 1e2),
    ]
    sb1.register_state(
        "A",
        energy=0.0,
        atoms=_dummy_atoms(0.0),
        channels=chs,
        match_modes={("fast", True): np.array([0])},
    )
    sb1.register_state(
        "B",
        energy=0.0,
        atoms=_dummy_atoms(1.0),
        channels=chs,
        match_modes={("fast", False): np.array([0])},
    )
    for i in range(4):
        fwd = (i % 2) == 0
        s_a, s_b = ("A", "B") if fwd else ("B", "A")
        sb1.prepare_step(s_a, chs, {})
        sb1.record_transition(
            prev_state=s_a,
            next_state=s_b,
            rxn_key="fast",
            is_forward=fwd,
            has_gas=False,
            prev_channels=chs,
        )

    p = tmp_path / "superbasin.json"
    sb1.save(p)
    assert p.exists()

    sb2 = SuperbasinManager(cfg, temperature=300.0)
    sb2.load(p)
    assert sb2.to_dict() == sb1.to_dict()


# ----------------------------------------------------------------------
#  End-to-end local OTFKMC run with superbasin + restart
# ----------------------------------------------------------------------
def test_otfkmc_end_to_end_with_superbasin_and_restart(tmp_path: Path) -> None:
    atoms = fcc100("Pt", size=(2, 2, 2), vacuum=10.0)
    add_adsorbate(atoms, "Pt", 1.611, "hollow")
    atoms.set_constraint(FixAtoms(mask=[a.tag > 1 for a in atoms]))
    init_xyz = tmp_path / "init.traj"
    atoms.write(init_xyz.as_posix())

    out_dir = tmp_path / "kmc_run"
    cfg: Config = OmegaConf.structured(  # type: ignore[assignment]
        Config(
            outputs=out_dir.as_posix(),
            parallel="serial",
            run_type="otfkmc",
            max_steps=3,
            max_times=1e6,
            restart=False,
            atoms=AseReadAtomsConfig(filename=init_xyz.as_posix()),
            system={
                "_target_": "ase.io.read",
                "filename": init_xyz.as_posix(),
            },
            bonds=RawBondsConfig(),
            calculator=EMTCalcConfig(),
        )
    )
    cfg.event.check_frequency = False
    cfg.event.prefactor_mode = "fixed"
    cfg.event.reuse_mode = "graph"
    cfg.event.temperature = 500.0
    cfg.exploration.search_mode = "system"
    cfg.exploration.stopping_rule = "fixed_budget"
    cfg.exploration.maxtry = 3
    cfg.exploration.batch_size = 1
    cfg.exploration.optimization_for_system = False
    cfg.saddle.method = "lanczos"
    cfg.superbasin = SuperbasinConfig(
        scheme="askmc",
        askmc_nf=2,
        askmc_alpha=0.5,
    )

    runner = OTFKMC(config=cfg)
    runner.run()

    info_df = pd.read_csv(out_dir / "info.csv")
    assert len(info_df) == 4  # initial row + 3 KMC steps
    for col in ("kmc_mode", "rate_scale", "superbasin_size", "recycled"):
        assert col in info_df.columns
    assert (out_dir / "superbasin.json").exists()

    # Restart for 1 more step
    cfg.restart = True
    cfg.max_steps = 4
    runner2 = OTFKMC(config=cfg)
    runner2.run()
    info_df2 = pd.read_csv(out_dir / "info.csv")
    assert len(info_df2) == 5
