# ruff: noqa: D100, D101, D102, D103, D104
"""Tests for RxNetGen analysis: pathways, export, MKM/UQ, dynamics."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.build import add_adsorbate, fcc100, fcc111
from ase.calculators.singlepoint import SinglePointCalculator as SPC

from rxnetgen.analysis import (
    DynamicEvolutionObserver,
    ElementaryStep,
    build_reaction_graph,
    compute_campbell_drc_dsc,
    compute_coordination_and_gcn,
    compute_oxide_slow_variables,
    compute_segregation_fractions,
    compute_steinhardt_q4_q6,
    compute_warren_cowley_sro,
    compute_welch_oscillation_q,
    export_to_pykmclib,
    find_bottleneck_pathways,
    hierarchical_bayesian_variance_decomposition,
    prune_dead_end_branches,
    replay_with_category_ablation,
    solve_steady_state_mkm,
)
from rxnetgen.analysis.network_analysis import RateTableRow
from rxnetgen.config import Config, UncertaintyConfig
from rxnetgen.runner.common._dimer_search import _check_uncertainty_quarantine


def test_bottleneck_pathways_pruning_and_pykmclib_export(
    tmp_path: Path,
) -> None:
    """Verify Yen k-shortest paths, dead-end pruning, pykmclib export."""
    rows = [
        # Path 1: A -> B -> D (bottleneck 0.60 eV)
        RateTableRow(
            "r1",
            "A",
            "B",
            False,
            None,
            500.0,
            1e5,
            0.50,
            0.70,
            -0.2,
            1e8,
            1e6,
            100.0,
        ),
        RateTableRow(
            "r2",
            "B",
            "D",
            False,
            None,
            500.0,
            1e5,
            0.60,
            0.80,
            -0.2,
            1e7,
            1e5,
            100.0,
        ),
        # Path 2: A -> C -> D (bottleneck 0.90 eV)
        RateTableRow(
            "r3",
            "A",
            "C",
            False,
            None,
            500.0,
            1e5,
            0.90,
            0.90,
            0.0,
            1e4,
            1e4,
            1.0,
        ),
        RateTableRow(
            "r4",
            "C",
            "D",
            False,
            None,
            500.0,
            1e5,
            0.40,
            0.50,
            -0.1,
            1e9,
            1e8,
            10.0,
        ),
        # Dead-end branch: B -> X -> Y
        RateTableRow(
            "r5",
            "B",
            "X",
            False,
            None,
            500.0,
            1e5,
            0.30,
            0.30,
            0.0,
            1e9,
            1e9,
            1.0,
        ),
        RateTableRow(
            "r6",
            "X",
            "Y",
            False,
            None,
            500.0,
            1e5,
            0.30,
            0.30,
            0.0,
            1e9,
            1e9,
            1.0,
        ),
    ]
    adj = build_reaction_graph(rows, as_networkx=False)
    assert "A" in adj

    paths = find_bottleneck_pathways(rows, "A", "D", k=2, metric="bottleneck")
    assert len(paths) == 2
    assert paths[0].states == ("A", "B", "D")
    assert paths[0].bottleneck_ev == pytest.approx(0.60)
    assert paths[1].states == ("A", "C", "D")
    assert paths[1].bottleneck_ev == pytest.approx(0.90)

    pruned = prune_dead_end_branches(rows, protected_states={"A", "D"})
    assert {r.rxn_key for r in pruned} == {"r1", "r2", "r3", "r4"}

    exported = export_to_pykmclib(
        pruned, tmp_path / "pykmclib_out", temperature=500.0
    )
    assert exported["reactions_json"].exists()
    assert exported["model_py"].exists()
    mech = json.loads(exported["reactions_json"].read_text(encoding="utf-8"))
    assert (
        len(mech["processes"]) == 8
    )  # 4 reversible steps = 8 directed processes


def test_mkm_campbell_drc_dsc_and_hierarchical_bayesian_cancellation() -> None:
    """Verify MKM steady state, DRC=1, DSC=0, and ratio cancellation."""
    # Catalytic cycle with branches P1 and P2 sharing class "surface"
    steps = [
        ElementaryStep(
            name="ads_A",
            reactants={"*": 1},
            products={"A*": 1},
            k_fwd=100.0,
            k_rev=10.0,
            reaction_class="ads",
        ),
        ElementaryStep(
            name="to_P1",
            reactants={"A*": 1},
            products={"*": 1},
            k_fwd=5.0,
            k_rev=0.0,
            gas_products={"P1": 1},
            reaction_class="surface_rxn",
        ),
        ElementaryStep(
            name="to_P2",
            reactants={"A*": 1},
            products={"*": 1},
            k_fwd=2.0,
            k_rev=0.0,
            gas_products={"P2": 1},
            reaction_class="surface_rxn",
        ),
    ]
    res = solve_steady_state_mkm(["*", "A*"], steps)
    assert res.converged is True
    assert sum(res.coverages.values()) == pytest.approx(1.0, abs=1e-8)
    assert res.selectivities["P1"] == pytest.approx(5.0 / 7.0, rel=1e-4)

    sens = compute_campbell_drc_dsc(["*", "A*"], steps, target_product="P1")
    # Exact Campbell DRC sum(X_RC)==1.0 and Stegelmann DSC sum(X_SC)==0.0
    assert sum(sens.drc.values()) == pytest.approx(1.0, abs=1e-3)
    assert sum(sens.dsc.values()) == pytest.approx(0.0, abs=1e-3)

    # Shared class shift on P1 and P2 cancels in ln(P1/P2)!
    uq = hierarchical_bayesian_variance_decomposition(
        ["*", "A*"],
        steps,
        product_a="P1",
        product_b="P2",
        temperature=500.0,
        sigma_class_ev=0.20,
        sigma_event_ev=0.02,
        n_class_draws=12,
        n_event_draws=6,
        seed=7,
    )
    assert uq.var_log_tof_class > uq.var_log_tof_event
    assert uq.cancellation_ratio < 0.25


def test_stiff_mkm_convergence_and_parallel_bayesian_uq_parity() -> None:
    """Verify stiff multi-step MKM convergence and multi-worker UQ parity."""
    from ase.units import kB

    temp = 440.0
    kbt = kB * temp
    nu = 1.0e13

    def _k(ea: float, p_fac: float = 1.0) -> float:
        return p_fac * nu * math.exp(-ea / kbt)

    species = [
        "*",
        "CO2*",
        "H*",
        "COOH*",
        "CO*",
        "CHO*",
        "CH2O*",
        "CH3O*",
        "CH2*",
        "CH2CO*",
        "CH3CH2O*",
    ]
    steps = [
        ElementaryStep(
            "CO2_ads",
            {"*": 1},
            {"CO2*": 1},
            _k(0.15, 1e-3),
            _k(0.55),
            reaction_class="adsorption",
        ),
        ElementaryStep(
            "H2_ads",
            {"*": 2},
            {"H*": 2},
            _k(0.10, 3e-3),
            _k(0.75),
            reaction_class="adsorption",
        ),
        ElementaryStep(
            "CO2_to_COOH",
            {"CO2*": 1, "H*": 1},
            {"COOH*": 1, "*": 1},
            _k(0.72),
            _k(0.58),
            reaction_class="hydrogenation",
        ),
        ElementaryStep(
            "COOH_to_CO",
            {"COOH*": 1},
            {"CO*": 1},
            _k(0.68),
            _k(1.05),
            gas_products={"H2O": 1},
            reaction_class="CO_cleavage",
        ),
        ElementaryStep(
            "CO_des",
            {"CO*": 1},
            {"*": 1},
            _k(1.18),
            _k(0.35, 1e-6),
            gas_products={"CO": 1},
            reaction_class="desorption",
        ),
        ElementaryStep(
            "CO_to_CHO",
            {"CO*": 1, "H*": 1},
            {"CHO*": 1, "*": 1},
            _k(0.86),
            _k(0.52),
            reaction_class="hydrogenation",
        ),
        ElementaryStep(
            "CHO_to_CH2O",
            {"CHO*": 1, "H*": 1},
            {"CH2O*": 1, "*": 1},
            _k(0.66),
            _k(0.62),
            reaction_class="hydrogenation",
        ),
        ElementaryStep(
            "CH2O_to_CH3O",
            {"CH2O*": 1, "H*": 1},
            {"CH3O*": 1, "*": 1},
            _k(0.62),
            _k(0.70),
            reaction_class="hydrogenation",
        ),
        ElementaryStep(
            "CH3O_to_CH3OH",
            {"CH3O*": 1, "H*": 1},
            {"*": 2},
            _k(0.98),
            _k(1.15, 1e-6),
            gas_products={"CH3OH": 1},
            reaction_class="C1_product",
        ),
        ElementaryStep(
            "CH2O_to_CH2",
            {"CH2O*": 1, "H*": 1},
            {"CH2*": 1, "*": 1},
            _k(0.78),
            _k(0.95),
            gas_products={"H2O": 1},
            reaction_class="CO_cleavage",
        ),
        ElementaryStep(
            "CH2_to_CH4",
            {"CH2*": 1, "H*": 2},
            {"*": 3},
            _k(0.94),
            _k(1.30, 1e-6),
            gas_products={"CH4": 1},
            reaction_class="C1_product",
        ),
        ElementaryStep(
            "CC_coupling",
            {"CH2*": 1, "CO*": 1},
            {"CH2CO*": 1, "*": 1},
            _k(0.74),
            _k(0.92),
            reaction_class="CC_coupling",
        ),
        ElementaryStep(
            "CH2CO_to_EtO",
            {"CH2CO*": 1, "H*": 2},
            {"CH3CH2O*": 1, "*": 2},
            _k(0.64),
            _k(0.85),
            reaction_class="hydrogenation",
        ),
        ElementaryStep(
            "EtO_to_EtOH",
            {"CH3CH2O*": 1, "H*": 1},
            {"*": 2},
            _k(0.76),
            _k(1.10, 1e-6),
            gas_products={"EtOH": 1},
            reaction_class="C2_product",
        ),
    ]
    res = solve_steady_state_mkm(species, steps)
    assert res.converged is True
    assert res.max_residual < 1e-8
    assert res.product_tofs["EtOH"] == pytest.approx(4.681544e-2, rel=1e-5)
    assert res.product_tofs["CH3OH"] == pytest.approx(3.574020e-1, rel=1e-5)

    uq_serial = hierarchical_bayesian_variance_decomposition(
        species,
        steps,
        product_a="EtOH",
        product_b="CH3OH",
        temperature=temp,
        sigma_class_ev=0.20,
        sigma_event_ev=0.08,
        n_class_draws=6,
        n_event_draws=4,
        seed=2026,
        workers=1,
    )
    uq_parallel = hierarchical_bayesian_variance_decomposition(
        species,
        steps,
        product_a="EtOH",
        product_b="CH3OH",
        temperature=temp,
        sigma_class_ev=0.20,
        sigma_event_ev=0.08,
        n_class_draws=6,
        n_event_draws=4,
        seed=2026,
        workers=2,
    )
    assert uq_parallel.mean_log_tof == pytest.approx(
        uq_serial.mean_log_tof, rel=1e-12
    )
    assert uq_parallel.var_log_tof_total == pytest.approx(
        uq_serial.var_log_tof_total, rel=1e-12
    )
    assert uq_parallel.cancellation_ratio == pytest.approx(
        uq_serial.cancellation_ratio, rel=1e-12
    )


def test_dynamic_observables_psd_ablation_and_ood_quarantine(
    tmp_path: Path,
) -> None:
    """Verify CN/GCN, SRO, Steinhardt, oxide, PSD Q, ablation, UQ."""
    # 1) Ordered L10 PdZn bilayer -> negative Warren-Cowley SRO
    slab = fcc111("Pd", size=(2, 2, 4), vacuum=10.0)
    syms = ["Zn" if i % 2 == 1 else "Pd" for i in range(len(slab))]
    slab.set_chemical_symbols(syms)
    cn, gcn = compute_coordination_and_gcn(slab, cutoff=3.1)
    assert len(cn) == len(slab) and max(gcn.values()) > 0.0
    seg = compute_segregation_fractions(slab, "Zn")
    assert 0.0 <= seg["surface"] <= 1.0
    sro = compute_warren_cowley_sro(slab, "Pd", "Zn", cutoff=3.1)
    assert -1.0 <= sro <= 1.0
    q4, q6 = compute_steinhardt_q4_q6(slab, cutoff=3.1)
    assert q4 > 0.0 and q6 > 0.0

    # 2) Oxide slow variables (surface/subsurface O; CO* excluded)
    ox_slab = fcc100("Pd", size=(2, 2, 3), vacuum=10.0)
    add_adsorbate(ox_slab, "O", 1.2, "hollow")  # surface O
    sub_o = Atoms("O", positions=[ox_slab.positions[-1] - [0.0, 0.0, 2.2]])
    ox_slab.extend(sub_o)  # subsurface O
    ox = compute_oxide_slow_variables(ox_slab, metal_symbols=("Pd",))
    assert ox.theta_ox > 0.0
    assert ox.s_ox == pytest.approx(0.5)

    # 3) Welch PSD & quality factor Q on sustained oscillation (period = 100 s)
    t_grid = np.linspace(0.0, 2000.0, 2001)
    y_osc = np.sin(
        2.0 * math.pi * t_grid / 100.0
    ) + 0.05 * np.random.default_rng(0).normal(size=t_grid.size)
    psd_diag = compute_welch_oscillation_q(t_grid, y_osc, n_uniform=1024)
    assert psd_diag.period_s == pytest.approx(100.0, rel=0.1)
    assert psd_diag.quality_factor_q > 3.0

    # 4) Observer & category ablation replay
    obs = DynamicEvolutionObserver(
        n_active_sites=4.0,
        solute_symbol="Zn",
        alloy_pair=("Pd", "Zn"),
        track_oxide=False,
        product_events={"co2_des": "CO2"},
    )
    obs.observe(step=0, time_s=0.0, atoms=slab)
    obs.observe(
        step=1, time_s=2.0, atoms=slab, rxn_key="co2_des", is_forward=True
    )
    summ = obs.summary()
    assert summ["product_tofs"]["CO2"] == pytest.approx(1.0 / 8.0)

    channels = {
        "S0": [
            ("rxn_fast", "S1", 10.0, "P_fast"),
            ("rxn_ox", "S0", 5.0, "P_ox"),
        ],
        "S1": [("rxn_back", "S0", 10.0, "")],
    }
    cats = {"rxn_fast": "metal", "rxn_back": "metal", "rxn_ox": "oxide"}
    full_rep = replay_with_category_ablation(
        channels, initial_state="S0", event_categories=cats, n_steps=200, seed=1
    )
    abl_rep = replay_with_category_ablation(
        channels,
        initial_state="S0",
        event_categories=cats,
        disabled_categories={"oxide"},
        n_steps=200,
        seed=1,
    )
    assert full_rep["rxn_counts"].get("rxn_ox", 0) > 0
    assert abl_rep["rxn_counts"].get("rxn_ox", 0) == 0

    # 5) UncertaintyConfig OOD quarantine writes ood_active_learning.xyz
    cfg_uq = Config(
        atoms=None,
        bonds=None,
        system=None,
        calculator=None,
        outputs=tmp_path.as_posix(),
        uncertainty=UncertaintyConfig(
            enabled=True,
            force_std_max_ev_a=0.20,
            energy_std_max_ev=0.10,
        ),
    )
    a_ood = Atoms("H2", positions=[[0, 0, 0], [0, 0, 1.0]])
    spc = SPC(a_ood, energy=-1.0, forces=np.zeros((2, 3)))
    spc.results["energy_std"] = 0.25
    spc.results["forces_std"] = np.array([[0.4, 0.0, 0.0], [0.0, 0.0, 0.0]])
    a_ood.calc = spc
    msg = _check_uncertainty_quarantine(cfg_uq, a_ood, label="test_ts")
    assert msg is not None and "quarantine" in msg.lower()
    assert (tmp_path / "ood_active_learning.xyz").exists()
