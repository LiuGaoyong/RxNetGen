"""Unit tests for MKM/UQ conservation, detailed balance, MCAMC, OOD, and PBC."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from ase import Atoms
from ase.build import bulk, fcc111
from ase.calculators.calculator import Calculator
from ase.calculators.emt import EMT
from ase.constraints import FixAtoms
from ase.io import read as ase_read
from graphatoms.system import Gas, System

from rxnetgen.analysis.export import (
    export_network_json,
    export_to_pykmclib,
)
from rxnetgen.analysis.kinetics_uq import (
    ElementaryStep,
    _decompose_anova,
    compute_campbell_drc_dsc,
    hierarchical_bayesian_variance_decomposition,
    solve_steady_state_mkm,
)
from rxnetgen.analysis.network_analysis import (
    RateTableRow,
    recalculate_rate_table,
)
from rxnetgen.config import Config, EventConfig, validate_config_options
from rxnetgen.network._metadata import MetaData, _MetaDataBasic
from rxnetgen.network._recorder import OldNewRecorder4Confidence
from rxnetgen.network._seed_bank import compute_l0_l1_min_dir_id
from rxnetgen.network._stopping import BatchPlateauRule
from rxnetgen.network._superbasin import (
    _AtomsDeltaPatch,
    _extract_atoms_fixed_indices,
    _extract_atoms_serializable_info,
    _MCAMCAnchor,
    canonical_site_signature,
    sample_phase_type_escape_time,
    state_key_for_superbasin,
)
from rxnetgen.parallel import mpi_world_size_hint
from rxnetgen.reaction._geometry_apply import _unwrap_adsorbate_positions_from_p
from rxnetgen.reaction._graph_ops import _orthogonal_rmsd
from rxnetgen.reaction.reaction import ReactionER
from rxnetgen.reaction.xxsorption import (
    STANDARD_PRESSURE_PA,
    ActivatedAdsorption,
    _gas_ideal_free_energy,
)
from rxnetgen.runner.common._dimer_search import (
    _check_uncertainty_quarantine,
    _extract_uq_metrics,
)
from rxnetgen.runner.common._substrate import (
    SubstratePolicy,
    apply_substrate_policy_to_atoms,
    infer_n_clean_substrate,
)
from rxnetgen.utils.adsorption import _sampling_from_ladder_compat
from rxnetgen.utils.aseqhull import get_voronoi_edge_positions
from rxnetgen.utils.asetools import _attach_spc_preserving_uq, _is_neb_like
from rxnetgen.utils.saddle_search import _eval_energy_forces


class _MockUQCalculator(Calculator):
    """Minimal deterministic calculator emitting custom UQ uncertainty keys."""

    implemented_properties = ["energy", "forces"]

    def __init__(self, e_std: float = 0.42, f_std: float = 0.85) -> None:
        super().__init__()
        self._e_std = float(e_std)
        self._f_std = float(f_std)

    def calculate(
        self,
        atoms: Atoms | None = None,
        properties: list[str] | None = None,
        system_changes: list[str] | None = None,
    ) -> None:
        del properties, system_changes
        assert atoms is not None
        self.results = {
            "energy": -1.25,
            "forces": np.zeros((len(atoms), 3), dtype=float),
            "energy_std": self._e_std,
            "forces_std": np.full((len(atoms), 3), self._f_std, dtype=float),
        }


def test_stiff_poisoned_mkm_converges_and_gives_positive_drc() -> None:
    """Stiff poisoned surface reaches exact coverage and valid Campbell DRC."""
    # Fast quasi-equilibrated strong adsorption + slow irreversible reaction
    steps = [
        ElementaryStep(
            name="ads_A",
            reactants={"*": 1},
            products={"A*": 1},
            k_fwd=1.0e10,
            k_rev=1.0e-2,
            reaction_class="adsorption",
        ),
        ElementaryStep(
            name="rxn_P",
            reactants={"A*": 1},
            products={"*": 1},
            k_fwd=1.0e-5,
            k_rev=0.0,
            gas_products={"P": 1},
            reaction_class="surface",
        ),
    ]
    res = solve_steady_state_mkm(["*", "A*"], steps, t_max=1e12)
    assert res.converged
    # Analytical steady state: theta_* = (k_rev1 + k_fwd2) / (k_fwd1 + ...)
    expected_star = (1.0e-2 + 1.0e-5) / (1.0e10 + 1.0e-2 + 1.0e-5)
    assert math.isclose(
        res.coverages["*"], expected_star, rel_tol=1e-4, abs_tol=1e-18
    )
    assert math.isclose(res.coverages["A*"], 1.0 - expected_star, rel_tol=1e-8)

    sens = compute_campbell_drc_dsc(
        ["*", "A*"], steps, target_product="P", t_max=1e12
    )
    # Slow surface step controls the rate (DRC ~ +1); quasi-equilibrated ads ~ 0
    assert abs(sens.drc["rxn_P"] - 1.0) < 1e-2
    assert abs(sens.drc["ads_A"]) < 1e-2


def test_bidentate_and_dual_site_mkm_preserve_exact_conservation() -> None:
    """Bidentate 2* <-> A** and dual-site pools preserve exact invariants."""
    # Bidentate: 2 * <-> A** (invariant: theta_* + 2 * theta_A** = 1.0)
    bidentate = [
        ElementaryStep(
            name="bi_ads",
            reactants={"*": 2},
            products={"A**": 1},
            k_fwd=100.0,
            k_rev=1.0,
        ),
    ]
    res_bi = solve_steady_state_mkm(
        ["*", "A**"],
        bidentate,
        initial_coverages={"*": 1.0, "A**": 0.0},
    )
    assert res_bi.converged
    site_sum = res_bi.coverages["*"] + 2.0 * res_bi.coverages["A**"]
    assert math.isclose(site_sum, 1.0, rel_tol=1e-9, abs_tol=1e-9)
    # Analytical: 100 * x^2 = (1 - x) / 2  => 200 x^2 + x - 1 = 0
    x_exact = (-1.0 + math.sqrt(1.0 + 800.0)) / 400.0
    assert math.isclose(res_bi.coverages["*"], x_exact, rel_tol=1e-6)

    # Dual-site pool: *1 + A*1 = 1.0 AND *2 + B*2 = 1.0 (sum of coverages = 2.0)
    dual = [
        ElementaryStep(
            name="s1_ads",
            reactants={"*1": 1},
            products={"A*1": 1},
            k_fwd=10.0,
            k_rev=10.0,
        ),
        ElementaryStep(
            name="s2_ads",
            reactants={"*2": 1},
            products={"B*2": 1},
            k_fwd=30.0,
            k_rev=10.0,
        ),
        ElementaryStep(
            name="couple",
            reactants={"A*1": 1, "B*2": 1},
            products={"*1": 1, "*2": 1},
            k_fwd=1.0e-3,
            k_rev=0.0,
            gas_products={"AB": 1},
        ),
    ]
    res_dual = solve_steady_state_mkm(
        ["*1", "A*1", "*2", "B*2"],
        dual,
        initial_coverages={"*1": 1.0, "A*1": 0.0, "*2": 1.0, "B*2": 0.0},
    )
    assert res_dual.converged
    pool1 = res_dual.coverages["*1"] + res_dual.coverages["A*1"]
    pool2 = res_dual.coverages["*2"] + res_dual.coverages["B*2"]
    assert math.isclose(pool1, 1.0, rel_tol=1e-9)
    assert math.isclose(pool2, 1.0, rel_tol=1e-9)
    # Expected TOF ~ 1e-3 * 0.5 * 0.75 = 3.75e-4 (not shrunk 4x by renorm!)
    assert math.isclose(res_dual.product_tofs["AB"], 3.75e-4, rel_tol=2e-2)


def test_random_effects_anova_unbiased_and_uq_masks_zero_tofs() -> None:
    """Random-effects ANOVA removes bias and masks non-positive TOFs."""
    rng = np.random.default_rng(12345)
    # Pure event-level noise (true class variance = 0)
    arr = rng.normal(loc=2.0, scale=0.8, size=(60, 4))
    mean_v, var_tot, var_cls, var_ev = _decompose_anova(arr)
    assert math.isfinite(mean_v)
    assert var_tot > 0.0
    assert var_ev > 0.4
    # Unbiased random-effects estimator stays near zero (not sigma^2/4 ~ 0.16)
    assert var_cls < 0.08

    # Inject a NaN sample: valid samples still give finite variance
    arr_nan = arr.copy()
    arr_nan[0, 0] = float("nan")
    _, var_tot_nan, _, _ = _decompose_anova(arr_nan)
    assert math.isfinite(var_tot_nan) and var_tot_nan < 5.0

    # Hierarchical UQ forwards t_max cleanly
    steps = [
        ElementaryStep(
            name="r1",
            reactants={"*": 1},
            products={"A*": 1},
            k_fwd=10.0,
            k_rev=1.0,
            reaction_class="ads",
        ),
        ElementaryStep(
            name="r2a",
            reactants={"A*": 1},
            products={"*": 1},
            k_fwd=2.0,
            k_rev=0.0,
            gas_products={"PA": 1},
            reaction_class="rxn_a",
        ),
        ElementaryStep(
            name="r2b",
            reactants={"A*": 1},
            products={"*": 1},
            k_fwd=1.0,
            k_rev=0.0,
            gas_products={"PB": 1},
            reaction_class="rxn_b",
        ),
    ]
    uq = hierarchical_bayesian_variance_decomposition(
        ["*", "A*"],
        steps,
        product_a="PA",
        product_b="PB",
        temperature=500.0,
        sigma_class_ev=0.0,
        sigma_event_ev=0.05,
        n_class_draws=8,
        n_event_draws=4,
        seed=7,
        t_max=1e8,
        workers=1,
    )
    assert math.isfinite(uq.var_log_tof_total)
    assert uq.var_log_tof_total < 50.0


def test_export_sanitizes_infinity_wildcards_and_zero_pressure(
    tmp_path: Path,
) -> None:
    """JSON/pykmclib export avoids NaN/Inf, wildcard '*', and self-flips."""
    rows = [
        RateTableRow(
            rxn_key="rxn_barrierless",
            key_r="Cu4-topoA-pos1",
            key_p="Cu4H2-topoB-pos2",
            has_gas=True,
            gas_key="H2",
            temperature=500.0,
            pressure_pa=0.0,
            ea_fwd_ev=float("inf"),
            ea_rev_ev=0.8,
            dg_ev=-0.5,
            rate_fwd_s1=1.5e6,
            rate_rev_s1=2.0e2,
            k_eq=1.0e3,
        ),
        RateTableRow(
            rxn_key="rxn_self_flip",
            key_r="Cu4-topoA-pos1",
            key_p="Cu4-topoA-pos9",
            has_gas=False,
            gas_key=None,
            temperature=500.0,
            pressure_pa=101325.0,
            ea_fwd_ev=0.4,
            ea_rev_ev=0.4,
            dg_ev=0.0,
            rate_fwd_s1=1.0e5,
            rate_rev_s1=1.0e5,
            k_eq=1.0,
        ),
    ]

    class _FakeAdsorptionEv:
        def __init__(self, rxn_key: str) -> None:
            self.rxn_key = rxn_key
            self.G = type(
                "_G",
                (),
                {"get_key_for_metadata": lambda s: "H2", "smiles": "H2"},
            )()
            self.R = type(
                "_R",
                (),
                {
                    "get_key_for_metadata": lambda s: "Cu4-topoA-pos1",
                    "__len__": lambda s: 4,
                },
            )()
            self.P = type(
                "_P",
                (),
                {
                    "get_key_for_metadata": lambda s: "Cu4H2-topoB-pos2",
                    "__len__": lambda s: 6,
                },
            )()

        def get_Ea(self, temp: float, **kwargs: Any) -> float:
            del temp, kwargs
            return float("inf")

        def get_dE(
            self, temp: float, *, pressure: float, **kwargs: Any
        ) -> float:
            del temp, kwargs
            if pressure <= 0.0:
                raise ValueError("pressure must be positive")
            return -0.5

        def get_rate(self, temp: float, **kwargs: Any) -> float:
            del temp, kwargs
            return 1.5e6

        @property
        def reversed(self) -> Any:
            return self

    class _FakeNetForExport:
        def __init__(self) -> None:
            tbl = type("_T", (), {"key_rxn": ["rxn_barrierless"]})()
            self.metadata = type("_M", (), {"table": tbl})()

        def read_event(self, key: str) -> Any:
            assert key == "rxn_barrierless"
            info = type(
                "_Info",
                (),
                {
                    "key_r": "Cu4-topoA-pos1",
                    "key_p": "Cu4H2-topoB-pos2",
                    "key_g": "H2",
                },
            )()
            return info, _FakeAdsorptionEv(key)

    json_path = export_network_json(
        _FakeNetForExport(),  # type: ignore[arg-type]
        tmp_path / "net.json",
        temperature=500.0,
        pressures={"H2": 0.0},
        group_by_topology=True,
    )
    text = json_path.read_text(encoding="utf-8")
    assert "Infinity" not in text and "NaN" not in text
    parsed = json.loads(text)
    assert len(parsed["states"]) == 2
    assert parsed["events"][0]["ea_fwd_ev"] is None

    bundle = export_to_pykmclib(
        rows,
        tmp_path / "kmc_bundle",
        temperature=500.0,
        pressures={"H2": 0.0},
        state_labels={"Cu4-topoA": "*", "Cu4H2-topoB": "H*"},
        group_by_topology=True,
    )
    mech = json.loads(bundle["reactions_json"].read_text(encoding="utf-8"))
    # "*" wildcard must be sanitized so pykmclib does not treat it as wildcard
    assert "*" not in mech["possible_types"]
    assert "empty" in mech["possible_types"]
    # Self-flip (Cu4-topoA-pos1 -> Cu4-topoA-pos9 grouped to Cu4-topoA) skipped
    assert len(mech["processes"]) == 2
    for proc in mech["processes"]:
        assert proc["elements_before"] != proc["elements_after"]


def test_zero_pressure_recalculate_rate_table_no_math_domain_error() -> None:
    """Zero product pressure scales adsorption rate to 0 without ValueError."""

    class _FakeAdsorption:
        def __init__(self) -> None:
            self.G = type(
                "_G",
                (),
                {"get_key_for_metadata": lambda s: "H2", "smiles": "H2"},
            )()
            self.R = type(
                "_R",
                (),
                {
                    "get_key_for_metadata": lambda s: "S0",
                    "__len__": lambda s: 4,
                },
            )()
            self.P = type(
                "_P",
                (),
                {
                    "get_key_for_metadata": lambda s: "S1",
                    "__len__": lambda s: 6,
                },
            )()

        def get_Ea(self, temp: float, **kwargs: Any) -> float:
            del temp, kwargs
            return 0.0

        def get_dE(
            self, temp: float, *, pressure: float, **kwargs: Any
        ) -> float:
            del temp, kwargs
            if pressure <= 0.0:
                raise ValueError("pressure must be positive")
            return -0.2

        def get_rate(self, temp: float, **kwargs: Any) -> float:
            del temp, kwargs
            return 1.0e3  # 1/(s*Pa)

        @property
        def reversed(self) -> Any:
            return self

    class _FakeNet:
        def __init__(self) -> None:
            tbl = type("_T", (), {"key_rxn": ["ev_ads"]})()
            self.metadata = type("_M", (), {"table": tbl})()

        def read_event(self, key: str) -> Any:
            assert key == "ev_ads"
            info = type("_Info", (), {"key_r": "S0", "key_p": "S1"})()
            return info, _FakeAdsorption()

    rows = recalculate_rate_table(
        _FakeNet(),  # type: ignore[arg-type]
        temperature=450.0,
        pressures={"H2": 0.0},
    )
    assert len(rows) == 1
    assert rows[0].rate_fwd_s1 == 0.0
    assert math.isfinite(rows[0].dg_ev)


def test_activated_adsorption_and_er_detailed_balance_vineyard() -> None:
    """ActivatedAdsorption & ReactionER obey detailed balance under vineyard."""
    gas_atoms = Atoms("CO", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 1.13]])
    gas = Gas.from_ase(gas_atoms).update_energetics(
        energy=-10.0,
        fmax=0.0,
        frequencies=np.array([2100.0]),
    )
    r_atoms = Atoms("Pd2", positions=[[0.0, 0.0, 0.0], [2.7, 0.0, 0.0]])
    t_atoms = Atoms(
        "Pd2CO",
        positions=[
            [0.0, 0.0, 0.0],
            [2.7, 0.0, 0.0],
            [1.35, 0.0, 2.4],
            [1.35, 0.0, 3.55],
        ],
    )
    p_atoms = Atoms(
        "Pd2CO",
        positions=[
            [0.0, 0.0, 0.0],
            [2.7, 0.0, 0.0],
            [1.35, 0.0, 1.8],
            [1.35, 0.0, 2.95],
        ],
    )
    r_g = System.from_ase(r_atoms).update_energetics(
        energy=-20.0,
        fmax=0.0,
        frequencies=np.array([150.0, 200.0, 250.0]),
    )
    t_g = System.from_ase(t_atoms).update_energetics(
        energy=-29.5,
        fmax=0.0,
        frequencies=np.array([-180.0, 140.0, 210.0, 260.0, 380.0, 2050.0]),
    )
    p_g = System.from_ase(p_atoms).update_energetics(
        energy=-31.0,
        fmax=0.0,
        frequencies=np.array([155.0, 205.0, 255.0, 350.0, 420.0, 2080.0]),
    )
    temp = 500.0
    p0 = STANDARD_PRESSURE_PA
    kbt = 8.617333262e-5 * temp

    ads = ActivatedAdsorption(R=r_g, T=t_g, G=gas, P=p_g, check_frequency=False)
    rev_er = ReactionER(
        R=p_g,
        T=t_g,
        G=gas,
        P=r_g,
        is_gas_uptake=False,
        check_frequency=False,
    )
    for mode in ("harmonic_tst", "vineyard"):
        k_fwd = ads.get_rate(temp, pressure=p0, prefactor_mode=mode) * p0
        k_rev = rev_er.get_rate(temp, pressure=p0, prefactor_mode=mode)
        dg = ads.get_dE(temp, pressure=p0, prefactor_mode=mode)
        k_eq = math.exp(-dg / kbt)
        assert math.isclose(k_fwd / k_rev, k_eq, rel_tol=1e-6)


def test_gas_ideal_free_energy_uses_spin_symmetry_and_periodic_unwrap() -> None:
    """Periodic O2 wrapped across boundary yields exact unwrapped G_gas."""
    cell = np.diag([10.0, 10.0, 10.0])
    # Place O2 intact vs split across x-PBC boundary
    o2_intact = Atoms(
        "O2",
        positions=[[5.0, 5.0, 5.0], [6.21, 5.0, 5.0]],
        cell=cell,
        pbc=True,
    )
    o2_split = Atoms(
        "O2",
        positions=[[0.1, 5.0, 5.0], [8.89, 5.0, 5.0]],
        cell=cell,
        pbc=True,
    )
    g_intact = Gas.from_ase(o2_intact).update_energetics(
        energy=-9.8, fmax=0.0, frequencies=None
    )
    g_split = Gas.from_ase(o2_split).update_energetics(
        energy=-9.8, fmax=0.0, frequencies=None
    )
    g1 = _gas_ideal_free_energy(
        g_intact,
        temperature=500.0,
        pressure=STANDARD_PRESSURE_PA,
        include_vibrations=False,
    )
    g2 = _gas_ideal_free_energy(
        g_split,
        temperature=500.0,
        pressure=STANDARD_PRESSURE_PA,
        include_vibrations=False,
    )
    assert math.isclose(g1, g2, abs_tol=1e-6)


def test_periodic_adsorbate_unwrap_keeps_intact_bond_across_boundary() -> None:
    """BFS spanning-tree MIC unwrapping prevents adsorbate tearing."""
    slab = fcc111("Cu", size=(2, 2, 1), vacuum=8.0)
    slab.pbc = (True, True, False)
    n_r = len(slab)
    # Place CO molecule split across the x periodic boundary above atom 0
    cell_x = slab.cell[0]
    p_atoms = slab.copy()
    c_pos = slab.positions[0] + np.array([0.0, 0.0, 1.9])
    o_pos = c_pos + np.array([0.0, 0.0, 1.15]) + cell_x  # wrapped image!
    p_atoms += Atoms("CO", positions=[c_pos, o_pos])
    p_sys = System.from_ase(p_atoms)
    ads_pos = _unwrap_adsorbate_positions_from_p(
        p_sys, n_r, slab.positions, np.zeros_like(slab.positions)
    )
    co_dist = float(np.linalg.norm(ads_pos[1] - ads_pos[0]))
    assert math.isclose(co_dist, 1.15, abs_tol=1e-4)


def test_pdzn_msr_examples_use_methanol_and_water_gas_keys() -> None:
    """PdZn-MSR example YAML files specify CH3OH and H2O (not CO and O)."""
    repo_root = Path(__file__).resolve().parents[2]
    for sub in ("otfkmc", "rxngen"):
        cfg_path = repo_root / "examples" / "PdZn-MSR" / sub / "run.yaml"
        raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        gases = dict(raw["event"]["gas_sticking"])
        assert "CH3OH" in gases and "H2O" in gases
        assert "CO" not in gases and "O" not in gases


def test_mcamc_coset_signature_wrap_invariance_stiffness_and_delta_patch() -> (
    None
):
    """MCAMC signature, periodic key, stiffness fallback, and delta patch."""
    # Distinct ordered rows on the same unordered atom set stay distinct!
    sig_a = canonical_site_signature(np.array([[1, 2, 3], [2, 1, 3]]))
    sig_b = canonical_site_signature(np.array([[3, 2, 1]]))
    assert sig_a == "1,2,3"
    assert sig_b == "3,2,1"
    assert sig_a != sig_b

    # Periodic state_key_for_superbasin invariant under lattice vector shift
    slab1 = fcc111("Cu", size=(2, 2, 1), vacuum=6.0)
    slab1.pbc = (True, True, False)
    slab2 = slab1.copy()
    slab2.positions[0] += slab2.cell[0]
    s1 = System.from_ase(slab1)
    s2 = System.from_ase(slab2)
    k1 = state_key_for_superbasin(s1, include_geometry=True)
    k2 = state_key_for_superbasin(s2, include_geometry=True)
    assert k1 == k2

    # Stiff absorbing Q matrix (stiffness > 1e6) falls back to finite exp
    Q = np.array([[-1e9, 1e9], [1e9, -1e9 - 1.0]], dtype=float)
    dt = sample_phase_type_escape_time(Q, 0, mean_escape_time=2.0, u=0.5)
    assert math.isfinite(dt) and dt > 0.0
    assert math.isclose(dt, -2.0 * math.log(0.5), rel_tol=1e-6)

    # _AtomsDeltaPatch roundtrips FixAtoms & info tags
    slab1.set_constraint(FixAtoms(indices=[0, 1]))
    slab1.info["n_clean_substrate"] = 4
    anchor = _MCAMCAnchor(
        numbers=slab1.numbers.copy(),
        cell=np.asarray(slab1.cell.array, dtype=float),
        pbc=np.asarray(slab1.pbc, dtype=bool),
        base_positions=slab1.positions.copy(),
        fixed_indices=_extract_atoms_fixed_indices(slab1),
        info=_extract_atoms_serializable_info(slab1),
    )
    patch = _AtomsDeltaPatch(
        anchor_key="a0",
        changed_indices=np.array([2], dtype=np.int32),
        new_positions=slab1.positions[2:3] + np.array([[0.0, 0.0, 0.1]]),
    )
    rec = patch.reconstruct(anchor)
    assert rec.info.get("n_clean_substrate") == 4
    assert any(
        isinstance(c, FixAtoms) and set(c.get_indices().tolist()) == {0, 1}
        for c in rec.constraints
    )


def test_bkl_solver_stopping_and_seed_bank_guards() -> None:
    """BKL validates NaN/zero rates; BatchPlateau requires >= 1 success."""
    # Build minimal MetaData with a zero-rate and positive-rate channel
    meta = MetaData(basic=_MetaDataBasic.from_config(EventConfig()))
    meta.table.key_rxn.extend(["rxn_zero", "rxn_pos", "rxn_nan"])
    meta.table.key_r.extend(["r0", "r0", "r0"])
    meta.table.key_g.extend([None, None, None])
    meta.table.key_t.extend(["t0", "t1", "t2"])
    meta.table.key_p.extend(["p0", "p1", "p2"])
    meta.table.Ea_forword.extend([0.5, 0.5, 0.5])
    meta.table.Ea_reversed.extend([0.5, 0.5, 0.5])
    meta.table.rate_forword.extend([0.0, 5.0, float("nan")])
    meta.table.rate_reversed.extend([0.0, 1.0, 1.0])
    meta.table.for_cluster.extend(["c0", "c0", "c0"])
    meta.table.for_system.extend(["s0", "s0", "s0"])
    meta.table.count.extend([1, 1, 1])
    meta.table.dE.extend([0.0, 0.0, 0.0])

    # NaN rate raises ValueError
    with pytest.raises(ValueError, match="finite"):
        meta.bkl_solver(
            {("rxn_pos", True): 1, ("rxn_nan", True): 1},
        )
    # Zero rates are never selected
    rng = np.random.default_rng(42)
    for _ in range(30):
        _, chosen_rxn, is_fwd, dt, rtot = meta.bkl_solver(
            {("rxn_zero", True): 1, ("rxn_pos", True): 1},
            rng=rng,
        )
        assert chosen_rxn == "rxn_pos" and is_fwd and rtot == 5.0 and dt > 0.0

    # BatchPlateauRule does NOT stop on all-fail zero-success batches
    rec = OldNewRecorder4Confidence()
    for _ in range(3):
        rec.fail += 8
        rec.record_batch_summary(0)
    rule = BatchPlateauRule(batch_size=8, plateau_batches=2, min_batches=2)
    assert not rule.should_stop(rec)

    # compute_l0_l1_min_dir_id accounts for interleaved L3 slots
    slab = fcc111("Cu", size=(2, 2, 1), vacuum=6.0)
    sys_g = System.from_ase(slab)
    min_dir = compute_l0_l1_min_dir_id(sys_g, gauss_ratio=0.25)
    assert min_dir > 0


def test_substrate_policy_o3_reflection_and_ood_quarantine(
    tmp_path: Path,
) -> None:
    """Substrate inference, O(3) reflection alignment, and OOD quarantine."""
    slab = fcc111("Cu", size=(2, 2, 2), vacuum=8.0)
    slab.set_constraint(FixAtoms(indices=list(range(8))))
    slab.info["n_clean_substrate"] = 8
    cfg = Config(outputs=tmp_path.as_posix())
    cfg.substrate.fix_mode = "all"
    pol = SubstratePolicy.from_config(cfg)
    assert infer_n_clean_substrate(slab, policy=pol) == 8
    assert pol.fixed_mask_for_atoms(slab).all()

    # Mirror-reflected chiral 3D motif aligns with 0 RMSD under O(3)
    p = np.array(
        [[0.0, 0.0, 0.0], [1.2, 0.0, 0.0], [0.2, 1.1, 0.0], [0.3, 0.2, 0.9]]
    )
    q_mirror = p.copy()
    q_mirror[:, 0] *= -1.0
    _, rmsd_o3 = _orthogonal_rmsd(p, q_mirror, allow_reflection=True)
    _, rmsd_so3 = _orthogonal_rmsd(p, q_mirror, allow_reflection=False)
    assert rmsd_o3 < 1e-10
    assert rmsd_so3 > 0.2

    # _attach_spc_preserving_uq stores UQ keys in atoms.info without crashing
    mock_calc = _MockUQCalculator(e_std=0.42, f_std=0.85)
    mol = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]])
    mol.calc = mock_calc
    _ = mol.get_potential_energy()
    _ = mol.get_forces()
    snap = mol.copy()
    _attach_spc_preserving_uq(snap, mock_calc.results)
    assert math.isclose(float(snap.info["energy_std"]), 0.42)
    assert snap.calc is not None and "energy_std" not in snap.calc.results

    # _is_neb_like recognizes duck-typed BatchedNEB objects
    fake_batched_neb = type(
        "_FakeBatchedNEB",
        (),
        {"images": [mol], "get_forces": lambda self: np.zeros((2, 3))},
    )()
    assert _is_neb_like(fake_batched_neb)
    assert not _is_neb_like(mol)

    # _eval_energy_forces records exact point UQ into atoms.info
    mol2 = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]])
    e_val, _ = _eval_energy_forces(mol2, mock_calc)
    assert math.isclose(e_val, -1.25)
    e_std, f_std = _extract_uq_metrics(mol2, mock_calc)
    assert math.isclose(e_std, 0.42)
    assert f_std > 0.8

    # Quarantine writes OOD structure atomically
    cfg.uncertainty.enabled = True
    cfg.uncertainty.energy_std_max_ev = 0.15
    cfg.uncertainty.force_std_max_ev_a = 0.35
    msg = _check_uncertainty_quarantine(
        cfg, mol2, label="ts_test", calc=mock_calc
    )
    assert msg is not None and "quarantine" in msg
    q_file = tmp_path / "ood_active_learning.xyz"
    assert q_file.exists()
    frames = ase_read(q_file.as_posix(), index=":")
    assert len(frames) == 1


def test_periodic_voronoi_mpi_hint_ladder_and_config_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Periodic 3x3x3 Voronoi symmetry, MPI hint guard, ladder, and config."""
    # FCC bulk primitive cell yields symmetric Voronoi edges (no boundary loss)
    fcc = bulk("Cu", "fcc", a=3.6, cubic=True)
    specs = get_voronoi_edge_positions(fcc, index=0)
    assert len(specs) > 0
    # All returned keys have form "idx-x1,y1,z1>x2,y2,z2" without unstable -k
    for key, _, _ in specs:
        assert key.startswith("0-") and ">" in key
        left, right = key[2:].split(">", 1)
        assert len(left.split(",")) == 3
        assert len(right.split(",")) == 3

    # Raw SLURM_NTASKS without MPI rank env does NOT trigger MPI world size > 1
    monkeypatch.delenv("OMPI_COMM_WORLD_SIZE", raising=False)
    monkeypatch.delenv("PMI_SIZE", raising=False)
    monkeypatch.delenv("PMIX_SIZE", raising=False)
    monkeypatch.delenv("MV2_COMM_WORLD_SIZE", raising=False)
    monkeypatch.delenv("SLURM_STEP_NUM_TASKS", raising=False)
    monkeypatch.setenv("SLURM_NTASKS", "16")
    assert mpi_world_size_hint() <= 1

    # Invalid ladder angle <= 0 raises ValueError
    with pytest.raises(ValueError):
        _sampling_from_ladder_compat(0.0)
    with pytest.raises(ValueError):
        _sampling_from_ladder_compat(-10.0)

    # Config validation rejects invalid modern section options
    bad_cfg = Config()
    bad_cfg.substrate.fix_mode = "z_below"
    bad_cfg.substrate.fix_z_below = None
    with pytest.raises(ValueError, match="fix_z_below"):
        validate_config_options(bad_cfg)

    bad_cfg2 = Config()
    bad_cfg2.uncertainty.force_std_max_ev_a = -0.1
    with pytest.raises(ValueError, match="force_std_max_ev_a"):
        validate_config_options(bad_cfg2)


def test_apply_substrate_policy_preserves_adsorbate_freedom() -> None:
    """apply_substrate_policy_to_atoms freezes substrate, keeps ads free."""
    slab = fcc111("Cu", size=(2, 2, 1), vacuum=8.0)
    slab += Atoms(
        "O", positions=[slab.positions[0] + np.array([0.0, 0.0, 1.8])]
    )
    slab.info["n_clean_substrate"] = 4
    cfg = Config()
    cfg.substrate.fix_mode = "all"
    cfg.substrate.n_clean_substrate = 4
    out = apply_substrate_policy_to_atoms(cfg, slab)
    fixed = set()
    for con in out.constraints:
        if isinstance(con, FixAtoms):
            fixed.update(con.get_indices().tolist())
    assert fixed == {0, 1, 2, 3}
    assert 4 not in fixed
    # Attach EMT to confirm calculator works cleanly with FixAtoms
    out.calc = EMT()
    assert math.isfinite(float(out.get_potential_energy()))


def test_bkl_aut_cache_skips_ts_reads_and_disconnected_spanning_tree(
    tmp_path: Path,
) -> None:
    """BKL aut cache avoids db_ts re-reads; disconnected tree has p >= 0."""
    from graphatoms.system import SysGraph
    from rxnetgen.network import ReactionNetwork
    from rxnetgen.reaction import Reaction
    from rxnetgen.reaction._graph_ops import (
        _pattern_spanning_edges,
        _unwrap_coords_along_tree,
        _unwrap_coords_batch_along_tree,
    )
    from rxnetgen.runner.common._matching import (
        compute_apply_chunk,
        compute_bkl_nmatched_override,
    )

    # Disconnected two-component graph must never emit parent == -1.
    two_comp = Atoms(
        "C2O2",
        positions=[
            [0.0, 0.0, 0.0],
            [1.15, 0.0, 0.0],
            [8.0, 8.0, 0.0],
            [9.15, 8.0, 0.0],
        ],
        cell=[15.0, 15.0, 15.0],
        pbc=True,
    )
    sg = SysGraph.from_ase(two_comp)
    edges = _pattern_spanning_edges(sg)
    assert len(edges) == len(sg) - 1
    assert all(p >= 0 and c > 0 for p, c in edges)

    # Batch unwrapping matches single-row unwrapping across periodic rows.
    rng = np.random.default_rng(3)
    batch_coords = two_comp.positions[None, :, :] + rng.uniform(
        -0.1, 0.1, size=(12, 4, 3)
    )
    batch_coords[:, 1, 0] += 15.0  # wrap atom 1 across x boundary
    u_batch = _unwrap_coords_batch_along_tree(
        batch_coords, edges, two_comp.cell, two_comp.pbc
    )
    for idx in range(len(batch_coords)):
        u_one = _unwrap_coords_along_tree(
            batch_coords[idx], edges, two_comp.cell, two_comp.pbc
        )
        assert np.allclose(u_batch[idx], u_one, atol=1e-12)

    # BKL aut cache hits without re-reading db_ts across repeated steps.
    slab = fcc111("Cu", size=(3, 3, 2), vacuum=8.0)
    slab.pbc = (True, True, False)
    ads_pos = slab.positions[-1] + np.array([0.0, 0.0, 1.9])
    slab_c = slab.copy() + Atoms("C", positions=[ads_pos])
    sys_s = System.from_ase(slab_c, parse_atoms_is_outer_or_not=True)
    cl_idx = np.append(
        np.argsort(np.linalg.norm(slab_c.positions[:-1] - ads_pos, axis=1))[:4],
        len(slab_c) - 1,
    )
    r_g = SysGraph.from_ase(slab_c[cl_idx]).update_energetics(
        energy=-10.0, fmax=0.01, frequencies=np.array([100.0, 200.0])
    )
    p_at = slab_c.copy()
    p_at.positions[-1, 0] += 0.25
    p_g = SysGraph.from_ase(p_at[cl_idx]).update_energetics(
        energy=-10.1, fmax=0.01, frequencies=np.array([110.0, 210.0])
    )
    t_at = slab_c.copy()
    t_at.positions[-1, 0] += 0.12
    t_g = SysGraph.from_ase(t_at[cl_idx]).update_energetics(
        energy=-9.6, fmax=0.01, frequencies=np.array([-150.0, 200.0])
    )
    net = ReactionNetwork(path=tmp_path / "net", restart=False)
    rxn = Reaction(R=r_g, P=p_g, T=t_g)
    net.write_event(rxn, for_cluster="c0", for_system="s0")
    rk = rxn.hash
    mm = cl_idx.astype(np.int32).reshape(1, -1)
    orig_read = net.read_sysgraph
    ts_reads = [0]

    def _counted_read(key: str, db_name: str, *a: Any, **kw: Any) -> Any:
        if db_name == "ts":
            ts_reads[0] += 1
        return orig_read(key, db_name, *a, **kw)

    net.read_sysgraph = _counted_read  # type: ignore[method-assign]
    c1 = compute_bkl_nmatched_override(net, {(rk, True): mm})
    assert ts_reads[0] == 1
    c2 = compute_bkl_nmatched_override(net, {(rk, True): mm})
    assert ts_reads[0] == 1
    assert c1 == c2

    # Incremental compute_apply_chunk matches full System.from_ase topology.
    cfg = Config()
    cfg.bonds = {"method": "raw"}  # type: ignore[assignment]
    _, payload = net.read_event_for_apply(rk)
    res_chunk = compute_apply_chunk(
        cfg,
        sys_s,
        [(rk, True, mm)],
        {rk: payload},
        {rk: 0.0},
        raise_when_fail=True,
        parse_new_system=True,
    )
    out_sys = res_chunk[0][2]
    assert isinstance(out_sys, System)
    ref_sys = System.from_ase(
        out_sys.to_ase(exclude_bond_attributes=True),
        parse_bonds={"method": "raw"},
        parse_atoms_is_outer_or_not=True,
    )
    assert len(out_sys) == len(ref_sys)
    assert out_sys.pair is not None and ref_sys.pair is not None
    assert len(out_sys.pair) == len(ref_sys.pair)


def test_tunneling_kappa_low_temperature_bell_and_eckart_logspace() -> None:
    """Low-T Bell and Eckart remain finite, symmetric, and overflow-free."""
    from rxnetgen.reaction import compute_tunneling_kappa

    # Classical barrier at very low T (30 K): Bell must not falsely blow up.
    k_bell_low = compute_tunneling_kappa(
        50.0, 30.0, mode="bell", ea_fwd_ev=2.0, ea_rev_ev=2.0
    )
    assert math.isfinite(k_bell_low)
    assert 1.0 <= k_bell_low < 10.0

    # Deep low-T tunneling (20 K): both Bell & Eckart stay finite and symmetric.
    for mode in ("bell", "eckart"):
        kf = compute_tunneling_kappa(
            1500.0, 20.0, mode=mode, ea_fwd_ev=1.5, ea_rev_ev=0.8
        )
        kr = compute_tunneling_kappa(
            1500.0, 20.0, mode=mode, ea_fwd_ev=0.8, ea_rev_ev=1.5
        )
        assert math.isfinite(kf) and kf >= 1.0
        assert math.isclose(kf, kr, rel_tol=1e-12)


def test_dynamics_zoh_welch_fwhm_and_stepped_oxide_local_z() -> None:
    """Welch ZOH+interpolated FWHM and local-z subsurface O on stepped slab."""
    from rxnetgen.analysis.dynamics import (
        compute_oxide_slow_variables,
        compute_welch_oscillation_q,
    )

    # Non-uniform jump times with a 50 s square-wave oscillation
    jump_t = np.sort(
        np.concatenate(
            [np.arange(0.0, 1000.0, 25.0), np.arange(0.0, 1000.0, 25.0) + 1.5]
        )
    )
    jump_y = np.where(((jump_t // 25.0) % 2) == 0, 1.0, 0.0)
    diag = compute_welch_oscillation_q(jump_t, jump_y, n_uniform=1024)
    assert math.isfinite(diag.quality_factor_q) and diag.quality_factor_q > 2.0
    assert diag.period_s == pytest.approx(50.0, rel=0.1)

    # Stepped slab: upper terrace z=14 (x<=5.4), lower terrace z=11.5 (x>=8.1)
    pts: list[list[float]] = []
    for x in (0.0, 2.7, 5.4):
        for y in (0.0, 2.7):
            pts.append([x, y, 11.5])
            pts.append([x, y, 14.0])
    for x in (8.1, 10.8, 13.5):
        for y in (0.0, 2.7):
            pts.append([x, y, 9.0])
            pts.append([x, y, 11.5])
    stepped = Atoms(
        f"Pd{len(pts)}",
        positions=pts,
        cell=[16.2, 5.4, 24.0],
        pbc=(True, True, False),
    )
    # Surface O adsorbed on LOWER terrace (z = 12.7 < global z_max 14.0!)
    stepped += Atoms("O", positions=[[10.8, 1.35, 12.7]])
    ox_surf_only = compute_oxide_slow_variables(
        stepped, metal_symbols=("Pd",), cutoff_metal=3.1
    )
    assert ox_surf_only.s_ox == pytest.approx(0.0)
    assert ox_surf_only.theta_ox > 0.0

    # Add truly subsurface O beneath lower terrace (z = 10.3 < 11.5 - 0.25)
    stepped += Atoms("O", positions=[[10.8, 1.35, 10.3]])
    ox_both = compute_oxide_slow_variables(
        stepped, metal_symbols=("Pd",), cutoff_metal=3.1
    )
    assert ox_both.s_ox == pytest.approx(0.5)


def test_superbasin_reaction_scaling_restart_preserves_window_and_rates(
    tmp_path: Path,
) -> None:
    """SuperbasinManager save/load preserves rxn_window and rxn_dir_rates."""
    from rxnetgen.config import SuperbasinConfig
    from rxnetgen.network._superbasin import ChannelRate, SuperbasinManager

    cfg = SuperbasinConfig(
        scheme="reaction_scaling",
        askmc_nf=4,
        askmc_alpha=0.5,
        askmc_gamma=5.0,
        qe_flux_tol=0.1,
    )
    sb1 = SuperbasinManager(cfg, temperature=300.0)
    chs = [
        ChannelRate("r1", True, 1, 1e6),
        ChannelRate("r1", False, 1, 1e6),
        ChannelRate("slow", True, 1, 1e1),
    ]
    for i in range(8):
        fwd = (i % 2) == 0
        sb1.prepare_step(f"S{i}", chs, {})
        sb1.record_transition(
            prev_state=f"S{i}",
            next_state=f"S{i + 1}",
            rxn_key="r1",
            is_forward=fwd,
            has_gas=False,
            prev_channels=chs,
        )
    assert sb1._rxn_scales["r1"] < 1.0
    sb_path = tmp_path / "sb.json"
    sb1.save(sb_path)

    sb2 = SuperbasinManager(cfg, temperature=300.0)
    sb2.load(sb_path)
    assert list(sb2._rxn_window["r1"]) == list(sb1._rxn_window["r1"])
    assert sb2._rxn_dir_rates["r1"] == pytest.approx(sb1._rxn_dir_rates["r1"])
    assert sb2._rxn_scales["r1"] == pytest.approx(sb1._rxn_scales["r1"])


def test_askmc_scales_channels_recorded_with_nonempty_site_signatures() -> None:
    """AS-KMC scales aggregate channels when OTFKMC records coset signatures."""
    from rxnetgen.config import SuperbasinConfig
    from rxnetgen.network._superbasin import ChannelRate, SuperbasinManager

    cfg = SuperbasinConfig(
        scheme="askmc",
        askmc_nf=4,
        askmc_alpha=0.5,
        askmc_gamma=5.0,
    )
    # 1) Single-site channel (nmatched=1, site_signature="") with non-empty
    # recorded coset signature (matching real OTFKMC transitions).
    sb1 = SuperbasinManager(cfg, temperature=300.0)
    ch_a = [
        ChannelRate("fast", True, 1, 1.0e8),
        ChannelRate("slow", True, 1, 1.0e2),
    ]
    ch_b = [
        ChannelRate("fast", False, 1, 1.0e8),
        ChannelRate("slow", True, 1, 1.0e2),
    ]
    for step in range(4):
        if step % 2 == 0:
            sb1.prepare_step("A", ch_a, {})
            sb1.record_transition(
                prev_state="A",
                next_state="B",
                rxn_key="fast",
                is_forward=True,
                has_gas=False,
                prev_channels=ch_a,
                site_signature="0,1,2,4",
            )
        else:
            sb1.prepare_step("B", ch_b, {})
            sb1.record_transition(
                prev_state="B",
                next_state="A",
                rxn_key="fast",
                is_forward=False,
                has_gas=False,
                prev_channels=ch_b,
                site_signature="0,1,2,4",
            )
    dec1 = sb1.prepare_step("A", ch_a, {})
    assert dec1.kmc_mode == "askmc"
    assert dec1.rate_scale == pytest.approx(0.5)
    assert dec1.rate_overrides is not None
    assert dec1.rate_overrides[("fast", True)] == pytest.approx(0.5e8)

    # 2) Multi-coset channel (nmatched=4) where only 1 coset oscillates A <-> B
    # while the other 3 cosets remain unscaled escape directions.
    sb4 = SuperbasinManager(cfg, temperature=300.0)
    ch_a4 = [
        ChannelRate("hop", True, 4, 1.0e8),
        ChannelRate("slow", True, 1, 1.0e2),
    ]
    ch_b4 = [
        ChannelRate("hop", False, 4, 1.0e8),
        ChannelRate("slow", True, 1, 1.0e2),
    ]
    for step in range(4):
        s_u, s_v, fwd, chs = (
            ("A", "B", True, ch_a4)
            if step % 2 == 0
            else ("B", "A", False, ch_b4)
        )
        sb4.prepare_step(s_u, chs, {})
        sb4.record_transition(
            prev_state=s_u,
            next_state=s_v,
            rxn_key="hop",
            is_forward=fwd,
            has_gas=False,
            prev_channels=chs,
            site_signature="10,11",
        )
    dec4 = sb4.prepare_step("A", ch_a4, {})
    assert dec4.kmc_mode == "askmc"
    assert dec4.rate_overrides is not None
    # 3 unscaled cosets (1.0) + 1 damped coset (0.5) => avg 3.5 / 4 = 0.875
    assert dec4.rate_overrides[("hop", True)] == pytest.approx(0.875e8)
    assert dec4.site_rate_overrides is not None
    assert dec4.site_rate_overrides[("hop", True, "10,11")] == pytest.approx(
        0.5e8
    )


def test_per_coset_rate_weighted_site_sampling_and_mcamc_site_overrides(
    tmp_path: Path,
) -> None:
    """Distorted fast defect cosets fire proportionally in BKL and MCAMC."""
    from graphatoms.system import SysGraph
    from rxnetgen.config import SuperbasinConfig
    from rxnetgen.network._superbasin import ChannelRate, SuperbasinManager
    from rxnetgen.reaction import select_match_row_for_apply

    # Pattern R -> P: 2-atom motif with distinct R and P geometries
    r_pat = SysGraph.from_ase(
        Atoms("CuO", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 1.80]])
    )
    p_pat = SysGraph.from_ase(
        Atoms("CuO", positions=[[0.0, 0.0, 0.0], [0.4, 0.0, 1.85]])
    )
    # Host with 2 pristine Cu-O motifs (RMSD~0) + 1 distorted motif (RMSD=0.25)
    host = Atoms(
        "CuO" * 3,
        positions=[
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.80],  # site A (pristine: rows [0, 1])
            [5.0, 0.0, 0.0],
            [5.0, 0.0, 1.802],  # site B (pristine: rows [2, 3])
            [10.0, 0.0, 0.0],
            [10.0, 0.0, 2.30],  # site C (distorted defect: rows [4, 5])
        ],
    )
    mm = np.array([[0, 1], [2, 3], [4, 5]], dtype=np.int32)
    rng = np.random.default_rng(2026)

    # Under tolerance=0.55 A, all 3 admitted cosets fire ~uniformly (not 0% C!)
    counts_uni = {0: 0, 2: 0, 4: 0}
    for _ in range(300):
        r_sel = select_match_row_for_apply(
            r_pat,
            host,
            mm,
            select_mode="random",
            rng=rng,
            p_graph=p_pat,
            tolerance=0.55,
        )
        counts_uni[int(r_sel[0])] += 1
    assert all(c >= 65 for c in counts_uni.values())

    # Under tolerance=0.0 without site_weights, high-RMSD artifacts stay masked
    for _ in range(30):
        r_sel0 = select_match_row_for_apply(
            r_pat,
            host,
            mm,
            select_mode="random",
            rng=rng,
            p_graph=p_pat,
            tolerance=0.0,
        )
        assert int(r_sel0[0]) in (0, 2)

    # With rmsd_triggered per-coset recycled rates, fast defect site C dominates
    weights = {"0,1": 10.0, "2,3": 10.0, "4,5": 1.0e5}
    counts_w = {0: 0, 2: 0, 4: 0}
    for _ in range(200):
        r_sel = select_match_row_for_apply(
            r_pat,
            host,
            mm,
            select_mode="random",
            rng=rng,
            p_graph=p_pat,
            site_weights=weights,
            default_site_weight=10.0,
        )
        counts_w[int(r_sel[0])] += 1
    assert counts_w[4] >= 195

    # MCAMC keeps distinct per-coset rates on exit micro-channels (no smearing)
    sb = SuperbasinManager(
        SuperbasinConfig(scheme="mcamc", mcamc_transition_threshold=1),
        temperature=300.0,
    )
    ch_s0 = [
        ChannelRate("hop", True, 1, 1.0e7, site_signature="0,1"),
        ChannelRate("rxn", True, 1, 10.0, site_signature="2,3"),
        ChannelRate("rxn", True, 1, 10.0, site_signature="4,5"),
    ]
    ch_s1 = [
        ChannelRate("hop", False, 1, 1.0e7, site_signature="0,1"),
    ]
    site_ov = {
        ("rxn", True, "2,3"): 10.0,
        ("rxn", True, "4,5"): 1.0e5,
    }
    avg_ov = {("rxn", True): 50005.0}
    sb.register_state(
        "S0",
        energy=-1.0,
        atoms=host.copy(),
        channels=ch_s0,
        match_modes={
            ("hop", True, "0,1"): np.array([[0, 1]], dtype=np.int32),
            ("rxn", True, "2,3"): np.array([[2, 3]], dtype=np.int32),
            ("rxn", True, "4,5"): np.array([[4, 5]], dtype=np.int32),
        },
        rate_overrides=avg_ov,
        site_rate_overrides=site_ov,
    )
    sb.register_state(
        "S1",
        energy=-1.0,
        atoms=host.copy(),
        channels=ch_s1,
        match_modes={("hop", False, "0,1"): np.array([[0, 1]], dtype=np.int32)},
    )
    sb.record_transition(
        prev_state="S0",
        next_state="S1",
        rxn_key="hop",
        is_forward=True,
        has_gas=False,
        site_signature="0,1",
    )
    # Persist & reload before escaping to test site_rate_overrides roundtrip
    p_sb = tmp_path / "mcamc_site_ov.json"
    sb.save(p_sb)
    sb_loaded = SuperbasinManager(
        SuperbasinConfig(scheme="mcamc", mcamc_transition_threshold=1),
        temperature=300.0,
    )
    sb_loaded.load(p_sb)
    dec_mc = sb_loaded.prepare_step(
        "S1", ch_s1, {}, rng=np.random.default_rng(9)
    )
    assert dec_mc.kmc_mode == "mcamc" and dec_mc.mcamc_jump is not None
    assert dec_mc.mcamc_jump.site_signature == "4,5"
    assert dec_mc.mcamc_jump.exit_probability > 0.999


def test_superbasin_state_key_cyclic_boundary_jitter_and_uq_batch_isolation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cyclic periodic state key unifies +/- jitter across 0/1 cell wall."""
    import rxnetgen.analysis.kinetics_uq as kuq

    slab_a = fcc111("Cu", size=(2, 2, 1), vacuum=6.0)
    slab_a.pbc = (True, True, False)
    # Place atom 0 at +1e-4 vs wrapped (1 - 1e-4) along lattice vector a
    slab_a.positions[0] = 1.0e-4 * np.asarray(slab_a.cell[0], dtype=float)
    slab_b = slab_a.copy()
    slab_b.positions[0] = (1.0 - 1.0e-4) * np.asarray(
        slab_b.cell[0], dtype=float
    )
    ka = state_key_for_superbasin(
        System.from_ase(slab_a), include_geometry=True
    )
    kb = state_key_for_superbasin(
        System.from_ase(slab_b), include_geometry=True
    )
    assert ka == kb

    # Isolated exception in one UQ draw returns finite ANOVA without crashing
    orig_solve = kuq.solve_steady_state_mkm
    calls = [0]

    def _flaky_solve(*args: Any, **kwargs: Any) -> Any:
        calls[0] += 1
        if calls[0] == 2:
            raise RuntimeError("simulated stiff draw failure")
        return orig_solve(*args, **kwargs)

    monkeypatch.setattr(kuq, "solve_steady_state_mkm", _flaky_solve)
    steps = [
        ElementaryStep(
            "s1", {"*": 1}, {"A*": 1}, 10.0, 1.0, reaction_class="c1"
        ),
        ElementaryStep(
            "s2",
            {"A*": 1},
            {"*": 1},
            2.0,
            0.0,
            gas_products={"PA": 1},
            reaction_class="c2",
        ),
        ElementaryStep(
            "s3",
            {"A*": 1},
            {"*": 1},
            1.0,
            0.0,
            gas_products={"PB": 1},
            reaction_class="c3",
        ),
    ]
    uq = hierarchical_bayesian_variance_decomposition(
        ["*", "A*"],
        steps,
        product_a="PA",
        product_b="PB",
        temperature=500.0,
        n_class_draws=3,
        n_event_draws=3,
        seed=11,
        workers=1,
    )
    assert math.isfinite(uq.mean_log_tof)
    assert math.isfinite(uq.var_log_tof_total)
