"""Tests for System-based search and graph-isomorphism event reuse."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.build import molecule
from ase.cluster import Octahedron
from graphatoms.system import Gas, System
from omegaconf import OmegaConf
from scipy.spatial.transform import Rotation

from rxnetgen.config import (
    Config,
    EventConfig,
    ExplConfig,
    GeometryConfig,
    OptConfig,
    SiteConfig,
    effective_simplified_threshold,
    validate_search_reuse_modes,
)
from rxnetgen.config.atoms import OctahedronAtomsConfig
from rxnetgen.config.bonds import RawBondsConfig
from rxnetgen.config.calculator import EMTCalcConfig
from rxnetgen.network import ReactionNetwork
from rxnetgen.network._metadata import _MetaDataBasic as MetaDataBasic
from rxnetgen.reaction import (
    Adsorption,
    ApplyPayload,
    Reaction,
    count_distinct_graph_matches,
    graph_isomorphism_match,
)
from rxnetgen.runner.common._helper import (
    compute_apply,
    compute_apply_chunk,
    compute_bkl_nmatched_override,
    compute_match,
    helper_optimization,
    pattern_can_match_system,
    system_match_signature,
)
from rxnetgen.runner.common._orchestrator import (
    build_adsorption_items,
    build_bulk_candidates,
)
from rxnetgen.runner import OTFKMC, ReactionNetworkGenerator


def _make_config(
    tmp_path: Path,
    *,
    search_mode: str = "system",
    reuse_mode: str = "graph",
    run_type: str = "otfkmc",
    parallel: str = "serial",
    simplified_threshold: float = 7.0,
    maxtry: int = 4,
    max_steps: int = 1,
    tolerance: float = 0.0,
    gas_sticking: dict[str, float] | None = None,
    initial_gas_pressure: dict[str, float] | None = None,
) -> Config:
    cfg = Config(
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
        max_steps=max_steps,
        max_times=1e6,
        run_type=run_type,
        initial_gas_pressure=initial_gas_pressure or {},
        parallel=parallel,
        parallel_workers=1 if parallel == "serial" else 2,
        restart=False,
        logfile="-",
        site=SiteConfig(),
        geometry=GeometryConfig(tolerance=tolerance),
        exploration=ExplConfig(
            search_mode=search_mode,
            maxtry=maxtry,
            maxconfidence=2,
            stopping_rule="fixed_budget",
            batch_size=2,
            rng_seed=42,
        ),
        event=EventConfig(
            reuse_mode=reuse_mode,
            simplified_threshold=simplified_threshold,
            gas_sticking=gas_sticking or {},
            check_frequency=True,
        ),
        optimizer=OptConfig(fmax=0.05, steps=100),
    )
    return OmegaConf.structured(cfg)  # type: ignore[return-value]


_RAW_BONDS: dict = {"method": "raw"}


def _make_oct6_system() -> System:
    atoms = Octahedron("Cu", length=2, cutoff=0, latticeconstant=3.6)
    atoms.center(vacuum=6.0)
    return System.from_ase(
        atoms,
        parse_bonds=_RAW_BONDS,
        parse_atoms_is_outer_or_not=True,
    )


# ----------------------------------------------------------------------
# 1. Config validation & metadata compatibility
# ----------------------------------------------------------------------
def test_validate_search_reuse_modes(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path, search_mode="cluster", reuse_mode="subgraph")
    assert validate_search_reuse_modes(cfg) == ("cluster", "subgraph")

    cfg = _make_config(tmp_path, search_mode="system", reuse_mode="graph")
    assert validate_search_reuse_modes(cfg) == ("system", "graph")

    cfg = _make_config(
        tmp_path,
        search_mode="system",
        reuse_mode="subgraph",
        simplified_threshold=5.0,
    )
    assert validate_search_reuse_modes(cfg) == ("system", "subgraph")

    # Invalid: cluster + graph
    cfg_bad = _make_config(tmp_path, search_mode="cluster", reuse_mode="graph")
    with pytest.raises(ValueError, match="cannot be combined"):
        validate_search_reuse_modes(cfg_bad)

    # Invalid: system + subgraph with simplified_threshold <= 0
    cfg_bad2 = _make_config(
        tmp_path,
        search_mode="system",
        reuse_mode="subgraph",
        simplified_threshold=0.0,
    )
    with pytest.raises(ValueError, match="simplified_threshold > 0"):
        validate_search_reuse_modes(cfg_bad2)

    # Invalid mode values
    cfg_bad3 = _make_config(tmp_path, search_mode="invalid", reuse_mode="graph")
    with pytest.raises(ValueError, match="search_mode"):
        validate_search_reuse_modes(cfg_bad3)

    cfg_bad4 = _make_config(tmp_path, search_mode="system", reuse_mode="bad")
    with pytest.raises(ValueError, match="reuse_mode"):
        validate_search_reuse_modes(cfg_bad4)


def test_effective_simplified_threshold() -> None:
    assert (
        effective_simplified_threshold(
            EventConfig(reuse_mode="graph", simplified_threshold=7.0)
        )
        == 0.0
    )
    assert (
        effective_simplified_threshold(
            EventConfig(reuse_mode="subgraph", simplified_threshold=7.0)
        )
        == 7.0
    )


def test_metadata_basic_reuse_mode_legacy_compat(tmp_path: Path) -> None:
    meta = MetaDataBasic.from_config(EventConfig(reuse_mode="graph"))
    path = tmp_path / "metadata-basic.json"
    meta.write_json(path)
    loaded = MetaDataBasic.read_json(path)
    assert loaded.reuse_mode == "graph"

    # Legacy JSON without `reuse_mode` should default to "subgraph".
    raw = json.loads(path.read_text())
    raw.pop("reuse_mode", None)
    path.write_text(json.dumps(raw))
    legacy = MetaDataBasic.read_json(path)
    assert legacy.reuse_mode == "subgraph"


# ----------------------------------------------------------------------
# 2. Graph isomorphism matching, apply, and symmetry multiplicity
# ----------------------------------------------------------------------
def test_graph_isomorphism_match_and_apply_exact(tmp_path: Path) -> None:
    sys_r = _make_oct6_system()
    cfg = _make_config(tmp_path, search_mode="system", reuse_mode="graph")

    # Permute atom order and rotate/translate coordinates.
    perm = np.array([3, 0, 5, 1, 4, 2], dtype=int)
    rot = Rotation.from_euler("xyz", [35.0, -20.0, 50.0], degrees=True)
    atoms_r = sys_r.to_ase(
        exclude_bond_attributes=True, exclude_energetics=True
    )
    new_pos = rot.apply(atoms_r.positions[perm]) + np.array([1.2, -0.7, 0.5])
    atoms_perm = Atoms(
        numbers=atoms_r.numbers[perm],
        positions=new_pos,
        cell=atoms_r.cell,
        pbc=atoms_r.pbc,
    )
    sys_target = System.from_ase(
        atoms_perm,
        parse_bonds=_RAW_BONDS,
        parse_atoms_is_outer_or_not=True,
    )

    # Full-graph isomorphism should find all 48 octahedral automorphisms.
    matches = graph_isomorphism_match(sys_target, sys_r)
    assert matches is not None
    assert matches.shape == (48, 6)

    _, _, match_res = compute_match(
        config=cfg,
        system=sys_target,
        rxn_is_forward=True,
        rxn_key="rxn-test",
        pattern=sys_r,
        tolerance=0.0,
    )
    assert match_res is not None
    assert match_res.shape == (48, 6)

    # Build a synthetic full-system displacement event (move atom 0 outward).
    p_pos = sys_r.positions.copy()
    p_pos[0] += np.array([0.0, 0.0, 0.4])
    sys_p = sys_r.update_geometry(
        p_pos,
        parse_bonds=_RAW_BONDS,
    )
    payload = ApplyPayload(R=sys_r, P=sys_p, G=None)

    _, _, applied_atoms, rmsd = compute_apply(
        config=cfg,
        system=sys_target,
        rxn_key="rxn-test",
        forward=True,
        match_mode=match_res,
        rxn=payload,
        raise_when_fail=True,
    )
    assert isinstance(applied_atoms, Atoms)
    assert rmsd < 1e-6
    # Verify exactly one atom moved by ~0.4 Angstrom.
    disps = np.linalg.norm(
        applied_atoms.positions - sys_target.positions, axis=1
    )
    assert np.isclose(np.max(disps), 0.4, atol=1e-4)
    assert int(np.sum(disps > 0.1)) == 1

    # Also test compute_apply_chunk with match_mode=None.
    chunk_res = compute_apply_chunk(
        config=cfg,
        system=sys_target,
        chunk_specs=[("rxn-test", True, None)],
        event_store={"rxn-test": payload},
        tolerance_store={"rxn-test": 0.0},
        raise_when_fail=True,
        parse_new_system=True,
    )
    assert len(chunk_res) == 1
    assert isinstance(chunk_res[0][2], System)
    assert chunk_res[0][3] < 1e-6


def test_graph_isomorphism_match_tolerant_itlee(tmp_path: Path) -> None:
    sys_r = _make_oct6_system()
    cfg = _make_config(
        tmp_path,
        search_mode="system",
        reuse_mode="graph",
        tolerance=0.25,
    )
    # Perturb one atom slightly so coordinates differ slightly while still
    # within L2 tolerance 0.25 A.
    rng = np.random.default_rng(7)
    pert_pos = sys_r.positions + rng.normal(
        scale=0.02, size=sys_r.positions.shape
    )
    sys_pert = sys_r.update_geometry(
        pert_pos,
        parse_bonds=_RAW_BONDS,
    )
    _, _, match_res = compute_match(
        config=cfg,
        system=sys_pert,
        rxn_is_forward=True,
        rxn_key="rxn-tol",
        pattern=sys_r,
        tolerance=0.25,
    )
    assert match_res is not None
    assert match_res.shape[1] == len(sys_r)


def test_pattern_can_match_system_graph_mode_prefilter() -> None:
    sys6 = _make_oct6_system()
    sig6 = system_match_signature(sys6)

    # Same graph passes.
    assert pattern_can_match_system(
        sig6, sys6, tolerance=0.0, reuse_mode="graph"
    )

    # Different atom count rejected immediately.
    atoms5 = sys6.to_ase(exclude_bond_attributes=True, exclude_energetics=True)[
        :5
    ]
    atoms5.info.pop("is_outer", None)
    sys5 = System.from_ase(
        atoms5,
        parse_bonds=_RAW_BONDS,
        parse_atoms_is_outer_or_not=True,
    )
    assert not pattern_can_match_system(
        sig6, sys5, tolerance=0.1, reuse_mode="graph"
    )
    # Under subgraph mode with tolerance, 5 <= 6 is allowed by the pre-filter.
    assert pattern_can_match_system(
        sig6, sys5, tolerance=0.1, reuse_mode="subgraph"
    )

    # Different element composition with same atom count rejected.
    atoms_au = sys6.to_ase(
        exclude_bond_attributes=True, exclude_energetics=True
    )
    atoms_au.numbers[0] = 79  # Au
    sys_au = System.from_ase(
        atoms_au,
        parse_bonds=_RAW_BONDS,
        parse_atoms_is_outer_or_not=True,
    )
    assert not pattern_can_match_system(
        sig6, sys_au, tolerance=0.0, reuse_mode="graph"
    )


def test_count_distinct_graph_matches_symmetry_multiplicity() -> None:
    sys6 = _make_oct6_system()
    matches = graph_isomorphism_match(sys6, sys6)
    assert matches is not None
    assert matches.shape == (48, 6)

    # Single vertex moves: 6 equivalent vertices on an octahedron.
    assert count_distinct_graph_matches(matches, {0}) == 6

    # Pick an actual bonded edge (u, v): 12 equivalent edges on an octahedron.
    u, v = int(sys6.pair[0][0]), int(sys6.pair[0][1])
    assert count_distinct_graph_matches(matches, {u, v}) == 12

    # Whole cluster moves: 1 distinct image.
    assert count_distinct_graph_matches(matches, set(range(6))) == 1


# ----------------------------------------------------------------------
# 3. System-level adsorption & bulk candidate generation
# ----------------------------------------------------------------------
def test_system_adsorption_and_bulk_candidates(tmp_path: Path) -> None:
    cfg = _make_config(
        tmp_path,
        search_mode="system",
        reuse_mode="graph",
        maxtry=8,
    )
    sys6 = _make_oct6_system()
    gas = Gas.from_name("O2", sticking=1.0, parse_bonds=cfg.bonds)  # type: ignore[arg-type]

    ads_items = build_adsorption_items(
        cfg, sys6, gas, for_system=sys6.get_key_for_metadata(False)
    )
    assert len(ads_items) > 0
    assert len(ads_items) <= cfg.exploration.maxtry
    assert all(isinstance(it.cluster, System) for it in ads_items)
    assert all(it.adsorbate_atoms is not None for it in ads_items)

    # Bulk candidates on a 19-atom octahedron (has 1 interior bulk atom).
    atoms19 = Octahedron("Cu", length=3, cutoff=0, latticeconstant=3.6)
    atoms19.center(vacuum=6.0)
    sys19 = System.from_ase(
        atoms19,
        parse_bonds=_RAW_BONDS,
        parse_atoms_is_outer_or_not=True,
    )
    bulk_cands = build_bulk_candidates(sys19, set(), config=cfg)
    assert len(bulk_cands) > 0
    assert all(len(inter) == len(sys19) for _, inter, _ in bulk_cands)


# ----------------------------------------------------------------------
# 4. End-to-end local OTFKMC & RxnGen in system + graph mode
# ----------------------------------------------------------------------
def _seed_full_system_event(
    cfg: Config,
    network: ReactionNetwork,
) -> tuple[System, Reaction]:
    """Optimize a 6-atom Cu octahedron and seed a valid full-System event."""
    raw_sys = _make_oct6_system()
    opt_sys, _, _ = helper_optimization(
        config=cfg,
        graph=raw_sys,
        allow_hash_change=True,
        allow_not_connected=False,
        raise_when_fail=True,
        run_vibration=True,
        deep_copy=True,
    )
    assert isinstance(opt_sys, System)
    network.write_sysgraph(opt_sys, "system")

    # Build a synthetic Reaction on the full System:
    # R = opt_sys, P = opt_sys with atom 0 slightly displaced (different uuid),
    # T = opt_sys with one imaginary mode and slightly higher energy.
    p_pos = opt_sys.positions.copy()
    p_pos[0] += np.array([0.0, 0.0, 0.25])
    p_sys = opt_sys.update_geometry(
        p_pos,
        parse_bonds=cfg.bonds,  # type: ignore[arg-type]
    ).update_energetics(
        energy=float(opt_sys.energy or 0.0) + 0.05,
        fmax=0.01,
        frequencies=opt_sys.frequencies,
    )
    ts_freqs = np.asarray(opt_sys.frequencies, dtype=float).copy()
    ts_freqs[0] = -150.0
    ts_sys = opt_sys.update_energetics(
        energy=float(opt_sys.energy or 0.0) + 0.30,
        fmax=0.01,
        frequencies=ts_freqs,
    )
    rxn = Reaction(R=opt_sys, T=ts_sys, P=p_sys)
    sys_k = opt_sys.get_key_for_metadata(False)
    network.found(
        rxn,
        for_gas=None,
        for_cluster=sys_k,
        for_system=sys_k,
        kind="dimer",
        persist=True,
    )
    return opt_sys, rxn


def test_system_mode_otfkmc_serial_with_seeded_event(tmp_path: Path) -> None:
    cfg = _make_config(
        tmp_path,
        search_mode="system",
        reuse_mode="graph",
        run_type="otfkmc",
        parallel="serial",
        maxtry=1,  # skip new dimer searches; exercise full opt/match/BKL/apply
        max_steps=1,
    )
    runner = OTFKMC(config=cfg)
    opt_sys, rxn = _seed_full_system_event(cfg, runner.network)

    # Confirm event was NOT simplified (stored as full 6-atom System).
    info, stored = runner.network.read_event(rxn.hash)
    assert not stored.R.check_induced_graph()
    assert len(stored.R) == len(opt_sys)
    assert len(runner.network.db_cluster) == 0

    # Confirm BKL multiplicity override detects 6 equivalent vertices.
    matches = graph_isomorphism_match(opt_sys, stored.R)
    assert matches is not None
    overrides = compute_bkl_nmatched_override(
        runner.network,
        {(rxn.hash, True): matches},
        reuse_mode="graph",
    )
    assert overrides == {(rxn.hash, True): 6}

    # Run 1 OTFKMC step end-to-end.
    runner.run()
    assert runner.istep == 1
    assert len(runner.network.db_cluster) == 0


def test_system_mode_rxngen_serial_with_seeded_event(tmp_path: Path) -> None:
    cfg = _make_config(
        tmp_path,
        search_mode="system",
        reuse_mode="graph",
        run_type="rxngen",
        parallel="serial",
        maxtry=1,
        max_steps=1,
    )
    runner = ReactionNetworkGenerator(config=cfg)
    opt_sys, rxn = _seed_full_system_event(cfg, runner.network)
    runner.run()

    # The seeded event should have been matched & applied via graph isomorphism.
    assert len(runner.network.db_cluster) == 0
    assert opt_sys.get_key_for_metadata(False) in runner.network.db_system


def test_system_mode_with_subgraph_reuse_hybrid(tmp_path: Path) -> None:
    """System-based search combined with subgraph-isomorphism reuse."""
    cfg = _make_config(
        tmp_path,
        search_mode="system",
        reuse_mode="subgraph",
        simplified_threshold=5.0,
        run_type="otfkmc",
        parallel="serial",
        maxtry=1,
        max_steps=1,
    )
    runner = OTFKMC(config=cfg)
    # Use a 19-atom Cu octahedron so simplify(env_radius=3.0) cuts a subgraph.
    atoms19 = Octahedron("Cu", length=3, cutoff=0, latticeconstant=3.6)
    atoms19.center(vacuum=6.0)
    raw_sys = System.from_ase(
        atoms19,
        parse_bonds=_RAW_BONDS,
        parse_atoms_is_outer_or_not=True,
    )
    opt_sys = raw_sys.update_energetics(
        energy=-10.0,
        fmax=0.01,
        frequencies=np.full(3 * len(raw_sys), 200.0),
    )
    runner.network.write_sysgraph(opt_sys, "system")

    # Add an O2 gas adsorption event on a surface vertex of the full System;
    # under reuse_mode='subgraph', ReactionNetwork.found should simplify it
    # into a strict subgraph with stored coordination numbers.
    gas_raw = Gas.from_name("O2", sticking=1.0, parse_bonds=cfg.bonds)  # type: ignore[arg-type]
    gas = gas_raw.update_energetics(
        energy=-1.0,
        fmax=0.01,
        frequencies=np.full(6, 500.0),
    )
    outer_idx = int(np.flatnonzero(opt_sys.is_outer)[0])
    center = np.mean(opt_sys.positions, axis=0)
    outward = opt_sys.positions[outer_idx] - center
    outward = outward / np.linalg.norm(outward)
    o_mol = molecule("O2")
    o_mol.translate(opt_sys.positions[outer_idx] + 1.8 * outward)
    p_ads = opt_sys.update_adsorption(o_mol, parse_bonds=cfg.bonds)  # type: ignore[arg-type]
    p_freqs = np.concatenate([opt_sys.frequencies, np.full(6, 500.0)])
    p_ads = p_ads.update_energetics(
        energy=float(opt_sys.energy or 0.0) - 0.5,
        fmax=0.01,
        frequencies=p_freqs,
    )
    ads_ev = Adsorption(R=opt_sys, P=p_ads, G=gas)
    sys_k = opt_sys.get_key_for_metadata(False)
    runner.network.metadata.basic.simplified_threshold = 3.0
    runner.network.found(
        ads_ev,
        for_gas=gas.get_key_for_metadata(False),
        for_cluster=sys_k,
        for_system=sys_k,
        kind="adsorption",
        persist=True,
    )
    assert len(runner.network) == 1
    rxn_key = next(iter(runner.network))
    _, stored = runner.network.read_event(rxn_key)
    assert stored.R.check_induced_graph()
    assert len(stored.R) < len(opt_sys)


# ----------------------------------------------------------------------
# 5. Ray integration test for system + graph mode
# ----------------------------------------------------------------------
def test_system_mode_ray_daemon_otfkmc_integration(tmp_path: Path) -> None:
    ray = pytest.importorskip("ray")
    from rxnetgen.runner import OTFKMC

    cfg = _make_config(
        tmp_path,
        search_mode="system",
        reuse_mode="graph",
        run_type="otfkmc",
        parallel="ray",
        maxtry=1,
        max_steps=1,
    )
    cfg.parallel_workers = 1
    # Pre-seed the network before OTFKMC(parallel="ray", restart=True).
    seed_net = ReactionNetwork.from_config(cfg, restart=False)
    _seed_full_system_event(cfg, seed_net)
    seed_net.persistence()

    cfg.restart = True
    runner = OTFKMC(config=cfg)
    try:
        runner.run()
        assert runner.istep == 1
    finally:
        runner.close()
        if ray.is_initialized():
            ray.shutdown()
