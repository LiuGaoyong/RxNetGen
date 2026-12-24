# ruff: noqa: D100, D101, D102, D103, D104
"""Tests for reaction-network kinetics, desorption, restarts, and executors."""

import ast
import inspect
import pickle
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from ase import Atoms
from ase.cluster import Octahedron
from ase.io import read
from graphatoms.system import Cluster, Gas, SysGraph, System
from scipy.spatial.transform import Rotation

from rxnetgen.network import MetaData, ReactionNetwork, _commands
from rxnetgen.network._metadata import _MetaDataTable
from rxnetgen.network._recorder import OldNewRecorder4Confidence, RecorderInfo
from rxnetgen.network._scheduler import Scheduler
from rxnetgen.parallel import (
    SerialExecutor,
    executor_map,
    get_executor,
    resolve_rxnetgen_parallel,
)
from rxnetgen.reaction import Adsorption, Desorption, Reaction
from rxnetgen.runner.base.otfkmc import update_gas_number
from rxnetgen.runner.base.rxngen import MatchApplyRecorder
from rxnetgen.runner.common._errors import (
    CheckVibrationFailed,
    HelperException,
    OptimizationFailed,
)
from rxnetgen.runner.common._helper_tasks import HelperDimerResult
from rxnetgen.utils.asetools import _clone_calculator

DATA = Path(__file__).parent.parent / "data"


def test_scheduler_npz_round_trip_keeps_is_fixed(tmp_path: Path) -> None:
    key = "Pd10-abc_def"  # underscores in the key must survive
    s = Scheduler(
        dR={key: np.ones((2, 3))},
        is_fixed={key: np.array([True, False, True, False, True, False])},
    )
    s.write_npz(tmp_path / "s.npz")
    r = Scheduler.read_npz(tmp_path / "s.npz")
    assert set(r.dR) == {key}
    assert set(r.is_fixed) == {key}
    np.testing.assert_array_equal(r.is_fixed[key], s.is_fixed[key])


def test_williams_confidence_with_no_search() -> None:
    rec = OldNewRecorder4Confidence()
    assert rec.total == 0
    assert rec.get_williams_confidence(0) == pytest.approx(0.5)


def test_match_apply_recorder_restart_accepts_new_system() -> None:
    a = MatchApplyRecorder()
    a.record["old"].add(("rxn", True))
    b = MatchApplyRecorder.model_validate_json(a.model_dump_json())
    b.record.setdefault("new", set()).add(("rxn", False))
    assert b.record["new"] == {("rxn", False)}


@pytest.mark.parametrize(
    "exc",
    [
        HelperException(msg="boom", cost_time=1.5, label="x"),
        OptimizationFailed(type="dimer", max_steps=3, label="x"),
        CheckVibrationFailed(fqmin=10.0, frequencies=np.array([1.0, 2.0])),
    ],
)
def test_helper_exception_pickle_keeps_message(exc) -> None:
    restored = pickle.loads(pickle.dumps(exc))
    assert type(restored) is type(exc)
    assert str(restored) == str(exc)


def _square(x: int) -> int:
    import time

    time.sleep(0.05 * (3 - x))  # later inputs finish first
    return x * x


def test_executor_map_keeps_input_order() -> None:
    executor = SerialExecutor()
    params = [dict(x=i) for i in range(4)]
    assert list(executor_map(_square, params, executor)) == [0, 1, 4, 9]


def _permute(atoms, order: np.ndarray):
    b = atoms[order]
    inv = np.empty_like(order)
    inv[order] = np.arange(len(order))
    for k, v in atoms.info.items():
        if k == "pair":
            b.info[k] = inv[np.asarray(v)]
        elif len(np.asarray(v)) == len(atoms):
            b.info[k] = np.asarray(v)[order].tolist()
    return b


def test_desorption_removes_matched_gas_not_last_atoms() -> None:
    d = DATA / "for-match" / "desorption"
    rxn = Desorption(
        R=Cluster.read_npz(d / "Pd49O2.npz"),
        P=Cluster.read_npz(d / "Pd49.npz"),
        G=Gas.read_npz(d / "O2.npz"),
    )
    atoms = read(d / "system.xyz")
    assert isinstance(atoms, Atoms)
    n_pd = int((atoms.numbers == 46).sum())
    # Put the gas atoms first, so "delete the last len(G) atoms" is wrong.
    is_o = atoms.numbers == 8
    order = np.r_[np.where(is_o)[0], np.where(~is_o)[0]]
    res, _ = rxn.apply(System.from_ase(_permute(atoms, order)))
    assert int((res.numbers == 8).sum()) == 0
    assert int((res.numbers == 46).sum()) == n_pd


def test_merge_keeps_first_network(tmp_path: Path) -> None:
    a = tmp_path / "a"
    shutil.copytree(DATA / "for-rxnet", a)
    (a / "exploration.csv").write_text(RecorderInfo.get_csv_title() + "\n")
    na = ReactionNetwork(path=a, restart=True)
    nb = ReactionNetwork(
        path=tmp_path / "b", restart=False, config=na.metadata.basic
    )
    nb.persistence()
    n_events = len(na.metadata.table.key_rxn)
    assert n_events > 0
    merged = ReactionNetwork.merge(na, nb, new_path=tmp_path / "m")
    assert len(merged.metadata.table.key_rxn) == n_events


def test_adsorption_apply_transforms_adsorbate_under_rigid_motion() -> None:
    d = DATA / "for-match" / "adsorption"
    ads = Adsorption(
        R=SysGraph.read_npz(d / "Pd58.npz"),
        G=Gas.read_npz(d / "CO.npz"),
        P=SysGraph.read_npz(d / "Pd58CO.npz"),
    ).simplify()
    ref_min_dist = float(
        np.linalg.norm(
            ads.P.positions[:-2, None, :] - ads.P.positions[None, -2:, :],
            axis=-1,
        ).min()
    )

    atoms = Octahedron("Pd", 8)
    rot = Rotation.from_euler("xyz", [35.0, 50.0, 20.0], degrees=True)
    atoms.set_positions(
        rot.apply(atoms.positions) + np.array([100.0, -40.0, 25.0])
    )
    sys_moved = System.from_ase(atoms)
    res, _ = ads.apply(sys_moved)
    actual_min_dist = float(
        np.linalg.norm(
            res.positions[:-2, None, :] - res.positions[None, -2:, :],
            axis=-1,
        ).min()
    )
    assert actual_min_dist == pytest.approx(ref_min_dist, abs=0.5)

    # 1D matched_indxs must also be accepted by EventBase.apply.
    matched = sys_moved.get_match_mode(ads.R)
    assert matched is not None
    res_1d, _ = ads.apply(sys_moved, matched_indxs=matched[0])
    assert len(res_1d) == len(sys_moved) + 2


def test_desorption_dE_and_Ea_match_reversed_adsorption() -> None:
    d = DATA / "for-match" / "adsorption"
    ads = Adsorption(
        R=SysGraph.read_npz(d / "Pd58.npz"),
        G=Gas.read_npz(d / "CO.npz"),
        P=SysGraph.read_npz(d / "Pd58CO.npz"),
    )
    des = ads.reversed
    assert des.get_dE() == pytest.approx(-ads.get_dE())
    assert des.get_Ea() == pytest.approx(des.get_dE())


def test_analysis_moved_atoms_by_geometry_detects_ts_excursion() -> None:
    d = DATA / "for-match"
    r = SysGraph.read_npz(d / "minima" / "Pd236" / "1824a8.npz")
    p = SysGraph.read_npz(d / "minima" / "Pd236" / "515f12.npz")
    ts = SysGraph.read_npz(d / "ts" / "Pd236" / "1824a8.npz")
    rxn = Reaction(R=r, T=ts, P=p)
    # Every atom whose R->P, R->T, or T->P displacement >= threshold is moved.
    moved = rxn.analysis_moved_atoms_by_geometry(min_distance=0.05)
    n = len(r)
    expected = {
        i
        for i in range(n)
        if max(
            np.linalg.norm(r.positions[i] - p.positions[i]),
            np.linalg.norm(r.positions[i] - ts.positions[i]),
            np.linalg.norm(ts.positions[i] - p.positions[i]),
        )
        >= 0.05
    }
    assert moved == expected


def test_update_gas_number_consumes_on_adsorption_and_releases_on_desorption():
    d = DATA / "for-match" / "adsorption"
    ads = Adsorption(
        R=SysGraph.read_npz(d / "Pd58.npz"),
        G=Gas.read_npz(d / "CO.npz"),
        P=SysGraph.read_npz(d / "Pd58CO.npz"),
    )
    des = ads.reversed
    assert ads.G is not None
    gas_key = ads.G.get_key_for_metadata()
    gas_num = {gas_key: 10.0}
    logger = SimpleNamespace(info=lambda *a, **kw: None)

    update_gas_number(ads, gas_num, logger)
    assert gas_num[gas_key] == pytest.approx(9.0)
    update_gas_number(des, gas_num, logger)
    assert gas_num[gas_key] == pytest.approx(10.0)


def test_williams_confidence_and_mincount_for_cluster() -> None:
    table = _MetaDataTable(
        key_rxn=["r1", "r2", "r3"],
        key_r=["a", "a", "b"],
        key_g=[None, "gas-co", None],
        key_t=["t1", None, "t3"],
        key_p=["p1", "p2", "p3"],
        Ea_forword=[0.5, 0.0, 0.5],
        rate_forword=[1.0, 1.0, 1.0],
        rate_reversed=[1.0, 1.0, 1.0],
        Ea_reversed=[0.5, 0.5, 0.5],
        for_cluster=["c1", "c1", "c2"],
        for_system=["s1", "s1", "s2"],
        count=[3, 5, 2],
        dE=[0.0, -0.2, 0.0],
    )
    assert table.get_minconut_for(cluster_key="c1") == 3
    # Non-interned string copy must match by value (`==`), not identity (`is`).
    gas_copy = "".join(["gas", "-", "co"])
    assert table.get_minconut_for(cluster_key="c1", gas_key=gas_copy) == 5
    assert table.get_minconut_for(cluster_key="missing") == 0

    rec = OldNewRecorder4Confidence()
    rec.found_new()
    rec.found_old()
    rec.found_old()
    assert rec.continuous_nonnew == 2
    assert rec.continuous_old == 2
    conf = rec.get_williams_confidence(min_found=2)
    assert 0.5 < conf <= 1.0
    assert rec.exploration_can_be_finished(confidence=0.6, min_found=2) is True

    # Underflow to 1.0 in float64 must still pass Pydantic validation.
    rec_high = OldNewRecorder4Confidence(
        old=1000, new=1, continuous_old=1000, continuous_nonnew=1000
    )
    assert rec_high.get_williams_confidence(min_found=500) == pytest.approx(1.0)
    info = RecorderInfo.from_oldnew(rec_high, min_found=500)
    assert info.confidence <= 1.0


def test_scheduler_pure_numpy_cosine_similarity() -> None:
    s = Scheduler()
    skip0, cos0 = s.can_be_skip(
        "c1", np.array([[1.0, 0.0, 0.0]]), thetacutoff=30
    )
    assert not skip0 and cos0 == -1.0
    skip1, cos1 = s.can_be_skip(
        "c1", np.array([[2.0, 0.0, 0.0]]), thetacutoff=30
    )
    assert skip1 and cos1 == pytest.approx(1.0)
    skip2, cos2 = s.can_be_skip(
        "c1", np.array([[0.0, 1.0, 0.0]]), thetacutoff=30
    )
    assert not skip2 and cos2 == pytest.approx(0.0)
    # Zero vector must not produce NaN.
    skip3, cos3 = s.can_be_skip(
        "c1", np.array([[0.0, 0.0, 0.0]]), thetacutoff=30
    )
    assert not skip3 and cos3 == pytest.approx(0.0)


def test_network_found_after_restart_and_merge_equivalence(
    tmp_path: Path,
) -> None:
    p1 = tmp_path / "net1"
    n1 = ReactionNetwork(p1, restart=False)
    n1.equivalence.set_delta("c1", 0.2)
    n1.equivalence.record_attempt("c1")
    n1.persistence()

    # Reloaded network has a plain dict for `recorder.cluster`.
    n1_reloaded = ReactionNetwork(p1, restart=True)
    assert (
        n1_reloaded.found("fail-msg", for_gas=None, for_cluster="new-c")
        == "fail"
    )

    p2 = tmp_path / "net2"
    n2 = ReactionNetwork(p2, restart=False)
    n2.equivalence.set_delta("c1", 0.05)
    n2.equivalence.record_failure("c1")
    n2.persistence()

    merged = ReactionNetwork.merge(n1_reloaded, n2, new_path=tmp_path / "m")
    assert merged.equivalence.get_delta("c1", 0.0) == pytest.approx(0.05)
    assert merged.equivalence.clusters["c1"].attempts == 2
    assert merged.equivalence.clusters["c1"].failures == 1


def test_bkl_solver_edge_cases(monkeypatch) -> None:
    meta = MetaData(
        table=_MetaDataTable(
            key_rxn=["r1"],
            key_r=["a"],
            key_g=[None],
            key_t=["t1"],
            key_p=["p1"],
            Ea_forword=[0.5],
            rate_forword=[2.0],
            rate_reversed=[1.0],
            Ea_reversed=[0.5],
            for_cluster=["c1"],
            for_system=["s1"],
            count=[1],
            dE=[0.0],
        )
    )
    # rho1 close to 1.0 and rho2 == 0.0 must not IndexError or return inf.
    monkeypatch.setattr(np.random, "random", lambda n: np.array([1.0, 0.0]))
    _, rxn_key, is_fwd, dt, k_tot = meta.bkl_solver(
        {("r1", True): np.array([[0, 1]])}
    )
    assert rxn_key == "r1"
    assert is_fwd is True
    assert np.isfinite(dt) and dt == pytest.approx(0.0)
    assert k_tot == pytest.approx(2.0)


def test_exploration_collect_cancels_remaining_dimer_futures(
    tmp_path: Path,
) -> None:
    from rxnetgen.config import Config
    from rxnetgen.runner.common._orchestrator import GlobalExplorationScheduler

    del tmp_path
    cfg = Config()
    cfg.exploration.maxtry = 6
    cfg.exploration.batch_size = 2
    scheduler = GlobalExplorationScheduler(
        cfg, max_inflight_per_cluster=3, pool_size=3
    )
    fake_cluster = SimpleNamespace(
        idx_fix=None, get_key_for_metadata=lambda _p=False: "c1"
    )
    assert scheduler.register_surface_cluster(
        fake_cluster,  # type: ignore[arg-type]
        for_system="s1",
    )
    st = scheduler.dimer_states["c1"]
    issued = [scheduler.pop_next_work() for _ in range(3)]
    assert [it.spec.dir_id for it in issued if it is not None] == [0, 1, 2]

    f0 = HelperDimerResult(
        result=None, message="skip", is_skipped=True, for_cluster="c1", dir_id=0
    )
    f1 = HelperDimerResult(
        result=None, message="f1", is_failed=True, for_cluster="c1", dir_id=1
    )
    f2 = HelperDimerResult(
        result=None, message="f2", is_failed=True, for_cluster="c1", dir_id=2
    )
    # Out-of-order completion of dir_id=2 is buffered until dir_id=0 arrives.
    ready2, late2 = st.receive_result(f2)
    assert ready2 == [] and late2 == []
    ready0, late0 = st.receive_result(f0)
    assert ready0 == [f0] and late0 == []

    # Stopping at dir_id=0 flushes buffered dir_id=2 as late, classifies
    # in-flight dir_id=1 as late on arrival, and halts dir_ids 3..5.
    flushed_late = st.mark_stopped(0)
    assert flushed_late == [f2]
    assert scheduler.pop_next_work() is None
    ready1, late1 = st.receive_result(f1)
    assert ready1 == [] and late1 == [f1]


def test_adsorption_import_is_lazy_without_matplotlib() -> None:
    import rxnetgen.utils.adsorption as ads_mod

    tree = ast.parse(inspect.getsource(ads_mod))
    top_level_imports = []
    for node in tree.body:
        if isinstance(node, ast.Import):
            top_level_imports.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            top_level_imports.append(node.module)
    assert not any(m.startswith("matplotlib") for m in top_level_imports)
    assert "matplotlib.use(" not in inspect.getsource(ads_mod)


def test_adsorption_pose_generation_and_orchestrator() -> None:
    from ase.build import fcc100

    from rxnetgen.config import Config
    from rxnetgen.runner.common._orchestrator import build_adsorption_items
    from rxnetgen.utils.adsorption import (
        generate_adsorption_candidates,
        generate_adsorption_structures,
    )

    slab = fcc100("Cu", size=(3, 3, 3), a=3.615, vacuum=10.0)
    top_idx = int(np.argmax(slab.positions[:, 2]))

    poses = generate_adsorption_candidates(
        slab, [[top_idx]], "CO", max_per_core=4, nfibonacci=8
    )
    assert len(poses) >= 1
    assert poses[0].shape == (2, 3)

    structs = generate_adsorption_structures(
        slab, "CO", cores=[[top_idx]], max_per_core=4, nfibonacci=8
    )
    assert len(structs) >= 1 and len(structs[0]) == len(slab) + 2

    cfg = Config()
    cfg.bonds = {"method": "raw"}  # type: ignore[assignment]
    cfg.exploration.maxtry = 4
    cfg.exploration.nfibonacci = 8
    sys_obj = System.from_ase(
        atoms=slab,
        parse_bonds=cfg.bonds,
        parse_atoms_is_outer_or_not=True,
    )
    gas_co = Gas.from_name("CO", parse_bonds=cfg.bonds)  # type: ignore[arg-type]
    items = build_adsorption_items(cfg, sys_obj, gas_co, for_system="sys_cu")
    assert 1 <= len(items) <= 4
    assert all(
        it.adsorbate_atoms is not None and len(it.adsorbate_atoms) == 2
        for it in items
    )


def test_parallel_executor_backends_and_auto_resolution() -> None:
    with pytest.raises(ValueError):
        get_executor("unknown_backend_xyz")

    b_no_mpi, w_no_mpi = resolve_rxnetgen_parallel(
        "auto",
        parallel_workers=4,
        is_mpi_available=lambda: False,
        available_cpus_fn=lambda: 8,
    )
    assert b_no_mpi == "multiprocessing"
    assert w_no_mpi == 4

    b_mpi, w_mpi = resolve_rxnetgen_parallel(
        "auto",
        is_mpi_available=lambda: True,
        mpi_world_size_fn=lambda: 8,
    )
    assert b_mpi == "mpi"
    assert w_mpi == 7


def test_view_structure_falls_back_to_database(
    tmp_path: Path, monkeypatch
) -> None:
    net_dir = tmp_path / "event"
    with ReactionNetwork(net_dir, restart=False) as net:
        gas = Gas.read_npz(DATA / "for-match" / "adsorption" / "CO.npz")
        net.write_sysgraph(gas, "gas")
        net.persistence()

    viewed: list = []
    monkeypatch.setattr(_commands, "_ase_view", lambda a: viewed.append(a))
    _commands.view_structure(
        gas.get_key_for_metadata(False), path=net_dir.as_posix()
    )
    assert len(viewed) == 1
    assert len(viewed[0]) == len(gas)


def test_clone_calculator_uses_factory_when_deepcopy_fails() -> None:
    class _UnpicklableCalc:
        def __deepcopy__(self, memo):
            raise TypeError("cannot deepcopy compiled model")

    sentinel = object()
    cloned = _clone_calculator(
        _UnpicklableCalc(),  # type: ignore[arg-type]
        calc_factory=lambda: sentinel,  # type: ignore[arg-type]
    )
    assert cloned is sentinel


def test_prepare_opt_atoms_excludes_stale_energetics() -> None:
    from ase.build import molecule

    from rxnetgen.config import Config
    from rxnetgen.runner.common._opt_vib import (
        _prepare_opt_atoms_and_local_mask,
    )

    gas = Gas.from_ase(
        molecule("CO"),
        sticking=1.0,
        energy=-12.34,
        fmax=0.05,
        frequencies=np.array([2100.0]),
    )
    opt_atoms, _, _ = _prepare_opt_atoms_and_local_mask(Config(), gas, None)
    for key in ("energy", "fmax", "frequencies", "pair"):
        assert key not in opt_atoms.info
