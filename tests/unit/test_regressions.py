# ruff: noqa: D100, D101, D102, D103, D104
"""Regression tests for fixes that keep numerical results unchanged."""

import pickle
import shutil
from pathlib import Path

import numpy as np
import pytest
from ase.io import read
from graphatoms.system import Cluster, Gas, System

from rxnetgen.network import ReactionNetwork
from rxnetgen.network._recorder import OldNewRecorder4Confidence, RecorderInfo
from rxnetgen.network._scheduler import Scheduler
from rxnetgen.parallel import executor_map
from rxnetgen.parallel._base import SerialExecutor
from rxnetgen.reaction import Desorption
from rxnetgen.runner.common._errors import (
    CheckVibrationFailed,
    HelperException,
    OptimizationFailed,
)
from rxnetgen.runner.base.rxngen import MatchApplyRecorder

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
