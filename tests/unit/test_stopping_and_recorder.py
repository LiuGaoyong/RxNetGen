# ruff: noqa: D100, D101, D102, D103, D104
"""Unit & regression tests for decoupled recorders, stopping & journal."""

from __future__ import annotations

import json
import random
import shutil
from pathlib import Path

import numpy as np
import pytest
from graphatoms.system import Gas, SysGraph

from rxnetgen.config import ExplConfig
from rxnetgen.network import (
    BatchPlateauRule,
    FixedBudgetRule,
    LegacyXuWilliamsRule,
    ReactionNetwork,
    Scheduler,
    build_stopping_rule,
    compute_coverage_stats,
)
from rxnetgen.network._attempt import (
    AttemptAuditRecord,
    derive_attempt_seed,
)
from rxnetgen.network._metadata import _MetaDataTable
from rxnetgen.network._recorder import OldNewRecorder4Confidence, RecorderInfo
from rxnetgen.reaction import Adsorption, Reaction
from rxnetgen.runner.common._helper_tasks import HelperDimerResult
from rxnetgen.runner.common._orchestrator import ClusterPrefixState

DATA = Path(__file__).parent.parent / "data"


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


def test_adsorption_and_bulk_do_not_pollute_dimer_recorder(
    tmp_path: Path,
) -> None:
    net = ReactionNetwork(tmp_path / "event", restart=False)
    ads = _sample_adsorption()
    rxn = _sample_reaction()
    ck = "shared-cluster-key"
    gk = ads.G.get_key_for_metadata(False)  # type: ignore[union-attr]

    # Flood 20 repeated adsorption hits + 10 bulk hits on the same cluster_key.
    for _ in range(20):
        net.found(
            ads,
            for_gas=gk,
            for_cluster=ck,
            kind="adsorption",
            already_simplified=True,
            persist=False,
        )
    for _ in range(10):
        net.found(
            rxn,
            for_gas=None,
            for_cluster=ck,
            kind="bulk",
            already_simplified=True,
            persist=False,
        )

    # Surface dimer recorder for `ck` must remain completely untouched.
    assert net.exploration_can_be_finished(10.0, cluster_key=ck) is False
    dimer_rec = net.recorder.cluster.get(ck)
    assert dimer_rec is not None
    assert dimer_rec.total == 0
    assert dimer_rec.continuous_old == 0
    assert net.recorder.adsorption_stats[f"{ck}_{gk}"].new == 1
    assert net.recorder.adsorption_stats[f"{ck}_{gk}"].old == 19
    assert net.recorder.bulk_stats[ck].new == 1
    assert net.recorder.bulk_stats[ck].old == 9


def test_metadata_get_minconut_excludes_gas_when_gas_key_is_none() -> None:
    table = _MetaDataTable(
        key_rxn=["r_dimer", "r_ads"],
        key_r=["a", "a"],
        key_g=[None, "gas-co"],
        key_t=["t1", None],
        key_p=["p1", "p2"],
        Ea_forword=[0.5, 0.0],
        rate_forword=[1.0, 1.0],
        rate_reversed=[1.0, 1.0],
        Ea_reversed=[0.5, 0.5],
        for_cluster=["c1", "c1"],
        for_system=["s1", "s1"],
        count=[5, 1],
        dE=[0.0, -0.2],
    )
    # Must return 5 (dimer reaction), not 1 (adsorption event).
    assert table.get_minconut_for(cluster_key="c1", gas_key=None) == 5
    assert (
        table.get_minconut_for(cluster_key="c1", gas_key=None, include_gas=True)
        == 1
    )
    assert table.get_minconut_for(cluster_key="c1", gas_key="gas-co") == 1


def test_per_cluster_hits_spectrum_isolates_shared_events(
    tmp_path: Path,
) -> None:
    net = ReactionNetwork(tmp_path / "event", restart=False)
    rxn = _sample_reaction()

    # Cluster A discovers the event first.
    lbl_a1 = net.found(
        rxn,
        for_gas=None,
        for_cluster="cluster-A",
        kind="dimer",
        already_simplified=True,
        persist=False,
    )
    assert lbl_a1.startswith("new")

    # Cluster B discovers the same simplified event for the first time:
    # must be counted as `new` in cluster B's hit spectrum (not `old`), while
    # global DB stores only 1 unique event.
    lbl_b1 = net.found(
        rxn,
        for_gas=None,
        for_cluster="cluster-B",
        kind="dimer",
        already_simplified=True,
        persist=False,
    )
    assert lbl_b1.startswith("new")
    assert len(net) == 1
    assert net.recorder.cluster["cluster-A"].hits == {rxn.hash: 1}
    assert net.recorder.cluster["cluster-B"].hits == {rxn.hash: 1}

    # Repeated hits on cluster B do not change cluster A's min_hit_count.
    for _ in range(5):
        net.found(
            None,
            for_gas=None,
            for_cluster="cluster-B",
            kind="dimer",
            matched_event_hash=rxn.hash,
            is_pre_vib=True,
            persist=False,
        )
    assert net.recorder.cluster["cluster-A"].min_hit_count() == 1
    assert net.recorder.cluster["cluster-B"].min_hit_count() == 6
    assert net.recorder.cluster["cluster-B"].pre_vib_old == 5


def test_found_fail_does_not_inflate_williams_confidence() -> None:
    rec = OldNewRecorder4Confidence()
    rec.record_hit("e1")
    rec.record_hit("e1")
    conf_before = rec.get_williams_confidence(min_found=2)
    assert rec.continuous_old == 1
    assert rec.continuous_nonnew == 1

    # 20 consecutive failures must reset continuous_old and must NOT increase
    # Williams confidence.
    for _ in range(20):
        rec.found_fail()
    assert rec.continuous_old == 0
    assert rec.continuous_nonnew == 1
    assert rec.get_williams_confidence(min_found=2) == pytest.approx(
        conf_before
    )


def test_stopping_rules_and_coverage_stats() -> None:
    # Edge cases: empty spectrum
    empty = compute_coverage_stats({}, n_fail=3)
    assert empty.n_success == 0
    assert empty.n_total == 3
    assert empty.good_turing_coverage == 0.0
    assert empty.chao1_lower == 0.0

    # Non-empty spectrum: 2 singletons, 1 doubleton, 1 event seen 6 times
    cov = compute_coverage_stats(
        {"a": 1, "b": 1, "c": 2, "d": 6},
        n_fail=2,
    )
    assert cov.n_success == 10
    assert cov.n_unique == 4
    assert cov.f1 == 2
    assert cov.f2 == 1
    assert cov.good_turing_unseen == pytest.approx(0.2)
    assert cov.good_turing_coverage == pytest.approx(0.8)
    # Chao1 = 4 + 2*(2-1) / (2*(1+1)) = 4.5
    assert cov.chao1_lower == pytest.approx(4.5)

    # BatchPlateauRule
    rec = OldNewRecorder4Confidence()
    rule_bp = build_stopping_rule(
        ExplConfig(
            stopping_rule="batch_plateau",
            batch_size=4,
            plateau_batches=2,
            maxtry=100,
        )
    )
    assert isinstance(rule_bp, BatchPlateauRule)
    rec.record_hit("e1")
    assert rec.close_batch() == 1
    assert rule_bp.should_stop(rec) is False
    rec.record_hit("e1")
    assert rec.close_batch() == 0
    assert rule_bp.should_stop(rec) is False
    rec.record_hit("e1")
    assert rec.close_batch() == 0
    assert rule_bp.should_stop(rec) is True

    # FixedBudgetRule
    rule_fb = build_stopping_rule(
        ExplConfig(stopping_rule="fixed_budget", maxtry=5)
    )
    assert isinstance(rule_fb, FixedBudgetRule)
    rec2 = OldNewRecorder4Confidence(old=4, new=1)
    assert rule_fb.should_stop(rec2) is True

    # LegacyXuWilliamsRule
    rule_leg = build_stopping_rule(
        ExplConfig(stopping_rule="legacy", maxconfidence=2.0, maxtry=50)
    )
    assert isinstance(rule_leg, LegacyXuWilliamsRule)
    rec3 = OldNewRecorder4Confidence()
    rec3.record_hit("e1")
    rec3.record_hit("e1")
    rec3.record_hit("e1")
    assert rule_leg.should_stop(rec3) is False  # continuous_old == 2, need > 2
    rec3.record_hit("e1")
    assert rule_leg.should_stop(rec3) is True


@pytest.mark.parametrize("order_mode", ["forward", "reverse", "shuffled"])
def test_prefix_state_is_order_invariant_and_marks_late(
    order_mode: str,
) -> None:
    # Deterministic sequence of outcomes for dir_id 0..9:
    # 0=new(e1), 1=old(e1), 2=old(e1), 3=old(e1) -> stop at dir_id=3 (conf=2)
    # 4=new(e2) (late!), 5=old(e1) (late!)
    outcomes_by_dir = {
        0: "e1",
        1: "e1",
        2: "e1",
        3: "e1",
        4: "e2",
        5: "e1",
    }
    state = ClusterPrefixState(
        cluster_key="c1",
        cluster=None,  # type: ignore[arg-type]
        for_system="s1",
        maxtry=10,
        batch_size=4,
        rng_seed=42,
        seed_strategy="gauss_seeded",
        thetacutoff=-1.0,
    )
    specs = [state.issue_next() for _ in range(6)]
    rec = OldNewRecorder4Confidence()
    rule = LegacyXuWilliamsRule(confidence=2.0, max_attempts=10)

    order = list(range(6))
    if order_mode == "reverse":
        order.reverse()
    elif order_mode == "shuffled":
        rng = random.Random(12345)
        rng.shuffle(order)

    committed_ids: list[int] = []
    late_ids: list[int] = []

    for idx in order:
        sp = specs[idx]
        res = HelperDimerResult(
            result=None,
            message="ok",
            for_cluster="c1",
            matched_event_hash=outcomes_by_dir[sp.dir_id],
            is_pre_vib_old=True,
            dir_id=sp.dir_id,
            batch_id=sp.batch_id,
            seed=sp.seed,
        )
        ready, late = state.receive_result(res)
        for item in ready:
            if state.stopped:
                late.append(item)
                continue
            assert item.dir_id is not None
            committed_ids.append(item.dir_id)
            assert item.matched_event_hash is not None
            rec.record_hit(item.matched_event_hash)
            if rule.should_stop(rec):
                late.extend(state.mark_stopped(item.dir_id))
        for lr in late:
            assert lr.dir_id is not None
            late_ids.append(lr.dir_id)

    assert committed_ids == [0, 1, 2, 3]
    assert sorted(late_ids) == [4, 5]
    assert state.stop_dir_id == 3
    # Strategy 1: late `e2` at dir_id=4 MUST NOT appear in `rec.hits`.
    assert set(rec.hits.keys()) == {"e1"}
    assert rec.hits["e1"] == 4


def test_journal_crash_recovery_and_legacy_reload(tmp_path: Path) -> None:
    # 1. Verify legacy dir (no attempts.jsonl / journal.jsonl / new fields)
    legacy_dir = tmp_path / "legacy_net"
    shutil.copytree(DATA / "for-rxnet", legacy_dir)
    (legacy_dir / "exploration.csv").write_text(
        RecorderInfo.get_csv_title() + "\n"
    )
    net_legacy = ReactionNetwork(legacy_dir, restart=True)
    assert len(net_legacy) > 0
    assert isinstance(net_legacy.recorder.adsorption_stats, dict)

    # 2. Verify uncompacted journal.jsonl recovery (with truncated final line)
    net_dir = tmp_path / "journal_net"
    net = ReactionNetwork(net_dir, restart=False)
    net.persistence()  # establish baseline on disk
    rxn = _sample_reaction()

    audit = AttemptAuditRecord(
        attempt_id="dimer:c1:0",
        kind="dimer",
        cluster_key="c1",
        outcome="new",
        dir_id=0,
        batch_id=0,
        seed=derive_attempt_seed(42, "c1", 0),
        event_hash=rxn.hash,
    )
    net.found(
        rxn,
        for_gas=None,
        for_cluster="c1",
        kind="dimer",
        already_simplified=True,
        persist=False,
        audit=audit,
    )
    net.advance_cluster_dir_id("c1", 1, persist=False)
    net.mark_bulk_done("c_bulk@k0", persist=False)
    net.mark_adsorption_done("c1_CO", persist=False)

    # Simulate crash mid-write: append a half-written JSON line to journal.jsonl
    # without calling net.persistence().
    journal_path = net_dir / "journal.jsonl"
    assert journal_path.exists()
    with journal_path.open("a", encoding="utf-8") as f:
        f.write('{"op": "record_fail", "kind": "dimer"')  # truncated!

    reloaded = ReactionNetwork(net_dir, restart=True)
    assert len(reloaded) == 1
    assert rxn.hash in reloaded
    assert reloaded.recorder.cluster["c1"].hits == {rxn.hash: 1}
    assert reloaded.recorder.cluster["c1"].next_dir_id == 1
    assert "c_bulk@k0" in reloaded.recorder.bulk
    assert "c1_CO" in reloaded.recorder.adsorption
    # Journal is compacted on successful reload.
    assert not journal_path.exists()

    # Verify attempts.jsonl was written cleanly.
    lines = (net_dir / "attempts.jsonl").read_text().strip().splitlines()
    assert len(lines) == 1
    parsed = json.loads(lines[0])
    assert parsed["attempt_id"] == "dimer:c1:0"
    assert parsed["event_hash"] == rxn.hash


def test_scheduler_known_sp_round_trip(tmp_path: Path) -> None:
    s = Scheduler()
    assert s.add_known_sp(
        "Pd10-a_b",
        "ev1",
        np.array([3.0, 4.0, 0.0]),
        np.array([0.0, 0.0, 2.0]),
    )
    # Duplicate hash on same cluster is ignored.
    assert not s.add_known_sp(
        "Pd10-a_b",
        "ev1",
        np.array([1.0, 0.0, 0.0]),
    )
    assert s.add_known_sp(
        "Pd10-a_b",
        "ev2",
        np.array([0.0, 1.0, 0.0]),
        np.array([1.0, 0.0, 0.0]),
    )
    p = tmp_path / "scheduler.npz"
    s.write_npz(p)
    r = Scheduler.read_npz(p)
    entry = r.get_known_sps("Pd10-a_b")
    assert entry is not None
    hashes, dR_mat, mode_mat = entry
    assert hashes == ["ev1", "ev2"]
    assert dR_mat.shape == (2, 3)
    np.testing.assert_allclose(dR_mat[0], [0.6, 0.8, 0.0])
    assert mode_mat is not None
    np.testing.assert_allclose(mode_mat[0], [0.0, 0.0, 1.0])
