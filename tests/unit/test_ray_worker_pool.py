# ruff: noqa: D100, D101, D102, D103, D104
"""Unit & smoke tests for RayComputeWorkerPool, batched Actor & pipelining."""

from __future__ import annotations

import asyncio
import json
from collections import deque
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from graphatoms.system import Cluster, SysGraph, System

pytest.importorskip("ray")

from rxnetgen.config import Config, EventConfig, ExplConfig, GeometryConfig  # noqa: E402
from rxnetgen.network import ReactionNetwork  # noqa: E402
from rxnetgen.network._attempt import AttemptAuditRecord  # noqa: E402
from rxnetgen.reaction import Reaction  # noqa: E402
from rxnetgen.runner.common._helper import compute_match  # noqa: E402
from rxnetgen.runner.common._helper_tasks import (  # noqa: E402
    HelperDimerResult,
    HelperOptimizationResult,
)
from rxnetgen.runner.ray import _actor, _expl, _worker_pool  # noqa: E402

DATA = Path(__file__).parent.parent / "data"


def _sample_reaction() -> Reaction:
    d = DATA / "for-match"
    r = SysGraph.read_npz(d / "minima" / "Pd236" / "1824a8.npz")
    p = SysGraph.read_npz(d / "minima" / "Pd236" / "515f12.npz")
    ts = SysGraph.read_npz(d / "ts" / "Pd236" / "1824a8.npz")
    return Reaction(R=r, T=ts, P=p).simplify()


def test_actor_record_attempt_batch_enforces_strategy1_atomically(
    tmp_path: Path,
) -> None:
    """When dir_id=k stops a cluster in a batch, k+1 is demoted to is_late."""
    cfg = Config(
        atoms=None,
        bonds=None,
        system=None,
        calculator=None,
        outputs=str(tmp_path / "run"),
        restart=False,
        exploration=ExplConfig(maxconfidence=1.0, maxtry=20),
        event=EventConfig(),
    )
    actor_obj = object.__new__(_actor._RayNetworkActor)
    actor_obj._config = cfg
    actor_obj._network = ReactionNetwork(
        path=tmp_path / "run" / "event",
        restart=False,
        config=cfg.event,
    )
    rxn = _sample_reaction()
    # Pre-seed 1 new + 1 old on c1 so the next old (dir_id=2) reaches
    # continuous_old=2 (> maxconfidence=1.0) and stops!
    actor_obj._network.found(
        rxn,
        for_gas=None,
        for_cluster="c1",
        kind="dimer",
        already_simplified=True,
        persist=False,
    )
    actor_obj._network.found(
        None,
        for_gas=None,
        for_cluster="c1",
        kind="dimer",
        matched_event_hash=rxn.hash,
        is_pre_vib=True,
        persist=False,
    )

    items = [
        {
            "op": "found",
            "kind": "dimer",
            "event": None,
            "for_gas": None,
            "for_cluster": "c1",
            "for_system": "s1",
            "matched_event_hash": rxn.hash,
            "is_pre_vib": True,
            "dir_id": 2,
            "check_finish": True,
            "audit": AttemptAuditRecord(
                attempt_id="dimer:c1:2",
                kind="dimer",
                cluster_key="c1",
                outcome="old_pre_vib",
                dir_id=2,
                event_hash=rxn.hash,
            ),
        },
        {
            "op": "advance_dir_id",
            "cluster_key": "c1",
            "next_dir_id": 3,
        },
        # This item is in the SAME contiguous batch right after stop:
        # must be demoted to is_late=True without modifying counters!
        {
            "op": "found",
            "kind": "dimer",
            "event": None,
            "for_gas": None,
            "for_cluster": "c1",
            "for_system": "s1",
            "matched_event_hash": "brand-new-late-event",
            "is_pre_vib": True,
            "dir_id": 3,
            "check_finish": True,
            "audit": AttemptAuditRecord(
                attempt_id="dimer:c1:3",
                kind="dimer",
                cluster_key="c1",
                outcome="old_pre_vib",
                dir_id=3,
                event_hash="brand-new-late-event",
            ),
        },
    ]

    acks = asyncio.run(actor_obj.record_attempt_batch(items, persist=True))
    assert acks[0]["finished"] is True
    assert acks[0]["stop_dir_id"] == 2
    assert acks[1].get("skipped") is True
    assert acks[2]["is_late"] is True

    # Late event must NOT be in recorder.cluster["c1"].hits
    assert (
        "brand-new-late-event"
        not in actor_obj._network.recorder.cluster["c1"].hits
    )
    # Both attempts are in attempts.jsonl, with dir_id=3 marked is_late=True.
    lines = (
        (tmp_path / "run" / "event" / "attempts.jsonl")
        .read_text()
        .strip()
        .splitlines()
    )
    records = [json.loads(ln) for ln in lines]
    assert records[0]["dir_id"] == 2 and records[0]["is_late"] is False
    assert records[1]["dir_id"] == 3 and records[1]["is_late"] is True


def test_export_match_bundle_matches_single_compute_match(
    tmp_path: Path,
) -> None:
    from ase.cluster import Octahedron

    cfg = Config(
        atoms=None,
        bonds=None,
        system=None,
        calculator=None,
        outputs=str(tmp_path / "run"),
        restart=False,
        geometry=GeometryConfig(tolerance=0.0),
        event=EventConfig(),
    )
    actor_obj = object.__new__(_actor._RayNetworkActor)
    actor_obj._config = cfg
    actor_obj._network = ReactionNetwork(
        path=tmp_path / "run" / "event",
        restart=False,
        config=cfg.event,
    )
    rxn = _sample_reaction()
    actor_obj._network.write_event(rxn, "c1", "s1", persist=True)

    specs, pattern_store = asyncio.run(actor_obj.export_match_bundle())
    assert len(specs) == 2  # forward + reverse
    assert len(pattern_store) >= 1

    sys_obj = System.from_ase(Octahedron("Pd", 8))
    chunk_out = _worker_pool._run_match_chunk_impl(
        cfg, sys_obj, specs, pattern_store
    )
    for (rk, is_fwd, pat_key, tol), (rk2, is_fwd2, res_chunk) in zip(
        specs, chunk_out, strict=True
    ):
        assert (rk, is_fwd) == (rk2, is_fwd2)
        _, _, res_single = compute_match(
            config=cfg,
            system=sys_obj,
            rxn_is_forward=is_fwd,
            rxn_key=rk,
            pattern=pattern_store[pat_key],
            tolerance=tol,
        )
        if res_single is None:
            assert res_chunk is None
        else:
            np.testing.assert_array_equal(res_chunk, res_single)


def test_ray_explore_systems_deduplicates_clusters_and_pipelines(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Two systems sharing a cluster optimize and explore it only once."""
    cfg = Config(
        atoms=None,
        bonds=None,
        system=None,
        calculator=None,
        outputs=str(tmp_path / "run"),
        restart=False,
        exploration=ExplConfig(
            maxconfidence=1.0,
            maxtry=10,
            batch_size=4,
            rng_seed=42,
            thetacutoff=-1.0,
        ),
        event=EventConfig(),
    )
    net = ReactionNetwork(
        path=tmp_path / "run" / "event",
        restart=False,
        config=cfg.event,
    )
    actor_obj = object.__new__(_actor._RayNetworkActor)
    actor_obj._config = cfg
    actor_obj._network = net

    rxn = _sample_reaction()
    d = DATA / "for-match" / "desorption"
    cluster_shared = Cluster.read_npz(d / "Pd49.npz")
    ck = cluster_shared.get_key_for_metadata(False)

    # Fake pool executing in-process with 2 slots; tracks submitted calls.
    class _FakePool:
        size = 2

        def __init__(self) -> None:
            self._queue: deque[tuple[str, tuple, dict, Any]] = deque()
            self.submitted_methods: list[str] = []

        @property
        def inflight_count(self) -> int:
            return len(self._queue)

        def has_idle(self) -> bool:
            return len(self._queue) < self.size

        def submit(self, method: str, *args: Any, meta: Any = None, **kw: Any):
            self.submitted_methods.append(method)
            self._queue.append((method, args, kw, meta))
            return f"ref-{len(self.submitted_methods)}"

        def wait_batch(self, *, max_returns: int = 16, timeout=0.05):
            out = []
            while self._queue and len(out) < max_returns:
                method, args, kw, meta = self._queue.popleft()
                if method == "run_optimization":
                    out.append(
                        (
                            HelperOptimizationResult(
                                result=cluster_shared,
                                message="opt ok",
                                graph_label=args[1],
                            ),
                            meta,
                            None,
                        )
                    )
                elif method == "run_dimer":
                    spec = kw["attempt_spec"]
                    # dir_id=0 returns new rxn, dir_id>=1 returns pre-vib old
                    if spec.dir_id == 0:
                        res = HelperDimerResult(
                            result=rxn,
                            message="dimer ok",
                            for_cluster=ck,
                            for_system=spec.for_system,
                            already_simplified=True,
                            dir_id=spec.dir_id,
                            batch_id=spec.batch_id,
                            seed=spec.seed,
                            strategy=spec.strategy,
                        )
                    else:
                        res = HelperDimerResult(
                            result=None,
                            message="dimer old",
                            for_cluster=ck,
                            for_system=spec.for_system,
                            matched_event_hash=rxn.hash,
                            is_pre_vib_old=True,
                            dir_id=spec.dir_id,
                            batch_id=spec.batch_id,
                            seed=spec.seed,
                            strategy=spec.strategy,
                        )
                    out.append((res, meta, None))
            return out

    fake_pool = _FakePool()

    def fake_actor_call(_actor_handle, method: str, *args: Any, **kw: Any):
        return asyncio.run(getattr(actor_obj, method)(*args, **kw))

    monkeypatch.setattr(_expl, "actor_call", fake_actor_call)
    monkeypatch.setattr(_expl.ray, "put", lambda x: x)

    class _DummyRayRunner(_expl.RayExplorationMixin):
        def __init__(self) -> None:
            self.actor = actor_obj
            self.config = cfg
            self.worker_pool = fake_pool
            self.gas_lst = []
            self.logger = SimpleNamespace(
                info=lambda *a, **k: None,
                warning=lambda *a, **k: None,
            )

        def analysis(self, system: Any):
            return {(True, 1, ck): cluster_shared}, str(system), -10.0

    runner = _DummyRayRunner()
    out = runner.explore_systems({"sysA": "sysA", "sysB": "sysB"})
    assert out == {"sysA": (True, -10.0), "sysB": (True, -10.0)}
    # Shared cluster optimized ONCE across both systems!
    assert fake_pool.submitted_methods.count("run_optimization") == 1
    # Stopped via LegacyXuWilliamsRule(confidence=1.0) after 1 new + 2 old
    # (dir_id=0, 1, 2) without issuing all maxtry=10!
    assert fake_pool.submitted_methods.count("run_dimer") <= 4
    assert net.recorder.cluster[ck].hits == {rxn.hash: 3}
    assert net.recorder.cluster[ck].next_dir_id == 3


def test_real_ray_compute_worker_pool_lifecycle(tmp_path: Path) -> None:
    """Smoke test RayComputeWorkerPool startup, dispatch, wait_batch & close."""
    import ray

    started = not ray.is_initialized()
    try:
        if started:
            ray.init(
                ignore_reinit_error=True,
                num_cpus=2,
                include_dashboard=False,
            )
        from rxnetgen.config.calculator import EMTCalcConfig

        cfg = Config(
            atoms=None,
            bonds=None,
            system=None,
            calculator=EMTCalcConfig(),
            outputs=str(tmp_path / "run"),
            parallel_workers=2,
            parallel_ncpus_for_tasks=1,
            parallel_ngpus_for_tasks=0.0,
            ray_worker_mode="actor_pool",
        )
        pool = _worker_pool.create_compute_pool(cfg, pool_size=2)
        assert isinstance(pool, _worker_pool.RayComputeWorkerPool)
        assert pool.size == 2
        assert pool.has_idle()

        rxn = _sample_reaction()
        from ase.cluster import Octahedron

        sys_obj = System.from_ase(Octahedron("Pd", 8))
        pat_store = {"r": rxn.R, "p": rxn.P}
        sys_ref = ray.put(sys_obj)
        pat_ref = ray.put(pat_store)

        pool.submit(
            "run_match_chunk",
            sys_ref,
            [(rxn.hash, True, "r", 0.0)],
            pat_ref,
            meta="m1",
        )
        pool.submit(
            "run_match_chunk",
            sys_ref,
            [(rxn.hash, False, "p", 0.0)],
            pat_ref,
            meta="m2",
        )
        assert not pool.has_idle()
        done = pool.drain()
        assert len(done) == 2
        assert all(exc is None for _, _, exc in done)
        assert pool.has_idle()

        # Both workers now cache sys_ref (LRU) and pat_ref (latest_slots).
        assert sys_ref.hex() in pool._slot_caches[0].lru_refs
        assert (
            pool._slot_caches[0].latest_slots["pattern_store"] == pat_ref.hex()
        )
        # Subsequent call on worker 0 elides both Plasma ObjectRefs!
        c_args, c_kw, _ = pool._prepare_cached_call(
            0,
            "run_match_chunk",
            (sys_ref, [(rxn.hash, True, "r", 0.0)], pat_ref),
            {},
        )
        assert c_args[0] == (_worker_pool._CACHE_SENTINEL, None, sys_ref.hex())
        assert c_args[2] == (
            _worker_pool._CACHE_SENTINEL,
            "pattern_store",
            pat_ref.hex(),
        )
        assert "_cache_put" not in c_kw

        # Regression: run_one() must run on a pooled worker without deadlocking
        # even when pool.size == cluster num_cpus (all CPUs held by the pool).
        one_res = pool.run_one(
            "run_match_chunk",
            sys_ref,
            [(rxn.hash, True, "r", 0.0)],
            pat_ref,
        )
        assert len(one_res) == 1
        assert pool.has_idle()
        assert pool.inflight_count == 0
        pool.close()
    finally:
        if started and ray.is_initialized():
            ray.shutdown()


def test_compute_pool_size_driver_cpu_headroom(monkeypatch) -> None:
    """Auto CPU headroom reserves 1 CPU on >=4-CPU auto-sized clusters."""
    monkeypatch.setattr(_worker_pool.ray, "is_initialized", lambda: True)

    def _size(
        total_cpus: int,
        *,
        workers: int = 0,
        ncpus: int = 1,
        reserve: int = -1,
    ) -> int:
        monkeypatch.setattr(
            _worker_pool.ray,
            "cluster_resources",
            lambda: {"CPU": float(total_cpus)},
        )
        cfg = Config(
            atoms=None,
            bonds=None,
            system=None,
            calculator=None,
            parallel_workers=workers,
            parallel_ncpus_for_tasks=ncpus,
            ray_reserve_driver_cpus=reserve,
        )
        return _worker_pool.compute_pool_size(cfg)

    # Auto headroom on >=4 CPUs when auto-sizing (parallel_workers=0)
    assert _size(8, workers=0, reserve=-1) == 7
    assert _size(128, workers=0, reserve=-1) == 127
    # Small 2-CPU test clusters keep all 2 slots
    assert _size(2, workers=0, reserve=-1) == 2
    # Explicit parallel_workers is honored directly under auto reserve
    assert _size(8, workers=4, reserve=-1) == 4
    # Explicit reserve=0 disables headroom; reserve=2 subtracts 2 CPUs
    assert _size(8, workers=0, reserve=0) == 8
    assert _size(8, workers=0, reserve=2) == 6
    assert _size(32, workers=0, ncpus=4, reserve=2) == 7


def test_wait_ready_refs_zero_sleep_drain(monkeypatch) -> None:
    """wait_batch wakes immediately on 1st completion and drains ready refs."""
    calls: list[tuple[list[Any], int, Any]] = []

    def fake_wait(refs, *, num_returns=1, timeout=None):
        calls.append((list(refs), num_returns, timeout))
        if timeout == 0.0:
            return [refs[0]], list(refs[1:])
        return list(refs[:num_returns]), list(refs[num_returns:])

    monkeypatch.setattr(_worker_pool.ray, "wait", fake_wait)

    done = _worker_pool._wait_ready_refs(
        ["r0", "r1", "r2"], max_returns=3, timeout=0.0
    )
    assert done == ["r0", "r1"]
    assert calls[0] == (["r0", "r1", "r2"], 1, None)
    assert calls[1] == (["r1", "r2"], 2, 0.0)

    calls.clear()
    done_all = _worker_pool._wait_ready_refs(
        ["r0", "r1", "r2"], max_returns=3, timeout=None
    )
    assert done_all == ["r0", "r1", "r2"]
    assert calls == [(["r0", "r1", "r2"], 3, None)]


def test_network_batch_io_buffers_and_flushes_cleanly(tmp_path: Path) -> None:
    """ReactionNetwork.batch_io buffers writes and skips superseded journal."""
    net = ReactionNetwork(
        path=tmp_path / "event",
        restart=False,
        config=EventConfig(),
    )
    journal_path = tmp_path / "event" / "journal.jsonl"
    attempts_path = tmp_path / "event" / "attempts.jsonl"

    with net.batch_io():
        net.advance_cluster_dir_id("c1", 1, persist=False)
        net.record_audit(
            AttemptAuditRecord(
                attempt_id="dimer:c1:0",
                kind="dimer",
                cluster_key="c1",
                outcome="fail",
                dir_id=0,
            )
        )
        # Still buffered in memory until batch_io exits
        assert not journal_path.exists()
        assert not attempts_path.exists()

    assert journal_path.exists()
    assert len(journal_path.read_text().strip().splitlines()) == 1
    assert len(attempts_path.read_text().strip().splitlines()) == 1

    # When persistence() runs inside batch_io, journal is compacted away
    # while new audit lines are flushed to attempts.jsonl.
    with net.batch_io():
        net.advance_cluster_dir_id("c1", 2, persist=False)
        net.record_audit(
            AttemptAuditRecord(
                attempt_id="dimer:c1:1",
                kind="dimer",
                cluster_key="c1",
                outcome="fail",
                dir_id=1,
            )
        )
        net.persistence()

    assert not journal_path.exists()
    assert len(attempts_path.read_text().strip().splitlines()) == 2


def test_actor_fused_rpcs_and_batched_reconstruction(tmp_path: Path) -> None:
    """Fused prepare/finish RPCs and record_reconstruction_batch work."""
    cfg = Config(
        atoms=None,
        bonds=None,
        system=None,
        calculator=None,
        outputs=str(tmp_path / "run"),
        restart=False,
        geometry=GeometryConfig(tolerance=0.2, reconstruction_check=True),
        event=EventConfig(),
    )
    actor_obj = object.__new__(_actor._RayNetworkActor)
    actor_obj._config = cfg
    actor_obj._network = ReactionNetwork(
        path=tmp_path / "run" / "event",
        restart=False,
        config=cfg.event,
    )
    rxn = _sample_reaction()
    actor_obj._network.write_event(rxn, "c1", "s1", persist=True)

    from ase.cluster import Octahedron

    sys_obj = System.from_ase(
        Octahedron("Pd", 4), parse_atoms_is_outer_or_not=True
    )
    cluster = Cluster.from_select(sys_obj, np.array([0]), method="distance")
    ck = cluster.get_key_for_metadata(False)
    actor_obj._network.write_sysgraph(cluster, "cluster")

    cached, snap = asyncio.run(
        actor_obj.prepare_exploration_batch({ck: cluster})
    )
    assert ck in cached
    assert rxn.hash in snap["known_events"]

    cov_map = asyncio.run(actor_obj.finish_exploration_batch([ck]))
    assert ck in cov_map

    batch_atoms = asyncio.run(
        actor_obj.batch_read_atoms([ck, "missing-key"], "cluster")
    )
    assert list(batch_atoms.keys()) == [ck]

    recon = asyncio.run(
        actor_obj.record_reconstruction_batch(
            [(rxn.hash, 0.001), (rxn.hash, 9.0)]
        )
    )
    assert len(recon) == 2
    assert recon[0][2] is True
    assert recon[1][2] is False


def test_scheduler_lpt_ordering_and_dynamic_work_stealing() -> None:
    """Scheduler prioritizes heavy clusters and steals idle slots safely."""
    from rxnetgen.runner.common._orchestrator import (
        GlobalExplorationScheduler,
        OptWorkItem,
    )

    class _SizedCluster:
        def __init__(self, key: str, natoms: int, nfix: int) -> None:
            self._key = key
            self._n = natoms
            self.idx_fix = np.arange(nfix)

        def __len__(self) -> int:
            return self._n

        def get_key_for_metadata(self, _use_pos: bool = False) -> str:
            return self._key

    cfg = Config(
        atoms=None,
        bonds=None,
        system=None,
        calculator=None,
        exploration=ExplConfig(
            maxtry=32,
            batch_size=4,
            stopping_rule="fixed_budget",
            thetacutoff=-1.0,
        ),
    )
    sched = GlobalExplorationScheduler(
        cfg, max_inflight_per_cluster=4, pool_size=8
    )
    small = _SizedCluster("small", 40, 25)  # 15 free
    heavy = _SizedCluster("heavy", 200, 120)  # 80 free
    mid = _SizedCluster("mid", 100, 60)  # 40 free

    for cl in (small, heavy, mid):
        sched.enqueue_optimization(
            OptWorkItem(cluster_key=cl._key, cluster=cl, labels=[])  # type: ignore[arg-type]
        )
    sched.sort_optimizations_lpt()
    opt_order = [
        sched.pop_next_work().cluster_key  # type: ignore[union-attr]
        for _ in range(3)
    ]
    assert opt_order == ["heavy", "mid", "small"]

    # Register light cluster first, then heavy cluster: heavy moves to front.
    sched.register_surface_cluster(small, for_system="s1")  # type: ignore[arg-type]
    sched.register_surface_cluster(heavy, for_system="s1")  # type: ignore[arg-type]
    first = sched.pop_next_work()
    assert first is not None and first.cluster_key == "heavy"

    # When only 1 active cluster remains on pool_size=8 (fixed_budget, no
    # frozen SPs), dynamic work-stealing scales past batch_size=4 up to 8.
    sched.dimer_states["small"].mark_stopped(0)
    issued = 1
    while sched.pop_next_work() is not None and issued < 12:
        issued += 1
    assert issued == 8

    # With frozen SPs (thetacutoff > 0), awaiting_batch_close strictly blocks
    # issuing across the batch boundary.
    cfg_ips = Config(
        atoms=None,
        bonds=None,
        system=None,
        calculator=None,
        exploration=ExplConfig(
            maxtry=16,
            batch_size=4,
            stopping_rule="fixed_budget",
            thetacutoff=15.0,
        ),
    )
    sched_ips = GlobalExplorationScheduler(
        cfg_ips, max_inflight_per_cluster=4, pool_size=8
    )
    sched_ips.register_surface_cluster(heavy, for_system="s1")  # type: ignore[arg-type]
    st = sched_ips.dimer_states["heavy"]
    st.awaiting_batch_close = True
    assert sched_ips.pop_next_work() is None
    st.awaiting_batch_close = False
    assert sched_ips.pop_next_work() is not None


def test_compact_adsorbate_work_item_and_clean_opt_message(
    monkeypatch,
) -> None:
    """AdsWorkItem carries only adsorbate atoms; opt msg omits trajectory."""
    from ase import Atoms
    from graphatoms.system import Gas
    from rxnetgen.runner.common import _helper_tasks
    from rxnetgen.runner.common._orchestrator import build_adsorption_items

    d = DATA / "for-match" / "desorption"
    cluster = Cluster.read_npz(d / "Pd49.npz")
    gas = Gas.from_name("CO")
    cfg = Config(
        atoms=None,
        bonds=None,
        system=None,
        calculator=None,
        exploration=ExplConfig(maxtry=3, nfibonacci=10, rng_seed=7),
    )
    items = build_adsorption_items(cfg, cluster, gas, for_system="s1")
    assert 1 <= len(items) <= 3
    for it in items:
        assert it.initial_atoms is None
        assert it.adsorbate_atoms is not None
        assert len(it.adsorbate_atoms) == len(gas)

    # compute_optimization must NOT dump Atoms(...) trajectory into message.
    dummy_detail = SimpleNamespace(
        graph_or_msg=gas,
        graph_label="CO-test",
        trajectory=[Atoms("CO", positions=[[0, 0, 0], [0, 0, 1.13]])],
        cost_time=0.05,
        soft_modes=None,
    )
    monkeypatch.setattr(
        _helper_tasks.funcs,
        "helper_optimization_detailed",
        lambda **_kw: dummy_detail,
    )
    opt_res = _helper_tasks.compute_optimization(cfg, gas, "CO-test")
    assert "Atoms(" not in opt_res.message
    assert "CO-test" in opt_res.message


def _verify_dynamic_match_chunks(
    cfg: Config,
    sys_a: System,
    monkeypatch,
) -> None:
    """Helper testing dynamic chunk sizing in ``RayOTFKMC._solve_matching``."""
    from rxnetgen.runner.ray import otfkmc as ray_otfkmc

    submitted_chunks: list[list[tuple[str, float]]] = []

    class _MatchPool:
        size = 4

        def __init__(self) -> None:
            self._q: deque[list[tuple[str, float]]] = deque()

        @property
        def inflight_count(self) -> int:
            return len(self._q)

        def has_idle(self) -> bool:
            return len(self._q) < self.size

        def submit(self, method: str, *args, **_kw):
            assert method == "run_match_unique_chunk"
            chunk = list(args[1])
            submitted_chunks.append(chunk)
            self._q.append(chunk)

        def wait_batch(self, *, max_returns: int = 16, timeout=0.0):
            out = []
            while self._q and len(out) < max_returns:
                ch = self._q.popleft()
                out.append(([(pk, tol, None) for pk, tol in ch], None, None))
            return out

    pats = {f"p{i}": sys_a for i in range(8)}
    specs = [(f"p{i}", 0.0) for i in range(8)]
    pat_to_rxns = {(f"p{i}", 0.0): [(f"r{i}", True)] for i in range(8)}

    def fake_match_actor(_actor, method: str, *_a, **_kw):
        if method == "key_rxn":
            return [f"r{i}" for i in range(8)]
        if method == "export_dedup_match_bundle":
            return specs, pat_to_rxns, pats
        raise AssertionError(method)

    monkeypatch.setattr(ray_otfkmc, "actor_call", fake_match_actor)
    monkeypatch.setattr(ray_otfkmc.ray, "put", lambda x: x)
    monkeypatch.setattr(
        ray_otfkmc, "pattern_can_match_system", lambda *_a, **_kw: True
    )

    kmc = object.__new__(ray_otfkmc.RayOTFKMC)
    kmc.config = cfg
    kmc._actor = None
    kmc._worker_pool = _MatchPool()
    kmc._pattern_cache = {}
    kmc._pattern_ref = None
    kmc._inc_state = ray_otfkmc.IncrementalKMCState()
    kmc._solve_matching(sys_a)
    assert len(submitted_chunks) == 8
    assert all(len(c) == 1 for c in submitted_chunks)


def test_parallel_analysis_batch_and_dynamic_match_chunks(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """analysis_batch optimizes uncached systems in parallel; match fans out."""
    from ase.cluster import Octahedron
    from rxnetgen.runner.ray import _runner

    cfg = Config(
        atoms=None,
        bonds=None,
        system=None,
        calculator=None,
        outputs=str(tmp_path / "run"),
        restart=False,
        ray_match_chunk_size=64,
        geometry=GeometryConfig(tolerance=0.0),
        exploration=ExplConfig(optimization_for_system=True),
        event=EventConfig(),
    )
    sys_a = System.from_ase(
        Octahedron("Pd", 3), parse_atoms_is_outer_or_not=True
    )
    sys_b = System.from_ase(
        Octahedron("Pd", 4), parse_atoms_is_outer_or_not=True
    )
    sys_c = System.from_ase(
        Octahedron("Pd", 5), parse_atoms_is_outer_or_not=True
    )

    sk_a = sys_a.get_key_for_metadata(False)
    sk_b = sys_b.get_key_for_metadata(False)
    sk_c = sys_c.get_key_for_metadata(False)
    actor_calls: list[str] = []

    def fake_actor_call(_actor, method: str, *args, **_kw):
        actor_calls.append(method)
        if method == "batch_read_sysgraphs":
            return {sk_a: sys_a}
        if method == "batch_write_sysgraph":
            return [True] * len(args[0])
        raise AssertionError(method)

    class _OptPool:
        size = 4

        def __init__(self) -> None:
            self._q: deque[tuple[Any, Any]] = deque()
            self.max_inflight = 0

        @property
        def inflight_count(self) -> int:
            return len(self._q)

        def has_idle(self) -> bool:
            return len(self._q) < self.size

        def submit(self, method: str, *args, meta=None, **_kw):
            assert method == "run_optimization"
            self._q.append((args[0], meta))
            self.max_inflight = max(self.max_inflight, len(self._q))

        def wait_batch(self, *, max_returns: int = 16, timeout=0.0):
            out = []
            while self._q and len(out) < max_returns:
                graph, meta = self._q.popleft()
                out.append(
                    (
                        HelperOptimizationResult(
                            result=graph, message="ok", graph_label=meta
                        ),
                        meta,
                        None,
                    )
                )
            return out

    monkeypatch.setattr(_runner, "actor_call", fake_actor_call)
    monkeypatch.setattr(
        _runner, "find_clusters", lambda _c, s, _g, _l: ({}, 0.0)
    )

    runner = object.__new__(_runner.RayRunnerBase)
    runner.config = cfg
    runner._actor = None
    runner._worker_pool = _OptPool()
    runner._gas_lst = []
    runner._gas_sticking = {}
    runner.logger = SimpleNamespace(
        info=lambda *a, **k: None,
        warning=lambda *a, **k: None,
        error=lambda *a, **k: None,
    )

    res = runner.analysis_batch({"a": sys_a, "b": sys_b, "c": sys_c})
    assert set(res.keys()) == {"a", "b", "c"}
    assert res["a"][1] == sk_a and res["b"][1] == sk_b and res["c"][1] == sk_c
    assert runner._worker_pool.max_inflight == 2
    assert actor_calls == ["batch_read_sysgraphs", "batch_write_sysgraph"]

    _verify_dynamic_match_chunks(cfg, sys_a, monkeypatch)


def test_actor_scoped_snapshot_incremental_keys_and_apply_info(
    tmp_path: Path,
) -> None:
    """Scoped snapshots, incremental bundles, and TS-free apply info RPC."""
    from ase.cluster import Octahedron

    cfg = Config(
        atoms=None,
        bonds=None,
        system=None,
        calculator=None,
        outputs=str(tmp_path / "run"),
        restart=False,
        geometry=GeometryConfig(tolerance=0.2, reconstruction_check=True),
        event=EventConfig(),
    )
    actor_obj = object.__new__(_actor._RayNetworkActor)
    actor_obj._config = cfg
    actor_obj._network = ReactionNetwork(
        path=tmp_path / "run" / "event",
        restart=False,
        config=cfg.event,
    )
    rxn = _sample_reaction()
    actor_obj._network.write_event(rxn, "c1", "s1", persist=False)

    # Seed Known-SPs & soft modes on both c1 (active) and c_other (unrelated)
    actor_obj._network.scheduler.add_known_sp(
        "c1", rxn.hash, np.array([1.0, 0.0, 0.0])
    )
    actor_obj._network.scheduler.add_known_sp(
        "c_other", "other_ev", np.array([0.0, 1.0, 0.0])
    )
    actor_obj._network.set_cluster_soft_modes(
        "c1", np.array([[1.0, 0.0, 0.0]]), persist=False
    )
    actor_obj._network.set_cluster_soft_modes(
        "c_other", np.array([[0.0, 1.0, 0.0]]), persist=False
    )

    sys_obj = System.from_ase(
        Octahedron("Pd", 3), parse_atoms_is_outer_or_not=True
    )
    cluster = Cluster.from_select(sys_obj, np.array([0]), method="distance")

    # Scoped snapshot only includes requested cluster_keys ("c1") and excludes
    # already-known event fingerprints when known_event_keys is passed.
    _, snap_full = asyncio.run(
        actor_obj.prepare_exploration_batch({"c1": cluster})
    )
    assert list(snap_full["known_sps"].keys()) == ["c1"]
    assert list(snap_full["soft_modes"].keys()) == ["c1"]
    assert rxn.hash in snap_full["known_events"]

    _, snap_delta = asyncio.run(
        actor_obj.prepare_exploration_batch(
            {"c1": cluster},
            known_event_keys=[rxn.hash],
        )
    )
    assert snap_delta["known_events"] == {}

    # Single TS-free RPC read_event_apply_info returns (info, ApplyPayload, tol)
    info, payload, tol = asyncio.run(actor_obj.read_event_apply_info(rxn.hash))
    assert info.key_rxn == rxn.hash
    assert len(payload.R) == len(rxn.R)
    assert tol == pytest.approx(0.2)

    # Incremental export_apply_bundle_light skips cached payloads but still
    # reports fresh per-event tolerances.
    new_pl, tols = asyncio.run(
        actor_obj.export_apply_bundle_light(
            [rxn.hash], cached_rxn_keys=[rxn.hash]
        )
    )
    assert new_pl == {}
    assert tols[rxn.hash] == pytest.approx(0.2)


def test_ray_init_local_dashboard_disabled_unless_cluster_or_env(
    monkeypatch,
) -> None:
    """RayRunnerBase._init_ray disables dashboard locally, not on clusters."""
    from rxnetgen.runner.ray import _runner

    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(_runner.ray, "is_initialized", lambda: False)
    monkeypatch.setattr(_runner.ray, "init", lambda **kw: calls.append(kw))
    monkeypatch.delenv("RAY_ADDRESS", raising=False)
    monkeypatch.delenv("RXNETGEN_RAY_DASHBOARD", raising=False)

    runner = object.__new__(_runner.RayRunnerBase)
    runner.config = SimpleNamespace(parallel_workers=4)

    runner._init_ray()
    assert calls[-1]["include_dashboard"] is False
    assert calls[-1]["num_cpus"] == 4

    monkeypatch.setenv("RAY_ADDRESS", "auto")
    runner._init_ray()
    assert "include_dashboard" not in calls[-1]

    monkeypatch.delenv("RAY_ADDRESS", raising=False)
    monkeypatch.setenv("RXNETGEN_RAY_DASHBOARD", "1")
    runner._init_ray()
    assert "include_dashboard" not in calls[-1]


def test_worker_cache_affinity_and_latest_slot_replacement() -> None:
    """_WorkerSlotCache + _RayComputeWorker._resolve_arg handle LRU & slots."""
    worker_cls = _worker_pool._RayComputeWorker.__ray_metadata__.modified_class
    worker = object.__new__(worker_cls)
    worker._lru_cache = _worker_pool.OrderedDict()
    worker._latest_slots = {}

    obj_a = {"k": "a"}
    obj_b = {"k": "b"}
    assert (
        worker._resolve_arg("cluster", obj_a, {"cluster": ("ref-a", False)})
        is obj_a
    )
    assert (
        worker._resolve_arg(
            "cluster",
            (_worker_pool._CACHE_SENTINEL, None, "ref-a"),
            None,
        )
        is obj_a
    )

    # Latest-slot replaces superseded snapshot immediately
    assert (
        worker._resolve_arg(
            "known_events", obj_a, {"known_events": ("ev-1", True)}
        )
        is obj_a
    )
    assert (
        worker._resolve_arg(
            "known_events", obj_b, {"known_events": ("ev-2", True)}
        )
        is obj_b
    )
    assert (
        worker._resolve_arg(
            "known_events",
            (_worker_pool._CACHE_SENTINEL, "known_events", "ev-2"),
            None,
        )
        is obj_b
    )

    # Affinity picks the idle worker that already holds the primary ref
    pool = object.__new__(_worker_pool.RayComputeWorkerPool)
    pool._idle = deque([0, 1])
    pool._slot_caches = [
        _worker_pool._WorkerSlotCache(),
        _worker_pool._WorkerSlotCache(),
    ]
    pool._slot_caches[1].apply_updates([("cluster", "ref-a", False)])
    assert pool._pick_idle_worker("ref-a") == 1
    assert list(pool._idle) == [0]
