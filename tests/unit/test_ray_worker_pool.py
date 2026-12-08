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
    if started:
        ray.init(
            ignore_reinit_error=True,
            num_cpus=2,
            include_dashboard=False,
            logging_level="ERROR",
        )
    try:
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
        if started:
            ray.shutdown()
