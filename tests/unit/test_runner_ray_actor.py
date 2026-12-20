"""Unit tests for the Ray-native runner plumbing."""

from __future__ import annotations

import ast
import asyncio
import inspect
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("ray")

from rxnetgen.config import EventConfig, ExplConfig, GeometryConfig  # noqa: E402
from rxnetgen.network._recorder import OldNewRecorder4Confidence  # noqa: E402
from rxnetgen.runner.common._helper_tasks import (  # noqa: E402
    HelperNebResult,
    HelperOptimizationResult,
)
from rxnetgen.runner.ray import _actor, _expl, _runner, _tasks  # noqa: E402
from rxnetgen.runner.ray._runner import RayRunnerBase  # noqa: E402


def _async_methods(cls) -> list[ast.AsyncFunctionDef]:
    tree = ast.parse(inspect.getsource(cls))
    return [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.AsyncFunctionDef)
    ]


def test_actor_methods_have_no_internal_await() -> None:
    """The actor relies on method bodies being atomic (no await)."""
    methods = _async_methods(_actor._RayNetworkActor)
    assert methods
    for method in methods:
        for node in ast.walk(method):
            assert not isinstance(node, ast.Await), method.name
            assert not isinstance(node, ast.AsyncFor), method.name
            assert not isinstance(node, ast.AsyncWith), method.name


def test_ray_runner_does_not_keep_network_or_executor() -> None:
    assert "network" not in dir(RayRunnerBase)
    assert "executor" not in dir(RayRunnerBase)


def test_ray_tasks_do_not_construct_the_network() -> None:
    source = inspect.getsource(_tasks)
    assert "ReactionNetwork.from_config" not in source
    assert "ReactionNetwork(" not in source


def test_ray_tasks_are_remote_functions() -> None:
    for task in (
        _tasks.pure_task_optimization,
        _tasks.pure_task_dimer,
        _tasks.pure_task_neb,
        _tasks.pure_task_adsorption,
        _tasks.pure_task_match_chunk,
        _tasks.pure_task_match_unique_chunk,
        _tasks.pure_task_apply_chunk,
        _tasks.pure_task_recycle_event,
    ):
        assert hasattr(task, "remote")


def test_submit_task_injects_config_and_num_cpus() -> None:
    calls: list[tuple[tuple, dict]] = []

    class _FakeOptions:
        def options(self, **kwargs):
            calls.append(((), kwargs))
            return self

        def remote(self, *args, **kwargs):
            calls.append((args, kwargs))
            return "ref"

    class _Config:
        parallel_ncpus_for_tasks = 2

    assert (
        _tasks.submit_task(
            _FakeOptions(),
            actor="the-actor",
            config=_Config(),
            value=1,
        )
        == "ref"
    )
    assert calls[0][1] == {"num_cpus": 2}
    forwarded = calls[1][1]
    assert forwarded["actor"] == "the-actor"
    assert isinstance(forwarded["config"], _Config)
    assert forwarded["value"] == 1


def test_runner_exports_ray_runners_lazily() -> None:
    import rxnetgen.runner as runner

    assert runner.RayOnTheFlyKMC is runner.RayOTFKMC
    assert runner.RayReactionNetworkGenerator.__name__ == (
        "RayReactionNetworkGenerator"
    )
    assert callable(runner.run_ray)


def test_ray_optional_dependency_helper() -> None:
    from rxnetgen.runner.ray._optional import (
        RAY_INSTALL_HINT,
        RayNotInstalledError,
        require_ray,
    )

    assert issubclass(RayNotInstalledError, ImportError)
    assert "rxnetgen[ray]" in RAY_INSTALL_HINT
    require_ray()


def _make_fake_bulk_actor_call(
    recorded_bulk: set[str],
    written_clusters: list[str],
):
    """Build fake ``actor_call`` recording writes and bulk additions."""

    def fake_actor_call(actor, method, *args, **kwargs):
        if method == "prepare_exploration_batch":
            return {}, {
                "finished_clusters": set(),
                "cluster_next_dir_ids": {},
                "cluster_ip_sps_disabled": {},
                "cluster_pre_ts_vib_disabled": {},
                "cluster_min_ea": {},
                "finished_adsorptions": set(),
                "explored_bulk": set(recorded_bulk),
                "known_events": {},
                "known_sps": {},
                "soft_modes": {},
                "gas_cache": {},
            }
        if method == "record_attempt_batch":
            acks = []
            for item in args[0]:
                op = item["op"]
                if op == "write_sysgraph":
                    written_clusters.append(item["cluster_key"])
                    acks.append(
                        {
                            "op": op,
                            "is_new": True,
                            "cluster_key": item["cluster_key"],
                        }
                    )
                elif op == "found":
                    acks.append(
                        {
                            "op": op,
                            "cluster_key": item["for_cluster"],
                            "label": "fail",
                            "event_hash": "",
                            "is_new": False,
                            "is_late": False,
                            "finished": False,
                        }
                    )
                elif op == "add_bulk":
                    recorded_bulk.add(item["label"])
                    acks.append({"op": op, "label": item["label"]})
                else:
                    acks.append({"op": op})
            return acks
        if method == "finish_exploration_batch":
            return {
                ck: SimpleNamespace(summary_str=lambda: "done")
                for ck in args[0]
            }
        raise AssertionError(method)

    return fake_actor_call


def test_ray_explore_systems_records_bulk_and_drops_failed_opt(
    monkeypatch,
) -> None:
    """RayExplorationMixin commits bulk NEB and skips failed optimizations."""
    from ase.cluster.octahedron import Octahedron
    from graphatoms.system import Cluster, System

    system = System.from_ase(
        Octahedron("Cu", 6),
        parse_atoms_is_outer_or_not=True,
    )
    index = int(np.argmin(np.linalg.norm(system.positions, axis=1)))
    bulk_cluster = Cluster.from_select(
        system, np.asarray([index]), method="distance"
    ).model_copy(update={"energy": -10.0, "fmax": 0.001})
    bulk_ck = bulk_cluster.get_key_for_metadata(False)
    bad_cluster = Cluster.from_select(
        system, np.asarray([0]), method="distance"
    )

    recorded_bulk: set[str] = set()
    written_clusters: list[str] = []
    fake_actor_call = _make_fake_bulk_actor_call(
        recorded_bulk, written_clusters
    )

    class _FakePool:
        size = 2

        def __init__(self) -> None:
            self._q: list[tuple] = []

        @property
        def inflight_count(self) -> int:
            return len(self._q)

        def has_idle(self) -> bool:
            return len(self._q) < self.size

        def submit(self, method: str, *args, meta=None, **kwargs) -> None:
            if method == "run_optimization":
                ck = args[1]
                res = (
                    HelperOptimizationResult(
                        result=bulk_cluster, message="opt ok", graph_label=ck
                    )
                    if ck == bulk_ck
                    else HelperOptimizationResult(
                        result=None, message="opt fail", graph_label=ck
                    )
                )
            elif method == "run_neb":
                res = HelperNebResult(
                    result=None,
                    message="neb fail",
                    candidate_key=kwargs["candidate_key"],
                    for_cluster=args[1],
                    for_system=kwargs["for_system"],
                    is_failed=True,
                )
            else:
                raise AssertionError(method)
            self._q.append((res, meta, None))

        def wait_batch(self, *, max_returns: int = 16, timeout=0.0):
            out = self._q[:max_returns]
            self._q = self._q[max_returns:]
            return out

    monkeypatch.setattr(_expl, "actor_call", fake_actor_call)
    monkeypatch.setattr(_expl.ray, "put", lambda x: x)

    class _DummyRunner(_expl.RayExplorationMixin):
        def __init__(self) -> None:
            self.actor = None
            self.worker_pool = _FakePool()
            self.gas_lst = []
            self.config = SimpleNamespace(
                event=EventConfig(check_frequency=False),
                exploration=ExplConfig(
                    allow_explore_bulk=True,
                    maxtry=2,
                    batch_size=2,
                ),
            )
            self.logger = SimpleNamespace(
                info=lambda *a, **kw: None,
                warning=lambda *a, **kw: None,
            )

        def analysis(self, sys_obj, **kwargs):
            return (
                {
                    (False, 1, bulk_cluster.hash): bulk_cluster,
                    (True, 1, bad_cluster.hash): bad_cluster,
                },
                "sys-1",
                -10.0,
            )

    runner = _DummyRunner()
    outcomes = runner.explore_systems({"s": None})
    assert outcomes["s"][0] is True
    assert written_clusters == [bulk_ck]
    assert len(recorded_bulk) > 0
    assert all(lbl.startswith(f"{bulk_ck}@") for lbl in recorded_bulk)


def test_ray_runner_analysis_returns_post_opt_system_key(monkeypatch) -> None:
    class _FakeSys:
        hash = "h"

        def __init__(self, key: str) -> None:
            self._key = key
            self.energy = -1.0

        def get_key_for_metadata(self, use_pos=False) -> str:
            return self._key

    sys_init = _FakeSys("old-key")
    sys_opt = _FakeSys("new-key")

    def fake_actor_call(actor, method, *args, **kwargs):
        if method == "contain_sysgraph":
            return False
        if method == "write_sysgraph":
            return True
        raise AssertionError(method)

    monkeypatch.setattr(_runner, "System", _FakeSys)
    monkeypatch.setattr(_runner, "actor_call", fake_actor_call)
    monkeypatch.setattr(
        _runner,
        "submit_task",
        lambda *a, **kw: HelperOptimizationResult(result=sys_opt, message="ok"),
    )
    monkeypatch.setattr(_runner.ray, "get", lambda x: x)
    monkeypatch.setattr(_runner, "find_clusters", lambda *a, **kw: ({}, -1.0))

    runner = object.__new__(RayRunnerBase)
    runner._actor = None  # type: ignore[assignment]
    runner._gas_sticking = {}
    runner._gas_lst = []
    runner.config = SimpleNamespace(
        exploration=SimpleNamespace(optimization_for_system=True),
        geometry=GeometryConfig(tolerance=0.0),
    )
    runner.logger = SimpleNamespace(
        info=lambda *a, **kw: None,
        warning=lambda *a, **kw: None,
        error=lambda *a, **kw: None,
    )
    _, key, energy = runner.analysis(sys_init)  # type: ignore[arg-type]
    assert key == "new-key"
    assert energy == pytest.approx(-1.0)


def test_actor_record_skip_and_bulk_methods_on_plain_dict() -> None:
    actor_obj = object.__new__(_actor._RayNetworkActor)
    actor_obj._network = SimpleNamespace(
        recorder=SimpleNamespace(
            cluster={},  # plain dict as after JSON reload
            bulk={"c1@k0"},
        )
    )
    asyncio.run(actor_obj.record_skip("c1"))
    assert isinstance(
        actor_obj._network.recorder.cluster["c1"],
        OldNewRecorder4Confidence,
    )
    assert actor_obj._network.recorder.cluster["c1"].skip == 1
    rem = asyncio.run(actor_obj.filter_bulk_candidates("c1", ["k0", "k1"]))
    assert rem == ["k1"]
    asyncio.run(actor_obj.add_bulk("c1@k1"))
    assert (
        asyncio.run(actor_obj.filter_bulk_candidates("c1", ["k0", "k1"])) == []
    )
