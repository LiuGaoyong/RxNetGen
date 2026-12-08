"""Unit tests for the Ray-native runner plumbing."""

from __future__ import annotations

import ast
import inspect

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("ray")

from rxnetgen.config import GeometryConfig  # noqa: E402
from rxnetgen.network._recorder import OldNewRecorder4Confidence  # noqa: E402
from rxnetgen.runner.common._helper_tasks import (  # noqa: E402
    HelperNebResult,
    HelperOptimizationResult,
)
from rxnetgen.runner.ray import _actor, _expl, _runner, _tasks  # noqa: E402
from rxnetgen.runner.ray._runner import (  # noqa: E402
    RayRunnerBase,
)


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
        _tasks.task_optimization,
        _tasks.task_dimer,
        _tasks.task_neb,
        _tasks.task_adsorption,
        _tasks.task_match,
        _tasks.task_apply,
    ):
        assert hasattr(task, "remote")


def test_submit_task_injects_actor_and_num_cpus() -> None:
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


def test_task_neb_writes_results_and_marks_bulk_through_actor(
    monkeypatch,
) -> None:
    calls: list[tuple[str, tuple, dict]] = []

    def fake_actor_call(actor, method, *args, **kwargs):
        calls.append((method, args, kwargs))
        return "fail"

    fake_result = HelperNebResult(
        result=None,
        message="fake neb fail",
        candidate_key="0-0-1.00,0.00,0.00>2.00,0.00,0.00",
        for_cluster="Cu10-abc",
        for_system="sys-1",
        is_failed=True,
    )
    monkeypatch.setattr(_tasks, "actor_call", fake_actor_call)
    monkeypatch.setattr(_tasks, "compute_neb", lambda **kw: fake_result)

    class _Cluster:
        def get_key_for_metadata(self, use_pos=False):
            return "Cu10-abc"

    out = _tasks.task_neb._function(
        config=SimpleNamespace(event=SimpleNamespace(simplified_threshold=7.0)),
        cluster=_Cluster(),
        intermediate_atoms=None,
        final_atoms=None,
        actor=None,
        candidate_key="0-0-1.00,0.00,0.00>2.00,0.00,0.00",
        for_system="sys-1",
    )
    assert out is fake_result
    assert [c[0] for c in calls] == ["found", "add_bulk"]
    assert calls[0][2]["for_system"] == "sys-1"
    assert calls[1][1] == ("Cu10-abc@0-0-1.00,0.00,0.00>2.00,0.00,0.00",)


def test_ray_exploration_bulk_submit_and_collect(monkeypatch) -> None:
    from ase import Atoms
    from ase.cluster.octahedron import Octahedron
    from graphatoms.system import Cluster, System

    system = System.from_ase(
        Octahedron("Cu", 6),
        parse_atoms_is_outer_or_not=True,
    )
    index = int(np.argmin(np.linalg.norm(system.positions, axis=1)))
    cluster = Cluster.from_select(
        system, np.asarray([index]), method="distance"
    )
    cluster_key = cluster.get_key_for_metadata(False)

    bulk_set: set[str] = set()
    submitted: list[dict] = []

    def fake_actor_call(actor, method, *args, **kwargs):
        if method == "filter_bulk_candidates":
            ck, keys = args
            return [k for k in keys if f"{ck}@{k}" not in bulk_set]
        if method == "persistence":
            return None
        raise AssertionError(method)

    def fake_submit(task, *, actor, config, **kwargs):
        submitted.append(kwargs)
        key = kwargs["candidate_key"]
        bulk_set.add(f"{cluster_key}@{key}")
        return HelperNebResult(
            result=None,
            message=f"done {key}",
            candidate_key=key,
            for_cluster=cluster_key,
            for_system=kwargs["for_system"],
            is_failed=True,
        )

    monkeypatch.setattr(_expl, "actor_call", fake_actor_call)
    monkeypatch.setattr(_expl, "submit_task", fake_submit)
    monkeypatch.setattr(_expl, "wait_one", lambda refs: (refs[0], refs[1:]))
    monkeypatch.setattr(_expl.ray, "put", lambda x: x)

    class _DummyRunner(_expl.RayExplorationMixin):
        def __init__(self):
            self.actor = None
            self.config = SimpleNamespace(
                exploration=SimpleNamespace(maxconfidence=10)
            )
            self.logger = SimpleNamespace(info=lambda *a, **kw: None)

    runner = _DummyRunner()
    refs = runner._submit_bulk([cluster], system_key="sys-bulk")
    assert len(refs) > 0
    assert all(isinstance(s["intermediate_atoms"], Atoms) for s in submitted)
    runner._collect(refs)
    # Second pass finds everything already recorded in bulk_set.
    assert runner._submit_bulk([cluster], system_key="sys-bulk") == []


def test_ray_optimize_clusters_drops_failed_clusters(monkeypatch) -> None:
    class _FakeCluster:
        def __init__(self, key: str) -> None:
            self.key = key

        def get_key_for_metadata(self, use_pos=False) -> str:
            return self.key

    c_ok = _FakeCluster("ok")
    c_bad = _FakeCluster("bad")
    c_opt = _FakeCluster("ok-opt")
    written: list = []

    def fake_actor_call(actor, method, *args, **kwargs):
        if method == "object_has_been_optimized":
            return None
        if method == "write_sysgraph":
            written.append(args)
            return True
        if method == "persistence":
            return None
        raise AssertionError(method)

    def fake_submit(task, *, actor, config, graph, **kwargs):
        return f"ref-{graph.key}"

    results = {
        "ref-ok": HelperOptimizationResult(result=c_opt, message="ok"),
        "ref-bad": HelperOptimizationResult(result=None, message="fail"),
    }
    monkeypatch.setattr(_expl, "actor_call", fake_actor_call)
    monkeypatch.setattr(_expl, "submit_task", fake_submit)
    monkeypatch.setattr(
        _expl.ray, "wait", lambda refs, num_returns=1: ([refs[0]], refs[1:])
    )
    monkeypatch.setattr(_expl.ray, "get", lambda ref: results[ref])
    monkeypatch.setattr(_expl, "Cluster", _FakeCluster)

    class _DummyRunner(_expl.RayExplorationMixin):
        def __init__(self):
            self.actor = None
            self.config = SimpleNamespace()
            self.logger = SimpleNamespace(info=lambda *a, **kw: None)

    out = _DummyRunner()._optimize_clusters(
        {(True, 1, "ok"): c_ok, (True, 1, "bad"): c_bad}  # type: ignore
    )
    assert set(out.keys()) == {(True, 1, "ok")}
    assert out[(True, 1, "ok")] is c_opt
    assert len(written) == 1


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
    import asyncio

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


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
