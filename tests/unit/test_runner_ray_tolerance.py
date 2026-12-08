# ruff: noqa: D100, D101, D102, D103, D104
"""The Ray task path must apply the same ITLEE tolerance as the local path."""

from types import SimpleNamespace

import numpy as np
import pytest
from ase import Atoms

pytest.importorskip("ray")

from rxnetgen.config import GeometryConfig  # noqa: E402
from rxnetgen.runner.common import _helper  # noqa: E402
from rxnetgen.runner.ray import _tasks  # noqa: E402


class _Info:
    for_cluster = "cluster-test"
    key_r = "r"
    key_p = "p"


class _Rxn:
    R = SimpleNamespace()

    def __init__(self) -> None:
        self.calls: list = []

    def apply(self, system, matched_indxs=None):
        self.calls.append(matched_indxs)
        return Atoms("H2", positions=np.zeros((2, 3))), 0.01


class _System:
    def __init__(self, mapping) -> None:
        self.mapping = mapping
        self.kwargs: dict | None = None

    def get_match_mode(self, pattern, **kwargs):
        self.kwargs = kwargs
        return self.mapping


def _fake_actor_call(rxn, delta, calls):
    def call(actor, method, *args, **kwargs):
        calls.append(method)
        if method == "read_event_info":
            return _Info()
        if method == "read_event":
            return _Info(), rxn
        if method == "read_sysgraph":
            return SimpleNamespace()
        if method == "tolerance_for_cluster":
            return delta
        raise AssertionError(method)

    return call


@pytest.mark.parametrize("tolerance, expect_call", [(0.1, True), (0.0, False)])
def test_task_match_uses_actor_tolerance(
    monkeypatch, tolerance, expect_call
) -> None:
    calls: list[str] = []
    monkeypatch.setattr(
        _tasks, "actor_call", _fake_actor_call(_Rxn(), 0.05, calls)
    )
    system = _System(np.array([[0, 1]]))
    config = SimpleNamespace(geometry=GeometryConfig(tolerance=tolerance))
    result = _tasks.task_match._function(
        config=config,
        system=system,
        rxn_is_forward=True,
        rxn_key="rxn-1",
        actor=None,
    )
    assert result[0] == "rxn-1"
    assert ("tolerance_for_cluster" in calls) is expect_call
    assert system.kwargs is not None
    if expect_call:
        assert system.kwargs["tolerance"] == pytest.approx(0.05)
    else:
        assert system.kwargs["tolerance"] is None


def test_task_apply_tolerant_match(monkeypatch) -> None:
    rxn = _Rxn()
    calls: list[str] = []
    monkeypatch.setattr(
        _tasks, "actor_call", _fake_actor_call(rxn, 0.05, calls)
    )
    monkeypatch.setattr(_helper, "System", _System)
    mapping = np.array([[0, 1]])
    system = _System(mapping)
    config = SimpleNamespace(geometry=GeometryConfig(tolerance=0.1))
    result = _tasks.task_apply._function(
        rxn_key="rxn-1",
        config=config,
        system=system,
        match_mode=None,
        actor=None,
        raise_when_fail=True,
    )
    assert isinstance(result[2], Atoms)
    assert rxn.calls == [mapping]
    assert system.kwargs is not None
    assert system.kwargs["tolerance"] == pytest.approx(0.05)
