"""The Ray task path must apply the same ITLEE tolerance as the local path."""

from types import SimpleNamespace

import numpy as np
import pytest
from ase import Atoms

pytest.importorskip("ray")

from rxnetgen.config import GeometryConfig  # noqa: E402
from rxnetgen.runner.common import _helper  # noqa: E402
from rxnetgen.runner.ray import _tasks  # noqa: E402


class _Pattern:
    numbers = np.array([1, 1], dtype=int)
    node_colors = np.array([201, 201], dtype=np.int64)
    coordination = np.array([1, 1], dtype=np.uint8)

    def __len__(self) -> int:
        return 2

    def check_induced_graph(self) -> bool:
        return True

    def get_key_for_metadata(self, use_positions_uuid: bool = True) -> str:
        return "pat-h2"


class _Rxn:
    def __init__(self) -> None:
        self.R = _Pattern()
        self.P = _Pattern()
        self.G = None
        self.calls: list = []

    @property
    def reversed(self):
        return self

    def apply(self, system, matched_indxs=None):
        self.calls.append(matched_indxs)
        return Atoms("H2", positions=np.zeros((2, 3))), 0.01


class _System:
    numbers = np.array([1, 1], dtype=int)
    node_colors = np.array([201, 201], dtype=np.int64)

    def __init__(self, mapping) -> None:
        self.mapping = mapping
        self.kwargs: dict | None = None

    def __len__(self) -> int:
        return 2

    def get_match_mode(self, pattern, **kwargs):
        self.kwargs = kwargs
        return self.mapping


@pytest.mark.parametrize(
    "tolerance, expect_itlee", [(0.05, True), (0.0, False)]
)
def test_pure_task_match_unique_chunk_uses_tolerance(
    monkeypatch, tolerance, expect_itlee
) -> None:
    monkeypatch.setattr(_helper, "System", _System)
    pat = _Pattern()
    system = _System(np.array([[0, 1]], dtype=np.int32))
    config = SimpleNamespace(geometry=GeometryConfig(tolerance=tolerance))
    out = _tasks.pure_task_match_unique_chunk._function(
        config=config,
        system=system,
        unique_specs=[("pat-h2", float(tolerance))],
        pattern_store={"pat-h2": pat},
    )
    assert len(out) == 1
    assert out[0][0] == "pat-h2"
    assert system.kwargs is not None
    if expect_itlee:
        assert system.kwargs.get("use_itlee") is True
        assert system.kwargs["tolerance"] == pytest.approx(0.05)
    else:
        assert not system.kwargs.get("use_itlee", False)
        assert system.kwargs.get("tolerance") is None


def test_pure_task_apply_chunk_tolerant_match(monkeypatch) -> None:
    rxn = _Rxn()
    monkeypatch.setattr(_helper, "System", _System)
    mapping = np.array([[0, 1]], dtype=np.int32)
    system = _System(mapping)
    config = SimpleNamespace(geometry=GeometryConfig(tolerance=0.1))
    out = _tasks.pure_task_apply_chunk._function(
        config=config,
        system=system,
        chunk_specs=[("rxn-1", True, None)],
        event_store={"rxn-1": rxn},
        tolerance_store={"rxn-1": 0.05},
        raise_when_fail=True,
    )
    assert len(out) == 1
    assert isinstance(out[0][2], Atoms)
    assert len(rxn.calls) == 1
    assert np.array_equal(rxn.calls[0], mapping)
    assert system.kwargs is not None
    assert system.kwargs.get("use_itlee") is True
    assert system.kwargs["tolerance"] == pytest.approx(0.05)
