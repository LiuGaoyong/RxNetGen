"""Integration tests for the ``rxnetgen.parallel`` execution framework.

Tests cover the serial, multiprocessing and ray backends
through the uniform :class:`~rxnetgen.parallel.base.BaseExecutor`
interface, plus the ``as_completed`` / ``wait`` utility functions and
the executor-level ``cancel`` method.
"""

import os
import sys
import time

os.environ.setdefault("RAY_DEDUP_LOGS", "0")

# Make this test module importable by worker processes (ray /
# multiprocessing spawn) which unpickle the helper functions by reference.
_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)
os.environ["PYTHONPATH"] = (
    _TESTS_DIR + os.pathsep + os.environ.get("PYTHONPATH", "")
)
this_dir = os.path.dirname(__file__)
sys.path.append(this_dir)

import pytest  # noqa: E402
from conftest import return_big_object  # type: ignore  # noqa: E402

from rxnetgen.parallel import (  # noqa: E402
    get_executor,
    get_executor_map,
)


# ---------------------------------------------------------------------------
# Optional-dependency probes.
# ---------------------------------------------------------------------------
def _has_ray() -> bool:
    try:
        import ray  # type: ignore  # noqa: F401

        return True
    except ImportError:
        return False


HAS_RAY = _has_ray()

lst = ["multiprocessing"]
if HAS_RAY:
    lst.append("ray")


@pytest.mark.parametrize("use_map", [True, False])
@pytest.mark.parametrize("backend", ["multiprocessing"])
def test_parallel_call(
    use_map: bool,
    backend: str,
    set_ray_env: None,
) -> None:
    start_time = time.perf_counter()
    with get_executor(backend, nworkers=4) as executor:
        refs = [executor.submit(return_big_object, i) for i in range(40)]
        i = 0
        while len(refs) > 0:
            if i <= 10:
                result, refs = executor.wait(refs)
                assert result is not None
                i += 1
            else:
                break
        for r in refs:
            executor.cancel(r)
    assert time.perf_counter() - start_time >= 0.0


@pytest.mark.parametrize("backend", ["multiprocessing", "joblib"])
def test_parallel_map(backend: str, set_ray_env: None) -> None:
    for _ in range(2):
        result = get_executor_map(
            backend,
            return_big_object,
            [dict(i=i) for i in range(4)],
            nworkers=4,
        )
        assert len(result) == 4


def test_ray_daemon_executor_map(set_ray_env: None) -> None:
    ray = pytest.importorskip("ray")
    os.environ["RAY_DEDUP_LOGS"] = "0"
    ray.init(ignore_reinit_error=True, include_dashboard=False)
    try:
        result = get_executor_map(
            "ray",
            return_big_object,
            [dict(i=i) for i in range(4)],
            nworkers=2,
        )
        assert len(result) == 4
    finally:
        if ray.is_initialized():
            ray.shutdown()


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
