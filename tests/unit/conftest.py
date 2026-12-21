import os
import time

os.environ.setdefault("RAY_DEDUP_LOGS", "0")
os.environ.setdefault("RAY_ENABLE_UV_RUN_RUNTIME_ENV", "0")
os.environ.setdefault("RAY_USAGE_STATS_ENABLED", "0")

import numpy as np
import pytest


def return_big_object(i) -> np.ndarray:
    time.sleep(0.1)
    # print(i, "adfasd")
    return i * np.ones((10000, 200), dtype=np.float64)


@pytest.fixture(scope="session", autouse=True)
def set_ray_env() -> None:
    os.environ["RAY_DEDUP_LOGS"] = "0"
    os.environ.setdefault("RAY_ENABLE_UV_RUN_RUNTIME_ENV", "0")
    os.environ.setdefault("RAY_USAGE_STATS_ENABLED", "0")
    try:
        from ray._private import ray_constants

        ray_constants.RAY_ENABLE_UV_RUN_RUNTIME_ENV = False
    except Exception:
        pass


_RAY_REAPER_PIPE_MODULES = {
    "test_parallel.py",
    "test_ray_worker_pool.py",
    "test_runner_ray_integration.py",
}


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Ignore Ray reaper/Popen child shutdown warnings in real-Ray tests."""
    ray_marks = (
        pytest.mark.filterwarnings(
            r"ignore:Exception ignored in.*<_io\.FileIO name=[0-9]+:"
            r"pytest.PytestUnraisableExceptionWarning"
        ),
        pytest.mark.filterwarnings(
            r"ignore:unclosed file <_io\..* name=[0-9]+>:ResourceWarning"
        ),
        pytest.mark.filterwarnings(
            r"ignore:Exception ignored in.*Popen\.__del__:"
            r"pytest.PytestUnraisableExceptionWarning"
        ),
        pytest.mark.filterwarnings(
            r"ignore:subprocess [0-9]+ is still running:ResourceWarning"
        ),
    )
    for item in items:
        if (
            item.path.name in _RAY_REAPER_PIPE_MODULES
            or item.name == "test_system_mode_ray_otfkmc_integration"
        ):
            for mark in ray_marks:
                item.add_marker(mark)
