import os
import time

os.environ.setdefault("RAY_DEDUP_LOGS", "0")
os.environ.setdefault("RAY_ENABLE_UV_RUN_RUNTIME_ENV", "0")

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


_RAY_REAPER_PIPE_MODULES = {
    "test_parallel.py",
    "test_ray_worker_pool.py",
    "test_runner_ray_integration.py",
}


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Ignore Ray reaper subprocess anonymous-pipe FD warning on shutdown."""
    unraisable_mark = pytest.mark.filterwarnings(
        r"ignore:Exception ignored in.*<_io\.FileIO name=[0-9]+:"
        r"pytest.PytestUnraisableExceptionWarning"
    )
    res_mark = pytest.mark.filterwarnings(
        r"ignore:unclosed file <_io\..* name=[0-9]+>:ResourceWarning"
    )
    for item in items:
        if (
            item.path.name in _RAY_REAPER_PIPE_MODULES
            or item.name == "test_system_mode_ray_otfkmc_integration"
        ):
            item.add_marker(unraisable_mark)
            item.add_marker(res_mark)
