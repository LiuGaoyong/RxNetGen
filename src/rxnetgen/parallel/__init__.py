from collections.abc import Callable, Sequence
from typing import Any

from arrayff.parallel.runtime import compute_worker_slots
from rxnetgen.parallel._base import (
    MultiprocessingExecutor,
    ParallelExecutorABC,
    SerialExecutor,
    pin_worker_threads,
)
from rxnetgen.parallel._shm import SharedSystemHandle, resolve_shared_system

__all__ = [
    "SerialExecutor",
    "MultiprocessingExecutor",
    "ParallelExecutorABC",
    "SharedSystemHandle",
    "get_executor",
    "pin_worker_threads",
    "resolve_shared_system",
]


def __getattr__(name: str) -> Any:
    """Lazily expose RayExecutor/ray without importing Ray by default."""
    if name in ("RayExecutor", "ray"):
        from rxnetgen.parallel import _ray

        return getattr(_ray, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


EXECUTOR_BACKENDS = [
    "serial",
    "multiprocessing",
    "ray",
]
BACKENDS = [
    *EXECUTOR_BACKENDS,
    "joblib",
]


def get_executor(
    backend: str,
    *args,
    nworkers: int | None = None,
    **kwargs,
) -> ParallelExecutorABC:
    """Create an executor by backend backend.

    Args:
        backend: One of 'serial', 'multiprocessing', 'ray'.
        nworkers: Maximum number of workers.
        **kwargs: Backend-specific arguments.

    Returns:
        An executor instance.
    """
    backend = str(backend).lower()
    worker_config = kwargs.pop("worker_config", None)
    reserve_driver_cpus = int(kwargs.pop("reserve_driver_cpus", -1))
    # `ncpus_for_tasks` / `pin_worker_threads` control per-worker threading.
    ncpus_for_tasks = kwargs.pop("ncpus_for_tasks", None)
    pin_threads = kwargs.pop("pin_worker_threads", True)
    if backend in ("ray",):
        from rxnetgen.parallel._ray import RayExecutor

        ray_task_cpus = (
            int(ncpus_for_tasks)
            if ncpus_for_tasks is not None and int(ncpus_for_tasks) > 0
            else 1
        )
        return RayExecutor(
            nworkers=nworkers,
            ncpus_for_tasks=ray_task_cpus,
            **kwargs,
        )  # type: ignore[arg-type]
    if backend in ("serial",):
        return SerialExecutor(**kwargs)  # type: ignore[call-arg]
    elif backend in ("multiprocessing",):
        import os

        total_cpus = os.cpu_count() or 1
        eff_task_cpus = (
            int(ncpus_for_tasks)
            if ncpus_for_tasks is not None and int(ncpus_for_tasks) > 0
            else 1
        )
        if nworkers is None or nworkers <= 0:
            nworkers = compute_worker_slots(
                total_cpus,
                cpus_per_worker=eff_task_cpus,
                reserve_driver_cpus=reserve_driver_cpus,
            )
        if pin_threads and "worker_ncpus" not in kwargs:
            eff_workers = max(1, int(nworkers))
            if reserve_driver_cpus > 0:
                avail_cpus = max(1, total_cpus - reserve_driver_cpus)
            elif reserve_driver_cpus < 0 and total_cpus >= 4:
                avail_cpus = max(1, total_cpus - 1)
            else:
                avail_cpus = total_cpus
            if ncpus_for_tasks is not None and int(ncpus_for_tasks) > 0:
                kwargs["worker_ncpus"] = int(ncpus_for_tasks)
            elif eff_workers > 1:
                kwargs["worker_ncpus"] = max(1, avail_cpus // eff_workers)
        if worker_config is not None and "worker_config" not in kwargs:
            kwargs["worker_config"] = worker_config
        return MultiprocessingExecutor(nworkers=nworkers, **kwargs)  # type: ignore[call-arg]
    else:
        raise ValueError(
            f"Unknown backend: {backend} Available: {EXECUTOR_BACKENDS}"
        )


def executor_map(
    fn: Callable[..., Any],
    fn_params: Sequence[dict[str, Any]],
    executor: ParallelExecutorABC,
    *args,
    only_submit: bool = False,
    **kwargs,
) -> Sequence[Any]:
    if type(executor).__name__ == "RayExecutor":
        from rxnetgen.parallel._ray import RayExecutor, ray

        if isinstance(executor, RayExecutor):
            dct: dict[int, Any] = {}
            # Hold a strong reference to every deduplicated object so CPython
            # cannot recycle an object's id() while fn_params is being built.
            keepalive: list[Any] = []
            remote_params: list[dict[str, Any]] = []
            for params in fn_params:
                item: dict[str, Any] = {}
                for k, v in params.items():
                    if id(v) not in dct:
                        dct[id(v)] = ray.put(v)  # type: ignore[union-attr]
                        keepalive.append(v)
                    item[k] = dct[id(v)]
                remote_params.append(item)
            fn_params = remote_params
    futures = [executor.submit(fn, **d) for d in fn_params]
    if only_submit:
        return futures
    # Keep `map` semantics: results follow the order of `fn_params`
    # (`executor.wait` would return them in completion order).
    return [executor.get(f) for f in futures]


def get_executor_map(
    backend: str,
    fn: Callable[..., Any],
    fn_params: Sequence[dict[str, Any]],
    *args,
    nworkers: int | None = None,
    only_submit: bool = False,
    **kwargs,
) -> Sequence[Any]:
    backend = str(backend).lower()
    if backend in ("joblib",):
        if only_submit:
            raise RuntimeError(
                "joblib backend does not support `only_submit=True`."
            )
        from joblib import Parallel, delayed

        lst = [delayed(fn)(**params) for params in fn_params]
        return list(Parallel(n_jobs=nworkers, **kwargs)(lst))
    executor = get_executor(
        backend=backend,
        nworkers=nworkers,
        **kwargs,
    )
    if only_submit:
        return executor_map(
            fn=fn,
            fn_params=fn_params,
            executor=executor,
            only_submit=True,
        )
    with executor:
        return executor_map(
            fn=fn,
            fn_params=fn_params,
            executor=executor,
            only_submit=False,
        )


def _add(x, y) -> Any:
    import time

    time.sleep(0.011)
    return x + y


if __name__ == "__main__":
    import time

    for backend in ["serial", "multiprocessing", "joblib", "ray"]:
        for i in range(4):
            start_time = time.perf_counter()
            result = get_executor_map(
                backend,
                _add,
                [dict(x=1, y=i) for i in range(4)],
                nworkers=4,
            )
            end_time = time.perf_counter()
            print(
                result,
                end_time - start_time,
            )
            print("=" * 50)
        if backend == "joblib":
            continue
        print(
            get_executor_map(
                backend,
                _add,
                [dict(x=1, y=i) for i in range(4)],
                nworkers=4,
                only_submit=True,
            )
        )
        print("#" * 60)
