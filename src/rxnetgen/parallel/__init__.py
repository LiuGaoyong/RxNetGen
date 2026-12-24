"""Unified parallel execution and auto-backend via ``arrayff.parallel``.

Exposes executors, thread pinning, shared-memory handles, and the
``parallel="auto"`` backend resolver without eagerly importing optional
distributed backends (``ray``, ``dask``, ``mpi4py``).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
import inspect
import logging
import os
import sys
from typing import Any

import arrayff.parallel as _aff_parallel
from arrayff.parallel import (
    ParallelExecutor as ParallelExecutorABC,
    ProcessExecutor as _ArrayFFProcessExecutor,
    SerialExecutor as _ArrayFFSerialExecutor,
    compute_worker_slots,
    dask_available,
    dask_mpi_available,
    detect_available_cpus,
    get_executor as _arrayff_get_executor,
    limit_threads,
    mpi_available,
    ray_available,
    resolve_engine,
)

from rxnetgen.parallel._shm import SharedSystemHandle, resolve_shared_system

__all__ = [
    "BACKENDS",
    "EXECUTOR_BACKENDS",
    "MultiprocessingExecutor",
    "ParallelExecutorABC",
    "SerialExecutor",
    "SharedSystemHandle",
    "executor_map",
    "get_executor",
    "get_executor_map",
    "mpi_world_size_hint",
    "pin_worker_threads",
    "resolve_rxnetgen_parallel",
    "resolve_shared_system",
]

_LOG = logging.getLogger(__name__)

_MPI_SIZE_ENV_VARS: tuple[str, ...] = (
    "OMPI_COMM_WORLD_SIZE",
    "PMI_SIZE",
    "PMIX_SIZE",
    "MV2_COMM_WORLD_SIZE",
    "MPI_LOCALNRANKS",
    "SLURM_STEP_NUM_TASKS",
    "SLURM_NTASKS",
)

try:
    _RESOLVE_ENGINE_PARAMS: frozenset[str] = frozenset(
        inspect.signature(resolve_engine).parameters.keys()
    )
except (TypeError, ValueError):
    _RESOLVE_ENGINE_PARAMS = frozenset()


def mpi_world_size_hint() -> int:
    """Estimate active MPI world size without triggering ``MPI_Init()``."""
    native_fn: Any = getattr(_aff_parallel, "mpi_world_size_hint", None)
    if native_fn is not None:
        return int(native_fn())
    if not mpi_available():
        return 0
    mpi_mod = sys.modules.get("mpi4py.MPI")
    if mpi_mod is not None:
        try:
            return int(mpi_mod.COMM_WORLD.Get_size())
        except Exception:
            return 1
    env_size = 1
    for var in _MPI_SIZE_ENV_VARS:
        raw = os.environ.get(var, "").strip()
        if not raw:
            continue
        try:
            val = int(raw.split("(", 1)[0].split(",", 1)[0].strip())
            if val > env_size:
                env_size = val
        except ValueError:
            continue
    if env_size < 2:
        return 1
    try:
        from mpi4py import MPI  # type: ignore[import-not-found]

        return int(MPI.COMM_WORLD.Get_size())
    except Exception:
        return env_size


def _resolve_engine_compat(
    requested: str,
    workers: int,
    *,
    default_backend: str = "multiprocessing",
    engines: Sequence[str] = ("auto", "serial", "multiprocessing"),
    is_mpi_available: Callable[[], bool] | None = None,
    prefer_mpi_in_auto: bool = False,
    mpi_world_size_fn: Callable[[], int] | None = None,
) -> str:
    """Call ``arrayff.parallel.resolve_engine`` compatibly on 0.4.1+."""
    if "prefer_mpi_in_auto" in _RESOLVE_ENGINE_PARAMS:
        fn: Any = resolve_engine
        extra: dict[str, Any] = {"prefer_mpi_in_auto": prefer_mpi_in_auto}
        if (
            mpi_world_size_fn is not None
            and "mpi_world_size_fn" in _RESOLVE_ENGINE_PARAMS
        ):
            extra["mpi_world_size_fn"] = mpi_world_size_fn
        return str(
            fn(
                requested,
                workers,
                default_backend=default_backend,
                engines=engines,
                is_mpi_available=is_mpi_available,
                **extra,
            )
        )
    if (
        str(requested).strip().lower() == "auto"
        and prefer_mpi_in_auto
        and "mpi" in tuple(str(e).strip().lower() for e in engines)
        and is_mpi_available is not None
        and bool(is_mpi_available())
    ):
        wsize = int(mpi_world_size_fn()) if mpi_world_size_fn is not None else 1
        if wsize >= 2:
            return "mpi"
    return str(
        resolve_engine(
            requested,
            workers,
            default_backend=default_backend,
            engines=engines,
            is_mpi_available=is_mpi_available,
        )
    )


def _is_cancelled(fut: Any) -> bool:
    fn = getattr(fut, "cancelled", None)
    return bool(fn()) if callable(fn) else False


class SerialExecutor(_ArrayFFSerialExecutor):
    """RxNetGen adapter over ``arrayff.parallel.SerialExecutor``."""

    @property
    def has_worker_config(self) -> bool:
        return False

    def wait(
        self,
        futures: Sequence[Any],
        *,
        return_when: str = "FIRST_COMPLETED",
        timeout: float | None = None,
    ) -> tuple[list[Any], list[Any]]:
        del timeout
        futs = list(futures)
        active = [f for f in futs if not _is_cancelled(f)]
        if not active:
            return [], futs
        done_futs, _ = _ArrayFFSerialExecutor.wait(
            self, active, return_when=return_when
        )
        done_ids = {id(f) for f in done_futs}
        ordered_done = [f for f in futs if id(f) in done_ids]
        remaining = [f for f in futs if id(f) not in done_ids]
        return [self.get(f) for f in ordered_done], remaining

    def wait_batch(
        self,
        futures: Sequence[Any],
        *,
        max_returns: int = 16,
        timeout: float | None = None,
    ) -> tuple[list[Any], list[Any]]:
        del timeout
        futs = list(futures)
        active = [f for f in futs if not _is_cancelled(f)]
        if not active:
            return [], futs
        limit = max(1, int(max_returns))
        done_futs, _ = _ArrayFFSerialExecutor.wait(
            self, active, return_when="FIRST_COMPLETED"
        )
        done_futs = done_futs[:limit]
        done_ids = {id(f) for f in done_futs}
        ordered_done = [f for f in futs if id(f) in done_ids]
        remaining = [f for f in futs if id(f) not in done_ids]
        return [self.get(f) for f in ordered_done], remaining


class MultiprocessingExecutor(_ArrayFFProcessExecutor):
    """RxNetGen adapter over ``arrayff.parallel.ProcessExecutor``."""

    def __init__(
        self,
        nworkers: int | None = None,
        *,
        worker_threads: int = 1,
        has_worker_config: bool = False,
        **kwargs: Any,
    ) -> None:
        self._has_worker_config = bool(has_worker_config)
        super().__init__(
            nworkers=nworkers,
            worker_threads=worker_threads,
            **kwargs,
        )

    @property
    def has_worker_config(self) -> bool:
        return self._has_worker_config

    def wait(
        self,
        futures: Sequence[Any],
        *,
        return_when: str = "FIRST_COMPLETED",
        timeout: float | None = None,
    ) -> tuple[list[Any], list[Any]]:
        futs = list(futures)
        active = [f for f in futs if not _is_cancelled(f)]
        if not active:
            return [], futs
        done_futs, _ = _ArrayFFProcessExecutor.wait(
            self, active, return_when=return_when, timeout=timeout
        )
        done_ids = {id(f) for f in done_futs}
        ordered_done = [f for f in futs if id(f) in done_ids]
        remaining = [f for f in futs if id(f) not in done_ids]
        return [self.get(f) for f in ordered_done], remaining

    def wait_batch(
        self,
        futures: Sequence[Any],
        *,
        max_returns: int = 16,
        timeout: float | None = None,
    ) -> tuple[list[Any], list[Any]]:
        futs = list(futures)
        active = [f for f in futs if not _is_cancelled(f)]
        if not active:
            return [], futs
        limit = max(1, int(max_returns))
        done_futs, _ = _ArrayFFProcessExecutor.wait(
            self, active, return_when="FIRST_COMPLETED", timeout=timeout
        )
        done_futs = done_futs[:limit]
        done_ids = {id(f) for f in done_futs}
        ordered_done = [f for f in futs if id(f) in done_ids]
        remaining = [f for f in futs if id(f) not in done_ids]
        return [self.get(f) for f in ordered_done], remaining


EXECUTOR_BACKENDS = [
    "auto",
    "serial",
    "multiprocessing",
    "ray",
    "dask",
    "dask-mpi",
    "mpi",
]
BACKENDS = [
    *EXECUTOR_BACKENDS,
    "joblib",
]


def pin_worker_threads(ncpus: int = 1) -> None:
    """Pin BLAS / OpenMP / PyTorch thread counts inside a worker process."""
    limit_threads(max(1, int(ncpus)))


def __getattr__(name: str) -> Any:
    """Lazily expose ``RayExecutor`` / ``ray`` without importing Ray eagerly."""
    if name == "RayExecutor":
        from arrayff.parallel import RayExecutor

        return RayExecutor
    if name == "ray":
        from arrayff.parallel import require_ray

        return require_ray()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def resolve_rxnetgen_parallel(
    requested: str,
    *,
    parallel_workers: int = 0,
    ncpus_for_tasks: int = 1,
    reserve_driver_cpus: int = -1,
    is_mpi_available: Callable[[], bool] | None = None,
    mpi_world_size_fn: Callable[[], int] | None = None,
    available_cpus_fn: Callable[[], int] | None = None,
    logger: Any | None = None,
) -> tuple[str, int]:
    """Resolve ``Config.parallel`` (incl. ``'auto'``) to ``(backend, workers)``.

    Auto-resolution policy:
      1. If ``mpi4py`` is installed AND launched under multi-rank MPI
         (``world_size >= 2`` via ``mpi_world_size_hint`` without calling
         ``MPI_Init`` prematurely), select ``"mpi"`` with ``world_size - 1``
         persistent worker ranks (rank 0 is the single-writer driver).
      2. If ``mpi4py`` is installed in a single-rank process
         (``world_size <= 1``), do NOT call ``MPI_Init()``; log an INFO note
         and fall back cleanly to local multicore ``"multiprocessing"``
         (or ``"serial"`` when only 1 worker slot is available).
      3. If ``mpi4py`` is absent, default to local multicore
         ``"multiprocessing"`` (or ``"serial"`` when 1 worker slot).
      4. Explicit ``"mpi"`` with ``world_size < 2`` raises a clear
         ``ValueError`` instructing ``mpirun -n >= 2``.
    """
    raw = str(requested).strip().lower()
    if raw == "dask_mpi":
        raw = "dask-mpi"
    if raw == "mpi4py":
        raw = "mpi"
    if raw not in EXECUTOR_BACKENDS:
        raise ValueError(
            f"Invalid parallel mode: {requested!r}. Choose one of "
            f"{tuple(EXECUTOR_BACKENDS)}."
        )

    mpi_avail_fn = (
        mpi_available if is_mpi_available is None else is_mpi_available
    )
    world_fn = (
        mpi_world_size_hint if mpi_world_size_fn is None else mpi_world_size_fn
    )
    cpus_fn = (
        detect_available_cpus
        if available_cpus_fn is None
        else available_cpus_fn
    )
    total_cpus = max(1, int(cpus_fn()))
    eff_task_cpus = max(1, int(ncpus_for_tasks or 1))

    if int(parallel_workers) > 0:
        target_workers = int(parallel_workers)
    else:
        target_workers = compute_worker_slots(
            total_cpus,
            cpus_per_worker=eff_task_cpus,
            reserve_driver_cpus=int(reserve_driver_cpus),
        )

    if raw == "serial":
        return "serial", 1

    if raw == "mpi":
        if not mpi_avail_fn():
            raise ImportError(
                "parallel='mpi' requires mpi4py. Install with "
                "`pip install 'rxnetgen[mpi]'`."
            )
        wsize = int(world_fn())
        if wsize < 2:
            raise ValueError(
                f"parallel='mpi' requires at least 2 MPI ranks (1 driver + "
                f">=1 worker), but detected world_size={wsize}. Launch with "
                "`mpirun -n <N>=2 ...` or `srun -n <N>=2 ...`."
            )
        eff_mpi_workers = (
            min(int(parallel_workers), wsize - 1)
            if int(parallel_workers) > 0
            else (wsize - 1)
        )
        return "mpi", max(1, eff_mpi_workers)

    if raw == "auto":
        has_mpi = bool(mpi_avail_fn())
        wsize = int(world_fn()) if has_mpi else 1
        if has_mpi and wsize >= 2:
            resolved = _resolve_engine_compat(
                "auto",
                max(2, wsize - 1),
                default_backend="multiprocessing",
                engines=("auto", "serial", "multiprocessing", "mpi"),
                is_mpi_available=lambda: True,
                prefer_mpi_in_auto=True,
                mpi_world_size_fn=lambda: wsize,
            )
            eff_mpi_workers = (
                min(int(parallel_workers), wsize - 1)
                if int(parallel_workers) > 0
                else (wsize - 1)
            )
            return resolved, max(1, eff_mpi_workers)
        if has_mpi and wsize <= 1:
            msg = (
                "parallel='auto': mpi4py is installed, but process was not "
                "launched under multi-rank MPI (world_size=1); skipping "
                "MPI_Init and falling back to local multiprocessing "
                "(launch with `mpirun -n >=2` to enable MPI workers)."
            )
            if logger is not None and hasattr(logger, "info"):
                logger.info(msg)
            else:
                _LOG.info(msg)
        resolved = _resolve_engine_compat(
            "auto",
            target_workers,
            default_backend="multiprocessing",
            engines=("auto", "serial", "multiprocessing"),
            is_mpi_available=lambda: False,
            prefer_mpi_in_auto=False,
        )
        return resolved, (1 if resolved == "serial" else target_workers)

    # Explicit multiprocessing / ray / dask / dask-mpi
    resolved = resolve_engine(
        raw,
        max(1, target_workers),
        default_backend="multiprocessing",
        engines=("serial", "multiprocessing", "ray", "dask", "dask-mpi"),
        is_ray_available=ray_available,
        is_dask_available=dask_available,
        is_dask_mpi_available=dask_mpi_available,
        ray_install_hint="pip install 'rxnetgen[ray]'",
        dask_install_hint="pip install 'rxnetgen[dask]'",
        dask_mpi_install_hint="pip install 'rxnetgen[dask-mpi]'",
    )
    return resolved, max(1, target_workers)


def get_executor(
    backend: str,
    *args: Any,
    nworkers: int | None = None,
    **kwargs: Any,
) -> ParallelExecutorABC:
    """Create a unified :class:`arrayff.parallel.ParallelExecutor`."""
    del args
    b_low = str(backend).strip().lower()
    if b_low == "auto":
        b_low, auto_n = resolve_rxnetgen_parallel(
            "auto",
            parallel_workers=0 if nworkers is None else int(nworkers),
        )
        if nworkers is None or nworkers <= 0:
            nworkers = auto_n
    worker_config = kwargs.pop("worker_config", None)
    reserve_driver_cpus = int(kwargs.pop("reserve_driver_cpus", -1))
    ncpus_for_tasks = kwargs.pop("ncpus_for_tasks", None)
    pin_threads = bool(kwargs.pop("pin_worker_threads", True))
    worker_threads = kwargs.pop("worker_ncpus", None)

    if b_low == "serial":
        return SerialExecutor()

    if b_low == "multiprocessing":
        total_cpus = detect_available_cpus()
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
        eff_threads = (
            int(worker_threads)
            if worker_threads is not None
            else (eff_task_cpus if pin_threads else 0)
        )
        if worker_config is not None:
            from rxnetgen.runner.common._calc_cache import set_worker_config

            kwargs.setdefault("initializer", set_worker_config)
            kwargs.setdefault("initargs", (worker_config,))
        return MultiprocessingExecutor(
            nworkers=int(nworkers),
            worker_threads=max(1, eff_threads),
            has_worker_config=worker_config is not None,
            **kwargs,
        )

    if b_low in ("ray", "dask", "dask-mpi", "mpi", "joblib"):
        return _arrayff_get_executor(
            b_low,
            nworkers=nworkers,
            **kwargs,
        )

    raise ValueError(
        f"Unknown backend: {backend!r}. Available: {EXECUTOR_BACKENDS}"
    )


def executor_map(
    fn: Callable[..., Any],
    fn_params: Sequence[dict[str, Any]],
    executor: ParallelExecutorABC,
    *args: Any,
    only_submit: bool = False,
    **kwargs: Any,
) -> Sequence[Any]:
    """Submit or evaluate keyword-argument tasks on ``executor``."""
    del args, kwargs
    futures = [executor.submit(fn, **d) for d in fn_params]
    if only_submit:
        return futures
    return [executor.get(f) for f in futures]


def get_executor_map(
    backend: str,
    fn: Callable[..., Any],
    fn_params: Sequence[dict[str, Any]],
    *args: Any,
    nworkers: int | None = None,
    only_submit: bool = False,
    **kwargs: Any,
) -> Sequence[Any]:
    """Run ``fn(**p)`` for each ``p`` in ``fn_params`` on ``backend``."""
    del args
    b_low = str(backend).lower()
    if b_low == "joblib":
        if only_submit:
            raise RuntimeError(
                "joblib backend does not support `only_submit=True`."
            )
        from joblib import Parallel, delayed

        lst = [delayed(fn)(**params) for params in fn_params]
        return list(Parallel(n_jobs=nworkers, **kwargs)(lst))
    executor = get_executor(backend=b_low, nworkers=nworkers, **kwargs)
    if only_submit:
        return executor_map(
            fn=fn, fn_params=fn_params, executor=executor, only_submit=True
        )
    with executor:
        return executor_map(
            fn=fn, fn_params=fn_params, executor=executor, only_submit=False
        )
