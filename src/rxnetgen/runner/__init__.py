"""Unified runner entry points for OTF-KMC and ReactionNetworkGenerator.

All six parallel backends (``serial``, ``multiprocessing``, ``ray``, ``dask``,
``dask-mpi``, ``mpi``) — plus the default ``parallel="auto"`` resolver — route
through :class:`OTFKMC` and :class:`ReactionNetworkGenerator` backed by
:mod:`arrayff.parallel` persistent worker pools, keeping optional distributed
dependencies strictly lazy-imported.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any

os.environ["HYDRA_FULL_ERROR"] = "1"
os.environ["RAY_DEDUP_LOGS"] = "0"

import hydra

from rxnetgen.config import CONFIG_DIR, Config
from rxnetgen.parallel import resolve_rxnetgen_parallel

if TYPE_CHECKING:
    from .base.otfkmc import OTFKMC as OTFKMC
    from .base.otfkmc import OTFKMC as OnTheFlyKMC
    from .base.rxngen import (
        ReactionNetworkGenerator as ReactionNetworkGenerator,
    )

__all__ = [
    "OTFKMC",
    "OnTheFlyKMC",
    "ReactionNetworkGenerator",
    "run",
]


def _import_runners() -> tuple[Any, Any]:
    """Import runners lazily so worker processes skip pandas/IO cold imports."""
    from .base.otfkmc import OTFKMC as OnTheFlyKMC
    from .base.rxngen import ReactionNetworkGenerator

    return OnTheFlyKMC, ReactionNetworkGenerator


def __getattr__(name: str) -> Any:
    """Lazily expose runner classes without importing heavy backends."""
    if name in ("OnTheFlyKMC", "OTFKMC"):
        OnTheFlyKMC, _ = _import_runners()
        return OnTheFlyKMC
    if name == "ReactionNetworkGenerator":
        _, ReactionNetworkGenerator = _import_runners()
        return ReactionNetworkGenerator
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _run_with_mpi_session(cfg: Config, run_type: str) -> None:
    """Coordinate SPMD ``MPIWorkerPoolSession`` across MPI ranks."""
    from arrayff.parallel import MPIWorkerPoolSession

    from rxnetgen.runner.common._compute_worker import (
        RXNETGEN_METHOD_CACHE_SPECS,
        _RxNetWorkerFactory,
    )

    ncpus = max(1, int(getattr(cfg, "parallel_ncpus_for_tasks", 1)))
    pin = bool(getattr(cfg, "pin_worker_threads", True))
    raw_pw = int(getattr(cfg, "parallel_workers", 0))
    req_size = None if raw_pw <= 0 else raw_pw

    with MPIWorkerPoolSession(
        _RxNetWorkerFactory(cfg),
        size=req_size,
        worker_threads=ncpus if pin else 1,
        method_cache_specs=RXNETGEN_METHOD_CACHE_SPECS,
    ) as pool:
        if pool is None:
            # Non-root MPI ranks run the worker event loop inside __enter__
            # and exit cleanly once rank 0 closes the session.
            return
        OnTheFlyKMC, ReactionNetworkGenerator = _import_runners()
        runner_cls = (
            OnTheFlyKMC if run_type == "otfkmc" else ReactionNetworkGenerator
        )
        runner = runner_cls.__new__(runner_cls)
        runner._injected_worker_pool = pool
        runner.__init__(config=cfg)
        try:
            runner.run()
        finally:
            runner.close()


@hydra.main(
    config_path=CONFIG_DIR.as_posix(),
    config_name="run",
    version_base=None,
)
def run(cfg: Config) -> None:
    """Run ``otfkmc`` or ``rxngen`` across any configured parallel backend."""
    run_type = str(cfg.run_type).lower()
    if run_type not in ("otfkmc", "rxngen"):
        raise ValueError(f"run_type `{cfg.run_type}` is not supported.")

    resolved_parallel, _ = resolve_rxnetgen_parallel(
        str(cfg.parallel),
        parallel_workers=int(getattr(cfg, "parallel_workers", 0)),
        ncpus_for_tasks=int(getattr(cfg, "parallel_ncpus_for_tasks", 1)),
        reserve_driver_cpus=int(getattr(cfg, "ray_reserve_driver_cpus", -1)),
    )
    if resolved_parallel == "mpi":
        _run_with_mpi_session(cfg, run_type)
        return

    OnTheFlyKMC, ReactionNetworkGenerator = _import_runners()
    runner_cls = (
        OnTheFlyKMC if run_type == "otfkmc" else ReactionNetworkGenerator
    )
    with runner_cls(config=cfg) as runner:
        runner.run()
