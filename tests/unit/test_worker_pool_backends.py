"""Unit tests for backend-agnostic WorkerPool execution in RxNetGen."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from arrayff.parallel.backends.local import LocalWorkerPool, SerialWorkerPool
from ase.build import fcc111, molecule
from ase.io import write as ase_write
from graphatoms.system import Cluster, Gas, System
from omegaconf import OmegaConf

from rxnetgen.config import (
    AseReadAtomsConfig,
    Config,
    EMTCalcConfig,
    EventConfig,
    ExplConfig,
    OptConfig,
    RawBondsConfig,
    SiteConfig,
)
from rxnetgen.runner import OTFKMC, ReactionNetworkGenerator
from rxnetgen.runner.common._compute_worker import (
    RXNETGEN_METHOD_CACHE_SPECS,
    _RxNetWorkerFactory,
)
from rxnetgen.runner.common._engine import WorkerPoolAdapter


def _make_config(
    tmp_path: Path,
    *,
    parallel: str = "serial",
    run_type: str = "otfkmc",
    workers: int = 2,
    max_steps: int = 1,
) -> Config:
    slab = fcc111("Cu", size=(3, 3, 2), vacuum=8.0)
    slab.info.clear()
    slab_path = tmp_path / "slab.xyz"
    ase_write(str(slab_path), slab)
    cfg = OmegaConf.structured(
        Config(
            atoms=AseReadAtomsConfig(filename=str(slab_path)),
            bonds=RawBondsConfig(),
            system={
                "_target_": "graphatoms.system.System.from_ase",
                "atoms": AseReadAtomsConfig(filename=str(slab_path)),
                "parse_bonds": RawBondsConfig(),
                "parse_atoms_is_outer_or_not": True,
                "attach_is_adsorbate": True,
            },
            calculator=EMTCalcConfig(),
            outputs=str(tmp_path / f"out_{parallel}_{run_type}"),
            max_steps=max_steps,
            max_times=10.0,
            run_type=run_type,
            parallel=parallel,
            parallel_workers=workers,
            parallel_ncpus_for_tasks=1,
            restart=False,
            logfile="-",
            loglevel="WARNING",
            site=SiteConfig(
                method="distance", env_threshold=5.0, max_moved_threshold=3.5
            ),
            exploration=ExplConfig(
                search_mode="cluster",
                maxtry=2,
                maxconfidence=1,
                max_ncore_for_surface=1,
                optimization_for_system=False,
                batch_size=2,
                stopping_rule="fixed_budget",
            ),
            event=EventConfig(
                check_frequency=False,
                prefactor_mode="fixed",
                max_force=0.2,
                simplified_threshold=3.0,
                gas_sticking={},
            ),
            optimizer=OptConfig(fmax=0.2, steps=10),
        )
    )
    return cfg  # type: ignore[return-value]


def test_rxnet_compute_worker_local_pool_and_cache_specs(
    tmp_path: Path,
) -> None:
    """_RxNetComputeWorker runs inside LocalWorkerPool with caching."""
    cfg = _make_config(tmp_path, parallel="multiprocessing", workers=2)
    co = Gas.from_ase(molecule("CO"), sticking=1.0)
    slab = System.from_ase(
        fcc111("Cu", size=(2, 2, 2), vacuum=8.0),
        parse_atoms_is_outer_or_not=True,
    )
    cluster = Cluster.from_select(
        slab,
        core=[0],
        env_threshold=5.0,
        max_moved_threshold=3.5,
        method="distance",
    )

    with LocalWorkerPool(
        _RxNetWorkerFactory(cfg),
        size=2,
        worker_threads=1,
        method_cache_specs=RXNETGEN_METHOD_CACHE_SPECS,
    ) as pool:
        res = pool.run_one(
            "run_optimization",
            co,
            "CO",
            allow_hash_change=False,
            allow_not_connected=False,
            run_vibration=False,
            deep_copy=True,
        )
        assert isinstance(res.result, Gas)
        assert res.graph_label == "CO"

        # Repeated match chunk hits worker-side system/pattern_store cache.
        pat_store = {"p0": cluster}
        for i in range(3):
            pool.submit(
                "run_match_unique_chunk",
                slab,
                [("p0", 0.0)],
                pat_store,
                meta=i,
                cache_keys={0: "sys:slab0", 2: "pat:v1"},
            )
        drained = pool.drain()
        assert len(drained) == 3
        assert all(exc is None for _, _, exc in drained)
        assert all(len(val) == 1 for val, _, _ in drained)


def test_worker_pool_adapter_isolates_single_task_exception(
    tmp_path: Path,
) -> None:
    """WorkerPoolAdapter returns (None, meta, exc) without breaking batch."""
    cfg = _make_config(tmp_path, parallel="serial")
    pool = SerialWorkerPool(
        _RxNetWorkerFactory(cfg),
        method_cache_specs=RXNETGEN_METHOD_CACHE_SPECS,
    )
    try:

        def _dispatch(item: Any) -> None:
            if item == "bad":
                pool.submit("nonexistent_method", meta=item)
            else:
                co = Gas.from_ase(molecule("CO"), sticking=1.0)
                pool.submit(
                    "run_optimization",
                    co,
                    "CO",
                    meta=item,
                    run_vibration=False,
                )

        adapter = WorkerPoolAdapter(pool, dispatch_fn=_dispatch)
        assert adapter.concurrency == 1
        assert adapter.has_capacity()
        adapter.submit_work("bad")
        adapter.submit_work("good")
        out = adapter.wait_completed(max_returns=2)
        assert len(out) == 2
        res_bad, meta_bad, exc_bad = out[0]
        res_good, meta_good, exc_good = out[1]
        assert res_bad is None and meta_bad == "bad" and exc_bad is not None
        assert res_good is not None and meta_good == "good" and exc_good is None
    finally:
        pool.close()


def test_mpi_single_rank_rejected_with_mpirun_guidance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Explicit parallel='mpi' on world_size=1 instructs `mpirun -n >=2`."""
    import rxnetgen.parallel as rpar

    monkeypatch.setattr(rpar, "mpi_available", lambda: True)
    monkeypatch.setattr(rpar, "mpi_world_size_hint", lambda: 1)
    cfg = _make_config(tmp_path, parallel="mpi")
    with pytest.raises(ValueError, match="mpirun"):
        OTFKMC(config=cfg)


@pytest.mark.parametrize("backend", ["dask", "dask-mpi"])
def test_dask_and_dask_mpi_runner_wiring_mocked(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    backend: str,
) -> None:
    """dask and dask-mpi runners pass cluster options to get_worker_pool."""
    import arrayff.parallel as apar
    import arrayff.parallel.registry as reg
    import rxnetgen.parallel as rpar

    captured: list[tuple[str, int | None, dict[str, Any]]] = []

    def fake_get_worker_pool(
        worker_factory: Any,
        *,
        backend: str = "auto",
        size: int | None = None,
        **kwargs: Any,
    ) -> SerialWorkerPool:
        captured.append((backend, size, dict(kwargs)))
        return SerialWorkerPool(
            worker_factory,
            method_cache_specs=kwargs.get("method_cache_specs"),
        )

    monkeypatch.setattr(rpar, "dask_available", lambda: True)
    monkeypatch.setattr(rpar, "dask_mpi_available", lambda: True)
    monkeypatch.setattr(apar, "get_worker_pool", fake_get_worker_pool)
    monkeypatch.setattr(reg, "get_worker_pool", fake_get_worker_pool)

    cfg = _make_config(
        tmp_path,
        parallel=backend,
        run_type="rxngen",
        workers=0 if backend == "dask-mpi" else 2,
        max_steps=1,
    )
    cfg.parallel_address = "tcp://127.0.0.1:8786"
    cfg.parallel_interface = "eth0"

    with ReactionNetworkGenerator(config=cfg) as runner:
        assert runner.worker_pool is not None
        assert len(captured) == 1
        got_backend, got_size, got_kw = captured[0]
        assert got_backend == backend
        assert got_kw["interface"] == "eth0"
        assert got_kw["method_cache_specs"] is RXNETGEN_METHOD_CACHE_SPECS
        if backend == "dask":
            assert got_size == 2
            assert got_kw["address"] == "tcp://127.0.0.1:8786"
        else:
            assert got_size is None
            assert got_kw["shutdown_mpi_on_exit"] is True
        ok, _ = runner.explore()
        assert ok is True


def test_multiprocessing_runner_uses_persistent_local_worker_pool(
    tmp_path: Path,
) -> None:
    """parallel='multiprocessing' instantiates LocalWorkerPool and explores."""
    cfg = _make_config(
        tmp_path,
        parallel="multiprocessing",
        run_type="rxngen",
        workers=2,
        max_steps=1,
    )
    with ReactionNetworkGenerator(config=cfg) as runner:
        assert isinstance(runner.worker_pool, LocalWorkerPool)
        assert runner.worker_pool.size == 2
        ok, _ = runner.explore()
        assert ok is True


def test_import_runner_without_ray_available() -> None:
    """Importing rxnetgen.runner must succeed when ray is unavailable."""
    code = (
        "import sys; sys.modules['ray'] = None; "
        "import rxnetgen.runner as r; "
        "assert hasattr(r, 'OTFKMC') and hasattr(r, 'ReactionNetworkGenerator')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
