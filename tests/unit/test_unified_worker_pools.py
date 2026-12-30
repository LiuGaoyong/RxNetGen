# ruff: noqa: D100, D101, D102, D103, D104
"""Tests for parallel='auto', 6-backend pools (incl. MPI), vib."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from arrayff.parallel import LocalWorkerPool, SerialWorkerPool
from ase.build import add_adsorbate, fcc100
from ase.calculators.emt import EMT
from ase.constraints import FixAtoms
from ase.io import write as ase_write
from omegaconf import OmegaConf

from rxnetgen.config import (
    AseReadAtomsConfig,
    Config,
    EMTCalcConfig,
    EventConfig,
    ExplConfig,
    OptConfig,
    RawBondsConfig,
)
from rxnetgen.parallel import resolve_rxnetgen_parallel
from rxnetgen.runner import OTFKMC, _run_with_mpi_session
from rxnetgen.utils import asetools


def test_default_parallel_is_auto_and_all_auto_branches() -> None:
    """Verify Config.parallel=='auto' and every auto-resolution branch."""
    assert Config().parallel == "auto"

    # 1) No mpi4py + 8 CPUs -> multiprocessing
    b1, w1 = resolve_rxnetgen_parallel(
        "auto",
        parallel_workers=0,
        is_mpi_available=lambda: False,
        available_cpus_fn=lambda: 8,
    )
    assert b1 == "multiprocessing" and w1 >= 2

    # 2) mpi4py installed + multi-rank (world_size=8) -> mpi (7 worker ranks)
    b2, w2 = resolve_rxnetgen_parallel(
        "auto",
        parallel_workers=0,
        is_mpi_available=lambda: True,
        mpi_world_size_fn=lambda: 8,
        available_cpus_fn=lambda: 8,
    )
    assert b2 == "mpi" and w2 == 7

    # 3) mpi4py + single rank -> safe MP fallback + INFO log
    logs: list[str] = []

    class _CapLog:
        def info(self, msg: str) -> None:
            logs.append(msg)

    b3, w3 = resolve_rxnetgen_parallel(
        "auto",
        parallel_workers=0,
        is_mpi_available=lambda: True,
        mpi_world_size_fn=lambda: 1,
        available_cpus_fn=lambda: 6,
        logger=_CapLog(),
    )
    assert b3 == "multiprocessing" and w3 >= 2
    assert any("MPI_Init" in m for m in logs)

    # 4) parallel_workers == 1 -> serial
    b4, w4 = resolve_rxnetgen_parallel(
        "auto",
        parallel_workers=1,
        is_mpi_available=lambda: False,
        available_cpus_fn=lambda: 8,
    )
    assert b4 == "serial" and w4 == 1

    # 5) Explicit mpi + world_size=1 -> clear ValueError mentioning mpirun
    with pytest.raises(ValueError, match="mpirun"):
        resolve_rxnetgen_parallel(
            "mpi",
            is_mpi_available=lambda: True,
            mpi_world_size_fn=lambda: 1,
        )

    # 6) Explicit mpi + no mpi4py -> ImportError
    with pytest.raises(ImportError, match="mpi4py"):
        resolve_rxnetgen_parallel(
            "mpi",
            is_mpi_available=lambda: False,
        )


def test_lazy_import_without_ray_or_mpi4py() -> None:
    """Importing rxnetgen runner/parallel must not load ray or mpi4py."""
    code = (
        "import sys; sys.modules['ray'] = None; sys.modules['mpi4py'] = None; "
        "import rxnetgen.parallel, rxnetgen.runner; "
        "assert 'ray' not in sys.modules or sys.modules['ray'] is None"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_mocked_mpi_worker_pool_session_spmd_driver_and_worker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify SPMD _run_with_mpi_session for worker and root ranks."""
    import arrayff.parallel as apar

    slab = fcc100("Pt", size=(3, 3, 1), vacuum=10.0)
    add_adsorbate(slab, "Pt", 1.611, "hollow")
    slab.set_constraint(FixAtoms(mask=[a.tag > 0 for a in slab]))
    slab_p = tmp_path / "slab.traj"
    ase_write(slab_p.as_posix(), slab)

    cfg: Config = OmegaConf.structured(  # type: ignore[assignment]
        Config(
            atoms=AseReadAtomsConfig(filename=slab_p.as_posix()),
            bonds=RawBondsConfig(),
            system={
                "_target_": "ase.io.read",
                "filename": slab_p.as_posix(),
            },
            calculator=EMTCalcConfig(),
            outputs=(tmp_path / "mpi_out").as_posix(),
            max_steps=0,
            run_type="rxngen",
            parallel="serial",
            restart=False,
            logfile="-",
            event=EventConfig(
                check_frequency=False,
                prefactor_mode="fixed",
                simplified_threshold=3.3,
            ),
            exploration=ExplConfig(maxtry=1, batch_size=1),
            optimizer=OptConfig(fmax=0.2, steps=5),
        )
    )

    entered: list[str] = []

    # 1) Non-root worker rank receives pool=None and returns immediately.
    class _WorkerRankSession:
        def __init__(self, *a: Any, **kw: Any) -> None:
            pass

        def __enter__(self) -> Any:
            entered.append("worker_enter")
            return None

        def __exit__(self, *a: Any) -> None:
            entered.append("worker_exit")

    monkeypatch.setattr(apar, "MPIWorkerPoolSession", _WorkerRankSession)
    _run_with_mpi_session(cfg, "rxngen")
    assert entered == ["worker_enter", "worker_exit"]

    # 2) Root rank receives active pool and drives runner cleanly.
    entered.clear()

    class _RootRankSession:
        def __init__(self, factory: Any, **kw: Any) -> None:
            self._pool = SerialWorkerPool(
                factory, method_cache_specs=kw.get("method_cache_specs")
            )

        def __enter__(self) -> Any:
            entered.append("root_enter")
            return self._pool

        def __exit__(self, *a: Any) -> None:
            self._pool.close()
            entered.append("root_exit")

    monkeypatch.setattr(apar, "MPIWorkerPoolSession", _RootRankSession)
    _run_with_mpi_session(cfg, "rxngen")
    assert entered == ["root_enter", "root_exit"]


def test_parallel_single_state_fd_vibration_matches_serial(
    tmp_path: Path,
) -> None:
    """Verify run_parallel_vib_on_pool matches serial call_vib."""
    slab = fcc100("Pt", size=(3, 3, 1), vacuum=10.0)
    add_adsorbate(slab, "Pt", 1.611, "hollow")
    slab.set_constraint(FixAtoms(mask=[a.tag > 0 for a in slab]))
    slab_p = tmp_path / "slab.traj"
    ase_write(slab_p.as_posix(), slab)

    cfg: Config = OmegaConf.structured(  # type: ignore[assignment]
        Config(
            atoms=AseReadAtomsConfig(filename=slab_p.as_posix()),
            bonds=RawBondsConfig(),
            system={
                "_target_": "ase.io.read",
                "filename": slab_p.as_posix(),
            },
            calculator=EMTCalcConfig(),
            outputs=(tmp_path / "vib_out").as_posix(),
            max_steps=0,
            run_type="otfkmc",
            parallel="multiprocessing",
            parallel_workers=2,
            restart=False,
            logfile="-",
            event=EventConfig(
                check_frequency=False,
                prefactor_mode="fixed",
                simplified_threshold=3.3,
            ),
        )
    )
    f_serial, _ = asetools.call_vib(slab.copy(), EMT(), delta=0.01)
    with OTFKMC(config=cfg) as runner:
        assert isinstance(runner.worker_pool, LocalWorkerPool)
        f_par, _ = runner.run_parallel_vib_on_pool(slab.copy(), delta=0.01)
    np.testing.assert_allclose(f_par, f_serial, atol=1e-8)
