# ruff: noqa: D100, D101, D102, D103, D104
"""Regression tests for serial, multiprocessing, and shared speedups."""

from __future__ import annotations

import concurrent.futures as cf
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from ase import Atoms
from ase.build import fcc111
from ase.calculators.emt import EMT
from ase.cluster import Octahedron
from graphatoms.system import Gas, SysGraph
from omegaconf import OmegaConf

from rxnetgen.config import (
    AseReadAtomsConfig,
    Config,
    EMTCalcConfig,
    EventConfig,
    RawBondsConfig,
)
from rxnetgen.network import ReactionNetwork
from rxnetgen.parallel import get_executor
from rxnetgen.parallel._base import MultiprocessingExecutor, SerialExecutor
from rxnetgen.reaction import ApplyPayload, Reaction
from rxnetgen.runner.base.otfkmc import update_gas_number
from rxnetgen.runner.common._helper import (
    _calculator_cache_key,
    get_calculator,
    resolve_worker_config,
    set_worker_config,
)
from rxnetgen.runner.otfkmc import OTFKMC
from rxnetgen.utils import asetools

DATA = Path(__file__).parent.parent / "data"


def _mp_probe_worker_cfg(x: int) -> tuple[int, str]:
    """Top-level picklable probe verifying _mp_init_worker cached config."""
    cfg = resolve_worker_config(None)
    return x * 2, str(cfg.parallel)


def _mp_square(x: int) -> int:
    return x * x


def _sample_reaction() -> Reaction:
    d = DATA / "for-match"
    r = SysGraph.read_npz(d / "minima" / "Pd236" / "1824a8.npz")
    p = SysGraph.read_npz(d / "minima" / "Pd236" / "515f12.npz")
    ts = SysGraph.read_npz(d / "ts" / "Pd236" / "1824a8.npz")
    return Reaction(R=r, T=ts, P=p).simplify()


def test_serial_executor_is_true_in_process_and_supports_cancel() -> None:
    """SerialExecutor runs in-process without pickling and supports cancel."""
    ex = get_executor("serial")
    assert isinstance(ex, SerialExecutor)
    assert ex.nworkers == 1
    assert not ex.has_worker_config

    # Local closures are unpicklable; succeeding proves zero subprocess/pickle.
    local_state = {"called": 0}

    def _local_closure(val: int) -> tuple[int, int]:
        local_state["called"] += 1
        return os.getpid(), val + 10

    f1 = ex.submit(_local_closure, 5)
    f2 = ex.submit(_local_closure, 7)
    ex.cancel(f2)
    assert f2.cancelled() is True
    assert local_state["called"] == 0  # lazy execution

    res_batch, rem = ex.wait_batch([f1, f2], max_returns=4)
    assert rem == [f2]
    assert len(res_batch) == 1
    pid, out = res_batch[0]
    assert pid == os.getpid()
    assert out == 15
    assert local_state["called"] == 1
    with pytest.raises(cf.CancelledError):
        ex.get(f2)

    # Exception propagation through wait()
    def _boom() -> None:
        raise ValueError("serial boom")

    f_err = ex.submit(_boom)
    with pytest.raises(ValueError, match="serial boom"):
        ex.wait([f_err])
    ex.shutdown()


def test_multiprocessing_executor_worker_config_wait_batch_and_headroom() -> (
    None
):
    """MP executor caches worker_config once, supports wait_batch & headroom."""
    cfg = OmegaConf.structured(
        Config(
            atoms=AseReadAtomsConfig(filename="dummy.xyz"),
            bonds=RawBondsConfig(),
            system={"_target_": "graphatoms.system.System.from_ase"},
            calculator=EMTCalcConfig(),
            parallel="multiprocessing",
            parallel_workers=2,
            parallel_ncpus_for_tasks=1,
        )
    )
    ex = get_executor(
        "multiprocessing",
        nworkers=2,
        ncpus_for_tasks=1,
        worker_config=cfg,
    )
    assert isinstance(ex, MultiprocessingExecutor)
    assert ex.nworkers == 2
    assert ex.has_worker_config is True
    try:
        futs = [ex.submit(_mp_probe_worker_cfg, i) for i in range(6)]
        results: list[tuple[int, str]] = []
        while futs:
            batch, futs = ex.wait_batch(futs, max_returns=4)
            results.extend(batch)
        assert sorted(results) == [
            (0, "multiprocessing"),
            (2, "multiprocessing"),
            (4, "multiprocessing"),
            (6, "multiprocessing"),
            (8, "multiprocessing"),
            (10, "multiprocessing"),
        ]
    finally:
        ex.shutdown()

    # Auto headroom reserves 1 CPU on >=4-CPU hosts when nworkers is auto.
    cpu_cnt = os.cpu_count() or 1
    if cpu_cnt >= 4:
        auto_ex = get_executor(
            "multiprocessing",
            nworkers=None,
            ncpus_for_tasks=1,
            reserve_driver_cpus=-1,
        )
        try:
            assert auto_ex.nworkers == cpu_cnt - 1
        finally:
            auto_ex.shutdown()


def test_worker_config_and_calculator_cache_fast_path() -> None:
    """Calculator cache key fast-path and worker config resolver work."""
    cfg = OmegaConf.structured(
        Config(
            atoms=AseReadAtomsConfig(filename="dummy.xyz"),
            bonds=RawBondsConfig(),
            system={"_target_": "graphatoms.system.System.from_ase"},
            calculator=EMTCalcConfig(),
            parallel="serial",
        )
    )
    k1 = _calculator_cache_key(cfg.calculator)
    k2 = _calculator_cache_key(cfg.calculator)
    assert k1 == k2

    c1 = get_calculator(cfg)
    c2 = get_calculator(cfg)
    assert c1 is c2

    prev = set_worker_config(cfg)
    try:
        assert resolve_worker_config(None) is cfg
        assert resolve_worker_config(cfg) is cfg
    finally:
        set_worker_config(prev)


def test_asetools_opt_and_dimer_irun_and_mlogfile_none() -> None:
    """irun-based opt & dimer preserve convergence & match expected energies."""
    slab = fcc111("Cu", size=(2, 2, 2), vacuum=6.0)
    slab.rattle(stdev=0.05, seed=7)
    calc = EMT()

    traj_full, conv_full = asetools.call_optimization(
        slab.copy(),
        calc,
        method="BFGS",
        max_steps=50,
        fmax=0.05,
        record_trajectory=True,
    )
    traj_min, conv_min = asetools.call_optimization(
        slab.copy(),
        calc,
        method="BFGS",
        max_steps=50,
        fmax=0.05,
        record_trajectory=False,
    )
    assert conv_full is True
    assert conv_min is True
    assert len(traj_min) == 1
    assert np.allclose(
        traj_full[-1].get_positions(),
        traj_min[-1].get_positions(),
        atol=1e-10,
    )

    # Dimer with record_trajectory=False skips redundant initial energy eval
    # and runs cleanly with mlogfile=None.
    opt_atoms = traj_min[-1].copy()
    disp = np.zeros_like(opt_atoms.get_positions())
    disp[-1, 0] = 0.08
    d_res = asetools.call_dimer_extended(
        opt_atoms.copy(),
        calc,
        displacement=disp,
        max_steps=5,
        fmax=0.05,
        record_trajectory=False,
    )
    assert len(d_res.trajectory) == 2
    assert isinstance(d_res.converged, bool)
    assert d_res.eigenmode is not None and d_res.eigenmode.shape == disp.shape
    assert d_res.n_force_calls > 0


def test_network_event_fingerprint_o1_and_exclude_keys(
    tmp_path: Path,
) -> None:
    """O(1) get_event_fingerprint and incremental exclude_keys match full."""
    net = ReactionNetwork(
        path=tmp_path / "event",
        restart=False,
        config=EventConfig(),
    )
    rxn = _sample_reaction()
    net.write_event(rxn, "c1", "s1", persist=False)

    fp = net.get_event_fingerprint(rxn.hash)
    assert fp is not None
    assert fp.event_hash == rxn.hash
    assert net.get_event_fingerprint("non-existent-hash") is None

    full = net.get_known_event_fingerprints()
    assert rxn.hash in full
    delta = net.get_known_event_fingerprints(exclude_keys={rxn.hash})
    assert delta == {}


def test_update_gas_number_accepts_apply_payload() -> None:
    """TS-free ApplyPayload updates gas_number_dct identically to Adsorption."""
    bonds = OmegaConf.structured(RawBondsConfig())
    gas = Gas.from_name("CO", parse_bonds=bonds)
    r = SysGraph.from_ase(Octahedron("Pd", 2), parse_bonds=bonds)
    p_atoms = r.to_ase() + Atoms("CO", positions=[[0, 0, 4.0], [0, 0, 5.15]])
    p = SysGraph.from_ase(p_atoms, parse_bonds=bonds)

    ads_pl = ApplyPayload(R=r, P=p, G=gas)
    des_pl = ads_pl.reversed

    logger = SimpleNamespace(info=lambda *_a, **_k: None)
    gkey = gas.get_key_for_metadata()
    counts = {gkey: 10.0}

    update_gas_number(ads_pl, counts, logger)
    assert counts[gkey] == 9.0
    update_gas_number(des_pl, counts, logger)
    assert counts[gkey] == 10.0


def test_serial_vs_multiprocessing_exploration_exact_parity(
    tmp_path: Path,
) -> None:
    """Serial and multiprocessing produce identical event hashes on Pd19."""
    atoms = Octahedron("Pd", 3)

    def _run_one(backend: str, out_dir: Path) -> tuple[str, ...]:
        cfg = OmegaConf.structured(
            Config(
                outputs=str(out_dir),
                restart=False,
                run_type="otfkmc",
                max_steps=1,
                parallel=backend,
                parallel_workers=1 if backend == "serial" else 2,
                parallel_ncpus_for_tasks=1,
                pin_worker_threads=True,
                loglevel="error",
                calculator=EMTCalcConfig(),
                bonds=RawBondsConfig(),
                atoms=AseReadAtomsConfig(filename="dummy.xyz"),
                system={"_target_": "graphatoms.system.System.from_ase"},
            )
        )
        cfg.site.env_threshold = 8.0
        cfg.site.max_moved_threshold = 4.0
        cfg.exploration.maxtry = 4
        cfg.exploration.batch_size = 2
        cfg.exploration.stopping_rule = "fixed_budget"
        cfg.exploration.rng_seed = 42
        cfg.exploration.record_trajectories = False
        cfg.event.vib_mode = "dimer_mask"
        cfg.event.gas_sticking = {}
        cfg.initial_gas_pressure = {}

        runner = OTFKMC(config=cfg)
        try:
            sys_obj = runner.get_system_for(atoms)
            ok, _ = runner.explore(sys_obj)
            assert ok is True
            # Also exercise analysis_batch across 2 duplicate/cached systems
            res_batch = runner.analysis_batch({"s0": sys_obj, "s1": sys_obj})
            assert len(res_batch) == 2
            assert res_batch["s0"][1] == res_batch["s1"][1]
            return tuple(sorted(runner.network.metadata.table.key_rxn))
        finally:
            runner.executor.shutdown()

    h_serial = _run_one("serial", tmp_path / "serial")
    h_mp = _run_one("multiprocessing", tmp_path / "mp")
    assert h_serial == h_mp
