# ruff: noqa: D100, D101, D102, D103, D104
"""Behavior tests for upstream API compatibility fallbacks."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest
from ase.build import add_adsorbate, fcc111, molecule
from graphatoms.system import Gas, SysGraph, System
from omegaconf import OmegaConf

import rxnetgen.parallel as rpar
import rxnetgen.utils.adsorption as rads
from rxnetgen.config.bonds import RawBondsConfig
from rxnetgen.reaction._event import free_energy_clamped
from rxnetgen.runner.common._incremental import IncrementalKMCState


def _sample_slab_and_gas() -> tuple[SysGraph, Gas]:
    bonds = OmegaConf.structured(RawBondsConfig())
    slab_atoms = fcc111("Cu", size=(2, 2, 2), vacuum=10.0)
    slab = SysGraph.from_ase(slab_atoms, parse_bonds=bonds).update_energetics(
        energy=-42.5,
        fmax=0.0,
        frequencies=np.array([-15.0, 12.0, 29.99, 30.01, 150.0, 420.0]),
        deep=True,
    )
    co_ase = molecule("CO")
    co_ase.center(vacuum=6.0)
    gas = Gas.from_ase(
        co_ase, parse_bonds=bonds, sticking=1.0
    ).update_energetics(
        energy=-14.8,
        fmax=0.0,
        frequencies=np.array([2140.0]),
        deep=True,
    )
    return slab, gas


def test_free_energy_clamped_fallback_matches_native_and_is_continuous() -> (
    None
):
    """Truhlar-clamped fallback matches native path and avoids step jumps."""
    slab, gas = _sample_slab_and_gas()

    for temp in (0.0, 300.0, 500.0, 800.0):
        for fqmin in (20.0, 30.0, 50.0):
            native = free_energy_clamped(
                slab, fqmin=fqmin, temp=temp, force_fallback=False
            )
            fallback = free_energy_clamped(
                slab, fqmin=fqmin, temp=temp, force_fallback=True
            )
            assert abs(native - fallback) < 1e-12

    for temp in (300.0, 600.0):
        for pres in (1000.0, 101325.0):
            g_nat = free_energy_clamped(
                gas,
                fqmin=30.0,
                temp=temp,
                pressure=pres,
                force_fallback=False,
            )
            g_fb = free_energy_clamped(
                gas,
                fqmin=30.0,
                temp=temp,
                pressure=pres,
                force_fallback=True,
            )
            assert abs(g_nat - g_fb) < 1e-12

    # Continuity across fqmin=50 cm^-1 on fallback path
    g_lo = slab.update_energetics(
        energy=-42.5,
        fmax=0.0,
        frequencies=np.array([49.99, 120.0, 240.0, 360.0]),
        deep=True,
    )
    g_hi = slab.update_energetics(
        energy=-42.5,
        fmax=0.0,
        frequencies=np.array([50.01, 120.0, 240.0, 360.0]),
        deep=True,
    )
    fe_lo = free_energy_clamped(
        g_lo, fqmin=50.0, temp=500.0, force_fallback=True
    )
    fe_hi = free_energy_clamped(
        g_hi, fqmin=50.0, temp=500.0, force_fallback=True
    )
    assert abs(fe_hi - fe_lo) < 1e-4


def test_mpi_world_size_hint_and_resolve_engine_fallbacks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fallback MPI hint and engine resolution work without newer kwargs."""
    monkeypatch.setattr(
        rpar._aff_parallel, "mpi_world_size_hint", None, raising=False
    )
    monkeypatch.setattr(rpar, "mpi_available", lambda: False)
    assert rpar.mpi_world_size_hint() == 0

    monkeypatch.setattr(rpar, "mpi_available", lambda: True)
    for var in rpar._MPI_SIZE_ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.delitem(rpar.sys.modules, "mpi4py.MPI", raising=False)
    assert rpar.mpi_world_size_hint() == 1
    assert "mpi4py.MPI" not in rpar.sys.modules

    # Simulate legacy resolve_engine signature lacking prefer_mpi_in_auto
    def _legacy_resolve(
        requested: str,
        workers: int,
        *,
        default_backend: str = "multiprocessing",
        engines: tuple[str, ...] = ("auto", "serial", "multiprocessing"),
        is_mpi_available: Any = None,
    ) -> str:
        del engines, is_mpi_available
        if requested == "auto":
            return "serial" if workers <= 1 else default_backend
        return requested

    monkeypatch.setattr(rpar, "resolve_engine", _legacy_resolve)
    monkeypatch.setattr(rpar, "_RESOLVE_ENGINE_PARAMS", frozenset())

    backend, nworkers = rpar.resolve_rxnetgen_parallel(
        "auto",
        is_mpi_available=lambda: True,
        mpi_world_size_fn=lambda: 4,
        available_cpus_fn=lambda: 8,
    )
    assert backend == "mpi"
    assert nworkers == 3

    backend_local, nworkers_local = rpar.resolve_rxnetgen_parallel(
        "auto",
        is_mpi_available=lambda: False,
        mpi_world_size_fn=lambda: 0,
        available_cpus_fn=lambda: 4,
    )
    assert backend_local == "multiprocessing"
    assert nworkers_local >= 1


def test_incremental_state_skips_catalog_matcher_when_absent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Missing CatalogMatcher degrades cleanly to empty batch output."""
    import graphatoms.system as ga_sys

    monkeypatch.setattr(ga_sys, "CatalogMatcher", None, raising=False)
    bonds = OmegaConf.structured(RawBondsConfig())
    slab = System.from_ase(
        fcc111("Cu", size=(2, 2, 2), vacuum=10.0), parse_bonds=bonds
    )
    state = IncrementalKMCState()
    patterns = {f"p{i}": slab for i in range(5)}
    for key in patterns:
        state.raw_pat_matches[(key, 0.0)] = None
    out = state._batch_exact_catalog_matches(
        slab,
        patterns,
        np.array([0], dtype=np.int32),
        set(),
    )
    assert out == {}


def test_ladder_fallback_matches_sampling_grid_counts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fallback ladder computation matches native Sampling.from_ladder."""
    native_from_ladder = getattr(rads.Sampling, "from_ladder", None)
    native_map = {}
    if native_from_ladder is not None:
        for lvl in ("L1", "L2", "L3", "L4", "L5"):
            native_map[lvl] = native_from_ladder(
                lvl, hemisphere=True, d_mode="adaptive"
            )

    monkeypatch.setattr(rads.Sampling, "from_ladder", None, raising=False)
    for lvl in ("L1", "L2", "L3", "L4", "L5"):
        fb = rads._sampling_from_ladder_compat(lvl)
        assert fb.hemisphere is True
        assert fb.include_normal is True
        assert fb.d_mode == "adaptive"
        assert fb.n_oa >= 4 and fb.n_rot >= 4 and fb.n_d >= 2
        if lvl in native_map:
            assert fb.n_oa == native_map[lvl].n_oa
            assert fb.n_rot == native_map[lvl].n_rot
            assert fb.n_d == native_map[lvl].n_d

    custom = rads._sampling_from_ladder_compat(25.0)
    assert custom.n_oa >= 4 and custom.n_rot >= 4
    assert math.isfinite(custom.n_d)


def test_adsorption_pipeline_without_optional_strain_and_new_kwargs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Candidate generation succeeds when newer Adsorption kwargs are absent."""
    monkeypatch.setattr(rads, "AdsorbateStrainFilter", None)
    monkeypatch.setattr(
        rads,
        "_GEN_PARAMS",
        rads._GEN_PARAMS - {"n_clean_substrate"},
    )
    monkeypatch.setattr(
        rads,
        "_GA_SITES_PARAMS",
        rads._GA_SITES_PARAMS - {"exclude_adsorbate_atoms", "is_adsorbate"},
    )
    monkeypatch.setattr(
        rads,
        "_ROTAMER_PARAMS",
        rads._ROTAMER_PARAMS - {"filter_clashes"},
    )

    slab = fcc111("Cu", size=(2, 2, 2), vacuum=10.0)
    n_clean = len(slab)
    add_adsorbate(slab, molecule("CO"), 1.85, "ontop")
    slab.info["is_adsorbate"] = np.array(
        [i >= n_clean for i in range(len(slab))], dtype=bool
    )
    sys_cov = System.from_ase(
        slab,
        parse_bonds=OmegaConf.structured(RawBondsConfig()),
        parse_atoms_is_outer_or_not=True,
    )
    poses = rads.generate_adsorption_candidates(
        sys_cov,
        cores=None,
        adsorbate="H2O",
        ladder="L1",
        max_per_core=2,
        max_strain=3.0,
        exclude_adsorbate_atoms=True,
        n_clean_substrate=n_clean,
    )
    assert len(poses) >= 1
    assert all(p.shape == (3, 3) for p in poses)
