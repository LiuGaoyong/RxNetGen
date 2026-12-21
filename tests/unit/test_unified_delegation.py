"""Regression tests for unified ArrayFF/GraphAtoms/Adsorption delegation."""

from __future__ import annotations

import inspect

import numpy as np
from arrayff.interfaces.ase import ArrayFFCalculator
from ase.build import fcc111, molecule
from ase.calculators.emt import EMT
from graphatoms.system import System
from graphatoms.utils.parser import hydra_parse
from omegaconf import OmegaConf

from rxnetgen.config.calculator import ArrayFFCalcConfig
from rxnetgen.parallel import SharedSystemHandle, resolve_shared_system
from rxnetgen.runner.common._incremental import fast_state_key
from rxnetgen.utils import adsorption as ads_mod
from rxnetgen.utils.asetools import call_optimization


def test_shared_system_handle_preserves_is_core_and_all_fields() -> None:
    slab = fcc111("Cu", size=(2, 2, 2), vacuum=8.0)
    sys = System.from_ase(slab, parse_atoms_is_outer_or_not=True)
    is_core = np.zeros(sys.natoms, dtype=bool)
    is_core[0] = True
    sys_core = sys.model_copy(update={"is_core": is_core})

    with SharedSystemHandle(sys_core, enabled=True, min_natoms=1) as payload:
        rebuilt = resolve_shared_system(payload)
        assert isinstance(rebuilt, System)
        assert rebuilt == sys_core
        np.testing.assert_array_equal(rebuilt.is_core, is_core)


def test_arrayff_calculator_preset_instantiates() -> None:
    cfg = OmegaConf.structured(
        ArrayFFCalcConfig(_args_=["lj"], backend="numpy")
    )
    calc = hydra_parse(cfg, ArrayFFCalculator)
    assert isinstance(calc, ArrayFFCalculator)
    atoms = molecule("H2")
    atoms.calc = calc
    assert np.isfinite(atoms.get_potential_energy())


def test_fast_state_key_matches_graphatoms_metadata_key() -> None:
    slab = fcc111("Cu", size=(2, 2, 2), vacuum=8.0)
    sys = System.from_ase(slab)
    assert fast_state_key(sys, threshold=100) == sys.get_key_for_metadata(
        False, method="bliss"
    )
    assert fast_state_key(sys, threshold=1) == sys.get_key_for_metadata(
        False, method="wl"
    )


def test_adsorption_wrapper_uses_adsorption_geometry_not_graphatoms() -> None:
    src = inspect.getsource(ads_mod)
    assert "from graphatoms.geometry import" not in src
    assert "from adsorption.geometry import" in src


def test_call_optimization_delegates_cleanly() -> None:
    co = molecule("CO")
    co.positions[1, 2] += 0.2
    traj, converged = call_optimization(
        co, EMT(), max_steps=30, fmax=0.05, record_trajectory=False
    )
    assert converged is True
    assert len(traj) == 1
