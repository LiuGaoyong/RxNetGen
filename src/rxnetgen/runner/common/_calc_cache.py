"""Per-process calculator caching, worker config state, and thread pinning."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator
from graphatoms.utils.parser import hydra_parse

from rxnetgen.config import Config
from rxnetgen.parallel._base import pin_worker_threads

__all__ = [
    "_CALCULATOR_CACHE",
    "_NEB_CALCULATOR_POOL",
    "_calculator_cache_key",
    "_extract_cached_energy_and_fmax",
    "_maybe_pin_threads",
    "get_calculator",
    "get_neb_calculators",
    "resolve_worker_config",
    "set_worker_config",
]

_CALCULATOR_CACHE: dict[str, Calculator] = {}
_CALCULATOR_FAST_REF: tuple[int, Any, str] | None = None
_NEB_CALCULATOR_POOL: dict[tuple[str, int], list[Calculator]] = {}
_PINNED_NCPUS: int | None = None
_WORKER_CONFIG: Config | None = None


def set_worker_config(config: Config | None) -> None:
    """Cache the process-wide ``Config`` inside a multiprocessing worker."""
    global _WORKER_CONFIG
    _WORKER_CONFIG = config


def resolve_worker_config(config: Config | None) -> Config:
    """Return ``config`` if given, else fall back to the worker's cached one."""
    if config is not None:
        return config
    if _WORKER_CONFIG is None:
        raise RuntimeError(
            "Worker config is not initialized; pass `config` explicitly."
        )
    return _WORKER_CONFIG


def _maybe_pin_threads(config: Config) -> None:
    """Pin OpenMP/BLAS/PyTorch threads once per worker process."""
    global _PINNED_NCPUS
    if not bool(getattr(config, "pin_worker_threads", True)):
        return
    parallel = str(getattr(config, "parallel", "serial")).lower()
    if parallel == "serial":
        return
    ncpus = max(1, int(getattr(config, "parallel_ncpus_for_tasks", 1) or 1))
    if ncpus == _PINNED_NCPUS:
        return
    pin_worker_threads(ncpus)
    _PINNED_NCPUS = ncpus


def _calculator_cache_key(calc_cfg: Any) -> str:
    """Return a canonical YAML cache key for ``config.calculator``."""
    global _CALCULATOR_FAST_REF
    from omegaconf import DictConfig, ListConfig, OmegaConf

    is_readonly_cfg = isinstance(
        calc_cfg, DictConfig | ListConfig
    ) and OmegaConf.is_readonly(calc_cfg)
    cfg_id = id(calc_cfg)
    ref = _CALCULATOR_FAST_REF
    if (
        is_readonly_cfg
        and ref is not None
        and ref[0] == cfg_id
        and ref[1] is calc_cfg
    ):
        return ref[2]
    if isinstance(calc_cfg, DictConfig | ListConfig):
        key = OmegaConf.to_yaml(calc_cfg, resolve=True)
    else:
        key = OmegaConf.to_yaml(OmegaConf.create(calc_cfg), resolve=True)
    if is_readonly_cfg:
        _CALCULATOR_FAST_REF = (cfg_id, calc_cfg, key)
    return key


def get_calculator(config: Config) -> Calculator:
    """Return this process's cached calculator for ``config.calculator``."""
    _maybe_pin_threads(config)
    key = _calculator_cache_key(config.calculator)
    calc = _CALCULATOR_CACHE.get(key)
    if calc is None:
        calc = hydra_parse(config.calculator, Calculator)  # type: ignore[arg-type]
        _CALCULATOR_CACHE[key] = calc
    return calc


def get_neb_calculators(config: Config, nimages: int) -> list[Calculator]:
    """Return a cached per-process list of ``nimages`` NEB calculators."""
    from . import _helper

    n = max(1, int(nimages))
    base = _helper.get_calculator(config)
    key = (_calculator_cache_key(config.calculator), n)
    pool = _NEB_CALCULATOR_POOL.get(key)
    if pool is not None and len(pool) == n:
        return pool
    calcs: list[Calculator] = [base]
    for _ in range(1, n):
        try:
            calcs.append(deepcopy(base))
        except Exception:
            calcs.append(
                hydra_parse(config.calculator, Calculator)  # type: ignore[arg-type]
            )
    _NEB_CALCULATOR_POOL[key] = calcs
    return calcs


def _extract_cached_energy_and_fmax(
    atoms: Atoms,
    calc: Calculator,
) -> tuple[float, float]:
    """Return ``(energy, max_constrained_force)`` reusing cached SPC results."""
    has_cached = (
        atoms.calc is not None
        and "energy" in getattr(atoms.calc, "results", {})
        and "forces" in getattr(atoms.calc, "results", {})
    )
    if not has_cached:
        atoms.calc = calc
        atoms.calc.reset()
    energy = float(atoms.get_potential_energy())
    forces: np.ndarray = atoms.get_forces(apply_constraint=True)
    fmax = float(np.linalg.norm(forces, axis=1).max()) if len(forces) else 0.0
    return energy, fmax
