"""Geometry optimization, vibrational analysis, and L0 soft-mode extraction."""

from __future__ import annotations

from collections.abc import Sequence
import dataclasses as dc
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator
from ase.constraints import FixAtoms
from ase.io.extxyz import write_xyz as write_extxyz
from graphatoms.system import Cluster, Gas, SysGraph, System
from graphatoms.utils.bytestool import atomic_write

from rxnetgen.config import Config
from rxnetgen.network._attempt import compute_vib_indices, extract_soft_modes
from rxnetgen.runner.common._substrate import (
    apply_substrate_policy_to_atoms,
    is_fully_fixed_clean_substrate,
    resolve_substrate_policy,
)
from rxnetgen.utils import asetools

from ._calc_cache import _extract_cached_energy_and_fmax
from ._errors import CheckVibrationFailed, HelperException, OptimizationFailed

__all__ = [
    "OptimizationComputeDetail",
    "__helper_vibration",
    "helper_optimization",
    "helper_optimization_detailed",
]


def _resolve_vib_fqmin(
    config: Config,
    *,
    check_ts: bool,
    check_minima: bool,
) -> float:
    """Resolve minimum frequency threshold for minima or TS validation."""
    if check_ts and check_minima:
        raise ValueError("check_ts and check_minima cannot be both True")
    if check_ts:
        return float(config.event.min_frequency_for_ts)
    if check_minima:
        return float(config.event.min_frequency)
    return 1.0


def __helper_vibration(
    config: Config,
    result: Cluster | Gas | System | SysGraph,
    *,
    check_ts: bool = False,
    check_minima: bool = True,
    result_label: Any | None = None,
    result_atoms: Atoms | None = None,
    start: float | None = None,
    deep_copy: bool = True,
    vib_indices: np.ndarray | None = None,
    **kwargs: Any,
) -> tuple[Cluster | Gas | System | SysGraph, np.ndarray]:
    """Run finite-difference vibrational analysis and check TS/minima rules."""
    from rxnetgen.runner.common import _helper

    if start is None:
        start = perf_counter()
    if result_label is None:
        result_label = result.get_key_for_metadata()
    calc: Calculator = _helper.get_calculator(config)
    if result_atoms is None:
        work_atoms = result.to_ase(exclude_bond_attributes=True).copy()
        energy, fmax = _extract_cached_energy_and_fmax(work_atoms, calc)
    else:
        energy, fmax = _extract_cached_energy_and_fmax(result_atoms, calc)
        work_atoms = result_atoms.copy()

    fqmin = _resolve_vib_fqmin(
        config, check_ts=check_ts, check_minima=check_minima
    )
    if (not check_ts) and is_fully_fixed_clean_substrate(
        work_atoms, policy=resolve_substrate_policy(config)
    ):
        # 0-DOF rigid clean substrate: F = E_elec with empty vibrational modes.
        empty_freq = np.empty(0, dtype=float)
        empty_modes = np.empty((0, len(work_atoms), 3), dtype=float)
        result = result.update_energetics(
            energy=energy,
            fmax=0.0,
            frequencies=empty_freq,
            deep=deep_copy,
        )
        return result, empty_modes

    try:
        freq, modes = asetools.call_vib(
            work_atoms,
            calc,
            ignore_fqmin=fqmin,
            indices=vib_indices,
        )
    except Exception as exc:
        raise RuntimeError(
            f"Failed to run vibration calculation: {exc}"
        ) from exc

    result = result.update_energetics(
        energy=energy,
        fmax=fmax,
        frequencies=freq,
        deep=deep_copy,
    )
    if check_ts:
        if not result.check_ts(fmax=float(config.event.max_force), fqmin=fqmin):
            k = result.get_key_for_metadata()
            raise CheckVibrationFailed(
                frequencies=freq[:2],
                label=f"Init={result_label}, TS={k}",
                fqmin=fqmin,
            )
    elif check_minima and not result.check_minima(
        fmax=config.event.max_force, fqmin=fqmin
    ):
        k = result.get_key_for_metadata()
        raise CheckVibrationFailed(
            frequencies=freq[:1],
            label=f"Init={result_label}, Minima={k}",
            fqmin=fqmin,
        )

    return result, modes


@dc.dataclass
class OptimizationComputeDetail:
    """Detailed outcome of :func:`helper_optimization_detailed`."""

    graph_or_msg: SysGraph | str
    graph_label: Any
    trajectory: list[Atoms]
    cost_time: float
    soft_modes: np.ndarray | None = None


def _resolve_system_relax_radius(
    config: Config,
    graph: System,
    active_atoms: Sequence[int] | np.ndarray | None,
) -> float:
    """Determine optional local-shell relaxation radius for ``System``."""
    expl_cfg = getattr(config, "exploration", None)
    rec_cfg = getattr(config, "recycling", None)
    explicit_rad = float(
        getattr(expl_cfg, "system_relax_radius", -1.0)
        if expl_cfg is not None
        else -1.0
    )
    if explicit_rad > 0.0:
        return explicit_rad
    auto_thresh = int(
        getattr(rec_cfg, "auto_local_recycle_natoms", 500)
        if rec_cfg is not None
        else 500
    )
    if (
        active_atoms is not None
        and auto_thresh > 0
        and len(graph) > auto_thresh
    ):
        return max(float(getattr(rec_cfg, "active_radius", 6.0)), 6.0)
    return -1.0


def _select_local_relax_seeds(
    graph: System,
    active_atoms: Sequence[int] | np.ndarray | None,
) -> np.ndarray:
    """Pick active-center seed indices for local-shell relaxation."""
    if active_atoms is not None and len(active_atoms) > 0:
        seed_idx = np.asarray(active_atoms, dtype=int)
    elif graph.is_adsorbate is not None and bool(np.any(graph.is_adsorbate)):
        seed_idx = np.flatnonzero(graph.is_adsorbate)
    elif graph.is_outer is not None and bool(np.any(graph.is_outer)):
        seed_idx = np.flatnonzero(graph.is_outer)
    else:
        return np.empty(0, dtype=int)
    return seed_idx[(seed_idx >= 0) & (seed_idx < len(graph))]


def _prepare_opt_atoms_and_local_mask(
    config: Config,
    graph: Cluster | Gas | System | SysGraph,
    active_atoms: Sequence[int] | np.ndarray | None,
) -> tuple[Atoms, np.ndarray | None, np.ndarray | None]:
    """Build working ``Atoms`` and optional local-shell ``FixAtoms`` mask."""
    base_is_fix = (
        None
        if getattr(graph, "is_fix", None) is None
        else np.asarray(graph.is_fix, dtype=bool).copy()
    )
    opt_atoms = graph.to_ase(
        exclude_bond_attributes=True,
        exclude_energetics=True,
    ).copy()
    if not isinstance(graph, Gas):
        opt_atoms = apply_substrate_policy_to_atoms(
            config,
            opt_atoms,
            is_adsorbate=getattr(graph, "is_adsorbate", None),
        )
    if not isinstance(graph, System) or len(graph) <= 1:
        return opt_atoms, None, base_is_fix

    relax_rad = _resolve_system_relax_radius(config, graph, active_atoms)
    if relax_rad <= 0.0:
        return opt_atoms, None, base_is_fix

    seed_idx = _select_local_relax_seeds(graph, active_atoms)
    if seed_idx.size == 0:
        return opt_atoms, None, base_is_fix

    sp_idx = graph.get_spatial_index(cutoff=relax_rad)
    _, in_ball = sp_idx.query_ball(
        np.asarray(graph.positions, dtype=float)[seed_idx],
        relax_rad,
        return_distances=False,
    )
    if not (0 < in_ball.size < len(graph)):
        return opt_atoms, None, base_is_fix

    in_mask = np.zeros(len(graph), dtype=bool)
    in_mask[in_ball] = True
    in_mask[seed_idx] = True
    base_fix_arr = (
        np.zeros(len(graph), dtype=bool) if base_is_fix is None else base_is_fix
    )
    eff_fix = base_fix_arr | (~in_mask)
    if bool(np.all(eff_fix)):
        return opt_atoms, None, base_is_fix

    opt_atoms.set_constraint(FixAtoms(indices=np.flatnonzero(eff_fix).tolist()))
    return opt_atoms, np.flatnonzero(~eff_fix), base_is_fix


def _update_optimized_graph_geometry(
    config: Config,
    graph: Cluster | Gas | System | SysGraph,
    last_pos: np.ndarray,
    local_free_indices: np.ndarray | None,
    base_is_fix: np.ndarray | None,
    *,
    deep_copy: bool,
    graph_label: Any,
    traj: list[Atoms],
) -> SysGraph:
    """Update graph coordinates/bonds and restore original ``is_fix`` flags."""
    try:
        if local_free_indices is not None and isinstance(graph, System):
            result = graph.update_local_geometry(
                new_positions=last_pos,
                changed_indices=local_free_indices,
                parse_bonds=config.bonds,  # type: ignore[arg-type]
                deep=deep_copy,
            )
            if base_is_fix is None:
                if result.is_fix is not None:
                    result = result.model_copy(
                        update={"is_fix": None}, deep=False
                    )
            elif result.is_fix is None or not np.array_equal(
                result.is_fix, base_is_fix
            ):
                result = result.model_copy(
                    update={"is_fix": base_is_fix.copy()}, deep=False
                )
            return result
        return graph.update_geometry(
            new_positions=last_pos,
            parse_bonds=config.bonds,  # type: ignore[arg-type]
            deep=deep_copy,
        )
    except Exception:
        if bool(getattr(config, "debug", False)):
            out_dir = Path(getattr(config, "outputs", "."))
            out_dir.mkdir(parents=True, exist_ok=True)
            atomic_write(
                out_dir / f"debug-{graph_label}.xyz",
                writer=lambda p: write_extxyz(p, traj),
            )
        raise


def _run_post_opt_vibration(
    config: Config,
    orig_graph: Cluster | Gas | System | SysGraph,
    result: SysGraph,
    last_atoms: Atoms,
    *,
    graph_label: Any,
    start: float,
    deep_copy: bool,
) -> tuple[SysGraph, np.ndarray | None]:
    """Run minima vibrational analysis and extract L0 soft modes."""
    from rxnetgen.runner.common import _helper

    vib_indices = (
        None
        if isinstance(orig_graph, Gas)
        else compute_vib_indices(
            orig_graph,
            vib_mode=str(getattr(config.event, "vib_mode", "all")),
            vib_radius=float(getattr(config.event, "vib_radius", -1.0)),
        )
    )
    checked, modes = _helper.__helper_vibration(
        result_atoms=last_atoms,
        result_label=graph_label,
        deep_copy=deep_copy,
        check_minima=True,
        check_ts=False,
        config=config,
        result=result,
        start=start,
        vib_indices=vib_indices,
    )
    soft_modes: np.ndarray | None = None
    if (
        isinstance(checked, Cluster | System)
        and checked.frequencies is not None
    ):
        max_sm = int(getattr(config.exploration, "local_bank_soft_modes", 8))
        soft_modes = extract_soft_modes(
            checked,
            checked.frequencies,
            modes,
            max_modes=max_sm,
            fqmin=float(config.event.min_frequency),
        )
    return checked, soft_modes


def helper_optimization_detailed(
    config: Config,
    graph: Cluster | Gas | System | SysGraph,
    *,
    graph_label: Any | None = None,
    allow_hash_change: bool = True,
    allow_not_connected: bool = False,
    raise_when_fail: bool = False,
    run_vibration: bool = True,
    deep_copy: bool = True,
    record_trajectory: bool | None = None,
    active_atoms: Sequence[int] | np.ndarray | None = None,
    **kwargs: Any,
) -> OptimizationComputeDetail:
    """Optimize ``graph``, run optional vibration, and capture L0 soft modes."""
    from rxnetgen.runner.common import _helper

    start = perf_counter()
    if graph_label is None:
        graph_label = graph.get_key_for_metadata()
    calc: Calculator = _helper.get_calculator(config)
    keep_traj = (
        bool(record_trajectory)
        if record_trajectory is not None
        else bool(
            getattr(config, "debug", False)
            or getattr(config.exploration, "record_trajectories", False)
        )
    )

    def _err(exc: Exception, traj: list[Atoms]) -> OptimizationComputeDetail:
        if raise_when_fail:
            raise exc
        return OptimizationComputeDetail(
            graph_or_msg=str(exc),
            graph_label=graph_label,
            trajectory=traj,
            cost_time=perf_counter() - start,
        )

    opt_atoms, local_free_indices, base_is_fix = (
        _prepare_opt_atoms_and_local_mask(config, graph, active_atoms)
    )
    # 0-DOF clean rigid substrate: single-point energy directly (F = E_elec).
    if (not isinstance(graph, Gas)) and is_fully_fixed_clean_substrate(
        opt_atoms, policy=resolve_substrate_policy(config)
    ):
        try:
            energy_sp, _ = _extract_cached_energy_and_fmax(opt_atoms, calc)
        except Exception as exc:
            msg = f"Failed single-point on rigid substrate: {exc}"
            if raise_when_fail:
                raise HelperException(msg) from exc
            return OptimizationComputeDetail(
                graph_or_msg=msg,
                graph_label=graph_label,
                trajectory=[],
                cost_time=perf_counter() - start,
            )
        sp_res = graph.update_energetics(
            energy=energy_sp,
            fmax=0.0,
            frequencies=np.empty(0, dtype=float) if run_vibration else None,
            deep=deep_copy,
        )
        return OptimizationComputeDetail(
            graph_or_msg=sp_res,
            graph_label=graph_label,
            trajectory=[opt_atoms],
            cost_time=perf_counter() - start,
            soft_modes=None,
        )

    try:
        lst, converged = asetools.call_optimization(
            atoms=opt_atoms,
            calc=calc,
            method=str(config.optimizer.method).upper(),
            max_steps=int(config.optimizer.steps),
            fmax=float(config.optimizer.fmax),
            record_trajectory=keep_traj,
        )
    except Exception as exc:
        msg = f"Failed to run optimization: {exc}"
        if raise_when_fail:
            raise HelperException(msg) from exc
        return OptimizationComputeDetail(
            graph_or_msg=msg,
            graph_label=graph_label,
            trajectory=[],
            cost_time=perf_counter() - start,
        )

    last_pos: np.ndarray = lst[-1].get_positions()
    if np.any(np.isinf(last_pos)) or np.any(np.isnan(last_pos)):
        return _err(
            ValueError("Optimization failed, positions contain inf/nan."), lst
        )
    if not converged:
        return _err(
            OptimizationFailed(
                type="minima",
                max_steps=max(int(config.optimizer.steps), len(lst)),
                label=graph_label,
            ),
            lst,
        )

    result = _update_optimized_graph_geometry(
        config,
        graph,
        last_pos,
        local_free_indices,
        base_is_fix,
        deep_copy=deep_copy,
        graph_label=graph_label,
        traj=lst,
    )
    if (not allow_not_connected) and (not result.is_connected):
        return _err(
            HelperException(
                msg="graph is not connected after optimization",
                label=graph_label,
            ),
            lst,
        )
    if not allow_hash_change and graph.hash != result.hash:
        return _err(
            HelperException(
                msg="hash changed after optimization",
                label=graph_label,
            ),
            lst,
        )
    if not run_vibration:
        forces: np.ndarray = lst[-1].get_forces(apply_constraint=True)
        result = result.update_energetics(
            energy=lst[-1].get_potential_energy(),
            fmax=np.linalg.norm(forces, axis=1).max(),
            frequencies=None,
            deep=deep_copy,
        )
        return OptimizationComputeDetail(
            graph_or_msg=result,
            graph_label=graph_label,
            trajectory=lst,
            cost_time=perf_counter() - start,
        )

    try:
        checked, soft_modes = _run_post_opt_vibration(
            config,
            graph,
            result,
            lst[-1],
            graph_label=graph_label,
            start=start,
            deep_copy=deep_copy,
        )
        return OptimizationComputeDetail(
            graph_or_msg=checked,
            graph_label=graph_label,
            trajectory=lst,
            cost_time=perf_counter() - start,
            soft_modes=soft_modes,
        )
    except Exception as exc:
        return _err(exc, lst)


def helper_optimization(
    config: Config,
    graph: Cluster | Gas | System | SysGraph,
    *,
    graph_label: Any | None = None,
    allow_hash_change: bool = True,
    allow_not_connected: bool = False,
    raise_when_fail: bool = False,
    run_vibration: bool = True,
    deep_copy: bool = True,
    record_trajectory: bool | None = None,
    **kwargs: Any,
) -> tuple[SysGraph | str, tuple[str | None, list[Atoms]], float]:
    """Optimize the input graph, analyze its vibrations and check it."""
    detail = helper_optimization_detailed(
        config=config,
        graph=graph,
        graph_label=graph_label,
        allow_hash_change=allow_hash_change,
        allow_not_connected=allow_not_connected,
        raise_when_fail=raise_when_fail,
        run_vibration=run_vibration,
        deep_copy=deep_copy,
        record_trajectory=record_trajectory,
        **kwargs,
    )
    return (
        detail.graph_or_msg,
        (detail.graph_label, detail.trajectory),
        detail.cost_time,
    )
