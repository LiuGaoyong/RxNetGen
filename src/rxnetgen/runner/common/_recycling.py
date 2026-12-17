"""Steric clash filtering, on-demand local saddle recycling, and product checks.

Addresses local-cluster truncation bias and reconstruction drift in OTF-KMC:

* :func:`filter_steric_clashes`: removes candidate match rows whose Kabsch
  displacement creates unphysical short contacts with surrounding atoms.
* :func:`build_local_recycle_domain`: supports both Method A (full ``System``
  with ``FixAtoms`` outside ``active_radius``, default when
  ``cluster_cutoff_radius <= 0`` or ``inf``) and Method B (cutting a larger
  local super-cluster of radius ``cluster_cutoff_radius``).
* :func:`recycle_event_on_system`: maps the cataloged ``(R, T, P)`` into the
  current system's local environment, runs a short saddle re-convergence, and
  corrects the rate via the thermodynamic-cycle electronic shift (or optional
  full local vibration recomputation).
* :func:`verify_applied_product`: verifies that a post-apply geometry still
  matches the expected product subgraph to catch unintended basin jumps.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
import dataclasses as dc
import math
from typing import Any, Literal

import numpy as np
from ase import Atoms
from ase.constraints import FixAtoms
from ase.data import covalent_radii as COV_RADII
from ase.geometry import find_mic
from ase.thermochemistry import HarmonicThermo
from ase.units import _e, _hplanck, invcm, kB
from graphatoms.geometry.rotation import kabsch
from graphatoms.system import SysGraph, System

from rxnetgen.config import Config, RecyclingConfig, SaddleConfig
from rxnetgen.network._superbasin import ChannelRate
from rxnetgen.reaction import (
    Adsorption,
    ApplyPayload,
    Desorption,
    EventBase,
    EventInfo,
    moved_reactant_atoms,
)
from rxnetgen.runner.common._helper import (
    _extract_cached_energy_and_fmax,
    _match_pattern,
    get_calculator,
    resolve_worker_config,
)
from rxnetgen.utils import asetools
from rxnetgen.utils.saddle_search import call_saddle_search

__all__ = [
    "RecycleCache",
    "RecycleDomain",
    "RecycleResult",
    "best_match_rmsd",
    "build_local_recycle_domain",
    "compute_recycle_event",
    "filter_steric_clashes",
    "recycle_event_on_system",
    "select_recycle_candidates",
    "verify_applied_product",
]

_H_EV_S = _hplanck / _e


@dc.dataclass
class RecycleDomain:
    """Local calculation domain constructed around a matched reaction site."""

    atoms: Atoms
    sys_to_work: dict[int, int]
    free_mask: np.ndarray
    reused_sys_energy: float | None
    method: Literal["A", "B"]


@dc.dataclass(frozen=True)
class RecycleResult:
    """Outcome of recycling one cataloged event onto the current ``System``."""

    rxn_key: str
    is_forward: bool
    success: bool
    rate_corrected: float | None
    ea_local_pes: float | None = None
    ea_stored_pes: float | None = None
    method: Literal["A", "B", "none"] = "none"
    n_force_calls: int = 0
    message: str = ""


class RecycleCache:
    """Bounded LRU cache for recycled rates keyed by ``(sys_key, rxn, fwd)``."""

    def __init__(self, max_entries: int = 2048) -> None:
        self._max = max(16, int(max_entries))
        self._store: OrderedDict[tuple[str, str, bool], RecycleResult] = (
            OrderedDict()
        )

    def get(
        self,
        system_key: str,
        rxn_key: str,
        is_forward: bool,
    ) -> RecycleResult | None:
        key = (system_key, rxn_key, bool(is_forward))
        val = self._store.get(key)
        if val is not None:
            self._store.move_to_end(key)
        return val

    def put(
        self,
        system_key: str,
        rxn_key: str,
        is_forward: bool,
        result: RecycleResult,
    ) -> None:
        key = (system_key, rxn_key, bool(is_forward))
        self._store[key] = result
        self._store.move_to_end(key)
        while len(self._store) > self._max:
            self._store.popitem(last=False)

    def __len__(self) -> int:
        return len(self._store)


def _match_row_to_sys_indices(
    match_row: np.ndarray,
    n_r: int,
) -> np.ndarray:
    """Return ``sys_idx[r_idx]`` for one 1D match row."""
    matched = np.asarray(match_row, dtype=int).reshape(-1)
    sel = (matched >= 0) & (matched < n_r)
    if np.count_nonzero(sel) != n_r or len(np.unique(matched[sel])) != n_r:
        raise ValueError(
            "Each reactant atom must be matched to exactly one system atom."
        )
    idx = np.empty(n_r, dtype=int)
    idx[matched[sel]] = np.flatnonzero(sel)
    return idx


def best_match_rmsd(
    system: System | Atoms,
    payload: ApplyPayload | EventBase,
    match_mode: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Return ``(best_row, min_rmsd)`` over ``match_mode`` via Kabsch fit."""
    arr = np.asarray(match_mode, dtype=int)
    pos_sys_all = (
        np.asarray(system.positions, dtype=float)
        if isinstance(system, System)
        else np.asarray(system.get_positions(), dtype=float)
    )
    pos_r = np.asarray(payload.R.positions, dtype=float)
    n_r = len(payload.R)
    rows = arr.reshape(1, -1) if arr.ndim == 1 else arr
    best_row = rows[0]
    best_val = float("inf")
    for row in rows:
        sys_idx = _match_row_to_sys_indices(row, n_r)
        _, _, rmsd = kabsch(A=pos_r, B=pos_sys_all[sys_idx])
        if float(rmsd) < best_val:
            best_val = float(rmsd)
            best_row = row
    return best_row, best_val


def _has_steric_clash(
    base_atoms: Atoms,
    cand_atoms: Atoms,
    changed_indices: np.ndarray,
    *,
    scale: float = 0.6,
) -> bool:
    """Return True if any atom in ``changed_indices`` clashes with another."""
    n_tot = len(cand_atoms)
    if n_tot <= 1 or changed_indices.size == 0:
        return False
    pos = np.asarray(cand_atoms.get_positions(), dtype=float)
    nums = np.asarray(cand_atoms.get_atomic_numbers(), dtype=int)
    radii = np.asarray(COV_RADII[nums], dtype=float)
    pbc = np.asarray(cand_atoms.get_pbc(), dtype=bool)
    use_pbc = bool(np.any(pbc))
    cell = cand_atoms.get_cell()

    all_idx = np.arange(n_tot, dtype=int)
    for i in changed_indices:
        others = all_idx[all_idx != int(i)]
        if others.size == 0:
            continue
        delta = pos[others] - pos[int(i)]
        if use_pbc:
            delta, dists = find_mic(delta, cell, pbc=pbc)  # type: ignore[arg-type]
        else:
            dists = np.linalg.norm(delta, axis=1)
        min_allowed = float(scale) * (radii[int(i)] + radii[others])
        if bool(np.any(dists < min_allowed)):
            return True
    return False


def filter_steric_clashes(
    system: System,
    payload: ApplyPayload | EventBase,
    match_mode: np.ndarray,
    *,
    scale: float = 0.6,
) -> np.ndarray | None:
    """Filter out match rows whose applied geometry creates steric clashes."""
    arr = np.asarray(match_mode, dtype=int)
    was_1d = arr.ndim == 1
    rows = arr.reshape(1, -1) if was_1d else arr
    base_atoms = system.to_ase(
        exclude_energetics=True,
        exclude_bond_attibutes=True,
    )
    n_base = len(base_atoms)
    valid_rows: list[np.ndarray] = []

    for row in rows:
        try:
            cand, _ = payload.apply_once(base_atoms.copy(), row)
        except Exception:
            continue
        n_cand = len(cand)
        changed: list[int] = []
        if n_cand >= n_base:
            disp = np.linalg.norm(
                cand.positions[:n_base] - base_atoms.positions, axis=1
            )
            changed.extend(np.flatnonzero(disp > 1e-3).tolist())
            if n_cand > n_base:
                changed.extend(range(n_base, n_cand))
        else:
            # Desorption: compare surviving atoms against their original pos.
            n_r = len(payload.R)
            n_p = len(payload.P)
            del_mask = (row >= n_p) & (row < n_r)
            keep_pos = base_atoms.positions[~del_mask]
            if len(keep_pos) == n_cand:
                disp = np.linalg.norm(cand.positions - keep_pos, axis=1)
                changed.extend(np.flatnonzero(disp > 1e-3).tolist())
        changed_arr = np.asarray(sorted(set(changed)), dtype=int)
        if not _has_steric_clash(base_atoms, cand, changed_arr, scale=scale):
            valid_rows.append(row)

    if not valid_rows:
        return None
    if was_1d:
        return valid_rows[0]
    return np.asarray(valid_rows, dtype=int)


def _min_distances_to_core(
    atoms: Atoms,
    core_indices: np.ndarray,
) -> np.ndarray:
    """Return minimum-image distance from every atom to ``core_indices``."""
    pos = np.asarray(atoms.get_positions(), dtype=float)
    n = len(pos)
    if core_indices.size == 0:
        return np.zeros(n, dtype=float)
    pbc = np.asarray(atoms.get_pbc(), dtype=bool)
    use_pbc = bool(np.any(pbc))
    cell = atoms.get_cell()
    min_d = np.full(n, np.inf, dtype=float)
    for c_idx in core_indices:
        delta = pos - pos[int(c_idx)]
        if use_pbc:
            _, d = find_mic(delta, cell, pbc=pbc)  # type: ignore[arg-type]
        else:
            d = np.linalg.norm(delta, axis=1)
        min_d = np.minimum(min_d, d)
    return min_d


def build_local_recycle_domain(
    system: System,
    core_sys_indices: np.ndarray,
    matched_sys_indices: np.ndarray,
    *,
    active_radius: float = 6.0,
    cluster_cutoff_radius: float = -1.0,
) -> RecycleDomain:
    """Build either a Method A (full system + FixAtoms) or Method B domain.

    * Method A (``cluster_cutoff_radius <= 0`` or ``inf``): keep all atoms of
      ``system``, freeze atoms farther than ``active_radius`` from
      ``core_sys_indices`` with ``FixAtoms``, and reuse ``system.energy`` when
      available (zero extra initial-state energy calls).
    * Method B (``0 < cluster_cutoff_radius < inf``): carve a non-periodic
      local super-cluster of radius ``max(cluster_cutoff_radius,
      active_radius)`` around ``core_sys_indices``, freeze atoms outside
      ``active_radius``, and evaluate its own baseline energy.
    """
    sys_atoms = system.to_ase(
        exclude_bond_attibutes=True,
        exclude_energetics=True,
    ).copy()
    sys_atoms.constraints = []
    n_sys = len(sys_atoms)
    # Preserve order so core_arr[0] stays the caller's reaction-center anchor.
    core_arr = np.asarray(
        list(dict.fromkeys(int(i) for i in core_sys_indices)), dtype=int
    )
    matched_arr = np.asarray(
        sorted(set(int(i) for i in matched_sys_indices)), dtype=int
    )
    min_d = _min_distances_to_core(sys_atoms, core_arr)

    orig_fixed = np.zeros(n_sys, dtype=bool)
    if system.idx_fix is not None and len(system.idx_fix) > 0:
        orig_fixed[np.asarray(system.idx_fix, dtype=int)] = True

    cut = float(cluster_cutoff_radius)
    use_method_b = math.isfinite(cut) and cut > 0.0

    if not use_method_b:
        free_mask = (min_d <= float(active_radius)) & (~orig_fixed)
        if core_arr.size > 0:
            free_mask[core_arr] = ~orig_fixed[core_arr]
        fixed_idx = np.flatnonzero(~free_mask)
        if fixed_idx.size > 0:
            sys_atoms.set_constraint(FixAtoms(indices=fixed_idx.tolist()))
        return RecycleDomain(
            atoms=sys_atoms,
            sys_to_work={i: i for i in range(n_sys)},
            free_mask=free_mask,
            reused_sys_energy=(
                float(system.energy) if system.energy is not None else None
            ),
            method="A",
        )

    eff_cut = max(cut, float(active_radius))
    keep_mask = min_d <= eff_cut
    if core_arr.size > 0:
        keep_mask[core_arr] = True
    if matched_arr.size > 0:
        keep_mask[matched_arr] = True
    sel_idx = np.flatnonzero(keep_mask)

    pos_all = np.asarray(sys_atoms.get_positions(), dtype=float)
    pbc = np.asarray(sys_atoms.get_pbc(), dtype=bool)
    if bool(np.any(pbc)) and core_arr.size > 0:
        anchor = pos_all[int(core_arr[0])]
        rel = pos_all[sel_idx] - anchor
        rel_mic, _ = find_mic(rel, sys_atoms.get_cell(), pbc=pbc)  # type: ignore[arg-type]
        sub_pos = anchor + rel_mic
    else:
        sub_pos = pos_all[sel_idx].copy()

    work_atoms = Atoms(
        numbers=sys_atoms.numbers[sel_idx].copy(),
        positions=sub_pos,
        pbc=False,
    )
    free_local = (min_d[sel_idx] <= float(active_radius)) & (
        ~orig_fixed[sel_idx]
    )
    sys_to_work = {int(s_i): int(w_i) for w_i, s_i in enumerate(sel_idx)}
    for s_c in core_arr:
        if not orig_fixed[int(s_c)]:
            free_local[sys_to_work[int(s_c)]] = True
    fixed_local = np.flatnonzero(~free_local)
    if fixed_local.size > 0:
        work_atoms.set_constraint(FixAtoms(indices=fixed_local.tolist()))

    return RecycleDomain(
        atoms=work_atoms,
        sys_to_work=sys_to_work,
        free_mask=free_local,
        reused_sys_energy=None,
        method="B",
    )


def _local_harmonic_barrier(
    r_atoms: Atoms,
    ts_atoms: Atoms,
    calc: Any,
    free_indices: np.ndarray,
    *,
    temperature: float,
    fqmin: float,
) -> float:
    """Compute local harmonic free-energy barrier over ``free_indices``."""
    e_r, _ = _extract_cached_energy_and_fmax(r_atoms, calc)
    e_ts, _ = _extract_cached_energy_and_fmax(ts_atoms, calc)
    f_r, _ = asetools.call_vib(
        r_atoms, calc, ignore_fqmin=fqmin, indices=free_indices
    )
    f_ts, _ = asetools.call_vib(
        ts_atoms, calc, ignore_fqmin=fqmin, indices=free_indices
    )
    evib_r = f_r[f_r >= float(fqmin)] * invcm
    evib_ts = f_ts[f_ts >= float(fqmin)] * invcm
    th_r = HarmonicThermo(
        vib_energies=evib_r,  # type: ignore[arg-type]
        potentialenergy=e_r,
        ignore_imag_modes=True,
    )
    th_ts = HarmonicThermo(
        vib_energies=evib_ts,  # type: ignore[arg-type]
        potentialenergy=e_ts,
        ignore_imag_modes=True,
    )
    return float(
        th_ts.get_helmholtz_energy(temperature=temperature, verbose=False)
        - th_r.get_helmholtz_energy(temperature=temperature, verbose=False)
    )


def recycle_event_on_system(
    config: Config,
    system: System,
    event: EventBase,
    match_row: np.ndarray,
    stored_info: EventInfo,
    *,
    is_forward: bool = True,
) -> RecycleResult:
    """Re-converge a matched event locally on ``system`` and adjust its rate."""
    eff_event = event if is_forward else event.reversed
    eff_info = stored_info if is_forward else stored_info.reversed
    rxn_key = stored_info.key_rxn
    rec_cfg: RecyclingConfig = getattr(config, "recycling", None) or (
        RecyclingConfig()
    )
    saddle_cfg: SaddleConfig = getattr(config, "saddle", None) or SaddleConfig()
    temperature = float(config.event.temperature)
    kbt = float(kB) * temperature

    if isinstance(eff_event, Adsorption):
        return RecycleResult(
            rxn_key=rxn_key,
            is_forward=is_forward,
            success=True,
            rate_corrected=None,
            method="none",
            message="Barrierless adsorption does not require saddle recycling.",
        )

    calc = get_calculator(config)
    n_r = len(eff_event.R)
    matched_sys_idx = _match_row_to_sys_indices(match_row, n_r)
    moved_r = moved_reactant_atoms(
        r=eff_event.R, p=eff_event.P, t=eff_event.T, g=eff_event.G
    )
    # Pick the primary moving atom (largest R->T or R->P displacement) as the
    # reaction-center anchor so MIC unwrapping never splits the site at L/2.
    r_anchor = int(min(moved_r)) if moved_r else 0
    if r_anchor >= n_r:
        r_anchor = 0
    if eff_event.T is not None and len(eff_event.T) >= n_r:
        d_tr0 = np.asarray(
            eff_event.T.positions[:n_r], dtype=float
        ) - np.asarray(eff_event.R.positions[:n_r], dtype=float)
        if bool(eff_event.R.is_periodic):
            d_tr0, _ = find_mic(
                d_tr0,
                eff_event.R.ase_cell,
                pbc=eff_event.R.ase_pbc,  # type: ignore[arg-type]
            )
        r_anchor = int(np.argmax(np.linalg.norm(d_tr0, axis=1)))
    ordered_moved = [r_anchor] + [
        r_i for r_i in sorted(moved_r) if r_i < n_r and r_i != r_anchor
    ]
    core_sys = np.asarray(
        [int(matched_sys_idx[r_i]) for r_i in ordered_moved],
        dtype=int,
    )

    domain = build_local_recycle_domain(
        system,
        core_sys_indices=core_sys,
        matched_sys_indices=matched_sys_idx,
        active_radius=float(rec_cfg.active_radius),
        cluster_cutoff_radius=float(rec_cfg.cluster_cutoff_radius),
    )
    work_matched = np.asarray(
        [domain.sys_to_work[int(s_i)] for s_i in matched_sys_idx], dtype=int
    )
    total_calls = 0

    if domain.reused_sys_energy is not None:
        e_r_local = float(domain.reused_sys_energy)
    else:
        with asetools._count_calculator_calls(calc) as c_r:
            e_r_local, fmax_r = _extract_cached_energy_and_fmax(
                domain.atoms.copy(), calc
            )
        total_calls += c_r[0]
        if fmax_r > float(config.event.max_force):
            # Carved Method B super-clusters (or unrelaxed Method A inputs)
            # must relax their active atoms on the same Hamiltonian so that
            # E(TS_local) - E(R_local) is a self-consistent local barrier.
            r_work = domain.atoms.copy()
            with asetools._count_calculator_calls(calc) as c_ropt:
                r_lst, r_conv = asetools.call_optimization(
                    atoms=r_work,
                    calc=calc,
                    method=str(config.optimizer.method).upper(),
                    max_steps=int(rec_cfg.max_steps),
                    fmax=float(config.event.max_force),
                    record_trajectory=False,
                )
            total_calls += c_ropt[0]
            if not r_conv:
                return RecycleResult(
                    rxn_key=rxn_key,
                    is_forward=is_forward,
                    success=False,
                    rate_corrected=0.0,
                    method=domain.method,
                    n_force_calls=total_calls,
                    message=(
                        f"Local reactant relaxation ({domain.method}) "
                        "failed to converge."
                    ),
                )
            e_r_local = float(r_lst[-1].get_potential_energy())
            domain.atoms.set_positions(r_lst[-1].get_positions())

    # Case 1: Barrierless desorption (relax host after removing gas atoms)
    if isinstance(eff_event, Desorption):
        assert eff_event.G is not None and eff_event.G.energy is not None
        n_p = len(eff_event.P)
        gas_work_idx = set(int(work_matched[r_i]) for r_i in range(n_p, n_r))
        keep_mask = np.asarray(
            [i not in gas_work_idx for i in range(len(domain.atoms))],
            dtype=bool,
        )
        p_atoms = domain.atoms[keep_mask].copy()
        p_free = domain.free_mask[keep_mask]
        p_fixed = np.flatnonzero(~p_free)
        p_atoms.constraints = (
            [FixAtoms(indices=p_fixed.tolist())] if p_fixed.size > 0 else []
        )
        with asetools._count_calculator_calls(calc) as c_p:
            p_lst, p_conv = asetools.call_optimization(
                atoms=p_atoms,
                calc=calc,
                method=str(config.optimizer.method).upper(),
                max_steps=int(rec_cfg.max_steps),
                fmax=float(config.event.max_force),
                record_trajectory=False,
            )
        total_calls += c_p[0]
        if not p_conv:
            return RecycleResult(
                rxn_key=rxn_key,
                is_forward=is_forward,
                success=False,
                rate_corrected=0.0,
                method=domain.method,
                n_force_calls=total_calls,
                message="Local desorption host relaxation failed to converge.",
            )
        e_p_local = float(p_lst[-1].get_potential_energy())
        ea_local_pes = e_p_local + float(eff_event.G.energy) - e_r_local
        assert eff_event.P.energy is not None and eff_event.R.energy is not None
        ea_stored_pes = (
            float(eff_event.P.energy)
            + float(eff_event.G.energy)
            - float(eff_event.R.energy)
        )
        shift = ea_local_pes - ea_stored_pes
        rate_corr = float(eff_info.rate_forword) * float(
            np.exp(np.clip(-shift / kbt, -np.inf, 80.0))
        )
        return RecycleResult(
            rxn_key=rxn_key,
            is_forward=is_forward,
            success=True,
            rate_corrected=rate_corr,
            ea_local_pes=ea_local_pes,
            ea_stored_pes=ea_stored_pes,
            method=domain.method,
            n_force_calls=total_calls,
            message=(
                f"Recycled desorption ({domain.method}): "
                f"dE_pes={ea_local_pes:.3f} vs stored {ea_stored_pes:.3f} eV."
            ),
        )

    # Case 2: Saddle-point reaction (PBC-safe Kabsch map of T - R & re-converge)
    assert eff_event.T is not None
    pos_r_ev = np.asarray(eff_event.R.positions, dtype=float)
    pos_t_ev = np.asarray(eff_event.T.positions, dtype=float)
    pos_p_ev = np.asarray(eff_event.P.positions, dtype=float)
    pos_work_matched = np.asarray(
        domain.atoms.positions[work_matched], dtype=float
    )

    rel_a = pos_r_ev - pos_r_ev[r_anchor]
    disp_tr = pos_t_ev - pos_r_ev
    disp_pr = pos_p_ev - pos_r_ev
    if bool(eff_event.R.is_periodic):
        r_cell = eff_event.R.ase_cell
        r_pbc = eff_event.R.ase_pbc
        rel_a, _ = find_mic(rel_a, r_cell, pbc=r_pbc)  # type: ignore[arg-type]
        disp_tr, _ = find_mic(disp_tr, r_cell, pbc=r_pbc)  # type: ignore[arg-type]
        disp_pr, _ = find_mic(disp_pr, r_cell, pbc=r_pbc)  # type: ignore[arg-type]

    rel_b = pos_work_matched - pos_work_matched[r_anchor]
    dom_pbc = np.asarray(domain.atoms.get_pbc(), dtype=bool)
    if bool(np.any(dom_pbc)):
        rel_b, _ = find_mic(rel_b, domain.atoms.get_cell(), pbc=dom_pbc)  # type: ignore[arg-type]

    rot, _, _ = kabsch(A=rel_a, B=rel_b)
    rot_inv = rot.inv()

    ts_guess = domain.atoms.copy()
    delta_ts = np.zeros_like(ts_guess.positions)
    delta_ts[work_matched] = rot_inv.apply(disp_tr)
    # Keep fixed-atom coordinates identical to R_local so E(TS) - E(R) is
    # strictly on the same fixed-boundary PES.
    delta_ts[~domain.free_mask] = 0.0
    ts_guess.positions += delta_ts

    init_mode = np.zeros((len(ts_guess), 3), dtype=float)
    mode_mapped = rot_inv.apply(disp_pr)
    init_mode[work_matched] = mode_mapped
    init_mode[~domain.free_mask] = 0.0
    m_norm = float(np.linalg.norm(init_mode))
    if m_norm > 1e-12:
        init_mode /= m_norm
    else:
        init_mode = None

    # Use Lanczos when ase_dimer is requested with apply_displacement=False so
    # short saddle re-convergence starts directly at ts_guess without kicking.
    eff_saddle_cfg = saddle_cfg
    if str(getattr(saddle_cfg, "method", "ase_dimer")).lower() == "ase_dimer":
        eff_saddle_cfg = SaddleConfig(
            method="lanczos",
            lanczos_max_iter=int(getattr(saddle_cfg, "lanczos_max_iter", 15)),
            lanczos_tol=float(getattr(saddle_cfg, "lanczos_tol", 1e-2)),
            lanczos_fd_step=float(getattr(saddle_cfg, "lanczos_fd_step", 1e-2)),
            lanczos_translator=str(
                getattr(saddle_cfg, "lanczos_translator", "lbfgs")
            ),
            lanczos_max_step=float(
                getattr(saddle_cfg, "lanczos_max_step", 0.2)
            ),
            min_ts_curvature=float(
                getattr(saddle_cfg, "min_ts_curvature", 0.01)
            ),
        )

    try:
        saddle_res = call_saddle_search(
            atoms=ts_guess,
            calc=calc,
            saddle_cfg=eff_saddle_cfg,
            parse_mask_from_atoms=False,
            mask=domain.free_mask,
            max_steps=int(rec_cfg.max_steps),
            fmax=float(config.event.max_force),
            record_trajectory=False,
            init_mode=init_mode,
            apply_displacement=False,
        )
    except Exception as exc:
        return RecycleResult(
            rxn_key=rxn_key,
            is_forward=is_forward,
            success=False,
            rate_corrected=0.0,
            method=domain.method,
            n_force_calls=total_calls,
            message=f"Local saddle recycling errored: {exc}",
        )
    total_calls += int(saddle_res.n_force_calls)

    min_curv = abs(float(getattr(saddle_cfg, "min_ts_curvature", 0.01)))
    if (
        not saddle_res.converged
        or not np.isfinite(saddle_res.curvature)
        or float(saddle_res.curvature) >= -min_curv
    ):
        return RecycleResult(
            rxn_key=rxn_key,
            is_forward=is_forward,
            success=False,
            rate_corrected=0.0,
            method=domain.method,
            n_force_calls=total_calls,
            message=(
                "Local saddle recycling failed to converge "
                f"(conv={saddle_res.converged}, "
                f"curv={saddle_res.curvature:.4f})."
            ),
        )

    # Optional +/- downhill connectivity verification
    if bool(rec_cfg.verify_connectivity) and saddle_res.eigenmode is not None:
        kick = np.asarray(saddle_res.eigenmode, dtype=float).copy()
        kick[~domain.free_mask] = 0.0
        kn = float(np.linalg.norm(kick))
        if kn > 1e-12:
            kick_len = max(float(config.exploration.downhill_kick_step), 0.25)
            kick = (kick / kn) * kick_len
            probe_fmax = min(0.5 * float(config.event.max_force), 0.025)
            reached_r = False
            reached_other = False
            for sign in (1.0, -1.0):
                probe = saddle_res.final_atoms.copy()
                probe.positions += sign * kick
                # Use FIRE (damped MD) for saddle downhill quenches so negative
                # curvature near the crest cannot trap LBFGS in a limit cycle.
                with asetools._count_calculator_calls(calc) as c_d:
                    d_lst, d_conv = asetools.call_optimization(
                        atoms=probe,
                        calc=calc,
                        method="FIRE",
                        max_steps=max(int(rec_cfg.max_steps), 150),
                        fmax=probe_fmax,
                        record_trajectory=False,
                    )
                total_calls += c_d[0]
                if not d_conv:
                    continue
                delta_r = (
                    d_lst[-1].positions[domain.free_mask]
                    - domain.atoms.positions[domain.free_mask]
                )
                if bool(np.any(dom_pbc)):
                    _, d_norms = find_mic(
                        delta_r,
                        domain.atoms.get_cell(),
                        pbc=dom_pbc,  # type: ignore[arg-type]
                    )
                    dist_r = float(np.max(d_norms)) if d_norms.size > 0 else 0.0
                else:
                    dist_r = (
                        float(np.max(np.linalg.norm(delta_r, axis=1)))
                        if delta_r.size > 0
                        else 0.0
                    )
                if dist_r < 0.25:
                    reached_r = True
                else:
                    reached_other = True
            if not (reached_r and reached_other):
                return RecycleResult(
                    rxn_key=rxn_key,
                    is_forward=is_forward,
                    success=False,
                    rate_corrected=0.0,
                    method=domain.method,
                    n_force_calls=total_calls,
                    message=(
                        "Recycled saddle failed connectivity check "
                        f"(reached_r={reached_r}, "
                        f"reached_other={reached_other})."
                    ),
                )

    e_ts_local, _ = _extract_cached_energy_and_fmax(
        saddle_res.final_atoms, calc
    )
    ea_local_pes = float(e_ts_local) - e_r_local
    assert eff_event.T.energy is not None and eff_event.R.energy is not None
    ea_stored_pes = float(eff_event.T.energy) - float(eff_event.R.energy)

    if bool(rec_cfg.recompute_vib):
        free_idx = np.flatnonzero(domain.free_mask)
        with asetools._count_calculator_calls(calc) as c_v:
            ea_local_free = _local_harmonic_barrier(
                domain.atoms.copy(),
                saddle_res.final_atoms.copy(),
                calc,
                free_idx,
                temperature=temperature,
                fqmin=float(config.event.min_frequency),
            )
        total_calls += c_v[0]
        rate_corr = (kbt / _H_EV_S) * float(
            np.exp(np.clip(-ea_local_free / kbt, -np.inf, 80.0))
        )
    else:
        # Thermodynamic-cycle shift: reuse cluster Delta-F_vib^ddagger
        shift = ea_local_pes - ea_stored_pes
        rate_corr = float(eff_info.rate_forword) * float(
            np.exp(np.clip(-shift / kbt, -np.inf, 80.0))
        )

    return RecycleResult(
        rxn_key=rxn_key,
        is_forward=is_forward,
        success=True,
        rate_corrected=rate_corr,
        ea_local_pes=ea_local_pes,
        ea_stored_pes=ea_stored_pes,
        method=domain.method,
        n_force_calls=total_calls,
        message=(
            f"Recycled reaction ({domain.method}): "
            f"Ea_pes={ea_local_pes:.3f} vs stored {ea_stored_pes:.3f} eV "
            f"({total_calls} force calls)."
        ),
    )


def compute_recycle_event(
    config: Config | None,
    system: System,
    event: EventBase,
    match_row: np.ndarray,
    stored_info: EventInfo,
    *,
    is_forward: bool = True,
) -> RecycleResult:
    """Worker-friendly wrapper around :func:`recycle_event_on_system`."""
    cfg = resolve_worker_config(config)
    return recycle_event_on_system(
        cfg,
        system,
        event,
        match_row,
        stored_info,
        is_forward=is_forward,
    )


def select_recycle_candidates(
    rec_cfg: RecyclingConfig,
    system: System,
    channels: Sequence[ChannelRate],
    matching_dct: Mapping[tuple[str, bool], np.ndarray],
    payload_lookup: Callable[[str], ApplyPayload | EventBase],
    env_pressure: dict[str, float],
) -> list[tuple[str, bool, np.ndarray]]:
    """Select ``(rxn_key, is_forward, best_match_row)`` candidates to recycle.

    Barrierless adsorption channels (``has_gas and is_forward``) are skipped
    automatically.
    """
    mode = str(getattr(rec_cfg, "mode", "off")).lower()
    if mode == "off":
        return []

    eligible = [ch for ch in channels if not (ch.has_gas and ch.is_forward)]
    if not eligible:
        return []

    selected: list[tuple[str, bool, np.ndarray]] = []
    if mode == "rmsd_triggered":
        thresh = float(getattr(rec_cfg, "rmsd_threshold", 0.15))
        for ch in eligible:
            mm = matching_dct.get((ch.rxn_key, ch.is_forward))
            if mm is None:
                continue
            payload = payload_lookup(ch.rxn_key)
            eff = payload if ch.is_forward else payload.reversed
            best_row, rmsd = best_match_rmsd(system, eff, mm)
            if rmsd > thresh:
                selected.append((ch.rxn_key, ch.is_forward, best_row))
        return selected

    if mode == "top_k":
        top_k = max(1, int(getattr(rec_cfg, "top_k", 5)))
        ranked = sorted(
            eligible,
            key=lambda ch: ch.total_rate(env_pressure),
            reverse=True,
        )[:top_k]
    elif mode == "all":
        ranked = eligible
    else:
        raise ValueError(f"Unknown recycling.mode={mode!r}")

    for ch in ranked:
        mm = matching_dct.get((ch.rxn_key, ch.is_forward))
        if mm is None:
            continue
        payload = payload_lookup(ch.rxn_key)
        eff = payload if ch.is_forward else payload.reversed
        best_row, _ = best_match_rmsd(system, eff, mm)
        selected.append((ch.rxn_key, ch.is_forward, best_row))
    return selected


def verify_applied_product(
    config: Config,
    candidate_atoms: Atoms,
    expected_product: SysGraph,
    *,
    tolerance: float = 0.0,
) -> bool:
    """Return True if ``candidate_atoms`` matches ``expected_product``."""
    try:
        cand_sys = System.from_ase(
            atoms=candidate_atoms,
            parse_bonds=config.bonds,  # type: ignore[arg-type]
            parse_atoms_is_outer_or_not=True,
        )
        matched = _match_pattern(
            config, cand_sys, expected_product, tolerance=float(tolerance)
        )
        return matched is not None and len(matched) > 0
    except Exception:
        return False
