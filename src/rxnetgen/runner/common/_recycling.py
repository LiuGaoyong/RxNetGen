"""On-demand local saddle recycling and domain construction for OTF-KMC.

Addresses local-cluster truncation bias and reconstruction drift in OTF-KMC:

* :func:`filter_steric_clashes` / :func:`verify_applied_product`: re-exported
  from :mod:`rxnetgen.runner.common._guardrails`.
* :func:`build_local_recycle_domain`: supports both Method A (full ``System``
  with ``FixAtoms`` outside ``active_radius``) and Method B (cutting a local
  super-cluster of radius ``cluster_cutoff_radius``, enabled automatically for
  large systems when ``len(system) > auto_local_recycle_natoms``).
* :func:`recycle_event_on_system`: maps the cataloged ``(R, T, P)`` into the
  current system's local environment, runs a short saddle re-convergence, and
  corrects the rate via the thermodynamic-cycle electronic shift (or optional
  full local vibration recomputation).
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
from ase.geometry import find_mic
from ase.thermochemistry import HarmonicThermo
from ase.units import _e, _hplanck, invcm, kB
from graphatoms.system import System

from rxnetgen.config import Config, RecyclingConfig, SaddleConfig
from rxnetgen.network._superbasin import ChannelRate
from rxnetgen.reaction import (
    Adsorption,
    ApplyPayload,
    Desorption,
    EventBase,
    EventInfo,
    compute_tunneling_kappa,
    moved_reactant_atoms,
)
from rxnetgen.reaction._graph_ops import _orthogonal_rmsd
from rxnetgen.utils import asetools
from rxnetgen.utils.asetools import DimerRunResult
from rxnetgen.utils.saddle_search import call_saddle_search

from . import _helper
from ._guardrails import (
    _match_row_to_sys_indices,
    best_match_rmsd,
    filter_steric_clashes,
    verify_applied_product,
)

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
    """Bounded LRU cache keyed by ``(sys_key, rxn_key, is_forward, site)``."""

    def __init__(self, max_entries: int = 2048) -> None:
        self._max = max(16, int(max_entries))
        self._store: OrderedDict[tuple[str, str, bool, str], RecycleResult] = (
            OrderedDict()
        )

    def get(
        self,
        system_key: str,
        rxn_key: str,
        is_forward: bool,
        *,
        site_signature: str = "",
    ) -> RecycleResult | None:
        key = (system_key, rxn_key, bool(is_forward), str(site_signature))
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
        *,
        site_signature: str = "",
    ) -> None:
        key = (system_key, rxn_key, bool(is_forward), str(site_signature))
        self._store[key] = result
        self._store.move_to_end(key)
        while len(self._store) > self._max:
            self._store.popitem(last=False)

    def __len__(self) -> int:
        return len(self._store)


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
    auto_local_recycle_natoms: int = 500,
) -> RecycleDomain:
    """Build either a Method A (full system + FixAtoms) or Method B domain."""
    n_sys = len(system)
    core_arr = np.asarray(
        list(dict.fromkeys(int(i) for i in core_sys_indices)), dtype=int
    )
    matched_arr = np.asarray(
        sorted({int(i) for i in matched_sys_indices}), dtype=int
    )

    orig_fixed = np.zeros(n_sys, dtype=bool)
    if system.idx_fix is not None and len(system.idx_fix) > 0:
        orig_fixed[np.asarray(system.idx_fix, dtype=int)] = True

    cut = float(cluster_cutoff_radius)
    if (
        cut <= 0.0
        and int(auto_local_recycle_natoms) > 0
        and n_sys > int(auto_local_recycle_natoms)
    ):
        cut = max(float(active_radius) + 4.5, 10.5)
    use_method_b = math.isfinite(cut) and cut > 0.0

    if not use_method_b:
        sys_atoms = system.to_ase(
            exclude_bond_attributes=True,
            exclude_energetics=True,
        ).copy()
        sys_atoms.constraints = []
        min_d = _min_distances_to_core(sys_atoms, core_arr)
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
    pos_all = np.asarray(system.positions, dtype=float)
    spatial_idx = system.get_spatial_index(cutoff=eff_cut)
    if core_arr.size > 0:
        _, ball_idx = spatial_idx.query_ball(
            pos_all[core_arr], eff_cut, return_distances=False
        )
        _, free_ball_idx = spatial_idx.query_ball(
            pos_all[core_arr], float(active_radius), return_distances=False
        )
    else:
        ball_idx = np.empty(0, dtype=np.int32)
        free_ball_idx = np.empty(0, dtype=np.int32)

    sel_idx = np.unique(
        np.concatenate([ball_idx.astype(int), core_arr, matched_arr])
    )
    in_active_set = {int(i) for i in free_ball_idx} | {int(i) for i in core_arr}

    if bool(system.is_periodic) and core_arr.size > 0:
        anchor = pos_all[int(core_arr[0])]
        rel = pos_all[sel_idx] - anchor
        rel_mic, _ = find_mic(
            rel,
            system.ase_cell,
            pbc=system.ase_pbc,  # type: ignore[arg-type]
        )
        sub_pos = anchor + rel_mic
    else:
        sub_pos = pos_all[sel_idx].copy()

    work_atoms = Atoms(
        numbers=np.asarray(system.numbers[sel_idx], dtype=int).copy(),
        positions=sub_pos,
        pbc=False,
    )
    free_local = np.asarray(
        [
            (int(s_i) in in_active_set) and (not orig_fixed[int(s_i)])
            for s_i in sel_idx
        ],
        dtype=bool,
    )
    sys_to_work = {int(s_i): int(w_i) for w_i, s_i in enumerate(sel_idx)}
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
    tunneling_mode: str = "none",
    ea_rev_ev: float | None = None,
) -> tuple[float, float]:
    """Compute Truhlar-clamped local harmonic barrier and tunneling kappa."""
    e_r, _ = _helper._extract_cached_energy_and_fmax(r_atoms, calc)
    e_ts, _ = _helper._extract_cached_energy_and_fmax(ts_atoms, calc)
    f_r, _ = asetools.call_vib(
        r_atoms, calc, ignore_fqmin=fqmin, indices=free_indices
    )
    f_ts, _ = asetools.call_vib(
        ts_atoms, calc, ignore_fqmin=fqmin, indices=free_indices
    )
    floor = abs(float(fqmin))
    zero_cut = min(1.0, 0.5 * floor) if floor > 0.0 else 0.0
    pos_r = f_r[f_r > zero_cut]
    pos_ts = f_ts[f_ts > zero_cut]
    evib_r = np.maximum(pos_r, floor) * float(invcm)
    evib_ts = np.maximum(pos_ts, floor) * float(invcm)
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
    ea_free = float(
        th_ts.get_helmholtz_energy(temperature=temperature, verbose=False)
        - th_r.get_helmholtz_energy(temperature=temperature, verbose=False)
    )
    kappa = 1.0
    if str(tunneling_mode).lower() != "none":
        neg_ts = f_ts[f_ts < 0.0]
        if neg_ts.size > 0:
            nu_imag = float(abs(np.min(neg_ts)))
            kappa = compute_tunneling_kappa(
                nu_imag,
                float(temperature),
                mode=tunneling_mode,
                ea_fwd_ev=float(e_ts - e_r),
                ea_rev_ev=ea_rev_ev,
            )
    return ea_free, float(kappa)


def _resolve_reaction_core_sys(
    eff_event: EventBase,
    matched_sys_idx: np.ndarray,
) -> tuple[int, np.ndarray]:
    """Return ``(r_anchor, core_sys_indices)`` ordered with anchor first."""
    n_r = len(eff_event.R)
    moved_r = moved_reactant_atoms(
        r=eff_event.R, p=eff_event.P, t=eff_event.T, g=eff_event.G
    )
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
    return r_anchor, core_sys


def _ensure_local_reactant_energy(
    config: Config,
    rec_cfg: RecyclingConfig,
    domain: RecycleDomain,
    calc: Any,
    *,
    rxn_key: str,
    is_forward: bool,
) -> tuple[float | None, int, RecycleResult | None]:
    """Evaluate (and if needed relax) ``domain.atoms`` as local reactant."""
    if domain.reused_sys_energy is not None:
        return float(domain.reused_sys_energy), 0, None

    total_calls = 0
    with asetools._count_calculator_calls(calc) as c_r:
        e_r_local, fmax_r = _helper._extract_cached_energy_and_fmax(
            domain.atoms.copy(), calc
        )
    total_calls += c_r[0]
    if fmax_r <= float(config.event.max_force):
        return float(e_r_local), total_calls, None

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
        return (
            None,
            total_calls,
            RecycleResult(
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
            ),
        )
    e_r_local = float(r_lst[-1].get_potential_energy())
    domain.atoms.set_positions(r_lst[-1].get_positions())
    return e_r_local, total_calls, None


def _recycle_desorption_on_domain(
    config: Config,
    rec_cfg: RecyclingConfig,
    eff_event: Desorption,
    eff_info: EventInfo,
    domain: RecycleDomain,
    work_matched: np.ndarray,
    calc: Any,
    *,
    e_r_local: float,
    kbt: float,
    total_calls: int,
    rxn_key: str,
    is_forward: bool,
) -> RecycleResult:
    """Recycle a barrierless desorption by relaxing the host minus gas atoms."""
    if eff_event.G is None or eff_event.G.energy is None:
        raise ValueError("Desorption event requires gas energy for recycling.")
    if eff_event.P.energy is None or eff_event.R.energy is None:
        raise ValueError("Desorption event requires R/P energies.")

    n_r = len(eff_event.R)
    n_p = len(eff_event.P)
    gas_work_idx = {int(work_matched[r_i]) for r_i in range(n_p, n_r)}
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


def _build_recycled_ts_guess(
    eff_event: EventBase,
    domain: RecycleDomain,
    work_matched: np.ndarray,
    r_anchor: int,
) -> tuple[Atoms, np.ndarray | None]:
    """Map cataloged ``(T - R, P - R)`` onto ``domain.atoms`` via O(3)."""
    if eff_event.T is None:
        raise ValueError("Saddle recycling requires a transition state T.")
    pos_r_ev = np.asarray(eff_event.R.positions, dtype=float)
    pos_t_ev = np.asarray(eff_event.T.positions, dtype=float)
    pos_p_ev = np.asarray(eff_event.P.positions, dtype=float)
    pos_work_matched = np.asarray(
        domain.atoms.positions[work_matched], dtype=float
    )

    n_r = len(pos_r_ev)
    n_t_common = min(n_r, len(pos_t_ev))
    n_p_common = min(n_r, len(pos_p_ev))
    rel_a = pos_r_ev - pos_r_ev[r_anchor]
    disp_tr = np.zeros_like(pos_r_ev)
    disp_tr[:n_t_common] = pos_t_ev[:n_t_common] - pos_r_ev[:n_t_common]
    disp_pr = np.zeros_like(pos_r_ev)
    disp_pr[:n_p_common] = pos_p_ev[:n_p_common] - pos_r_ev[:n_p_common]
    if n_p_common < n_r:
        # ReactionER gas-desorption: P omits desorbing gas atoms; seed their
        # initial mode along T - R rather than broadcasting mismatched shapes.
        disp_pr[n_p_common:] = disp_tr[n_p_common:]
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

    rot_mat, _ = _orthogonal_rmsd(rel_a, rel_b, allow_reflection=True)

    ts_guess = domain.atoms.copy()
    delta_ts = np.zeros_like(ts_guess.positions)
    delta_ts[work_matched] = disp_tr @ rot_mat
    delta_ts[~domain.free_mask] = 0.0
    ts_guess.positions += delta_ts

    init_mode: np.ndarray | None = np.zeros((len(ts_guess), 3), dtype=float)
    init_mode[work_matched] = disp_pr @ rot_mat
    init_mode[~domain.free_mask] = 0.0
    m_norm = float(np.linalg.norm(init_mode))
    if m_norm > 1e-12:
        init_mode /= m_norm
    else:
        init_mode = None
    return ts_guess, init_mode


def _effective_recycle_saddle_cfg(saddle_cfg: SaddleConfig) -> SaddleConfig:
    """Switch ``ase_dimer`` to ``lanczos`` when starting directly at TS."""
    if str(getattr(saddle_cfg, "method", "ase_dimer")).lower() != "ase_dimer":
        return saddle_cfg
    return SaddleConfig(
        method="lanczos",
        lanczos_max_iter=int(getattr(saddle_cfg, "lanczos_max_iter", 15)),
        lanczos_tol=float(getattr(saddle_cfg, "lanczos_tol", 1e-2)),
        lanczos_fd_step=float(getattr(saddle_cfg, "lanczos_fd_step", 1e-2)),
        lanczos_translator=str(
            getattr(saddle_cfg, "lanczos_translator", "lbfgs")
        ),
        lanczos_max_step=float(getattr(saddle_cfg, "lanczos_max_step", 0.2)),
        min_ts_curvature=float(getattr(saddle_cfg, "min_ts_curvature", 0.01)),
    )


def _verify_recycled_connectivity(
    config: Config,
    rec_cfg: RecyclingConfig,
    domain: RecycleDomain,
    saddle_res: DimerRunResult,
    calc: Any,
) -> tuple[bool, int, str]:
    """Run +/- downhill FIRE probes to verify saddle connectivity."""
    if saddle_res.eigenmode is None:
        return True, 0, ""
    kick = np.asarray(saddle_res.eigenmode, dtype=float).copy()
    kick[~domain.free_mask] = 0.0
    kn = float(np.linalg.norm(kick))
    if kn <= 1e-12:
        return True, 0, ""

    kick_len = max(float(config.exploration.downhill_kick_step), 0.25)
    kick = (kick / kn) * kick_len
    probe_fmax = min(0.5 * float(config.event.max_force), 0.025)
    dom_pbc = np.asarray(domain.atoms.get_pbc(), dtype=bool)
    use_pbc = bool(np.any(dom_pbc))

    calls = 0
    reached_r = False
    reached_other = False
    for sign in (1.0, -1.0):
        probe = saddle_res.final_atoms.copy()
        probe.positions += sign * kick
        with asetools._count_calculator_calls(calc) as c_d:
            d_lst, d_conv = asetools.call_optimization(
                atoms=probe,
                calc=calc,
                method="FIRE",
                max_steps=max(int(rec_cfg.max_steps), 150),
                fmax=probe_fmax,
                record_trajectory=False,
            )
        calls += c_d[0]
        if not d_conv:
            continue
        delta_r = (
            d_lst[-1].positions[domain.free_mask]
            - domain.atoms.positions[domain.free_mask]
        )
        if use_pbc:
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

    if reached_r and reached_other:
        return True, calls, ""
    msg = (
        "Recycled saddle failed connectivity check "
        f"(reached_r={reached_r}, reached_other={reached_other})."
    )
    return False, calls, msg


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

    calc = _helper.get_calculator(config)
    matched_sys_idx = _match_row_to_sys_indices(match_row, len(eff_event.R))
    r_anchor, core_sys = _resolve_reaction_core_sys(eff_event, matched_sys_idx)

    domain = build_local_recycle_domain(
        system,
        core_sys_indices=core_sys,
        matched_sys_indices=matched_sys_idx,
        active_radius=float(rec_cfg.active_radius),
        cluster_cutoff_radius=float(rec_cfg.cluster_cutoff_radius),
        auto_local_recycle_natoms=int(
            getattr(rec_cfg, "auto_local_recycle_natoms", 500)
        ),
    )
    work_matched = np.asarray(
        [domain.sys_to_work[int(s_i)] for s_i in matched_sys_idx], dtype=int
    )

    e_r_local, total_calls, err_res = _ensure_local_reactant_energy(
        config,
        rec_cfg,
        domain,
        calc,
        rxn_key=rxn_key,
        is_forward=is_forward,
    )
    if err_res is not None or e_r_local is None:
        return err_res or RecycleResult(
            rxn_key=rxn_key,
            is_forward=is_forward,
            success=False,
            rate_corrected=0.0,
            method=domain.method,
            n_force_calls=total_calls,
            message="Failed to determine local reactant energy.",
        )

    if isinstance(eff_event, Desorption):
        return _recycle_desorption_on_domain(
            config,
            rec_cfg,
            eff_event,
            eff_info,
            domain,
            work_matched,
            calc,
            e_r_local=e_r_local,
            kbt=kbt,
            total_calls=total_calls,
            rxn_key=rxn_key,
            is_forward=is_forward,
        )

    ts_guess, init_mode = _build_recycled_ts_guess(
        eff_event, domain, work_matched, r_anchor
    )
    eff_saddle_cfg = _effective_recycle_saddle_cfg(saddle_cfg)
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

    if bool(rec_cfg.verify_connectivity):
        ok_conn, conn_calls, conn_msg = _verify_recycled_connectivity(
            config, rec_cfg, domain, saddle_res, calc
        )
        total_calls += conn_calls
        if not ok_conn:
            return RecycleResult(
                rxn_key=rxn_key,
                is_forward=is_forward,
                success=False,
                rate_corrected=0.0,
                method=domain.method,
                n_force_calls=total_calls,
                message=conn_msg,
            )

    e_ts_local, _ = _helper._extract_cached_energy_and_fmax(
        saddle_res.final_atoms, calc
    )
    from ._dimer_search import _check_uncertainty_quarantine

    uq_msg = _check_uncertainty_quarantine(
        config,
        saddle_res.final_atoms,
        label=f"recycle:{rxn_key}",
        calc=calc,
    )
    if uq_msg is not None:
        return RecycleResult(
            rxn_key=rxn_key,
            is_forward=is_forward,
            success=False,
            rate_corrected=None,
            method=domain.method,
            n_force_calls=total_calls,
            message=uq_msg,
        )
    ea_local_pes = float(e_ts_local) - e_r_local
    if (
        eff_event.T is None
        or eff_event.T.energy is None
        or eff_event.R.energy is None
    ):
        raise ValueError("Reaction event requires T and R energies.")
    ea_stored_pes = float(eff_event.T.energy) - float(eff_event.R.energy)

    if bool(rec_cfg.recompute_vib):
        free_idx = np.flatnonzero(domain.free_mask)
        tmode = str(getattr(config.event, "tunneling_mode", "none"))
        ea_rev_est: float | None = None
        if eff_event.P.energy is not None and eff_event.T.energy is not None:
            ea_rev_est = float(eff_event.T.energy) - float(eff_event.P.energy)
            if (
                eff_event.G is not None
                and eff_event.G.energy is not None
                and len(eff_event.R) > len(eff_event.P)
            ):
                ea_rev_est -= float(eff_event.G.energy)
        with asetools._count_calculator_calls(calc) as c_v:
            ea_local_free, kappa_local = _local_harmonic_barrier(
                domain.atoms.copy(),
                saddle_res.final_atoms.copy(),
                calc,
                free_idx,
                temperature=temperature,
                fqmin=float(config.event.min_frequency),
                tunneling_mode=tmode,
                ea_rev_ev=ea_rev_est,
            )
        total_calls += c_v[0]
        rate_corr = (
            kappa_local
            * (kbt / _H_EV_S)
            * float(np.exp(np.clip(-ea_local_free / kbt, -np.inf, 80.0)))
        )
    else:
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
    system: System | Any,
    event: EventBase,
    match_row: np.ndarray,
    stored_info: EventInfo,
    *,
    is_forward: bool = True,
) -> RecycleResult:
    """Worker-friendly wrapper around :func:`recycle_event_on_system`."""
    from rxnetgen.parallel._shm import resolve_shared_system

    sys_resolved = resolve_shared_system(system)
    cfg = _helper.resolve_worker_config(config)
    return recycle_event_on_system(
        cfg,
        sys_resolved,
        event,
        match_row,
        stored_info,
        is_forward=is_forward,
    )


def _per_site_rmsd_cosets(
    system: System,
    eff_payload: ApplyPayload | EventBase,
    match_mode: np.ndarray,
    *,
    aut_gens: Sequence[np.ndarray] | None = None,
) -> list[tuple[np.ndarray, float, str]]:
    """Compute ``(best_row, rmsd, coset_sig)`` per distinct site/coset."""
    from rxnetgen.network._superbasin import canonical_site_signature
    from rxnetgen.reaction._graph_ops import (
        normalize_match_rows,
        partition_reaction_pathway_cosets,
        partition_rows_by_aut_gens,
    )

    rows, _ = normalize_match_rows(
        match_mode, n_r=len(eff_payload.R), n_sys=len(system)
    )
    if len(rows) == 0:
        return []
    cosets = (
        partition_rows_by_aut_gens(rows, aut_gens)
        if aut_gens is not None
        else partition_reaction_pathway_cosets(
            rows, r=eff_payload.R, p=eff_payload.P, g=eff_payload.G
        )
    )
    out: list[tuple[np.ndarray, float, str]] = []
    for comp in cosets:
        sub = rows[comp]
        b_row, b_rmsd = best_match_rmsd(system, eff_payload, sub)
        out.append((b_row, float(b_rmsd), canonical_site_signature(sub)))
    return out


def _per_site_rmsds(
    system: System,
    eff_payload: ApplyPayload | EventBase,
    match_mode: np.ndarray,
    *,
    aut_gens: Sequence[np.ndarray] | None = None,
) -> list[tuple[np.ndarray, float]]:
    """Compute ``(row, rmsd)`` per distinct site/coset in ``match_mode``."""
    return [
        (b_row, b_rmsd)
        for b_row, b_rmsd, _ in _per_site_rmsd_cosets(
            system, eff_payload, match_mode, aut_gens=aut_gens
        )
    ]


def select_recycle_candidates(
    rec_cfg: RecyclingConfig,
    system: System,
    channels: Sequence[ChannelRate],
    matching_dct: Mapping[tuple[str, bool], np.ndarray],
    payload_lookup: Callable[[str], ApplyPayload | EventBase],
    env_pressure: dict[str, float],
    *,
    aut_gens_lookup: (
        Callable[[str, bool], tuple[int, tuple[np.ndarray, ...]]] | None
    ) = None,
) -> list[tuple[str, bool, np.ndarray]]:
    """Select ``(rxn_key, is_forward, row)`` candidates to recycle.

    In ``rmsd_triggered`` mode, inspects per-site RMSDs (rather than only the
    minimum across all sites) so reconstructed high-RMSD defect sites are never
    masked by a co-existing pristine terrace site of the same ``rxn_key``.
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
            gens = (
                aut_gens_lookup(ch.rxn_key, ch.is_forward)[1]
                if aut_gens_lookup is not None
                else None
            )
            site_rmsds = _per_site_rmsds(system, eff, mm, aut_gens=gens)
            if not site_rmsds:
                continue
            # Trigger whenever ANY distinct site exceeds ``thresh`` and pick
            # the highest-distortion representative row (bucket worst case).
            worst_row, worst_rmsd = max(site_rmsds, key=lambda pair: pair[1])
            if worst_rmsd > thresh:
                selected.append((ch.rxn_key, ch.is_forward, worst_row))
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
