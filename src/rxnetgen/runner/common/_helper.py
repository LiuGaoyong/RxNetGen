"""The basic helper functions for exploration and optimization.

These helper functions only run calculation, and check the result.
They do not check whether the calculation is necessary and output logger.
"""

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
import dataclasses as dc
from pathlib import Path
from time import perf_counter
from typing import Any, Literal

import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator
from ase.io.extxyz import write_xyz as write_extxyz

from rxnetgen.config import (
    Config,
    effective_simplified_threshold,
    effective_taw_ev,
    event_requires_vibration,
    event_uses_lazy_vibration,
)
from rxnetgen.network import ReactionNetwork
from rxnetgen.network._attempt import (
    AttemptSpec,
    KnownEventFingerprint,
    compute_dimer_mask,
    compute_event_fingerprint,
    compute_vib_indices,
    extract_soft_modes,
    generate_initial_displacement,
)
from rxnetgen.parallel._base import pin_worker_threads
from rxnetgen.reaction import (
    Adsorption,
    ApplyPayload,
    Desorption,
    EventBase,
    Reaction,
    compute_event_hash,
    count_distinct_graph_matches,
    graph_isomorphism_match,
    moved_reactant_atoms,
    simplify_rtgp_graphs,
)
from graphatoms.system import Cluster, Gas, SysGraph, System
from graphatoms.system.atoms import Structure
from rxnetgen.utils import asetools
from rxnetgen.utils.adsorption import Helper
from rxnetgen.utils.saddle_search import call_saddle_search
from graphatoms.utils.bytestool import atomic_write
from graphatoms.utils.parser import hydra_parse

from ._errors import CheckVibrationFailed, HelperException, OptimizationFailed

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
    if _PINNED_NCPUS == ncpus:
        return
    pin_worker_threads(ncpus)
    _PINNED_NCPUS = ncpus


def _calculator_cache_key(calc_cfg: Any) -> str:
    """Return a canonical YAML cache key for ``config.calculator``."""
    global _CALCULATOR_FAST_REF
    cfg_id = id(calc_cfg)
    ref = _CALCULATOR_FAST_REF
    if ref is not None and ref[0] == cfg_id and ref[1] is calc_cfg:
        return ref[2]
    from omegaconf import OmegaConf

    key = OmegaConf.to_yaml(calc_cfg, resolve=True)  # type: ignore
    _CALCULATOR_FAST_REF = (cfg_id, calc_cfg, key)
    return key


def get_calculator(config: Config) -> Calculator:
    """Return this process's calculator for `config.calculator`.

    Building a calculator can be expensive (e.g. loading a NequIP model), and
    every helper builds one per call. All `asetools.call_*` functions call
    `calc.reset()` before use (NEB uses ``get_neb_calculators``), so reusing
    one instance per process and per calculator config does not change results.
    """
    _maybe_pin_threads(config)
    key = _calculator_cache_key(config.calculator)
    calc = _CALCULATOR_CACHE.get(key)
    if calc is None:
        calc = hydra_parse(config.calculator, Calculator)  # type: ignore
        _CALCULATOR_CACHE[key] = calc
    return calc


def get_neb_calculators(config: Config, nimages: int) -> list[Calculator]:
    """Return a cached per-process list of ``nimages`` NEB calculators.

    Slot 0 reuses :func:`get_calculator`; slots ``1..nimages-1`` try
    ``deepcopy`` first (fast for EMT) and fall back to ``hydra_parse`` once
    per worker process so compiled MLIP models are not reloaded every NEB call.
    """
    n = max(1, int(nimages))
    base = get_calculator(config)
    key = (_calculator_cache_key(config.calculator), n)
    pool = _NEB_CALCULATOR_POOL.get(key)
    if pool is not None and len(pool) == n:
        return pool
    calcs: list[Calculator] = [base]
    for _ in range(1, n):
        try:
            calcs.append(deepcopy(base))
        except Exception:
            calcs.append(hydra_parse(config.calculator, Calculator))  # type: ignore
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
    **kwargs,
) -> tuple[Cluster | Gas | System | SysGraph, np.ndarray]:
    if start is None:
        start = perf_counter()
    if result_label is None:
        result_label = result.get_key_for_metadata()
    calc: Calculator = get_calculator(config)
    if result_atoms is None:
        work_atoms = result.to_ase(exclude_bond_attibutes=True).copy()
        energy, fmax = _extract_cached_energy_and_fmax(work_atoms, calc)
    else:
        # Read cached SPC energy/forces BEFORE copying, because ASE
        # ``Atoms.copy()`` drops ``atoms.calc``.
        energy, fmax = _extract_cached_energy_and_fmax(result_atoms, calc)
        work_atoms = result_atoms.copy()
    assert isinstance(work_atoms, Atoms)

    if check_ts and check_minima:
        raise ValueError("check_ts and check_minima cannot be both True")
    elif check_ts and (not check_minima):
        fqmin = float(config.event.min_frequency_for_ts)
    elif check_minima and (not check_ts):
        fqmin = float(config.event.min_frequency)
    else:
        fqmin = 1.0

    try:
        freq, modes = asetools.call_vib(
            work_atoms,
            calc,
            ignore_fqmin=fqmin,
            indices=vib_indices,
        )
    except Exception as e:
        raise RuntimeError(f"Failed to run vibration calculation: {e}")
    result = result.update_energetics(
        energy=energy,
        fmax=fmax,
        frequencies=freq,
        deep=deep_copy,
    )

    if check_ts and check_minima:
        raise ValueError("check_ts and check_minima cannot be both True")
    elif check_ts and (not check_minima):
        if not result.check_ts(fmax=float(config.event.max_force), fqmin=fqmin):
            k = result.get_key_for_metadata()
            raise CheckVibrationFailed(
                frequencies=freq[:2],
                label=f"Init={result_label}, TS={k}",
                fqmin=fqmin,
            )
    elif check_minima and (not check_ts):
        if not result.check_minima(fmax=config.event.max_force, fqmin=fqmin):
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
    **kwargs,
) -> OptimizationComputeDetail:
    """Optimize ``graph``, run optional vibration, and capture L0 soft modes."""
    start = perf_counter()
    if graph_label is None:
        graph_label = graph.get_key_for_metadata()
    calc: Calculator = get_calculator(config)
    keep_traj = (
        bool(record_trajectory)
        if record_trajectory is not None
        else bool(
            getattr(config, "debug", False)
            or getattr(config.exploration, "record_trajectories", False)
        )
    )

    def _err(e: Exception, traj: list[Atoms]) -> OptimizationComputeDetail:
        if raise_when_fail:
            raise e
        return OptimizationComputeDetail(
            graph_or_msg=str(e),
            graph_label=graph_label,
            trajectory=traj,
            cost_time=perf_counter() - start,
        )

    # ---------------------------------------------
    #       call optimization
    # ---------------------------------------------
    try:
        lst, coveraged = asetools.call_optimization(
            atoms=graph.to_ase(
                exclude_bond_attibutes=True,
                exclude_energy=True,
            ).copy(),
            calc=calc,
            method=str(config.optimizer.method).upper(),
            max_steps=int(config.optimizer.steps),
            fmax=float(config.optimizer.fmax),
            record_trajectory=keep_traj,
        )
    except Exception as e:
        msg = f"Failed to run optimization: {e}"
        if raise_when_fail:
            raise HelperException(msg)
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
    if not coveraged:
        return _err(
            OptimizationFailed(
                type="minima",
                max_steps=max(int(config.optimizer.steps), len(lst)),
                label=graph_label,
            ),
            lst,
        )

    # ---------------------------------------------
    #       check graph hash changed or not
    # ---------------------------------------------
    try:
        result = graph.update_geometry(
            new_positions=last_pos,
            parse_bonds=config.bonds,  # type: ignore
            deep=deep_copy,
        )
    except Exception as e:
        atomic_write(
            Path(f"debug-{graph_label}.xyz"),
            writer=lambda p: write_extxyz(p, lst),
        )
        raise e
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
        f: np.ndarray = lst[-1].get_forces(apply_constraint=True)
        result = result.update_energetics(
            energy=lst[-1].get_potential_energy(),
            fmax=np.linalg.norm(f, axis=1).max(),
            frequencies=None,
            deep=deep_copy,
        )
        return OptimizationComputeDetail(
            graph_or_msg=result,
            graph_label=graph_label,
            trajectory=lst,
            cost_time=perf_counter() - start,
        )

    # ---------------------------------------------
    #       call vibration & return result + L0 soft modes
    # ---------------------------------------------
    vib_indices = (
        None
        if isinstance(graph, Gas)
        else compute_vib_indices(
            graph,
            vib_mode=str(getattr(config.event, "vib_mode", "all")),
            vib_radius=float(getattr(config.event, "vib_radius", -1.0)),
        )
    )
    try:
        result, modes = __helper_vibration(
            result_atoms=lst[-1],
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
            isinstance(result, Cluster | System)
            and result.frequencies is not None
        ):
            max_sm = int(
                getattr(config.exploration, "local_bank_soft_modes", 8)
            )
            soft_modes = extract_soft_modes(
                result,
                result.frequencies,
                modes,
                max_modes=max_sm,
                fqmin=float(config.event.min_frequency),
            )
        return OptimizationComputeDetail(
            graph_or_msg=result,
            graph_label=graph_label,
            trajectory=lst,
            cost_time=perf_counter() - start,
            soft_modes=soft_modes,
        )
    except Exception as e:
        return _err(e, lst)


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
    **kwargs,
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


@dc.dataclass
class DimerComputeDetail:
    """Detailed outcome of :func:`helper_dimer_detailed`."""

    event_or_msg: Reaction | Desorption | str | None
    graph_label: Any
    trajectory: list[Atoms]
    cost_time: float
    matched_event_hash: str | None = None
    is_pre_vib_old: bool = False
    is_pre_ts_vib_old: bool = False
    is_early_old: bool = False
    is_high_barrier: bool = False
    ea_ev: float | None = None
    early_angle_deg: float | None = None
    audit_candidate_hash: str | None = None
    pre_ts_vib_audit_candidate_hash: str | None = None
    already_simplified: bool = False
    n_force_calls: int = 0
    ts_disp_flat: np.ndarray | None = None
    ts_mode_flat: np.ndarray | None = None


@dc.dataclass
class AdsorptionComputeDetail:
    """Detailed outcome of :func:`helper_adsorption_detailed`."""

    event_or_msg: Adsorption | str | None
    graph_label: Any
    trajectory: list[Atoms]
    cost_time: float
    matched_event_hash: str | None = None
    is_pre_vib_old: bool = False
    already_simplified: bool = False


def _matches_known_fingerprint(
    prov_hash: str,
    known_events: Mapping[str, KnownEventFingerprint],
    *,
    r: SysGraph,
    p: SysGraph,
    t: SysGraph | None = None,
    g: Gas | None = None,
    energy_tol: float = 0.05,
) -> bool:
    """Return True if ``prov_hash`` matches ``known_events`` within tol."""
    fp = known_events.get(prov_hash)
    if fp is None:
        return False
    if fp.dE_elec is None and fp.Ea_elec is None:
        return True
    cand = compute_event_fingerprint(prov_hash, r=r, p=p, t=t, g=g)
    if (
        fp.dE_elec is not None
        and cand.dE_elec is not None
        and abs(cand.dE_elec - fp.dE_elec) > energy_tol
    ):
        return False
    if (
        fp.Ea_elec is not None
        and cand.Ea_elec is not None
        and abs(cand.Ea_elec - fp.Ea_elec) > energy_tol
    ):
        return False
    return True


def _provisional_event_hash(
    r: SysGraph,
    p: SysGraph,
    t: SysGraph | None,
    g: Gas | None,
    *,
    simplified_threshold: float,
    env_hop: int = 1,
) -> str | None:
    """Compute simplified event hash without requiring frequencies on P."""
    try:
        if simplified_threshold > 0:
            r_s, t_s, g_s, p_s = simplify_rtgp_graphs(
                r=r,
                p=p,
                t=t,
                g=g,
                env_hop=env_hop,
                env_radius=simplified_threshold,
                exclude_energetics=False,
            )
        else:
            r_s, t_s, g_s, p_s = r, t, g, p
        return compute_event_hash(r=r_s, p=p_s, t=t_s, g=g_s)
    except Exception:
        return None


def _match_known_sp_for_pre_ts_vib(
    ts_disp_flat: np.ndarray,
    dimer_mode_flat: np.ndarray | None,
    known_sps: tuple[list[str], np.ndarray, np.ndarray | None],
    known_events: Mapping[str, KnownEventFingerprint],
    *,
    e_r: float | None,
    e_ts: float | None,
    max_angle_deg: float = 5.0,
    min_mode_cos: float = 0.95,
    energy_tol: float = 0.05,
) -> str | None:
    """Match a converged TS against batch-frozen ``known_sps`` before TS vib."""
    sp_hashes, sp_dR, sp_modes = known_sps
    if len(sp_hashes) == 0 or sp_dR.size == 0:
        return None
    disp = np.asarray(ts_disp_flat, dtype=float).reshape(-1)
    if sp_dR.ndim != 2 or sp_dR.shape[1] != disp.size:
        return None
    d_norm = float(np.linalg.norm(disp))
    if d_norm <= 1e-12:
        return None
    d_unit = disp / d_norm

    cos_thresh = float(np.cos(np.deg2rad(float(max_angle_deg))))
    cos_vals = sp_dR @ d_unit
    best_idx = int(np.argmax(cos_vals))
    if float(cos_vals[best_idx]) < cos_thresh:
        return None

    if sp_modes is not None and dimer_mode_flat is not None:
        ref_mode = sp_modes[best_idx]
        ref_norm = float(np.linalg.norm(ref_mode))
        m_vec = np.asarray(dimer_mode_flat, dtype=float).reshape(-1)
        m_norm = float(np.linalg.norm(m_vec))
        if ref_norm > 1e-8 and m_norm > 1e-8:
            mode_cos = abs(float(np.dot(ref_mode / ref_norm, m_vec / m_norm)))
            if mode_cos < float(min_mode_cos):
                return None

    cand_hash = str(sp_hashes[best_idx])
    fp = known_events.get(cand_hash)
    if fp is None:
        return None
    if fp.Ea_elec is not None and e_r is not None and e_ts is not None:
        cand_ea = float(e_ts) - float(e_r)
        matches_fwd = abs(cand_ea - float(fp.Ea_elec)) <= float(energy_tol)
        matches_rev = fp.dE_elec is not None and abs(
            cand_ea - (float(fp.Ea_elec) - float(fp.dE_elec))
        ) <= float(energy_tol)
        if not (matches_fwd or matches_rev):
            return None
    return cand_hash


def _orient_downhill_mode(
    raw_mode: np.ndarray,
    *,
    ts_positions: np.ndarray,
    r_positions: np.ndarray,
    idx_fix: np.ndarray,
    kick_step: float,
) -> np.ndarray | None:
    """Normalize ``raw_mode`` and orient it away from ``R`` toward ``P``."""
    mode = np.asarray(raw_mode, dtype=float).copy()
    if len(idx_fix) > 0:
        mode[idx_fix] = 0.0
    mode_norm = float(np.linalg.norm(mode))
    if mode_norm < 1e-12:
        return None
    disp_ts = np.asarray(ts_positions, dtype=float) - np.asarray(
        r_positions, dtype=float
    )
    if len(idx_fix) > 0:
        disp_ts[idx_fix] = 0.0
    if float(np.dot(mode.ravel(), disp_ts.ravel())) < 0.0:
        mode = -mode
    return (mode / mode_norm) * float(kick_step)


def helper_dimer_detailed(
    config: Config,
    graph: Cluster | System | SysGraph,
    *,
    graph_label: Any | None = None,
    allow_fixed_bonds_change: bool = False,
    allow_desorption: bool | Literal["all", "input"] = "all",
    allow_metal_element_in_gas: bool = False,
    displacement: np.ndarray | None = None,
    raise_when_fail: bool = False,
    deep_copy: bool = True,
    gas_lookup: Callable[[str], Gas | None] | None = None,
    allow_network_read: bool = True,
    known_events: Mapping[str, KnownEventFingerprint] | None = None,
    known_sps: tuple[list[str], np.ndarray, np.ndarray | None] | None = None,
    soft_modes: np.ndarray | None = None,
    attempt_spec: AttemptSpec | None = None,
    simplify_in_worker: bool = False,
    record_trajectory: bool = True,
    **kwargs,
) -> DimerComputeDetail:
    """Dimer search with optional IP-SPS pruning and pre-vib dedup."""
    start = perf_counter()
    if graph_label is None:
        graph_label = graph.get_key_for_metadata()
    calc: Calculator = get_calculator(config)

    mask = compute_dimer_mask(graph)
    if displacement is None and attempt_spec is not None:
        displacement = generate_initial_displacement(
            graph,
            attempt_spec,
            soft_modes=soft_modes,
            local_bank_disp_std=float(
                getattr(config.exploration, "local_bank_disp_std", 0.10)
            ),
            local_bank_gauss_ratio=float(
                getattr(config.exploration, "local_bank_gauss_ratio", 0.25)
            ),
        )

    base_vib_indices = compute_vib_indices(
        graph,
        vib_mode=str(getattr(config.event, "vib_mode", "all")),
        vib_radius=float(getattr(config.event, "vib_radius", -1.0)),
    )

    thetacutoff = (
        float(attempt_spec.effective_thetacutoff)
        if attempt_spec is not None
        else float(config.exploration.thetacutoff)
    )
    audit_no_ip_sps = (
        bool(attempt_spec.audit_no_ip_sps)
        if attempt_spec is not None
        else False
    )
    pre_ts_vib_disabled = (
        bool(attempt_spec.pre_ts_vib_disabled)
        if attempt_spec is not None
        else False
    )
    random_seed = attempt_spec.seed if attempt_spec is not None else None
    n_force_calls = 0
    pre_ts_vib_audit_cand: str | None = None

    def _fail(
        e: Exception,
        traj: list[Atoms],
        *,
        audit_cand: str | None = None,
    ) -> DimerComputeDetail:
        if raise_when_fail:
            raise e
        return DimerComputeDetail(
            event_or_msg=str(e),
            graph_label=graph_label,
            trajectory=traj,
            cost_time=perf_counter() - start,
            audit_candidate_hash=audit_cand,
            pre_ts_vib_audit_candidate_hash=pre_ts_vib_audit_cand,
            n_force_calls=n_force_calls,
        )

    # -----------------------------------------
    #       call saddle search for TS
    # -----------------------------------------
    try:
        dimer_res = call_saddle_search(
            atoms=graph.to_ase(
                exclude_bond_attibutes=True,
                exclude_energetics=True,
            ).copy(),
            calc=calc,
            saddle_cfg=getattr(config, "saddle", None),
            append_trajectory=False,
            parse_mask_from_atoms=True,
            max_steps=int(config.optimizer.steps * 1.5),
            fmax=float(config.event.max_force) * 0.5,
            displacement=displacement,
            mask=mask,
            random_seed=random_seed,
            record_trajectory=record_trajectory,
            known_sps=known_sps,
            thetacutoff=thetacutoff,
            ip_sps_interval=int(config.exploration.ip_sps_interval),
            ip_sps_min_disp=float(config.exploration.ip_sps_min_disp),
            ip_sps_min_neg_steps=int(config.exploration.ip_sps_min_neg_steps),
            audit_no_ip_sps=audit_no_ip_sps,
            **kwargs,
        )
    except Exception as e:
        return _fail(e, [])

    dimer_lst = dimer_res.trajectory
    n_force_calls += dimer_res.n_force_calls

    if dimer_res.early_matched_hash is not None:
        return DimerComputeDetail(
            event_or_msg=None,
            graph_label=graph_label,
            trajectory=dimer_lst,
            cost_time=perf_counter() - start,
            matched_event_hash=dimer_res.early_matched_hash,
            is_early_old=True,
            early_angle_deg=dimer_res.early_angle_deg,
            n_force_calls=n_force_calls,
        )

    last_pos: np.ndarray = dimer_res.final_atoms.get_positions()
    if np.any(np.isinf(last_pos)) or np.any(np.isnan(last_pos)):
        return _fail(
            ValueError("Optimization failed, positions contain inf/nan."),
            dimer_lst,
            audit_cand=dimer_res.audit_candidate_hash,
        )
    if not dimer_res.converged:
        return _fail(
            OptimizationFailed(
                type="dimer",
                label=graph_label,
                max_steps=max(
                    int(config.optimizer.steps * 1.5),
                    dimer_res.n_steps,
                ),
            ),
            dimer_lst,
            audit_cand=dimer_res.audit_candidate_hash,
        )

    # -----------------------------------------
    #       check the fixed bond change or not
    # -----------------------------------------
    ts = graph.update_geometry(
        new_positions=last_pos,
        parse_bonds=config.bonds,  # type: ignore
        deep=deep_copy,
    )
    k = ts.get_key_for_metadata()
    if not allow_fixed_bonds_change:
        break_bonds, make_bonds = graph.bond_difference(ts)
        diff_bonds = np.asarray(break_bonds + make_bonds)
        if np.any(np.isin(diff_bonds, graph.idx_fix)):
            return _fail(
                HelperException(
                    msg="fixed bonds modified after dimer",
                    label=f"{graph_label}, TS={k}",
                ),
                dimer_lst,
                audit_cand=dimer_res.audit_candidate_hash,
            )

    # -----------------------------------------
    #  worker-side TAW electronic-barrier pre-screen (before TS/P vib)
    # -----------------------------------------
    ts_e_cached: float | None = None
    ts_fmax_cached: float | None = None
    try:
        ts_e_cached, ts_fmax_cached = _extract_cached_energy_and_fmax(
            dimer_res.final_atoms, calc
        )
    except Exception:
        ts_e_cached = None
        ts_fmax_cached = None

    taw_ev, taw_buf_ev = effective_taw_ev(
        config.exploration,
        float(config.event.temperature),
    )
    if (
        taw_ev is not None
        and attempt_spec is not None
        and attempt_spec.min_ea_ev is not None
        and graph.energy is not None
        and ts_e_cached is not None
    ):
        ea_pes = float(ts_e_cached) - float(graph.energy)
        zpe_margin = float(
            getattr(config.exploration, "taw_zpe_margin_ev", 0.25)
        )
        if (
            ea_pes
            > float(attempt_spec.min_ea_ev)
            + float(taw_ev)
            + float(taw_buf_ev)
            + zpe_margin
        ):
            return DimerComputeDetail(
                event_or_msg=None,
                graph_label=graph_label,
                trajectory=dimer_lst,
                cost_time=perf_counter() - start,
                is_high_barrier=True,
                ea_ev=ea_pes,
                early_angle_deg=dimer_res.early_angle_deg,
                audit_candidate_hash=dimer_res.audit_candidate_hash,
                n_force_calls=n_force_calls,
            )

    # -----------------------------------------
    #  optional aggressive pre-TS-vib dedup (default OFF)
    # -----------------------------------------
    pre_ts_disp_flat = (ts.positions - graph.positions)[mask].reshape(-1).copy()
    if (
        bool(getattr(config.exploration, "skip_ts_vib_on_known_sp", False))
        and not pre_ts_vib_disabled
        and known_sps is not None
        and known_events is not None
        and dimer_res.curvature < 0.0
        and dimer_res.eigenmode is not None
    ):
        dimer_mode_flat = (
            np.asarray(dimer_res.eigenmode, dtype=float)[mask]
            .reshape(-1)
            .copy()
        )
        cand_sp_hash = _match_known_sp_for_pre_ts_vib(
            pre_ts_disp_flat,
            dimer_mode_flat,
            known_sps,
            known_events,
            e_r=graph.energy,
            e_ts=ts_e_cached,
            max_angle_deg=float(
                getattr(config.exploration, "pre_ts_vib_angle_deg", 5.0)
            ),
            min_mode_cos=float(
                getattr(config.exploration, "pre_ts_vib_mode_cos", 0.95)
            ),
            energy_tol=float(config.exploration.pre_vib_energy_tol),
        )
        if cand_sp_hash is not None:
            if audit_no_ip_sps:
                pre_ts_vib_audit_cand = cand_sp_hash
            else:
                fast_mode = _orient_downhill_mode(
                    dimer_res.eigenmode,
                    ts_positions=ts.positions,
                    r_positions=graph.positions,
                    idx_fix=graph.idx_fix,
                    kick_step=float(config.exploration.downhill_kick_step),
                )
                if fast_mode is not None:
                    fast_p: SysGraph | None = None
                    fast_p_atoms: Atoms | None = None
                    for sign in (1, -1):
                        atoms_try = dimer_res.final_atoms.copy()
                        atoms_try.info.pop("hashes", None)
                        atoms_try.positions += sign * fast_mode
                        try:
                            with asetools._count_calculator_calls(calc) as fc:
                                f_lst, f_conv = asetools.call_optimization(
                                    atoms=atoms_try,
                                    calc=calc,
                                    method=str(config.optimizer.method).upper(),
                                    max_steps=int(config.optimizer.steps),
                                    fmax=float(config.optimizer.fmax),
                                    record_trajectory=False,
                                )
                            n_force_calls += fc[0]
                        except Exception:
                            f_conv = False
                        if f_conv:
                            cand_p = graph.update_geometry(
                                f_lst[-1].positions,
                                parse_bonds=config.bonds,  # type: ignore
                                deep=deep_copy,
                            )
                            if cand_p.hash != graph.hash:  # type: ignore
                                fast_p = cand_p
                                fast_p_atoms = f_lst[-1]
                                break
                    if (
                        fast_p is not None
                        and fast_p_atoms is not None
                        and len(fast_p.connected_components) == 1
                    ):
                        fixed_ok = True
                        if not allow_fixed_bonds_change:
                            bb, mb = graph.bond_difference(fast_p)
                            if np.any(
                                np.isin(np.asarray(bb + mb), fast_p.idx_fix)
                            ):
                                fixed_ok = False
                        if fixed_ok:
                            if (
                                fast_p.energy is None
                                and fast_p_atoms.calc is not None
                            ):
                                try:
                                    fp_f = fast_p_atoms.get_forces(
                                        apply_constraint=True
                                    )
                                    fast_p = fast_p.update_energetics(
                                        energy=(
                                            fast_p_atoms.get_potential_energy()
                                        ),
                                        fmax=float(
                                            np.linalg.norm(fp_f, axis=1).max()
                                        ),
                                        frequencies=None,
                                        deep=deep_copy,
                                    )
                                except Exception:
                                    pass
                            ts_for_fp = ts
                            if ts_e_cached is not None:
                                ts_for_fp = ts.update_energetics(
                                    energy=ts_e_cached,
                                    fmax=0.0,
                                    frequencies=None,
                                    deep=deep_copy,
                                )
                            prov_h = _provisional_event_hash(
                                r=graph,
                                p=fast_p,
                                t=ts_for_fp,
                                g=None,
                                simplified_threshold=effective_simplified_threshold(
                                    config.event
                                ),
                            )
                            if (
                                prov_h == cand_sp_hash
                                and _matches_known_fingerprint(
                                    prov_h,
                                    known_events,
                                    r=graph,
                                    p=fast_p,
                                    t=ts_for_fp,
                                    g=None,
                                    energy_tol=float(
                                        config.exploration.pre_vib_energy_tol
                                    ),
                                )
                            ):
                                return DimerComputeDetail(
                                    event_or_msg=None,
                                    graph_label=graph_label,
                                    trajectory=dimer_lst,
                                    cost_time=perf_counter() - start,
                                    matched_event_hash=prov_h,
                                    is_pre_vib_old=True,
                                    is_pre_ts_vib_old=True,
                                    early_angle_deg=dimer_res.early_angle_deg,
                                    audit_candidate_hash=(
                                        dimer_res.audit_candidate_hash
                                    ),
                                    n_force_calls=n_force_calls,
                                    ts_disp_flat=pre_ts_disp_flat,
                                    ts_mode_flat=dimer_mode_flat,
                                )

    # -----------------------------------------
    #  analyze TS frequencies (or validate negative curvature when deferred)
    # -----------------------------------------
    eager_vib = event_requires_vibration(config.event)
    lazy_vib = event_uses_lazy_vibration(config.event)
    saddle_cfg = getattr(config, "saddle", None)
    min_ts_curv = float(getattr(saddle_cfg, "min_ts_curvature", 0.01))

    if eager_vib:
        try:
            with asetools._count_calculator_calls(calc) as vib_calls:
                ts, vib_modes = __helper_vibration(
                    result_atoms=dimer_res.final_atoms,
                    result_label=graph_label,
                    deep_copy=deep_copy,
                    check_minima=False,
                    check_ts=True,
                    config=config,
                    start=start,
                    result=ts,
                    vib_indices=base_vib_indices,
                )
            n_force_calls += vib_calls[0]
        except Exception as e:
            return _fail(
                e, dimer_lst, audit_cand=dimer_res.audit_candidate_hash
            )
        raw_downhill_mode = vib_modes[0]
    else:
        if (
            dimer_res.eigenmode is None
            or not np.isfinite(dimer_res.curvature)
            or float(dimer_res.curvature) >= -abs(min_ts_curv)
        ):
            return _fail(
                HelperException(
                    msg=(
                        "TS curvature check failed without vibration "
                        f"(curv={dimer_res.curvature:.4f}, "
                        f"threshold=-{abs(min_ts_curv):.4f})"
                    ),
                    label=graph_label,
                ),
                dimer_lst,
                audit_cand=dimer_res.audit_candidate_hash,
            )
        if ts_e_cached is None or ts_fmax_cached is None:
            ts_e_cached, ts_fmax_cached = _extract_cached_energy_and_fmax(
                dimer_res.final_atoms, calc
            )
        if float(ts_fmax_cached) > float(config.event.max_force):
            return _fail(
                HelperException(
                    msg=(
                        f"TS fmax={ts_fmax_cached:.4f} exceeds "
                        f"max_force={config.event.max_force}"
                    ),
                    label=graph_label,
                ),
                dimer_lst,
                audit_cand=dimer_res.audit_candidate_hash,
            )
        ts = ts.update_energetics(
            energy=float(ts_e_cached),
            fmax=float(ts_fmax_cached),
            frequencies=None,
            deep=deep_copy,
        )
        raw_downhill_mode = np.asarray(dimer_res.eigenmode, dtype=float)

    ts_disp_flat = pre_ts_disp_flat
    ts_mode_flat = (
        np.asarray(raw_downhill_mode, dtype=float)[mask].reshape(-1).copy()
    )

    # -----------------------------------------
    #  descend the minimum mode (normalized & oriented away from R)
    # -----------------------------------------
    mode = _orient_downhill_mode(
        raw_downhill_mode,
        ts_positions=ts.positions,
        r_positions=graph.positions,
        idx_fix=graph.idx_fix,
        kick_step=float(config.exploration.downhill_kick_step),
    )
    if mode is None:
        return _fail(
            HelperException(
                msg="zero imaginary mode norm for downhill kick",
                label=graph_label,
            ),
            dimer_lst,
            audit_cand=dimer_res.audit_candidate_hash,
        )

    product_result: SysGraph | None = None
    product_atoms: Atoms | None = None
    opt_lst: list[Atoms] = []
    for sign in (1, -1):
        atoms = dimer_res.final_atoms.copy()
        atoms.info.pop("hashes", None)
        atoms.positions += sign * mode
        try:
            with asetools._count_calculator_calls(calc) as opt_calls:
                opt_lst, coveraged = asetools.call_optimization(
                    atoms=atoms,
                    calc=calc,
                    method=str(config.optimizer.method).upper(),
                    max_steps=int(config.optimizer.steps),
                    fmax=float(config.optimizer.fmax),
                    record_trajectory=record_trajectory,
                )
            n_force_calls += opt_calls[0]
        except Exception:
            coveraged = False
        if coveraged:
            product_result = graph.update_geometry(
                opt_lst[-1].positions,
                parse_bonds=config.bonds,  # type: ignore
                deep=deep_copy,
            )
            if product_result.hash != graph.hash:  # type: ignore
                product_atoms = opt_lst[-1]
                break
    if product_result is None or product_atoms is None:
        return _fail(
            OptimizationFailed(
                type="product",
                label=graph_label,
                max_steps=max(int(config.optimizer.steps), len(opt_lst)),
            ),
            dimer_lst,
            audit_cand=dimer_res.audit_candidate_hash,
        )

    conn_comp = product_result.connected_components
    assert len(conn_comp) >= 1, "Impossible !!!!"
    gas = None

    # ------------------------------------------------------------
    #       return/check if the product is not connected
    # ------------------------------------------------------------
    if len(conn_comp) >= 3:
        msg = f"The `product` is not connected ({len(conn_comp)} blocks)."
        return _fail(
            HelperException(msg, label=graph_label),
            dimer_lst,
            audit_cand=dimer_res.audit_candidate_hash,
        )
    elif len(conn_comp) == 2:
        if not allow_desorption:
            msg = "but desorption event is not allowed."
            msg = f"The `product` is not connected ({msg})."
            return _fail(
                HelperException(msg, label=graph_label),
                dimer_lst,
                audit_cand=dimer_res.audit_candidate_hash,
            )
        gas_z = product_result.numbers[conn_comp[1]]
        gas_r = product_result.positions[conn_comp[1]]
        gas_structure = Structure(numbers=gas_z, positions=gas_r)
        if not (allow_metal_element_in_gas or gas_structure.is_nonmetal):
            k_gas = gas_structure.symbols.get_chemical_formula("metal")
            msg = f"The second block of {k_gas} has metal atoms."
            return _fail(
                HelperException(msg, label=graph_label),
                dimer_lst,
                audit_cand=dimer_res.audit_candidate_hash,
            )

        # Split gas object from disconnected product, and optimize it
        gas_atoms = Atoms(numbers=gas_z, positions=gas_r)  # type: ignore
        gas_init = Gas.from_ase(gas_atoms, parse_bonds=config.bonds)  # type: ignore
        gas_key, _gas_complete = gas_init.get_key_for_metadata(), False
        if gas_lookup is not None:
            cached_gas = gas_lookup(gas_key)
            if cached_gas is not None:
                gas = cached_gas
                _gas_complete = True
        elif allow_network_read:
            try:
                network = ReactionNetwork.from_config(
                    config=config, remote_mode=True, restart=True
                )
                if network.contain_sysgraph(gas_key, "gas"):
                    _gas_complete = True
                    gas = network.read_sysgraph(gas_key, "gas")
                elif str(allow_desorption).lower() == "input":
                    raise NotImplementedError("Not implemented yet.")
            except Exception:
                pass
        if not _gas_complete:
            try:
                gas, _, _ = helper_optimization(
                    config=config,
                    graph=gas_init,
                    allow_hash_change=False,
                    raise_when_fail=True,
                    deep_copy=deep_copy,
                    run_vibration=eager_vib or lazy_vib,
                    **kwargs,
                )
                _gas_complete = True
            except Exception as e:
                msg = f"The gas({gas_init.smiles}) is not optimized. "
                msg += f"Fail reason: {str(e)}"
                return _fail(
                    HelperException(msg, label=graph_label),
                    dimer_lst,
                    audit_cand=dimer_res.audit_candidate_hash,
                )
        assert isinstance(gas, Gas), "Impossible !!!!"
        assert _gas_complete, "Impossible !!!!"

        assert isinstance(product_result, Cluster | System), "Impossible !!!!"
        try:
            if isinstance(product_result, Cluster):
                host_sub: Cluster | System = Cluster.select(
                    product_result, conn_comp[0]
                )
            else:
                keep_idx = np.asarray(conn_comp[0], dtype=int)
                host_atoms = product_result.to_ase(
                    exclude_energetics=True,
                    exclude_bond_attibutes=True,
                )[keep_idx]
                host_atoms.info.pop("is_outer", None)
                for field_name in ("is_fix", "is_adsorbate", "is_core"):
                    arr = getattr(product_result, field_name, None)
                    if arr is not None:
                        host_atoms.info[field_name] = np.asarray(arr)[keep_idx]
                host_sub = System.from_ase(
                    host_atoms,
                    parse_bonds=config.bonds,  # type: ignore
                    parse_atoms_is_outer_or_not=True,
                )
            product, _, _ = helper_optimization(
                config=config,
                graph=host_sub,
                allow_hash_change=True,
                raise_when_fail=True,
                deep_copy=deep_copy,
                run_vibration=False,
                **kwargs,
            )
            assert isinstance(product, Cluster | System), "Impossible !!!!"
        except Exception as e:
            key = product_result.get_key_for_metadata(use_positions_uuid=True)
            msg = f"The product({key}) is not optimized. Fail reason: {str(e)}"
            return _fail(
                HelperException(msg, label=graph_label),
                dimer_lst,
                audit_cand=dimer_res.audit_candidate_hash,
            )
        product_atoms = product.to_ase()
        product_result = product

    # ------------------------------------------------------------
    #       check the fixed bond change or not for product
    # ------------------------------------------------------------
    if product_result.hash == graph.hash:  # type: ignore
        key_r = graph.get_key_for_metadata(use_positions_uuid=True)
        key_p = product_result.get_key_for_metadata(use_positions_uuid=True)
        if key_r == key_p:
            return _fail(
                HelperException(
                    msg="product uuid is same as reactant",
                    label=graph_label,
                ),
                dimer_lst,
                audit_cand=dimer_res.audit_candidate_hash,
            )
    if not allow_fixed_bonds_change:
        break_bonds, make_bonds = graph.bond_difference(product_result)
        diff_bonds = np.asarray(break_bonds + make_bonds)
        if np.any(np.isin(diff_bonds, product_result.idx_fix)):
            kp = product_result.get_key_for_metadata()
            return _fail(
                HelperException(
                    msg="fixed bonds modified for product",
                    label=f"{graph_label}, P={kp}",
                ),
                dimer_lst,
                audit_cand=dimer_res.audit_candidate_hash,
            )

    # -----------------------------------------
    #  conservative pre-product-vib dedup check
    # -----------------------------------------
    if (
        bool(config.exploration.skip_product_vib_on_known)
        and known_events is not None
    ):
        # Populate electronic energy on P from cached optimization result.
        if product_result.energy is None and product_atoms.calc is not None:
            try:
                f_p = product_atoms.get_forces(apply_constraint=True)
                product_result = product_result.update_energetics(
                    energy=product_atoms.get_potential_energy(),
                    fmax=float(np.linalg.norm(f_p, axis=1).max()),
                    frequencies=None,
                    deep=deep_copy,
                )
            except Exception:
                pass
        prov_hash = _provisional_event_hash(
            r=graph,
            p=product_result,
            t=None if gas is not None else ts,
            g=gas,
            simplified_threshold=effective_simplified_threshold(config.event),
        )
        if prov_hash is not None and _matches_known_fingerprint(
            prov_hash,
            known_events,
            r=graph,
            p=product_result,
            t=None if gas is not None else ts,
            g=gas,
            energy_tol=float(config.exploration.pre_vib_energy_tol),
        ):
            return DimerComputeDetail(
                event_or_msg=None,
                graph_label=graph_label,
                trajectory=dimer_lst,
                cost_time=perf_counter() - start,
                matched_event_hash=prov_hash,
                is_pre_vib_old=True,
                early_angle_deg=dimer_res.early_angle_deg,
                audit_candidate_hash=dimer_res.audit_candidate_hash,
                pre_ts_vib_audit_candidate_hash=pre_ts_vib_audit_cand,
                n_force_calls=n_force_calls,
                ts_disp_flat=ts_disp_flat,
                ts_mode_flat=ts_mode_flat,
            )

    # -----------------------------------------
    # call vibration for product (and deferred TS if lazy_harmonic)
    # -----------------------------------------
    if base_vib_indices is None:
        product_vib_indices = None
    elif gas is not None:
        orig_to_new = {
            int(orig): new_i for new_i, orig in enumerate(conn_comp[0])
        }
        mapped = [
            orig_to_new[int(i)]
            for i in base_vib_indices
            if int(i) in orig_to_new
        ]
        product_vib_indices = np.asarray(mapped, dtype=int) if mapped else None
    else:
        product_vib_indices = base_vib_indices

    need_event_vib = eager_vib or lazy_vib
    try:
        if lazy_vib and graph.frequencies is None:
            with asetools._count_calculator_calls(calc) as r_vib_calls:
                graph, _ = __helper_vibration(
                    result_atoms=None,
                    result_label=graph_label,
                    deep_copy=deep_copy,
                    check_minima=True,
                    check_ts=False,
                    config=config,
                    start=start,
                    result=graph,
                    vib_indices=base_vib_indices,
                )
            n_force_calls += r_vib_calls[0]
        if lazy_vib and gas is None:
            with asetools._count_calculator_calls(calc) as ts_vib_calls:
                ts, _ = __helper_vibration(
                    result_atoms=dimer_res.final_atoms,
                    result_label=graph_label,
                    deep_copy=deep_copy,
                    check_minima=False,
                    check_ts=True,
                    config=config,
                    start=start,
                    result=ts,
                    vib_indices=base_vib_indices,
                )
            n_force_calls += ts_vib_calls[0]
        if need_event_vib:
            with asetools._count_calculator_calls(calc) as p_vib_calls:
                product_result, _ = __helper_vibration(
                    result_atoms=product_atoms,
                    result_label=graph_label,
                    result=product_result,
                    deep_copy=deep_copy,
                    check_minima=True,
                    check_ts=False,
                    config=config,
                    start=start,
                    vib_indices=product_vib_indices,
                )
            n_force_calls += p_vib_calls[0]
        else:
            p_energy, p_fmax = _extract_cached_energy_and_fmax(
                product_atoms, calc
            )
            product_result = product_result.update_energetics(
                energy=p_energy,
                fmax=p_fmax,
                frequencies=None,
                deep=deep_copy,
            )
        rxn: Reaction | Desorption
        if gas is None:
            rxn = Reaction(
                R=graph,
                P=product_result,
                T=ts,
                check_frequency=need_event_vib,
            )
        else:
            rxn = Desorption(
                R=graph,
                P=product_result,
                G=gas,
                check_frequency=need_event_vib,
            )
        pmode = str(getattr(config.event, "prefactor_mode", "harmonic_tst"))
        outward_ea: float | None = None
        try:
            ea_val = float(
                rxn.get_Ea(
                    float(config.event.temperature),
                    prefactor_mode=pmode,
                )
            )
            if np.isfinite(ea_val):
                outward_ea = ea_val
        except Exception:
            outward_ea = None

        already_simplified = False
        eff_thresh = effective_simplified_threshold(config.event)
        if simplify_in_worker and eff_thresh > 0:
            rxn = rxn.simplify(
                env_radius=eff_thresh,
            )
            already_simplified = True
        return DimerComputeDetail(
            event_or_msg=rxn,
            graph_label=graph_label,
            trajectory=dimer_lst,
            cost_time=perf_counter() - start,
            ea_ev=outward_ea,
            early_angle_deg=dimer_res.early_angle_deg,
            audit_candidate_hash=dimer_res.audit_candidate_hash,
            pre_ts_vib_audit_candidate_hash=pre_ts_vib_audit_cand,
            already_simplified=already_simplified,
            n_force_calls=n_force_calls,
            ts_disp_flat=ts_disp_flat,
            ts_mode_flat=ts_mode_flat,
        )
    except Exception as e:
        return _fail(e, dimer_lst, audit_cand=dimer_res.audit_candidate_hash)


def helper_dimer(
    config: Config,
    graph: Cluster | System | SysGraph,
    *,
    graph_label: Any | None = None,
    allow_fixed_bonds_change: bool = False,
    allow_desorption: bool | Literal["all", "input"] = "all",
    allow_metal_element_in_gas: bool = False,
    displacement: np.ndarray | None = None,
    raise_when_fail: bool = False,
    deep_copy: bool = True,
    gas_lookup: Callable[[str], Gas | None] | None = None,
    allow_network_read: bool = True,
    **kwargs,
) -> tuple[Reaction | Desorption | str, tuple[Any, list[Atoms]], float, str]:
    """Dimer search for transition state (backward-compatible 4-tuple API)."""
    detail = helper_dimer_detailed(
        config=config,
        graph=graph,
        graph_label=graph_label,
        allow_fixed_bonds_change=allow_fixed_bonds_change,
        allow_desorption=allow_desorption,
        allow_metal_element_in_gas=allow_metal_element_in_gas,
        displacement=displacement,
        raise_when_fail=raise_when_fail,
        deep_copy=deep_copy,
        gas_lookup=gas_lookup,
        allow_network_read=allow_network_read,
        **kwargs,
    )
    val: Reaction | Desorption | str
    if detail.event_or_msg is not None:
        val = detail.event_or_msg
    else:
        val = f"pre-matched:{detail.matched_event_hash}"
    return (
        val,
        (detail.graph_label, detail.trajectory),
        detail.cost_time,
        "dimer",
    )


def helper_neb(
    config: Config,
    graph: Cluster | System,
    intermediate_atoms: Atoms,
    final_atoms: Atoms,
    *,
    graph_label: Any | None = None,
    allow_fixed_bonds_change: bool = False,
    nimages: int = 5,
    raise_when_fail: bool = False,
    deep_copy: bool = True,
    **kwargs,
) -> tuple[Reaction | str, tuple[Any, list[Atoms]], float, str]:
    """NEB search for transition state of a bulk candidate path.

    The candidate path comes from
    `rxnetgen.utils.aseqhull.get_voronoi_candidates`: the initial state is
    the input `graph`, while the `intermediate_atoms` and the `final_atoms`
    are the two states of one Voronoi edge.  The band therefore goes
    `graph -> intermediate -> final`, and the intermediate state is used as
    the (unrelaxed) waypoint of the band.

    Parameters:
        config: The configuration object.
        graph: The graph which the candidate path belongs to
            (i.e. the initial state of the path).
        intermediate_atoms: The intermediate state of the band.
        final_atoms: The final state of the band.
        graph_label: The label of the graph.
        allow_fixed_bonds_change: Whether to
            allow the fixed bonds change after NEB.
        nimages: The number of images of the NEB band (must be >= 3).
        raise_when_fail: Whether to raise exception when failed.
        deep_copy: Whether to deep copy the optimized graph.

    Raises:
        OptimizationFailed: If the NEB failed.
        CheckVibrationFailed: If the check of vibration failed.
        HelperException: If the reactant/product is invalid.

    Returns:
        the reaction object,
        tuple of (graph_id and NEB trajectory),
        the time cost in seconds,
        and the result type.
    """
    result_type: str = "neb"
    start = perf_counter()
    if graph_label is None:
        graph_label = graph.get_key_for_metadata()
    calc: Calculator = get_calculator(config)
    # the initial state is the input graph itself
    initial_atoms: Atoms = graph.to_ase(
        exclude_bond_attibutes=True,
        exclude_energetics=True,
    ).copy()

    def fail(e: Exception) -> tuple[str, tuple[Any, list[Atoms]], float, str]:
        if raise_when_fail:
            raise e
        return (
            str(e),
            (graph_label, neb_lst),
            perf_counter() - start,
            result_type,
        )

    # -----------------------------------------
    #       call NEB for TS search
    # -----------------------------------------
    neb_lst: list[Atoms] = []
    keep_traj = bool(
        getattr(config, "debug", False)
        or getattr(config.exploration, "record_trajectories", False)
    )
    initial_opt = (
        graph.energy is not None
        and graph.fmax is not None
        and float(graph.fmax) <= float(config.event.max_force)
    )
    try:
        neb_lst, coveraged = asetools.call_neb(
            atoms=initial_atoms,
            calc=calc,
            final_atoms=final_atoms.copy(),
            intermediate_atoms=intermediate_atoms.copy(),
            nimages=int(nimages),
            max_steps=int(config.optimizer.steps),
            fmax=float(config.event.max_force),
            calc_factory=lambda: hydra_parse(config.calculator, Calculator),  # type: ignore
            calculators=get_neb_calculators(config, int(nimages)),
            initial_optimized=initial_opt,
            record_trajectory=keep_traj,
            **kwargs,
        )
    except Exception as e:
        return fail(e)

    # one band (i.e. `nimages` atoms objects) is recorded per NEB step,
    # so the last `nimages` records are the converged band.
    band: list[Atoms] = neb_lst[-int(nimages) :]
    if len(band) != int(nimages):
        e = HelperException(msg="the NEB band is incomplete", label=graph_label)
        return fail(e)
    last_pos: np.ndarray = band[-1].get_positions()
    if np.any(np.isinf(last_pos)) or np.any(np.isnan(last_pos)):
        return fail(ValueError("NEB failed, positions contain inf/nan."))
    if not coveraged:
        e = OptimizationFailed(
            type="neb",
            max_steps=max(int(config.optimizer.steps), len(neb_lst)),
            label=graph_label,
        )
        return fail(e)

    # -----------------------------------------
    #    get the reactant, transition state & product
    # -----------------------------------------
    # the highest-energy interior image is taken as the transition state
    energies: np.ndarray = np.asarray([i.get_potential_energy() for i in band])
    idx_ts: int = int(np.argmax(energies[1:-1])) + 1
    try:
        # the initial state of the band is the input graph, so the (already
        # checked) graph is used as the reactant for free.
        reactant: Cluster | System = graph
        ts = graph.update_geometry(
            new_positions=band[idx_ts].positions,
            parse_bonds=config.bonds,  # type: ignore
            deep=deep_copy,
        )
        product = graph.update_geometry(
            new_positions=band[-1].positions,
            parse_bonds=config.bonds,  # type: ignore
            deep=deep_copy,
        )
    except Exception as e:
        return fail(e)

    # -----------------------------------------
    #    check the reactant/product & fixed bonds
    # -----------------------------------------
    if reactant.hash == product.hash:
        key_r = reactant.get_key_for_metadata(use_positions_uuid=True)
        key_p = product.get_key_for_metadata(use_positions_uuid=True)
        if key_r == key_p:
            e = HelperException(
                msg="product uuid is same as reactant",
                label=graph_label,
            )
            return fail(e)
    if not allow_fixed_bonds_change:
        break_bonds, make_bonds = graph.bond_difference(product)
        diff_bonds = np.asarray(break_bonds + make_bonds)
        if np.any(np.isin(diff_bonds, graph.idx_fix)):
            kp = product.get_key_for_metadata()
            e = HelperException(
                msg="fixed bonds modified for product",
                label=f"{graph_label}, P={kp}",
            )
            return fail(e)

    # -----------------------------------------
    #       analyze frequencies & check
    # -----------------------------------------
    neb_need_vib = event_requires_vibration(
        config.event
    ) or event_uses_lazy_vibration(config.event)
    neb_vib_indices = compute_vib_indices(
        graph,
        vib_mode=str(getattr(config.event, "vib_mode", "all")),
        vib_radius=float(getattr(config.event, "vib_radius", -1.0)),
    )
    if neb_need_vib:
        try:
            ts, _ = __helper_vibration(
                result_atoms=band[idx_ts],
                result_label=graph_label,
                deep_copy=deep_copy,
                check_minima=False,
                check_ts=True,
                config=config,
                start=start,
                result=ts,
                vib_indices=neb_vib_indices,
            )
        except Exception as e:
            return fail(e)
        try:
            product, _ = __helper_vibration(
                result_atoms=band[-1],
                result_label=graph_label,
                result=product,
                deep_copy=deep_copy,
                check_minima=True,
                check_ts=False,
                config=config,
                start=start,
                vib_indices=neb_vib_indices,
            )
        except Exception as e:
            return fail(e)
    else:
        ts_e, ts_f = _extract_cached_energy_and_fmax(band[idx_ts], calc)
        ts = ts.update_energetics(
            energy=ts_e, fmax=ts_f, frequencies=None, deep=deep_copy
        )
        p_e, p_f = _extract_cached_energy_and_fmax(band[-1], calc)
        product = product.update_energetics(
            energy=p_e, fmax=p_f, frequencies=None, deep=deep_copy
        )

    try:
        rxn = Reaction(
            R=reactant,
            P=product,
            T=ts,
            check_frequency=neb_need_vib,
        )
    except Exception as e:
        return fail(e)
    return (
        rxn,
        (graph_label, neb_lst),
        perf_counter() - start,
        result_type,
    )


def helper_adsorption_detailed(
    gas: Gas,
    config: Config,
    graph: Cluster | System | SysGraph,
    *,
    irun: int | None = None,
    initial_atoms: Atoms | None = None,
    adsorbate_atoms: Atoms | None = None,
    core: np.ndarray | list[int] | None = None,
    allow_fixed_atoms_adsorption: bool = False,
    graph_label: Any | None = None,
    raise_when_fail: bool = False,
    deep_copy: bool = True,
    known_events: Mapping[str, KnownEventFingerprint] | None = None,
    simplify_in_worker: bool = False,
    **kwargs,
) -> AdsorptionComputeDetail:
    """Adsorption search with optional pre-product-vib dedup & simplify."""
    start = perf_counter()
    if graph_label is None:
        graph_label = graph.get_key_for_metadata()
        graph_label += f"_{gas.get_key_for_metadata()}"

    if adsorbate_atoms is not None:
        ads_only = adsorbate_atoms
    else:
        if initial_atoms is None:
            eff_core = (
                np.unique(np.asarray(core, dtype=int))
                if core is not None
                else np.unique(graph.idx_core)
            )
            assert len(eff_core) > 0, "graph must have core"
            adsorption_helper = Helper(
                atoms=graph.to_ase(
                    exclude_bond_attibutes=True,
                    exclude_energetics=True,
                ).copy(),
                adsorbate=gas,
                core=eff_core,
                nfibonacci=int(config.exploration.nfibonacci),
                use_direct=True,
                use_raw=True,
            )
            if irun is None:
                irun = np.random.randint(0, adsorption_helper.nrun)
            initial_atoms = adsorption_helper.__call__(irun=irun)
        assert isinstance(initial_atoms, Atoms), "Impossible !"
        ads_only = Atoms(
            numbers=initial_atoms.numbers[graph.natoms :],
            positions=initial_atoms.positions[graph.natoms :],
        )
    init_graph = graph.update_adsorption(
        ads_only,
        parse_bonds=config.bonds,  # type: ignore
        **kwargs,
    )

    use_pre_vib_dedup = (
        bool(config.exploration.skip_product_vib_on_known)
        and known_events is not None
    )
    base_ads_vib = compute_vib_indices(
        graph,
        vib_mode=str(getattr(config.event, "vib_mode", "all")),
        vib_radius=float(getattr(config.event, "vib_radius", -1.0)),
    )
    ads_p_vib = (
        np.concatenate(
            [
                base_ads_vib,
                np.arange(len(graph), len(init_graph), dtype=int),
            ]
        )
        if base_ads_vib is not None
        else None
    )

    product_result, (_, lst), _ = helper_optimization(
        config=config,
        graph=init_graph,
        **(
            kwargs
            | dict(
                graph_label=graph_label,
                allow_hash_change=True,
                raise_when_fail=False,
                deep_copy=deep_copy,
                run_vibration=False,
            )
        ),
    )
    if isinstance(product_result, str):
        e = HelperException(msg=product_result, label=graph_label)
        if raise_when_fail:
            raise e
        return AdsorptionComputeDetail(
            event_or_msg=str(e),
            graph_label=graph_label,
            trajectory=lst,
            cost_time=perf_counter() - start,
        )

    if not allow_fixed_atoms_adsorption:
        break_bonds, make_bonds = graph.bond_difference(product_result)
        diff_bonds = np.asarray(break_bonds + make_bonds)
        if np.any(np.isin(diff_bonds, product_result.idx_fix)):
            kp = product_result.get_key_for_metadata()
            e = HelperException(
                msg="fixed bonds modified for product",
                label=f"{graph_label}, P={kp}",
            )
            if raise_when_fail:
                raise e
            return AdsorptionComputeDetail(
                event_or_msg=str(e),
                graph_label=graph_label,
                trajectory=lst,
                cost_time=perf_counter() - start,
            )

    if use_pre_vib_dedup and known_events is not None:
        prov_hash = _provisional_event_hash(
            r=graph,
            p=product_result,
            t=None,
            g=gas,
            simplified_threshold=effective_simplified_threshold(config.event),
        )
        if prov_hash is not None and _matches_known_fingerprint(
            prov_hash,
            known_events,
            r=graph,
            p=product_result,
            t=None,
            g=gas,
            energy_tol=float(config.exploration.pre_vib_energy_tol),
        ):
            return AdsorptionComputeDetail(
                event_or_msg=None,
                graph_label=graph_label,
                trajectory=lst,
                cost_time=perf_counter() - start,
                matched_event_hash=prov_hash,
                is_pre_vib_old=True,
            )
    ads_need_vib = event_requires_vibration(
        config.event
    ) or event_uses_lazy_vibration(config.event)
    if ads_need_vib:
        try:
            product_result, _ = __helper_vibration(
                result_atoms=lst[-1],
                result_label=graph_label,
                result=product_result,
                deep_copy=deep_copy,
                check_minima=True,
                check_ts=False,
                config=config,
                start=start,
                vib_indices=ads_p_vib,
            )
        except Exception as e:
            if raise_when_fail:
                raise e
            return AdsorptionComputeDetail(
                event_or_msg=str(e),
                graph_label=graph_label,
                trajectory=lst,
                cost_time=perf_counter() - start,
            )
    else:
        calc = get_calculator(config)
        p_e, p_f = _extract_cached_energy_and_fmax(lst[-1], calc)
        product_result = product_result.update_energetics(
            energy=p_e, fmax=p_f, frequencies=None, deep=deep_copy
        )

    try:
        rxn = Adsorption(
            R=graph,
            P=product_result,
            G=gas,
            check_frequency=ads_need_vib,
        )
        already_simplified = False
        eff_thresh = effective_simplified_threshold(config.event)
        if simplify_in_worker and eff_thresh > 0:
            rxn = rxn.simplify(
                env_radius=eff_thresh,
            )
            already_simplified = True
    except Exception as e:
        if raise_when_fail:
            raise e
        return AdsorptionComputeDetail(
            event_or_msg=str(e),
            graph_label=graph_label,
            trajectory=lst,
            cost_time=perf_counter() - start,
        )
    return AdsorptionComputeDetail(
        event_or_msg=rxn,
        graph_label=graph_label,
        trajectory=lst,
        cost_time=perf_counter() - start,
        already_simplified=already_simplified,
    )


def helper_adsorption(
    gas: Gas,
    config: Config,
    graph: Cluster | System | SysGraph,
    *,
    irun: int | None = None,
    initial_atoms: Atoms | None = None,
    allow_fixed_atoms_adsorption: bool = False,
    graph_label: Any | None = None,
    raise_when_fail: bool = False,
    deep_copy: bool = True,
    **kwargs,
) -> tuple[Adsorption | str, tuple[Any, list[Atoms]], float, str]:
    """Helper function for adsorption process."""
    detail = helper_adsorption_detailed(
        gas=gas,
        config=config,
        graph=graph,
        irun=irun,
        initial_atoms=initial_atoms,
        allow_fixed_atoms_adsorption=allow_fixed_atoms_adsorption,
        graph_label=graph_label,
        raise_when_fail=raise_when_fail,
        deep_copy=deep_copy,
        **kwargs,
    )
    val: Adsorption | str
    if detail.event_or_msg is not None:
        val = detail.event_or_msg
    else:
        val = f"pre-matched:{detail.matched_event_hash}"
    return (
        val,
        (detail.graph_label, detail.trajectory),
        detail.cost_time,
        "adsorption",
    )


def _geometry_settings(config: Config) -> tuple[float, bool, int]:
    geometry = config.geometry
    return (
        float(geometry.tolerance),
        bool(geometry.allow_reflection),
        int(geometry.max_branches),
    )


def _tolerance_for_cluster(
    config: Config,
    network: ReactionNetwork,
    cluster_key: str,
) -> float:
    tolerance, _, _ = _geometry_settings(config)
    if tolerance <= 0:
        return 0.0
    return min(
        tolerance,
        network.equivalence.get_delta(cluster_key, default=tolerance),
    )


def record_reconstruction(
    config: Config,
    network: ReactionNetwork,
    for_cluster: str,
    rmsd: float,
    n_atoms: int,
    *,
    persist: bool = True,
) -> tuple[bool, float, float]:
    """Record an L3a reconstruction check and optionally halve delta.

    Returns:
        ``(success, delta, limit)``.  When tolerance is disabled or the
        check is turned off, returns ``(True, 0.0, inf)``.
    """
    geometry = config.geometry
    if not bool(geometry.reconstruction_check):
        return True, 0.0, float("inf")
    tolerance = float(geometry.tolerance)
    if tolerance <= 0:
        return True, 0.0, float("inf")
    delta = min(
        tolerance,
        network.equivalence.get_delta(for_cluster, default=tolerance),
    )
    limit = delta / float(np.sqrt(max(int(n_atoms), 1)))
    if rmsd > limit:
        network.equivalence.record_failure(for_cluster, default=tolerance)
        if bool(geometry.delta_halving):
            network.equivalence.halve(for_cluster, default=tolerance)
        if persist:
            network.persistence_equivalence()
        return False, delta, limit
    network.equivalence.record_attempt(for_cluster, default=tolerance)
    if persist:
        network.persistence_equivalence()
    return True, delta, limit


@dc.dataclass(frozen=True)
class SystemMatchSignature:
    """Fast zero-false-negative pre-filter signature for a ``System``."""

    natoms: int
    elem_counts: dict[int, int]
    color_counts: dict[str, int] | None
    nbonds: int
    graph_hash: str | None = None


def system_match_signature(system: System) -> SystemMatchSignature | None:
    """Compute element/color multiset, bond count & hash for ``system`` once."""
    numbers = getattr(system, "numbers", None)
    if numbers is None:
        return None
    elem_counts = Counter(int(z) for z in numbers)
    raw_colors = getattr(system, "_BondGraph__COLOR", None)
    color_counts = (
        Counter(str(c) for c in raw_colors) if raw_colors is not None else None
    )
    pair = getattr(system, "pair", None)
    nbonds = len(pair) if pair is not None else 0
    graph_hash = getattr(system, "hash", None)
    return SystemMatchSignature(
        natoms=int(len(numbers)),
        elem_counts=dict(elem_counts),
        color_counts=dict(color_counts) if color_counts is not None else None,
        nbonds=int(nbonds),
        graph_hash=str(graph_hash) if graph_hash is not None else None,
    )


def pattern_can_match_system(
    sys_sig: SystemMatchSignature | None,
    pattern: SysGraph,
    tolerance: float = 0.0,
    reuse_mode: str = "subgraph",
) -> bool:
    """Zero-false-negative pre-filter before subgraph or full-graph matching.

    Checks necessary multiset conditions valid under both exact (``tol == 0``)
    and tolerant ITLEE (``tol > 0``) matching so impossible patterns are
    rejected in microseconds without invoking igraph.
    """
    if sys_sig is None:
        return True
    pat_numbers = getattr(pattern, "numbers", None)
    if pat_numbers is None:
        return True
    mode = str(reuse_mode).lower()
    if mode == "graph":
        if int(len(pat_numbers)) != sys_sig.natoms:
            return False
        if Counter(int(x) for x in pat_numbers) != sys_sig.elem_counts:
            return False
        if float(tolerance) <= 0.0:
            pat_pair = getattr(pattern, "pair", None)
            if pat_pair is not None and len(pat_pair) != sys_sig.nbonds:
                return False
            pat_hash = getattr(pattern, "hash", None)
            if (
                sys_sig.graph_hash is not None
                and pat_hash is not None
                and str(pat_hash) != sys_sig.graph_hash
            ):
                return False
            pat_colors = getattr(pattern, "_BondGraph__COLOR", None)
            if pat_colors is not None and sys_sig.color_counts is not None:
                if Counter(str(c) for c in pat_colors) != sys_sig.color_counts:
                    return False
        return True

    if int(len(pat_numbers)) > sys_sig.natoms:
        return False
    for z, cnt in Counter(int(x) for x in pat_numbers).items():
        if sys_sig.elem_counts.get(z, 0) < cnt:
            return False
    if float(tolerance) <= 0.0:
        pat_pair = getattr(pattern, "pair", None)
        if pat_pair is not None and len(pat_pair) > sys_sig.nbonds:
            return False
        pat_colors = getattr(pattern, "_BondGraph__COLOR", None)
        if pat_colors is not None and sys_sig.color_counts is not None:
            for col, cnt in Counter(str(c) for c in pat_colors).items():
                if sys_sig.color_counts.get(col, 0) < cnt:
                    return False
    return True


def _match_graph_isomorphism(
    config: Config,
    system: System,
    pattern: SysGraph,
    *,
    tolerance: float = 0.0,
) -> np.ndarray | None:
    """Match ``pattern`` against ``system`` via full-graph isomorphism."""
    if len(system) != len(pattern):
        return None
    _, allow_reflection, max_branches = _geometry_settings(config)
    if float(tolerance) <= 0.0:
        return graph_isomorphism_match(system, pattern)

    # Tolerant full-graph matching: try exact VF2 first (preserving all
    # symmetry-equivalent automorphisms), filter by L2 tolerance if
    # non-periodic, and fall back to ITLEE point-cloud equivalence.
    exact = graph_isomorphism_match(system, pattern)
    if exact is not None:
        if system.is_periodic or pattern.is_periodic:
            return exact
        from graphatoms.geometry.rotation import kabsch

        pos_pat = pattern.positions
        pos_sys = system.positions
        n_atoms = len(pattern)
        valid_rows: list[np.ndarray] = []
        for row in exact:
            inv_map = np.empty(n_atoms, dtype=int)
            inv_map[row] = np.arange(n_atoms, dtype=int)
            _, _, rmsd = kabsch(A=pos_pat, B=pos_sys[inv_map])
            if (
                float(rmsd) * float(np.sqrt(n_atoms))
                <= float(tolerance) + 1e-12
            ):
                valid_rows.append(row)
        if valid_rows:
            return np.asarray(valid_rows, dtype=int)

    if system.is_periodic or pattern.is_periodic:
        return None
    itlee_res = pattern.get_itlee_equiv(
        system,
        tolerance=float(tolerance),
        allow_reflection=allow_reflection,
        max_branches=max_branches,
    )
    if itlee_res is None:
        return None
    perm = np.asarray(itlee_res.permutation, dtype=int)
    matched = np.empty(len(system), dtype=int)
    matched[perm] = np.arange(len(pattern), dtype=int)
    return matched.reshape(1, -1)


def _reuse_mode_from_config(config: Any) -> str:
    """Safely extract ``event.reuse_mode`` (defaults to ``'subgraph'``)."""
    event_cfg = getattr(config, "event", None)
    return str(getattr(event_cfg, "reuse_mode", "subgraph")).lower()


def _match_pattern(
    config: Config,
    system: System,
    pattern: SysGraph,
    *,
    tolerance: float = 0.0,
) -> np.ndarray | None:
    """Dispatch pattern matching according to ``config.event.reuse_mode``."""
    reuse_mode = _reuse_mode_from_config(config)
    check_induced = getattr(pattern, "check_induced_graph", None)
    if reuse_mode == "graph" or (
        callable(check_induced) and not check_induced()
    ):
        return _match_graph_isomorphism(
            config, system, pattern, tolerance=tolerance
        )
    _, allow_reflection, max_branches = _geometry_settings(config)
    result = system.get_match_mode(  # type: ignore
        pattern=pattern,
        algorithm="lad",
        return_match_target=True,
        only_number_color=False,
        only_count=False,
        tolerance=tolerance if tolerance > 0 else None,
        other_tolerance=tolerance if tolerance > 0 else None,
        allow_reflection=allow_reflection,
        max_branches=max_branches,
    )
    assert not isinstance(result, int)
    return result


def compute_bkl_nmatched_override(
    network: ReactionNetwork,
    matching_dct: Mapping[tuple[str, bool], np.ndarray],
    reuse_mode: str = "subgraph",
) -> dict[tuple[str, bool], int] | None:
    """Compute per-event site multiplicity overrides for ``reuse_mode='graph'``.

    Returns ``None`` in ``'subgraph'`` mode so :meth:`MetaData.bkl_solver`
    keeps its legacy ``matchmode2nmatch`` behaviour unchanged.
    """
    if str(reuse_mode).lower() != "graph":
        return None
    out: dict[tuple[str, bool], int] = {}
    for (rxn_key, is_forward), mm in matching_dct.items():
        _, payload = network.read_event_for_apply(rxn_key)
        eff = payload if is_forward else payload.reversed
        moved = moved_reactant_atoms(r=eff.R, p=eff.P, g=eff.G)
        out[(rxn_key, is_forward)] = count_distinct_graph_matches(mm, moved)
    return out


def compute_match(
    config: Config,
    system: System,
    rxn_is_forward: bool,
    rxn_key: str,
    pattern: SysGraph,
    tolerance: float = 0.0,
    sys_sig: SystemMatchSignature | None = None,
) -> tuple[str, bool, np.ndarray | None]:
    """Match a system against a pre-read reaction pattern.

    `tolerance` is the per-cluster ITLEE delta (0 disables tolerant
    matching); callers resolve it so that local and Ray paths agree.
    """
    reuse_mode = _reuse_mode_from_config(config)
    sig = sys_sig if sys_sig is not None else system_match_signature(system)
    if not pattern_can_match_system(
        sig, pattern, tolerance=tolerance, reuse_mode=reuse_mode
    ):
        return rxn_key, rxn_is_forward, None
    result = _match_pattern(config, system, pattern, tolerance=tolerance)
    return rxn_key, rxn_is_forward, result


def compute_match_unique_chunk(
    config: Config | None,
    system: System,
    unique_specs: Sequence[tuple[str, float]],
    pattern_store: Mapping[str, SysGraph],
) -> list[tuple[str, float, np.ndarray | None]]:
    """Match deduplicated ``(pat_key, tolerance)`` pairs against ``system``."""
    cfg = resolve_worker_config(config)
    sys_sig = system_match_signature(system)
    out: list[tuple[str, float, np.ndarray | None]] = []
    for pat_key, tol in unique_specs:
        pattern = pattern_store[pat_key]
        _, _, res = compute_match(
            config=cfg,
            system=system,
            rxn_is_forward=True,
            rxn_key=pat_key,
            pattern=pattern,
            tolerance=tol,
            sys_sig=sys_sig,
        )
        out.append((pat_key, tol, res))
    return out


def compute_apply(
    config: Config,
    system: System | Atoms,
    rxn_key: str,
    forward: bool,
    match_mode: np.ndarray | None,
    rxn: EventBase | ApplyPayload,
    raise_when_fail: bool = True,
    tolerance: float = 0.0,
    sys_sig: SystemMatchSignature | None = None,
) -> tuple[str, bool, Atoms | str, float]:
    """Apply a pre-read reaction (or TS-free ``ApplyPayload``) to a system.

    When `match_mode` is None and `tolerance > 0`, a tolerant graph match
    is performed first; see `compute_match` for `tolerance`.
    """
    if not forward:
        rxn = rxn.reversed
    reuse_mode = _reuse_mode_from_config(config)
    try:
        if match_mode is None:
            if isinstance(system, System):
                sig = (
                    sys_sig
                    if sys_sig is not None
                    else system_match_signature(system)
                )
                if not pattern_can_match_system(
                    sig, rxn.R, tolerance=tolerance, reuse_mode=reuse_mode
                ):
                    msg = (
                        "no tolerant graph match"
                        if tolerance > 0
                        else "no graph match"
                    )
                    if raise_when_fail:
                        raise ValueError(msg)
                    return rxn_key, forward, msg, np.inf
                if tolerance > 0 or reuse_mode == "graph":
                    match_mode = _match_pattern(
                        config, system, rxn.R, tolerance=tolerance
                    )
                    if match_mode is None:
                        msg = (
                            "no tolerant graph match"
                            if tolerance > 0
                            else "no graph match"
                        )
                        if tolerance > 0 or not raise_when_fail:
                            return rxn_key, forward, msg, np.inf
                        raise ValueError(msg)
                else:
                    atoms, rmsd = rxn.apply(system)
                    return rxn_key, forward, atoms, rmsd
            else:
                atoms, rmsd = rxn.apply(system)
                return rxn_key, forward, atoms, rmsd
        atoms, rmsd = rxn.apply(system, matched_indxs=match_mode)
        return rxn_key, forward, atoms, rmsd
    except Exception as e:
        if raise_when_fail:
            raise e
        else:
            return rxn_key, forward, str(e), np.inf


def compute_apply_chunk(
    config: Config | None,
    system: System | Atoms,
    chunk_specs: Sequence[tuple[str, bool, np.ndarray | None]],
    event_store: Mapping[str, EventBase | ApplyPayload],
    tolerance_store: Mapping[str, float],
    *,
    raise_when_fail: bool = False,
    parse_new_system: bool = False,
) -> list[tuple[str, bool, Atoms | System | str, float]]:
    """Apply a chunk of reactions to ``system`` with local match reuse.

    When ``match_mode`` is ``None`` for multiple reactions sharing the exact
    same reactant pattern key and tolerance within this chunk, graph/subgraph
    matching is executed only once and reused across all of them.
    """
    cfg = resolve_worker_config(config)
    reuse_mode = _reuse_mode_from_config(cfg)
    sys_sig = (
        system_match_signature(system) if isinstance(system, System) else None
    )
    local_match_cache: dict[tuple[str, float], np.ndarray | None] = {}
    results: list[tuple[str, bool, Atoms | System | str, float]] = []

    for rxn_key, forward, match_mode in chunk_specs:
        ev = event_store[rxn_key]
        tol = float(tolerance_store.get(rxn_key, 0.0))
        eff_match = match_mode
        if eff_match is None and isinstance(system, System):
            pat = ev.R if forward else ev.P
            pat_key = pat.get_key_for_metadata(use_positions_uuid=True)
            cache_k = (pat_key, tol)
            if cache_k not in local_match_cache:
                if sys_sig is not None and not pattern_can_match_system(
                    sys_sig, pat, tolerance=tol, reuse_mode=reuse_mode
                ):
                    local_match_cache[cache_k] = None
                else:
                    local_match_cache[cache_k] = _match_pattern(
                        cfg, system, pat, tolerance=tol
                    )
            eff_match = local_match_cache[cache_k]
            if eff_match is None:
                msg = "no tolerant graph match" if tol > 0 else "no graph match"
                if raise_when_fail:
                    raise ValueError(msg)
                results.append((rxn_key, forward, msg, np.inf))
                continue

        rk, fwd, apply_res, rmsd = compute_apply(
            config=cfg,
            system=system,
            rxn_key=rxn_key,
            forward=forward,
            match_mode=eff_match,
            rxn=ev,
            raise_when_fail=raise_when_fail,
            tolerance=tol,
            sys_sig=sys_sig,
        )
        if parse_new_system and isinstance(apply_res, Atoms):
            parsed: Atoms | System = System.from_ase(
                apply_res,
                parse_bonds=cfg.bonds,  # type: ignore
                parse_atoms_is_outer_or_not=True,
            )
            results.append((rk, fwd, parsed, rmsd))
        else:
            results.append((rk, fwd, apply_res, rmsd))
    return results


def helper_match(
    config: Config,
    system: System,
    rxn_is_forward: bool,
    rxn_key: str,
) -> tuple[str, bool, np.ndarray | None]:
    """Helper function for matching process.

    Returns:
        1. the reaction key
        2. the reaction is forward or reversed
        3. the match result

    """
    network = ReactionNetwork.from_config(
        config=config, restart=True, remote_mode=True
    )
    info = network.read_event_info(rxn_key)
    pattern = network.read_sysgraph(
        info.key_r if rxn_is_forward else info.key_p,
        "minima",
        True,
    )
    return compute_match(
        config,
        system,
        rxn_is_forward,
        rxn_key,
        pattern,
        tolerance=_tolerance_for_cluster(config, network, info.for_cluster),
    )


def helper_apply(
    rxn_key: str,
    config: Config,
    system: System | Atoms,
    match_mode: np.ndarray | None,
    raise_when_fail: bool = True,
    forward: bool = True,
) -> tuple[str, bool, Atoms | str, float]:
    network = ReactionNetwork.from_config(
        config=config, restart=True, remote_mode=True
    )
    info = network.read_event_info(rxn_key)
    _, rxn = network.read_event(rxn_key)
    return compute_apply(
        config=config,
        system=system,
        rxn_key=rxn_key,
        forward=forward,
        match_mode=match_mode,
        rxn=rxn,
        raise_when_fail=raise_when_fail,
        tolerance=_tolerance_for_cluster(config, network, info.for_cluster),
    )
