"""Dimer/saddle transition-state search with IP-SPS and pre-vib dedup."""

from __future__ import annotations

from collections.abc import Callable, Mapping
import contextlib
import dataclasses as dc
from time import perf_counter
from typing import Any, Literal

import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator
from graphatoms.system import Cluster, Gas, SysGraph, System
from graphatoms.system.atoms import Structure

from rxnetgen.config import (
    Config,
    effective_simplified_threshold,
    effective_taw_ev,
    event_requires_vibration,
    event_uses_lazy_vibration,
)
from rxnetgen.network._attempt import (
    AttemptSpec,
    KnownEventFingerprint,
    compute_dimer_mask,
    compute_event_fingerprint,
    compute_vib_indices,
    generate_initial_displacement,
)
from rxnetgen.reaction import (
    Desorption,
    Reaction,
    compute_event_hash,
    simplify_rtgp_graphs,
)
from rxnetgen.utils import asetools
from rxnetgen.utils.asetools import DimerRunResult
from rxnetgen.utils.saddle_search import call_saddle_search

from ._calc_cache import _extract_cached_energy_and_fmax
from ._errors import HelperException, OptimizationFailed

__all__ = [
    "DimerComputeDetail",
    "_match_known_sp_for_pre_ts_vib",
    "_matches_known_fingerprint",
    "_orient_downhill_mode",
    "_provisional_event_hash",
    "helper_dimer",
    "helper_dimer_detailed",
]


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
    return not (
        fp.Ea_elec is not None
        and cand.Ea_elec is not None
        and abs(cand.Ea_elec - fp.Ea_elec) > energy_tol
    )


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


def _check_taw_high_barrier(
    config: Config,
    graph: SysGraph,
    attempt_spec: AttemptSpec | None,
    ts_e_cached: float | None,
) -> float | None:
    """Return ``ea_pes`` if TAW pre-screen prunes the saddle, else ``None``."""
    taw_ev, taw_buf_ev = effective_taw_ev(
        config.exploration,
        float(config.event.temperature),
    )
    if (
        taw_ev is None
        or attempt_spec is None
        or attempt_spec.min_ea_ev is None
        or graph.energy is None
        or ts_e_cached is None
    ):
        return None
    ea_pes = float(ts_e_cached) - float(graph.energy)
    zpe_margin = float(getattr(config.exploration, "taw_zpe_margin_ev", 0.25))
    limit = (
        float(attempt_spec.min_ea_ev)
        + float(taw_ev)
        + float(taw_buf_ev)
        + zpe_margin
    )
    return ea_pes if ea_pes > limit else None


def _quench_downhill_product(
    config: Config,
    graph: SysGraph,
    ts_final_atoms: Atoms,
    mode: np.ndarray,
    calc: Calculator,
    *,
    deep_copy: bool,
    record_trajectory: bool,
) -> tuple[SysGraph | None, Atoms | None, list[Atoms], int]:
    """Relax +/- kicks along ``mode`` until reaching a non-reactant graph."""
    opt_lst: list[Atoms] = []
    extra_calls = 0
    for sign in (1, -1):
        atoms_try = ts_final_atoms.copy()
        atoms_try.info.pop("hashes", None)
        atoms_try.positions += sign * mode
        try:
            with asetools._count_calculator_calls(calc) as fc:
                opt_lst, converged = asetools.call_optimization(
                    atoms=atoms_try,
                    calc=calc,
                    method=str(config.optimizer.method).upper(),
                    max_steps=int(config.optimizer.steps),
                    fmax=float(config.optimizer.fmax),
                    record_trajectory=record_trajectory,
                )
            extra_calls += fc[0]
        except Exception:
            converged = False
        if not converged:
            continue
        cand_p = graph.update_geometry(
            opt_lst[-1].positions,
            parse_bonds=config.bonds,  # type: ignore[arg-type]
            deep=deep_copy,
        )
        if cand_p.hash != graph.hash:
            return cand_p, opt_lst[-1], opt_lst, extra_calls
    return None, None, opt_lst, extra_calls


def _populate_cached_atoms_energetics(
    graph: SysGraph,
    atoms: Atoms,
    *,
    deep_copy: bool,
) -> SysGraph:
    """Populate electronic energy/fmax on ``graph`` from ``atoms.calc``."""
    if graph.energy is not None or atoms.calc is None:
        return graph
    with contextlib.suppress(Exception):
        forces = atoms.get_forces(apply_constraint=True)
        return graph.update_energetics(
            energy=atoms.get_potential_energy(),
            fmax=float(np.linalg.norm(forces, axis=1).max()),
            frequencies=None,
            deep=deep_copy,
        )
    return graph


def _try_pre_ts_vib_dedup(
    config: Config,
    graph: SysGraph,
    ts: SysGraph,
    dimer_res: DimerRunResult,
    mask: np.ndarray,
    pre_ts_disp_flat: np.ndarray,
    ts_e_cached: float | None,
    calc: Calculator,
    *,
    known_sps: tuple[list[str], np.ndarray, np.ndarray | None] | None,
    known_events: Mapping[str, KnownEventFingerprint] | None,
    pre_ts_vib_disabled: bool,
    audit_no_ip_sps: bool,
    allow_fixed_bonds_change: bool,
    deep_copy: bool,
    graph_label: Any,
    start: float,
    n_force_calls: int,
) -> tuple[DimerComputeDetail | None, str | None, int]:
    """Match known SP pre-TS-vib; return ``(hit, audit_hash, calls)``."""
    if not (
        bool(getattr(config.exploration, "skip_ts_vib_on_known_sp", False))
        and not pre_ts_vib_disabled
        and known_sps is not None
        and known_events is not None
        and dimer_res.curvature < 0.0
        and dimer_res.eigenmode is not None
    ):
        return None, None, 0

    dimer_mode_flat = (
        np.asarray(dimer_res.eigenmode, dtype=float)[mask].reshape(-1).copy()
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
    if cand_sp_hash is None:
        return None, None, 0
    if audit_no_ip_sps:
        return None, cand_sp_hash, 0

    fast_mode = _orient_downhill_mode(
        dimer_res.eigenmode,
        ts_positions=ts.positions,
        r_positions=graph.positions,
        idx_fix=graph.idx_fix,
        kick_step=float(config.exploration.downhill_kick_step),
    )
    if fast_mode is None:
        return None, None, 0

    fast_p, fast_p_atoms, _, extra_calls = _quench_downhill_product(
        config,
        graph,
        dimer_res.final_atoms,
        fast_mode,
        calc,
        deep_copy=deep_copy,
        record_trajectory=False,
    )
    if (
        fast_p is None
        or fast_p_atoms is None
        or len(fast_p.connected_components) != 1
    ):
        return None, None, extra_calls

    if not allow_fixed_bonds_change:
        bb, mb = graph.bond_difference(fast_p)
        if np.any(np.isin(np.asarray(bb + mb), fast_p.idx_fix)):
            return None, None, extra_calls

    fast_p = _populate_cached_atoms_energetics(
        fast_p, fast_p_atoms, deep_copy=deep_copy
    )
    ts_for_fp = (
        ts.update_energetics(
            energy=ts_e_cached,
            fmax=0.0,
            frequencies=None,
            deep=deep_copy,
        )
        if ts_e_cached is not None
        else ts
    )
    prov_h = _provisional_event_hash(
        r=graph,
        p=fast_p,
        t=ts_for_fp,
        g=None,
        simplified_threshold=effective_simplified_threshold(config.event),
    )
    if prov_h != cand_sp_hash or not _matches_known_fingerprint(
        prov_h,
        known_events,
        r=graph,
        p=fast_p,
        t=ts_for_fp,
        g=None,
        energy_tol=float(config.exploration.pre_vib_energy_tol),
    ):
        return None, None, extra_calls

    hit = DimerComputeDetail(
        event_or_msg=None,
        graph_label=graph_label,
        trajectory=dimer_res.trajectory,
        cost_time=perf_counter() - start,
        matched_event_hash=prov_h,
        is_pre_vib_old=True,
        is_pre_ts_vib_old=True,
        early_angle_deg=dimer_res.early_angle_deg,
        audit_candidate_hash=dimer_res.audit_candidate_hash,
        n_force_calls=n_force_calls + extra_calls,
        ts_disp_flat=pre_ts_disp_flat,
        ts_mode_flat=dimer_mode_flat,
    )
    return hit, None, extra_calls


def _evaluate_ts_vibrations_or_curvature(
    config: Config,
    ts: SysGraph,
    dimer_res: DimerRunResult,
    base_vib_indices: np.ndarray | None,
    calc: Calculator,
    ts_e_cached: float | None,
    ts_fmax_cached: float | None,
    *,
    eager_vib: bool,
    deep_copy: bool,
    graph_label: Any,
    start: float,
) -> tuple[SysGraph, np.ndarray, int]:
    """Run eager TS vibration or validate negative saddle curvature."""
    from rxnetgen.runner.common import _helper

    if eager_vib:
        with asetools._count_calculator_calls(calc) as vib_calls:
            ts_checked, vib_modes = _helper.__helper_vibration(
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
        return ts_checked, vib_modes[0], int(vib_calls[0])

    saddle_cfg = getattr(config, "saddle", None)
    min_ts_curv = float(getattr(saddle_cfg, "min_ts_curvature", 0.01))
    if (
        dimer_res.eigenmode is None
        or not np.isfinite(dimer_res.curvature)
        or float(dimer_res.curvature) >= -abs(min_ts_curv)
    ):
        raise HelperException(
            msg=(
                "TS curvature check failed without vibration "
                f"(curv={dimer_res.curvature:.4f}, "
                f"threshold=-{abs(min_ts_curv):.4f})"
            ),
            label=graph_label,
        )
    if ts_e_cached is None or ts_fmax_cached is None:
        ts_e_cached, ts_fmax_cached = _extract_cached_energy_and_fmax(
            dimer_res.final_atoms, calc
        )
    if float(ts_fmax_cached) > float(config.event.max_force):
        raise HelperException(
            msg=(
                f"TS fmax={ts_fmax_cached:.4f} exceeds "
                f"max_force={config.event.max_force}"
            ),
            label=graph_label,
        )
    ts_checked = ts.update_energetics(
        energy=float(ts_e_cached),
        fmax=float(ts_fmax_cached),
        frequencies=None,
        deep=deep_copy,
    )
    return ts_checked, np.asarray(dimer_res.eigenmode, dtype=float), 0


def _resolve_desorbed_gas(
    config: Config,
    gas_init: Gas,
    *,
    allow_desorption: bool | Literal["all", "input"],
    gas_lookup: Callable[[str], Gas | None] | None,
    allow_network_read: bool,
    deep_copy: bool,
    run_gas_vib: bool,
    graph_label: Any,
    extra_kwargs: dict[str, Any],
) -> Gas:
    """Resolve a desorbed ``Gas`` from cache/network or optimize it anew."""
    from rxnetgen.runner.common import _helper

    gas_key = gas_init.get_key_for_metadata()
    if gas_lookup is not None:
        cached_gas = gas_lookup(gas_key)
        if cached_gas is not None:
            return cached_gas
        if str(allow_desorption).lower() == "input":
            raise HelperException(
                (
                    f"Desorbed gas {gas_init.smiles} ({gas_key}) is not "
                    "in the input gas pool (allow_desorption='input')."
                ),
                label=graph_label,
            )
    elif allow_network_read:
        try:
            network = _helper.ReactionNetwork.from_config(
                config=config, remote_mode=True, restart=True
            )
        except Exception:
            network = None
        if network is not None:
            if network.contain_sysgraph(gas_key, "gas"):
                found = network.read_sysgraph(gas_key, "gas")
                if isinstance(found, Gas):
                    return found
            elif str(allow_desorption).lower() == "input":
                raise HelperException(
                    (
                        f"Desorbed gas {gas_init.smiles} ({gas_key}) is not "
                        "in the input gas pool (allow_desorption='input')."
                    ),
                    label=graph_label,
                )
    elif str(allow_desorption).lower() == "input":
        raise HelperException(
            (
                f"Desorbed gas {gas_init.smiles} ({gas_key}) is not "
                "in the input gas pool (allow_desorption='input')."
            ),
            label=graph_label,
        )

    try:
        gas_opt, _, _ = _helper.helper_optimization(
            config=config,
            graph=gas_init,
            allow_hash_change=False,
            raise_when_fail=True,
            deep_copy=deep_copy,
            run_vibration=run_gas_vib,
            **extra_kwargs,
        )
    except Exception as exc:
        msg = f"The gas({gas_init.smiles}) is not optimized. Fail reason: {exc}"
        raise HelperException(msg, label=graph_label) from exc
    if not isinstance(gas_opt, Gas):
        raise HelperException(
            f"Optimized gas({gas_init.smiles}) returned unexpected type.",
            label=graph_label,
        )
    return gas_opt


def _split_disconnected_product(
    config: Config,
    product_result: SysGraph,
    product_atoms: Atoms,
    *,
    allow_desorption: bool | Literal["all", "input"],
    allow_metal_element_in_gas: bool,
    gas_lookup: Callable[[str], Gas | None] | None,
    allow_network_read: bool,
    deep_copy: bool,
    run_gas_vib: bool,
    graph_label: Any,
    extra_kwargs: dict[str, Any],
) -> tuple[SysGraph, Atoms, Gas | None, list[np.ndarray]]:
    """Handle 1-block reaction vs 2-block desorption product splits."""
    from rxnetgen.runner.common import _helper

    conn_comp = product_result.connected_components
    if len(conn_comp) == 1:
        return product_result, product_atoms, None, conn_comp
    if len(conn_comp) >= 3:
        msg = f"The `product` is not connected ({len(conn_comp)} blocks)."
        raise HelperException(msg, label=graph_label)
    if not allow_desorption:
        msg = (
            "The `product` is not connected "
            "(but desorption event is not allowed)."
        )
        raise HelperException(msg, label=graph_label)

    gas_z = product_result.numbers[conn_comp[1]]
    gas_r = product_result.positions[conn_comp[1]]
    gas_structure = Structure(numbers=gas_z, positions=gas_r)
    if not (allow_metal_element_in_gas or gas_structure.is_nonmetal):
        k_gas = gas_structure.symbols.get_chemical_formula("metal")
        raise HelperException(
            f"The second block of {k_gas} has metal atoms.",
            label=graph_label,
        )

    gas_atoms = Atoms(numbers=gas_z, positions=gas_r)  # type: ignore[arg-type]
    gas_init = Gas.from_ase(
        gas_atoms,
        parse_bonds=config.bonds,  # type: ignore[arg-type]
    )
    gas = _resolve_desorbed_gas(
        config,
        gas_init,
        allow_desorption=allow_desorption,
        gas_lookup=gas_lookup,
        allow_network_read=allow_network_read,
        deep_copy=deep_copy,
        run_gas_vib=run_gas_vib,
        graph_label=graph_label,
        extra_kwargs=extra_kwargs,
    )

    if not isinstance(product_result, Cluster | _helper.System):
        raise TypeError(
            "Desorption host must be Cluster or System, "
            f"got {type(product_result)}"
        )
    try:
        if isinstance(product_result, Cluster):
            host_sub: Cluster | System = Cluster.select(
                product_result, conn_comp[0]
            )
        else:
            host_sub = product_result.remove_atoms(
                conn_comp[1], local_update=True
            )
        product, _, _ = _helper.helper_optimization(
            config=config,
            graph=host_sub,
            allow_hash_change=True,
            raise_when_fail=True,
            deep_copy=deep_copy,
            run_vibration=False,
            **extra_kwargs,
        )
    except Exception as exc:
        key = product_result.get_key_for_metadata(use_positions_uuid=True)
        msg = f"The product({key}) is not optimized. Fail reason: {exc}"
        raise HelperException(msg, label=graph_label) from exc
    if not isinstance(product, Cluster | _helper.System):
        raise HelperException(
            f"Optimized host returned unexpected result: {product}",
            label=graph_label,
        )
    return product, product.to_ase(), gas, conn_comp


def _validate_product_against_reactant(
    graph: SysGraph,
    product_result: SysGraph,
    *,
    allow_fixed_bonds_change: bool,
    graph_label: Any,
) -> None:
    """Reject identical-UUID products or forbidden fixed-bond changes."""
    if product_result.hash == graph.hash:
        key_r = graph.get_key_for_metadata(use_positions_uuid=True)
        key_p = product_result.get_key_for_metadata(use_positions_uuid=True)
        if key_r == key_p:
            raise HelperException(
                msg="product uuid is same as reactant",
                label=graph_label,
            )
    if not allow_fixed_bonds_change:
        break_bonds, make_bonds = graph.bond_difference(product_result)
        diff_bonds = np.asarray(break_bonds + make_bonds)
        if np.any(np.isin(diff_bonds, product_result.idx_fix)):
            kp = product_result.get_key_for_metadata()
            raise HelperException(
                msg="fixed bonds modified for product",
                label=f"{graph_label}, P={kp}",
            )


def _map_product_vib_indices(
    base_vib_indices: np.ndarray | None,
    gas: Gas | None,
    conn_comp: list[np.ndarray],
) -> np.ndarray | None:
    """Remap ``base_vib_indices`` onto remaining host atoms after desorption."""
    if base_vib_indices is None or gas is None:
        return base_vib_indices
    orig_to_new = {int(orig): new_i for new_i, orig in enumerate(conn_comp[0])}
    mapped = [
        orig_to_new[int(i)] for i in base_vib_indices if int(i) in orig_to_new
    ]
    return np.asarray(mapped, dtype=int) if mapped else None


def _finalize_dimer_event_and_vibrations(
    config: Config,
    graph: SysGraph,
    ts: SysGraph,
    ts_atoms: Atoms,
    product_result: SysGraph,
    product_atoms: Atoms,
    gas: Gas | None,
    base_vib_indices: np.ndarray | None,
    product_vib_indices: np.ndarray | None,
    calc: Calculator,
    *,
    eager_vib: bool,
    lazy_vib: bool,
    deep_copy: bool,
    simplify_in_worker: bool,
    graph_label: Any,
    start: float,
) -> tuple[Reaction | Desorption, float | None, bool, int]:
    """Run product/deferred vibrations and build ``Reaction``/``Desorption``."""
    from rxnetgen.runner.common import _helper

    extra_calls = 0
    need_event_vib = eager_vib or lazy_vib
    if lazy_vib and graph.frequencies is None:
        with asetools._count_calculator_calls(calc) as r_vib_calls:
            graph, _ = _helper.__helper_vibration(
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
        extra_calls += int(r_vib_calls[0])
    if lazy_vib and gas is None:
        with asetools._count_calculator_calls(calc) as ts_vib_calls:
            ts, _ = _helper.__helper_vibration(
                result_atoms=ts_atoms,
                result_label=graph_label,
                deep_copy=deep_copy,
                check_minima=False,
                check_ts=True,
                config=config,
                start=start,
                result=ts,
                vib_indices=base_vib_indices,
            )
        extra_calls += int(ts_vib_calls[0])
    if need_event_vib:
        with asetools._count_calculator_calls(calc) as p_vib_calls:
            product_result, _ = _helper.__helper_vibration(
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
        extra_calls += int(p_vib_calls[0])
    else:
        p_energy, p_fmax = _extract_cached_energy_and_fmax(product_atoms, calc)
        product_result = product_result.update_energetics(
            energy=p_energy,
            fmax=p_fmax,
            frequencies=None,
            deep=deep_copy,
        )

    rxn: Reaction | Desorption = (
        Reaction(
            R=graph,
            P=product_result,
            T=ts,
            check_frequency=need_event_vib,
        )
        if gas is None
        else Desorption(
            R=graph,
            P=product_result,
            G=gas,
            check_frequency=need_event_vib,
        )
    )
    pmode = str(getattr(config.event, "prefactor_mode", "harmonic_tst"))
    outward_ea: float | None = None
    with contextlib.suppress(Exception):
        ea_val = float(
            rxn.get_Ea(float(config.event.temperature), prefactor_mode=pmode)
        )
        if np.isfinite(ea_val):
            outward_ea = ea_val

    already_simplified = False
    eff_thresh = effective_simplified_threshold(config.event)
    if simplify_in_worker and eff_thresh > 0:
        rxn = rxn.simplify(env_radius=eff_thresh)
        already_simplified = True
    return rxn, outward_ea, already_simplified, extra_calls


def _resolve_attempt_params(
    config: Config,
    graph: SysGraph,
    displacement: np.ndarray | None,
    soft_modes: np.ndarray | None,
    attempt_spec: AttemptSpec | None,
) -> tuple[np.ndarray | None, float, bool, bool, int | None]:
    """Resolve initial displacement, theta cutoff, audit flags, and seed."""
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
    if attempt_spec is None:
        return (
            displacement,
            float(config.exploration.thetacutoff),
            False,
            False,
            None,
        )
    return (
        displacement,
        float(attempt_spec.effective_thetacutoff),
        bool(attempt_spec.audit_no_ip_sps),
        bool(attempt_spec.pre_ts_vib_disabled),
        attempt_spec.seed,
    )


def _try_pre_product_vib_dedup(
    config: Config,
    graph: SysGraph,
    ts: SysGraph,
    product_result: SysGraph,
    product_atoms: Atoms,
    gas: Gas | None,
    known_events: Mapping[str, KnownEventFingerprint] | None,
    *,
    deep_copy: bool,
) -> tuple[SysGraph, str | None]:
    """Check pre-product-vib known-event fingerprint; return ``(p, match)``."""
    if (
        not bool(config.exploration.skip_product_vib_on_known)
        or known_events is None
    ):
        return product_result, None
    product_result = _populate_cached_atoms_energetics(
        product_result, product_atoms, deep_copy=deep_copy
    )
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
        return product_result, prov_hash
    return product_result, None


def _validate_converged_ts_graph(
    config: Config,
    graph: SysGraph,
    dimer_res: DimerRunResult,
    *,
    allow_fixed_bonds_change: bool,
    deep_copy: bool,
    graph_label: Any,
) -> SysGraph:
    """Validate converged saddle positions/bonds and return updated TS graph."""
    last_pos: np.ndarray = dimer_res.final_atoms.get_positions()
    if np.any(np.isinf(last_pos)) or np.any(np.isnan(last_pos)):
        raise ValueError("Optimization failed, positions contain inf/nan.")
    if not dimer_res.converged:
        raise OptimizationFailed(
            type="dimer",
            label=graph_label,
            max_steps=max(int(config.optimizer.steps * 1.5), dimer_res.n_steps),
        )
    ts = graph.update_geometry(
        new_positions=last_pos,
        parse_bonds=config.bonds,  # type: ignore[arg-type]
        deep=deep_copy,
    )
    if not allow_fixed_bonds_change:
        break_bonds, make_bonds = graph.bond_difference(ts)
        diff_bonds = np.asarray(break_bonds + make_bonds)
        if np.any(np.isin(diff_bonds, graph.idx_fix)):
            k = ts.get_key_for_metadata()
            raise HelperException(
                msg="fixed bonds modified after dimer",
                label=f"{graph_label}, TS={k}",
            )
    return ts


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
    **kwargs: Any,
) -> DimerComputeDetail:
    """Dimer search with optional IP-SPS pruning and pre-vib dedup."""
    from rxnetgen.runner.common import _helper

    start = perf_counter()
    if graph_label is None:
        graph_label = graph.get_key_for_metadata()
    calc: Calculator = _helper.get_calculator(config)
    mask = compute_dimer_mask(graph)
    (
        displacement,
        thetacutoff,
        audit_no_ip_sps,
        pre_ts_vib_disabled,
        random_seed,
    ) = _resolve_attempt_params(
        config, graph, displacement, soft_modes, attempt_spec
    )
    base_vib_indices = compute_vib_indices(
        graph,
        vib_mode=str(getattr(config.event, "vib_mode", "all")),
        vib_radius=float(getattr(config.event, "vib_radius", -1.0)),
    )
    n_force_calls = 0
    pre_ts_vib_audit_cand: str | None = None

    def _fail(
        exc: Exception,
        traj: list[Atoms],
        *,
        audit_cand: str | None = None,
    ) -> DimerComputeDetail:
        if raise_when_fail:
            raise exc
        return DimerComputeDetail(
            event_or_msg=str(exc),
            graph_label=graph_label,
            trajectory=traj,
            cost_time=perf_counter() - start,
            audit_candidate_hash=audit_cand,
            pre_ts_vib_audit_candidate_hash=pre_ts_vib_audit_cand,
            n_force_calls=n_force_calls,
        )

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
    except Exception as exc:
        return _fail(exc, [])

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

    try:
        ts = _validate_converged_ts_graph(
            config,
            graph,
            dimer_res,
            allow_fixed_bonds_change=allow_fixed_bonds_change,
            deep_copy=deep_copy,
            graph_label=graph_label,
        )
    except Exception as exc:
        return _fail(exc, dimer_lst, audit_cand=dimer_res.audit_candidate_hash)

    ts_e_cached: float | None = None
    ts_fmax_cached: float | None = None
    with contextlib.suppress(Exception):
        ts_e_cached, ts_fmax_cached = _extract_cached_energy_and_fmax(
            dimer_res.final_atoms, calc
        )

    taw_pruned_ea = _check_taw_high_barrier(
        config, graph, attempt_spec, ts_e_cached
    )
    if taw_pruned_ea is not None:
        return DimerComputeDetail(
            event_or_msg=None,
            graph_label=graph_label,
            trajectory=dimer_lst,
            cost_time=perf_counter() - start,
            is_high_barrier=True,
            ea_ev=taw_pruned_ea,
            early_angle_deg=dimer_res.early_angle_deg,
            audit_candidate_hash=dimer_res.audit_candidate_hash,
            n_force_calls=n_force_calls,
        )

    pre_ts_disp_flat = (ts.positions - graph.positions)[mask].reshape(-1).copy()
    pre_ts_hit, pre_ts_vib_audit_cand, pre_ts_calls = _try_pre_ts_vib_dedup(
        config,
        graph,
        ts,
        dimer_res,
        mask,
        pre_ts_disp_flat,
        ts_e_cached,
        calc,
        known_sps=known_sps,
        known_events=known_events,
        pre_ts_vib_disabled=pre_ts_vib_disabled,
        audit_no_ip_sps=audit_no_ip_sps,
        allow_fixed_bonds_change=allow_fixed_bonds_change,
        deep_copy=deep_copy,
        graph_label=graph_label,
        start=start,
        n_force_calls=n_force_calls,
    )
    if pre_ts_hit is not None:
        return pre_ts_hit
    n_force_calls += pre_ts_calls

    eager_vib = event_requires_vibration(config.event)
    lazy_vib = event_uses_lazy_vibration(config.event)
    try:
        ts, raw_downhill_mode, ts_vib_calls = (
            _evaluate_ts_vibrations_or_curvature(
                config,
                ts,
                dimer_res,
                base_vib_indices,
                calc,
                ts_e_cached,
                ts_fmax_cached,
                eager_vib=eager_vib,
                deep_copy=deep_copy,
                graph_label=graph_label,
                start=start,
            )
        )
    except Exception as exc:
        return _fail(exc, dimer_lst, audit_cand=dimer_res.audit_candidate_hash)
    n_force_calls += ts_vib_calls

    ts_disp_flat = pre_ts_disp_flat
    ts_mode_flat = (
        np.asarray(raw_downhill_mode, dtype=float)[mask].reshape(-1).copy()
    )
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

    product_result, product_atoms, opt_lst, quench_calls = (
        _quench_downhill_product(
            config,
            graph,
            dimer_res.final_atoms,
            mode,
            calc,
            deep_copy=deep_copy,
            record_trajectory=record_trajectory,
        )
    )
    n_force_calls += quench_calls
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

    try:
        product_result, product_atoms, gas, conn_comp = (
            _split_disconnected_product(
                config,
                product_result,
                product_atoms,
                allow_desorption=allow_desorption,
                allow_metal_element_in_gas=allow_metal_element_in_gas,
                gas_lookup=gas_lookup,
                allow_network_read=allow_network_read,
                deep_copy=deep_copy,
                run_gas_vib=eager_vib or lazy_vib,
                graph_label=graph_label,
                extra_kwargs=kwargs,
            )
        )
        _validate_product_against_reactant(
            graph,
            product_result,
            allow_fixed_bonds_change=allow_fixed_bonds_change,
            graph_label=graph_label,
        )
    except Exception as exc:
        return _fail(exc, dimer_lst, audit_cand=dimer_res.audit_candidate_hash)

    product_result, prov_hash = _try_pre_product_vib_dedup(
        config,
        graph,
        ts,
        product_result,
        product_atoms,
        gas,
        known_events,
        deep_copy=deep_copy,
    )
    if prov_hash is not None:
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

    product_vib_indices = _map_product_vib_indices(
        base_vib_indices, gas, conn_comp
    )
    try:
        rxn, outward_ea, already_simplified, fin_calls = (
            _finalize_dimer_event_and_vibrations(
                config,
                graph,
                ts,
                dimer_res.final_atoms,
                product_result,
                product_atoms,
                gas,
                base_vib_indices,
                product_vib_indices,
                calc,
                eager_vib=eager_vib,
                lazy_vib=lazy_vib,
                deep_copy=deep_copy,
                simplify_in_worker=simplify_in_worker,
                graph_label=graph_label,
                start=start,
            )
        )
    except Exception as exc:
        return _fail(exc, dimer_lst, audit_cand=dimer_res.audit_candidate_hash)
    n_force_calls += fin_calls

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
    **kwargs: Any,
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
    val: Reaction | Desorption | str = (
        detail.event_or_msg
        if detail.event_or_msg is not None
        else f"pre-matched:{detail.matched_event_hash}"
    )
    return (
        val,
        (detail.graph_label, detail.trajectory),
        detail.cost_time,
        "dimer",
    )
