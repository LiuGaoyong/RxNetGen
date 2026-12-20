"""Pure-compute worker task functions for exploration and optimization.

These functions run pure ASE/RDKit/GraphAtoms calculations without ever
instantiating or reading/writing ``ReactionNetwork`` inside workers.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
import dataclasses as dc
from io import StringIO
from typing import Any, Literal, Protocol

import numpy as np
from ase import Atoms
from graphatoms.system import Cluster, Gas, SysGraph, System

from rxnetgen.config import (
    Config,
    effective_simplified_threshold,
    event_requires_vibration,
)
from rxnetgen.network._attempt import AttemptSpec, KnownEventFingerprint
from rxnetgen.reaction import Adsorption, Desorption, Reaction
from rxnetgen.runner.common import _helper as funcs
from rxnetgen.runner.common._base import LOGURU_FORMAT, Core, Logger

__all__ = [
    "HelperAdsorptionResult",
    "HelperDimerResult",
    "HelperNebResult",
    "HelperOptimizationResult",
    "HelperResult",
    "NetworkLike",
    "compute_adsorption",
    "compute_dimer",
    "compute_neb",
    "compute_optimization",
]


class NetworkLike(Protocol):
    """Protocol for reaction-network queries (kept for type checking)."""

    def get_use_position_uuid(
        self,
        k: str | Cluster | Gas | System,
    ) -> bool: ...

    def object_has_been_optimized(
        self,
        graph: Cluster | Gas | System,
    ) -> SysGraph | None: ...

    def exploration_can_be_finished(
        self,
        confidence: float,
        *args: Any,
        cluster_key: str,
        gas_key: str | None = None,
        **kwargs: Any,
    ) -> bool: ...

    def exploration_can_be_skipped(
        self,
        thetacutoff: float,
        diffpositions: np.ndarray,
        *args: Any,
        cluster_key: str | None,
        **kwargs: Any,
    ) -> tuple[bool, float]: ...

    def reformat_message(self, msg: str) -> str: ...


@dc.dataclass
class HelperResult:
    """Base structured result returned by pure-compute tasks."""

    result: Any
    message: str
    cost_time: float | None = None


@dc.dataclass
class HelperOptimizationResult(HelperResult):
    """Structured result for one optimization job."""

    result: Cluster | Gas | System | None
    graph_label: str = ""
    soft_modes: np.ndarray | None = None


@dc.dataclass
class HelperDimerResult(HelperResult):
    """Structured result for one surface dimer search job."""

    result: Reaction | Desorption | None
    displacement_trajectory: np.ndarray | None = None
    has_been_finished: bool = False
    is_skipped: bool = False
    is_failed: bool = False
    for_cluster: str = ""
    for_system: str = ""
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
    dir_id: int | None = None
    batch_id: int | None = None
    seed: int | None = None
    strategy: str = ""
    audit_no_ip_sps: bool = False
    n_force_calls: int = 0
    ts_disp_flat: np.ndarray | None = None
    ts_mode_flat: np.ndarray | None = None


@dc.dataclass
class HelperNebResult(HelperResult):
    """Structured result for one bulk Voronoi-edge NEB job."""

    result: Reaction | None
    trajectory: np.ndarray | None = None
    candidate_key: str = ""
    for_cluster: str = ""
    for_system: str = ""
    is_failed: bool = False
    already_simplified: bool = False


@dc.dataclass
class HelperAdsorptionResult(HelperResult):
    """Structured result for one adsorption relaxation job."""

    result: Adsorption | None
    for_cluster: str = ""
    for_gas: str = ""
    for_system: str = ""
    is_failed: bool = False
    matched_event_hash: str | None = None
    is_pre_vib_old: bool = False
    already_simplified: bool = False
    irun: int = 0


def _new_helper_logger() -> tuple[StringIO, Logger]:
    log_container = StringIO()
    logger = Logger(
        core=Core(),
        exception=None,
        depth=0,
        record=False,
        lazy=False,
        colors=False,
        raw=False,
        capture=True,
        patchers=[],
        extra={},
    )
    logger.add(log_container, level="DEBUG", format=LOGURU_FORMAT)
    return log_container, logger


def compute_optimization(
    config: Config | None,
    graph: Cluster | Gas | System,
    graph_label: str,
    *,
    allow_hash_change: bool = False,
    allow_not_connected: bool = False,
    run_vibration: bool = True,
    deep_copy: bool = True,
    active_atoms: np.ndarray | list[int] | None = None,
) -> HelperOptimizationResult:
    """Optimize a graph without touching the reaction network."""
    cfg = funcs.resolve_worker_config(config)
    _, logger = _new_helper_logger()
    detail = funcs.helper_optimization_detailed(
        graph=graph,
        config=cfg,
        graph_label=graph_label,
        allow_hash_change=allow_hash_change,
        allow_not_connected=allow_not_connected,
        run_vibration=run_vibration,
        raise_when_fail=False,
        deep_copy=deep_copy,
        active_atoms=active_atoms,
    )
    result = detail.graph_or_msg
    cost_time = detail.cost_time
    label = detail.graph_label
    if isinstance(result, Gas | Cluster | System):
        msg = f"CostTime={cost_time:.2f} for "
        msg += f"Optimization (success) for {label}({result})."
        logger.info(msg)
        return HelperOptimizationResult(
            result=result,
            message=msg,
            cost_time=cost_time,
            graph_label=graph_label,
            soft_modes=detail.soft_modes,
        )
    elif isinstance(result, str):
        msg = f"CostTime={cost_time:.2f} for optimization failure: {result}"
        logger.error(msg)
        return HelperOptimizationResult(
            result=None,
            message=msg,
            cost_time=cost_time,
            graph_label=graph_label,
        )
    msg = f"Unknown type of result for optimization: {type(result)}."
    logger.error(msg)
    return HelperOptimizationResult(
        result=None,
        message=msg,
        cost_time=cost_time,
        graph_label=graph_label,
    )


def compute_dimer(
    config: Config | None,
    cluster: Cluster | System,
    cluster_key: str,
    *,
    displacement: np.ndarray | None = None,
    allow_fixed_bonds_change: bool = False,
    allow_desorption: bool | Literal["all", "input"] = "all",
    allow_metal_element_in_gas: bool = False,
    for_system: str = "",
    gas_lookup: Callable[[str], Gas | None] | None = None,
    gas_cache: Mapping[str, Gas] | None = None,
    known_events: Mapping[str, KnownEventFingerprint] | None = None,
    known_sps: tuple[list[str], np.ndarray, np.ndarray | None] | None = None,
    soft_modes: np.ndarray | None = None,
    attempt_spec: AttemptSpec | None = None,
    simplify_in_worker: bool = True,
    record_trajectory: bool | None = None,
    deep_copy: bool = True,
) -> HelperDimerResult:
    """Run the dimer search without touching the reaction network."""
    config = funcs.resolve_worker_config(config)
    _, logger = _new_helper_logger()
    dir_id = attempt_spec.dir_id if attempt_spec is not None else None
    batch_id = attempt_spec.batch_id if attempt_spec is not None else None
    seed = attempt_spec.seed if attempt_spec is not None else None
    strategy = attempt_spec.strategy if attempt_spec is not None else ""
    audit_no_ip_sps = (
        bool(attempt_spec.audit_no_ip_sps)
        if attempt_spec is not None
        else False
    )

    need_vib = event_requires_vibration(config.event)
    if not cluster.check_minima(
        fmax=float(config.event.max_force),
        fqmin=float(config.event.min_frequency),
        only_force=not need_vib,
    ):
        msg = f"Cluster {cluster_key} is not at a minimum."
        return HelperDimerResult(
            result=None,
            message=msg,
            is_failed=True,
            for_cluster=cluster_key,
            for_system=for_system,
            dir_id=dir_id,
            batch_id=batch_id,
            seed=seed,
            strategy=strategy,
            audit_no_ip_sps=audit_no_ip_sps,
        )

    eff_gas_lookup = gas_lookup
    if eff_gas_lookup is None and gas_cache is not None:
        eff_gas_lookup = lambda gk: gas_cache.get(gk)  # noqa: E731

    keep_traj = (
        bool(record_trajectory)
        if record_trajectory is not None
        else bool(config.debug or config.exploration.record_trajectories)
    )

    detail = funcs.helper_dimer_detailed(
        config=config,
        graph=cluster,
        graph_label=cluster_key,
        allow_fixed_bonds_change=allow_fixed_bonds_change,
        allow_metal_element_in_gas=allow_metal_element_in_gas,
        allow_desorption=allow_desorption,
        displacement=displacement,
        raise_when_fail=False,
        deep_copy=deep_copy,
        gas_lookup=eff_gas_lookup,
        allow_network_read=False,
        known_events=known_events,
        known_sps=known_sps,
        soft_modes=soft_modes,
        attempt_spec=attempt_spec,
        simplify_in_worker=simplify_in_worker,
        record_trajectory=keep_traj,
    )
    arr = (
        np.array([a.positions for a in detail.trajectory])
        if keep_traj and detail.trajectory
        else None
    )
    if detail.is_early_old and detail.matched_event_hash is not None:
        msg = (
            f"Dimer search for {cluster_key} early-pruned (IP-SPS, "
            f"angle={detail.early_angle_deg:.2f} deg) matching "
            f"{detail.matched_event_hash} in {detail.cost_time:.2f} s."
        )
        logger.info(msg)
        return HelperDimerResult(
            result=None,
            message=msg,
            displacement_trajectory=arr,
            for_cluster=cluster_key,
            for_system=for_system,
            cost_time=detail.cost_time,
            matched_event_hash=detail.matched_event_hash,
            is_early_old=True,
            early_angle_deg=detail.early_angle_deg,
            dir_id=dir_id,
            batch_id=batch_id,
            seed=seed,
            strategy=strategy,
            audit_no_ip_sps=audit_no_ip_sps,
            n_force_calls=detail.n_force_calls,
        )
    if detail.is_pre_vib_old and detail.matched_event_hash is not None:
        stage = (
            "before TS & product vib"
            if detail.is_pre_ts_vib_old
            else "before product vib"
        )
        msg = (
            f"Dimer search for {cluster_key} matched known event "
            f"{detail.matched_event_hash} {stage} in "
            f"{detail.cost_time:.2f} s."
        )
        logger.info(msg)
        return HelperDimerResult(
            result=None,
            message=msg,
            displacement_trajectory=arr,
            for_cluster=cluster_key,
            for_system=for_system,
            cost_time=detail.cost_time,
            matched_event_hash=detail.matched_event_hash,
            is_pre_vib_old=True,
            is_pre_ts_vib_old=detail.is_pre_ts_vib_old,
            early_angle_deg=detail.early_angle_deg,
            audit_candidate_hash=detail.audit_candidate_hash,
            pre_ts_vib_audit_candidate_hash=(
                detail.pre_ts_vib_audit_candidate_hash
            ),
            dir_id=dir_id,
            batch_id=batch_id,
            seed=seed,
            strategy=strategy,
            audit_no_ip_sps=audit_no_ip_sps,
            n_force_calls=detail.n_force_calls,
            ts_disp_flat=detail.ts_disp_flat,
            ts_mode_flat=detail.ts_mode_flat,
        )
    if detail.is_high_barrier:
        msg = (
            f"Dimer search for {cluster_key} pruned as thermally inaccessible "
            f"(Ea_pes={detail.ea_ev:.3f} eV) in {detail.cost_time:.2f} s."
            if detail.ea_ev is not None
            else f"Dimer search for {cluster_key} pruned as high-barrier "
            f"in {detail.cost_time:.2f} s."
        )
        logger.info(msg)
        return HelperDimerResult(
            result=None,
            message=msg,
            displacement_trajectory=arr,
            for_cluster=cluster_key,
            for_system=for_system,
            cost_time=detail.cost_time,
            is_high_barrier=True,
            ea_ev=detail.ea_ev,
            early_angle_deg=detail.early_angle_deg,
            audit_candidate_hash=detail.audit_candidate_hash,
            pre_ts_vib_audit_candidate_hash=(
                detail.pre_ts_vib_audit_candidate_hash
            ),
            dir_id=dir_id,
            batch_id=batch_id,
            seed=seed,
            strategy=strategy,
            audit_no_ip_sps=audit_no_ip_sps,
            n_force_calls=detail.n_force_calls,
        )
    if isinstance(detail.event_or_msg, str) or detail.event_or_msg is None:
        msg = f"Dimer search for {cluster_key} failed by "
        msg += (
            f"{detail.cost_time:.2f} seconds because of {detail.event_or_msg}"
        )
        logger.error(msg)
        return HelperDimerResult(
            result=None,
            message=msg,
            is_failed=True,
            displacement_trajectory=arr,
            for_cluster=cluster_key,
            for_system=for_system,
            cost_time=detail.cost_time,
            early_angle_deg=detail.early_angle_deg,
            audit_candidate_hash=detail.audit_candidate_hash,
            pre_ts_vib_audit_candidate_hash=(
                detail.pre_ts_vib_audit_candidate_hash
            ),
            dir_id=dir_id,
            batch_id=batch_id,
            seed=seed,
            strategy=strategy,
            audit_no_ip_sps=audit_no_ip_sps,
            n_force_calls=detail.n_force_calls,
        )
    msg = f"Dimer search for {cluster_key} successfully, and"
    msg += f" got {detail.event_or_msg} by {detail.cost_time:.2f} seconds."
    logger.info(msg)
    return HelperDimerResult(
        result=detail.event_or_msg,
        message=msg,
        displacement_trajectory=arr,
        for_cluster=cluster_key,
        for_system=for_system,
        cost_time=detail.cost_time,
        ea_ev=detail.ea_ev,
        early_angle_deg=detail.early_angle_deg,
        audit_candidate_hash=detail.audit_candidate_hash,
        pre_ts_vib_audit_candidate_hash=detail.pre_ts_vib_audit_candidate_hash,
        already_simplified=detail.already_simplified,
        dir_id=dir_id,
        batch_id=batch_id,
        seed=seed,
        strategy=strategy,
        audit_no_ip_sps=audit_no_ip_sps,
        n_force_calls=detail.n_force_calls,
        ts_disp_flat=detail.ts_disp_flat,
        ts_mode_flat=detail.ts_mode_flat,
    )


def compute_neb(
    config: Config | None,
    cluster: Cluster | System,
    cluster_key: str,
    intermediate_atoms: Atoms | None = None,
    final_atoms: Atoms | None = None,
    *,
    atom_index: int | None = None,
    inter_pos: tuple[float, float, float] | np.ndarray | None = None,
    final_pos: tuple[float, float, float] | np.ndarray | None = None,
    candidate_key: str = "",
    for_system: str = "",
    allow_fixed_bonds_change: bool = False,
    nimages: int = 5,
    simplify_in_worker: bool = True,
    record_trajectory: bool | None = None,
    deep_copy: bool = True,
    **kwargs,
) -> HelperNebResult:
    """Run the NEB search without touching the reaction network."""
    config = funcs.resolve_worker_config(config)
    assert isinstance(cluster, Cluster | System), (
        "The `cluster` must be a Cluster or System."
    )
    if (
        intermediate_atoms is None or final_atoms is None
    ) and atom_index is not None:
        base_at = cluster.to_ase(
            exclude_bond_attibutes=True,
            exclude_energetics=True,
        )
        if intermediate_atoms is None and inter_pos is not None:
            intermediate_atoms = base_at.copy()
            intermediate_atoms.positions[int(atom_index)] = np.asarray(
                inter_pos, dtype=float
            )
        if final_atoms is None and final_pos is not None:
            final_atoms = base_at.copy()
            final_atoms.positions[int(atom_index)] = np.asarray(
                final_pos, dtype=float
            )
    if intermediate_atoms is None or final_atoms is None:
        raise ValueError(
            "compute_neb requires either (intermediate_atoms, final_atoms) "
            "or (atom_index, inter_pos, final_pos)."
        )
    need_vib = event_requires_vibration(config.event)
    if not cluster.check_minima(
        fmax=float(config.event.max_force),
        fqmin=float(config.event.min_frequency),
        only_force=not need_vib,
    ):
        msg = f"Cluster {cluster_key} is not at a minimum."
        return HelperNebResult(
            result=None,
            message=msg,
            candidate_key=candidate_key,
            for_cluster=cluster_key,
            for_system=for_system,
            is_failed=True,
        )

    keep_traj = (
        bool(record_trajectory)
        if record_trajectory is not None
        else bool(config.debug or config.exploration.record_trajectories)
    )
    rxn_or_msg, (_, lst), cost_time, _ = funcs.helper_neb(
        config=config,
        graph=cluster,
        **(
            kwargs
            | dict(
                graph_label=f"{cluster_key}|{candidate_key}",
                intermediate_atoms=intermediate_atoms,
                final_atoms=final_atoms,
                allow_fixed_bonds_change=allow_fixed_bonds_change,
                nimages=nimages,
                raise_when_fail=False,
                deep_copy=deep_copy,
            )
        ),
    )
    arr = (
        np.array([a.positions for a in lst[-int(nimages) :]])
        if keep_traj and lst
        else None
    )
    if isinstance(rxn_or_msg, str):
        msg = f"NEB search for {cluster_key} failed by "
        msg += f"{cost_time:.2f} seconds because of {rxn_or_msg}"
        return HelperNebResult(
            result=None,
            message=msg,
            trajectory=arr,
            candidate_key=candidate_key,
            for_cluster=cluster_key,
            for_system=for_system,
            is_failed=True,
            cost_time=cost_time,
        )
    already_simplified = False
    eff_thresh = effective_simplified_threshold(config.event)
    if simplify_in_worker and eff_thresh > 0:
        try:
            rxn_or_msg = rxn_or_msg.simplify(env_radius=eff_thresh)
            already_simplified = True
        except Exception as e:
            msg = f"NEB search for {cluster_key} failed to simplify: {e}"
            return HelperNebResult(
                result=None,
                message=msg,
                trajectory=arr,
                candidate_key=candidate_key,
                for_cluster=cluster_key,
                for_system=for_system,
                is_failed=True,
                cost_time=cost_time,
            )
    msg = f"NEB search for {cluster_key} successfully, and"
    msg += f" got {rxn_or_msg} by {cost_time:.2f} seconds."
    return HelperNebResult(
        result=rxn_or_msg,
        message=msg,
        trajectory=arr,
        candidate_key=candidate_key,
        for_cluster=cluster_key,
        for_system=for_system,
        cost_time=cost_time,
        already_simplified=already_simplified,
    )


def compute_adsorption(
    gas: Gas,
    config: Config | None,
    graph: Cluster | System,
    cluster_key: str,
    gas_key: str,
    *,
    initial_atoms: Atoms | None = None,
    adsorbate_atoms: Atoms | None = None,
    allow_fixed_atoms_adsorption: bool = False,
    for_system: str = "",
    known_events: Mapping[str, KnownEventFingerprint] | None = None,
    simplify_in_worker: bool = True,
    deep_copy: bool = True,
    irun: int = 0,
) -> HelperAdsorptionResult:
    """Run the adsorption search without touching the reaction network."""
    config = funcs.resolve_worker_config(config)
    _, logger = _new_helper_logger()
    detail = funcs.helper_adsorption_detailed(
        gas=gas,
        graph=graph,
        config=config,
        initial_atoms=initial_atoms,
        adsorbate_atoms=adsorbate_atoms,
        graph_label=f"{cluster_key}_{gas_key}",
        allow_fixed_atoms_adsorption=allow_fixed_atoms_adsorption,
        allow_hash_change=True,
        raise_when_fail=False,
        deep_copy=deep_copy,
        known_events=known_events,
        simplify_in_worker=simplify_in_worker,
    )
    if detail.is_pre_vib_old and detail.matched_event_hash is not None:
        msg = (
            f"Adsorption search {cluster_key} with {gas_key} matched known "
            f"event {detail.matched_event_hash} before product vib in "
            f"{detail.cost_time:.2f} s."
        )
        return HelperAdsorptionResult(
            result=None,
            message=msg,
            cost_time=detail.cost_time,
            for_cluster=cluster_key,
            for_gas=gas_key,
            for_system=for_system,
            matched_event_hash=detail.matched_event_hash,
            is_pre_vib_old=True,
            irun=irun,
        )
    rxn_or_msg = detail.event_or_msg
    msg = f"Adsorption search {cluster_key} with {gas_key} " + r"{}"
    msg += f" by {detail.cost_time:.2f} seconds because of {rxn_or_msg}"
    if isinstance(rxn_or_msg, str) or rxn_or_msg is None:
        msg = msg.format("failed")
        logger.error(msg)
        return HelperAdsorptionResult(
            result=None,
            message=msg,
            cost_time=detail.cost_time,
            for_cluster=cluster_key,
            for_gas=gas_key,
            for_system=for_system,
            is_failed=True,
            irun=irun,
        )
    msg = msg.format("successfully")
    return HelperAdsorptionResult(
        result=rxn_or_msg,
        message=msg,
        cost_time=detail.cost_time,
        for_cluster=cluster_key,
        for_gas=gas_key,
        for_system=for_system,
        already_simplified=detail.already_simplified,
        irun=irun,
    )
