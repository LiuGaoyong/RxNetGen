"""Pure-compute Ray tasks and driver-actor RPC helpers for Ray runners.

Compute tasks never touch :class:`RayNetworkActor` directly, preserving single-
writer storage isolation and eliminating worker-to-actor RPC serialization
contention.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import ray
from ase import Atoms
from graphatoms.system import Cluster, Gas, SysGraph, System

from rxnetgen.parallel._ray import ray_wait_ready as wait_ready_refs
from rxnetgen.config import Config
from rxnetgen.network._attempt import AttemptSpec, KnownEventFingerprint
from rxnetgen.reaction import EventBase, EventInfo
from rxnetgen.runner.common._helper_tasks import (
    HelperAdsorptionResult,
    HelperDimerResult,
    HelperNebResult,
    HelperOptimizationResult,
    compute_adsorption,
    compute_dimer,
    compute_neb,
    compute_optimization,
)
from rxnetgen.runner.common._recycling import (
    RecycleResult,
    compute_recycle_event,
)

from ._actor import RayNetworkActorHandle
from ._worker_pool import (
    _run_apply_chunk_impl,
    _run_match_chunk_impl,
    _run_match_unique_chunk_impl,
)

__all__ = [
    "actor_call",
    "actor_submit",
    "pure_task_adsorption",
    "pure_task_apply_chunk",
    "pure_task_dimer",
    "pure_task_match_chunk",
    "pure_task_match_unique_chunk",
    "pure_task_neb",
    "pure_task_optimization",
    "pure_task_recycle_event",
    "submit_task",
    "wait_batch",
    "wait_one",
    "wait_ready_refs",
]


def submit_task(
    task: Any,
    *,
    config: Config,
    actor: RayNetworkActorHandle | None = None,
    config_ref: Any | None = None,
    **kwargs: Any,
) -> Any:
    """Submit one Ray remote task with configured CPU/GPU resources."""
    ncpus = max(1, int(config.parallel_ncpus_for_tasks))
    ngpus = max(0.0, float(getattr(config, "parallel_ngpus_for_tasks", 0.0)))
    opts: dict[str, Any] = {"num_cpus": ncpus}
    if ngpus > 0.0:
        opts["num_gpus"] = ngpus
    call_kwargs = dict(kwargs)
    if actor is not None:
        call_kwargs["actor"] = actor
    return task.options(**opts).remote(
        config=config if config_ref is None else config_ref,
        **call_kwargs,
    )


def wait_one(refs: list[Any]) -> tuple[object, list[Any]]:
    """Return one finished result and the remaining ObjectRefs."""
    done, remaining = ray.wait(refs, num_returns=1)
    return ray.get(done[0]), list(remaining)


def wait_batch(
    refs: list[Any],
    *,
    max_returns: int = 16,
    timeout: float | None = 0.0,
) -> tuple[list[object], list[Any]]:
    """Return up to ``max_returns`` completed results and remaining refs."""
    done, remaining = wait_ready_refs(
        refs, max_returns=max_returns, timeout=timeout
    )
    if not done:
        return [], remaining
    return list(ray.get(done)), remaining


def actor_call(
    actor: RayNetworkActorHandle,
    method: str,
    *args: Any,
    **kwargs: Any,
) -> Any:
    """Synchronously call one actor method from the driver."""
    return ray.get(getattr(actor, method).remote(*args, **kwargs))


def actor_submit(
    actor: RayNetworkActorHandle,
    method: str,
    *args: Any,
    **kwargs: Any,
) -> Any:
    """Asynchronously invoke one actor method; returns a Ray ObjectRef."""
    return getattr(actor, method).remote(*args, **kwargs)


@ray.remote
def pure_task_optimization(
    config: Config,
    graph: Cluster | Gas | System,
    graph_label: str,
    **kwargs: Any,
) -> HelperOptimizationResult:
    """Optimize one graph without calling the network actor."""
    return compute_optimization(
        config=config,
        graph=graph,
        graph_label=graph_label,
        **kwargs,
    )


@ray.remote
def pure_task_dimer(
    config: Config,
    cluster: Cluster | System,
    cluster_key: str,
    *,
    attempt_spec: AttemptSpec | None = None,
    known_events: Mapping[str, KnownEventFingerprint] | None = None,
    known_sps: tuple[list[str], np.ndarray, np.ndarray | None] | None = None,
    soft_modes: np.ndarray | None = None,
    gas_cache: Mapping[str, Gas] | None = None,
    for_system: str = "",
    allow_fixed_bonds_change: bool = False,
    allow_desorption: bool | str = "all",
    allow_metal_element_in_gas: bool = False,
    deep_copy: bool = True,
) -> HelperDimerResult:
    """Pure dimer search with worker-side simplification and zero actor RPC."""
    return compute_dimer(
        config=config,
        cluster=cluster,
        cluster_key=cluster_key,
        attempt_spec=attempt_spec,
        known_events=known_events,
        known_sps=known_sps,
        soft_modes=soft_modes,
        gas_cache=gas_cache,
        for_system=for_system,
        allow_fixed_bonds_change=allow_fixed_bonds_change,
        allow_desorption=allow_desorption,  # type: ignore[arg-type]
        allow_metal_element_in_gas=allow_metal_element_in_gas,
        simplify_in_worker=True,
        deep_copy=deep_copy,
    )


@ray.remote
def pure_task_adsorption(
    config: Config,
    gas: Gas,
    graph: Cluster | System,
    cluster_key: str,
    gas_key: str,
    *,
    initial_atoms: Atoms | None = None,
    adsorbate_atoms: Atoms | None = None,
    for_system: str = "",
    known_events: Mapping[str, KnownEventFingerprint] | None = None,
    allow_fixed_atoms_adsorption: bool = False,
    deep_copy: bool = True,
    irun: int = 0,
) -> HelperAdsorptionResult:
    """Pure adsorption search with pre-vib dedup and zero actor RPC."""
    return compute_adsorption(
        gas=gas,
        config=config,
        graph=graph,
        cluster_key=cluster_key,
        gas_key=gas_key,
        initial_atoms=initial_atoms,
        adsorbate_atoms=adsorbate_atoms,
        for_system=for_system,
        known_events=known_events,
        allow_fixed_atoms_adsorption=allow_fixed_atoms_adsorption,
        simplify_in_worker=True,
        deep_copy=deep_copy,
        irun=irun,
    )


@ray.remote
def pure_task_neb(
    config: Config,
    cluster: Cluster | System,
    cluster_key: str,
    intermediate_atoms: Atoms | None = None,
    final_atoms: Atoms | None = None,
    *,
    atom_index: int | None = None,
    inter_pos: tuple[float, float, float] | None = None,
    final_pos: tuple[float, float, float] | None = None,
    candidate_key: str = "",
    for_system: str = "",
    allow_fixed_bonds_change: bool = False,
    nimages: int = 5,
    deep_copy: bool = True,
) -> HelperNebResult:
    """Pure bulk NEB search with worker-side simplification and zero RPC."""
    return compute_neb(
        config=config,
        cluster=cluster,
        cluster_key=cluster_key,
        intermediate_atoms=intermediate_atoms,
        final_atoms=final_atoms,
        atom_index=atom_index,
        inter_pos=inter_pos,
        final_pos=final_pos,
        candidate_key=candidate_key,
        for_system=for_system,
        allow_fixed_bonds_change=allow_fixed_bonds_change,
        nimages=nimages,
        simplify_in_worker=True,
        deep_copy=deep_copy,
    )


@ray.remote
def pure_task_match_chunk(
    config: Config,
    system: System,
    chunk_specs: list[tuple[str, bool, str, float]],
    pattern_store: Mapping[str, SysGraph],
) -> list[tuple[str, bool, np.ndarray | None]]:
    """Run a batch of graph match operations with zero actor RPCs."""
    return _run_match_chunk_impl(config, system, chunk_specs, pattern_store)


@ray.remote
def pure_task_match_unique_chunk(
    config: Config,
    system: System,
    unique_specs: list[tuple[str, float]],
    pattern_store: Mapping[str, SysGraph],
) -> list[tuple[str, float, np.ndarray | None]]:
    """Run a batch of deduplicated pattern matches with zero actor RPCs."""
    return _run_match_unique_chunk_impl(
        config, system, unique_specs, pattern_store
    )


@ray.remote
def pure_task_apply_chunk(
    config: Config,
    system: System | Atoms,
    chunk_specs: list[tuple[str, bool, np.ndarray | None]],
    event_store: Mapping[str, Any],
    tolerance_store: Mapping[str, float],
    *,
    raise_when_fail: bool = False,
    parse_new_system: bool = False,
) -> list[tuple[str, bool, Atoms | System | str, float]]:
    """Run a batch of event applications with zero actor RPCs."""
    return _run_apply_chunk_impl(
        config,
        system,
        chunk_specs,
        event_store,
        tolerance_store,
        raise_when_fail=raise_when_fail,
        parse_new_system=parse_new_system,
    )


@ray.remote
def pure_task_recycle_event(
    config: Config,
    system: System,
    event: EventBase,
    match_row: np.ndarray,
    stored_info: EventInfo,
    *,
    is_forward: bool = True,
) -> RecycleResult:
    """Run local saddle recycling for one event with zero actor RPCs."""
    return compute_recycle_event(
        config,
        system,
        event,
        match_row,
        stored_info,
        is_forward=is_forward,
    )
