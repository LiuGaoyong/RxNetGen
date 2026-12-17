"""Ray tasks for the Ray-native runner.

Each task receives the network actor handle and performs all reaction-network
reads/writes through it.  The expensive helper functions are reused from the
existing runner package; only the network I/O is moved into the actor.

Tasks are regular Ray tasks (not async tasks: Ray does not support
``@ray.remote`` on ``async def``).  They synchronously wait on the async actor
with :func:`ray.get`, which keeps the worker blocked only for the duration of
the network call.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import ray
from ase import Atoms

from rxnetgen.config import Config
from rxnetgen.network._attempt import AttemptSpec, KnownEventFingerprint
from rxnetgen.network._clsnetwork import ReactionNetwork
from rxnetgen.runner.common._helper import (
    compute_apply,
    compute_match,
)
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
from rxnetgen.reaction import EventBase, EventInfo
from rxnetgen.runner.common._recycling import (
    RecycleResult,
    compute_recycle_event,
)
from graphatoms.system import Cluster, Gas, SysGraph, System

from ._actor import RayNetworkActorHandle
from ._worker_pool import (
    _run_apply_chunk_impl,
    _run_match_chunk_impl,
    _run_match_unique_chunk_impl,
)

__all__ = [
    "submit_task",
    "wait_one",
    "wait_batch",
    "actor_call",
    "actor_submit",
    "task_optimization",
    "task_dimer",
    "task_neb",
    "task_adsorption",
    "task_match",
    "task_apply",
    "pure_task_optimization",
    "pure_task_dimer",
    "pure_task_neb",
    "pure_task_adsorption",
    "pure_task_match_chunk",
    "pure_task_apply_chunk",
    "pure_task_recycle_event",
]


# ----------------------------------------------------------------------
#                        Ray helper functions
# ----------------------------------------------------------------------
def submit_task(
    task,
    *,
    actor: RayNetworkActorHandle,
    config: Config,
    config_ref: Any | None = None,
    **kwargs,
):
    """Submit one Ray task with the actor and configured CPU/GPU resources."""
    ncpus = max(1, int(config.parallel_ncpus_for_tasks))
    ngpus = max(0.0, float(getattr(config, "parallel_ngpus_for_tasks", 0.0)))
    opts: dict[str, Any] = {"num_cpus": ncpus}
    if ngpus > 0.0:
        opts["num_gpus"] = ngpus
    return task.options(**opts).remote(
        actor=actor,
        config=config if config_ref is None else config_ref,
        **kwargs,
    )


def wait_one(refs: list) -> tuple[object, list]:
    """Return one finished result and the remaining ObjectRefs."""
    done, remaining = ray.wait(refs, num_returns=1)
    return ray.get(done[0]), list(remaining)


def wait_batch(
    refs: list,
    *,
    max_returns: int = 16,
    timeout: float | None = 0.0,
) -> tuple[list[object], list]:
    """Return up to ``max_returns`` completed results and remaining refs.

    Blocks only until the first ref finishes (0 ms extra sleep), then drains
    any other already-ready refs with ``timeout=0.0`` and fetches values in
    one batched :func:`ray.get` call.
    """
    if not refs:
        return [], []
    n_req = min(max(1, int(max_returns)), len(refs))
    if timeout is None:
        done, remaining = ray.wait(refs, num_returns=n_req)
    else:
        done, remaining = ray.wait(refs, num_returns=1)
        if n_req > 1 and remaining:
            extra, remaining = ray.wait(
                remaining,
                num_returns=min(n_req - 1, len(remaining)),
                timeout=0.0,
            )
            if extra:
                done = list(done) + list(extra)
    return list(ray.get(done)), list(remaining)


def actor_call(
    actor: RayNetworkActorHandle,
    method: str,
    *args,
    **kwargs,
) -> Any:
    """Synchronously call one actor method from the driver or a task."""
    return ray.get(getattr(actor, method).remote(*args, **kwargs))


def actor_submit(
    actor: RayNetworkActorHandle,
    method: str,
    *args,
    **kwargs,
) -> Any:
    """Asynchronously invoke one actor method; returns a Ray ObjectRef."""
    return getattr(actor, method).remote(*args, **kwargs)


def _use_positions_uuid(graph) -> bool:
    return ReactionNetwork.DB_USE_POSITION_UUID_DICT.get(
        graph.__class__.__name__.lower(),
        False,
    )


# ----------------------------------------------------------------------
#                              tasks
# ----------------------------------------------------------------------
@ray.remote
def task_optimization(
    config: Config,
    graph: Cluster | Gas | System,
    graph_label: str,
    actor: RayNetworkActorHandle | None = None,
    **kwargs,
) -> HelperOptimizationResult:
    """Optimize one graph without touching the reaction network."""
    return compute_optimization(
        config=config,
        graph=graph,
        graph_label=graph_label,
        **kwargs,
    )


@ray.remote
def task_dimer(
    config: Config,
    cluster: Cluster,
    actor: RayNetworkActorHandle,
    for_system: str = "",
    **kwargs,
) -> HelperDimerResult:
    """Run a dimer search and write its result through the actor."""
    cluster_key = cluster.get_key_for_metadata(_use_positions_uuid(cluster))
    if actor_call(
        actor,
        "exploration_can_be_finished",
        float(config.exploration.maxconfidence),
        cluster_key,
    ):
        return HelperDimerResult(
            result=None,
            message=f"the cluster {cluster_key} has been explored.",
            has_been_finished=True,
            for_cluster=cluster_key,
            for_system=for_system,
        )

    if not cluster.check_minima(
        fmax=float(config.event.max_force),
        fqmin=float(config.event.min_frequency),
    ):
        msg = f"Cluster {cluster_key} is not at a minimum."
        actor_call(
            actor,
            "found",
            msg,
            None,
            cluster_key,
            for_system=for_system,
            persist=True,
        )
        return HelperDimerResult(
            result=None,
            message=msg,
            is_failed=True,
            for_cluster=cluster_key,
            for_system=for_system,
        )

    def _lookup_gas(gas_key: str) -> Gas | None:
        if actor_call(actor, "contain_sysgraph", gas_key, "gas"):
            return actor_call(actor, "read_sysgraph", gas_key, "gas")
        return None

    result = compute_dimer(
        config=config,
        cluster=cluster,
        cluster_key=cluster_key,
        for_system=for_system,
        gas_lookup=_lookup_gas,
        simplify_in_worker=True,
        **kwargs,
    )
    if result.result is not None:
        event_label = actor_call(
            actor,
            "found",
            result.result,
            None,
            cluster_key,
            for_system=for_system,
            kind="dimer",
            already_simplified=result.already_simplified,
            persist=False,
        )
        if str(result.result) not in event_label:
            result.message += (
                f" Simplify original {result.result} by threshold "
                f"{config.event.simplified_threshold:.2f}"
            )
    elif result.is_failed:
        actor_call(
            actor,
            "found",
            result.message,
            None,
            cluster_key,
            for_system=for_system,
            kind="dimer",
            persist=False,
        )
    # Drop large objects already written to the actor before returning to driver
    result.result = None
    result.displacement_trajectory = None
    return result


@ray.remote
def task_neb(
    config: Config,
    cluster: Cluster,
    intermediate_atoms: Atoms,
    final_atoms: Atoms,
    actor: RayNetworkActorHandle,
    candidate_key: str = "",
    for_system: str = "",
    allow_fixed_bonds_change: bool = False,
    nimages: int = 5,
    deep_copy: bool = True,
    **kwargs,
) -> HelperNebResult:
    """Run a bulk NEB search and write its result through the actor."""
    cluster_key = cluster.get_key_for_metadata(_use_positions_uuid(cluster))
    result = compute_neb(
        config=config,
        cluster=cluster,
        cluster_key=cluster_key,
        intermediate_atoms=intermediate_atoms,
        final_atoms=final_atoms,
        candidate_key=candidate_key,
        for_system=for_system,
        allow_fixed_bonds_change=allow_fixed_bonds_change,
        nimages=nimages,
        deep_copy=deep_copy,
        **kwargs,
    )
    if result.result is not None:
        event_label = actor_call(
            actor,
            "found",
            result.result,
            None,
            cluster_key,
            for_system=for_system,
            kind="bulk",
            already_simplified=result.already_simplified,
            persist=False,
        )
        if str(result.result) not in event_label:
            result.message += (
                f" Simplify original {result.result} by threshold "
                f"{config.event.simplified_threshold:.2f}"
            )
    else:
        actor_call(
            actor,
            "found",
            result.message,
            None,
            cluster_key,
            for_system=for_system,
            kind="bulk",
            persist=False,
        )
    actor_call(actor, "add_bulk", f"{cluster_key}@{candidate_key}")
    return result


@ray.remote
def task_adsorption(
    gas: Gas,
    config: Config,
    graph: Cluster | System,
    actor: RayNetworkActorHandle,
    for_system: str = "",
    **kwargs,
) -> HelperAdsorptionResult:
    """Run an adsorption search and write its result through the actor."""
    cluster_key = graph.get_key_for_metadata(False)
    gas_key = gas.get_key_for_metadata(False)
    if actor_call(
        actor,
        "exploration_can_be_finished",
        float(config.exploration.maxconfidence),
        cluster_key,
        gas_key,
    ):
        return HelperAdsorptionResult(
            result=None,
            message=(
                f"The adsorption for {cluster_key} with {gas_key} "
                "has been explored."
            ),
            for_cluster=cluster_key,
            for_gas=gas_key,
            for_system=for_system,
        )

    if not graph.ncore > 0:
        return HelperAdsorptionResult(
            result=None,
            message=f"Cluster {cluster_key} must have core.",
            for_cluster=cluster_key,
            for_gas=gas_key,
            for_system=for_system,
        )

    kwargs.pop("graph_label", None)
    kwargs.pop("raise_when_fail", None)
    result = compute_adsorption(
        gas=gas,
        config=config,
        graph=graph,
        cluster_key=cluster_key,
        gas_key=gas_key,
        for_system=for_system,
        **kwargs,
    )
    if result.result is not None:
        event_label = actor_call(
            actor,
            "found",
            result.result,
            gas_key,
            cluster_key,
            for_system=for_system,
            kind="adsorption",
            already_simplified=result.already_simplified,
            persist=False,
        )
        if str(result.result) not in event_label:
            result.message += (
                f" Simplify original {result.result} by threshold "
                f"{config.event.simplified_threshold:.2f}"
            )
    return result


@ray.remote
def task_match(
    config: Config,
    system: System,
    rxn_is_forward: bool,
    rxn_key: str,
    actor: RayNetworkActorHandle,
    **kwargs,
) -> tuple[str, bool, np.ndarray | None]:
    """Match a system against one event, reading the event from the actor."""
    info: EventInfo = actor_call(actor, "read_event_info", rxn_key)
    key = info.key_r if rxn_is_forward else info.key_p
    pattern = actor_call(actor, "read_sysgraph", key, "minima", True)
    return compute_match(
        config=config,
        system=system,
        rxn_is_forward=rxn_is_forward,
        rxn_key=rxn_key,
        pattern=pattern,
        tolerance=_actor_tolerance(config, actor, info.for_cluster),
    )


@ray.remote
def task_apply(
    rxn_key: str,
    config: Config,
    system: System | Atoms,
    match_mode: np.ndarray,
    actor: RayNetworkActorHandle,
    raise_when_fail: bool = True,
    forward: bool = True,
    **kwargs,
) -> tuple[str, bool, Atoms | str, float]:
    """Apply one event, reading the event from the actor."""
    info, rxn = actor_call(actor, "read_event", rxn_key)
    return compute_apply(
        config=config,
        system=system,
        rxn_key=rxn_key,
        forward=forward,
        match_mode=match_mode,
        rxn=rxn,
        raise_when_fail=raise_when_fail,
        tolerance=_actor_tolerance(config, actor, info.for_cluster),
    )


def _actor_tolerance(
    config: Config,
    actor: RayNetworkActorHandle,
    cluster_key: str,
) -> float:
    """Resolve the ITLEE delta via the actor, skipping the call if disabled."""
    if float(config.geometry.tolerance) <= 0:
        return 0.0
    return float(actor_call(actor, "tolerance_for_cluster", cluster_key))


# ----------------------------------------------------------------------
#     Pure-compute Ray tasks (zero Actor RPCs, used in stateless mode)
# ----------------------------------------------------------------------
@ray.remote
def pure_task_optimization(
    config: Config,
    graph: Cluster | Gas | System,
    graph_label: str,
    **kwargs,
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
    cluster: Cluster,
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
    cluster: Cluster,
    cluster_key: str,
    intermediate_atoms: Atoms,
    final_atoms: Atoms,
    *,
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
