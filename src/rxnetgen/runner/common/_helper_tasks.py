"""The extended helper functions for exploration and optimization.

These helper functions only run calculation, and check the result.
They also check whether the calculation is necessary and output logger.
"""

from collections.abc import Callable
import dataclasses as dc
from io import StringIO
from typing import Any, Literal, Protocol

import numpy as np
from ase import Atoms

from rxnetgen.config import Config
from rxnetgen.network import ReactionNetwork
from rxnetgen.runner.common import _helper as funcs
from rxnetgen.runner.common._helper import get_calculator
from rxnetgen.runner.common._base import (
    LOGURU_FORMAT,
    LOGURU_FORMAT_LENGTH,
    Core,
    Logger,
)
from rxnetgen.reaction import Adsorption, Desorption, Reaction
from graphatoms.system import Cluster, Gas, SysGraph, System
from rxnetgen.utils.asetools import call_dimer_displace

__all__ = [
    "NetworkLike",
    "helper_dimer",
    "helper_adsorption",
    "helper_neb",
    "helper_optimization",
    "compute_optimization",
    "compute_dimer",
    "compute_neb",
    "compute_adsorption",
    "HelperOptimizationResult",
    "HelperAdsorptionResult",
    "HelperDimerResult",
    "HelperNebResult",
    "HelperResult",
]


class NetworkLike(Protocol):
    """The subset of :class:`ReactionNetwork` used by the helpers.

    The ray runner injects a proxy that forwards these calls to a
    ``ReactionNetwork`` ray actor, so the helpers can be shared between the
    local and the distributed execution modes.
    """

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
        *args,
        cluster_key: str,
        gas_key: str | None = None,
        **kwargs,
    ) -> bool: ...

    def exploration_can_be_skipped(
        self,
        thetacutoff: float,
        diffpositions: np.ndarray,
        *args,
        cluster_key: str | None,
        **kwargs,
    ) -> tuple[bool, float]: ...

    def reformat_message(self, msg: str) -> str: ...


def _get_network(
    config: Config,
    network: NetworkLike | None,
) -> NetworkLike:
    if network is not None:
        return network
    return ReactionNetwork.from_config(config, restart=True, remote_mode=True)


@dc.dataclass
class HelperResult:
    result: Any
    message: str
    cost_time: float | None = None


@dc.dataclass
class HelperOptimizationResult(HelperResult):
    result: Cluster | Gas | System | None


def helper_optimization(
    config: Config,
    graph: Cluster | Gas | System,
    *,
    allow_hash_change: bool = True,
    allow_not_connected: bool = False,
    run_vibration: bool = True,
    deep_copy: bool = True,
    network: NetworkLike | None = None,
    **kwargs,
) -> HelperOptimizationResult:
    """Optimize the input graph, analyze its vibrations and check it.

    Parameters:
        config(Config):  The configuration object.
        graph(Cluster | Gas | System):  The graph to optimization.
        allow_hash_change: Whether to allow the hash change after optimization.
        run_vibration: Whether to run the vibration check after optimization.
        deep_copy: Whether to deep copy the optimized graph.
    """
    assert isinstance(graph, Cluster | Gas | System), (
        "The `graph` must be a Cluster, Gas, or System."
    )
    log_container, logger = (
        StringIO(),
        Logger(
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
        ),
    )
    network = _get_network(config, network)
    logger.add(log_container, level="DEBUG", format=LOGURU_FORMAT)

    # --------------------------------------------
    #  check whether the graph has been optimized
    # --------------------------------------------
    use_pos_uuid = network.get_use_position_uuid(graph)
    graph_label = graph.get_key_for_metadata(use_pos_uuid)
    result = network.object_has_been_optimized(graph=graph)
    if result is not None:
        msg = f"Read '{graph_label}' from the DB for {result}."
        logger.info(network.reformat_message(msg))
        if not isinstance(result, Cluster | Gas | System):
            msg = f"Unknown type of result: {type(result)}. "
            msg += "Only Cluster, Gas, and System are allowed."
            logger.error(network.reformat_message(msg))
            return HelperOptimizationResult(
                result=None,
                message=log_container.getvalue()[LOGURU_FORMAT_LENGTH:],
            )
        else:
            return HelperOptimizationResult(
                result=result,
                message=log_container.getvalue()[LOGURU_FORMAT_LENGTH:],
            )

    # --------------------------------------------
    #               optimize the graph
    # --------------------------------------------
    result, label, cost_time = funcs.helper_optimization(
        graph=graph,
        config=config,
        **(
            kwargs
            | dict(
                graph_label=graph_label,
                allow_hash_change=allow_hash_change,
                allow_not_connected=allow_not_connected,
                run_vibration=run_vibration,
                raise_when_fail=False,
                deep_copy=deep_copy,
            )
        ),
    )
    msg = f"CostTime={cost_time:.2f} for "
    if isinstance(result, Gas | Cluster | System):
        msg += f"Optimization (success) for {label}({result})."
        logger.info(network.reformat_message(msg))
        return HelperOptimizationResult(
            result=result,
            message=log_container.getvalue()[LOGURU_FORMAT_LENGTH:],
            cost_time=cost_time,
        )
    elif isinstance(result, str):
        logger.error(network.reformat_message(msg + result))
        return HelperOptimizationResult(
            result=None,
            message=log_container.getvalue()[LOGURU_FORMAT_LENGTH:],
            cost_time=cost_time,
        )
    else:
        msg += f"Unknown type of result for optimization: {type(result)}. "
        msg += "Only Cluster, Gas, and System are allowed."
        logger.error(network.reformat_message(msg))
        return HelperOptimizationResult(
            result=None,
            message=log_container.getvalue()[LOGURU_FORMAT_LENGTH:],
            cost_time=cost_time,
        )


@dc.dataclass
class HelperDimerResult(HelperResult):
    result: Reaction | Desorption | None
    displacement_trajectory: np.ndarray | None = None
    has_been_finished: bool = False
    is_skipped: bool = False
    is_failed: bool = False
    for_cluster: str = ""
    for_system: str = ""


def helper_dimer(
    config: Config,
    cluster: Cluster,
    *,
    allow_fixed_bonds_change: bool = False,
    allow_desorption: bool | Literal["all", "input"] = "all",
    allow_metal_element_in_gas: bool = False,
    displacement: np.ndarray | None = None,
    for_system: str = "",
    deep_copy: bool = True,
    network: NetworkLike | None = None,
    **kwargs,
) -> HelperDimerResult:
    """Dimer search for transition state.

    Parameters:
        config(Config):  The configuration object.
        cluster(Cluster):  The cluster to dimer search.
        allow_fixed_bonds_change: Whether to
            allow the fixed bonds change after dimer.
        allow_desorption: Whether to
            allow the desorption of the gas after dimer search.
                If 'all', then allow the desorption
                    of all the gas molecules.
                If 'input', then allow the desorption of
                    the gas molecules only in the input file.
        deep_copy: Whether to deep copy the optimized graph.
    """
    assert isinstance(cluster, Cluster), "The `cluster` must be a Cluster."
    log_container, logger = (
        StringIO(),
        Logger(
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
        ),
    )
    network = _get_network(config, network)
    logger.add(log_container, level="DEBUG", format=LOGURU_FORMAT)

    # -----------------------------------------------------------
    # check whether the cluster has been explored
    # -----------------------------------------------------------
    use_pos_uuid = network.get_use_position_uuid(cluster)
    cluster_key = cluster.get_key_for_metadata(use_pos_uuid)
    if network.exploration_can_be_finished(
        confidence=config.exploration.maxconfidence,
        cluster_key=cluster_key,
    ):
        msg = f"the cluster {cluster_key} has been explored."
        # logger.info(network.reformat_message(msg))
        return HelperDimerResult(
            result=None,
            message=msg,
            has_been_finished=True,
            for_cluster=cluster_key,
            for_system=for_system,
        )

    # -----------------------------------------------------------
    # check if the cluster is at a minimum & prepare something
    # -----------------------------------------------------------
    if not cluster.check_minima(
        fmax=float(config.event.max_force),
        fqmin=float(config.event.min_frequency),
    ):
        msg = f"Cluster {cluster_key} is not at a minimum."
        # logger.error(network.reformat_message(msg))
        return HelperDimerResult(
            result=None,
            message=msg,
            is_failed=True,
            for_cluster=cluster_key,
            for_system=for_system,
        )

    # -----------------------------------------------------------
    # check whether this dimer search can be skipped
    # -----------------------------------------------------------
    thetacutoff = float(config.exploration.thetacutoff)
    if displacement is None and thetacutoff > 0:
        displacement = call_dimer_displace(
            atoms=cluster.to_ase().copy(),
            parse_mask_from_atoms=True,
            calc=get_calculator(config),
            mask=None,
        )
        can_be_skip, cosine = network.exploration_can_be_skipped(
            cluster_key=cluster_key,
            thetacutoff=thetacutoff,
            diffpositions=displacement,
        )
        if can_be_skip:
            msg = f"Skip {cluster_key} exploration. Cosine={cosine:.4f}."
            return HelperDimerResult(
                result=None,
                message=msg,
                is_skipped=True,
                for_cluster=cluster_key,
                for_system=for_system,
            )

    # -----------------------------------------------------------
    # do dimer search
    # -----------------------------------------------------------
    rxn_or_msg, (_, lst), cost_time, _ = funcs.helper_dimer(
        config=config,
        graph=cluster,
        **(
            kwargs
            | dict(
                graph_label=cluster_key,
                allow_fixed_bonds_change=allow_fixed_bonds_change,
                allow_metal_element_in_gas=allow_metal_element_in_gas,
                allow_desorption=allow_desorption,
                displacement=displacement,
                raise_when_fail=False,
                deep_copy=deep_copy,
            )
        ),
    )
    arr = np.array([a.positions for a in lst])
    if isinstance(rxn_or_msg, str):
        msg = f"Dimer search for {cluster_key} failed by "
        msg += f"{cost_time:.2f} seconds because of {rxn_or_msg}"
        return HelperDimerResult(
            result=None,
            message=msg,
            is_failed=True,
            displacement_trajectory=arr,
            for_cluster=cluster_key,
            for_system=for_system,
            cost_time=cost_time,
        )
    else:
        msg = f"Dimer search for {cluster_key} successfully, and"
        msg += f" got {rxn_or_msg} by {cost_time:.2f} seconds."
        return HelperDimerResult(
            result=rxn_or_msg,
            message=msg,
            displacement_trajectory=arr,
            for_cluster=cluster_key,
            for_system=for_system,
            cost_time=cost_time,
        )


@dc.dataclass
class HelperNebResult(HelperResult):
    result: Reaction | None
    trajectory: np.ndarray | None = None
    candidate_key: str = ""
    for_cluster: str = ""
    for_system: str = ""
    is_failed: bool = False


def helper_neb(
    config: Config,
    cluster: Cluster,
    intermediate_atoms: Atoms,
    final_atoms: Atoms,
    *,
    candidate_key: str = "",
    for_system: str = "",
    allow_fixed_bonds_change: bool = False,
    nimages: int = 5,
    deep_copy: bool = True,
    network: NetworkLike | None = None,
    **kwargs,
) -> HelperNebResult:
    """NEB search for transition state of a bulk candidate path.

    The initial state is the `cluster` itself, while the
    `intermediate_atoms` and the `final_atoms` are the two states of one
    Voronoi edge of the cluster's core atom (see
    `rxnetgen.utils.aseqhull.get_voronoi_candidates`).

    Parameters:
        config(Config):  The configuration object.
        cluster(Cluster):  The bulk cluster to be explored
            (i.e. the initial state).
        intermediate_atoms(Atoms): The intermediate state of the NEB band.
        final_atoms(Atoms): The final state of the NEB band.
        candidate_key: The key of the Voronoi-edge candidate
            (see `rxnetgen.utils.aseqhull.get_voronoi_candidates`).
        for_system: The key of the system which the cluster belongs to.
        allow_fixed_bonds_change: Whether to
            allow the fixed bonds change after NEB.
        nimages: The number of images of the NEB band.
        deep_copy: Whether to deep copy the optimized graph.
    """
    assert isinstance(cluster, Cluster), "The `cluster` must be a Cluster."
    network = _get_network(config, network)
    use_pos_uuid = network.get_use_position_uuid(cluster)
    cluster_key = cluster.get_key_for_metadata(use_pos_uuid)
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
        deep_copy=deep_copy,
        **kwargs,
    )


@dc.dataclass
class HelperAdsorptionResult(HelperResult):
    result: Adsorption | None
    for_cluster: str = ""
    for_gas: str = ""
    for_system: str = ""


def helper_adsorption(
    gas: Gas,
    config: Config,
    graph: Cluster | System,
    *,
    initial_atoms: Atoms | None = None,
    allow_fixed_atoms_adsorption: bool = False,
    for_system: str = "",
    deep_copy: bool = True,
    network: NetworkLike | None = None,
    **kwargs,
) -> HelperAdsorptionResult:
    """Helper function for adsorption process."""
    log_container, logger = (
        StringIO(),
        Logger(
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
        ),
    )
    network = _get_network(config, network)
    logger.add(log_container, level="DEBUG", format=LOGURU_FORMAT)
    cluster_key = graph.get_key_for_metadata(False)
    gas_key = gas.get_key_for_metadata(False)

    # ---------------------------------------------
    # check if the adsorption has been explored
    # ---------------------------------------------
    if network.exploration_can_be_finished(
        confidence=config.exploration.maxconfidence,
        cluster_key=cluster_key,
        gas_key=gas_key,
    ):
        msg = f"The adsorption for {cluster_key} with "
        msg += f"{gas_key} has been explored."
        logger.info(network.reformat_message(msg))
        return HelperAdsorptionResult(
            result=None,
            message=msg,
            for_cluster=cluster_key,
            for_gas=gas_key,
            for_system=for_system,
        )

    # ---------------------------------------------
    # check ncore for adsorption
    # ---------------------------------------------
    if not graph.ncore > 0:
        msg = f"Cluster {cluster_key} must have core."
        # logger.error(network.reformat_message(msg))
        return HelperAdsorptionResult(
            result=None,
            message=msg,
            for_cluster=cluster_key,
            for_gas=gas_key,
            for_system=for_system,
        )

    # ---------------------------------------------
    # do adsorption
    # ---------------------------------------------
    rxn_or_msg, _, cost_time, _ = funcs.helper_adsorption(
        gas=gas,
        graph=graph,
        config=config,
        **(
            kwargs
            | dict(
                initial_atoms=initial_atoms,
                graph_label=f"{cluster_key}_{gas_key}",
                allow_fixed_atoms_adsorption=allow_fixed_atoms_adsorption,
                allow_hash_change=True,
                raise_when_fail=False,
                deep_copy=deep_copy,
            )
        ),
    )
    msg = f"Adsorption search {cluster_key} with {gas_key} " + r"{}"
    msg += f" by {cost_time:.2f} seconds because of {rxn_or_msg}"
    if isinstance(rxn_or_msg, str):
        msg = msg.format("failed")
        logger.error(network.reformat_message(msg))
        return HelperAdsorptionResult(
            result=None,
            message=msg,
            for_cluster=cluster_key,
            for_gas=gas_key,
            for_system=for_system,
        )
    else:
        msg = msg.format("successfully")
        return HelperAdsorptionResult(
            result=rxn_or_msg,
            message=msg,
            for_cluster=cluster_key,
            for_gas=gas_key,
            for_system=for_system,
        )


# ============================================================
# Pure-compute counterparts used by the Ray task layer.
# They never construct a ReactionNetwork; the Ray tasks perform
# the network checks and writes through the actor.
# ============================================================
def _new_helper_logger():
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
    config: Config,
    graph: Cluster | Gas | System,
    graph_label: str,
    *,
    allow_hash_change: bool = False,
    allow_not_connected: bool = False,
    run_vibration: bool = True,
    deep_copy: bool = True,
) -> HelperOptimizationResult:
    """Optimize a graph without touching the reaction network."""
    _, logger = _new_helper_logger()
    result, label, cost_time = funcs.helper_optimization(
        graph=graph,
        config=config,
        graph_label=graph_label,
        allow_hash_change=allow_hash_change,
        allow_not_connected=allow_not_connected,
        run_vibration=run_vibration,
        raise_when_fail=False,
        deep_copy=deep_copy,
    )
    if isinstance(result, Gas | Cluster | System):
        msg = f"CostTime={cost_time:.2f} for "
        msg += f"Optimization (success) for {label}({result})."
        logger.info(msg)
        return HelperOptimizationResult(
            result=result,
            message=msg,
            cost_time=cost_time,
        )
    elif isinstance(result, str):
        msg = f"CostTime={cost_time:.2f} for optimization failure: {result}"
        logger.error(msg)
        return HelperOptimizationResult(
            result=None,
            message=msg,
            cost_time=cost_time,
        )
    msg = f"Unknown type of result for optimization: {type(result)}."
    logger.error(msg)
    return HelperOptimizationResult(
        result=None,
        message=msg,
        cost_time=cost_time,
    )


def compute_dimer(
    config: Config,
    cluster: Cluster,
    cluster_key: str,
    *,
    displacement: np.ndarray | None = None,
    allow_fixed_bonds_change: bool = False,
    allow_desorption: bool | Literal["all", "input"] = "all",
    allow_metal_element_in_gas: bool = False,
    for_system: str = "",
    gas_lookup: Callable[[str], Gas | None] | None = None,
    deep_copy: bool = True,
) -> HelperDimerResult:
    """Run the dimer search without touching the reaction network."""
    _, logger = _new_helper_logger()
    rxn_or_msg, (_, lst), cost_time, _ = funcs.helper_dimer(
        config=config,
        graph=cluster,
        graph_label=cluster_key,
        allow_fixed_bonds_change=allow_fixed_bonds_change,
        allow_metal_element_in_gas=allow_metal_element_in_gas,
        allow_desorption=allow_desorption,
        displacement=displacement,
        raise_when_fail=False,
        deep_copy=deep_copy,
        gas_lookup=gas_lookup,
        allow_network_read=False,
    )
    arr = np.array([a.positions for a in lst])
    if isinstance(rxn_or_msg, str):
        msg = f"Dimer search for {cluster_key} failed by "
        msg += f"{cost_time:.2f} seconds because of {rxn_or_msg}"
        logger.error(msg)
        return HelperDimerResult(
            result=None,
            message=msg,
            is_failed=True,
            displacement_trajectory=arr,
            for_cluster=cluster_key,
            for_system=for_system,
            cost_time=cost_time,
        )
    msg = f"Dimer search for {cluster_key} successfully, and"
    msg += f" got {rxn_or_msg} by {cost_time:.2f} seconds."
    logger.info(msg)
    return HelperDimerResult(
        result=rxn_or_msg,
        message=msg,
        displacement_trajectory=arr,
        for_cluster=cluster_key,
        for_system=for_system,
        cost_time=cost_time,
    )


def compute_neb(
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
    **kwargs,
) -> HelperNebResult:
    """Run the NEB search without touching the reaction network."""
    assert isinstance(cluster, Cluster), "The `cluster` must be a Cluster."
    if not cluster.check_minima(
        fmax=float(config.event.max_force),
        fqmin=float(config.event.min_frequency),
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
    arr = np.array([a.positions for a in lst[-int(nimages) :]])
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
    )


def compute_adsorption(
    gas: Gas,
    config: Config,
    graph: Cluster | System,
    cluster_key: str,
    gas_key: str,
    *,
    initial_atoms: Atoms | None = None,
    allow_fixed_atoms_adsorption: bool = False,
    for_system: str = "",
    deep_copy: bool = True,
) -> HelperAdsorptionResult:
    """Run the adsorption search without touching the reaction network."""
    _, logger = _new_helper_logger()
    rxn_or_msg, _, cost_time, _ = funcs.helper_adsorption(
        gas=gas,
        graph=graph,
        config=config,
        initial_atoms=initial_atoms,
        graph_label=f"{cluster_key}_{gas_key}",
        allow_fixed_atoms_adsorption=allow_fixed_atoms_adsorption,
        allow_hash_change=True,
        raise_when_fail=False,
        deep_copy=deep_copy,
    )
    msg = f"Adsorption search {cluster_key} with {gas_key} " + r"{}"
    msg += f" by {cost_time:.2f} seconds because of {rxn_or_msg}"
    if isinstance(rxn_or_msg, str):
        msg = msg.format("failed")
        logger.error(msg)
        return HelperAdsorptionResult(
            result=None,
            message=msg,
            for_cluster=cluster_key,
            for_gas=gas_key,
            for_system=for_system,
        )
    msg = msg.format("successfully")
    return HelperAdsorptionResult(
        result=rxn_or_msg,
        message=msg,
        for_cluster=cluster_key,
        for_gas=gas_key,
        for_system=for_system,
    )
