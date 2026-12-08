"""The asynchronous Ray actor that owns the reaction network.

The actor is the single owner of :class:`ReactionNetwork` for a Ray run.
Every read and write of the network storage (recorder, scheduler, metadata
and the five databases) goes through this actor, so the workers never open
the ``event/`` storage themselves.

All methods are declared ``async`` to give callers an awaitable protocol,
but their bodies execute synchronously.  This is intentional: h5py/sqlite
handles and the pydantic state of ``ReactionNetwork`` are not designed for
concurrent access.  A method body without ``await`` runs atomically on the
actor's event loop, which keeps the single-writer invariant without setting
``max_concurrency``.  Do not add ``await`` inside these methods; an AST test
guards this invariant.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import ray
from ase import Atoms
from ray.actor import ActorClass, ActorProxy

from rxnetgen.config import Config
from rxnetgen.network import ReactionNetwork
from rxnetgen.network._clsnetwork import NETWORK_PATH_PREFIX
from rxnetgen.network._metadata import (
    _MetaDataBasic as MetaDataBasic,
)
from rxnetgen.network._recorder import OldNewRecorder4Confidence
from rxnetgen.reaction import EventBase, EventInfo
from rxnetgen.runner.common._base import find_clusters
from rxnetgen.runner.common._helper import (
    _tolerance_for_cluster,
    record_reconstruction,
)
from graphatoms.system import Cluster, Gas, SysGraph, System

__all__ = [
    "RayNetworkActor",
    "RayNetworkActorHandle",
    "create_network_actor",
]


class _RayNetworkActor:
    """The single owner of a :class:`ReactionNetwork` in a Ray run."""

    def __init__(self, config: Config) -> None:
        self._config = config
        self._network = ReactionNetwork(
            path=Path(config.outputs) / NETWORK_PATH_PREFIX,
            restart=bool(config.restart),
            format=config.event.db_format,
            remote_mode=False,
            config=config.event,
        )

    # ------------------------------------------------------------------
    #                          lifecycle
    # ------------------------------------------------------------------
    async def persistence(self) -> None:
        """Persist the recorder, scheduler and metadata to storage."""
        self._network.persistence()

    async def set_gas_sticking(self, dct: dict[str, float]) -> None:
        """Replace the gas sticking dictionary in the metadata."""
        self._network.metadata.basic.gas_sticking = dict(dct)

    # ------------------------------------------------------------------
    #                             reads
    # ------------------------------------------------------------------
    async def contain_sysgraph(
        self,
        key: str,
        type: Literal["minima", "ts", "gas", "cluster", "system"] | str,
    ) -> bool:
        return self._network.contain_sysgraph(key, type)

    async def read_atoms(
        self,
        key: str,
        type: Literal["minima", "ts", "gas", "cluster", "system"] | str,
    ) -> Atoms:
        return self._network.read_atoms(key, type)

    async def read_sysgraph(
        self,
        key: str,
        type: Literal["minima", "ts", "gas", "cluster", "system"] | str,
        return_sysgraph: bool = True,
    ) -> SysGraph | Cluster | Gas | System:
        return self._network.read_sysgraph(key, type, return_sysgraph)

    async def read_event_info(self, key: str) -> EventInfo:
        return self._network.read_event_info(key)

    async def read_event(self, key: str) -> tuple[EventInfo, EventBase]:
        return self._network.read_event(key)

    async def object_has_been_optimized(
        self,
        graph: Cluster | Gas | System,
    ) -> SysGraph | None:
        return self._network.object_has_been_optimized(graph)

    async def exploration_can_be_finished(
        self,
        confidence: float,
        cluster_key: str,
        gas_key: str | None = None,
    ) -> bool:
        return self._network.exploration_can_be_finished(
            confidence=confidence,
            cluster_key=cluster_key,
            gas_key=gas_key,
        )

    async def exploration_can_be_skipped(
        self,
        thetacutoff: float,
        diffpositions: np.ndarray,
        cluster_key: str,
    ) -> tuple[bool, float]:
        return self._network.exploration_can_be_skipped(
            thetacutoff=thetacutoff,
            diffpositions=diffpositions,
            cluster_key=cluster_key,
        )

    async def key_rxn(self) -> list[str]:
        return list(self._network.metadata.table.key_rxn)

    async def metadata_basic(self) -> MetaDataBasic:
        return self._network.metadata.basic

    async def db_system_items(self) -> dict[str, Atoms]:
        return dict(self._network.db_system.items())

    async def bkl_solver(
        self,
        matching_dct: dict[tuple[str, bool], np.ndarray],
        env_pressure: dict[str, float],
    ) -> tuple[pd.DataFrame, str, bool, float, float]:
        return self._network.metadata.bkl_solver(
            matching_dct=matching_dct,
            env_pressure=env_pressure,
        )

    # ------------------------------------------------------------------
    #                            writes
    # ------------------------------------------------------------------
    async def write_sysgraph(
        self,
        sysgraph: SysGraph,
        type: Literal["minima", "ts", "gas", "cluster", "system"] | str,
    ) -> bool:
        return self._network.write_sysgraph(sysgraph, type)

    async def found(
        self,
        event: EventBase | str,
        for_gas: str | None,
        for_cluster: str,
        *,
        for_system: str | None = None,
        persist: bool = True,
    ) -> str:
        return self._network.found(
            event,
            for_gas=for_gas,
            for_cluster=for_cluster,
            for_system=for_system,
            persist=persist,
        )

    async def find_clusters(
        self,
        system: System,
        gas_lst: list[Gas],
    ) -> tuple[dict[tuple[bool, int, str], Cluster], float]:
        """Enumerate clusters with the ITLEE pass on the owned registry."""
        result = find_clusters(
            self._config,
            system,
            gas_lst,
            None,
            equivalence=self._network.equivalence,
        )
        self._network.persistence_equivalence()
        return result

    async def tolerance_for_cluster(self, cluster_key: str) -> float:
        """Return the per-cluster ITLEE delta (0 disables tolerance)."""
        return _tolerance_for_cluster(self._config, self._network, cluster_key)

    async def record_reconstruction(
        self,
        rxn_key: str,
        rmsd: float,
    ) -> tuple[bool, float, float]:
        """Run the L3a reconstruction check for an applied event."""
        info, rxn = self._network.read_event(rxn_key)
        return record_reconstruction(
            config=self._config,
            network=self._network,
            for_cluster=info.for_cluster,
            rmsd=rmsd,
            n_atoms=min(len(rxn.R), len(rxn.P)),
        )

    async def record_skip(self, cluster_key: str) -> None:
        self._network.recorder.cluster.setdefault(
            cluster_key,
            OldNewRecorder4Confidence(),
        ).found_skip()

    async def add_adsorption(self, graph_label: str) -> None:
        self._network.recorder.adsorption.add(graph_label)

    async def filter_bulk_candidates(
        self,
        cluster_key: str,
        candidate_keys: list[str],
    ) -> list[str]:
        """Return candidate keys not yet recorded in ``recorder.bulk``."""
        explored = self._network.recorder.bulk
        return [
            k for k in candidate_keys if f"{cluster_key}@{k}" not in explored
        ]

    async def add_bulk(self, graph_label: str) -> None:
        """Record one explored bulk NEB candidate."""
        self._network.recorder.bulk.add(graph_label)


RayNetworkActor: ActorClass[_RayNetworkActor] = ray.remote(
    num_cpus=0,
)(_RayNetworkActor)

RayNetworkActorHandle = ActorProxy[_RayNetworkActor]


def create_network_actor(config: Config) -> RayNetworkActorHandle:
    """Create the reaction-network actor for one Ray run."""
    return RayNetworkActor.remote(config)
