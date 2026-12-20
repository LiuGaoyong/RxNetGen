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
from typing import Any, Literal

import numpy as np
import pandas as pd
import ray
from ase import Atoms
from ray.actor import ActorClass, ActorProxy

from rxnetgen.config import Config, effective_taw_ev
from rxnetgen.network import ReactionNetwork
from rxnetgen.network._attempt import (
    AttemptAuditRecord,
    AttemptKind,
)
from rxnetgen.network._clsnetwork import NETWORK_PATH_PREFIX
from rxnetgen.network._metadata import (
    _MetaDataBasic as MetaDataBasic,
)
from rxnetgen.network._recorder import OldNewRecorder4Confidence
from rxnetgen.network._stopping import build_stopping_rule
from rxnetgen.network._superbasin import ChannelRate
from rxnetgen.reaction import EventBase, EventInfo
from rxnetgen.runner.common._base import (
    find_clusters,
    system_is_ready_for_exploration,
)
from rxnetgen.runner.common._helper import (
    _tolerance_for_cluster,
    compute_bkl_nmatched_override,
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

    async def batch_read_atoms(
        self,
        keys: list[str],
        type: Literal["minima", "ts", "gas", "cluster", "system"] | str,
    ) -> dict[str, Atoms]:
        """Return ``{key: Atoms}`` for all cached keys in a single RPC."""
        out: dict[str, Atoms] = {}
        for key in keys:
            if self._network.contain_sysgraph(key, type):
                out[key] = self._network.read_atoms(key, type)
        return out

    async def batch_read_sysgraphs(
        self,
        keys: list[str],
        type: Literal["minima", "ts", "gas", "cluster", "system"] | str,
        return_sysgraph: bool = False,
    ) -> dict[str, SysGraph | Cluster | Gas | System]:
        """Return ``{key: SysGraph}`` for all cached keys in a single RPC."""
        out: dict[str, SysGraph | Cluster | Gas | System] = {}
        for key in keys:
            if self._network.contain_sysgraph(key, type):
                out[key] = self._network.read_sysgraph(
                    key, type, return_sysgraph
                )
        return out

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

    async def read_event_apply_info(
        self,
        key: str,
    ) -> tuple[EventInfo, Any, float]:
        """Read TS-free ``(info, ApplyPayload, tolerance)`` in a single RPC."""
        info, payload = self._network.read_event_for_apply(key)
        tol = (
            float(
                _tolerance_for_cluster(
                    self._config, self._network, info.for_cluster
                )
            )
            if float(self._config.geometry.tolerance) > 0.0
            else 0.0
        )
        return info, payload, tol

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

    async def db_system_graphs(self) -> dict[str, System]:
        """Return all stored ``System`` objects without Atoms round-trips."""
        keys = list(self._network.db_system.keys())
        if not keys:
            return {}
        return {
            k: self._network.read_sysgraph(k, "system", False)  # type: ignore[misc]
            for k in keys
        }

    async def bkl_solver(
        self,
        matching_dct: dict[tuple[str, bool], np.ndarray | int],
        env_pressure: dict[str, float],
        rate_overrides: dict[tuple[str, bool], float] | None = None,
    ) -> tuple[pd.DataFrame, str, bool, float, float]:
        has_arrays = any(
            not isinstance(v, int | np.integer) for v in matching_dct.values()
        )
        nmatched_override = None
        if has_arrays:
            reuse_mode = str(
                getattr(self._config.event, "reuse_mode", "subgraph")
            ).lower()
            nmatched_override = compute_bkl_nmatched_override(
                self._network,
                matching_dct,  # type: ignore[arg-type]
                reuse_mode=reuse_mode,
            )
        return self._network.metadata.bkl_solver(
            matching_dct=matching_dct,
            env_pressure=env_pressure,
            nmatched_override=nmatched_override,
            rate_overrides=rate_overrides,
        )

    async def build_channels_for_matching(
        self,
        matching_dct: dict[tuple[str, bool], np.ndarray | int],
    ) -> list[ChannelRate]:
        """Build :class:`ChannelRate` list for ``matching_dct`` in 1 RPC."""
        has_arrays = any(
            not isinstance(v, int | np.integer) for v in matching_dct.values()
        )
        nmatched_override = None
        if has_arrays:
            reuse_mode = str(
                getattr(self._config.event, "reuse_mode", "subgraph")
            ).lower()
            nmatched_override = compute_bkl_nmatched_override(
                self._network,
                matching_dct,  # type: ignore[arg-type]
                reuse_mode=reuse_mode,
            )
        return self._network.metadata.build_channels(
            matching_dct, nmatched_override=nmatched_override
        )

    async def read_events_for_recycle(
        self,
        rxn_keys: list[str],
    ) -> dict[str, tuple[EventInfo, EventBase]]:
        """Read full ``(EventInfo, EventBase)`` pairs for recycling in 1 RPC."""
        out: dict[str, tuple[EventInfo, EventBase]] = {}
        for rk in dict.fromkeys(rxn_keys):
            out[rk] = self._network.read_event(rk)
        return out

    # ------------------------------------------------------------------
    #                            writes
    # ------------------------------------------------------------------
    async def write_sysgraph(
        self,
        sysgraph: SysGraph,
        type: Literal["minima", "ts", "gas", "cluster", "system"] | str,
    ) -> bool:
        return self._network.write_sysgraph(sysgraph, type)

    async def batch_write_sysgraph(
        self,
        items: list[tuple[SysGraph, str]],
    ) -> list[bool]:
        """Write multiple ``SysGraph`` objects in a single actor RPC."""
        return [
            self._network.write_sysgraph(graph, kind) for graph, kind in items
        ]

    async def found(
        self,
        event: EventBase | str | None,
        for_gas: str | None,
        for_cluster: str,
        *,
        for_system: str | None = None,
        persist: bool = True,
        kind: AttemptKind | None = None,
        already_simplified: bool = False,
        matched_event_hash: str | None = None,
        is_early: bool = False,
        is_pre_vib: bool = False,
        ts_disp_flat: np.ndarray | None = None,
        ts_mode_flat: np.ndarray | None = None,
        audit: AttemptAuditRecord | None = None,
    ) -> str:
        return self._network.found(
            event,
            for_gas=for_gas,
            for_cluster=for_cluster,
            for_system=for_system,
            persist=persist,
            kind=kind,
            already_simplified=already_simplified,
            matched_event_hash=matched_event_hash,
            is_early=is_early,
            is_pre_vib=is_pre_vib,
            ts_disp_flat=ts_disp_flat,
            ts_mode_flat=ts_mode_flat,
            audit=audit,
        )

    def _collect_cached_clusters(
        self,
        graphs: dict[Any, Cluster | System] | list[tuple[str, str]],
    ) -> dict[Any, Cluster | System]:
        found: dict[Any, Cluster | System] = {}
        if isinstance(graphs, list):
            for key, kind in graphs:
                if not self._network.contain_sysgraph(key, kind):
                    continue
                cached = self._network.read_sysgraph(key, kind, False)
                if (kind == "cluster" and isinstance(cached, Cluster)) or (
                    kind == "system"
                    and isinstance(cached, System)
                    and system_is_ready_for_exploration(self._config, cached)
                ):
                    found[key] = cached
            return found
        for key, graph in graphs.items():
            cached = self._network.object_has_been_optimized(graph)
            if (
                isinstance(cached, Cluster)
                or isinstance(cached, System)
                and system_is_ready_for_exploration(self._config, cached)
            ):
                found[key] = cached
        return found

    def _build_exploration_snapshot(
        self,
        cluster_keys: list[str] | None = None,
        *,
        known_event_keys: set[str] | list[str] | None = None,
        known_gas_keys: set[str] | list[str] | None = None,
    ) -> dict[str, Any]:
        stopping_rule = build_stopping_rule(
            self._config.exploration,
            temperature=float(self._config.event.temperature),
        )
        confidence = float(self._config.exploration.maxconfidence)
        keys_to_check = (
            list(cluster_keys)
            if cluster_keys is not None
            else list(self._network.recorder.cluster.keys())
        )
        finished_clusters: set[str] = set()
        cluster_next_dir_ids: dict[str, int] = {}
        cluster_ip_sps_disabled: dict[str, bool] = {}
        cluster_pre_ts_vib_disabled: dict[str, bool] = {}
        cluster_min_ea: dict[str, float | None] = {}
        for ck in keys_to_check:
            rec = self._network.recorder.cluster.get(ck)
            if rec is not None:
                cluster_next_dir_ids[ck] = int(rec.next_dir_id)
                cluster_ip_sps_disabled[ck] = bool(rec.ip_sps_disabled)
                cluster_pre_ts_vib_disabled[ck] = bool(rec.pre_ts_vib_disabled)
                cluster_min_ea[ck] = rec.min_ea
                if self._network.exploration_can_be_finished(
                    confidence=confidence,
                    cluster_key=ck,
                    stopping_rule=stopping_rule,
                ):
                    finished_clusters.add(ck)
            else:
                cluster_next_dir_ids[ck] = 0
                cluster_ip_sps_disabled[ck] = False
                cluster_pre_ts_vib_disabled[ck] = False
                cluster_min_ea[ck] = None

        skip_gases = set(known_gas_keys) if known_gas_keys else set()
        gas_cache: dict[str, Gas] = {}
        for gk in self._network.db_gas:
            if gk in skip_gases:
                continue
            loaded_g = self._network.read_sysgraph(gk, "gas")
            assert isinstance(loaded_g, Gas)
            gas_cache[gk] = loaded_g

        if cluster_keys is not None:
            known_sps: dict[
                str, tuple[list[str], np.ndarray, np.ndarray | None]
            ] = {}
            soft_modes: dict[str, np.ndarray] = {}
            for ck in keys_to_check:
                sp = self._network.scheduler.get_known_sps(ck)
                if sp is not None:
                    known_sps[ck] = sp
                sm = self._network.scheduler.get_soft_modes(ck)
                if sm is not None:
                    soft_modes[ck] = sm
        else:
            known_sps = self._network.scheduler.export_all_known_sps()
            soft_modes = self._network.scheduler.export_all_soft_modes()

        return {
            "finished_clusters": finished_clusters,
            "cluster_next_dir_ids": cluster_next_dir_ids,
            "cluster_ip_sps_disabled": cluster_ip_sps_disabled,
            "cluster_pre_ts_vib_disabled": cluster_pre_ts_vib_disabled,
            "cluster_min_ea": cluster_min_ea,
            "finished_adsorptions": set(self._network.recorder.adsorption),
            "explored_bulk": set(self._network.recorder.bulk),
            "known_events": self._network.get_known_event_fingerprints(
                exclude_keys=known_event_keys
            ),
            "known_sps": known_sps,
            "soft_modes": soft_modes,
            "gas_cache": gas_cache,
        }

    async def batch_object_has_been_optimized(
        self,
        graphs: dict[Any, Cluster],
    ) -> dict[Any, Cluster]:
        """Check optimization cache for many clusters in a single RPC."""
        return self._collect_cached_clusters(graphs)

    async def get_exploration_snapshot(
        self,
        cluster_keys: list[str] | None = None,
        known_event_keys: set[str] | list[str] | None = None,
        known_gas_keys: set[str] | list[str] | None = None,
    ) -> dict[str, Any]:
        """Export exploration state, known events, Known-SPs & gas cache."""
        return self._build_exploration_snapshot(
            cluster_keys,
            known_event_keys=known_event_keys,
            known_gas_keys=known_gas_keys,
        )

    async def prepare_exploration_batch(
        self,
        graphs: dict[Any, Cluster | System] | list[tuple[str, str]],
        known_event_keys: set[str] | list[str] | None = None,
        known_gas_keys: set[str] | list[str] | None = None,
    ) -> tuple[dict[Any, Cluster | System], dict[str, Any]]:
        """Fuse cluster optimization cache check and exploration snapshot."""
        cached = self._collect_cached_clusters(graphs)
        ck_list = (
            [k for k, _ in graphs]
            if isinstance(graphs, list)
            else list(graphs.keys())
        )
        snapshot = self._build_exploration_snapshot(
            ck_list,
            known_event_keys=known_event_keys,
            known_gas_keys=known_gas_keys,
        )
        return cached, snapshot

    async def finish_exploration_batch(
        self,
        unfinished_cluster_keys: list[str],
    ) -> dict[str, Any]:
        """Collect coverage stats for unfinished clusters and persist once."""
        taw_ev, _ = effective_taw_ev(
            self._config.exploration,
            float(self._config.event.temperature),
        )
        cov_map = {
            ck: self._network.coverage_stats(ck, taw_ev=taw_ev)
            for ck in unfinished_cluster_keys
        }
        self._network.persistence()
        return cov_map

    def _apply_batch_write_sysgraph(
        self, item: dict[str, Any]
    ) -> dict[str, Any]:
        """Handle a ``write_sysgraph`` entry inside ``record_attempt_batch``."""
        is_new = self._network.write_sysgraph(item["graph"], item["type"])
        ck_sm = item.get("cluster_key") or (
            item["graph"].get_key_for_metadata(False)
        )
        if (
            item["type"] in ("cluster", "system")
            and item.get("soft_modes") is not None
        ):
            self._network.set_cluster_soft_modes(
                ck_sm, item["soft_modes"], persist=False
            )
        ack_item: dict[str, Any] = {
            "op": "write_sysgraph",
            "is_new": is_new,
            "cluster_key": ck_sm,
        }
        if item.get("include_snapshot"):
            ack_item["snapshot"] = self._build_exploration_snapshot(
                [ck_sm],
                known_event_keys=list(self._network.metadata.table.key_rxn),
                known_gas_keys=list(self._network.db_gas.keys()),
            )
        return ack_item

    def _apply_batch_audit_toggle(
        self,
        op: str,
        item: dict[str, Any],
        stopped_in_batch: dict[str, int | None],
    ) -> dict[str, Any]:
        """Handle ``ip_sps_audit`` or ``pre_ts_vib_audit`` inside a batch."""
        ck = item["cluster_key"]
        item_dir = item.get("dir_id")
        if ck in stopped_in_batch and (
            item_dir is None or stopped_in_batch[ck] != item_dir
        ):
            return {
                "op": op,
                "cluster_key": ck,
                "disabled": False,
                "skipped": True,
            }
        fp_flag = bool(item["is_false_positive"])
        disabled = (
            self._network.record_ip_sps_audit(
                ck, is_false_positive=fp_flag, persist=False
            )
            if op == "ip_sps_audit"
            else self._network.record_pre_ts_vib_audit(
                ck, is_false_positive=fp_flag, persist=False
            )
        )
        return {"op": op, "cluster_key": ck, "disabled": disabled}

    def _apply_batch_close(
        self,
        item: dict[str, Any],
        stopped_in_batch: dict[str, int | None],
        *,
        confidence: float,
        stopping_rule: Any,
        taw_ev: float | None,
    ) -> dict[str, Any]:
        """Handle ``close_batch`` inside ``record_attempt_batch``."""
        ck = item["cluster_key"]
        if ck in stopped_in_batch:
            return {
                "op": "close_batch",
                "cluster_key": ck,
                "new_in_batch": 0,
                "finished": True,
                "skipped": True,
            }
        new_in_batch = self._network.close_cluster_batch(ck, persist=False)
        defer_stop = bool(
            item.get("defer_stop_on_zero", False) and new_in_batch == 0
        )
        finished = False
        cov = None
        if not defer_stop and self._network.exploration_can_be_finished(
            confidence=confidence,
            cluster_key=ck,
            stopping_rule=stopping_rule,
        ):
            finished = True
            stopped_in_batch[ck] = item.get("dir_id")
            cov = self._network.coverage_stats(ck, taw_ev=taw_ev)
        return {
            "op": "close_batch",
            "cluster_key": ck,
            "batch_id": item.get("batch_id"),
            "new_in_batch": new_in_batch,
            "finished": finished,
            "stop_dir_id": item.get("dir_id"),
            "coverage": cov,
            "known_sps": self._network.scheduler.get_known_sps(ck),
            "min_ea_ev": self._network.get_cluster_min_ea(ck),
        }

    def _apply_batch_found(
        self,
        item: dict[str, Any],
        stopped_in_batch: dict[str, int | None],
        *,
        confidence: float,
        stopping_rule: Any,
        taw_ev: float | None,
        taw_buf_ev: float,
    ) -> dict[str, Any]:
        """Handle ``found`` inside ``record_attempt_batch`` (Strategy 1)."""
        ck = item["for_cluster"]
        kind: AttemptKind = item.get("kind", "dimer")
        if kind == "dimer" and ck in stopped_in_batch:
            audit: AttemptAuditRecord | None = item.get("audit")
            if audit is not None:
                audit.is_late = True
                self._network.record_audit(audit)
            return {
                "op": "found",
                "cluster_key": ck,
                "dir_id": item.get("dir_id"),
                "is_late": True,
                "is_new": False,
                "finished": False,
            }
        label = self._network.found(
            item.get("event"),
            for_gas=item.get("for_gas"),
            for_cluster=ck,
            for_system=item.get("for_system"),
            persist=False,
            kind=kind,
            already_simplified=bool(item.get("already_simplified", False)),
            matched_event_hash=item.get("matched_event_hash"),
            is_early=bool(item.get("is_early", False)),
            is_pre_vib=bool(item.get("is_pre_vib", False)),
            is_pre_ts_vib=bool(item.get("is_pre_ts_vib", False)),
            is_high_barrier=bool(item.get("is_high_barrier", False)),
            ea_ev=item.get("ea_ev"),
            taw_ev=taw_ev if kind == "dimer" else None,
            buffer_ev=taw_buf_ev if kind == "dimer" else 0.0,
            ts_disp_flat=item.get("ts_disp_flat"),
            ts_mode_flat=item.get("ts_mode_flat"),
            audit=item.get("audit"),
        )
        if kind == "dimer" and item.get("dir_id") is not None:
            self._network.advance_cluster_dir_id(
                ck, int(item["dir_id"]) + 1, persist=False
            )
        ev = item.get("event")
        ev_hash = (
            str(item["matched_event_hash"])
            if item.get("matched_event_hash") is not None
            else (ev.hash if isinstance(ev, EventBase) else "")
        )
        finished = False
        cov = None
        if kind == "dimer" and item.get("check_finish", True):
            finished = self._network.exploration_can_be_finished(
                confidence=confidence,
                cluster_key=ck,
                stopping_rule=stopping_rule,
            )
            if finished:
                stopped_in_batch[ck] = item.get("dir_id")
                cov = self._network.coverage_stats(ck, taw_ev=taw_ev)
        fp = (
            self._network.get_event_fingerprint(ev_hash)
            if ev_hash and label.startswith("new")
            else None
        )
        return {
            "op": "found",
            "cluster_key": ck,
            "dir_id": item.get("dir_id"),
            "label": label,
            "event_hash": ev_hash,
            "is_new": label.startswith("new"),
            "is_late": False,
            "finished": finished,
            "stop_dir_id": item.get("dir_id") if finished else None,
            "coverage": cov,
            "fingerprint": fp,
        }

    async def record_attempt_batch(
        self,
        items: list[dict[str, Any]],
        *,
        persist: bool = False,
    ) -> list[dict[str, Any]]:
        """Atomically apply an ordered batch of exploration updates."""
        taw_ev, taw_buf_ev = effective_taw_ev(
            self._config.exploration,
            float(self._config.event.temperature),
        )
        stopping_rule = build_stopping_rule(
            self._config.exploration,
            temperature=float(self._config.event.temperature),
        )
        confidence = float(self._config.exploration.maxconfidence)
        stopped_in_batch: dict[str, int | None] = {}
        acks: list[dict[str, Any]] = []
        with self._network.batch_io():
            for item in items:
                op = item["op"]
                if op == "write_sysgraph":
                    acks.append(self._apply_batch_write_sysgraph(item))
                elif op == "audit_only":
                    self._network.record_audit(item["audit"])
                    acks.append({"op": op})
                elif op == "advance_dir_id":
                    ck = item["cluster_key"]
                    if ck in stopped_in_batch:
                        acks.append({"op": op, "skipped": True})
                    else:
                        self._network.advance_cluster_dir_id(
                            ck, int(item["next_dir_id"]), persist=False
                        )
                        acks.append({"op": op})
                elif op in ("ip_sps_audit", "pre_ts_vib_audit"):
                    acks.append(
                        self._apply_batch_audit_toggle(
                            op, item, stopped_in_batch
                        )
                    )
                elif op == "close_batch":
                    acks.append(
                        self._apply_batch_close(
                            item,
                            stopped_in_batch,
                            confidence=confidence,
                            stopping_rule=stopping_rule,
                            taw_ev=taw_ev,
                        )
                    )
                elif op == "add_adsorption":
                    self._network.mark_adsorption_done(
                        item["label"], persist=False
                    )
                    acks.append({"op": op, "label": item["label"]})
                elif op == "add_bulk":
                    self._network.mark_bulk_done(item["label"], persist=False)
                    acks.append({"op": op, "label": item["label"]})
                elif op == "found":
                    acks.append(
                        self._apply_batch_found(
                            item,
                            stopped_in_batch,
                            confidence=confidence,
                            stopping_rule=stopping_rule,
                            taw_ev=taw_ev,
                            taw_buf_ev=taw_buf_ev,
                        )
                    )
                else:
                    raise ValueError(f"Unknown batch op: {op!r}")
            if persist:
                self._network.persistence()
        return acks

    async def coverage_stats(self, cluster_key: str) -> Any:
        """Return Good-Turing / Chao1 diagnostics for one surface cluster."""
        return self._network.coverage_stats(cluster_key)

    async def export_match_bundle(
        self,
        rxn_keys: list[str] | None = None,
    ) -> tuple[list[tuple[str, bool, str, float]], dict[str, SysGraph]]:
        """Export all match specs and deduplicated minima patterns in 1 RPC."""
        keys = (
            list(rxn_keys)
            if rxn_keys is not None
            else list(self._network.metadata.table.key_rxn)
        )
        specs: list[tuple[str, bool, str, float]] = []
        pattern_store: dict[str, SysGraph] = {}
        use_tol = float(self._config.geometry.tolerance) > 0.0
        for rxn_key in keys:
            info = self._network.read_event_info(rxn_key)
            tol = (
                float(
                    _tolerance_for_cluster(
                        self._config, self._network, info.for_cluster
                    )
                )
                if use_tol
                else 0.0
            )
            for is_forward, pat_key in (
                (True, info.key_r),
                (False, info.key_p),
            ):
                if pat_key not in pattern_store:
                    pattern_store[pat_key] = self._network.read_sysgraph(
                        pat_key, "minima", True
                    )
                specs.append((rxn_key, is_forward, pat_key, tol))
        return specs, pattern_store

    async def export_dedup_match_bundle(
        self,
        rxn_keys: list[str] | None = None,
        cached_pat_keys: list[str] | None = None,
    ) -> tuple[
        list[tuple[str, float]],
        dict[tuple[str, float], list[tuple[str, bool]]],
        dict[str, SysGraph],
    ]:
        """Export pattern-deduplicated match specs and uncached patterns."""
        keys = (
            list(rxn_keys)
            if rxn_keys is not None
            else list(self._network.metadata.table.key_rxn)
        )
        cached_set = set(cached_pat_keys) if cached_pat_keys else set()
        pat_to_rxns: dict[tuple[str, float], list[tuple[str, bool]]] = {}
        new_patterns: dict[str, SysGraph] = {}
        use_tol = float(self._config.geometry.tolerance) > 0.0
        for rxn_key in keys:
            info = self._network.read_event_info(rxn_key)
            tol = (
                float(
                    _tolerance_for_cluster(
                        self._config, self._network, info.for_cluster
                    )
                )
                if use_tol
                else 0.0
            )
            for is_forward, pat_key in (
                (True, info.key_r),
                (False, info.key_p),
            ):
                pair_k = (pat_key, tol)
                pat_to_rxns.setdefault(pair_k, []).append((rxn_key, is_forward))
                if pat_key not in cached_set and pat_key not in new_patterns:
                    new_patterns[pat_key] = self._network.read_sysgraph(
                        pat_key, "minima", True
                    )
        return list(pat_to_rxns.keys()), pat_to_rxns, new_patterns

    async def export_apply_bundle_light(
        self,
        rxn_keys: list[str] | None = None,
        cached_rxn_keys: list[str] | None = None,
    ) -> tuple[dict[str, Any], dict[str, float]]:
        """Export TS-free ``ApplyPayload`` objects and tolerances in 1 RPC.

        When ``cached_rxn_keys`` is provided, only uncached ``ApplyPayload``
        objects are returned while ``tol_store`` still includes the latest
        per-event tolerances for all requested ``rxn_keys``.
        """
        keys = (
            list(rxn_keys)
            if rxn_keys is not None
            else list(self._network.metadata.table.key_rxn)
        )
        cached_set = set(cached_rxn_keys) if cached_rxn_keys else set()
        payload_store: dict[str, Any] = {}
        tol_store: dict[str, float] = {}
        use_tol = float(self._config.geometry.tolerance) > 0.0
        for rxn_key in keys:
            if rxn_key in cached_set:
                info = self._network.read_event_info(rxn_key)
            else:
                info, payload = self._network.read_event_for_apply(rxn_key)
                payload_store[rxn_key] = payload
            tol_store[rxn_key] = (
                float(
                    _tolerance_for_cluster(
                        self._config, self._network, info.for_cluster
                    )
                )
                if use_tol
                else 0.0
            )
        return payload_store, tol_store

    async def export_apply_bundle(
        self,
        rxn_keys: list[str] | None = None,
    ) -> tuple[dict[str, EventBase], dict[str, float]]:
        """Export deduplicated events and ITLEE tolerances in 1 RPC."""
        keys = (
            list(rxn_keys)
            if rxn_keys is not None
            else list(self._network.metadata.table.key_rxn)
        )
        event_store: dict[str, EventBase] = {}
        tol_store: dict[str, float] = {}
        use_tol = float(self._config.geometry.tolerance) > 0.0
        for rxn_key in keys:
            info, rxn = self._network.read_event(rxn_key)
            event_store[rxn_key] = rxn
            tol_store[rxn_key] = (
                float(
                    _tolerance_for_cluster(
                        self._config, self._network, info.for_cluster
                    )
                )
                if use_tol
                else 0.0
            )
        return event_store, tol_store

    async def find_clusters(
        self,
        system: System,
        gas_lst: list[Gas],
        active_mask: np.ndarray | None = None,
    ) -> tuple[dict[tuple[bool, int, str], Cluster], float]:
        """Enumerate clusters with the ITLEE pass on the owned registry."""
        result = find_clusters(
            self._config,
            system,
            gas_lst,
            None,
            equivalence=self._network.equivalence,
            active_mask=active_mask,
        )
        self._network.persistence_equivalence()
        return result

    async def find_clusters_batch(
        self,
        systems: list[System],
        gas_lst: list[Gas],
    ) -> list[tuple[dict[tuple[bool, int, str], Cluster], float]]:
        """Enumerate ITLEE clusters for many systems with one disk persist."""
        results = [
            find_clusters(
                self._config,
                system,
                gas_lst,
                None,
                equivalence=self._network.equivalence,
            )
            for system in systems
        ]
        if systems:
            self._network.persistence_equivalence()
        return results

    async def tolerance_for_cluster(self, cluster_key: str) -> float:
        """Return the per-cluster ITLEE delta (0 disables tolerance)."""
        return _tolerance_for_cluster(self._config, self._network, cluster_key)

    async def record_reconstruction(
        self,
        rxn_key: str,
        rmsd: float,
    ) -> tuple[bool, float, float]:
        """Run the L3a reconstruction check for an applied event."""
        info, payload = self._network.read_event_for_apply(rxn_key)
        return record_reconstruction(
            config=self._config,
            network=self._network,
            for_cluster=info.for_cluster,
            rmsd=rmsd,
            n_atoms=min(len(payload.R), len(payload.P)),
        )

    async def record_reconstruction_batch(
        self,
        items: list[tuple[str, float]],
    ) -> list[tuple[str, float, bool, float, float]]:
        """Run L3a reconstruction checks for a batch with one disk persist."""
        if not items:
            return []
        out: list[tuple[str, float, bool, float, float]] = []
        any_checked = False
        for rxn_key, rmsd in items:
            info, payload = self._network.read_event_for_apply(rxn_key)
            ok, delta, limit = record_reconstruction(
                config=self._config,
                network=self._network,
                for_cluster=info.for_cluster,
                rmsd=rmsd,
                n_atoms=min(len(payload.R), len(payload.P)),
                persist=False,
            )
            if delta > 0.0 or not ok:
                any_checked = True
            out.append((rxn_key, rmsd, ok, delta, limit))
        if any_checked:
            self._network.persistence_equivalence()
        return out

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
    """Create the reaction-network actor pinned to the local driver node."""
    if ray.is_initialized() and hasattr(RayNetworkActor, "options"):
        try:
            node_id = ray.get_runtime_context().get_node_id()
            if node_id:
                from ray.util.scheduling_strategies import (
                    NodeAffinitySchedulingStrategy,
                )

                return RayNetworkActor.options(
                    scheduling_strategy=NodeAffinitySchedulingStrategy(
                        node_id=node_id,
                        soft=False,
                    )
                ).remote(config)  # type: ignore[return-value]
        except Exception:
            pass
    return RayNetworkActor.remote(config)
