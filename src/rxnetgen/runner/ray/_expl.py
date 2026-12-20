"""Pipelined exploration orchestration for the Ray-native runners.

Uses a persistent :class:`RayComputeWorkerPool` (zero Actor RPCs from compute
workers), a Driver-side sliding window with cross-cluster/cross-system
pipelining, deterministic ``dir_id`` prefix settlement, and batched atomic
writes to :class:`RayNetworkActor`.
"""

from __future__ import annotations

from collections import defaultdict
import dataclasses as dc
from time import perf_counter
from typing import Any

import numpy as np
import ray
from ase import Atoms
from graphatoms.system import Cluster, Gas, System

from rxnetgen.config import (
    event_requires_vibration,
    event_uses_lazy_vibration,
)
from rxnetgen.network._attempt import AttemptOutcome, KnownEventFingerprint
from rxnetgen.network._stopping import StoppingRule, build_stopping_rule
from rxnetgen.runner.common._engine import (
    RayBackendAdapter,
    build_late_dimer_audit,
    collect_cluster_core_overrides,
    resolve_exploration_targets,
    synthesize_worker_failure,
)
from rxnetgen.runner.common._helper_tasks import (
    HelperAdsorptionResult,
    HelperDimerResult,
    HelperNebResult,
    HelperOptimizationResult,
    HelperResult,
)
from rxnetgen.runner.common._orchestrator import (
    AdsWorkItem,
    BulkWorkItem,
    ClusterPrefixState,
    DimerWorkItem,
    GlobalExplorationScheduler,
    OptWorkItem,
    WorkItem,
    build_audit_record_for_adsorption,
    build_audit_record_for_dimer,
    build_audit_record_for_neb,
)

from ._tasks import actor_call, actor_submit

_DEFAULT_ACTOR_CALL = actor_call

__all__ = ["RayExplorationMixin"]

_ClusterLabel = tuple[bool, int, str]
_ClusterMetaList = list[tuple[str, _ClusterLabel]]


@dc.dataclass
class _RayExplorationContext:
    """Mutable driver state for one Ray exploration batch."""

    pool: Any
    need_opt_vib: bool
    stopping_rule: StoppingRule
    scheduler: GlobalExplorationScheduler
    outcomes: dict[str, tuple[bool, float]] = dc.field(default_factory=dict)
    all_raw_clusters: dict[str, Cluster | System] = dc.field(
        default_factory=dict
    )
    cluster_meta: dict[str, _ClusterMetaList] = dc.field(
        default_factory=lambda: defaultdict(list)
    )
    pending_opt_meta: dict[str, _ClusterMetaList] = dc.field(
        default_factory=dict
    )
    sys_req_keys: dict[str, list[str]] = dc.field(
        default_factory=lambda: defaultdict(list)
    )
    extra_ads_cores: dict[str, list[np.ndarray]] = dc.field(
        default_factory=lambda: defaultdict(list)
    )
    extra_bulk_cores: dict[str, list[np.ndarray]] = dc.field(
        default_factory=lambda: defaultdict(list)
    )
    finished_clusters: set[str] = dc.field(default_factory=set)
    cluster_next_dir_ids: dict[str, int] = dc.field(default_factory=dict)
    cluster_ip_sps_disabled: dict[str, bool] = dc.field(default_factory=dict)
    cluster_pre_ts_vib_disabled: dict[str, bool] = dc.field(
        default_factory=dict
    )
    cluster_min_ea: dict[str, float | None] = dc.field(default_factory=dict)
    finished_adsorptions: set[str] = dc.field(default_factory=set)
    explored_bulk: set[str] = dc.field(default_factory=set)
    known_events: dict[str, KnownEventFingerprint] = dc.field(
        default_factory=dict
    )
    known_events_ref: Any = None
    gas_cache: dict[str, Gas] = dc.field(default_factory=dict)
    gas_cache_ref: Any = None
    gas_refs: dict[str, Any] = dc.field(default_factory=dict)
    cluster_refs: dict[str, Any] = dc.field(default_factory=dict)
    known_sps: dict[str, tuple[list[str], np.ndarray, np.ndarray | None]] = (
        dc.field(default_factory=dict)
    )
    known_sps_refs: dict[str, Any] = dc.field(default_factory=dict)
    soft_modes_map: dict[str, np.ndarray] = dc.field(default_factory=dict)
    soft_modes_refs: dict[str, Any] = dc.field(default_factory=dict)
    active_cks: set[str] = dc.field(default_factory=set)
    new_since_persist: int = 0
    last_persist: float = 0.0
    persist_interval: float = 30.0
    persist_every: int = 16


class RayExplorationMixin:
    """Ray-native pipelined exploration using a persistent compute pool."""

    def explore(
        self,
        system: System | Atoms | None = None,
        *,
        active_mask: np.ndarray | None = None,
    ) -> tuple[bool, float]:
        """Explore a single system via :meth:`explore_systems`."""
        masks = {"_single": active_mask} if active_mask is not None else None
        res = self.explore_systems({"_single": system}, active_masks=masks)
        return res.get("_single", (False, float("nan")))

    def _analyze_ray_systems(
        self,
        systems: dict[str, System | Atoms | None],
        active_masks: dict[str, np.ndarray | None] | None,
    ) -> dict[str, tuple[dict[_ClusterLabel, Cluster], str, float]]:
        """Run ``analysis_batch`` or per-system ``analysis`` on Ray."""
        from ._runner import RayRunnerBase

        is_base = (
            getattr(type(self), "analysis", None) is RayRunnerBase.analysis
        )
        if (
            len(systems) > 1
            and not active_masks
            and hasattr(self, "analysis_batch")
            and is_base
        ):
            return self.analysis_batch(systems)  # type: ignore[attr-defined]
        analyzed: dict[
            str, tuple[dict[_ClusterLabel, Cluster], str, float]
        ] = {}
        for req_key, sys_obj in systems.items():
            req_mask = active_masks.get(req_key) if active_masks else None
            if req_mask is not None and is_base:
                analyzed[req_key] = self.analysis(  # type: ignore[attr-defined]
                    sys_obj, active_mask=req_mask
                )
            else:
                analyzed[req_key] = self.analysis(sys_obj)  # type: ignore[attr-defined]
        return analyzed

    def _collect_ray_raw_clusters(
        self,
        ctx: _RayExplorationContext,
        systems: dict[str, System | Atoms | None],
        active_masks: dict[str, np.ndarray | None] | None,
    ) -> None:
        """Populate ``ctx.all_raw_clusters`` for system or cluster mode."""
        search_mode = str(
            getattr(self.config.exploration, "search_mode", "cluster")  # type: ignore[attr-defined]
        ).lower()
        if search_mode == "system":
            for req_key, sys_obj in systems.items():
                sys_parsed = (
                    sys_obj
                    if isinstance(sys_obj, System)
                    else self.get_system_for(sys_obj)  # type: ignore[attr-defined]
                )
                sk = sys_parsed.get_key_for_metadata(False)
                ctx.all_raw_clusters.setdefault(sk, sys_parsed)
                ctx.cluster_meta[sk].append((sk, (True, 1, sk)))
                ctx.sys_req_keys[sk].append(req_key)
            return

        analyzed = self._analyze_ray_systems(systems, active_masks)
        for req_key, (dct, system_key, energy) in analyzed.items():
            if system_key == "":
                ctx.outcomes[req_key] = (False, energy)
                continue
            ctx.outcomes[req_key] = (True, energy)
            for label, cluster in dct.items():
                ck = cluster.get_key_for_metadata(False)
                collect_cluster_core_overrides(
                    self.config,  # type: ignore[attr-defined]
                    ck,
                    label,
                    cluster,
                    ctx.extra_ads_cores,
                    ctx.extra_bulk_cores,
                )
                ctx.all_raw_clusters.setdefault(ck, cluster)
                ctx.cluster_meta[ck].append((system_key, label))

    def _ensure_driver_caches(
        self,
    ) -> tuple[
        dict[str, KnownEventFingerprint],
        dict[str, Gas],
        dict[str, Any],
        dict[str, Any],
    ]:
        """Return persistent Driver-side incremental caches across steps."""
        known_events = getattr(self, "_known_events_cache", None)
        if known_events is None:
            known_events = {}
            self._known_events_cache = known_events  # type: ignore[attr-defined]
        gas_cache = getattr(self, "_gas_cache", None)
        if gas_cache is None:
            gas_cache = {}
            self._gas_cache = gas_cache  # type: ignore[attr-defined]
        gas_refs = getattr(self, "_gas_refs", None)
        if gas_refs is None:
            gas_refs = {}
            self._gas_refs = gas_refs  # type: ignore[attr-defined]
        cluster_refs = getattr(self, "_cluster_refs", None)
        if cluster_refs is None:
            cluster_refs = {}
            self._cluster_refs = cluster_refs  # type: ignore[attr-defined]
        return known_events, gas_cache, gas_refs, cluster_refs

    def _sync_ray_snapshot(
        self, ctx: _RayExplorationContext
    ) -> dict[str, Cluster | System]:
        """Fetch ``prepare_exploration_batch`` and update Plasma ObjectRefs."""
        (
            ctx.known_events,
            ctx.gas_cache,
            ctx.gas_refs,
            ctx.cluster_refs,
        ) = self._ensure_driver_caches()
        key_specs = [
            (ck, "system" if isinstance(c, System) else "cluster")
            for ck, c in ctx.all_raw_clusters.items()
        ]
        if ctx.known_events or ctx.gas_cache:
            cached_map, snapshot = actor_call(
                self.actor,  # type: ignore[attr-defined]
                "prepare_exploration_batch",
                key_specs,
                list(ctx.known_events.keys()),
                list(ctx.gas_cache.keys()),
            )
        else:
            cached_map, snapshot = actor_call(
                self.actor,  # type: ignore[attr-defined]
                "prepare_exploration_batch",
                key_specs,
            )

        ctx.finished_clusters = snapshot["finished_clusters"]
        ctx.cluster_next_dir_ids = snapshot["cluster_next_dir_ids"]
        ctx.cluster_ip_sps_disabled = snapshot["cluster_ip_sps_disabled"]
        ctx.cluster_pre_ts_vib_disabled = snapshot.get(
            "cluster_pre_ts_vib_disabled", {}
        )
        ctx.cluster_min_ea = snapshot.get("cluster_min_ea", {})
        ctx.finished_adsorptions = snapshot["finished_adsorptions"]
        ctx.explored_bulk = snapshot["explored_bulk"]

        new_known_events = snapshot["known_events"]
        ke_ref = getattr(self, "_known_events_ref", None)
        if new_known_events or ke_ref is None:
            ctx.known_events.update(new_known_events)
            ke_ref = ray.put(ctx.known_events)
            self._known_events_ref = ke_ref  # type: ignore[attr-defined]
        ctx.known_events_ref = ke_ref

        ctx.known_sps = snapshot["known_sps"]
        ctx.soft_modes_map = snapshot.get("soft_modes", {})

        new_gases: dict[str, Gas] = snapshot["gas_cache"]
        gas_added = bool(new_gases)
        if new_gases:
            ctx.gas_cache.update(new_gases)
        for g in self.gas_lst:  # type: ignore[attr-defined]
            gk = g.get_key_for_metadata(False)
            if gk not in ctx.gas_cache:
                ctx.gas_cache[gk] = g
                gas_added = True
            if gk not in ctx.gas_refs:
                ctx.gas_refs[gk] = ray.put(g)

        gc_ref = getattr(self, "_gas_cache_ref", None)
        if gas_added or gc_ref is None:
            gc_ref = ray.put(ctx.gas_cache)
            self._gas_cache_ref = gc_ref  # type: ignore[attr-defined]
        ctx.gas_cache_ref = gc_ref

        ctx.known_sps_refs = {ck: ray.put(v) for ck, v in ctx.known_sps.items()}
        ctx.soft_modes_refs = {
            ck: ray.put(v) for ck, v in ctx.soft_modes_map.items()
        }
        ctx.active_cks = set(ctx.all_raw_clusters.keys())
        return cached_map

    def _enqueue_ray_cluster(
        self,
        ctx: _RayExplorationContext,
        ck: str,
        cluster: Cluster | System,
        meta_list: _ClusterMetaList,
        *,
        from_cache: bool = False,
    ) -> None:
        """Stage ``cluster`` in Plasma and enqueue its exploration tasks."""
        ctx.active_cks.add(ck)
        if not from_cache or ck not in ctx.cluster_refs:
            if len(ctx.cluster_refs) >= 256:
                evict_k = next(
                    (k for k in ctx.cluster_refs if k not in ctx.active_cks),
                    None,
                )
                if evict_k is not None:
                    ctx.cluster_refs.pop(evict_k, None)
            ctx.cluster_refs[ck] = ray.put(cluster)

        for_sys, need_bulk, need_surface, need_ads = (
            resolve_exploration_targets(
                self.config,  # type: ignore[attr-defined]
                cluster,
                meta_list,
                bool(self.gas_lst),  # type: ignore[attr-defined]
            )
        )
        if need_bulk:
            n_b = ctx.scheduler.enqueue_bulk(
                cluster,
                explored_bulk=ctx.explored_bulk,
                for_system=for_sys,
                core_overrides=ctx.extra_bulk_cores.get(ck) or None,
            )
            if n_b == 0:
                self.logger.info(  # type: ignore[attr-defined]
                    f"The bulk exploration for {ck} is finished."
                )
        if need_ads:
            for gas in self.gas_lst:  # type: ignore[attr-defined]
                n_a = ctx.scheduler.enqueue_adsorption(
                    cluster,
                    gas,
                    finished_adsorptions=ctx.finished_adsorptions,
                    for_system=for_sys,
                    core_overrides=ctx.extra_ads_cores.get(ck) or None,
                )
                if n_a == 0:
                    gk = gas.get_key_for_metadata(False)
                    self.logger.info(  # type: ignore[attr-defined]
                        f"The adsorption for {ck} with {gk} has been explored."
                    )
        if not need_surface:
            return
        if ck in ctx.finished_clusters:
            self.logger.info(  # type: ignore[attr-defined]
                f"the cluster {ck} has been explored."
            )
            return

        ctx.scheduler.register_surface_cluster(
            cluster,
            for_system=for_sys,
            start_dir_id=ctx.cluster_next_dir_ids.get(ck, 0),
            ip_sps_disabled=ctx.cluster_ip_sps_disabled.get(ck, False),
            pre_ts_vib_disabled=ctx.cluster_pre_ts_vib_disabled.get(ck, False),
            min_ea_ev=ctx.cluster_min_ea.get(ck),
        )
        reg_st = ctx.scheduler.dimer_states.get(ck)
        if reg_st is not None:
            reg_st.seed_initial_batch_context(
                known_sps=ctx.known_sps.get(ck),
                known_sps_ref=ctx.known_sps_refs.get(ck),
            )

    def _dispatch_ray_work_item(
        self, ctx: _RayExplorationContext, item: WorkItem
    ) -> None:
        """Dispatch one ``WorkItem`` onto ``ctx.pool``."""
        pool = ctx.pool
        if isinstance(item, OptWorkItem):
            pool.submit(
                "run_optimization",
                item.cluster,
                item.cluster_key,
                meta=item,
                allow_hash_change=item.allow_hash_change,
                allow_not_connected=False,
                run_vibration=ctx.need_opt_vib,
                deep_copy=True,
            )
            return
        if isinstance(item, BulkWorkItem):
            pool.submit(
                "run_neb",
                ctx.cluster_refs[item.cluster_key],
                item.cluster_key,
                item.intermediate_atoms,
                item.final_atoms,
                meta=item,
                atom_index=item.atom_index,
                inter_pos=item.inter_pos,
                final_pos=item.final_pos,
                candidate_key=item.candidate_key,
                for_system=item.for_system,
                allow_fixed_bonds_change=False,
                deep_copy=False,
            )
            return
        if isinstance(item, AdsWorkItem):
            pool.submit(
                "run_adsorption",
                ctx.gas_refs[item.gas_key],
                ctx.cluster_refs[item.cluster_key],
                item.cluster_key,
                item.gas_key,
                meta=item,
                initial_atoms=item.initial_atoms,
                adsorbate_atoms=item.adsorbate_atoms,
                for_system=item.for_system,
                known_events=ctx.known_events_ref,
                deep_copy=False,
                irun=item.irun,
            )
            return
        if not isinstance(item, DimerWorkItem):
            raise TypeError(f"Unsupported WorkItem type: {type(item)}")
        ck = item.cluster_key
        st_dim = ctx.scheduler.dimer_states.get(ck)
        sp_ref = (
            st_dim.known_sps_ref_for_batch(item.spec.batch_id)
            if st_dim is not None and st_dim.uses_frozen_sps
            else ctx.known_sps_refs.get(ck)
        )
        pool.submit(
            "run_dimer",
            ctx.cluster_refs[ck],
            ck,
            meta=item,
            attempt_spec=item.spec,
            known_events=ctx.known_events_ref,
            known_sps=sp_ref,
            soft_modes=ctx.soft_modes_refs.get(ck),
            gas_cache=ctx.gas_cache_ref,
            for_system=item.spec.for_system,
            allow_metal_element_in_gas=False,
            allow_fixed_bonds_change=False,
            allow_desorption="all",
            deep_copy=False,
        )

    def _collect_ray_opt_op(
        self,
        ctx: _RayExplorationContext,
        res: HelperOptimizationResult,
        meta: WorkItem | None,
        actor_ops: list[dict[str, Any]],
        opt_newly_ready: list[tuple[str, str, Cluster | System]],
    ) -> None:
        """Append ``write_sysgraph`` op for a completed optimization."""
        ck = res.graph_label or (
            meta.cluster_key if isinstance(meta, OptWorkItem) else ""
        )
        req_keys_for_sys = ctx.sys_req_keys.pop(ck, [])
        if isinstance(res.result, Cluster | System):
            is_sys = isinstance(res.result, System)
            res_key = res.result.get_key_for_metadata(False)
            need_res_snap = is_sys and res_key not in ctx.all_raw_clusters
            actor_ops.append(
                {
                    "op": "write_sysgraph",
                    "graph": res.result,
                    "type": "system" if is_sys else "cluster",
                    "cluster_key": res_key,
                    "soft_modes": res.soft_modes,
                    "include_snapshot": need_res_snap,
                }
            )
            if is_sys:
                e_val = (
                    float("nan")
                    if res.result.energy is None
                    else float(res.result.energy)
                )
                for rk in req_keys_for_sys:
                    ctx.outcomes[rk] = (True, e_val)
            if res.soft_modes is not None:
                ctx.soft_modes_map[res_key] = res.soft_modes
                ctx.soft_modes_refs[res_key] = ray.put(res.soft_modes)
            opt_newly_ready.append((ck, res_key, res.result))
        else:
            ctx.pending_opt_meta.pop(ck, None)
            for rk in req_keys_for_sys:
                ctx.outcomes[rk] = (False, float("nan"))

    def _build_ray_dimer_found_op(
        self,
        ctx: _RayExplorationContext,
        ck: str,
        item: HelperDimerResult,
        *,
        check_finish_on_item: bool,
    ) -> tuple[dict[str, Any], str, bool]:
        """Build one ``found`` op dict for ``item``; return ``(op, h, gas)``."""
        if item.is_high_barrier:
            audit = build_audit_record_for_dimer(item, outcome="high_barrier")
            return (
                {
                    "op": "found",
                    "kind": "dimer",
                    "event": None,
                    "for_gas": None,
                    "for_cluster": ck,
                    "for_system": item.for_system,
                    "is_high_barrier": True,
                    "ea_ev": item.ea_ev,
                    "dir_id": item.dir_id,
                    "check_finish": check_finish_on_item,
                    "audit": audit,
                },
                "",
                False,
            )
        if item.is_early_old and item.matched_event_hash is not None:
            ev_hash = item.matched_event_hash
            audit = build_audit_record_for_dimer(
                item, outcome="old_early", event_hash=ev_hash
            )
            return (
                {
                    "op": "found",
                    "kind": "dimer",
                    "event": None,
                    "for_gas": None,
                    "for_cluster": ck,
                    "for_system": item.for_system,
                    "matched_event_hash": ev_hash,
                    "is_early": True,
                    "dir_id": item.dir_id,
                    "check_finish": check_finish_on_item,
                    "audit": audit,
                },
                ev_hash,
                False,
            )
        if item.is_pre_vib_old and item.matched_event_hash is not None:
            ev_hash = item.matched_event_hash
            pre_outcome: AttemptOutcome = (
                "old_pre_ts_vib" if item.is_pre_ts_vib_old else "old_pre_vib"
            )
            audit = build_audit_record_for_dimer(
                item, outcome=pre_outcome, event_hash=ev_hash
            )
            return (
                {
                    "op": "found",
                    "kind": "dimer",
                    "event": None,
                    "for_gas": None,
                    "for_cluster": ck,
                    "for_system": item.for_system,
                    "matched_event_hash": ev_hash,
                    "is_pre_vib": True,
                    "is_pre_ts_vib": item.is_pre_ts_vib_old,
                    "dir_id": item.dir_id,
                    "check_finish": check_finish_on_item,
                    "audit": audit,
                },
                ev_hash,
                False,
            )
        if item.result is not None:
            ev_hash = item.result.hash
            audit = build_audit_record_for_dimer(
                item, outcome="new", event_hash=ev_hash
            )
            gas_dirty = False
            if item.result.G is not None:
                gk = item.result.G.get_key_for_metadata(False)
                if gk not in ctx.gas_cache:
                    ctx.gas_cache[gk] = item.result.G
                    gas_dirty = True
            return (
                {
                    "op": "found",
                    "kind": "dimer",
                    "event": item.result,
                    "for_gas": None,
                    "for_cluster": ck,
                    "for_system": item.for_system,
                    "already_simplified": item.already_simplified,
                    "ea_ev": item.ea_ev,
                    "ts_disp_flat": item.ts_disp_flat,
                    "ts_mode_flat": item.ts_mode_flat,
                    "dir_id": item.dir_id,
                    "check_finish": check_finish_on_item,
                    "audit": audit,
                },
                ev_hash,
                gas_dirty,
            )
        audit = build_audit_record_for_dimer(item, outcome="fail")
        return (
            {
                "op": "found",
                "kind": "dimer",
                "event": item.message,
                "for_gas": None,
                "for_cluster": ck,
                "for_system": item.for_system,
                "dir_id": item.dir_id,
                "check_finish": check_finish_on_item,
                "audit": audit,
            },
            "",
            False,
        )

    def _collect_ray_dimer_ops(
        self,
        ctx: _RayExplorationContext,
        res: HelperDimerResult,
        actor_ops: list[dict[str, Any]],
        touched_dimer_clusters: set[str],
        closing_batch_clusters: set[str],
    ) -> bool:
        """Append ordered prefix dimer ops for ``res``; return ``gas_dirty``."""
        ck = res.for_cluster
        state = ctx.scheduler.dimer_states.get(ck)
        if state is None:
            return False
        gas_dirty = False
        ready, late_items = state.receive_result(res)
        for item in ready:
            if state.stopped:
                late_items.append(item)
                continue
            touched_dimer_clusters.add(ck)
            is_batch_boundary = (
                item.dir_id is not None
                and ((item.dir_id + 1) % state.batch_size) == 0
            )
            check_finish_on_item = (
                ctx.stopping_rule.name != "batch_plateau"
                and not is_batch_boundary
            )
            found_op, ev_hash, item_gas_dirty = self._build_ray_dimer_found_op(
                ctx, ck, item, check_finish_on_item=check_finish_on_item
            )
            actor_ops.append(found_op)
            gas_dirty = gas_dirty or item_gas_dirty
            self._append_ray_dimer_audit_and_close_ops(
                ck,
                state,
                item,
                ev_hash,
                is_batch_boundary,
                actor_ops,
                closing_batch_clusters,
            )
        for late_res in late_items:
            actor_ops.append(
                {"op": "audit_only", "audit": build_late_dimer_audit(late_res)}
            )
        return gas_dirty

    @staticmethod
    def _append_ray_dimer_audit_and_close_ops(
        ck: str,
        state: ClusterPrefixState,
        item: HelperDimerResult,
        ev_hash: str,
        is_batch_boundary: bool,
        actor_ops: list[dict[str, Any]],
        closing_batch_clusters: set[str],
    ) -> None:
        """Append audit-toggle and batch-close ops for ``item``."""
        if item.audit_no_ip_sps and item.audit_candidate_hash:
            actor_ops.append(
                {
                    "op": "ip_sps_audit",
                    "cluster_key": ck,
                    "dir_id": item.dir_id,
                    "is_false_positive": ev_hash != item.audit_candidate_hash,
                }
            )
        if item.audit_no_ip_sps and item.pre_ts_vib_audit_candidate_hash:
            actor_ops.append(
                {
                    "op": "pre_ts_vib_audit",
                    "cluster_key": ck,
                    "dir_id": item.dir_id,
                    "is_false_positive": (
                        ev_hash != item.pre_ts_vib_audit_candidate_hash
                    ),
                }
            )
        if item.dir_id is not None and is_batch_boundary:
            defer_zero = (
                state.ip_sps_auto_halve
                and not state.ip_sps_disabled
                and state.effective_thetacutoff > 2.0
            )
            if not state.ip_sps_epoch_lag:
                state.awaiting_batch_close = True
                closing_batch_clusters.add(ck)
            actor_ops.append(
                {
                    "op": "close_batch",
                    "cluster_key": ck,
                    "dir_id": item.dir_id,
                    "batch_id": item.dir_id // state.batch_size,
                    "defer_stop_on_zero": defer_zero,
                }
            )

    def _collect_ray_adsorption_ops(
        self,
        ctx: _RayExplorationContext,
        res: HelperAdsorptionResult,
        actor_ops: list[dict[str, Any]],
    ) -> None:
        """Append adsorption ``found`` and ``add_adsorption`` ops."""
        ck, gk = res.for_cluster, res.for_gas
        label_key = f"{ck}_{gk}"
        if res.is_pre_vib_old and res.matched_event_hash is not None:
            audit = build_audit_record_for_adsorption(
                res,
                irun=res.irun,
                outcome="old_pre_vib",
                event_hash=res.matched_event_hash,
            )
            actor_ops.append(
                {
                    "op": "found",
                    "kind": "adsorption",
                    "event": None,
                    "for_gas": gk,
                    "for_cluster": ck,
                    "for_system": res.for_system,
                    "matched_event_hash": res.matched_event_hash,
                    "is_pre_vib": True,
                    "check_finish": False,
                    "audit": audit,
                }
            )
        elif res.result is not None:
            audit = build_audit_record_for_adsorption(
                res, irun=res.irun, outcome="new", event_hash=res.result.hash
            )
            actor_ops.append(
                {
                    "op": "found",
                    "kind": "adsorption",
                    "event": res.result,
                    "for_gas": gk,
                    "for_cluster": ck,
                    "for_system": res.for_system,
                    "already_simplified": res.already_simplified,
                    "check_finish": False,
                    "audit": audit,
                }
            )
        else:
            audit = build_audit_record_for_adsorption(
                res, irun=res.irun, outcome="fail"
            )
            actor_ops.append(
                {
                    "op": "found",
                    "kind": "adsorption",
                    "event": res.message,
                    "for_gas": gk,
                    "for_cluster": ck,
                    "for_system": res.for_system,
                    "check_finish": False,
                    "audit": audit,
                }
            )
        if ctx.scheduler.mark_adsorption_item_done(label_key):
            actor_ops.append({"op": "add_adsorption", "label": label_key})

    @staticmethod
    def _collect_ray_neb_ops(
        res: HelperNebResult,
        actor_ops: list[dict[str, Any]],
    ) -> None:
        """Append bulk NEB ``found`` and ``add_bulk`` ops."""
        ck = res.for_cluster
        if res.result is not None:
            audit = build_audit_record_for_neb(
                res, outcome="new", event_hash=res.result.hash
            )
            actor_ops.append(
                {
                    "op": "found",
                    "kind": "bulk",
                    "event": res.result,
                    "for_gas": None,
                    "for_cluster": ck,
                    "for_system": res.for_system,
                    "already_simplified": res.already_simplified,
                    "check_finish": False,
                    "audit": audit,
                }
            )
        else:
            audit = build_audit_record_for_neb(res, outcome="fail")
            actor_ops.append(
                {
                    "op": "found",
                    "kind": "bulk",
                    "event": res.message,
                    "for_gas": None,
                    "for_cluster": ck,
                    "for_system": res.for_system,
                    "check_finish": False,
                    "audit": audit,
                }
            )
        actor_ops.append(
            {"op": "add_bulk", "label": f"{ck}@{res.candidate_key}"}
        )

    def _apply_ray_ack_write_sysgraph(
        self, ctx: _RayExplorationContext, ack: dict[str, Any]
    ) -> None:
        """Merge incremental snapshot returned with ``write_sysgraph`` ack."""
        sub_snap = ack.get("snapshot")
        if sub_snap is None:
            return
        ctx.finished_clusters.update(sub_snap["finished_clusters"])
        ctx.cluster_next_dir_ids.update(sub_snap["cluster_next_dir_ids"])
        ctx.cluster_ip_sps_disabled.update(sub_snap["cluster_ip_sps_disabled"])
        ctx.cluster_pre_ts_vib_disabled.update(
            sub_snap.get("cluster_pre_ts_vib_disabled", {})
        )
        ctx.cluster_min_ea.update(sub_snap.get("cluster_min_ea", {}))
        for k_sp, v_sp in sub_snap["known_sps"].items():
            ctx.known_sps[k_sp] = v_sp
            ctx.known_sps_refs[k_sp] = ray.put(v_sp)
        for k_sm, v_sm in sub_snap.get("soft_modes", {}).items():
            if k_sm not in ctx.soft_modes_refs:
                ctx.soft_modes_map[k_sm] = v_sm
                ctx.soft_modes_refs[k_sm] = ray.put(v_sm)

    def _mark_ray_cluster_stopped(
        self,
        ctx: _RayExplorationContext,
        ck: str,
        st: ClusterPrefixState,
        ack: dict[str, Any],
        extra_late_ops: list[dict[str, Any]],
    ) -> None:
        """Stop ``st`` and queue Strategy-1 late audits for buffered items."""
        for late_r in st.mark_stopped(ack.get("stop_dir_id")):
            extra_late_ops.append(
                {"op": "audit_only", "audit": build_late_dimer_audit(late_r)}
            )
        cov = ack.get("coverage")
        cov_s = cov.summary_str() if cov else ""
        self.logger.info(  # type: ignore[attr-defined]
            f"Finish exploration for {ck} "
            f"(rule={ctx.stopping_rule.name}, "
            f"stop_dir_id={st.stop_dir_id}): {cov_s}"
        )

    def _apply_ray_ack_close_batch(
        self,
        ctx: _RayExplorationContext,
        ack: dict[str, Any],
        extra_late_ops: list[dict[str, Any]],
    ) -> None:
        """Update Known-SP snapshot, TAW floor, and Epoch-lagged buffer."""
        ck = ack["cluster_key"]
        sp_snap = ack.get("known_sps")
        if sp_snap is not None:
            ctx.known_sps[ck] = sp_snap
            ctx.known_sps_refs[ck] = ray.put(sp_snap)
        st = ctx.scheduler.dimer_states.get(ck)
        if st is None:
            return
        if "min_ea_ev" in ack:
            st.min_ea_ev = ack["min_ea_ev"]
        if not st.stopped:
            if ack.get("finished"):
                self._mark_ray_cluster_stopped(ctx, ck, st, ack, extra_late_ops)
            elif st.maybe_halve_thetacutoff(
                new_in_batch=int(ack.get("new_in_batch", 0))
            ):
                self.logger.info(  # type: ignore[attr-defined]
                    f"Halved IP-SPS thetacutoff for {ck} to "
                    f"{st.effective_thetacutoff:.2f} deg."
                )
        raw_bid = ack.get("batch_id")
        if raw_bid is not None:
            closed_bid = int(raw_bid)
        elif ack.get("stop_dir_id") is not None:
            closed_bid = int(ack["stop_dir_id"]) // st.batch_size
        else:
            closed_bid = st.latest_closed_batch_id + 1
        st.record_batch_closed(
            closed_bid,
            known_sps=ctx.known_sps.get(ck),
            known_sps_ref=ctx.known_sps_refs.get(ck),
        )

    def _process_ray_actor_acks(
        self,
        ctx: _RayExplorationContext,
        acks: list[dict[str, Any]],
    ) -> bool:
        """Apply batched ``record_attempt_batch`` acks; return ``ke_dirty``."""
        known_events_dirty = False
        extra_late_ops: list[dict[str, Any]] = []
        for ack in acks:
            op = ack["op"]
            if op == "write_sysgraph":
                self._apply_ray_ack_write_sysgraph(ctx, ack)
            elif op == "found":
                if ack.get("is_new"):
                    ctx.new_since_persist += 1
                    fp = ack.get("fingerprint")
                    ev_h = ack.get("event_hash")
                    if fp is not None and ev_h:
                        ctx.known_events[ev_h] = fp
                        known_events_dirty = True
                if ack.get("finished"):
                    ck = ack["cluster_key"]
                    st = ctx.scheduler.dimer_states.get(ck)
                    if st is not None and not st.stopped:
                        self._mark_ray_cluster_stopped(
                            ctx, ck, st, ack, extra_late_ops
                        )
            elif op == "ip_sps_audit" and ack.get("disabled"):
                ck = ack["cluster_key"]
                st = ctx.scheduler.dimer_states.get(ck)
                if st is not None and not st.ip_sps_disabled:
                    st.ip_sps_disabled = True
                    self.logger.warning(  # type: ignore[attr-defined]
                        f"IP-SPS audit false-positive rate > 2% for "
                        f"{ck}; disabling IP-SPS for this cluster."
                    )
            elif op == "pre_ts_vib_audit" and ack.get("disabled"):
                ck = ack["cluster_key"]
                st = ctx.scheduler.dimer_states.get(ck)
                if st is not None and not st.pre_ts_vib_disabled:
                    st.pre_ts_vib_disabled = True
                    self.logger.warning(  # type: ignore[attr-defined]
                        "Pre-TS-vib audit false-positive rate > 2% "
                        f"for {ck}; disabling pre-TS-vib dedup."
                    )
            elif op == "close_batch" and not ack.get("skipped"):
                self._apply_ray_ack_close_batch(ctx, ack, extra_late_ops)

        if extra_late_ops:
            actor_call(
                self.actor,  # type: ignore[attr-defined]
                "record_attempt_batch",
                extra_late_ops,
                persist=False,
            )
        return known_events_dirty

    def _collect_completed_wave_ops(
        self,
        ctx: _RayExplorationContext,
        completed: list[tuple[Any, WorkItem | None, BaseException | None]],
    ) -> tuple[
        list[dict[str, Any]],
        list[tuple[str, str, Cluster | System]],
        set[str],
        set[str],
        bool,
    ]:
        """Convert one ``wait_completed`` wave into ordered ``actor_ops``."""
        actor_ops: list[dict[str, Any]] = []
        opt_newly_ready: list[tuple[str, str, Cluster | System]] = []
        touched_dimer_clusters: set[str] = set()
        closing_batch_clusters: set[str] = set()
        gas_cache_dirty = False

        for res, meta, exc in completed:
            if exc is not None or res is None:
                if meta is None:
                    raise RuntimeError("Worker failed without WorkItem meta.")
                res = synthesize_worker_failure(
                    meta, exc or RuntimeError("empty result")
                )
            if not isinstance(res, HelperResult):
                raise NotImplementedError(f"Unknown result type {type(res)}")
            self.logger.info(res.message)  # type: ignore[attr-defined]

            if isinstance(res, HelperOptimizationResult):
                self._collect_ray_opt_op(
                    ctx, res, meta, actor_ops, opt_newly_ready
                )
            elif isinstance(res, HelperDimerResult):
                if self._collect_ray_dimer_ops(
                    ctx,
                    res,
                    actor_ops,
                    touched_dimer_clusters,
                    closing_batch_clusters,
                ):
                    gas_cache_dirty = True
            elif isinstance(res, HelperAdsorptionResult):
                self._collect_ray_adsorption_ops(ctx, res, actor_ops)
            elif isinstance(res, HelperNebResult):
                self._collect_ray_neb_ops(res, actor_ops)
        return (
            actor_ops,
            opt_newly_ready,
            touched_dimer_clusters,
            closing_batch_clusters,
            gas_cache_dirty,
        )

    def _submit_actor_ops_batch(
        self,
        ctx: _RayExplorationContext,
        actor_ops: list[dict[str, Any]],
        touched_dimer_clusters: set[str],
        closing_batch_clusters: set[str],
        fill_fn: Any,
        *,
        can_overlap_actor: bool,
    ) -> bool:
        """Send ``actor_ops`` to ``RayNetworkActor`` and apply acks."""
        now = perf_counter()
        should_persist = (
            ctx.new_since_persist >= ctx.persist_every
            or (now - ctx.last_persist) >= ctx.persist_interval
        )
        if can_overlap_actor:
            ack_ref = actor_submit(
                self.actor,  # type: ignore[attr-defined]
                "record_attempt_batch",
                actor_ops,
                persist=should_persist,
            )
            fill_fn(exclude_dimer_clusters=touched_dimer_clusters)
            acks = ray.get(ack_ref)
        else:
            acks = actor_call(
                self.actor,  # type: ignore[attr-defined]
                "record_attempt_batch",
                actor_ops,
                persist=should_persist,
            )
        for ck_cb in closing_batch_clusters:
            st_cb = ctx.scheduler.dimer_states.get(ck_cb)
            if st_cb is not None:
                st_cb.awaiting_batch_close = False
        if should_persist:
            ctx.new_since_persist = 0
            ctx.last_persist = now
        return self._process_ray_actor_acks(ctx, acks)

    def _seed_initial_ray_queues(
        self,
        ctx: _RayExplorationContext,
        cached_map: dict[str, Cluster | System],
    ) -> None:
        """Populate initial Ray work queues from DB cache or opt items."""
        for ck, raw_cluster in ctx.all_raw_clusters.items():
            if ck in cached_map:
                opt_c = cached_map[ck]
                self.logger.info(  # type: ignore[attr-defined]
                    f"Read '{ck}' from the DB for {opt_c}."
                )
                if isinstance(opt_c, System):
                    e_val = (
                        float("nan")
                        if opt_c.energy is None
                        else float(opt_c.energy)
                    )
                    for rk in ctx.sys_req_keys.pop(ck, []):
                        ctx.outcomes[rk] = (True, e_val)
                self._enqueue_ray_cluster(
                    ctx, ck, opt_c, ctx.cluster_meta[ck], from_cache=True
                )
            else:
                ctx.pending_opt_meta[ck] = ctx.cluster_meta[ck]
                is_sys = isinstance(raw_cluster, System)
                ctx.scheduler.enqueue_optimization(
                    OptWorkItem(
                        cluster_key=ck,
                        cluster=raw_cluster,
                        labels=ctx.cluster_meta[ck],
                        target_type="system" if is_sys else "cluster",
                        allow_hash_change=is_sys,
                    )
                )
        ctx.scheduler.sort_optimizations_lpt()
        ctx.scheduler.sort_work_queues_lpt()

    def _finalize_ray_exploration(
        self, scheduler: GlobalExplorationScheduler
    ) -> None:
        """Close unfinished batches on the Ray actor and log coverage."""
        unfinished_keys = [
            ck for ck, st in scheduler.dimer_states.items() if not st.stopped
        ]
        cov_map = actor_call(
            self.actor,  # type: ignore[attr-defined]
            "finish_exploration_batch",
            unfinished_keys,
        )
        for ck in unfinished_keys:
            st = scheduler.dimer_states[ck]
            self.logger.info(  # type: ignore[attr-defined]
                f"Cluster {ck} reached budget (maxtry={st.maxtry}): "
                f"{cov_map[ck].summary_str()}"
            )

    def explore_systems(
        self,
        systems: dict[str, System | Atoms | None],
        *,
        active_masks: dict[str, np.ndarray | None] | None = None,
    ) -> dict[str, tuple[bool, float]]:
        """Explore one or more systems sharing a single Ray compute pool."""
        pool = self.worker_pool  # type: ignore[attr-defined]
        expl_cfg = self.config.exploration  # type: ignore[attr-defined]
        need_opt_vib = event_requires_vibration(
            self.config.event  # type: ignore[attr-defined]
        ) or event_uses_lazy_vibration(self.config.event)  # type: ignore[attr-defined]
        stopping_rule = build_stopping_rule(
            expl_cfg,
            temperature=float(self.config.event.temperature),  # type: ignore[attr-defined]
        )
        max_inflight_cluster = max(1, min(pool.size, int(expl_cfg.batch_size)))
        scheduler = GlobalExplorationScheduler(
            self.config,  # type: ignore[attr-defined]
            max_inflight_per_cluster=max_inflight_cluster,
            pool_size=pool.size,
        )
        ctx = _RayExplorationContext(
            pool=pool,
            need_opt_vib=need_opt_vib,
            stopping_rule=stopping_rule,
            scheduler=scheduler,
            last_persist=perf_counter(),
            persist_interval=float(expl_cfg.persist_interval_seconds),
            persist_every=max(1, int(expl_cfg.persist_every_n_new)),
        )

        self._collect_ray_raw_clusters(ctx, systems, active_masks)
        if not ctx.all_raw_clusters:
            return ctx.outcomes

        self._seed_initial_ray_queues(ctx, self._sync_ray_snapshot(ctx))

        adapter = RayBackendAdapter(
            pool, dispatch_fn=lambda it: self._dispatch_ray_work_item(ctx, it)
        )

        def _fill_pool(
            *, exclude_dimer_clusters: set[str] | None = None
        ) -> None:
            while adapter.has_capacity():
                item = scheduler.pop_next_work(
                    exclude_dimer_clusters=exclude_dimer_clusters
                )
                if item is None:
                    break
                adapter.submit_work(item)

        can_overlap_actor = actor_call is _DEFAULT_ACTOR_CALL and hasattr(
            getattr(self.actor, "record_attempt_batch", None),  # type: ignore[attr-defined]
            "remote",
        )

        _fill_pool()
        while adapter.inflight_count > 0 or scheduler.has_issuable_work():
            _fill_pool()
            if adapter.inflight_count == 0:
                break
            (
                actor_ops,
                opt_newly_ready,
                touched_dimer_clusters,
                closing_batch_clusters,
                gas_cache_dirty,
            ) = self._collect_completed_wave_ops(ctx, adapter.wait_completed())
            known_events_dirty = (
                self._submit_actor_ops_batch(
                    ctx,
                    actor_ops,
                    touched_dimer_clusters,
                    closing_batch_clusters,
                    _fill_pool,
                    can_overlap_actor=can_overlap_actor,
                )
                if actor_ops
                else False
            )
            for orig_ck, res_key, opt_cluster in opt_newly_ready:
                meta_list = ctx.pending_opt_meta.pop(orig_ck, [])
                if meta_list:
                    self._enqueue_ray_cluster(
                        ctx, res_key, opt_cluster, meta_list
                    )
            if opt_newly_ready:
                scheduler.sort_work_queues_lpt()
            if known_events_dirty:
                ctx.known_events_ref = ray.put(ctx.known_events)
                self._known_events_ref = ctx.known_events_ref  # type: ignore[attr-defined]
            if gas_cache_dirty:
                ctx.gas_cache_ref = ray.put(ctx.gas_cache)
                self._gas_cache_ref = ctx.gas_cache_ref  # type: ignore[attr-defined]

        self._finalize_ray_exploration(scheduler)
        return ctx.outcomes
