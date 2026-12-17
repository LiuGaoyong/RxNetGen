"""Pipelined exploration orchestration for the Ray-native runners.

Uses a persistent :class:`RayComputeWorkerPool` (zero Actor RPCs from compute
workers), a Driver-side sliding window with cross-cluster/cross-system
pipelining, deterministic ``dir_id`` prefix settlement, and batched atomic
writes to :class:`RayNetworkActor`.
"""

from __future__ import annotations

from collections import defaultdict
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
from rxnetgen.network._stopping import build_stopping_rule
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
    DimerWorkItem,
    GlobalExplorationScheduler,
    OptWorkItem,
    WorkItem,
    build_audit_record_for_adsorption,
    build_audit_record_for_dimer,
    build_audit_record_for_neb,
)
from rxnetgen.runner.exploration import (
    _classify_single_cluster,
)
from rxnetgen.utils.adsorption import Helper
from rxnetgen.utils.aseqhull import get_voronoi_candidates

from ._tasks import (
    actor_call,
    actor_submit,
    submit_task,
    task_adsorption,
    task_neb,
    task_optimization,
    wait_one,
)

_DEFAULT_ACTOR_CALL = actor_call

__all__ = ["RayExplorationMixin"]


class RayExplorationMixin:
    """Ray-native pipelined exploration using a persistent compute pool."""

    def explore(
        self,
        system: System | Atoms | None = None,
    ) -> tuple[bool, float]:
        """Explore a single system via :meth:`explore_systems`."""
        res = self.explore_systems({"_single": system})
        return res.get("_single", (False, float("nan")))

    def explore_systems(
        self,
        systems: dict[str, System | Atoms | None],
    ) -> dict[str, tuple[bool, float]]:
        """Explore one or more systems sharing a single Ray compute pool.

        Features:
        * Cross-system cluster deduplication and single-RPC cache lookup.
        * Cluster-level pipelining: each optimized cluster enters exploration
          immediately without waiting for slower optimizations.
        * Driver-side sliding window (one active call per idle compute worker),
          eliminating ``maxtry`` flooding and ``ray.cancel`` zombie tasks.
        * Contiguous ``dir_id`` prefix commit with Strategy 1 late-result
          isolation for strict reproducibility across worker counts.
        """
        outcomes: dict[str, tuple[bool, float]] = {}
        pool = self.worker_pool
        expl_cfg = self.config.exploration
        need_opt_vib = event_requires_vibration(
            self.config.event
        ) or event_uses_lazy_vibration(self.config.event)
        stopping_rule = build_stopping_rule(
            expl_cfg,
            temperature=float(self.config.event.temperature),
        )
        max_inflight_cluster = max(1, min(pool.size, int(expl_cfg.batch_size)))
        scheduler = GlobalExplorationScheduler(
            self.config,
            max_inflight_per_cluster=max_inflight_cluster,
            pool_size=pool.size,
        )

        search_mode = str(getattr(expl_cfg, "search_mode", "cluster")).lower()
        all_raw_clusters: dict[str, Cluster | System] = {}
        cluster_meta: dict[str, list[tuple[str, tuple[bool, int, str]]]] = (
            defaultdict(list)
        )
        sys_req_keys: dict[str, list[str]] = defaultdict(list)

        if search_mode == "system":
            for req_key, sys_obj in systems.items():
                sys_parsed = (
                    sys_obj
                    if isinstance(sys_obj, System)
                    else self.get_system_for(sys_obj)  # type: ignore[attr-defined]
                )
                sk = sys_parsed.get_key_for_metadata(False)
                if sk not in all_raw_clusters:
                    all_raw_clusters[sk] = sys_parsed
                cluster_meta[sk].append((sk, (True, 1, sk)))
                sys_req_keys[sk].append(req_key)
        else:
            from ._runner import RayRunnerBase

            use_batch_analysis = (
                len(systems) > 1
                and hasattr(self, "analysis_batch")
                and getattr(type(self), "analysis", None)
                is RayRunnerBase.analysis
            )
            if use_batch_analysis:
                analyzed = self.analysis_batch(systems)  # type: ignore[attr-defined]
            else:
                analyzed = {
                    req_key: self.analysis(sys_obj)  # type: ignore[attr-defined]
                    for req_key, sys_obj in systems.items()
                }

            for req_key, (dct, system_key, energy) in analyzed.items():
                if system_key == "":
                    outcomes[req_key] = (False, energy)
                    continue
                outcomes[req_key] = (True, energy)
                for label, cluster in dct.items():
                    ck = cluster.get_key_for_metadata(False)
                    if ck not in all_raw_clusters:
                        all_raw_clusters[ck] = cluster
                    cluster_meta[ck].append((system_key, label))

        if not all_raw_clusters:
            return outcomes

        # Reuse Driver-side incremental caches across steps so long KMC/RxnGen
        # runs only fetch new event fingerprints and gas objects from the actor.
        known_events: dict[str, KnownEventFingerprint] | None = getattr(
            self, "_known_events_cache", None
        )
        if known_events is None:
            known_events = {}
            self._known_events_cache = known_events
        gas_cache: dict[str, Gas] | None = getattr(self, "_gas_cache", None)
        if gas_cache is None:
            gas_cache = {}
            self._gas_cache = gas_cache
        gas_refs: dict[str, Any] | None = getattr(self, "_gas_refs", None)
        if gas_refs is None:
            gas_refs = {}
            self._gas_refs = gas_refs
        cluster_refs: dict[str, Any] | None = getattr(
            self, "_cluster_refs", None
        )
        if cluster_refs is None:
            cluster_refs = {}
            self._cluster_refs = cluster_refs

        if known_events or gas_cache:
            cached_map, snapshot = actor_call(
                self.actor,
                "prepare_exploration_batch",
                all_raw_clusters,
                list(known_events.keys()),
                list(gas_cache.keys()),
            )
        else:
            cached_map, snapshot = actor_call(
                self.actor,
                "prepare_exploration_batch",
                all_raw_clusters,
            )

        finished_clusters: set[str] = snapshot["finished_clusters"]
        cluster_next_dir_ids: dict[str, int] = snapshot["cluster_next_dir_ids"]
        cluster_ip_sps_disabled: dict[str, bool] = snapshot[
            "cluster_ip_sps_disabled"
        ]
        cluster_pre_ts_vib_disabled: dict[str, bool] = snapshot.get(
            "cluster_pre_ts_vib_disabled", {}
        )
        cluster_min_ea: dict[str, float | None] = snapshot.get(
            "cluster_min_ea", {}
        )
        finished_adsorptions: set[str] = snapshot["finished_adsorptions"]
        explored_bulk: set[str] = snapshot["explored_bulk"]

        new_known_events: dict[str, KnownEventFingerprint] = snapshot[
            "known_events"
        ]
        known_events_ref = getattr(self, "_known_events_ref", None)
        if new_known_events or known_events_ref is None:
            known_events.update(new_known_events)
            known_events_ref = ray.put(known_events)
            self._known_events_ref = known_events_ref

        known_sps: dict[
            str, tuple[list[str], np.ndarray, np.ndarray | None]
        ] = snapshot["known_sps"]
        soft_modes_map: dict[str, np.ndarray] = snapshot.get("soft_modes", {})

        new_gases: dict[str, Gas] = snapshot["gas_cache"]
        gas_added = bool(new_gases)
        if new_gases:
            gas_cache.update(new_gases)
        for g in self.gas_lst:
            gk = g.get_key_for_metadata(False)
            if gk not in gas_cache:
                gas_cache[gk] = g
                gas_added = True
            if gk not in gas_refs:
                gas_refs[gk] = ray.put(g)

        gas_cache_ref = getattr(self, "_gas_cache_ref", None)
        if gas_added or gas_cache_ref is None:
            gas_cache_ref = ray.put(gas_cache)
            self._gas_cache_ref = gas_cache_ref

        # Per-step Plasma Object Store refs (scoped to active clusters)
        known_sps_refs: dict[str, Any] = {
            ck: ray.put(v) for ck, v in known_sps.items()
        }
        soft_modes_refs: dict[str, Any] = {
            ck: ray.put(v) for ck, v in soft_modes_map.items()
        }

        def _enqueue_cluster(
            ck: str,
            cluster: Cluster | System,
            meta_list: list[tuple[str, tuple[bool, int, str]]],
            *,
            from_cache: bool = False,
        ) -> None:
            if not from_cache or ck not in cluster_refs:
                if len(cluster_refs) >= 256:
                    cluster_refs.pop(next(iter(cluster_refs)))
                cluster_refs[ck] = ray.put(cluster)
            for_sys = ck if isinstance(cluster, System) else meta_list[0][0]
            if isinstance(cluster, System):
                need_bulk = bool(self.config.exploration.allow_explore_bulk)
                need_surface = True
                need_ads = len(self.gas_lst) > 0
            else:
                need_bulk = False
                need_surface = False
                need_ads = False
                for _, (is_surface, ncore, _) in meta_list:
                    b, s, a = _classify_single_cluster(
                        self.config, is_surface, ncore
                    )
                    need_bulk = need_bulk or b
                    need_surface = need_surface or s
                    need_ads = need_ads or a
            if need_bulk:
                n_b = scheduler.enqueue_bulk(
                    cluster,
                    explored_bulk=explored_bulk,
                    for_system=for_sys,
                )
                if n_b == 0:
                    self.logger.info(
                        f"The bulk exploration for {ck} is finished."
                    )
            if need_ads:
                for gas in self.gas_lst:
                    n_a = scheduler.enqueue_adsorption(
                        cluster,
                        gas,
                        finished_adsorptions=finished_adsorptions,
                        for_system=for_sys,
                    )
                    if n_a == 0:
                        gk = gas.get_key_for_metadata(False)
                        self.logger.info(
                            f"The adsorption for {ck} with {gk} "
                            "has been explored."
                        )
            if need_surface:
                if ck in finished_clusters:
                    self.logger.info(f"the cluster {ck} has been explored.")
                else:
                    scheduler.register_surface_cluster(
                        cluster,
                        for_system=for_sys,
                        start_dir_id=cluster_next_dir_ids.get(ck, 0),
                        ip_sps_disabled=cluster_ip_sps_disabled.get(ck, False),
                        pre_ts_vib_disabled=cluster_pre_ts_vib_disabled.get(
                            ck, False
                        ),
                        min_ea_ev=cluster_min_ea.get(ck),
                    )

        pending_opt_meta: dict[
            str, list[tuple[str, tuple[bool, int, str]]]
        ] = {}
        for ck, raw_cluster in all_raw_clusters.items():
            if ck in cached_map:
                opt_c = cached_map[ck]
                self.logger.info(f"Read '{ck}' from the DB for {opt_c}.")
                if isinstance(opt_c, System):
                    e_val = (
                        float("nan")
                        if opt_c.energy is None
                        else float(opt_c.energy)
                    )
                    for rk in sys_req_keys.pop(ck, []):
                        outcomes[rk] = (True, e_val)
                _enqueue_cluster(ck, opt_c, cluster_meta[ck], from_cache=True)
            else:
                pending_opt_meta[ck] = cluster_meta[ck]
                is_sys = isinstance(raw_cluster, System)
                scheduler.enqueue_optimization(
                    OptWorkItem(
                        cluster_key=ck,
                        cluster=raw_cluster,
                        labels=cluster_meta[ck],
                        target_type="system" if is_sys else "cluster",
                        allow_hash_change=is_sys,
                    )
                )
        scheduler.sort_optimizations_lpt()

        new_since_persist = 0
        last_persist = perf_counter()
        persist_interval = float(expl_cfg.persist_interval_seconds)
        persist_every = max(1, int(expl_cfg.persist_every_n_new))

        def _dispatch(item: WorkItem) -> None:
            if isinstance(item, OptWorkItem):
                pool.submit(
                    "run_optimization",
                    item.cluster,
                    item.cluster_key,
                    meta=item,
                    allow_hash_change=item.allow_hash_change,
                    allow_not_connected=False,
                    run_vibration=need_opt_vib,
                    deep_copy=True,
                )
            elif isinstance(item, BulkWorkItem):
                c_ref = cluster_refs[item.cluster_key]
                pool.submit(
                    "run_neb",
                    c_ref,
                    item.cluster_key,
                    item.intermediate_atoms,
                    item.final_atoms,
                    meta=item,
                    candidate_key=item.candidate_key,
                    for_system=item.for_system,
                    allow_fixed_bonds_change=False,
                    deep_copy=True,
                )
            elif isinstance(item, AdsWorkItem):
                c_ref = cluster_refs[item.cluster_key]
                g_ref = gas_refs[item.gas_key]
                pool.submit(
                    "run_adsorption",
                    g_ref,
                    c_ref,
                    item.cluster_key,
                    item.gas_key,
                    meta=item,
                    initial_atoms=item.initial_atoms,
                    adsorbate_atoms=item.adsorbate_atoms,
                    for_system=item.for_system,
                    known_events=known_events_ref,
                    deep_copy=True,
                    irun=item.irun,
                )
            else:
                assert isinstance(item, DimerWorkItem)
                ck = item.cluster_key
                c_ref = cluster_refs[ck]
                sp_ref = known_sps_refs.get(ck)
                sm_ref = soft_modes_refs.get(ck)
                pool.submit(
                    "run_dimer",
                    c_ref,
                    ck,
                    meta=item,
                    attempt_spec=item.spec,
                    known_events=known_events_ref,
                    known_sps=sp_ref,
                    soft_modes=sm_ref,
                    gas_cache=gas_cache_ref,
                    for_system=item.spec.for_system,
                    allow_metal_element_in_gas=False,
                    allow_fixed_bonds_change=False,
                    allow_desorption="all",
                    deep_copy=True,
                )

        def _fill_pool(
            *,
            exclude_dimer_clusters: set[str] | None = None,
        ) -> None:
            while pool.has_idle():
                item = scheduler.pop_next_work(
                    exclude_dimer_clusters=exclude_dimer_clusters
                )
                if item is None:
                    break
                _dispatch(item)

        def _synthesize_failure(meta: WorkItem, exc: BaseException) -> Any:
            err_msg = f"Ray worker failure: {exc}"
            if isinstance(meta, OptWorkItem):
                return HelperOptimizationResult(
                    result=None,
                    message=err_msg,
                    graph_label=meta.cluster_key,
                )
            if isinstance(meta, BulkWorkItem):
                return HelperNebResult(
                    result=None,
                    message=err_msg,
                    candidate_key=meta.candidate_key,
                    for_cluster=meta.cluster_key,
                    for_system=meta.for_system,
                    is_failed=True,
                )
            if isinstance(meta, AdsWorkItem):
                return HelperAdsorptionResult(
                    result=None,
                    message=err_msg,
                    for_cluster=meta.cluster_key,
                    for_gas=meta.gas_key,
                    for_system=meta.for_system,
                    is_failed=True,
                    irun=meta.irun,
                )
            assert isinstance(meta, DimerWorkItem)
            return HelperDimerResult(
                result=None,
                message=err_msg,
                is_failed=True,
                for_cluster=meta.cluster_key,
                for_system=meta.spec.for_system,
                dir_id=meta.spec.dir_id,
                batch_id=meta.spec.batch_id,
                seed=meta.spec.seed,
                strategy=meta.spec.strategy,
                audit_no_ip_sps=meta.spec.audit_no_ip_sps,
            )

        def _queue_late_audit(
            actor_ops: list[dict[str, Any]],
            late_res: HelperDimerResult,
        ) -> None:
            late_hash = (
                late_res.matched_event_hash
                if late_res.matched_event_hash
                else (
                    late_res.result.hash if late_res.result is not None else ""
                )
            )
            late_outcome: AttemptOutcome
            if late_res.is_early_old:
                late_outcome = "old_early"
            elif late_res.is_pre_ts_vib_old:
                late_outcome = "old_pre_ts_vib"
            elif late_res.is_pre_vib_old:
                late_outcome = "old_pre_vib"
            elif late_res.result is not None:
                late_outcome = "old"
            else:
                late_outcome = "fail"
            audit = build_audit_record_for_dimer(
                late_res,
                outcome=late_outcome,
                event_hash=late_hash,
                is_late=True,
            )
            actor_ops.append({"op": "audit_only", "audit": audit})

        can_overlap_actor = actor_call is _DEFAULT_ACTOR_CALL and hasattr(
            getattr(self.actor, "record_attempt_batch", None), "remote"
        )

        _fill_pool()
        while pool.inflight_count > 0 or scheduler.has_issuable_work():
            _fill_pool()
            if pool.inflight_count == 0:
                break
            completed = pool.wait_batch(
                max_returns=min(16, max(1, pool.inflight_count)),
                timeout=0.0,
            )
            actor_ops: list[dict[str, Any]] = []
            opt_newly_ready: list[tuple[str, str, Cluster | System]] = []
            touched_dimer_clusters: set[str] = set()
            closing_batch_clusters: set[str] = set()
            gas_cache_dirty = False
            known_events_dirty = False

            for res, meta, exc in completed:
                if exc is not None or res is None:
                    res = _synthesize_failure(
                        meta, exc or RuntimeError("empty result")
                    )
                if not isinstance(res, HelperResult):
                    raise NotImplementedError(
                        f"Unknown result type {type(res)}"
                    )
                self.logger.info(res.message)

                if isinstance(res, HelperOptimizationResult):
                    ck = res.graph_label or (
                        meta.cluster_key
                        if isinstance(meta, OptWorkItem)
                        else ""
                    )
                    req_keys_for_sys = sys_req_keys.pop(ck, [])
                    if isinstance(res.result, Cluster | System):
                        is_sys = isinstance(res.result, System)
                        res_key = res.result.get_key_for_metadata(False)
                        actor_ops.append(
                            {
                                "op": "write_sysgraph",
                                "graph": res.result,
                                "type": "system" if is_sys else "cluster",
                                "cluster_key": res_key,
                                "soft_modes": res.soft_modes,
                            }
                        )
                        if is_sys:
                            e_val = (
                                float("nan")
                                if res.result.energy is None
                                else float(res.result.energy)
                            )
                            for rk in req_keys_for_sys:
                                outcomes[rk] = (True, e_val)
                        if res.soft_modes is not None:
                            soft_modes_map[res_key] = res.soft_modes
                            soft_modes_refs[res_key] = ray.put(res.soft_modes)
                        opt_newly_ready.append((ck, res_key, res.result))
                    else:
                        pending_opt_meta.pop(ck, None)
                        for rk in req_keys_for_sys:
                            outcomes[rk] = (False, float("nan"))

                elif isinstance(res, HelperDimerResult):
                    ck = res.for_cluster
                    state = scheduler.dimer_states.get(ck)
                    if state is None:
                        continue
                    ready, late_items = state.receive_result(res)
                    for item in ready:
                        if state.stopped:
                            late_items.append(item)
                            continue
                        touched_dimer_clusters.add(ck)
                        check_finish_on_item = (
                            stopping_rule.name != "batch_plateau"
                        )
                        if item.is_high_barrier:
                            ev_hash = ""
                            audit = build_audit_record_for_dimer(
                                item, outcome="high_barrier"
                            )
                            actor_ops.append(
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
                                }
                            )
                        elif (
                            item.is_early_old
                            and item.matched_event_hash is not None
                        ):
                            ev_hash = item.matched_event_hash
                            audit = build_audit_record_for_dimer(
                                item, outcome="old_early", event_hash=ev_hash
                            )
                            actor_ops.append(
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
                                }
                            )
                        elif (
                            item.is_pre_vib_old
                            and item.matched_event_hash is not None
                        ):
                            ev_hash = item.matched_event_hash
                            pre_outcome: AttemptOutcome = (
                                "old_pre_ts_vib"
                                if item.is_pre_ts_vib_old
                                else "old_pre_vib"
                            )
                            audit = build_audit_record_for_dimer(
                                item, outcome=pre_outcome, event_hash=ev_hash
                            )
                            actor_ops.append(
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
                                }
                            )
                        elif item.result is not None:
                            ev_hash = item.result.hash
                            audit = build_audit_record_for_dimer(
                                item, outcome="new", event_hash=ev_hash
                            )
                            actor_ops.append(
                                {
                                    "op": "found",
                                    "kind": "dimer",
                                    "event": item.result,
                                    "for_gas": None,
                                    "for_cluster": ck,
                                    "for_system": item.for_system,
                                    "already_simplified": (
                                        item.already_simplified
                                    ),
                                    "ea_ev": item.ea_ev,
                                    "ts_disp_flat": item.ts_disp_flat,
                                    "ts_mode_flat": item.ts_mode_flat,
                                    "dir_id": item.dir_id,
                                    "check_finish": check_finish_on_item,
                                    "audit": audit,
                                }
                            )
                            if item.result.G is not None:
                                gk = item.result.G.get_key_for_metadata(False)
                                if gk not in gas_cache:
                                    gas_cache[gk] = item.result.G
                                    gas_cache_dirty = True
                        else:
                            ev_hash = ""
                            audit = build_audit_record_for_dimer(
                                item, outcome="fail"
                            )
                            actor_ops.append(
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
                                }
                            )

                        if item.audit_no_ip_sps and item.audit_candidate_hash:
                            actor_ops.append(
                                {
                                    "op": "ip_sps_audit",
                                    "cluster_key": ck,
                                    "dir_id": item.dir_id,
                                    "is_false_positive": (
                                        ev_hash != item.audit_candidate_hash
                                    ),
                                }
                            )
                        if (
                            item.audit_no_ip_sps
                            and item.pre_ts_vib_audit_candidate_hash
                        ):
                            actor_ops.append(
                                {
                                    "op": "pre_ts_vib_audit",
                                    "cluster_key": ck,
                                    "dir_id": item.dir_id,
                                    "is_false_positive": (
                                        ev_hash
                                        != item.pre_ts_vib_audit_candidate_hash
                                    ),
                                }
                            )
                        if item.dir_id is not None:
                            actor_ops.append(
                                {
                                    "op": "advance_dir_id",
                                    "cluster_key": ck,
                                    "next_dir_id": item.dir_id + 1,
                                }
                            )
                            if ((item.dir_id + 1) % state.batch_size) == 0:
                                defer_zero = (
                                    state.ip_sps_auto_halve
                                    and not state.ip_sps_disabled
                                    and state.effective_thetacutoff > 2.0
                                )
                                state.awaiting_batch_close = True
                                closing_batch_clusters.add(ck)
                                actor_ops.append(
                                    {
                                        "op": "close_batch",
                                        "cluster_key": ck,
                                        "dir_id": item.dir_id,
                                        "defer_stop_on_zero": defer_zero,
                                    }
                                )
                    for late_res in late_items:
                        _queue_late_audit(actor_ops, late_res)

                elif isinstance(res, HelperAdsorptionResult):
                    ck = res.for_cluster
                    gk = res.for_gas
                    label_key = f"{ck}_{gk}"
                    if (
                        res.is_pre_vib_old
                        and res.matched_event_hash is not None
                    ):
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
                            res,
                            irun=res.irun,
                            outcome="new",
                            event_hash=res.result.hash,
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
                    if scheduler.mark_adsorption_item_done(label_key):
                        actor_ops.append(
                            {"op": "add_adsorption", "label": label_key}
                        )

                elif isinstance(res, HelperNebResult):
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
                        {
                            "op": "add_bulk",
                            "label": f"{ck}@{res.candidate_key}",
                        }
                    )

            if actor_ops:
                now = perf_counter()
                should_persist = (
                    new_since_persist >= persist_every
                    or (now - last_persist) >= persist_interval
                )
                if can_overlap_actor:
                    ack_ref = actor_submit(
                        self.actor,
                        "record_attempt_batch",
                        actor_ops,
                        persist=should_persist,
                    )
                    # Overlap Actor disk I/O & persistence with dispatching
                    # ready work on idle workers for all untouched clusters.
                    _fill_pool(exclude_dimer_clusters=touched_dimer_clusters)
                    acks = ray.get(ack_ref)
                else:
                    acks = actor_call(
                        self.actor,
                        "record_attempt_batch",
                        actor_ops,
                        persist=should_persist,
                    )
                for ck_cb in closing_batch_clusters:
                    st_cb = scheduler.dimer_states.get(ck_cb)
                    if st_cb is not None:
                        st_cb.awaiting_batch_close = False
                if should_persist:
                    new_since_persist = 0
                    last_persist = now

                extra_late_ops: list[dict[str, Any]] = []
                for ack in acks:
                    op = ack["op"]
                    if op == "found":
                        if ack.get("is_new"):
                            new_since_persist += 1
                            fp = ack.get("fingerprint")
                            ev_h = ack.get("event_hash")
                            if fp is not None and ev_h:
                                known_events[ev_h] = fp
                                known_events_dirty = True
                        if ack.get("finished"):
                            ck = ack["cluster_key"]
                            st = scheduler.dimer_states.get(ck)
                            if st is not None and not st.stopped:
                                flushed = st.mark_stopped(
                                    ack.get("stop_dir_id")
                                )
                                for late_r in flushed:
                                    _queue_late_audit(extra_late_ops, late_r)
                                cov = ack.get("coverage")
                                cov_s = cov.summary_str() if cov else ""
                                self.logger.info(
                                    f"Finish exploration for {ck} "
                                    f"(rule={stopping_rule.name}, "
                                    f"stop_dir_id={st.stop_dir_id}): {cov_s}"
                                )
                    elif op == "ip_sps_audit" and ack.get("disabled"):
                        ck = ack["cluster_key"]
                        st = scheduler.dimer_states.get(ck)
                        if st is not None and not st.ip_sps_disabled:
                            st.ip_sps_disabled = True
                            self.logger.warning(
                                f"IP-SPS audit false-positive rate > 2% for "
                                f"{ck}; disabling IP-SPS for this cluster."
                            )
                    elif op == "pre_ts_vib_audit" and ack.get("disabled"):
                        ck = ack["cluster_key"]
                        st = scheduler.dimer_states.get(ck)
                        if st is not None and not st.pre_ts_vib_disabled:
                            st.pre_ts_vib_disabled = True
                            self.logger.warning(
                                "Pre-TS-vib audit false-positive rate > 2% "
                                f"for {ck}; disabling pre-TS-vib dedup."
                            )
                    elif op == "close_batch" and not ack.get("skipped"):
                        ck = ack["cluster_key"]
                        sp_snap = ack.get("known_sps")
                        if sp_snap is not None:
                            known_sps[ck] = sp_snap
                            known_sps_refs[ck] = ray.put(sp_snap)
                        st = scheduler.dimer_states.get(ck)
                        if st is not None:
                            if "min_ea_ev" in ack:
                                st.min_ea_ev = ack["min_ea_ev"]
                        if st is not None and not st.stopped:
                            if ack.get("finished"):
                                flushed = st.mark_stopped(
                                    ack.get("stop_dir_id")
                                )
                                for late_r in flushed:
                                    _queue_late_audit(extra_late_ops, late_r)
                                cov = ack.get("coverage")
                                cov_s = cov.summary_str() if cov else ""
                                self.logger.info(
                                    f"Finish exploration for {ck} "
                                    f"(rule={stopping_rule.name}, "
                                    f"stop_dir_id={st.stop_dir_id}): {cov_s}"
                                )
                            elif st.maybe_halve_thetacutoff(
                                new_in_batch=int(ack.get("new_in_batch", 0))
                            ):
                                self.logger.info(
                                    f"Halved IP-SPS thetacutoff for {ck} to "
                                    f"{st.effective_thetacutoff:.2f} deg."
                                )
                if extra_late_ops:
                    actor_call(
                        self.actor,
                        "record_attempt_batch",
                        extra_late_ops,
                        persist=False,
                    )

            # Enqueue newly optimized clusters/systems immediately (pipelining)
            for orig_ck, res_key, opt_cluster in opt_newly_ready:
                meta_list = pending_opt_meta.pop(orig_ck, [])
                if meta_list:
                    _enqueue_cluster(res_key, opt_cluster, meta_list)

            if known_events_dirty:
                known_events_ref = ray.put(known_events)
                self._known_events_ref = known_events_ref
            if gas_cache_dirty:
                gas_cache_ref = ray.put(gas_cache)
                self._gas_cache_ref = gas_cache_ref

        unfinished_keys = [
            ck for ck, st in scheduler.dimer_states.items() if not st.stopped
        ]
        cov_map = actor_call(
            self.actor, "finish_exploration_batch", unfinished_keys
        )
        for ck in unfinished_keys:
            st = scheduler.dimer_states[ck]
            cov = cov_map[ck]
            self.logger.info(
                f"Cluster {ck} reached budget (maxtry={st.maxtry}): "
                f"{cov.summary_str()}"
            )
        return outcomes

    # ------------------------------------------------------------------
    #   Legacy helpers kept for backward-compatible unit tests & callers
    # ------------------------------------------------------------------
    def _optimize_clusters(
        self,
        dct: dict[tuple[bool, int, str], Cluster],
        *,
        config_ref: Any | None = None,
    ) -> dict[tuple[bool, int, str], Cluster]:
        start = perf_counter()
        self.logger.info(f"Start to optimize the {len(dct)} cluster.")
        optimized: dict[tuple[bool, int, str], Cluster] = {}
        pending: dict = {}
        for label, cluster in dct.items():
            key = cluster.get_key_for_metadata()
            cached = actor_call(
                self.actor,
                "object_has_been_optimized",
                cluster,
            )
            if cached is not None:
                optimized[label] = cached
                self.logger.info(f"Read '{key}' from the DB for {cached}.")
                continue
            ref = submit_task(
                task_optimization,
                actor=self.actor,
                config=self.config,
                config_ref=config_ref,
                graph=cluster,
                graph_label=key,
                allow_hash_change=False,
                allow_not_connected=False,
                run_vibration=True,
                deep_copy=True,
            )
            pending[ref] = label

        while len(pending) > 0:
            done, _ = ray.wait(list(pending), num_returns=1)
            ref = done[0]
            label = pending.pop(ref)
            result = ray.get(ref)
            self.logger.info(result.message)
            if result.result is None:
                continue
            graph_opt = result.result
            if isinstance(graph_opt, Gas):
                type_ = "gas"
            elif isinstance(graph_opt, Cluster):
                type_ = "cluster"
            elif isinstance(graph_opt, System):
                type_ = "system"
            else:
                raise ValueError(f"Unknown type: {type(graph_opt)}")
            actor_call(self.actor, "write_sysgraph", graph_opt, type_)
            optimized[label] = graph_opt

        actor_call(self.actor, "persistence")
        self.logger.info(
            "All optimization jobs are done in "
            f"{perf_counter() - start:.2f} seconds."
        )
        return optimized

    def _bulk_candidates(
        self,
        cluster: Cluster,
    ) -> list[tuple[str, Atoms, Atoms]]:
        """Return unexplored Voronoi NEB candidates for a bulk cluster."""
        cluster_key = cluster.get_key_for_metadata(False)
        atoms = cluster.to_ase(
            exclude_bond_attibutes=True,
            exclude_energetics=True,
        ).copy()
        all_candidates: list[tuple[str, Atoms, Atoms]] = []
        for index in np.unique(cluster.idx_core):
            all_candidates.extend(get_voronoi_candidates(atoms, int(index)))
        if not all_candidates:
            return []
        unexplored = set(
            actor_call(
                self.actor,
                "filter_bulk_candidates",
                cluster_key,
                [key for key, _, _ in all_candidates],
            )
        )
        return [
            (key, inter, final)
            for key, inter, final in all_candidates
            if key in unexplored
        ]

    def _submit_bulk(
        self,
        lst: list[Cluster],
        *,
        system_key: str = "",
        config_ref: Any | None = None,
    ) -> list:
        """Submit bulk NEB tasks for every unexplored Voronoi candidate."""
        refs: list = []
        for cluster in lst:
            cluster_key = cluster.get_key_for_metadata(False)
            candidates = self._bulk_candidates(cluster)
            if len(candidates) == 0:
                self.logger.info(
                    f"The bulk exploration for {cluster_key} is finished."
                )
                continue
            cluster_ref = ray.put(cluster)
            for key, intermediate_atoms, final_atoms in candidates:
                refs.append(
                    submit_task(
                        task_neb,
                        actor=self.actor,
                        config=self.config,
                        config_ref=config_ref,
                        cluster=cluster_ref,
                        intermediate_atoms=intermediate_atoms,
                        final_atoms=final_atoms,
                        candidate_key=key,
                        for_system=system_key,
                        allow_fixed_bonds_change=False,
                        deep_copy=True,
                    )
                )
            self.logger.info(
                f"Submit {len(candidates)} NEB tasks for "
                f"the bulk cluster {cluster_key}."
            )
        return refs

    def _submit_adsorption(
        self,
        cluster: Cluster,
        gas: Gas,
        *,
        system_key: str = "",
        config_ref: Any | None = None,
        cluster_ref: Any | None = None,
    ) -> list:
        cluster_key = cluster.get_key_for_metadata(False)
        gas_key = gas.get_key_for_metadata(False)
        graph_label = f"{cluster_key}_{gas_key}"

        if actor_call(
            self.actor,
            "exploration_can_be_finished",
            float(self.config.exploration.maxconfidence),
            cluster_key,
            gas_key,
        ):
            self.logger.info(
                f"The adsorption for {cluster_key} with {gas_key} "
                "has been explored."
            )
            return []

        assert cluster.ncore > 0, "graph must have core"
        adsorption_helper = Helper(
            atoms=cluster.to_ase(
                exclude_bond_attibutes=True,
                exclude_energetics=True,
            ).copy(),
            adsorbate=gas,
            core=np.unique(cluster.idx_core),
            nfibonacci=int(self.config.exploration.nfibonacci),
            distance_lst=np.arange(
                self.config.exploration.min_distance,
                self.config.exploration.max_distance,
                self.config.exploration.step_distance,
            ),
            use_direct=True,
            use_raw=True,
        )
        maxtry = int(self.config.exploration.maxtry)
        lst = np.arange(1, adsorption_helper.nrun).astype(int)
        if adsorption_helper.nrun > maxtry:
            lst = np.random.choice(lst, size=maxtry - 1, replace=False)
        np.random.shuffle(lst)
        lst = np.append([0], lst)
        gas_ref = ray.put(gas)
        refs = []
        for irun in lst:
            refs.append(
                submit_task(
                    task_adsorption,
                    actor=self.actor,
                    gas=gas_ref,
                    config=self.config,
                    config_ref=config_ref,
                    graph=cluster if cluster_ref is None else cluster_ref,
                    for_system=system_key,
                    initial_atoms=adsorption_helper(irun=irun).copy(),
                    graph_label=graph_label,
                    raise_when_fail=False,
                    deep_copy=True,
                )
            )
        self.logger.info(
            f"Submit {len(lst)}(nrun={adsorption_helper.nrun})"
            f" adsorption tasks for {cluster_key} with {gas_key}"
        )
        return refs

    def _collect(
        self,
        refs: list,
        *,
        dimer_refs: dict[str, list] | None = None,
    ) -> None:
        graph_label_seq: set[str] = set()
        pending = list(refs)
        tracked_dimer = dimer_refs if dimer_refs is not None else {}
        confidence = float(self.config.exploration.maxconfidence)
        while len(pending) > 0:
            result, pending = wait_one(pending)
            if not isinstance(result, HelperResult):
                raise NotImplementedError(
                    f"Unknown type {type(result)}, and the value is {result}."
                )
            self.logger.info(result.message)
            if isinstance(result, HelperAdsorptionResult):
                graph_label_seq.add(f"{result.for_cluster}_{result.for_gas}")
            elif isinstance(result, HelperDimerResult):
                cluster_key = result.for_cluster
                if cluster_key in tracked_dimer and (
                    result.has_been_finished
                    or actor_call(
                        self.actor,
                        "exploration_can_be_finished",
                        confidence,
                        cluster_key,
                    )
                ):
                    tracked_dimer.pop(cluster_key)
            elif isinstance(result, HelperNebResult):
                pass
            else:
                raise NotImplementedError(f"Unknown type {type(result)}")

        for graph_label in graph_label_seq:
            actor_call(self.actor, "add_adsorption", graph_label)
        actor_call(self.actor, "persistence")
