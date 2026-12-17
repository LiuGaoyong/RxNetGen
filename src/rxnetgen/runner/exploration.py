from collections import defaultdict
import os
from time import perf_counter
from typing import Any

import numpy as np
from ase import Atoms
from graphatoms.system import Cluster, Gas, System

from rxnetgen.config import (
    Config,
    effective_taw_ev,
    event_requires_vibration,
    event_uses_lazy_vibration,
)
from rxnetgen.network._attempt import AttemptOutcome, KnownEventFingerprint
from rxnetgen.network._recorder import OldNewRecorder4Confidence
from rxnetgen.network._stopping import build_stopping_rule
from rxnetgen.parallel import executor_map
from rxnetgen.runner.base._expl import ExplorationBase as _Base
from rxnetgen.runner.common._base import (
    RunnerABC,
    system_is_ready_for_exploration,
)
from rxnetgen.runner.common._helper_tasks import (
    HelperAdsorptionResult,
    HelperDimerResult,
    HelperNebResult,
    HelperOptimizationResult,
    HelperResult,
    compute_adsorption,
    compute_dimer,
    compute_neb,
    compute_optimization,
    helper_adsorption,
    helper_dimer,
    helper_neb,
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


def classify_clusters(
    config: Config,
    dct: dict[tuple[bool, int, str], Cluster],
) -> tuple[list[Cluster], list[Cluster], list[Cluster]]:
    """Split the clusters into bulk, surface and adsorption groups."""
    ncore_4_adspt = int(config.exploration.max_ncore_for_surface)
    if bool(config.exploration.surface_only_explore_single_core):
        ncore_4_surface = 1
    else:
        ncore_4_surface = ncore_4_adspt
    lst_4bulk: list[Cluster] = []
    lst_4surface: list[Cluster] = []
    lst_4adsorption: list[Cluster] = []
    for (is_surface, ncore, _), v in dct.items():
        if is_surface:
            if ncore <= ncore_4_surface:
                lst_4surface.append(v)
            if ncore <= ncore_4_adspt:
                lst_4adsorption.append(v)
        else:
            lst_4bulk.append(v)
    return lst_4bulk, lst_4surface, lst_4adsorption


def _classify_single_cluster(
    config: Config,
    is_surface: bool,
    ncore: int,
) -> tuple[bool, bool, bool]:
    """Return ``(is_bulk, is_surface_dimer, is_adsorption)`` flags."""
    ncore_4_adspt = int(config.exploration.max_ncore_for_surface)
    ncore_4_surface = (
        1
        if bool(config.exploration.surface_only_explore_single_core)
        else ncore_4_adspt
    )
    if not is_surface:
        return True, False, False
    return False, ncore <= ncore_4_surface, ncore <= ncore_4_adspt


class ExplorationBase(_Base):
    """Local/multiprocessing exploration runner with sliding window."""

    def _window_size(self) -> int:
        if str(self.config.parallel).lower() == "serial":
            return 1
        exec_nw = getattr(self.executor, "nworkers", None)
        if isinstance(exec_nw, int) and exec_nw > 0:
            return exec_nw
        p = int(self.config.parallel_workers)
        if p <= 0:
            p = os.cpu_count() or 1
        return max(1, p)

    def explore(
        self,
        system: System | Atoms | None = None,
    ) -> tuple[bool, float]:
        """Explore one system with sliding-window & prefix-ordered stopping."""
        res = self.explore_systems({"_single": system})
        return res.get("_single", (False, float("nan")))

    def explore_systems(
        self,
        systems: dict[str, System | Atoms | None],
    ) -> dict[str, tuple[bool, float]]:
        """Explore one or more systems sharing a global sliding-window pool.

        Workers execute pure ``compute_*`` functions (no per-task
        ``ReactionNetwork.from_config``). Surface dimer outcomes are settled
        strictly in contiguous ``dir_id`` prefix order so stopping and events
        are invariant to completion order and worker count.
        """
        outcomes: dict[str, tuple[bool, float]] = {}
        window = self._window_size()
        taw_ev, taw_buf_ev = effective_taw_ev(
            self.config.exploration,
            float(self.config.event.temperature),
        )
        need_opt_vib = event_requires_vibration(
            self.config.event
        ) or event_uses_lazy_vibration(self.config.event)
        stopping_rule = build_stopping_rule(
            self.config.exploration,
            temperature=float(self.config.event.temperature),
        )
        max_inflight_cluster = max(
            1, min(window, int(self.config.exploration.batch_size))
        )
        scheduler = GlobalExplorationScheduler(
            self.config,
            max_inflight_per_cluster=max_inflight_cluster,
            pool_size=window,
        )

        search_mode = str(
            getattr(self.config.exploration, "search_mode", "cluster")
        ).lower()

        # Track cluster/system optimization deduplication across systems:
        # key -> list of (system_key, (is_surface, ncore, hash))
        pending_opt_meta: dict[str, list[tuple[str, tuple[bool, int, str]]]] = (
            defaultdict(list)
        )
        opt_clusters_to_submit: dict[str, Cluster | System] = {}
        cached_clusters: dict[
            str,
            tuple[Cluster | System, list[tuple[str, tuple[bool, int, str]]]],
        ] = {}
        # Map initial system key -> req_keys in system mode (for energy update)
        sys_req_keys: dict[str, list[str]] = defaultdict(list)

        if search_mode == "system":
            for req_key, sys_obj in systems.items():
                sys_parsed = (
                    sys_obj
                    if isinstance(sys_obj, System)
                    else self.get_system_for(sys_obj)
                )
                sk = sys_parsed.get_key_for_metadata(False)
                label = (True, 1, sk)
                if sk in cached_clusters:
                    cached_clusters[sk][1].append((sk, label))
                    opt_e = cached_clusters[sk][0].energy
                    outcomes[req_key] = (
                        True,
                        float("nan") if opt_e is None else float(opt_e),
                    )
                    continue
                if sk in opt_clusters_to_submit:
                    pending_opt_meta[sk].append((sk, label))
                    sys_req_keys[sk].append(req_key)
                    continue
                existing = self.network.object_has_been_optimized(sys_parsed)
                if isinstance(
                    existing, System
                ) and system_is_ready_for_exploration(self.config, existing):
                    self.logger.info(
                        self._reformat_message(
                            f"Read '{sk}' from the DB for {existing}."
                        )
                    )
                    cached_clusters[sk] = (existing, [(sk, label)])
                    outcomes[req_key] = (
                        True,
                        float("nan")
                        if existing.energy is None
                        else float(existing.energy),
                    )
                else:
                    # If db_system has a relaxed geometry without frequencies,
                    # start from it to save optimization steps.
                    start_sys = (
                        existing if isinstance(existing, System) else sys_parsed
                    )
                    opt_clusters_to_submit[sk] = start_sys
                    pending_opt_meta[sk].append((sk, label))
                    sys_req_keys[sk].append(req_key)
        else:
            if (
                len(systems) > 1
                and getattr(type(self), "analysis", None) is RunnerABC.analysis
            ):
                analysis_map = self.analysis_batch(systems)
            else:
                analysis_map = {
                    req_key: self.analysis(system=sys_obj)
                    for req_key, sys_obj in systems.items()
                }
            for req_key in systems:
                dct, system_key, energy = analysis_map[req_key]
                if system_key == "":
                    outcomes[req_key] = (False, energy)
                    continue
                outcomes[req_key] = (True, energy)
                for label, cluster in dct.items():
                    ck = cluster.get_key_for_metadata(False)
                    if ck in cached_clusters:
                        cached_clusters[ck][1].append((system_key, label))
                        continue
                    if ck in opt_clusters_to_submit:
                        pending_opt_meta[ck].append((system_key, label))
                        continue
                    existing = self.network.object_has_been_optimized(cluster)
                    if existing is not None and isinstance(existing, Cluster):
                        self.logger.info(
                            self._reformat_message(
                                f"Read '{ck}' from the DB for {existing}."
                            )
                        )
                        cached_clusters[ck] = (existing, [(system_key, label)])
                    else:
                        opt_clusters_to_submit[ck] = cluster
                        pending_opt_meta[ck].append((system_key, label))

        # Shared read-only snapshots updated in Driver memory
        known_events: dict[str, KnownEventFingerprint] = (
            self.network.get_known_event_fingerprints()
        )
        known_sps: dict[
            str, tuple[list[str], np.ndarray, np.ndarray | None]
        ] = self.network.scheduler.export_all_known_sps()
        soft_modes_map: dict[str, np.ndarray] = (
            self.network.scheduler.export_all_soft_modes()
        )
        gas_cache: dict[str, Gas] = {
            g.get_key_for_metadata(False): g for g in self.gas_lst
        }
        for gk in list(self.network.db_gas):
            if gk not in gas_cache:
                loaded_g = self.network.read_sysgraph(gk, "gas")
                assert isinstance(loaded_g, Gas)
                gas_cache[gk] = loaded_g
        # In serial mode (window == 1), tasks run synchronously in-process so
        # no defensive snapshot copy is needed for an async pickle feeder.
        known_events_snap: dict[str, KnownEventFingerprint] = (
            dict(known_events) if window > 1 else known_events
        )
        gas_cache_snap: dict[str, Gas] = (
            dict(gas_cache) if window > 1 else gas_cache
        )
        worker_cfg: Config | None = (
            None
            if getattr(self.executor, "has_worker_config", False)
            else self.config
        )

        def _enqueue_cluster_exploration(
            cluster: Cluster | System,
            meta_list: list[tuple[str, tuple[bool, int, str]]],
        ) -> None:
            ck = cluster.get_key_for_metadata(False)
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
                    explored_bulk=self.network.recorder.bulk,
                    for_system=for_sys,
                )
                if n_b == 0:
                    self.logger.info(
                        self._reformat_message(
                            f"The bulk exploration for {ck} is finished."
                        )
                    )
            if need_ads:
                for gas in self.gas_lst:
                    n_a = scheduler.enqueue_adsorption(
                        cluster,
                        gas,
                        finished_adsorptions=self.network.recorder.adsorption,
                        for_system=for_sys,
                    )
                    if n_a == 0:
                        gk = gas.get_key_for_metadata(False)
                        self.logger.info(
                            self._reformat_message(
                                f"The adsorption for {ck} with {gk} "
                                "has been explored."
                            )
                        )
            if need_surface:
                if self.network.exploration_can_be_finished(
                    confidence=float(self.config.exploration.maxconfidence),
                    cluster_key=ck,
                    stopping_rule=stopping_rule,
                ):
                    self.logger.info(
                        self._reformat_message(
                            f"the cluster {ck} has been explored."
                        )
                    )
                else:
                    rec = self.network.recorder.cluster.get(ck)
                    scheduler.register_surface_cluster(
                        cluster,
                        for_system=for_sys,
                        start_dir_id=rec.next_dir_id if rec else 0,
                        ip_sps_disabled=(rec.ip_sps_disabled if rec else False),
                        pre_ts_vib_disabled=(
                            rec.pre_ts_vib_disabled if rec else False
                        ),
                        min_ea_ev=(rec.min_ea if rec else None),
                    )

        # Register already-optimized clusters immediately
        for ck, (cluster, meta_list) in cached_clusters.items():
            _enqueue_cluster_exploration(cluster, meta_list)

        # Queue unoptimized clusters/systems (highest priority, LPT)
        for ck, cluster in opt_clusters_to_submit.items():
            is_sys = isinstance(cluster, System)
            scheduler.enqueue_optimization(
                OptWorkItem(
                    cluster_key=ck,
                    cluster=cluster,
                    labels=pending_opt_meta[ck],
                    target_type="system" if is_sys else "cluster",
                    allow_hash_change=is_sys,
                )
            )
        scheduler.sort_optimizations_lpt()

        futures: list[Any] = []
        new_since_persist = 0
        last_persist = perf_counter()
        persist_interval = float(
            self.config.exploration.persist_interval_seconds
        )
        persist_every = max(1, int(self.config.exploration.persist_every_n_new))

        def _maybe_persist() -> None:
            nonlocal new_since_persist, last_persist
            now = perf_counter()
            if (
                new_since_persist >= persist_every
                or (now - last_persist) >= persist_interval
            ):
                self.network.persistence()
                new_since_persist = 0
                last_persist = now

        def _submit_item(item: WorkItem) -> Any:
            if isinstance(item, OptWorkItem):
                return self.executor.submit(
                    compute_optimization,
                    config=worker_cfg,
                    graph=item.cluster,
                    graph_label=item.cluster_key,
                    allow_hash_change=item.allow_hash_change,
                    allow_not_connected=False,
                    run_vibration=need_opt_vib,
                    deep_copy=True,
                )
            if isinstance(item, BulkWorkItem):
                return self.executor.submit(
                    compute_neb,
                    config=worker_cfg,
                    cluster=item.cluster,
                    cluster_key=item.cluster_key,
                    intermediate_atoms=item.intermediate_atoms,
                    final_atoms=item.final_atoms,
                    candidate_key=item.candidate_key,
                    for_system=item.for_system,
                    allow_fixed_bonds_change=False,
                    simplify_in_worker=True,
                    deep_copy=True,
                )
            if isinstance(item, AdsWorkItem):
                return self.executor.submit(
                    compute_adsorption,
                    gas=item.gas,
                    config=worker_cfg,
                    graph=item.cluster,
                    cluster_key=item.cluster_key,
                    gas_key=item.gas_key,
                    initial_atoms=item.initial_atoms,
                    adsorbate_atoms=item.adsorbate_atoms,
                    for_system=item.for_system,
                    known_events=known_events_snap,
                    simplify_in_worker=True,
                    deep_copy=True,
                    irun=item.irun,
                )
            assert isinstance(item, DimerWorkItem)
            return self.executor.submit(
                compute_dimer,
                config=worker_cfg,
                cluster=item.cluster,
                cluster_key=item.cluster_key,
                allow_metal_element_in_gas=False,
                allow_fixed_bonds_change=False,
                allow_desorption="all",
                for_system=item.spec.for_system,
                gas_cache=gas_cache_snap,
                known_events=known_events_snap,
                known_sps=known_sps.get(item.cluster_key),
                soft_modes=soft_modes_map.get(item.cluster_key),
                attempt_spec=item.spec,
                simplify_in_worker=True,
                deep_copy=True,
            )

        def _fill_window() -> None:
            while len(futures) < window:
                item = scheduler.pop_next_work()
                if item is None:
                    break
                futures.append(_submit_item(item))

        def _handle_dimer_commit(res: HelperDimerResult) -> None:
            nonlocal new_since_persist, known_events_snap, gas_cache_snap
            ck = res.for_cluster
            state = scheduler.dimer_states.get(ck)
            if state is None:
                return
            ready, late_items = state.receive_result(res)
            for item in ready:
                if state.stopped:
                    late_items.append(item)
                    continue
                ev_hash = ""
                outcome: AttemptOutcome
                if item.is_high_barrier:
                    outcome = "high_barrier"
                    audit = build_audit_record_for_dimer(item, outcome=outcome)
                    label = self.network.found(
                        None,
                        for_gas=None,
                        for_cluster=ck,
                        for_system=item.for_system,
                        kind="dimer",
                        persist=False,
                        is_high_barrier=True,
                        ea_ev=item.ea_ev,
                        taw_ev=taw_ev,
                        buffer_ev=taw_buf_ev,
                        audit=audit,
                    )
                elif item.is_early_old and item.matched_event_hash is not None:
                    ev_hash = item.matched_event_hash
                    outcome = "old_early"
                    audit = build_audit_record_for_dimer(
                        item, outcome=outcome, event_hash=ev_hash
                    )
                    label = self.network.found(
                        None,
                        for_gas=None,
                        for_cluster=ck,
                        for_system=item.for_system,
                        kind="dimer",
                        persist=False,
                        matched_event_hash=ev_hash,
                        is_early=True,
                        taw_ev=taw_ev,
                        buffer_ev=taw_buf_ev,
                        audit=audit,
                    )
                elif (
                    item.is_pre_vib_old and item.matched_event_hash is not None
                ):
                    ev_hash = item.matched_event_hash
                    outcome = (
                        "old_pre_ts_vib"
                        if item.is_pre_ts_vib_old
                        else "old_pre_vib"
                    )
                    audit = build_audit_record_for_dimer(
                        item, outcome=outcome, event_hash=ev_hash
                    )
                    label = self.network.found(
                        None,
                        for_gas=None,
                        for_cluster=ck,
                        for_system=item.for_system,
                        kind="dimer",
                        persist=False,
                        matched_event_hash=ev_hash,
                        is_pre_vib=True,
                        is_pre_ts_vib=item.is_pre_ts_vib_old,
                        taw_ev=taw_ev,
                        buffer_ev=taw_buf_ev,
                        audit=audit,
                    )
                elif item.result is not None:
                    ev_hash = item.result.hash
                    is_cluster_new_pred = (
                        self.network.recorder.cluster.get(ck) is None
                        or self.network.recorder.cluster[ck].hits.get(
                            ev_hash, 0
                        )
                        == 0
                    )
                    outcome = "new" if is_cluster_new_pred else "old"
                    audit = build_audit_record_for_dimer(
                        item, outcome=outcome, event_hash=ev_hash
                    )
                    label = self.network.found(
                        item.result,
                        for_gas=None,
                        for_cluster=ck,
                        for_system=item.for_system,
                        kind="dimer",
                        persist=False,
                        already_simplified=item.already_simplified,
                        ea_ev=item.ea_ev,
                        taw_ev=taw_ev,
                        buffer_ev=taw_buf_ev,
                        ts_disp_flat=item.ts_disp_flat,
                        ts_mode_flat=item.ts_mode_flat,
                        audit=audit,
                    )
                    if item.result.G is not None:
                        gk = item.result.G.get_key_for_metadata(False)
                        if gk not in gas_cache:
                            gas_cache[gk] = item.result.G
                            if window > 1:
                                gas_cache_snap = dict(gas_cache)
                    if label.startswith("new"):
                        new_since_persist += 1
                    if ev_hash not in known_events:
                        fp = self.network.get_event_fingerprint(ev_hash)
                        if fp is not None:
                            known_events[ev_hash] = fp
                            if window > 1:
                                known_events_snap = dict(known_events)
                else:
                    outcome = "fail"
                    audit = build_audit_record_for_dimer(item, outcome=outcome)
                    label = self.network.found(
                        item.message,
                        for_gas=None,
                        for_cluster=ck,
                        for_system=item.for_system,
                        kind="dimer",
                        persist=False,
                        audit=audit,
                    )

                # Audit IP-SPS & pre-TS-vib predictions on audit strides
                if item.audit_no_ip_sps and item.audit_candidate_hash:
                    is_fp = ev_hash != item.audit_candidate_hash
                    disabled = self.network.record_ip_sps_audit(
                        ck, is_false_positive=is_fp, persist=False
                    )
                    if disabled and not state.ip_sps_disabled:
                        state.ip_sps_disabled = True
                        self.logger.warning(
                            self._reformat_message(
                                f"IP-SPS audit false-positive rate > 2% for "
                                f"{ck}; disabling IP-SPS for this cluster."
                            )
                        )
                if (
                    item.audit_no_ip_sps
                    and item.pre_ts_vib_audit_candidate_hash
                ):
                    is_fp = ev_hash != item.pre_ts_vib_audit_candidate_hash
                    disabled = self.network.record_pre_ts_vib_audit(
                        ck, is_false_positive=is_fp, persist=False
                    )
                    if disabled and not state.pre_ts_vib_disabled:
                        state.pre_ts_vib_disabled = True
                        self.logger.warning(
                            self._reformat_message(
                                "Pre-TS-vib audit false-positive rate > 2% "
                                f"for {ck}; disabling pre-TS-vib dedup."
                            )
                        )

                if item.dir_id is not None:
                    self.network.advance_cluster_dir_id(
                        ck, item.dir_id + 1, persist=False
                    )

                batch_done, new_in_batch = state.note_committed(
                    is_cluster_new=label.startswith("new")
                )
                halved = False
                if batch_done:
                    self.network.record_cluster_batch_summary(
                        ck, new_in_batch, persist=False
                    )
                    state.min_ea_ev = self.network.get_cluster_min_ea(ck)
                    sp_snap = self.network.scheduler.get_known_sps(ck)
                    if sp_snap is not None:
                        known_sps[ck] = sp_snap
                    halved = state.maybe_halve_thetacutoff(
                        new_in_batch=new_in_batch
                    )
                    if halved:
                        self.logger.info(
                            self._reformat_message(
                                f"Halved IP-SPS thetacutoff for {ck} to "
                                f"{state.effective_thetacutoff:.2f} deg."
                            )
                        )

                # Evaluate stopping rule strictly on committed prefix
                should_eval_stop = (
                    stopping_rule.name != "batch_plateau" or batch_done
                )
                if (
                    not halved
                    and should_eval_stop
                    and self.network.exploration_can_be_finished(
                        confidence=float(self.config.exploration.maxconfidence),
                        cluster_key=ck,
                        stopping_rule=stopping_rule,
                    )
                ):
                    buffered_late = state.mark_stopped(item.dir_id)
                    late_items.extend(buffered_late)
                    cov = self.network.coverage_stats(ck, taw_ev=taw_ev)
                    self.logger.info(
                        self._reformat_message(
                            f"Finish exploration for {ck} "
                            f"(rule={stopping_rule.name}, "
                            f"stop_dir_id={state.stop_dir_id}): "
                            f"{cov.summary_str()}"
                        )
                    )

            # Strategy 1 (strict reproducibility): log late results to
            # attempts.jsonl only; do not write to DB or update counters.
            for late_res in late_items:
                late_hash = (
                    late_res.matched_event_hash
                    if late_res.matched_event_hash
                    else (
                        late_res.result.hash
                        if late_res.result is not None
                        else ""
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
                self.network.record_audit(audit)

        _fill_window()
        while futures:
            batch_results, futures = self.executor.wait_batch(
                futures,
                max_returns=min(16, max(1, len(futures))),
            )
            with self.network.batch_io():
                for future_result in batch_results:
                    if not isinstance(future_result, HelperResult):
                        raise NotImplementedError(
                            f"Unknown result type {type(future_result)}"
                        )
                    self.logger.info(
                        self._reformat_message(future_result.message)
                    )
                    if isinstance(future_result, HelperOptimizationResult):
                        ck = future_result.graph_label
                        meta_list = pending_opt_meta.pop(ck, [])
                        req_keys_for_sys = sys_req_keys.pop(ck, [])
                        if isinstance(future_result.result, Cluster | System):
                            is_sys = isinstance(future_result.result, System)
                            res_key = future_result.result.get_key_for_metadata(
                                False
                            )
                            self.network.write_sysgraph(
                                future_result.result,
                                "system" if is_sys else "cluster",
                            )
                            if is_sys:
                                e_val = (
                                    float("nan")
                                    if future_result.result.energy is None
                                    else float(future_result.result.energy)
                                )
                                for rk in req_keys_for_sys:
                                    outcomes[rk] = (True, e_val)
                            if future_result.soft_modes is not None:
                                self.network.set_cluster_soft_modes(
                                    res_key,
                                    future_result.soft_modes,
                                    persist=False,
                                )
                                soft_modes_map[res_key] = (
                                    future_result.soft_modes
                                )
                            if meta_list:
                                _enqueue_cluster_exploration(
                                    future_result.result, meta_list
                                )
                        elif req_keys_for_sys:
                            for rk in req_keys_for_sys:
                                outcomes[rk] = (False, float("nan"))
                    elif isinstance(future_result, HelperDimerResult):
                        _handle_dimer_commit(future_result)
                    elif isinstance(future_result, HelperAdsorptionResult):
                        ck = future_result.for_cluster
                        gk = future_result.for_gas
                        label_key = f"{ck}_{gk}"
                        if (
                            future_result.is_pre_vib_old
                            and future_result.matched_event_hash is not None
                        ):
                            audit = build_audit_record_for_adsorption(
                                future_result,
                                irun=future_result.irun,
                                outcome="old_pre_vib",
                                event_hash=future_result.matched_event_hash,
                            )
                            self.network.found(
                                None,
                                for_gas=gk,
                                for_cluster=ck,
                                for_system=future_result.for_system,
                                kind="adsorption",
                                persist=False,
                                matched_event_hash=(
                                    future_result.matched_event_hash
                                ),
                                is_pre_vib=True,
                                audit=audit,
                            )
                        elif future_result.result is not None:
                            ev_h = future_result.result.hash
                            audit = build_audit_record_for_adsorption(
                                future_result,
                                irun=future_result.irun,
                                outcome="new",
                                event_hash=ev_h,
                            )
                            lbl = self.network.found(
                                future_result.result,
                                for_gas=gk,
                                for_cluster=ck,
                                for_system=future_result.for_system,
                                kind="adsorption",
                                persist=False,
                                already_simplified=(
                                    future_result.already_simplified
                                ),
                                audit=audit,
                            )
                            if lbl.startswith("new"):
                                new_since_persist += 1
                            if ev_h not in known_events:
                                fp = self.network.get_event_fingerprint(ev_h)
                                if fp is not None:
                                    known_events[ev_h] = fp
                                    if window > 1:
                                        known_events_snap = dict(known_events)
                        else:
                            audit = build_audit_record_for_adsorption(
                                future_result,
                                irun=future_result.irun,
                                outcome="fail",
                            )
                            self.network.found(
                                future_result.message,
                                for_gas=gk,
                                for_cluster=ck,
                                for_system=future_result.for_system,
                                kind="adsorption",
                                persist=False,
                                audit=audit,
                            )
                        if scheduler.mark_adsorption_item_done(label_key):
                            self.network.mark_adsorption_done(
                                label_key, persist=False
                            )
                    elif isinstance(future_result, HelperNebResult):
                        ck = future_result.for_cluster
                        if future_result.result is not None:
                            ev_h = future_result.result.hash
                            audit = build_audit_record_for_neb(
                                future_result, outcome="new", event_hash=ev_h
                            )
                            lbl = self.network.found(
                                future_result.result,
                                for_gas=None,
                                for_cluster=ck,
                                for_system=future_result.for_system,
                                kind="bulk",
                                persist=False,
                                already_simplified=(
                                    future_result.already_simplified
                                ),
                                audit=audit,
                            )
                            if lbl.startswith("new"):
                                new_since_persist += 1
                        else:
                            audit = build_audit_record_for_neb(
                                future_result, outcome="fail"
                            )
                            self.network.found(
                                future_result.message,
                                for_gas=None,
                                for_cluster=ck,
                                for_system=future_result.for_system,
                                kind="bulk",
                                persist=False,
                                audit=audit,
                            )
                        self.network.mark_bulk_done(
                            f"{ck}@{future_result.candidate_key}",
                            persist=False,
                        )
                    else:
                        raise NotImplementedError(
                            f"Unknown type {type(future_result)}"
                        )
            _maybe_persist()
            _fill_window()

        # Log final coverage summary for any cluster that exhausted maxtry
        for ck, state in scheduler.dimer_states.items():
            if not state.stopped:
                cov = self.network.coverage_stats(ck, taw_ev=taw_ev)
                self.logger.info(
                    self._reformat_message(
                        f"Cluster {ck} reached budget (maxtry={state.maxtry}): "
                        f"{cov.summary_str()}"
                    )
                )
        self.network.persistence()
        return outcomes

    # ------------------------------------------------------------------
    # Legacy submit/collect kept for backward-compatible callers & tests
    # ------------------------------------------------------------------
    def collect(self, futures: list) -> None:
        """Collect the results from pre-submitted futures (legacy API)."""
        threshold_str = f"{self.config.event.simplified_threshold:.2f}"
        confidence = float(self.config.exploration.maxconfidence)
        dimer_futures: dict[str, list[Any]] = getattr(
            self, "_dimer_futures", {}
        )
        graph_label_seq: set[str] = set()
        while len(futures) > 0:
            future_result, futures = self.executor.wait(futures)  # type: ignore
            if isinstance(future_result, HelperResult):
                msg = future_result.message
                if isinstance(future_result, HelperAdsorptionResult):
                    if future_result.result is not None:
                        event = future_result.result
                        event_label = self.network.found(
                            for_cluster=future_result.for_cluster,
                            for_gas=future_result.for_gas,
                            for_system=future_result.for_system,
                            kind="adsorption",
                            persist=False,
                            event=event,
                        )
                        if str(event) not in event_label:
                            msg += f" Simplify original {event} by "
                            msg += f"threshold {threshold_str}"
                    gas_key = future_result.for_gas
                    cluster_key = future_result.for_cluster
                    graph_label = f"{cluster_key}_{gas_key}"
                    graph_label_seq.add(graph_label)
                elif isinstance(future_result, HelperDimerResult):
                    cluster_key = future_result.for_cluster
                    if future_result.result is not None:
                        event = future_result.result
                        event_label = self.network.found(
                            event=event,
                            for_cluster=cluster_key,
                            for_gas=None,
                            for_system=future_result.for_system,
                            kind="dimer",
                            persist=False,
                        )
                        if str(event) not in event_label:
                            msg += f" Simplify original {event} by threshold "
                            msg += threshold_str
                    elif future_result.is_failed:
                        self.network.found(
                            future_result.message,
                            for_cluster=cluster_key,
                            for_gas=None,
                            for_system=future_result.for_system,
                            kind="dimer",
                            persist=False,
                        )
                    elif future_result.is_skipped:
                        self.network.recorder.cluster.setdefault(
                            cluster_key,
                            OldNewRecorder4Confidence(),
                        ).found_skip()
                    if self.network.exploration_can_be_finished(
                        confidence=confidence,
                        cluster_key=cluster_key,
                    ):
                        pending_for_cluster = dimer_futures.pop(cluster_key, [])
                        to_drop = {
                            id(f)
                            for f in pending_for_cluster
                            if any(f is cur for cur in futures)
                        }
                        if to_drop:
                            for f in pending_for_cluster:
                                if id(f) in to_drop:
                                    self.executor.cancel(f)
                            futures = [
                                f for f in futures if id(f) not in to_drop
                            ]
                            cancel_msg = (
                                f"Finish exploration for {cluster_key} with "
                                f"confidence {confidence:.2f}. "
                                f"Canceled {len(to_drop)} remaining dimer "
                                "tasks."
                            )
                            self.logger.info(self._reformat_message(cancel_msg))
                elif isinstance(future_result, HelperNebResult):
                    if future_result.result is not None:
                        event = future_result.result
                        event_label = self.network.found(
                            event=event,
                            for_cluster=future_result.for_cluster,
                            for_gas=None,
                            for_system=future_result.for_system,
                            kind="bulk",
                            persist=False,
                        )
                        if str(event) not in event_label:
                            msg += " Simplify original "
                            msg += f"{event} by threshold {threshold_str}"
                    else:
                        self.network.found(
                            future_result.message,
                            for_cluster=future_result.for_cluster,
                            for_gas=None,
                            for_system=future_result.for_system,
                            kind="bulk",
                            persist=False,
                        )
                    graph_label = future_result.for_cluster
                    graph_label += f"@{future_result.candidate_key}"
                    self.network.recorder.bulk.add(graph_label)
                else:
                    raise NotImplementedError(
                        f"Unknown type {type(future_result)}"
                    )
                self.logger.info(self._reformat_message(msg))
            else:
                raise NotImplementedError(
                    f"Unknown type {type(future_result)}, "
                    f"and the value is {future_result}."
                )
        for graph_label in graph_label_seq:
            self.network.recorder.adsorption.add(graph_label)
        dimer_futures.clear()
        self.network.persistence()

    def submit(
        self,
        system: System | Atoms | None = None,
    ) -> tuple[bool, float, list]:
        """Submit the system exploration (legacy API)."""
        dct, system_key, energy = self._first_step(system)
        if system_key == "":
            return False, energy, []

        lst_4bulk, lst_4surface, lst_4adsorption = classify_clusters(
            self.config,
            dct,
        )
        msg = f"The system {system_key} will be explored"
        msg += f" with {len(lst_4bulk)}-bulk,{len(lst_4adsorption)}"
        msg += f"-adsorption,{len(lst_4surface)}-surface."
        self.logger.info(self._reformat_message(msg))
        futures = []
        self._dimer_futures: dict[str, list[Any]] = defaultdict(list)
        if len(lst_4bulk) > 0:
            futures.extend(
                self.__second_step_bulk(
                    lst_4bulk,
                    system_key=system_key,
                )
            )
        if len(lst_4adsorption) > 0:
            for cluster in lst_4adsorption:
                for gas in self.gas_lst:
                    futures.extend(
                        self._2step_ads_submit(
                            helper_adsorption_func=helper_adsorption,
                            cluster=cluster,
                            gas=gas,
                            for_system=system_key,
                        )
                    )
        if len(lst_4surface) > 0:
            confidence = float(self.config.exploration.maxconfidence)
            maxtry = int(self.config.exploration.maxtry)
            for cluster in lst_4surface:
                cluster_key = cluster.get_key_for_metadata(False)
                if self.network.exploration_can_be_finished(
                    confidence=confidence,
                    cluster_key=cluster_key,
                ):
                    self.logger.info(
                        self._reformat_message(
                            f"the cluster {cluster_key} has been explored."
                        )
                    )
                    continue
                fn_params = [
                    dict(
                        cluster=cluster,
                        config=self.config,
                        allow_metal_element_in_gas=False,
                        allow_fixed_bonds_change=False,
                        allow_desorption="all",
                        displacement=None,
                        for_system=system_key,
                        deep_copy=True,
                    )
                    for _ in range(maxtry)
                ]
                if fn_params:
                    submitted = list(
                        executor_map(
                            fn=helper_dimer,
                            executor=self.executor,
                            fn_params=fn_params,
                            only_submit=True,
                        )
                    )
                    self._dimer_futures[cluster_key].extend(submitted)
                    futures.extend(submitted)
        return True, energy, futures

    def __second_step_bulk(
        self,
        lst: list[Cluster],
        system_key: str = "",
    ) -> list:
        """Submit the NEB tasks of the bulk exploration."""
        futures: list = []
        for cluster in lst:
            cluster_key = cluster.get_key_for_metadata(False)
            candidates = self._2step_bulk_candidates(cluster)
            if len(candidates) == 0:
                msg = f"The bulk exploration for {cluster_key} is finished."
                self.logger.info(self._reformat_message(msg))
                continue
            futures.extend(
                executor_map(
                    fn=helper_neb,
                    executor=self.executor,
                    fn_params=[
                        dict(
                            cluster=cluster,
                            config=self.config,
                            intermediate_atoms=intermediate_atoms,
                            final_atoms=final_atoms,
                            candidate_key=key,
                            for_system=system_key,
                            allow_fixed_bonds_change=False,
                            deep_copy=True,
                        )
                        for key, intermediate_atoms, final_atoms in candidates
                    ],
                    only_submit=True,
                )
            )
            msg = f"Submit {len(candidates)} NEB tasks for "
            msg += f"the bulk cluster {cluster_key}."
            self.logger.info(self._reformat_message(msg))
        return futures
