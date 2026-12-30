"""Local and multiprocessing sliding-window exploration runner."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
import contextlib
import dataclasses as dc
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
from rxnetgen.network._stopping import StoppingRule, build_stopping_rule
from rxnetgen.runner.common._base import (
    RunnerABC,
    system_is_ready_for_exploration,
)
from rxnetgen.runner.common._engine import (
    BackendAdapterProtocol,
    LocalBackendAdapter,
    WorkerPoolAdapter,
    build_late_dimer_audit,
    classify_cluster_flags as _classify_single_cluster,
    classify_clusters,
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
    compute_adsorption,
    compute_dimer,
    compute_neb,
    compute_optimization,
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

__all__ = [
    "ExplorationBase",
    "_classify_single_cluster",
    "classify_clusters",
]

_ClusterLabel = tuple[bool, int, str]
_ClusterMetaList = list[tuple[str, _ClusterLabel]]


@dc.dataclass
class _LocalExplorationContext:
    """Mutable driver state for one :meth:`ExplorationBase.explore_systems`."""

    window: int
    taw_ev: float | None
    taw_buf_ev: float
    need_opt_vib: bool
    stopping_rule: StoppingRule
    scheduler: GlobalExplorationScheduler
    worker_cfg: Config | None
    outcomes: dict[str, tuple[bool, float]] = dc.field(default_factory=dict)
    pending_opt_meta: dict[str, _ClusterMetaList] = dc.field(
        default_factory=lambda: defaultdict(list)
    )
    opt_clusters_to_submit: dict[str, Cluster | System] = dc.field(
        default_factory=dict
    )
    cached_clusters: dict[str, tuple[Cluster | System, _ClusterMetaList]] = (
        dc.field(default_factory=dict)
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
    known_events: dict[str, KnownEventFingerprint] = dc.field(
        default_factory=dict
    )
    known_events_snap: dict[str, KnownEventFingerprint] = dc.field(
        default_factory=dict
    )
    known_sps: dict[str, tuple[list[str], np.ndarray, np.ndarray | None]] = (
        dc.field(default_factory=dict)
    )
    soft_modes_map: dict[str, np.ndarray] = dc.field(default_factory=dict)
    gas_cache: dict[str, Gas] = dc.field(default_factory=dict)
    gas_cache_snap: dict[str, Gas] = dc.field(default_factory=dict)
    known_events_ver: int = 0
    gas_cache_ver: int = 0
    _scattered_ke_ver: int = -1
    _scattered_ke_handle: Any = None
    _scattered_gc_ver: int = -1
    _scattered_gc_handle: Any = None
    _scattered_clusters: dict[str, Any] = dc.field(default_factory=dict)
    _scattered_gases: dict[str, Any] = dc.field(default_factory=dict)
    _pool_handles: list[Any] = dc.field(default_factory=list)
    _sp_keepalive: list[Any] = dc.field(default_factory=list)
    new_since_persist: int = 0
    last_persist: float = 0.0
    persist_interval: float = 30.0
    persist_every: int = 16
    defer_parallel_vib: bool = False


class ExplorationBase(RunnerABC):
    """Local/multiprocessing exploration runner with sliding window."""

    def _is_serial_backend(self) -> bool:
        resolved = getattr(self, "_resolved_parallel", None)
        if resolved is not None:
            return str(resolved).lower() == "serial"
        return str(self.config.parallel).lower() == "serial"

    def _window_size(self) -> int:
        if self._is_serial_backend():
            return 1
        pool = getattr(self, "worker_pool", None)
        if pool is not None:
            return max(1, int(pool.size))
        exec_nw = getattr(self.executor, "nworkers", None)
        if isinstance(exec_nw, int) and exec_nw > 0:
            return exec_nw
        p = int(self.config.parallel_workers)
        if p <= 0:
            p = os.cpu_count() or 1
        return max(1, p)

    def run_parallel_vib_on_pool(
        self,
        atoms: Atoms,
        *,
        indices: np.ndarray | list[int] | None = None,
        delta: float = 0.01,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute FD vibrations in parallel across ``worker_pool``.

        Splits the ``6 * N_free`` displaced force evaluations into chunks across
        idle workers in ``self.worker_pool`` for low-latency single-state
        ``otfkmc`` vibrational analysis; falls back to serial ``call_vib`` if
        no pool is active.
        """
        from ase.units import invcm
        from ase.vibrations.data import VibrationsData
        from rxnetgen.utils import asetools

        pool = getattr(self, "worker_pool", None)
        if pool is None or int(pool.size) <= 1:
            from rxnetgen.runner.common._calc_cache import get_calculator

            return asetools.call_vib(
                atoms.copy(),
                get_calculator(self.config),
                delta=float(delta),
                indices=indices,
            )

        if indices is None:
            fixed: set[int] = set()
            for con in atoms.constraints or ():
                if hasattr(con, "get_indices"):
                    fixed.update(int(i) for i in con.get_indices())
            idx_arr = np.array(
                [i for i in range(len(atoms)) if i not in fixed], dtype=int
            )
        else:
            idx_arr = np.asarray(indices, dtype=int).ravel()
        if idx_arr.size == 0:
            return np.empty(0, dtype=float), np.empty(
                (0, len(atoms), 3), dtype=float
            )

        disp_specs: list[tuple[int, int, float]] = [
            (int(i), int(ax), float(sgn * delta))
            for i in idx_arr.tolist()
            for ax in range(3)
            for sgn in (-1.0, 1.0)
        ]
        n_chunks = min(len(disp_specs), max(1, int(pool.size)))
        chunks = [
            disp_specs[k::n_chunks]
            for k in range(n_chunks)
            if disp_specs[k::n_chunks]
        ]
        base_clean = atoms.copy()
        base_clean.calc = None
        forces_map: dict[tuple[int, int, int], np.ndarray] = {}
        next_c = 0
        while next_c < len(chunks) or pool.inflight_count > 0:
            while next_c < len(chunks) and pool.has_idle:
                pool.submit(
                    "run_vib_chunk",
                    base_clean,
                    chunks[next_c],
                    meta=next_c,
                )
                next_c += 1
            if pool.inflight_count == 0:
                break
            for chunk_out, _, exc in pool.wait_batch(
                max_returns=max(1, pool.inflight_count), timeout=None
            ):
                if exc is not None:
                    raise RuntimeError(
                        f"Parallel vib worker failed: {exc}"
                    ) from exc
                for a_i, ax, d_val, f_arr in chunk_out:
                    sgn_i = 1 if float(d_val) > 0.0 else -1
                    forces_map[(int(a_i), int(ax), sgn_i)] = f_arr

        n_idx = int(idx_arr.size)
        hess = np.zeros((3 * n_idx, 3 * n_idx), dtype=float)
        for k_row, a_i in enumerate(idx_arr.tolist()):
            for ax in range(3):
                f_plus = forces_map[(a_i, ax, 1)][idx_arr].reshape(-1)
                f_minus = forces_map[(a_i, ax, -1)][idx_arr].reshape(-1)
                hess[3 * k_row + ax] = -(f_plus - f_minus) / (
                    2.0 * float(delta)
                )
        hess = 0.5 * (hess + hess.T)
        vd = VibrationsData.from_2d(base_clean, hess, indices=idx_arr.tolist())
        eng, modes = vd.get_energies_and_modes(all_atoms=True)
        freq = np.asarray(eng / invcm, dtype=complex)
        freq = np.real(freq) - np.imag(freq)
        return freq, modes

    def explore(
        self,
        system: System | Atoms | None = None,
        *,
        active_mask: np.ndarray | None = None,
    ) -> tuple[bool, float]:
        """Explore one system with sliding-window & prefix-ordered stopping."""
        masks = {"_single": active_mask} if active_mask is not None else None
        res = self.explore_systems({"_single": system}, active_masks=masks)
        return res.get("_single", (False, float("nan")))

    def _collect_system_mode_targets(
        self,
        ctx: _LocalExplorationContext,
        systems: dict[str, System | Atoms | None],
    ) -> None:
        """Populate ``ctx`` targets when ``search_mode == 'system'``."""
        for req_key, sys_obj in systems.items():
            sys_parsed = (
                sys_obj
                if isinstance(sys_obj, System)
                else self.get_system_for(sys_obj)
            )
            sk = sys_parsed.get_key_for_metadata(False)
            label: _ClusterLabel = (True, 1, sk)
            if sk in ctx.cached_clusters:
                ctx.cached_clusters[sk][1].append((sk, label))
                opt_e = ctx.cached_clusters[sk][0].energy
                ctx.outcomes[req_key] = (
                    True,
                    float("nan") if opt_e is None else float(opt_e),
                )
                continue
            if sk in ctx.opt_clusters_to_submit:
                ctx.pending_opt_meta[sk].append((sk, label))
                ctx.sys_req_keys[sk].append(req_key)
                continue
            existing = self.network.object_has_been_optimized(sys_parsed)
            if isinstance(existing, System) and system_is_ready_for_exploration(
                self.config, existing
            ):
                self.logger.info(
                    self._reformat_message(
                        f"Read '{sk}' from the DB for {existing}."
                    )
                )
                ctx.cached_clusters[sk] = (existing, [(sk, label)])
                ctx.outcomes[req_key] = (
                    True,
                    float("nan")
                    if existing.energy is None
                    else float(existing.energy),
                )
            else:
                start_sys = (
                    existing if isinstance(existing, System) else sys_parsed
                )
                ctx.opt_clusters_to_submit[sk] = start_sys
                ctx.pending_opt_meta[sk].append((sk, label))
                ctx.sys_req_keys[sk].append(req_key)

    def _analyze_systems_for_clusters(
        self,
        systems: dict[str, System | Atoms | None],
        active_masks: Mapping[str, np.ndarray | None] | None,
    ) -> dict[str, tuple[dict[_ClusterLabel, Cluster], str, float]]:
        """Run ``analysis_batch`` or per-system ``analysis`` with masks."""
        is_base_analysis = (
            getattr(type(self), "analysis", None) is RunnerABC.analysis
        )
        if len(systems) > 1 and not active_masks and is_base_analysis:
            return self.analysis_batch(systems)
        analysis_map: dict[
            str, tuple[dict[_ClusterLabel, Cluster], str, float]
        ] = {}
        for req_key, sys_obj in systems.items():
            req_mask = active_masks.get(req_key) if active_masks else None
            if req_mask is not None and is_base_analysis:
                analysis_map[req_key] = self.analysis(
                    system=sys_obj, active_mask=req_mask
                )
            else:
                analysis_map[req_key] = self.analysis(system=sys_obj)
        return analysis_map

    def _collect_cluster_mode_targets(
        self,
        ctx: _LocalExplorationContext,
        systems: dict[str, System | Atoms | None],
        active_masks: Mapping[str, np.ndarray | None] | None,
    ) -> None:
        """Populate ``ctx`` targets when ``search_mode == 'cluster'``."""
        analysis_map = self._analyze_systems_for_clusters(systems, active_masks)
        for req_key in systems:
            dct, system_key, energy = analysis_map[req_key]
            if system_key == "":
                ctx.outcomes[req_key] = (False, energy)
                continue
            ctx.outcomes[req_key] = (True, energy)
            for label, cluster in dct.items():
                ck = cluster.get_key_for_metadata(False)
                collect_cluster_core_overrides(
                    self.config,
                    ck,
                    label,
                    cluster,
                    ctx.extra_ads_cores,
                    ctx.extra_bulk_cores,
                )
                if ck in ctx.cached_clusters:
                    ctx.cached_clusters[ck][1].append((system_key, label))
                    continue
                if ck in ctx.opt_clusters_to_submit:
                    ctx.pending_opt_meta[ck].append((system_key, label))
                    continue
                existing = self.network.object_has_been_optimized(cluster)
                if isinstance(existing, Cluster):
                    self.logger.info(
                        self._reformat_message(
                            f"Read '{ck}' from the DB for {existing}."
                        )
                    )
                    ctx.cached_clusters[ck] = (existing, [(system_key, label)])
                else:
                    ctx.opt_clusters_to_submit[ck] = cluster
                    ctx.pending_opt_meta[ck].append((system_key, label))

    def _populate_local_caches(self, ctx: _LocalExplorationContext) -> None:
        """Initialize Known-SP, soft-mode, fingerprint, and gas snapshots."""
        ctx.known_events = self.network.get_known_event_fingerprints()
        active_cks = set(ctx.cached_clusters.keys()) | set(
            ctx.opt_clusters_to_submit.keys()
        )
        for ck_init in active_cks:
            sp_entry = self.network.scheduler.get_known_sps(ck_init)
            if sp_entry is not None:
                ctx.known_sps[ck_init] = sp_entry
            sm_entry = self.network.scheduler.soft_modes.get(ck_init)
            if sm_entry is not None:
                ctx.soft_modes_map[ck_init] = sm_entry.copy()

        ctx.gas_cache = {g.get_key_for_metadata(False): g for g in self.gas_lst}
        for gk in list(self.network.db_gas):
            if gk not in ctx.gas_cache:
                loaded_g = self.network.read_sysgraph(gk, "gas")
                if not isinstance(loaded_g, Gas):
                    raise TypeError(f"Expected Gas for {gk}")
                ctx.gas_cache[gk] = loaded_g

        ctx.known_events_snap = (
            dict(ctx.known_events) if ctx.window > 1 else ctx.known_events
        )
        ctx.gas_cache_snap = (
            dict(ctx.gas_cache) if ctx.window > 1 else ctx.gas_cache
        )

    def _cluster_stopping_rule(
        self,
        ctx: _LocalExplorationContext,
        min_dir_id: int,
    ) -> StoppingRule:
        """Return per-cluster stopping rule honoring ``min_dir_id`` floor."""
        if min_dir_id <= 0 or not bool(
            getattr(self.config.exploration, "min_l0_l1_complete", False)
        ):
            return ctx.stopping_rule
        return build_stopping_rule(
            self.config.exploration,
            temperature=float(self.config.event.temperature),
            min_dir_id=int(min_dir_id),
        )

    def _compute_cluster_min_dir_id(
        self,
        ctx: _LocalExplorationContext,
        ck: str,
        cluster: Cluster | System,
    ) -> int:
        """Compute L0+L1 completion floor ``min_dir_id`` (incl. L3 spacing)."""
        if not bool(
            getattr(self.config.exploration, "min_l0_l1_complete", False)
        ):
            return 0
        if (
            str(getattr(self.config.exploration, "seed_strategy", "")).lower()
            != "local_bank"
        ):
            return 0
        from rxnetgen.network._seed_bank import compute_l0_l1_min_dir_id

        return compute_l0_l1_min_dir_id(
            cluster,
            soft_modes=ctx.soft_modes_map.get(ck),
            gauss_ratio=float(
                getattr(self.config.exploration, "local_bank_gauss_ratio", 0.25)
            ),
        )

    def _enqueue_local_cluster(
        self,
        ctx: _LocalExplorationContext,
        cluster: Cluster | System,
        meta_list: _ClusterMetaList,
    ) -> None:
        """Enqueue bulk, adsorption, and surface dimer tasks for ``cluster``."""
        ck = cluster.get_key_for_metadata(False)
        for_sys, need_bulk, need_surface, need_ads = (
            resolve_exploration_targets(
                self.config, cluster, meta_list, bool(self.gas_lst)
            )
        )
        if need_bulk:
            n_b = ctx.scheduler.enqueue_bulk(
                cluster,
                explored_bulk=self.network.recorder.bulk,
                for_system=for_sys,
                core_overrides=ctx.extra_bulk_cores.get(ck) or None,
            )
            if n_b == 0:
                self.logger.info(
                    self._reformat_message(
                        f"The bulk exploration for {ck} is finished."
                    )
                )
        if need_ads:
            for gas in self.gas_lst:
                n_a = ctx.scheduler.enqueue_adsorption(
                    cluster,
                    gas,
                    finished_adsorptions=self.network.recorder.adsorption,
                    for_system=for_sys,
                    core_overrides=ctx.extra_ads_cores.get(ck) or None,
                )
                if n_a == 0:
                    gk = gas.get_key_for_metadata(False)
                    self.logger.info(
                        self._reformat_message(
                            f"The adsorption for {ck} with {gk} "
                            "has been explored."
                        )
                    )
        if not need_surface:
            return
        if ck not in ctx.known_sps:
            sp_e = self.network.scheduler.get_known_sps(ck)
            if sp_e is not None:
                ctx.known_sps[ck] = sp_e
        if ck not in ctx.soft_modes_map:
            sm_e = self.network.scheduler.soft_modes.get(ck)
            if sm_e is not None:
                ctx.soft_modes_map[ck] = sm_e.copy()
        min_dir_id = self._compute_cluster_min_dir_id(ctx, ck, cluster)
        eff_stop_rule = self._cluster_stopping_rule(ctx, min_dir_id)
        if self.network.exploration_can_be_finished(
            confidence=float(self.config.exploration.maxconfidence),
            cluster_key=ck,
            stopping_rule=eff_stop_rule,
        ):
            self.logger.info(
                self._reformat_message(f"the cluster {ck} has been explored.")
            )
            return

        rec = self.network.recorder.cluster.get(ck)
        ctx.scheduler.register_surface_cluster(
            cluster,
            for_system=for_sys,
            start_dir_id=rec.next_dir_id if rec else 0,
            ip_sps_disabled=rec.ip_sps_disabled if rec else False,
            pre_ts_vib_disabled=rec.pre_ts_vib_disabled if rec else False,
            min_ea_ev=rec.min_ea if rec else None,
            min_dir_id=min_dir_id,
        )
        reg_st = ctx.scheduler.dimer_states.get(ck)
        if reg_st is not None:
            reg_st.seed_initial_batch_context(known_sps=ctx.known_sps.get(ck))

    def _pool_scatter_if_distributed(
        self, ctx: _LocalExplorationContext, val: Any
    ) -> Any:
        """Broadcast ``val`` once across distributed worker pools."""
        pool = self.worker_pool
        if not getattr(pool.capabilities, "is_distributed", False):
            return val
        scatter_fn = getattr(pool, "scatter", None)
        if not callable(scatter_fn):
            return val
        handle = scatter_fn(val, broadcast=True)
        ctx._pool_handles.append(handle)
        return handle

    def _pool_known_events_payload(
        self, ctx: _LocalExplorationContext
    ) -> tuple[Any, str]:
        """Return ``(payload, cache_key)`` for current ``known_events``."""
        key = f"ke:{ctx.known_events_ver}"
        if ctx._scattered_ke_ver != ctx.known_events_ver:
            snap = dict(ctx.known_events)
            # Only broadcast eagerly when the fingerprint table is large
            # enough to amortize a distributed scatter round-trip; smaller
            # snapshots rely on per-slot WorkerCacheMixin CACHE_SENTINEL.
            ctx._scattered_ke_handle = (
                self._pool_scatter_if_distributed(ctx, snap)
                if len(snap) >= 64
                else snap
            )
            ctx._scattered_ke_ver = ctx.known_events_ver
        return ctx._scattered_ke_handle, key

    def _pool_gas_cache_payload(
        self, ctx: _LocalExplorationContext
    ) -> tuple[Any, str]:
        """Return ``(payload, cache_key)`` for current ``gas_cache``."""
        key = f"gc:{ctx.gas_cache_ver}"
        if ctx._scattered_gc_ver != ctx.gas_cache_ver:
            snap = dict(ctx.gas_cache)
            ctx._scattered_gc_handle = (
                self._pool_scatter_if_distributed(ctx, snap)
                if len(snap) >= 32
                else snap
            )
            ctx._scattered_gc_ver = ctx.gas_cache_ver
        return ctx._scattered_gc_handle, key

    def _pool_cluster_payload(
        self,
        ctx: _LocalExplorationContext,
        ck: str,
        cluster: Cluster | System,
    ) -> tuple[Any, str]:
        """Return ``(payload, cache_key)`` for ``cluster``."""
        payload = ctx._scattered_clusters.get(ck)
        if payload is None:
            payload = self._pool_scatter_if_distributed(ctx, cluster)
            ctx._scattered_clusters[ck] = payload
        return payload, f"cl:{ck}"

    def _pool_gas_payload(
        self, ctx: _LocalExplorationContext, gk: str, gas: Gas
    ) -> tuple[Any, str]:
        """Return ``(payload, cache_key)`` for ``gas``."""
        payload = ctx._scattered_gases.get(gk)
        if payload is None:
            payload = self._pool_scatter_if_distributed(ctx, gas)
            ctx._scattered_gases[gk] = payload
        return payload, f"g:{gk}"

    def _release_pool_handles(self, ctx: _LocalExplorationContext) -> None:
        """Release broadcast handles after all step tasks have drained."""
        for handle in ctx._pool_handles:
            rel = getattr(handle, "release", None)
            if callable(rel):
                with contextlib.suppress(Exception):
                    rel()
        ctx._pool_handles.clear()
        ctx._scattered_clusters.clear()
        ctx._scattered_gases.clear()
        ctx._scattered_ke_handle = None
        ctx._scattered_gc_handle = None
        ctx._scattered_ke_ver = -1
        ctx._scattered_gc_ver = -1

    def _dispatch_pool_item(
        self, ctx: _LocalExplorationContext, item: WorkItem
    ) -> None:
        """Dispatch one ``WorkItem`` onto ``self.worker_pool`` with caching."""
        pool = self.worker_pool
        if isinstance(item, OptWorkItem):
            pool.submit(
                "run_optimization",
                item.cluster,
                item.cluster_key,
                meta=item,
                allow_hash_change=item.allow_hash_change,
                allow_not_connected=False,
                run_vibration=(ctx.need_opt_vib and not ctx.defer_parallel_vib),
                deep_copy=True,
            )
            return
        if isinstance(item, BulkWorkItem):
            cl_arg, cl_key = self._pool_cluster_payload(
                ctx, item.cluster_key, item.cluster
            )
            pool.submit(
                "run_neb",
                cl_arg,
                item.cluster_key,
                item.intermediate_atoms,
                item.final_atoms,
                meta=item,
                cache_keys={0: cl_key},
                atom_index=item.atom_index,
                inter_pos=item.inter_pos,
                final_pos=item.final_pos,
                candidate_key=item.candidate_key,
                for_system=item.for_system,
                allow_fixed_bonds_change=False,
                deep_copy=True,
            )
            return
        if isinstance(item, AdsWorkItem):
            gas_arg, gas_key = self._pool_gas_payload(
                ctx, item.gas_key, item.gas
            )
            cl_arg, cl_key = self._pool_cluster_payload(
                ctx, item.cluster_key, item.cluster
            )
            ke_arg, ke_key = self._pool_known_events_payload(ctx)
            pool.submit(
                "run_adsorption",
                gas_arg,
                cl_arg,
                item.cluster_key,
                item.gas_key,
                meta=item,
                cache_keys={0: gas_key, 1: cl_key, "known_events": ke_key},
                initial_atoms=item.initial_atoms,
                adsorbate_atoms=item.adsorbate_atoms,
                for_system=item.for_system,
                known_events=ke_arg,
                deep_copy=True,
                irun=item.irun,
            )
            return
        if not isinstance(item, DimerWorkItem):
            raise TypeError(f"Unsupported WorkItem type: {type(item)}")
        cl_arg, cl_key = self._pool_cluster_payload(
            ctx, item.cluster_key, item.cluster
        )
        ke_arg, ke_key = self._pool_known_events_payload(ctx)
        gc_arg, gc_key = self._pool_gas_cache_payload(ctx)
        st_dim = ctx.scheduler.dimer_states.get(item.cluster_key)
        sp_for_item = (
            st_dim.known_sps_for_batch(item.spec.batch_id)
            if st_dim is not None and st_dim.uses_frozen_sps
            else ctx.known_sps.get(item.cluster_key)
        )
        sm_for_item = ctx.soft_modes_map.get(item.cluster_key)
        cache_keys: dict[int | str, Any] = {
            0: cl_key,
            "known_events": ke_key,
            "gas_cache": gc_key,
        }
        if sp_for_item is not None:
            ctx._sp_keepalive.append(sp_for_item)
            cache_keys["known_sps"] = f"sp:{item.cluster_key}:{id(sp_for_item)}"
        if sm_for_item is not None:
            cache_keys["soft_modes"] = (
                f"sm:{item.cluster_key}:{id(sm_for_item)}"
            )
        pool.submit(
            "run_dimer",
            cl_arg,
            item.cluster_key,
            meta=item,
            cache_keys=cache_keys,
            allow_metal_element_in_gas=False,
            allow_fixed_bonds_change=False,
            allow_desorption="all",
            for_system=item.spec.for_system,
            gas_cache=gc_arg,
            known_events=ke_arg,
            known_sps=sp_for_item,
            soft_modes=sm_for_item,
            attempt_spec=item.spec,
            deep_copy=True,
        )

    def _submit_local_item(
        self, ctx: _LocalExplorationContext, item: WorkItem
    ) -> Any:
        """Submit one ``WorkItem`` onto ``self.executor``."""
        if isinstance(item, OptWorkItem):
            return self.executor.submit(
                compute_optimization,
                config=ctx.worker_cfg,
                graph=item.cluster,
                graph_label=item.cluster_key,
                allow_hash_change=item.allow_hash_change,
                allow_not_connected=False,
                run_vibration=ctx.need_opt_vib,
                deep_copy=True,
            )
        if isinstance(item, BulkWorkItem):
            return self.executor.submit(
                compute_neb,
                config=ctx.worker_cfg,
                cluster=item.cluster,
                cluster_key=item.cluster_key,
                intermediate_atoms=item.intermediate_atoms,
                final_atoms=item.final_atoms,
                atom_index=item.atom_index,
                inter_pos=item.inter_pos,
                final_pos=item.final_pos,
                candidate_key=item.candidate_key,
                for_system=item.for_system,
                allow_fixed_bonds_change=False,
                simplify_in_worker=True,
                deep_copy=False,
            )
        if isinstance(item, AdsWorkItem):
            return self.executor.submit(
                compute_adsorption,
                gas=item.gas,
                config=ctx.worker_cfg,
                graph=item.cluster,
                cluster_key=item.cluster_key,
                gas_key=item.gas_key,
                initial_atoms=item.initial_atoms,
                adsorbate_atoms=item.adsorbate_atoms,
                for_system=item.for_system,
                known_events=ctx.known_events_snap,
                simplify_in_worker=True,
                deep_copy=False,
                irun=item.irun,
            )
        if not isinstance(item, DimerWorkItem):
            raise TypeError(f"Unsupported WorkItem type: {type(item)}")
        st_dim = ctx.scheduler.dimer_states.get(item.cluster_key)
        sp_for_item = (
            st_dim.known_sps_for_batch(item.spec.batch_id)
            if st_dim is not None and st_dim.uses_frozen_sps
            else ctx.known_sps.get(item.cluster_key)
        )
        return self.executor.submit(
            compute_dimer,
            config=ctx.worker_cfg,
            cluster=item.cluster,
            cluster_key=item.cluster_key,
            allow_metal_element_in_gas=False,
            allow_fixed_bonds_change=False,
            allow_desorption="all",
            for_system=item.spec.for_system,
            gas_cache=ctx.gas_cache_snap,
            known_events=ctx.known_events_snap,
            known_sps=sp_for_item,
            soft_modes=ctx.soft_modes_map.get(item.cluster_key),
            attempt_spec=item.spec,
            simplify_in_worker=True,
            deep_copy=False,
        )

    def _record_local_dimer_found(
        self,
        ctx: _LocalExplorationContext,
        ck: str,
        item: HelperDimerResult,
    ) -> tuple[str, str]:
        """Commit one prefix-ready dimer outcome to ``self.network``."""
        if item.is_high_barrier:
            audit = build_audit_record_for_dimer(item, outcome="high_barrier")
            label = self.network.found(
                None,
                for_gas=None,
                for_cluster=ck,
                for_system=item.for_system,
                kind="dimer",
                persist=False,
                is_high_barrier=True,
                ea_ev=item.ea_ev,
                taw_ev=ctx.taw_ev,
                buffer_ev=ctx.taw_buf_ev,
                audit=audit,
            )
            return label, ""

        if item.is_early_old and item.matched_event_hash is not None:
            ev_hash = item.matched_event_hash
            audit = build_audit_record_for_dimer(
                item, outcome="old_early", event_hash=ev_hash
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
                taw_ev=ctx.taw_ev,
                buffer_ev=ctx.taw_buf_ev,
                audit=audit,
            )
            return label, ev_hash

        if item.is_pre_vib_old and item.matched_event_hash is not None:
            ev_hash = item.matched_event_hash
            outcome: AttemptOutcome = (
                "old_pre_ts_vib" if item.is_pre_ts_vib_old else "old_pre_vib"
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
                taw_ev=ctx.taw_ev,
                buffer_ev=ctx.taw_buf_ev,
                audit=audit,
            )
            return label, ev_hash

        if item.result is not None:
            return self._record_local_dimer_event_obj(ctx, ck, item)

        audit = build_audit_record_for_dimer(item, outcome="fail")
        label = self.network.found(
            item.message,
            for_gas=None,
            for_cluster=ck,
            for_system=item.for_system,
            kind="dimer",
            persist=False,
            audit=audit,
        )
        return label, ""

    def _record_local_dimer_event_obj(
        self,
        ctx: _LocalExplorationContext,
        ck: str,
        item: HelperDimerResult,
    ) -> tuple[str, str]:
        """Commit a concrete dimer ``Reaction``/``Desorption`` object."""
        if item.result is None:
            raise ValueError("Expected concrete event on HelperDimerResult.")
        ev_hash = item.result.hash
        rec_c = self.network.recorder.cluster.get(ck)
        is_cluster_new = rec_c is None or rec_c.hits.get(ev_hash, 0) == 0
        outcome: AttemptOutcome = "new" if is_cluster_new else "old"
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
            taw_ev=ctx.taw_ev,
            buffer_ev=ctx.taw_buf_ev,
            ts_disp_flat=item.ts_disp_flat,
            ts_mode_flat=item.ts_mode_flat,
            audit=audit,
        )
        if item.result.G is not None:
            gk = item.result.G.get_key_for_metadata(False)
            if gk not in ctx.gas_cache:
                ctx.gas_cache[gk] = item.result.G
                ctx.gas_cache_ver += 1
                if ctx.window > 1:
                    ctx.gas_cache_snap = dict(ctx.gas_cache)
        stored_hash = audit.event_hash or ev_hash
        if label.startswith("new"):
            ctx.new_since_persist += 1
        if stored_hash not in ctx.known_events:
            fp = self.network.get_event_fingerprint(stored_hash)
            if fp is not None:
                ctx.known_events[stored_hash] = fp
                ctx.known_events_ver += 1
                if ctx.window > 1:
                    ctx.known_events_snap = dict(ctx.known_events)
        return label, stored_hash

    def _audit_local_dimer_predictions(
        self,
        ck: str,
        state: ClusterPrefixState,
        item: HelperDimerResult,
        ev_hash: str,
        label: str = "",
    ) -> None:
        """Evaluate IP-SPS and pre-TS-vib audit strides on ``item``."""
        if not item.audit_no_ip_sps:
            return
        # TAW-pruned attempts stop before product quench and carry no event
        # hash; skip IP-SPS false-positive attribution for them.
        if item.is_high_barrier or label == "high_barrier":
            return
        if item.audit_candidate_hash:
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
        if item.pre_ts_vib_audit_candidate_hash:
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

    def _advance_and_check_local_dimer_stop(
        self,
        ctx: _LocalExplorationContext,
        ck: str,
        state: ClusterPrefixState,
        item: HelperDimerResult,
        label: str,
        late_items: list[HelperDimerResult],
    ) -> None:
        """Update batch counters, Epoch-lagged SP snapshot, and stop check."""
        if item.dir_id is not None:
            self.network.advance_cluster_dir_id(
                ck, item.dir_id + 1, persist=False
            )
        batch_done, new_in_batch = state.note_committed(
            is_cluster_new=label.startswith("new")
        )
        halved = False
        closed_bid: int | None = None
        if batch_done:
            self.network.record_cluster_batch_summary(
                ck, new_in_batch, persist=False
            )
            state.min_ea_ev = self.network.get_cluster_min_ea(ck)
            sp_snap = self.network.scheduler.get_known_sps(ck)
            if sp_snap is not None:
                ctx.known_sps[ck] = sp_snap
            closed_bid = (
                item.dir_id // state.batch_size
                if item.dir_id is not None
                else max(0, state.next_commit_dir_id - 1) // state.batch_size
            )
            halved = state.maybe_halve_thetacutoff(
                new_in_batch=new_in_batch, closed_batch_id=closed_bid
            )
            state.record_batch_closed(
                closed_bid, known_sps=ctx.known_sps.get(ck)
            )
            if halved:
                self.logger.info(
                    self._reformat_message(
                        f"Halved IP-SPS thetacutoff for {ck} to "
                        f"{state.effective_thetacutoff:.2f} deg."
                    )
                )

        waiting_halved = state.is_awaiting_halved_batch(closed_bid)
        should_eval_stop = (
            ctx.stopping_rule.name != "batch_plateau" or batch_done
        )
        eff_stop_rule = self._cluster_stopping_rule(ctx, state.min_dir_id)
        if (
            not halved
            and not waiting_halved
            and should_eval_stop
            and self.network.exploration_can_be_finished(
                confidence=float(self.config.exploration.maxconfidence),
                cluster_key=ck,
                stopping_rule=eff_stop_rule,
            )
        ):
            late_items.extend(state.mark_stopped(item.dir_id))
            cov = self.network.coverage_stats(ck, taw_ev=ctx.taw_ev)
            self.logger.info(
                self._reformat_message(
                    f"Finish exploration for {ck} "
                    f"(rule={eff_stop_rule.name}, "
                    f"stop_dir_id={state.stop_dir_id}): {cov.summary_str()}"
                )
            )

    def _handle_local_dimer_commit(
        self, ctx: _LocalExplorationContext, res: HelperDimerResult
    ) -> None:
        """Settle ``res`` in prefix order and audit Strategy-1 late items."""
        ck = res.for_cluster
        state = ctx.scheduler.dimer_states.get(ck)
        if state is None:
            return
        ready, late_items = state.receive_result(res)
        for item in ready:
            if state.stopped:
                late_items.append(item)
                continue
            label, ev_hash = self._record_local_dimer_found(ctx, ck, item)
            self._audit_local_dimer_predictions(
                ck, state, item, ev_hash, label=label
            )
            self._advance_and_check_local_dimer_stop(
                ctx, ck, state, item, label, late_items
            )
        for late_res in late_items:
            self.network.record_audit(build_late_dimer_audit(late_res))

    def _complete_parallel_opt_vibration(
        self,
        graph: Cluster | System,
        ck: str,
    ) -> tuple[Cluster | System | None, np.ndarray | None]:
        """Finish minima FD vibration in parallel on ``self.worker_pool``."""
        from rxnetgen.runner.common._opt_vib import (
            _resolve_vib_fqmin,
            compute_vib_indices,
            extract_soft_modes,
        )
        from rxnetgen.runner.common._substrate import (
            is_fully_fixed_clean_substrate,
            resolve_substrate_policy,
        )

        work_atoms = graph.to_ase(exclude_bond_attributes=True).copy()
        fqmin = _resolve_vib_fqmin(
            self.config, check_ts=False, check_minima=True
        )
        e_val = 0.0 if graph.energy is None else float(graph.energy)
        f_val = 0.0 if graph.fmax is None else float(graph.fmax)
        if is_fully_fixed_clean_substrate(
            work_atoms, policy=resolve_substrate_policy(self.config)
        ):
            checked = graph.update_energetics(
                energy=e_val,
                fmax=0.0,
                frequencies=np.empty(0, dtype=float),
                deep=True,
            )
            return checked, None
        vib_indices = compute_vib_indices(
            graph,
            vib_mode=str(getattr(self.config.event, "vib_mode", "all")),
            vib_radius=float(getattr(self.config.event, "vib_radius", -1.0)),
        )
        try:
            freq, modes = self.run_parallel_vib_on_pool(
                work_atoms, indices=vib_indices
            )
        except Exception as exc:
            self.logger.warning(
                self._reformat_message(
                    f"Parallel vibration failed for {ck}: {exc}"
                )
            )
            return None, None
        checked = graph.update_energetics(
            energy=e_val,
            fmax=f_val,
            frequencies=freq,
            deep=True,
        )
        if not checked.check_minima(
            fmax=float(self.config.event.max_force), fqmin=fqmin
        ):
            self.logger.warning(
                self._reformat_message(
                    f"Minima check failed after parallel vibration for {ck}."
                )
            )
            return None, None
        max_sm = int(
            getattr(self.config.exploration, "local_bank_soft_modes", 8)
        )
        soft_modes = extract_soft_modes(
            checked,
            freq,
            modes,
            max_modes=max_sm,
            fqmin=float(self.config.event.min_frequency),
        )
        return checked, soft_modes

    def _handle_local_opt_result(
        self,
        ctx: _LocalExplorationContext,
        res: HelperOptimizationResult,
    ) -> None:
        """Persist a completed cluster/system relaxation and pipeline tasks."""
        ck = res.graph_label
        meta_list = ctx.pending_opt_meta.pop(ck, [])
        req_keys_for_sys = ctx.sys_req_keys.pop(ck, [])
        opt_obj = res.result
        soft_modes = res.soft_modes
        if (
            ctx.defer_parallel_vib
            and isinstance(opt_obj, Cluster | System)
            and opt_obj.frequencies is None
        ):
            opt_obj, soft_modes = self._complete_parallel_opt_vibration(
                opt_obj, ck
            )
        if isinstance(opt_obj, Cluster | System):
            is_sys = isinstance(opt_obj, System)
            res_key = opt_obj.get_key_for_metadata(False)
            self.network.write_sysgraph(
                opt_obj, "system" if is_sys else "cluster"
            )
            if is_sys:
                e_val = (
                    float("nan")
                    if opt_obj.energy is None
                    else float(opt_obj.energy)
                )
                for rk in req_keys_for_sys:
                    ctx.outcomes[rk] = (True, e_val)
            if soft_modes is not None:
                self.network.set_cluster_soft_modes(
                    res_key, soft_modes, persist=False
                )
                ctx.soft_modes_map[res_key] = soft_modes
            if meta_list:
                self._enqueue_local_cluster(ctx, opt_obj, meta_list)
                ctx.scheduler.sort_work_queues_lpt()
        elif req_keys_for_sys:
            for rk in req_keys_for_sys:
                ctx.outcomes[rk] = (False, float("nan"))

    def _handle_local_adsorption_result(
        self,
        ctx: _LocalExplorationContext,
        res: HelperAdsorptionResult,
    ) -> None:
        """Commit one completed adsorption result to ``self.network``."""
        ck = res.for_cluster
        gk = res.for_gas
        label_key = f"{ck}_{gk}"
        if res.is_pre_vib_old and res.matched_event_hash is not None:
            audit = build_audit_record_for_adsorption(
                res,
                irun=res.irun,
                outcome="old_pre_vib",
                event_hash=res.matched_event_hash,
            )
            self.network.found(
                None,
                for_gas=gk,
                for_cluster=ck,
                for_system=res.for_system,
                kind="adsorption",
                persist=False,
                matched_event_hash=res.matched_event_hash,
                is_pre_vib=True,
                audit=audit,
            )
        elif res.result is not None:
            ev_h = res.result.hash
            audit = build_audit_record_for_adsorption(
                res, irun=res.irun, outcome="new", event_hash=ev_h
            )
            lbl = self.network.found(
                res.result,
                for_gas=gk,
                for_cluster=ck,
                for_system=res.for_system,
                kind="adsorption",
                persist=False,
                already_simplified=res.already_simplified,
                audit=audit,
            )
            if lbl.startswith("new"):
                ctx.new_since_persist += 1
            if ev_h not in ctx.known_events:
                fp = self.network.get_event_fingerprint(ev_h)
                if fp is not None:
                    ctx.known_events[ev_h] = fp
                    ctx.known_events_ver += 1
                    if ctx.window > 1:
                        ctx.known_events_snap = dict(ctx.known_events)
        else:
            audit = build_audit_record_for_adsorption(
                res, irun=res.irun, outcome="fail"
            )
            self.network.found(
                res.message,
                for_gas=gk,
                for_cluster=ck,
                for_system=res.for_system,
                kind="adsorption",
                persist=False,
                audit=audit,
            )
        if ctx.scheduler.mark_adsorption_item_done(label_key):
            self.network.mark_adsorption_done(label_key, persist=False)

    def _handle_local_neb_result(
        self,
        ctx: _LocalExplorationContext,
        res: HelperNebResult,
    ) -> None:
        """Commit one completed bulk Voronoi NEB result to ``self.network``."""
        ck = res.for_cluster
        if res.result is not None:
            ev_h = res.result.hash
            audit = build_audit_record_for_neb(
                res, outcome="new", event_hash=ev_h
            )
            lbl = self.network.found(
                res.result,
                for_gas=None,
                for_cluster=ck,
                for_system=res.for_system,
                kind="bulk",
                persist=False,
                already_simplified=res.already_simplified,
                audit=audit,
            )
            if lbl.startswith("new"):
                ctx.new_since_persist += 1
        else:
            audit = build_audit_record_for_neb(res, outcome="fail")
            self.network.found(
                res.message,
                for_gas=None,
                for_cluster=ck,
                for_system=res.for_system,
                kind="bulk",
                persist=False,
                audit=audit,
            )
        self.network.mark_bulk_done(f"{ck}@{res.candidate_key}", persist=False)

    def _dispatch_completed_local_result(
        self,
        ctx: _LocalExplorationContext,
        future_result: Any,
        meta_item: WorkItem | None,
        exc_item: BaseException | None,
    ) -> None:
        """Route one drained worker future to its type-specific handler."""
        if exc_item is not None and meta_item is not None:
            future_result = synthesize_worker_failure(meta_item, exc_item)
        if not isinstance(future_result, HelperResult):
            raise NotImplementedError(
                f"Unknown result type {type(future_result)}"
            )
        self.logger.info(self._reformat_message(future_result.message))
        if isinstance(future_result, HelperOptimizationResult):
            self._handle_local_opt_result(ctx, future_result)
        elif isinstance(future_result, HelperDimerResult):
            self._handle_local_dimer_commit(ctx, future_result)
        elif isinstance(future_result, HelperAdsorptionResult):
            self._handle_local_adsorption_result(ctx, future_result)
        elif isinstance(future_result, HelperNebResult):
            self._handle_local_neb_result(ctx, future_result)
        else:
            raise NotImplementedError(f"Unknown type {type(future_result)}")

    def explore_systems(
        self,
        systems: dict[str, System | Atoms | None],
        *,
        active_masks: Mapping[str, np.ndarray | None] | None = None,
    ) -> dict[str, tuple[bool, float]]:
        """Explore one or more systems sharing a global sliding-window pool."""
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
        rt_low = str(getattr(self.config, "run_type", "otfkmc")).lower()
        sched_profile = "rxngen" if rt_low == "rxngen" else "otfkmc"
        scheduler = GlobalExplorationScheduler(
            self.config,
            max_inflight_per_cluster=max_inflight_cluster,
            pool_size=window,
            profile=sched_profile,
        )
        worker_cfg: Config | None = (
            None
            if getattr(self.executor, "has_worker_config", False)
            else self.config
        )
        ctx = _LocalExplorationContext(
            window=window,
            taw_ev=taw_ev,
            taw_buf_ev=taw_buf_ev,
            need_opt_vib=need_opt_vib,
            stopping_rule=stopping_rule,
            scheduler=scheduler,
            worker_cfg=worker_cfg,
            last_persist=perf_counter(),
            persist_interval=float(
                self.config.exploration.persist_interval_seconds
            ),
            persist_every=max(
                1, int(self.config.exploration.persist_every_n_new)
            ),
        )

        search_mode = str(
            getattr(self.config.exploration, "search_mode", "cluster")
        ).lower()
        if search_mode == "system":
            self._collect_system_mode_targets(ctx, systems)
        else:
            self._collect_cluster_mode_targets(ctx, systems, active_masks)

        self._populate_local_caches(ctx)
        for _, (cluster, meta_list) in ctx.cached_clusters.items():
            self._enqueue_local_cluster(ctx, cluster, meta_list)
        for ck, cluster in ctx.opt_clusters_to_submit.items():
            is_sys = isinstance(cluster, System)
            scheduler.enqueue_optimization(
                OptWorkItem(
                    cluster_key=ck,
                    cluster=cluster,
                    labels=ctx.pending_opt_meta[ck],
                    target_type="system" if is_sys else "cluster",
                    allow_hash_change=is_sys,
                )
            )
        scheduler.sort_optimizations_lpt()
        scheduler.sort_work_queues_lpt()

        pool = getattr(self, "worker_pool", None)
        if (
            pool is not None
            and int(pool.size) > 1
            and ctx.need_opt_vib
            and len(ctx.opt_clusters_to_submit) == 1
            and len(ctx.cached_clusters) == 0
        ):
            ctx.defer_parallel_vib = True
        adapter: BackendAdapterProtocol
        if pool is not None:
            adapter = WorkerPoolAdapter(
                pool,
                dispatch_fn=lambda it: self._dispatch_pool_item(ctx, it),
            )
        else:
            adapter = LocalBackendAdapter(
                self.executor,
                window_size=window,
                submit_fn=lambda it: self._submit_local_item(ctx, it),
            )

        def _fill_adapter() -> None:
            while adapter.has_capacity():
                nxt = scheduler.pop_next_work()
                if nxt is None:
                    break
                adapter.submit_work(nxt)

        try:
            _fill_adapter()
            while adapter.inflight_count > 0:
                completed = adapter.wait_completed()
                with self.network.batch_io():
                    for fut_res, meta_it, exc_it in completed:
                        self._dispatch_completed_local_result(
                            ctx, fut_res, meta_it, exc_it
                        )
                _fill_adapter()
                now = perf_counter()
                if (
                    ctx.new_since_persist >= ctx.persist_every
                    or (now - ctx.last_persist) >= ctx.persist_interval
                ):
                    self.network.persistence()
                    ctx.new_since_persist = 0
                    ctx.last_persist = now
        finally:
            self._release_pool_handles(ctx)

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
        return ctx.outcomes
