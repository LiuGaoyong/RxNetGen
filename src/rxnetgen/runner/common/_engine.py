"""Unified exploration & KMC orchestration engine for local and Ray backends.

Consolidates duplicated driver logic across ``serial`` / ``multiprocessing``
and ``ray`` runners while strictly preserving the Ray single-writer actor
contract (only ``RayNetworkActor`` touches storage, and zero ``await`` inside
actor methods).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from graphatoms.system import Cluster, System
from graphatoms.utils.bytestool import atomic_write

from rxnetgen.config import Config
from rxnetgen.network._attempt import AttemptAuditRecord, AttemptOutcome
from rxnetgen.runner.common._helper_tasks import (
    HelperAdsorptionResult,
    HelperDimerResult,
    HelperNebResult,
    HelperOptimizationResult,
)
from rxnetgen.runner.common._orchestrator import (
    AdsWorkItem,
    BulkWorkItem,
    DimerWorkItem,
    OptWorkItem,
    WorkItem,
    build_audit_record_for_dimer,
)

__all__ = [
    "BackendAdapterProtocol",
    "LocalBackendAdapter",
    "RayBackendAdapter",
    "WorkerPoolAdapter",
    "build_late_dimer_audit",
    "classify_cluster_flags",
    "classify_clusters",
    "collect_cluster_core_overrides",
    "compute_product_must_intersect",
    "filter_matching_steric_clashes",
    "persist_kmc_info_rows",
    "prepare_superbasin_decision",
    "resolve_exploration_targets",
    "synthesize_worker_failure",
]


def classify_cluster_flags(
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


def classify_clusters(
    config: Config,
    dct: dict[tuple[bool, int, str], Cluster],
) -> tuple[list[Cluster], list[Cluster], list[Cluster]]:
    """Split ``dct`` into ``(bulk, surface, adsorption)`` cluster lists."""
    lst_4bulk: list[Cluster] = []
    lst_4surface: list[Cluster] = []
    lst_4adsorption: list[Cluster] = []
    for (is_surface, ncore, _), cluster in dct.items():
        is_b, is_s, is_a = classify_cluster_flags(config, is_surface, ncore)
        if is_b:
            lst_4bulk.append(cluster)
        if is_s:
            lst_4surface.append(cluster)
        if is_a:
            lst_4adsorption.append(cluster)
    return lst_4bulk, lst_4surface, lst_4adsorption


def resolve_exploration_targets(
    config: Config,
    cluster: Cluster | System,
    meta_list: list[tuple[str, tuple[bool, int, str]]],
    has_gases: bool,
) -> tuple[str, bool, bool, bool]:
    """Return ``(for_system, need_bulk, need_surface, need_ads)`` flags."""
    ck = cluster.get_key_for_metadata(False)
    for_sys = ck if isinstance(cluster, System) else meta_list[0][0]
    if isinstance(cluster, System):
        return (
            for_sys,
            bool(config.exploration.allow_explore_bulk),
            True,
            bool(has_gases),
        )
    need_bulk = False
    need_surface = False
    need_ads = False
    for _, (is_surface, ncore, _) in meta_list:
        b, s, a = classify_cluster_flags(config, is_surface, ncore)
        need_bulk = need_bulk or b
        need_surface = need_surface or s
        need_ads = need_ads or a
    return for_sys, need_bulk, need_surface, need_ads and bool(has_gases)


def collect_cluster_core_overrides(
    config: Config,
    ck: str,
    label: tuple[bool, int, str],
    cluster: Cluster,
    extra_ads_cores: dict[str, list[np.ndarray]],
    extra_bulk_cores: dict[str, list[np.ndarray]],
) -> None:
    """Accumulate distinct multi-core site indices sharing ``ck``."""
    is_surf, ncore_val, _ = label
    b_flag, _, a_flag = classify_cluster_flags(config, is_surf, ncore_val)
    core_idx = np.asarray(cluster.idx_core, dtype=int)
    if core_idx.size == 0:
        return
    core_tup = tuple(core_idx.tolist())
    if a_flag and all(
        tuple(x.tolist()) != core_tup for x in extra_ads_cores[ck]
    ):
        extra_ads_cores[ck].append(core_idx)
    if b_flag and all(
        tuple(x.tolist()) != core_tup for x in extra_bulk_cores[ck]
    ):
        extra_bulk_cores[ck].append(core_idx)


def synthesize_worker_failure(meta: WorkItem, exc: BaseException) -> Any:
    """Convert a worker exception into a structured ``Helper*Result``."""
    err_msg = f"Worker execution failure: {exc}"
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
    if isinstance(meta, DimerWorkItem):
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
    raise TypeError(f"Unsupported WorkItem type: {type(meta)}")


def build_late_dimer_audit(late_res: HelperDimerResult) -> AttemptAuditRecord:
    """Build a Strategy-1 late audit record without touching event storage."""
    late_hash = (
        late_res.matched_event_hash
        if late_res.matched_event_hash
        else (late_res.result.hash if late_res.result is not None else "")
    )
    late_outcome: AttemptOutcome
    if late_res.is_high_barrier:
        late_outcome = "high_barrier"
    elif late_res.is_early_old:
        late_outcome = "old_early"
    elif late_res.is_pre_ts_vib_old:
        late_outcome = "old_pre_ts_vib"
    elif late_res.is_pre_vib_old:
        late_outcome = "old_pre_vib"
    elif late_res.result is not None:
        late_outcome = "old"
    else:
        late_outcome = "fail"
    return build_audit_record_for_dimer(
        late_res,
        outcome=late_outcome,
        event_hash=late_hash,
        is_late=True,
    )


class BackendAdapterProtocol(Protocol):
    """Uniform dispatch/drain interface over local executors and Ray pools."""

    @property
    def concurrency(self) -> int: ...

    def has_capacity(self) -> bool: ...

    def submit_work(self, item: WorkItem) -> None: ...

    def wait_completed(
        self, *, max_returns: int | None = None
    ) -> list[tuple[Any, WorkItem | None, BaseException | None]]: ...


class LocalBackendAdapter:
    """Adapter wrapping :class:`ParallelExecutorABC` (serial / MP)."""

    def __init__(
        self,
        executor: Any,
        *,
        window_size: int,
        submit_fn: Callable[[WorkItem], Any],
    ) -> None:
        self._executor = executor
        self._window = max(1, int(window_size))
        self._submit_fn = submit_fn
        self._futures: list[Any] = []
        self._meta_by_id: dict[int, WorkItem] = {}

    @property
    def concurrency(self) -> int:
        return self._window

    @property
    def inflight_count(self) -> int:
        return len(self._futures)

    def has_capacity(self) -> bool:
        return len(self._futures) < self._window

    def submit_work(self, item: WorkItem) -> None:
        fut = self._submit_fn(item)
        self._meta_by_id[id(fut)] = item
        self._futures.append(fut)

    def wait_completed(
        self, *, max_returns: int | None = None
    ) -> list[tuple[Any, WorkItem | None, BaseException | None]]:
        if not self._futures:
            return []
        cap = (
            max(16, self._window // 2)
            if max_returns is None
            else max(1, int(max_returns))
        )
        prev_ids = {id(f): f for f in self._futures}
        results, remaining = self._executor.wait_batch(
            self._futures,
            max_returns=min(cap, len(self._futures)),
        )
        self._futures = remaining
        rem_ids = {id(f) for f in remaining}
        done_ids = [fid for fid in prev_ids if fid not in rem_ids]
        metas = [self._meta_by_id.pop(fid, None) for fid in done_ids]
        while len(metas) < len(results):
            metas.append(None)
        return [
            (res, meta, None) for res, meta in zip(results, metas, strict=False)
        ]


def persist_kmc_info_rows(
    info_path: Path,
    df_data: list[Any],
    persisted_rows: int,
) -> int:
    """Write ``info.csv`` atomically on step 0 and append rows thereafter."""
    import pandas as pd

    if persisted_rows == 0 or not info_path.exists():
        data = [row.model_dump() for row in df_data]
        atomic_write(
            info_path,
            writer=lambda p: pd.DataFrame(data).to_csv(p, index=False),
        )
        return len(df_data)
    if len(df_data) > persisted_rows:
        new_rows = [row.model_dump() for row in df_data[persisted_rows:]]
        pd.DataFrame(new_rows).to_csv(
            info_path, mode="a", header=False, index=False
        )
    return len(df_data)


def filter_matching_steric_clashes(
    config: Config,
    system: System,
    matching_dct: dict[tuple[str, bool], np.ndarray],
    payload_lookup: Callable[[str], Any],
) -> tuple[dict[tuple[str, bool], np.ndarray], int]:
    """Filter ``matching_dct`` for steric clashes if enabled in ``config``."""
    if not matching_dct or not bool(
        getattr(config.geometry, "steric_clash_check", False)
    ):
        return matching_dct, 0
    from rxnetgen.runner.common._guardrails import filter_steric_clashes

    clash_scale = float(getattr(config.geometry, "steric_clash_scale", 0.6))
    filtered_dct: dict[tuple[str, bool], np.ndarray] = {}
    n_dropped = 0
    for (rxn_key, is_forward), mm in matching_dct.items():
        payload = payload_lookup(rxn_key)
        eff_p = payload if is_forward else payload.reversed
        kept = filter_steric_clashes(system, eff_p, mm, scale=clash_scale)
        if kept is not None:
            filtered_dct[(rxn_key, is_forward)] = kept
        else:
            n_dropped += 1
    return filtered_dct, n_dropped


def compute_product_must_intersect(
    prev_system: System,
    cand_transition: Any,
    eff_payload: Any,
    chosen_row: np.ndarray | None,
) -> np.ndarray | None:
    """Compute post-apply target indices that ``eff_payload.P`` must touch."""
    if len(eff_payload.P) > len(eff_payload.R):
        return np.arange(
            len(prev_system), len(cand_transition.next_system), dtype=np.int32
        )
    if chosen_row is not None and len(eff_payload.P) > 0:
        raw_p_idx = chosen_row[: len(eff_payload.P)]
        prod_must = (
            cand_transition.old_to_new[raw_p_idx]
            if cand_transition.old_to_new is not None
            else raw_p_idx
        )
        prod_must = prod_must[prod_must >= 0]
        return prod_must if prod_must.size > 0 else None
    return None


def prepare_superbasin_decision(
    superbasin: Any,
    rec_cfg: Any,
    system: System,
    sys_key: str,
    energy_real: float,
    channels: list[Any],
    matching_dct: Mapping[tuple[Any, ...], np.ndarray],
    gas_pressure_dct: dict[str, float],
    recycle_overrides: dict[tuple[str, bool], float] | None,
    recycle_site_overrides: (
        Mapping[tuple[str, bool, str], float] | None
    ) = None,
) -> Any:
    """Register current state and build :class:`SuperbasinDecision`."""
    from rxnetgen.network._superbasin import SuperbasinDecision

    if not superbasin.enabled:
        return SuperbasinDecision(
            kmc_mode="bkl",
            rate_overrides=recycle_overrides,
            site_rate_overrides=(
                dict(recycle_site_overrides) if recycle_site_overrides else None
            ),
        )
    auto_thresh = int(getattr(rec_cfg, "auto_local_recycle_natoms", 500))
    store_mm = (
        None
        if (auto_thresh > 0 and len(system) > auto_thresh)
        else dict(matching_dct)
    )
    superbasin.register_state(
        sys_key,
        energy=energy_real,
        atoms=system.to_ase(
            exclude_energetics=True,
            exclude_bond_attributes=True,
        ),
        channels=channels,
        match_modes=store_mm,
        rate_overrides=recycle_overrides,
        site_rate_overrides=recycle_site_overrides,
    )
    return superbasin.prepare_step(
        sys_key,
        channels,
        gas_pressure_dct,
        base_rate_overrides=recycle_overrides,
        base_site_rate_overrides=recycle_site_overrides,
    )


class RayBackendAdapter:
    """Adapter wrapping :class:`RayComputeWorkerPool` dispatcher."""

    def __init__(
        self,
        pool: Any,
        *,
        dispatch_fn: Callable[[WorkItem], None],
    ) -> None:
        self._pool = pool
        self._dispatch_fn = dispatch_fn

    @property
    def concurrency(self) -> int:
        return max(1, int(self._pool.size))

    @property
    def inflight_count(self) -> int:
        return int(self._pool.inflight_count)

    def has_capacity(self) -> bool:
        return bool(self._pool.has_idle())

    def submit_work(self, item: WorkItem) -> None:
        self._dispatch_fn(item)

    def wait_completed(
        self, *, max_returns: int | None = None
    ) -> list[tuple[Any, WorkItem | None, BaseException | None]]:
        if self._pool.inflight_count == 0:
            return []
        cap = (
            max(16, self.concurrency // 2)
            if max_returns is None
            else max(1, int(max_returns))
        )
        return self._pool.wait_batch(
            max_returns=min(cap, max(1, self._pool.inflight_count)),
            timeout=0.0,
        )


class WorkerPoolAdapter:
    """Adapter wrapping any :class:`arrayff.parallel.WorkerPoolProtocol`.

    Works uniformly across ``LocalWorkerPool`` (single-node multiprocessing),
    ``DaskWorkerPool`` (single- or multi-node Dask / Dask-MPI),
    ``RayWorkerPool``, and ``SerialWorkerPool``. Blocks cleanly in
    :meth:`wait_completed` without busy-wait spinning and preserves per-task
    exception isolation as ``(None, meta, exc)`` triples.
    """

    def __init__(
        self,
        pool: Any,
        *,
        dispatch_fn: Callable[[WorkItem], None],
    ) -> None:
        self._pool = pool
        self._dispatch_fn = dispatch_fn

    @property
    def concurrency(self) -> int:
        return max(1, int(self._pool.size))

    @property
    def inflight_count(self) -> int:
        return int(self._pool.inflight_count)

    def has_capacity(self) -> bool:
        return bool(self._pool.has_idle)

    def submit_work(self, item: WorkItem) -> None:
        self._dispatch_fn(item)

    def wait_completed(
        self, *, max_returns: int | None = None
    ) -> list[tuple[Any, WorkItem | None, BaseException | None]]:
        if self._pool.inflight_count == 0:
            return []
        cap = (
            max(16, self.concurrency // 2)
            if max_returns is None
            else max(1, int(max_returns))
        )
        return self._pool.wait_batch(
            max_returns=min(cap, max(1, self._pool.inflight_count)),
            timeout=None,
        )
