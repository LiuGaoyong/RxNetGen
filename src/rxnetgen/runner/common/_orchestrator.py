"""Backend-agnostic exploration orchestrator with sliding window & prefix state.

Shared between local runners (``serial`` / ``multiprocessing``) and the Ray
actor-pool runner so both execute the same deterministic prefix settlement,
isolated per-kind accounting, and cross-cluster/cross-system pipelining.
"""

from __future__ import annotations

from collections import deque
import dataclasses as dc
import math
from typing import Any, Literal

import numpy as np
from ase import Atoms
from graphatoms.system import Cluster, Gas, System

from rxnetgen.config import Config
from rxnetgen.network._attempt import (
    AttemptAuditRecord,
    AttemptOutcome,
    AttemptSpec,
    compute_dimer_mask,
    derive_attempt_seed,
)
from rxnetgen.runner.common._helper_tasks import (
    HelperAdsorptionResult,
    HelperDimerResult,
    HelperNebResult,
)
from rxnetgen.utils.adsorption import (
    generate_adsorption_candidates,
)
from rxnetgen.utils.aseqhull import (
    get_voronoi_edge_positions,
)

__all__ = [
    "AdsWorkItem",
    "BulkWorkItem",
    "ClusterPrefixState",
    "DimerWorkItem",
    "GlobalExplorationScheduler",
    "OptWorkItem",
    "WorkItem",
    "build_adsorption_items",
    "build_audit_record_for_adsorption",
    "build_audit_record_for_dimer",
    "build_audit_record_for_neb",
    "build_bulk_candidates",
]


@dc.dataclass
class OptWorkItem:
    """One cluster or system optimization job."""

    cluster_key: str
    cluster: Cluster | System
    labels: list[tuple[str, tuple[bool, int, str]]]
    target_type: Literal["cluster", "system"] = "cluster"
    allow_hash_change: bool = False
    kind: Literal["opt"] = "opt"


@dc.dataclass
class BulkWorkItem:
    """One bulk Voronoi-edge NEB job (stores compact 6-float edge coords)."""

    cluster_key: str
    cluster: Cluster | System
    candidate_key: str
    for_system: str
    intermediate_atoms: Atoms | None = None
    final_atoms: Atoms | None = None
    atom_index: int | None = None
    inter_pos: tuple[float, float, float] | None = None
    final_pos: tuple[float, float, float] | None = None
    kind: Literal["bulk"] = "bulk"


@dc.dataclass
class AdsWorkItem:
    """One adsorption relaxation job.

    Carries only the compact ``adsorbate_atoms`` (e.g. 2 atoms for CO) instead
    of duplicating the entire host cluster per candidate; ``initial_atoms`` is
    kept optional for backward compatibility.
    """

    cluster_key: str
    gas_key: str
    graph_label: str
    cluster: Cluster | System
    gas: Gas
    for_system: str
    irun: int
    adsorbate_atoms: Atoms | None = None
    initial_atoms: Atoms | None = None
    kind: Literal["adsorption"] = "adsorption"


def cluster_work_weight(cluster: object) -> tuple[int, int]:
    """Return LPT scheduling weight ``(free_atoms, total_atoms)``."""
    try:
        n_total = len(cluster)  # type: ignore[arg-type]
    except Exception:
        return (0, 0)
    idx_fix = getattr(cluster, "idx_fix", None)
    n_fix = len(idx_fix) if idx_fix is not None else 0
    return (max(0, n_total - n_fix), n_total)


@dc.dataclass
class DimerWorkItem:
    """One surface dimer search job with deterministic attempt metadata."""

    cluster_key: str
    cluster: Cluster | System
    spec: AttemptSpec
    kind: Literal["dimer"] = "dimer"


WorkItem = OptWorkItem | BulkWorkItem | AdsWorkItem | DimerWorkItem


@dc.dataclass(slots=True)
class _FrozenBatchContext:
    """Immutable per-batch snapshot for deterministic epoch-lagged IP-SPS."""

    known_sps: Any = None
    known_sps_ref: Any = None
    thetacutoff: float = -1.0
    min_ea_ev: float | None = None
    ip_sps_disabled: bool = False
    pre_ts_vib_disabled: bool = False


class ClusterPrefixState:
    """Tracks deterministic ``dir_id`` issuing and contiguous prefix commit.

    Out-of-order completions are buffered by ``dir_id``. Stopping criteria are
    evaluated exclusively on the contiguous prefix ``0, 1, 2, ...``, ensuring
    reproducibility independent of worker count or task completion order.
    """

    def __init__(
        self,
        *,
        cluster_key: str,
        cluster: Cluster | System,
        for_system: str,
        maxtry: int,
        batch_size: int,
        rng_seed: int | None,
        seed_strategy: str,
        thetacutoff: float,
        ip_sps_disabled: bool = False,
        ip_sps_audit_stride: int = 16,
        ip_sps_auto_halve: bool = False,
        ip_sps_epoch_lag: bool = True,
        max_speculation_window: int = 32,
        skip_ts_vib_on_known_sp: bool = False,
        pre_ts_vib_disabled: bool = False,
        start_dir_id: int = 0,
        min_ea_ev: float | None = None,
        min_dir_id: int = 0,
    ) -> None:
        self.cluster_key = cluster_key
        self.cluster = cluster
        self.for_system = for_system
        self.maxtry = int(maxtry)
        self.batch_size = max(1, int(batch_size))
        self.rng_seed = rng_seed
        self.seed_strategy = seed_strategy
        self.effective_thetacutoff = float(thetacutoff)
        self.ip_sps_disabled = bool(ip_sps_disabled)
        self.ip_sps_audit_stride = int(ip_sps_audit_stride)
        self.ip_sps_auto_halve = bool(ip_sps_auto_halve)
        self.ip_sps_epoch_lag = bool(ip_sps_epoch_lag)
        self.max_speculation_window = int(max_speculation_window)
        self.skip_ts_vib_on_known_sp = bool(skip_ts_vib_on_known_sp)
        self.pre_ts_vib_disabled = bool(pre_ts_vib_disabled)
        self.min_ea_ev: float | None = min_ea_ev
        self.min_dir_id: int = max(0, int(min_dir_id))
        self._halve_effective_batch_id: int | None = None

        self.next_issue_dir_id: int = max(0, int(start_dir_id))
        self.next_commit_dir_id: int = max(0, int(start_dir_id))
        self.start_batch: int = self.next_commit_dir_id // self.batch_size
        self.latest_closed_batch_id: int = self.start_batch - 1
        self._batch_contexts: dict[int, _FrozenBatchContext] = {}
        self.completed_buffer: dict[int, HelperDimerResult] = {}
        self.inflight: int = 0
        self.stopped: bool = self.next_issue_dir_id >= self.maxtry
        self.stop_dir_id: int | None = (
            self.maxtry - 1 if self.stopped and self.maxtry > 0 else None
        )
        self.batch_new_counter: int = 0
        self.batch_committed_counter: int = (
            self.next_commit_dir_id % self.batch_size
        )
        self.awaiting_batch_close: bool = False
        self.weight: tuple[int, int] = cluster_work_weight(cluster)
        self.seed_initial_batch_context()

    def seed_initial_batch_context(
        self,
        *,
        known_sps: Any = None,
        known_sps_ref: Any = None,
    ) -> None:
        """Seed initial frozen SP snapshot ``S_init`` (``start_batch - 1``)."""
        self._batch_contexts[self.start_batch - 1] = _FrozenBatchContext(
            known_sps=known_sps,
            known_sps_ref=known_sps_ref,
            thetacutoff=self.effective_thetacutoff,
            min_ea_ev=self.min_ea_ev,
            ip_sps_disabled=self.ip_sps_disabled,
            pre_ts_vib_disabled=self.pre_ts_vib_disabled,
        )

    def record_batch_closed(
        self,
        closed_batch_id: int,
        *,
        known_sps: Any = None,
        known_sps_ref: Any = None,
    ) -> None:
        """Publish frozen snapshot ``S_{closed_batch_id}`` and evict old."""
        bid = int(closed_batch_id)
        self._batch_contexts[bid] = _FrozenBatchContext(
            known_sps=known_sps,
            known_sps_ref=known_sps_ref,
            thetacutoff=self.effective_thetacutoff,
            min_ea_ev=self.min_ea_ev,
            ip_sps_disabled=self.ip_sps_disabled,
            pre_ts_vib_disabled=self.pre_ts_vib_disabled,
        )
        if bid > self.latest_closed_batch_id:
            self.latest_closed_batch_id = bid
        min_keep = min(self.start_batch - 1, bid - 3)
        for old_k in [
            k
            for k in self._batch_contexts
            if k < bid - 2 and k != (self.start_batch - 1) and k >= min_keep
        ]:
            self._batch_contexts.pop(old_k, None)
        if bid >= self.start_batch + 2:
            self._batch_contexts.pop(self.start_batch - 1, None)

    def _context_for_batch(self, batch_id: int) -> _FrozenBatchContext | None:
        lag = 2 if (self.uses_frozen_sps and self.ip_sps_epoch_lag) else 1
        key = max(self.start_batch - 1, int(batch_id) - lag)
        return self._batch_contexts.get(key)

    def known_sps_for_batch(self, batch_id: int) -> Any:
        """Return deterministic Known-SP snapshot assigned to ``batch_id``."""
        ctx = self._context_for_batch(batch_id)
        return None if ctx is None else ctx.known_sps

    def known_sps_ref_for_batch(self, batch_id: int) -> Any:
        """Return deterministic Plasma ObjectRef for ``batch_id`` Known-SPs."""
        ctx = self._context_for_batch(batch_id)
        return None if ctx is None else ctx.known_sps_ref

    @property
    def uses_frozen_sps(self) -> bool:
        """Whether this cluster freezes Known-SPs per batch."""
        return (
            self.effective_thetacutoff > 0 and not self.ip_sps_disabled
        ) or (self.skip_ts_vib_on_known_sp and not self.pre_ts_vib_disabled)

    def _current_commit_batch_end(self) -> int:
        cur_batch = self.next_commit_dir_id // self.batch_size
        return min(self.maxtry, (cur_batch + 1) * self.batch_size)

    def can_issue(self, *, max_inflight_per_cluster: int | None = None) -> bool:
        """Whether another dimer attempt may be issued for this cluster."""
        if self.stopped or self.next_issue_dir_id >= self.maxtry:
            return False
        if (
            max_inflight_per_cluster is not None
            and self.inflight >= max_inflight_per_cluster
        ):
            return False
        if (
            self.max_speculation_window > 0
            and (self.next_issue_dir_id - self.next_commit_dir_id)
            >= self.max_speculation_window
        ):
            return False
        if self.uses_frozen_sps:
            if self.awaiting_batch_close:
                return False
            if self.ip_sps_epoch_lag:
                issue_batch = self.next_issue_dir_id // self.batch_size
                if (issue_batch - 2) > self.latest_closed_batch_id:
                    return False
            elif self.next_issue_dir_id >= self._current_commit_batch_end():
                return False
        return True

    def issue_next(self) -> AttemptSpec:
        """Issue the next deterministic :class:`AttemptSpec`."""
        dir_id = self.next_issue_dir_id
        self.next_issue_dir_id += 1
        self.inflight += 1
        batch_id = dir_id // self.batch_size
        seed = (
            derive_attempt_seed(self.rng_seed, self.cluster_key, dir_id)
            if self.rng_seed is not None
            else None
        )
        audit_no_ip_sps = (
            self.ip_sps_audit_stride > 0
            and (dir_id % self.ip_sps_audit_stride) == 0
        )
        ctx = (
            self._context_for_batch(batch_id) if self.uses_frozen_sps else None
        )
        ip_disabled = (
            self.ip_sps_disabled
            if ctx is None
            else (self.ip_sps_disabled or ctx.ip_sps_disabled)
        )
        pre_ts_disabled = (
            self.pre_ts_vib_disabled
            if ctx is None
            else (self.pre_ts_vib_disabled or ctx.pre_ts_vib_disabled)
        )
        theta_val = (
            self.effective_thetacutoff if ctx is None else ctx.thetacutoff
        )
        min_ea_val = self.min_ea_ev if ctx is None else ctx.min_ea_ev
        eff_theta = -1.0 if ip_disabled else theta_val
        return AttemptSpec(
            cluster_key=self.cluster_key,
            dir_id=dir_id,
            batch_id=batch_id,
            seed=seed,
            strategy=self.seed_strategy,
            audit_no_ip_sps=audit_no_ip_sps,
            effective_thetacutoff=eff_theta,
            pre_ts_vib_disabled=pre_ts_disabled,
            min_ea_ev=min_ea_val,
            for_system=self.for_system,
        )

    def receive_result(
        self,
        result: HelperDimerResult,
    ) -> tuple[list[HelperDimerResult], list[HelperDimerResult]]:
        """Buffer a completed dimer result and return ``(ready, late)``."""
        self.inflight = max(0, self.inflight - 1)
        did = result.dir_id
        if did is None:
            if self.stopped:
                return [], [result]
            return [result], []
        if (
            self.stopped
            and self.stop_dir_id is not None
            and did > self.stop_dir_id
        ):
            return [], [result]
        if did < self.next_commit_dir_id:
            return [], [result]
        self.completed_buffer[did] = result
        ready: list[HelperDimerResult] = []
        while self.next_commit_dir_id in self.completed_buffer:
            ready.append(self.completed_buffer.pop(self.next_commit_dir_id))
            self.next_commit_dir_id += 1
        return ready, []

    def note_committed(self, *, is_cluster_new: bool) -> tuple[bool, int]:
        """Track batch completion; return ``(batch_done, new_in_batch)``."""
        if is_cluster_new:
            self.batch_new_counter += 1
        self.batch_committed_counter += 1
        if self.batch_committed_counter >= self.batch_size:
            new_cnt = self.batch_new_counter
            self.batch_new_counter = 0
            self.batch_committed_counter = 0
            return True, new_cnt
        return False, 0

    def maybe_halve_thetacutoff(
        self,
        *,
        new_in_batch: int,
        closed_batch_id: int | None = None,
    ) -> bool:
        """Apply Hayakawa 2021 self-consistent theta_cut halving if enabled.

        When ``closed_batch_id`` is provided, tracks the first batch id that
        actually observes the halved ``thetacutoff`` under epoch lag so we
        never double-halve or stop before the halved threshold is tested.
        """
        if (
            closed_batch_id is not None
            and self._halve_effective_batch_id is not None
            and int(closed_batch_id) < self._halve_effective_batch_id
        ):
            return False
        if (
            new_in_batch == 0
            and self.ip_sps_auto_halve
            and not self.ip_sps_disabled
            and self.effective_thetacutoff > 2.0
        ):
            self.effective_thetacutoff = max(
                2.0, self.effective_thetacutoff * 0.5
            )
            if closed_batch_id is not None:
                lag = (
                    2 if (self.uses_frozen_sps and self.ip_sps_epoch_lag) else 1
                )
                self._halve_effective_batch_id = int(closed_batch_id) + lag
            return True
        return False

    def is_awaiting_halved_batch(
        self, closed_batch_id: int | None = None
    ) -> bool:
        """Return True while waiting for an already-halved threshold batch."""
        if self._halve_effective_batch_id is None:
            return False
        ref_bid = (
            self.latest_closed_batch_id
            if closed_batch_id is None
            else int(closed_batch_id)
        )
        return ref_bid < self._halve_effective_batch_id

    def mark_stopped(
        self,
        stop_dir_id: int | None,
    ) -> list[HelperDimerResult]:
        """Mark the cluster stopped and flush any buffered ``dir_id > stop``."""
        self.stopped = True
        if stop_dir_id is not None:
            self.stop_dir_id = stop_dir_id
        elif self.next_commit_dir_id > 0:
            self.stop_dir_id = self.next_commit_dir_id - 1
        late: list[HelperDimerResult] = []
        if self.stop_dir_id is not None:
            late_keys = sorted(
                k for k in self.completed_buffer if k > self.stop_dir_id
            )
            for k in late_keys:
                late.append(self.completed_buffer.pop(k))
        return late


def _unique_system_cores(
    config: Config,
    system: System,
    raw_cores: list[np.ndarray],
) -> list[np.ndarray]:
    """Deduplicate equivalent site cores on ``system`` by local cluster hash."""
    seen: set[str] = set()
    unique_cores: list[np.ndarray] = []
    for idx_core in raw_cores:
        try:
            local_hash = Cluster.from_select(
                system,
                idx_core,
                env_threshold=config.site.env_threshold,
                max_moved_threshold=config.site.max_moved_threshold,
                method=config.site.method,
            ).hash
        except Exception:
            local_hash = ",".join(str(int(i)) for i in idx_core)
        if local_hash in seen:
            continue
        seen.add(local_hash)
        unique_cores.append(idx_core)
    return unique_cores


def build_bulk_specs(
    cluster: Cluster | System,
    explored_bulk: set[str],
    *,
    config: Config | None = None,
    core_overrides: list[np.ndarray] | None = None,
) -> list[
    tuple[str, int, tuple[float, float, float], tuple[float, float, float]]
]:
    """Return compact Voronoi NEB specs ``(key, idx, inter_pos, final_pos)``."""
    cluster_key = cluster.get_key_for_metadata(False)
    atoms = cluster.to_ase(
        exclude_bond_attributes=True,
        exclude_energetics=True,
    )
    specs: list[
        tuple[str, int, tuple[float, float, float], tuple[float, float, float]]
    ] = []
    if isinstance(cluster, System):
        if cluster.is_outer is None:
            return []
        if cluster.is_fix is None:
            is_moved = np.ones_like(cluster.is_outer, dtype=bool)
        else:
            is_moved = np.logical_not(cluster.is_fix)
        mask = np.logical_and(np.logical_not(cluster.is_outer), is_moved)
        bulk_indices = [
            np.array([int(idx)], dtype=int) for idx in np.flatnonzero(mask)
        ]
        if config is not None and len(bulk_indices) > 1:
            bulk_indices = _unique_system_cores(config, cluster, bulk_indices)
        for core_arr in bulk_indices:
            index = int(core_arr[0])
            for key, inter_3d, final_3d in get_voronoi_edge_positions(
                atoms, index
            ):
                cand_key = f"{index}_{key}"
                if f"{cluster_key}@{cand_key}" in explored_bulk:
                    continue
                specs.append(
                    (
                        cand_key,
                        index,
                        (
                            float(inter_3d[0]),
                            float(inter_3d[1]),
                            float(inter_3d[2]),
                        ),
                        (
                            float(final_3d[0]),
                            float(final_3d[1]),
                            float(final_3d[2]),
                        ),
                    )
                )
        return specs

    if core_overrides:
        raw_indices: list[int] = []
        seen_idx: set[int] = set()
        for core_arr in core_overrides:
            for i in np.asarray(core_arr, dtype=int).ravel():
                ii = int(i)
                if ii not in seen_idx:
                    seen_idx.add(ii)
                    raw_indices.append(ii)
    else:
        raw_indices = [int(i) for i in np.unique(cluster.idx_core)]
    multi_core = len(raw_indices) > 1
    for index in raw_indices:
        for key, inter_3d, final_3d in get_voronoi_edge_positions(atoms, index):
            cand_key = f"{index}_{key}" if multi_core else key
            if f"{cluster_key}@{cand_key}" in explored_bulk:
                continue
            specs.append(
                (
                    cand_key,
                    index,
                    (
                        float(inter_3d[0]),
                        float(inter_3d[1]),
                        float(inter_3d[2]),
                    ),
                    (
                        float(final_3d[0]),
                        float(final_3d[1]),
                        float(final_3d[2]),
                    ),
                )
            )
    return specs


def build_bulk_candidates(
    cluster: Cluster | System,
    explored_bulk: set[str],
    *,
    config: Config | None = None,
    core_overrides: list[np.ndarray] | None = None,
) -> list[tuple[str, Atoms, Atoms]]:
    """Return unexplored Voronoi NEB candidates for a bulk cluster or system."""
    specs = build_bulk_specs(
        cluster,
        explored_bulk,
        config=config,
        core_overrides=core_overrides,
    )
    if not specs:
        return []
    base_atoms = cluster.to_ase(
        exclude_bond_attributes=True,
        exclude_energetics=True,
    )
    candidates: list[tuple[str, Atoms, Atoms]] = []
    for cand_key, atom_idx, inter_pos, final_pos in specs:
        inter_at = base_atoms.copy()
        final_at = base_atoms.copy()
        inter_at.positions[atom_idx] = inter_pos
        final_at.positions[atom_idx] = final_pos
        candidates.append((cand_key, inter_at, final_at))
    return candidates


def _stratified_cap_cores(
    cores: list[np.ndarray],
    max_sites: int,
    rng: np.random.Generator,
) -> list[np.ndarray]:
    """Deterministically cap ``cores`` to ``max_sites``, stratified by k."""
    if len(cores) <= max_sites:
        return cores
    by_k: dict[int, list[np.ndarray]] = {}
    for c in cores:
        by_k.setdefault(int(len(c)), []).append(c)
    ks = sorted(by_k.keys())
    selected: list[np.ndarray] = []
    remaining = int(max_sites)
    for idx_k, k in enumerate(ks):
        group = by_k[k]
        slots_left = len(ks) - idx_k
        quota = max(1, math.ceil(remaining / max(1, slots_left)))
        take = min(len(group), quota, remaining)
        if take >= len(group):
            chosen = group
        else:
            pick = rng.choice(len(group), size=take, replace=False)
            chosen = [group[int(i)] for i in sorted(pick.tolist())]
        selected.extend(chosen)
        remaining -= len(chosen)
        if remaining <= 0:
            break
    return selected


def _resolve_system_adsorption_cores(
    config: Config,
    system: System,
    *,
    ads_cfg: Any,
    rng: np.random.Generator,
    max_sites: int,
) -> list[np.ndarray]:
    """Find BLISS-unique substrate adsorption cores, excluding adsorbates."""
    from adsorption.geometry import GraphAtomsSites
    from rxnetgen.runner.common._substrate import strip_all_fixed_for_graphatoms

    max_ncore = max(1, int(config.exploration.max_ncore_for_surface))
    exclude_ads = (
        bool(getattr(ads_cfg, "exclude_adsorbate_atoms", True))
        if ads_cfg is not None
        else True
    )
    reduce_method = (
        str(getattr(ads_cfg, "reduce_method", "bliss"))
        if ads_cfg is not None
        else "bliss"
    )
    is_ads_raw = getattr(system, "is_adsorbate", None)
    is_ads_arr = (
        np.asarray(is_ads_raw, dtype=bool) if is_ads_raw is not None else None
    )

    unique_cores: list[np.ndarray] = []
    try:
        host_clean = strip_all_fixed_for_graphatoms(
            system.to_ase(
                exclude_bond_attributes=True,
                exclude_energetics=True,
            )
        )
        host_clean.calc = None
        site_src = GraphAtomsSites(
            max_ncore=max_ncore,
            unique=True,
            reduce_method=reduce_method,  # type: ignore[arg-type]
            exclude_adsorbate_atoms=exclude_ads,
            is_adsorbate=(
                tuple(bool(x) for x in is_ads_arr.tolist())
                if is_ads_arr is not None
                else None
            ),
        )
        resolved = site_src.resolve(host_clean)
        unique_cores = [
            np.asarray(spec.geometry.core_indices, dtype=int)
            for spec in resolved.specs
        ]
    except Exception:
        unique_cores = []

    if not unique_cores:
        active_mask = (
            np.logical_not(is_ads_arr)
            if exclude_ads and is_ads_arr is not None
            else None
        )
        cores_by_k = system.get_site_cores(
            max_ncore=max_ncore,
            surface_only=True,
            active=active_mask,
        )
        raw_cores = [
            np.asarray(row, dtype=int)
            for k in range(1, max_ncore + 1)
            for row in cores_by_k.get(k, np.empty((0, k), dtype=int))
        ]
        if not raw_cores:
            return []
        unique_cores = _unique_system_cores(config, system, raw_cores)

    return _stratified_cap_cores(unique_cores, max_sites=max_sites, rng=rng)


def build_adsorption_items(
    config: Config,
    cluster: Cluster | System,
    gas: Gas,
    *,
    for_system: str,
    core_overrides: list[np.ndarray] | None = None,
) -> list[AdsWorkItem]:
    """Generate the adsorption candidates for one ``(cluster|system, gas)``.

    Uses ``adsorption`` (>=0.3.3) multi-site adaptive placement and geometric
    screening, generating at most ``maxtry`` compact adsorbate poses without
    cloning the host ``Cluster`` / ``System`` per candidate.
    """
    cluster_key = cluster.get_key_for_metadata(False)
    gas_key = gas.get_key_for_metadata(False)
    graph_label = f"{cluster_key}_{gas_key}"
    maxtry = max(1, int(config.exploration.maxtry))
    nfib = max(1, int(config.exploration.nfibonacci))
    rng_seed = config.exploration.rng_seed
    rng = (
        np.random.default_rng(derive_attempt_seed(rng_seed, graph_label, 0))
        if rng_seed is not None
        else np.random.default_rng()
    )
    ads_cfg = getattr(config, "adsorption", None)
    sub_cfg = getattr(config, "substrate", None)

    if isinstance(cluster, System):
        max_sites = max(12, min(20, maxtry))
        unique_cores = _resolve_system_adsorption_cores(
            config,
            cluster,
            ads_cfg=ads_cfg,
            rng=rng,
            max_sites=max_sites,
        )
    elif core_overrides:
        unique_cores = [np.asarray(c, dtype=int) for c in core_overrides]
    else:
        assert cluster.ncore > 0, "graph must have core"
        unique_cores = [np.unique(cluster.idx_core)]

    if not unique_cores:
        return []

    cfg_mpc = (
        max(1, int(getattr(ads_cfg, "max_per_core", 8)))
        if ads_cfg is not None
        else 8
    )
    if len(unique_cores) * cfg_mpc >= maxtry:
        per_core = cfg_mpc
    else:
        per_core = min(
            max(cfg_mpc * 2, 12),
            max(2, math.ceil((maxtry * 1.25) / len(unique_cores))),
        )
    gas_nums = np.asarray(gas.numbers, dtype=int)
    pose_list = generate_adsorption_candidates(
        cluster,
        unique_cores,
        gas,
        max_per_core=per_core,
        nfibonacci=nfib,
        filter_scale=(
            float(getattr(ads_cfg, "filter_scale", 0.85))
            if ads_cfg is not None
            else 0.85
        ),
        ladder=(
            str(getattr(ads_cfg, "ladder", "L2"))
            if ads_cfg is not None
            else None
        ),
        use_rotamers=(
            bool(getattr(ads_cfg, "use_rotamers", True))
            if ads_cfg is not None
            else False
        ),
        max_rotamers=(
            int(getattr(ads_cfg, "max_rotamers", 16))
            if ads_cfg is not None
            else 16
        ),
        max_strain=(
            getattr(ads_cfg, "max_strain", None)
            if ads_cfg is not None
            else None
        ),
        dedup_method=(
            str(getattr(ads_cfg, "dedup_method", "local_bliss"))
            if ads_cfg is not None
            else "local_bliss"
        ),
        exclude_adsorbate_atoms=(
            bool(getattr(ads_cfg, "exclude_adsorbate_atoms", True))
            if ads_cfg is not None
            else True
        ),
        n_clean_substrate=(
            getattr(sub_cfg, "n_clean_substrate", None)
            if sub_cfg is not None
            else None
        ),
        parse_bonds=config.bonds,  # type: ignore[arg-type]
    )

    if not pose_list:
        return []
    if len(pose_list) > maxtry:
        tail = rng.choice(
            np.arange(1, len(pose_list), dtype=int),
            size=max(0, maxtry - 1),
            replace=False,
        )
        rng.shuffle(tail)
        selected_idxs = np.append([0], tail)
    else:
        tail = np.arange(1, len(pose_list), dtype=int)
        rng.shuffle(tail)
        selected_idxs = np.append([0], tail)

    return [
        AdsWorkItem(
            cluster_key=cluster_key,
            gas_key=gas_key,
            graph_label=graph_label,
            cluster=cluster,
            gas=gas,
            adsorbate_atoms=Atoms(
                numbers=gas_nums.copy(),
                positions=pose_list[int(irun)],
            ),
            for_system=for_system,
            irun=int(irun),
        )
        for irun in selected_idxs
    ]


def build_audit_record_for_dimer(
    result: HelperDimerResult,
    *,
    outcome: AttemptOutcome,
    event_hash: str = "",
    is_late: bool = False,
) -> AttemptAuditRecord:
    """Create a structured audit record for one dimer attempt."""
    did = result.dir_id
    return AttemptAuditRecord(
        attempt_id=f"dimer:{result.for_cluster}:{did}",
        kind="dimer",
        cluster_key=result.for_cluster,
        outcome=outcome,
        for_system=result.for_system,
        dir_id=did,
        batch_id=result.batch_id,
        seed=result.seed,
        strategy=result.strategy,
        event_hash=event_hash,
        is_late=is_late,
        audit_no_ip_sps=result.audit_no_ip_sps,
        early_angle_deg=result.early_angle_deg,
        cost_time=float(result.cost_time or 0.0),
        n_force_calls=int(result.n_force_calls),
        message=result.message if outcome == "fail" else "",
    )


def build_audit_record_for_adsorption(
    result: HelperAdsorptionResult,
    *,
    irun: int,
    outcome: AttemptOutcome,
    event_hash: str = "",
) -> AttemptAuditRecord:
    """Create a structured audit record for one adsorption attempt."""
    return AttemptAuditRecord(
        attempt_id=f"adsorption:{result.for_cluster}_{result.for_gas}:{irun}",
        kind="adsorption",
        cluster_key=result.for_cluster,
        outcome=outcome,
        for_system=result.for_system,
        for_gas=result.for_gas,
        dir_id=irun,
        event_hash=event_hash,
        cost_time=float(result.cost_time or 0.0),
        message=result.message if outcome == "fail" else "",
    )


def build_audit_record_for_neb(
    result: HelperNebResult,
    *,
    outcome: AttemptOutcome,
    event_hash: str = "",
) -> AttemptAuditRecord:
    """Create a structured audit record for one bulk NEB attempt."""
    return AttemptAuditRecord(
        attempt_id=f"bulk:{result.for_cluster}:{result.candidate_key}",
        kind="bulk",
        cluster_key=result.for_cluster,
        outcome=outcome,
        for_system=result.for_system,
        event_hash=event_hash,
        cost_time=float(result.cost_time or 0.0),
        message=result.message if outcome == "fail" else "",
    )


class GlobalExplorationScheduler:
    """Pipelined global work scheduler shared across clusters and systems.

    Priority order:
    1. Pending cluster optimizations (unblocks downstream exploration ASAP).
    2. Fair round-robin across bulk NEB, adsorption, and active surface dimer
       clusters so no single cluster monopolizes workers.
    """

    def __init__(
        self,
        config: Config,
        *,
        max_inflight_per_cluster: int | None = None,
        pool_size: int | None = None,
        profile: Literal["otfkmc", "rxngen"] | None = None,
    ) -> None:
        self.config = config
        self.max_inflight_per_cluster = max_inflight_per_cluster
        self.pool_size = (
            max(1, int(pool_size)) if pool_size is not None else None
        )
        if profile is None:
            rt = str(getattr(config, "run_type", "otfkmc")).lower()
            self.profile: Literal["otfkmc", "rxngen"] = (
                "rxngen" if rt == "rxngen" else "otfkmc"
            )
        else:
            self.profile = profile
        self.opt_queue: deque[OptWorkItem] = deque()
        self.bulk_queue: deque[BulkWorkItem] = deque()
        self.ads_queue: deque[AdsWorkItem] = deque()
        self.dimer_states: dict[str, ClusterPrefixState] = {}
        self._dimer_rr: deque[str] = deque()
        self._stream_turn: int = 0
        # Track remaining adsorption tasks per `cluster_gas` label so we mark
        # exploration done only once all candidates for that pair finish.
        self.ads_remaining: dict[str, int] = {}
        self.ads_completed_any: set[str] = set()
        self._seen_bulk_clusters: set[str] = set()
        self._seen_ads_pairs: set[str] = set()

    def enqueue_optimization(self, item: OptWorkItem) -> None:
        """Add an unoptimized cluster to the priority optimization queue."""
        self.opt_queue.append(item)

    def sort_optimizations_lpt(self) -> None:
        """Order pending cluster optimizations heaviest-first (LPT)."""
        if len(self.opt_queue) > 1:
            ordered = sorted(
                self.opt_queue,
                key=lambda it: (
                    -cluster_work_weight(it.cluster)[0],
                    -cluster_work_weight(it.cluster)[1],
                    it.cluster_key,
                ),
            )
            self.opt_queue = deque(ordered)

    def sort_work_queues_lpt(self) -> None:
        """Order pending bulk & adsorption queues heaviest-cluster-first (LPT).

        Uses Python's stable Timsort so deterministic intra-cluster candidate
        order (e.g. ``irun`` sequence) is preserved verbatim.
        """
        if len(self.bulk_queue) > 1:
            self.bulk_queue = deque(
                sorted(
                    self.bulk_queue,
                    key=lambda it: (
                        -cluster_work_weight(it.cluster)[0],
                        -cluster_work_weight(it.cluster)[1],
                    ),
                )
            )
        if len(self.ads_queue) > 1:
            self.ads_queue = deque(
                sorted(
                    self.ads_queue,
                    key=lambda it: (
                        -cluster_work_weight(it.cluster)[0],
                        -cluster_work_weight(it.cluster)[1],
                    ),
                )
            )

    def enqueue_bulk(
        self,
        cluster: Cluster | System,
        *,
        explored_bulk: set[str],
        for_system: str,
        core_overrides: list[np.ndarray] | None = None,
    ) -> int:
        """Enqueue unexplored Voronoi NEB candidates for a bulk target."""
        ck = cluster.get_key_for_metadata(False)
        if ck in self._seen_bulk_clusters:
            return 0
        self._seen_bulk_clusters.add(ck)
        specs = build_bulk_specs(
            cluster,
            explored_bulk,
            config=self.config,
            core_overrides=core_overrides,
        )
        for key, atom_idx, inter_pos, final_pos in specs:
            self.bulk_queue.append(
                BulkWorkItem(
                    cluster_key=ck,
                    cluster=cluster,
                    candidate_key=key,
                    for_system=for_system,
                    atom_index=atom_idx,
                    inter_pos=inter_pos,
                    final_pos=final_pos,
                )
            )
        return len(specs)

    def enqueue_adsorption(
        self,
        cluster: Cluster | System,
        gas: Gas,
        *,
        finished_adsorptions: set[str],
        for_system: str,
        core_overrides: list[np.ndarray] | None = None,
    ) -> int:
        """Enqueue adsorption candidates for one ``(cluster, gas)`` pair."""
        ck = cluster.get_key_for_metadata(False)
        gk = gas.get_key_for_metadata(False)
        label = f"{ck}_{gk}"
        if label in finished_adsorptions or label in self._seen_ads_pairs:
            return 0
        self._seen_ads_pairs.add(label)
        items = build_adsorption_items(
            self.config,
            cluster,
            gas,
            for_system=for_system,
            core_overrides=core_overrides,
        )
        if not items:
            return 0
        self.ads_remaining[label] = len(items)
        self.ads_queue.extend(items)
        return len(items)

    def register_surface_cluster(
        self,
        cluster: Cluster | System,
        *,
        for_system: str,
        start_dir_id: int = 0,
        ip_sps_disabled: bool = False,
        pre_ts_vib_disabled: bool = False,
        min_ea_ev: float | None = None,
        min_dir_id: int = 0,
    ) -> bool:
        """Register a surface cluster for dimer exploration (deduplicated)."""
        ck = cluster.get_key_for_metadata(False)
        if ck in self.dimer_states:
            return False
        # Clean fully-fixed rigid substrates have 0 free DOFs for dimer search
        # (adsorption channels still run normally).
        from rxnetgen.runner.common._substrate import (
            is_fully_fixed_clean_substrate,
            resolve_substrate_policy,
        )

        if is_fully_fixed_clean_substrate(
            cluster, policy=resolve_substrate_policy(self.config)
        ) or (
            hasattr(cluster, "natoms")
            and int(np.count_nonzero(compute_dimer_mask(cluster))) == 0
        ):
            return False
        expl = self.config.exploration
        state = ClusterPrefixState(
            cluster_key=ck,
            cluster=cluster,
            for_system=for_system,
            maxtry=int(expl.maxtry),
            batch_size=int(expl.batch_size),
            rng_seed=expl.rng_seed,
            seed_strategy=str(expl.seed_strategy),
            thetacutoff=float(expl.thetacutoff),
            ip_sps_disabled=ip_sps_disabled,
            ip_sps_audit_stride=int(expl.ip_sps_audit_stride),
            ip_sps_auto_halve=bool(expl.ip_sps_auto_halve),
            ip_sps_epoch_lag=bool(getattr(expl, "ip_sps_epoch_lag", True)),
            max_speculation_window=int(
                getattr(expl, "max_speculation_window", 32)
            ),
            skip_ts_vib_on_known_sp=bool(
                getattr(expl, "skip_ts_vib_on_known_sp", False)
            ),
            pre_ts_vib_disabled=pre_ts_vib_disabled,
            start_dir_id=start_dir_id,
            min_ea_ev=min_ea_ev,
            min_dir_id=min_dir_id,
        )
        self.dimer_states[ck] = state
        if not state.stopped:
            # LPT placement: place heavier newly registered clusters ahead of
            # lighter ones in the round-robin ring to avoid tail stragglers.
            placed = False
            rr_list = list(self._dimer_rr)
            for idx, existing_ck in enumerate(rr_list):
                if state.weight > self.dimer_states[existing_ck].weight:
                    rr_list.insert(idx, ck)
                    placed = True
                    break
            if not placed:
                rr_list.append(ck)
            self._dimer_rr = deque(rr_list)
        return True

    def mark_adsorption_item_done(
        self,
        graph_label: str,
        *,
        had_valid_execution: bool = True,
    ) -> bool:
        """Decrement remaining count; return True when pair is ready to mark."""
        if had_valid_execution:
            self.ads_completed_any.add(graph_label)
        rem = self.ads_remaining.get(graph_label, 0) - 1
        if rem <= 0:
            self.ads_remaining.pop(graph_label, None)
            return graph_label in self.ads_completed_any
        self.ads_remaining[graph_label] = rem
        return False

    def _active_dimer_count(self) -> int:
        return sum(
            1
            for st in self.dimer_states.values()
            if not st.stopped and st.next_issue_dir_id < st.maxtry
        )

    def _effective_dimer_cap(
        self,
        state: ClusterPrefixState,
        n_active: int,
    ) -> int | None:
        base_cap = self.max_inflight_per_cluster
        if base_cap is None or self.pool_size is None:
            return base_cap
        if state.uses_frozen_sps and not state.ip_sps_epoch_lag:
            return base_cap
        fair_share = math.ceil(self.pool_size / max(1, n_active))
        spec_cap = (
            state.max_speculation_window
            if state.max_speculation_window > 0
            else 2 * state.batch_size
        )
        # Differentiated scheduling profiles:
        # - rxngen (multi-state frontier breadth): eliminate speculative waste
        #   by capping each active cluster at max(1, min(batch_size, ceil(P/n)))
        #   so every worker stays pinned to distinct clusters/systems.
        # - otfkmc (single-state low-latency depth): dynamically expand window
        #   up to full pool_size when n_active < P so all workers saturate the
        #   active state.
        if self.profile == "rxngen" and n_active > 1:
            return max(1, min(state.batch_size, fair_share))
        if self.profile == "otfkmc" and n_active < self.pool_size:
            if state.uses_frozen_sps and state.ip_sps_epoch_lag:
                return min(
                    self.pool_size,
                    max(spec_cap, 2 * state.batch_size),
                    max(base_cap, fair_share),
                )
            return min(
                self.pool_size,
                max(spec_cap, base_cap, fair_share),
            )
        if state.uses_frozen_sps and state.ip_sps_epoch_lag:
            return min(
                self.pool_size,
                spec_cap,
                max(base_cap, min(fair_share, 2 * state.batch_size)),
            )
        if str(self.config.exploration.stopping_rule).lower() == "fixed_budget":
            return min(self.pool_size, spec_cap, max(base_cap, fair_share))
        max_spec = min(spec_cap, max(base_cap, 2 * state.batch_size))
        return min(self.pool_size, max(base_cap, min(fair_share, max_spec)))

    def _pop_dimer_work(
        self,
        *,
        exclude_clusters: set[str] | None = None,
    ) -> DimerWorkItem | None:
        n = len(self._dimer_rr)
        if n == 0:
            return None
        n_active = self._active_dimer_count()
        for _ in range(n):
            ck = self._dimer_rr.popleft()
            state = self.dimer_states[ck]
            if state.stopped:
                continue
            self._dimer_rr.append(ck)
            if exclude_clusters and ck in exclude_clusters:
                continue
            cap = self._effective_dimer_cap(state, n_active)
            if state.can_issue(max_inflight_per_cluster=cap):
                spec = state.issue_next()
                return DimerWorkItem(
                    cluster_key=ck,
                    cluster=state.cluster,
                    spec=spec,
                )
        return None

    def pop_next_work(
        self,
        *,
        exclude_dimer_clusters: set[str] | None = None,
    ) -> WorkItem | None:
        """Pop the next highest-priority work item for an idle worker."""
        if self.opt_queue:
            return self.opt_queue.popleft()
        # Fair rotation across bulk, adsorption, and dimer streams.
        streams = ("dimer", "adsorption", "bulk")
        for offset in range(len(streams)):
            name = streams[(self._stream_turn + offset) % len(streams)]
            item: WorkItem | None = None
            if name == "dimer":
                item = self._pop_dimer_work(
                    exclude_clusters=exclude_dimer_clusters
                )
            elif name == "adsorption" and self.ads_queue:
                item = self.ads_queue.popleft()
            elif name == "bulk" and self.bulk_queue:
                item = self.bulk_queue.popleft()
            if item is not None:
                self._stream_turn = (self._stream_turn + offset + 1) % len(
                    streams
                )
                return item
        return None

    def has_issuable_work(self) -> bool:
        """Return True if at least one work item can be dispatched now."""
        if self.opt_queue or self.bulk_queue or self.ads_queue:
            return True
        n_active = self._active_dimer_count()
        return any(
            st.can_issue(
                max_inflight_per_cluster=self._effective_dimer_cap(st, n_active)
            )
            for st in self.dimer_states.values()
        )
