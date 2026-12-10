"""Backend-agnostic exploration orchestrator with sliding window & prefix state.

Shared between local runners (``serial`` / ``multiprocessing``) and the Ray
actor-pool runner so both execute the same deterministic prefix settlement,
isolated per-kind accounting, and cross-cluster/cross-system pipelining.
"""

from __future__ import annotations

from collections import deque
import dataclasses as dc
import math
from typing import Literal

import numpy as np
from ase import Atoms
from graphatoms.system import Cluster, Gas

from rxnetgen.config import Config
from rxnetgen.network._attempt import (
    AttemptAuditRecord,
    AttemptOutcome,
    AttemptSpec,
    derive_attempt_seed,
)
from rxnetgen.runner.common._helper_tasks import (
    HelperAdsorptionResult,
    HelperDimerResult,
    HelperNebResult,
)
from rxnetgen.utils.adsorption import Helper as AdsorptionHelper
from rxnetgen.utils.aseqhull import get_voronoi_candidates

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
    """One cluster optimization job."""

    cluster_key: str
    cluster: Cluster
    labels: list[tuple[str, tuple[bool, int, str]]]
    kind: Literal["opt"] = "opt"


@dc.dataclass
class BulkWorkItem:
    """One bulk Voronoi-edge NEB job."""

    cluster_key: str
    cluster: Cluster
    candidate_key: str
    intermediate_atoms: Atoms
    final_atoms: Atoms
    for_system: str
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
    cluster: Cluster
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
    cluster: Cluster
    spec: AttemptSpec
    kind: Literal["dimer"] = "dimer"


WorkItem = OptWorkItem | BulkWorkItem | AdsWorkItem | DimerWorkItem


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
        cluster: Cluster,
        for_system: str,
        maxtry: int,
        batch_size: int,
        rng_seed: int | None,
        seed_strategy: str,
        thetacutoff: float,
        ip_sps_disabled: bool = False,
        ip_sps_audit_stride: int = 16,
        ip_sps_auto_halve: bool = False,
        skip_ts_vib_on_known_sp: bool = False,
        pre_ts_vib_disabled: bool = False,
        start_dir_id: int = 0,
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
        self.skip_ts_vib_on_known_sp = bool(skip_ts_vib_on_known_sp)
        self.pre_ts_vib_disabled = bool(pre_ts_vib_disabled)

        self.next_issue_dir_id: int = max(0, int(start_dir_id))
        self.next_commit_dir_id: int = max(0, int(start_dir_id))
        self.completed_buffer: dict[int, HelperDimerResult] = {}
        self.inflight: int = 0
        self.stopped: bool = self.next_issue_dir_id >= self.maxtry
        self.stop_dir_id: int | None = (
            self.maxtry - 1 if self.stopped and self.maxtry > 0 else None
        )
        self.batch_new_counter: int = 0
        self.batch_committed_counter: int = 0
        self.awaiting_batch_close: bool = False
        self.weight: tuple[int, int] = cluster_work_weight(cluster)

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
        # When IP-SPS or pre-TS-vib dedup is enabled, freeze Known-SPs per
        # batch: wait for the current batch to finish committing (and its
        # actor close_batch snapshot to arrive) before issuing the next batch.
        if self.uses_frozen_sps:
            if self.awaiting_batch_close:
                return False
            if self.next_issue_dir_id >= self._current_commit_batch_end():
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
        eff_theta = -1.0 if self.ip_sps_disabled else self.effective_thetacutoff
        return AttemptSpec(
            cluster_key=self.cluster_key,
            dir_id=dir_id,
            batch_id=batch_id,
            seed=seed,
            strategy=self.seed_strategy,
            audit_no_ip_sps=audit_no_ip_sps,
            effective_thetacutoff=eff_theta,
            pre_ts_vib_disabled=self.pre_ts_vib_disabled,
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

    def maybe_halve_thetacutoff(self, *, new_in_batch: int) -> bool:
        """Apply Hayakawa 2021 self-consistent theta_cut halving if enabled.

        Returns True when ``effective_thetacutoff`` was halved (indicating that
        stopping should be deferred for at least one more batch).
        """
        if (
            new_in_batch == 0
            and self.ip_sps_auto_halve
            and not self.ip_sps_disabled
            and self.effective_thetacutoff > 2.0
        ):
            self.effective_thetacutoff = max(
                2.0, self.effective_thetacutoff * 0.5
            )
            return True
        return False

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


def build_bulk_candidates(
    cluster: Cluster,
    explored_bulk: set[str],
) -> list[tuple[str, Atoms, Atoms]]:
    """Return unexplored Voronoi NEB candidates for one bulk cluster."""
    cluster_key = cluster.get_key_for_metadata(False)
    atoms = cluster.to_ase(
        exclude_bond_attibutes=True,
        exclude_energetics=True,
    ).copy()
    candidates: list[tuple[str, Atoms, Atoms]] = []
    for index in np.unique(cluster.idx_core):
        for key, inter, final in get_voronoi_candidates(atoms, int(index)):
            if f"{cluster_key}@{key}" in explored_bulk:
                continue
            candidates.append((key, inter, final))
    return candidates


def build_adsorption_items(
    config: Config,
    cluster: Cluster,
    gas: Gas,
    *,
    for_system: str,
) -> list[AdsWorkItem]:
    """Generate the adsorption candidates for one ``(cluster, gas)`` pair."""
    cluster_key = cluster.get_key_for_metadata(False)
    gas_key = gas.get_key_for_metadata(False)
    graph_label = f"{cluster_key}_{gas_key}"
    assert cluster.ncore > 0, "graph must have core"
    adsorption_helper = AdsorptionHelper(
        atoms=cluster.to_ase(
            exclude_bond_attibutes=True,
            exclude_energetics=True,
        ).copy(),
        adsorbate=gas,
        core=np.unique(cluster.idx_core),
        nfibonacci=int(config.exploration.nfibonacci),
        distance_lst=np.arange(
            config.exploration.min_distance,
            config.exploration.max_distance,
            config.exploration.step_distance,
        ),
        use_direct=True,
        use_raw=True,
    )
    maxtry = int(config.exploration.maxtry)
    lst = np.arange(1, adsorption_helper.nrun).astype(int)
    rng_seed = config.exploration.rng_seed
    rng = (
        np.random.default_rng(derive_attempt_seed(rng_seed, graph_label, 0))
        if rng_seed is not None
        else np.random.default_rng()
    )
    if adsorption_helper.nrun > maxtry:
        lst = rng.choice(lst, size=maxtry - 1, replace=False)
    rng.shuffle(lst)
    lst = np.append([0], lst)
    n_base = cluster.natoms
    items: list[AdsWorkItem] = []
    for irun in lst:
        cand = adsorption_helper(irun=int(irun))
        ads_only = Atoms(
            numbers=cand.numbers[n_base:].copy(),
            positions=cand.positions[n_base:].copy(),
        )
        items.append(
            AdsWorkItem(
                cluster_key=cluster_key,
                gas_key=gas_key,
                graph_label=graph_label,
                cluster=cluster,
                gas=gas,
                adsorbate_atoms=ads_only,
                for_system=for_system,
                irun=int(irun),
            )
        )
    return items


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
    ) -> None:
        self.config = config
        self.max_inflight_per_cluster = max_inflight_per_cluster
        self.pool_size = (
            max(1, int(pool_size)) if pool_size is not None else None
        )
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

    def enqueue_bulk(
        self,
        cluster: Cluster,
        *,
        explored_bulk: set[str],
        for_system: str,
    ) -> int:
        """Enqueue unexplored Voronoi NEB candidates for a bulk cluster."""
        ck = cluster.get_key_for_metadata(False)
        if ck in self._seen_bulk_clusters:
            return 0
        self._seen_bulk_clusters.add(ck)
        cands = build_bulk_candidates(cluster, explored_bulk)
        for key, inter, final in cands:
            self.bulk_queue.append(
                BulkWorkItem(
                    cluster_key=ck,
                    cluster=cluster,
                    candidate_key=key,
                    intermediate_atoms=inter,
                    final_atoms=final,
                    for_system=for_system,
                )
            )
        return len(cands)

    def enqueue_adsorption(
        self,
        cluster: Cluster,
        gas: Gas,
        *,
        finished_adsorptions: set[str],
        for_system: str,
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
        )
        if not items:
            return 0
        self.ads_remaining[label] = len(items)
        self.ads_queue.extend(items)
        return len(items)

    def register_surface_cluster(
        self,
        cluster: Cluster,
        *,
        for_system: str,
        start_dir_id: int = 0,
        ip_sps_disabled: bool = False,
        pre_ts_vib_disabled: bool = False,
    ) -> bool:
        """Register a surface cluster for dimer exploration (deduplicated)."""
        ck = cluster.get_key_for_metadata(False)
        if ck in self.dimer_states:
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
            skip_ts_vib_on_known_sp=bool(
                getattr(expl, "skip_ts_vib_on_known_sp", False)
            ),
            pre_ts_vib_disabled=pre_ts_vib_disabled,
            start_dir_id=start_dir_id,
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
        if base_cap is None or self.pool_size is None or state.uses_frozen_sps:
            return base_cap
        fair_share = math.ceil(self.pool_size / max(1, n_active))
        if str(self.config.exploration.stopping_rule).lower() == "fixed_budget":
            return min(self.pool_size, max(base_cap, fair_share))
        # Allow work-stealing across remaining active clusters while bounding
        # tail speculation to at most two batches per cluster.
        max_spec = max(base_cap, 2 * state.batch_size)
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
