"""Persistent Ray compute-worker actor pool and stateless dispatcher.

Each compute worker actor keeps the ASE/MLIP calculator warm inside its process
(via ``get_calculator``), holds no reference to ``RayNetworkActor``, and never
reads or writes network storage directly.
"""

from __future__ import annotations

from collections import OrderedDict, deque
from collections.abc import Mapping
import dataclasses as dc
from typing import Any

import numpy as np
import ray
from ase import Atoms
from graphatoms.system import Cluster, Gas, SysGraph, System

from rxnetgen.config import Config
from rxnetgen.network._attempt import AttemptSpec, KnownEventFingerprint
from rxnetgen.parallel._base import pin_worker_threads
from rxnetgen.parallel._ray import ray_wait_ready
from rxnetgen.reaction import ApplyPayload, EventBase, EventInfo
from rxnetgen.runner.common._helper import (
    compute_apply_chunk,
    compute_match,
    compute_match_unique_chunk,
    get_calculator,
)
from rxnetgen.runner.common._recycling import (
    RecycleResult,
    compute_recycle_event,
)
from rxnetgen.runner.common._helper_tasks import (
    HelperAdsorptionResult,
    HelperDimerResult,
    HelperNebResult,
    HelperOptimizationResult,
    compute_adsorption,
    compute_dimer,
    compute_neb,
    compute_optimization,
)
import contextlib

__all__ = [
    "ComputePoolProtocol",
    "RayComputeWorkerPool",
    "StatelessRayDispatcher",
    "compute_pool_size",
    "create_compute_pool",
]

_CACHE_SENTINEL = "__RXNETGEN_WORKER_CACHE__"
_WORKER_LRU_MAX = 64
_DRIVER_LRU_MAX = 48
_WORKER_SYSTEM_LRU_MAX = 8
_DRIVER_SYSTEM_LRU_MAX = 4

# Method -> (positional slot specs, keyword slot specs, primary affinity pos)
# Each slot spec is ``(slot_name, is_latest_slot)``:
# * ``is_latest_slot=True``: single-slot latest-version cache for large dicts
#   (known_events, gas_cache, pattern_store, event_store, tolerance_store) so
#   superseded snapshots are freed immediately.
# * ``is_latest_slot=False``: bounded LRU cache for per-entity objects
#   (cluster, gas, known_sps, soft_modes, system).
_METHOD_CACHE_SPEC: dict[
    str,
    tuple[
        dict[int, tuple[str, bool]],
        dict[str, tuple[str, bool]],
        int | None,
    ],
] = {
    "run_dimer": (
        {0: ("cluster", False)},
        {
            "known_events": ("known_events", True),
            "known_sps": ("known_sps", False),
            "soft_modes": ("soft_modes", False),
            "gas_cache": ("gas_cache", True),
        },
        0,
    ),
    "run_adsorption": (
        {0: ("gas", False), 1: ("cluster", False)},
        {"known_events": ("known_events", True)},
        1,
    ),
    "run_neb": (
        {0: ("cluster", False)},
        {},
        0,
    ),
    "run_match_chunk": (
        {0: ("system", False), 2: ("pattern_store", True)},
        {},
        0,
    ),
    "run_match_unique_chunk": (
        {0: ("system", False), 2: ("pattern_store", True)},
        {},
        0,
    ),
    "run_apply_chunk": (
        {
            0: ("system", False),
            2: ("event_store", True),
            3: ("tolerance_store", True),
        },
        {},
        0,
    ),
    "run_recycle_event": (
        {0: ("system", False)},
        {},
        0,
    ),
}


@dc.dataclass
class _WorkerSlotCache:
    """Driver-side mirror of objects currently cached in one compute worker."""

    lru_refs: OrderedDict[str, str] = dc.field(default_factory=OrderedDict)
    latest_slots: dict[str, str] = dc.field(default_factory=dict)

    def apply_updates(
        self,
        updates: list[tuple[str, str, bool]],
    ) -> None:
        for slot_name, ref_id, is_latest in updates:
            if is_latest:
                self.latest_slots[slot_name] = ref_id
            else:
                self.lru_refs[ref_id] = slot_name
                self.lru_refs.move_to_end(ref_id)
                if slot_name == "system":
                    sys_ids = [
                        k for k, s in self.lru_refs.items() if s == "system"
                    ]
                    while len(sys_ids) > _DRIVER_SYSTEM_LRU_MAX:
                        self.lru_refs.pop(sys_ids.pop(0), None)
                while len(self.lru_refs) > _DRIVER_LRU_MAX:
                    self.lru_refs.popitem(last=False)


def _run_match_chunk_impl(
    config: Config,
    system: System,
    chunk_specs: list[tuple[str, bool, str, float]],
    pattern_store: Mapping[str, SysGraph],
) -> list[tuple[str, bool, np.ndarray | None]]:
    results: list[tuple[str, bool, np.ndarray | None]] = []
    for rxn_key, is_forward, pattern_key, tolerance in chunk_specs:
        pattern = pattern_store[pattern_key]
        results.append(
            compute_match(
                config=config,
                system=system,
                rxn_is_forward=is_forward,
                rxn_key=rxn_key,
                pattern=pattern,
                tolerance=tolerance,
            )
        )
    return results


def _run_match_unique_chunk_impl(
    config: Config,
    system: System,
    unique_specs: list[tuple[str, float]],
    pattern_store: Mapping[str, SysGraph],
) -> list[tuple[str, float, np.ndarray | None]]:
    return compute_match_unique_chunk(
        config=config,
        system=system,
        unique_specs=unique_specs,
        pattern_store=pattern_store,
    )


def _run_apply_chunk_impl(
    config: Config,
    system: System | Atoms,
    chunk_specs: list[tuple[str, bool, np.ndarray | None]],
    event_store: Mapping[str, EventBase | ApplyPayload],
    tolerance_store: Mapping[str, float],
    *,
    raise_when_fail: bool = False,
    parse_new_system: bool = False,
) -> list[tuple[str, bool, Atoms | System | str, float]]:
    return compute_apply_chunk(
        config=config,
        system=system,
        chunk_specs=chunk_specs,
        event_store=event_store,
        tolerance_store=tolerance_store,
        raise_when_fail=raise_when_fail,
        parse_new_system=parse_new_system,
    )


@ray.remote
class _RayComputeWorker:
    """Persistent pure-compute Ray actor that keeps calculators warm."""

    def __init__(self, config: Config) -> None:
        self._config = config
        self._lru_cache: OrderedDict[str, tuple[str, Any]] = OrderedDict()
        self._latest_slots: dict[str, tuple[str, Any]] = {}
        if bool(getattr(config, "pin_worker_threads", True)):
            ncpus = max(1, int(getattr(config, "parallel_ncpus_for_tasks", 1)))
            pin_worker_threads(ncpus)
        # Eagerly warm the per-process calculator cache when possible.
        with contextlib.suppress(Exception):
            get_calculator(config)

    def _resolve_arg(
        self,
        name: str,
        val: Any,
        cache_put: dict[str, tuple[str, bool]] | None,
    ) -> Any:
        if (
            isinstance(val, tuple)
            and len(val) == 3
            and val[0] == _CACHE_SENTINEL
        ):
            _, slot_name, ref_id = val
            if slot_name is not None:
                cached_id, obj = self._latest_slots[slot_name]
                if cached_id != ref_id:
                    raise KeyError(
                        f"Stale worker cache slot {slot_name!r}: "
                        f"{cached_id} != {ref_id}"
                    )
                return obj
            _, obj = self._lru_cache[ref_id]
            self._lru_cache.move_to_end(ref_id)
            return obj
        if cache_put and name in cache_put:
            ref_id, is_latest = cache_put[name]
            if is_latest:
                self._latest_slots[name] = (ref_id, val)
            else:
                self._lru_cache[ref_id] = (name, val)
                self._lru_cache.move_to_end(ref_id)
                if name == "system":
                    sys_ids = [
                        k
                        for k, (s_name, _) in self._lru_cache.items()
                        if s_name == "system"
                    ]
                    while len(sys_ids) > _WORKER_SYSTEM_LRU_MAX:
                        self._lru_cache.pop(sys_ids.pop(0), None)
                while len(self._lru_cache) > _WORKER_LRU_MAX:
                    self._lru_cache.popitem(last=False)
        return val

    def run_optimization(
        self,
        graph: Cluster | Gas | System,
        graph_label: str,
        *,
        allow_hash_change: bool = False,
        allow_not_connected: bool = False,
        run_vibration: bool = True,
        deep_copy: bool = True,
    ) -> HelperOptimizationResult:
        return compute_optimization(
            config=self._config,
            graph=graph,
            graph_label=graph_label,
            allow_hash_change=allow_hash_change,
            allow_not_connected=allow_not_connected,
            run_vibration=run_vibration,
            deep_copy=deep_copy,
        )

    def run_dimer(
        self,
        cluster: Cluster | System | Any,
        cluster_key: str,
        *,
        attempt_spec: AttemptSpec | None = None,
        known_events: Mapping[str, KnownEventFingerprint] | Any | None = None,
        known_sps: tuple[list[str], np.ndarray, np.ndarray | None]
        | Any
        | None = None,
        soft_modes: np.ndarray | Any | None = None,
        gas_cache: Mapping[str, Gas] | Any | None = None,
        for_system: str = "",
        allow_fixed_bonds_change: bool = False,
        allow_desorption: bool | str = "all",
        allow_metal_element_in_gas: bool = False,
        deep_copy: bool = True,
        _cache_put: dict[str, tuple[str, bool]] | None = None,
    ) -> HelperDimerResult:
        cluster = self._resolve_arg("cluster", cluster, _cache_put)
        known_events = self._resolve_arg(
            "known_events", known_events, _cache_put
        )
        known_sps = self._resolve_arg("known_sps", known_sps, _cache_put)
        soft_modes = self._resolve_arg("soft_modes", soft_modes, _cache_put)
        gas_cache = self._resolve_arg("gas_cache", gas_cache, _cache_put)
        return compute_dimer(
            config=self._config,
            cluster=cluster,
            cluster_key=cluster_key,
            attempt_spec=attempt_spec,
            known_events=known_events,
            known_sps=known_sps,
            soft_modes=soft_modes,
            gas_cache=gas_cache,
            for_system=for_system,
            allow_fixed_bonds_change=allow_fixed_bonds_change,
            allow_desorption=allow_desorption,  # type: ignore[arg-type]
            allow_metal_element_in_gas=allow_metal_element_in_gas,
            simplify_in_worker=True,
            deep_copy=deep_copy,
        )

    def run_adsorption(
        self,
        gas: Gas | Any,
        graph: Cluster | System | Any,
        cluster_key: str,
        gas_key: str,
        *,
        initial_atoms: Atoms | None = None,
        adsorbate_atoms: Atoms | None = None,
        for_system: str = "",
        known_events: Mapping[str, KnownEventFingerprint] | Any | None = None,
        allow_fixed_atoms_adsorption: bool = False,
        deep_copy: bool = True,
        irun: int = 0,
        _cache_put: dict[str, tuple[str, bool]] | None = None,
    ) -> HelperAdsorptionResult:
        gas = self._resolve_arg("gas", gas, _cache_put)
        graph = self._resolve_arg("cluster", graph, _cache_put)
        known_events = self._resolve_arg(
            "known_events", known_events, _cache_put
        )
        return compute_adsorption(
            gas=gas,
            config=self._config,
            graph=graph,
            cluster_key=cluster_key,
            gas_key=gas_key,
            initial_atoms=initial_atoms,
            adsorbate_atoms=adsorbate_atoms,
            for_system=for_system,
            known_events=known_events,
            allow_fixed_atoms_adsorption=allow_fixed_atoms_adsorption,
            simplify_in_worker=True,
            deep_copy=deep_copy,
            irun=irun,
        )

    def run_neb(
        self,
        cluster: Cluster | System | Any,
        cluster_key: str,
        intermediate_atoms: Atoms | None = None,
        final_atoms: Atoms | None = None,
        *,
        atom_index: int | None = None,
        inter_pos: tuple[float, float, float] | None = None,
        final_pos: tuple[float, float, float] | None = None,
        candidate_key: str = "",
        for_system: str = "",
        allow_fixed_bonds_change: bool = False,
        nimages: int = 5,
        deep_copy: bool = True,
        _cache_put: dict[str, tuple[str, bool]] | None = None,
    ) -> HelperNebResult:
        cluster = self._resolve_arg("cluster", cluster, _cache_put)
        return compute_neb(
            config=self._config,
            cluster=cluster,
            cluster_key=cluster_key,
            intermediate_atoms=intermediate_atoms,
            final_atoms=final_atoms,
            atom_index=atom_index,
            inter_pos=inter_pos,
            final_pos=final_pos,
            candidate_key=candidate_key,
            for_system=for_system,
            allow_fixed_bonds_change=allow_fixed_bonds_change,
            nimages=nimages,
            simplify_in_worker=True,
            deep_copy=deep_copy,
        )

    def run_match_chunk(
        self,
        system: System | Any,
        chunk_specs: list[tuple[str, bool, str, float]],
        pattern_store: Mapping[str, SysGraph] | Any,
        *,
        _cache_put: dict[str, tuple[str, bool]] | None = None,
    ) -> list[tuple[str, bool, np.ndarray | None]]:
        system = self._resolve_arg("system", system, _cache_put)
        pattern_store = self._resolve_arg(
            "pattern_store", pattern_store, _cache_put
        )
        return _run_match_chunk_impl(
            self._config,
            system,
            chunk_specs,
            pattern_store,
        )

    def run_match_unique_chunk(
        self,
        system: System | Any,
        unique_specs: list[tuple[str, float]],
        pattern_store: Mapping[str, SysGraph] | Any,
        *,
        _cache_put: dict[str, tuple[str, bool]] | None = None,
    ) -> list[tuple[str, float, np.ndarray | None]]:
        system = self._resolve_arg("system", system, _cache_put)
        pattern_store = self._resolve_arg(
            "pattern_store", pattern_store, _cache_put
        )
        return _run_match_unique_chunk_impl(
            self._config,
            system,
            unique_specs,
            pattern_store,
        )

    def run_apply_chunk(
        self,
        system: System | Atoms | Any,
        chunk_specs: list[tuple[str, bool, np.ndarray | None]],
        event_store: Mapping[str, EventBase | ApplyPayload] | Any,
        tolerance_store: Mapping[str, float] | Any,
        *,
        raise_when_fail: bool = False,
        parse_new_system: bool = False,
        _cache_put: dict[str, tuple[str, bool]] | None = None,
    ) -> list[tuple[str, bool, Atoms | System | str, float]]:
        system = self._resolve_arg("system", system, _cache_put)
        event_store = self._resolve_arg("event_store", event_store, _cache_put)
        tolerance_store = self._resolve_arg(
            "tolerance_store", tolerance_store, _cache_put
        )
        return _run_apply_chunk_impl(
            self._config,
            system,
            chunk_specs,
            event_store,
            tolerance_store,
            raise_when_fail=raise_when_fail,
            parse_new_system=parse_new_system,
        )

    def run_recycle_event(
        self,
        system: System | Any,
        event: EventBase,
        match_row: np.ndarray,
        stored_info: EventInfo,
        *,
        is_forward: bool = True,
        _cache_put: dict[str, tuple[str, bool]] | None = None,
    ) -> RecycleResult:
        system = self._resolve_arg("system", system, _cache_put)
        return compute_recycle_event(
            self._config,
            system,
            event,
            match_row,
            stored_info,
            is_forward=is_forward,
        )


def compute_pool_size(config: Config) -> int:
    """Compute concurrent Ray worker slots from cluster resources.

    Honors ``ray_reserve_driver_cpus`` so the Driver, ``RayNetworkActor``, and
    Ray system daemons keep dedicated CPU headroom on saturated nodes instead
    of thrashing against ``P == total_cpus`` compute workers:

    * ``-1`` (auto, default): reserve 1 CPU when the cluster exposes at least
      4 CPUs, ``parallel_workers <= 0`` (auto-sized), and tasks are CPU-bound
      (``parallel_ngpus_for_tasks == 0``).
    * ``0``: reserve no CPUs.
    * ``> 0``: reserve exactly that many CPUs from ``total_cpus``.
    """
    ncpus = max(1, int(config.parallel_ncpus_for_tasks))
    ngpus = max(0.0, float(getattr(config, "parallel_ngpus_for_tasks", 0.0)))
    reserve_cfg = int(getattr(config, "ray_reserve_driver_cpus", -1))
    explicit_workers = int(config.parallel_workers)
    try:
        resources = ray.cluster_resources() if ray.is_initialized() else {}
    except Exception:
        resources = {}
    total_cpus = int(resources.get("CPU", 0))
    if total_cpus <= 0:
        p = max(1, explicit_workers)
    else:
        if reserve_cfg > 0:
            reserve = reserve_cfg
        elif (
            reserve_cfg < 0
            and explicit_workers <= 0
            and ngpus <= 0.0
            and total_cpus >= 4
        ):
            reserve = 1
        else:
            reserve = 0
        avail_cpus = max(ncpus, total_cpus - reserve)
        p = max(1, avail_cpus // ncpus)
    if ngpus > 0.0:
        total_gpus = float(resources.get("GPU", 0.0))
        if total_gpus > 0.0:
            p = min(p, max(1, int(total_gpus // ngpus)))
    if explicit_workers > 0:
        p = min(p, explicit_workers)
    return max(1, p)


def _wait_ready_refs(
    refs: list[Any],
    *,
    max_returns: int,
    timeout: float | None,
) -> list[Any]:
    """Return ready refs without sleeping when at least one task is done."""
    done, _ = ray_wait_ready(refs, max_returns=max_returns, timeout=timeout)
    return done


class ComputePoolProtocol:
    """Common interface for actor-pool and stateless Ray compute dispatchers."""

    @property
    def size(self) -> int:
        raise NotImplementedError

    @property
    def inflight_count(self) -> int:
        raise NotImplementedError

    def has_idle(self) -> bool:
        raise NotImplementedError

    def submit(
        self,
        method: str,
        *args: Any,
        meta: Any = None,
        **kwargs: Any,
    ) -> Any:
        raise NotImplementedError

    def wait_batch(
        self,
        *,
        max_returns: int = 16,
        timeout: float | None = 0.0,
    ) -> list[tuple[Any, Any, BaseException | None]]:
        raise NotImplementedError

    def drain(self) -> list[tuple[Any, Any, BaseException | None]]:
        raise NotImplementedError

    def run_one(self, method: str, *args: Any, **kwargs: Any) -> Any:
        """Submit one compute call and synchronously return its result."""
        raise NotImplementedError

    def close(self) -> None:
        raise NotImplementedError


class RayComputeWorkerPool(ComputePoolProtocol):
    """Fixed-size pool of persistent ``_RayComputeWorker`` actors.

    Maintains at most one in-flight call per worker actor (so the queue stays
    in Driver memory with zero queued waste, zero head-of-line blocking, and
    zero ``ray.cancel`` calls).
    """

    def __init__(
        self,
        config: Config,
        *,
        config_ref: Any | None = None,
        pool_size: int | None = None,
    ) -> None:
        self._config = config
        self._config_ref = ray.put(config) if config_ref is None else config_ref
        self._ncpus = max(1, int(config.parallel_ncpus_for_tasks))
        self._ngpus = max(
            0.0, float(getattr(config, "parallel_ngpus_for_tasks", 0.0))
        )
        self._size = (
            max(1, int(pool_size))
            if pool_size is not None
            else compute_pool_size(config)
        )
        self._workers: list[Any] = [
            self._spawn_worker() for _ in range(self._size)
        ]
        self._slot_caches: list[_WorkerSlotCache] = [
            _WorkerSlotCache() for _ in range(self._size)
        ]
        self._idle: deque[int] = deque(range(self._size))
        self._inflight: dict[
            Any, tuple[int, Any, list[tuple[str, str, bool]]]
        ] = {}
        self._closed = False

    def _spawn_worker(self) -> Any:
        opts: dict[str, Any] = {
            "num_cpus": self._ncpus,
            "max_concurrency": 1,
        }
        if self._ngpus > 0.0:
            opts["num_gpus"] = self._ngpus
        return _RayComputeWorker.options(**opts).remote(self._config_ref)

    def _pick_idle_worker(self, affinity_ref_id: str | None) -> int:
        """Select an idle worker, preferring one with ``affinity_ref_id``."""
        if affinity_ref_id is not None and len(self._idle) > 1:
            for idx in self._idle:
                if affinity_ref_id in self._slot_caches[idx].lru_refs:
                    self._idle.remove(idx)
                    return idx
        return self._idle.popleft()

    def _prepare_cached_call(
        self,
        worker_idx: int,
        method: str,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> tuple[tuple[Any, ...], dict[str, Any], list[tuple[str, str, bool]]]:
        """Elide Plasma ObjectRefs already cached in ``worker_idx``."""
        spec = _METHOD_CACHE_SPEC.get(method)
        if spec is None:
            return args, kwargs, []
        pos_spec, kw_spec, _ = spec
        slot_cache = self._slot_caches[worker_idx]
        new_args = list(args)
        new_kwargs = dict(kwargs)
        cache_put: dict[str, tuple[str, bool]] = {}
        pending_updates: list[tuple[str, str, bool]] = []

        for pos_idx, (slot_name, is_latest) in pos_spec.items():
            if pos_idx >= len(new_args):
                continue
            val = new_args[pos_idx]
            if not isinstance(val, ray.ObjectRef):
                continue
            ref_id = val.hex()
            if is_latest:
                if slot_cache.latest_slots.get(slot_name) == ref_id:
                    new_args[pos_idx] = (_CACHE_SENTINEL, slot_name, ref_id)
                else:
                    cache_put[slot_name] = (ref_id, True)
                    pending_updates.append((slot_name, ref_id, True))
            else:
                if ref_id in slot_cache.lru_refs:
                    new_args[pos_idx] = (_CACHE_SENTINEL, None, ref_id)
                    pending_updates.append((slot_name, ref_id, False))
                else:
                    cache_put[slot_name] = (ref_id, False)
                    pending_updates.append((slot_name, ref_id, False))

        for kw_name, (slot_name, is_latest) in kw_spec.items():
            if kw_name not in new_kwargs:
                continue
            val = new_kwargs[kw_name]
            if not isinstance(val, ray.ObjectRef):
                continue
            ref_id = val.hex()
            if is_latest:
                if slot_cache.latest_slots.get(slot_name) == ref_id:
                    new_kwargs[kw_name] = (_CACHE_SENTINEL, slot_name, ref_id)
                else:
                    cache_put[slot_name] = (ref_id, True)
                    pending_updates.append((slot_name, ref_id, True))
            else:
                if ref_id in slot_cache.lru_refs:
                    new_kwargs[kw_name] = (_CACHE_SENTINEL, None, ref_id)
                    pending_updates.append((slot_name, ref_id, False))
                else:
                    cache_put[slot_name] = (ref_id, False)
                    pending_updates.append((slot_name, ref_id, False))

        if cache_put:
            new_kwargs["_cache_put"] = cache_put
        return tuple(new_args), new_kwargs, pending_updates

    @property
    def size(self) -> int:
        return self._size

    @property
    def inflight_count(self) -> int:
        return len(self._inflight)

    def has_idle(self) -> bool:
        return len(self._idle) > 0 and not self._closed

    def submit(
        self,
        method: str,
        *args: Any,
        meta: Any = None,
        **kwargs: Any,
    ) -> Any:
        if not self._idle:
            raise RuntimeError("No idle compute worker available in pool.")
        affinity_ref_id: str | None = None
        spec = _METHOD_CACHE_SPEC.get(method)
        if spec is not None:
            aff_pos = spec[2]
            if aff_pos is not None and aff_pos < len(args):
                aff_val = args[aff_pos]
                if isinstance(aff_val, ray.ObjectRef):
                    affinity_ref_id = aff_val.hex()
        worker_idx = self._pick_idle_worker(affinity_ref_id)
        worker = self._workers[worker_idx]
        call_args, call_kwargs, cache_updates = self._prepare_cached_call(
            worker_idx, method, args, kwargs
        )
        ref = getattr(worker, method).remote(*call_args, **call_kwargs)
        self._inflight[ref] = (worker_idx, meta, cache_updates)
        return ref

    def wait_batch(
        self,
        *,
        max_returns: int = 16,
        timeout: float | None = 0.0,
    ) -> list[tuple[Any, Any, BaseException | None]]:
        if not self._inflight:
            return []
        refs = list(self._inflight)
        done = _wait_ready_refs(
            refs,
            max_returns=max_returns,
            timeout=timeout,
        )
        entries = [self._inflight.pop(ref) for ref in done]
        # Fast path: fetch all completed values in one batched Ray IPC call.
        try:
            values = ray.get(done)
        except Exception:
            values = None
        if values is not None:
            out: list[tuple[Any, Any, BaseException | None]] = []
            for (worker_idx, meta, cache_updates), res in zip(
                entries, values, strict=True
            ):
                if cache_updates:
                    self._slot_caches[worker_idx].apply_updates(cache_updates)
                self._idle.append(worker_idx)
                out.append((res, meta, None))
            return out

        out = []
        for ref, (worker_idx, meta, cache_updates) in zip(
            done, entries, strict=True
        ):
            try:
                res = ray.get(ref)
                if cache_updates:
                    self._slot_caches[worker_idx].apply_updates(cache_updates)
                self._idle.append(worker_idx)
                out.append((res, meta, None))
            except ray.exceptions.RayActorError as exc:
                # Worker crashed (e.g. calculator segfault/OOM): replace it
                # so the pool retains full capacity and reset its cache mirror.
                with contextlib.suppress(Exception):
                    ray.kill(self._workers[worker_idx], no_restart=True)
                if not self._closed:
                    self._workers[worker_idx] = self._spawn_worker()
                    self._slot_caches[worker_idx] = _WorkerSlotCache()
                    self._idle.append(worker_idx)
                out.append((None, meta, exc))
            except Exception as exc:
                self._idle.append(worker_idx)
                out.append((None, meta, exc))
        return out

    def drain(self) -> list[tuple[Any, Any, BaseException | None]]:
        collected: list[tuple[Any, Any, BaseException | None]] = []
        while self._inflight:
            collected.extend(
                self.wait_batch(max_returns=len(self._inflight), timeout=None)
            )
        return collected

    def run_one(self, method: str, *args: Any, **kwargs: Any) -> Any:
        if not self._idle:
            raise RuntimeError("No idle compute worker available in pool.")
        worker_idx = self._idle.popleft()
        worker = self._workers[worker_idx]
        call_args, call_kwargs, cache_updates = self._prepare_cached_call(
            worker_idx, method, args, kwargs
        )
        ref = getattr(worker, method).remote(*call_args, **call_kwargs)
        try:
            res = ray.get(ref)
            if cache_updates:
                self._slot_caches[worker_idx].apply_updates(cache_updates)
            self._idle.append(worker_idx)
            return res
        except ray.exceptions.RayActorError:
            with contextlib.suppress(Exception):
                ray.kill(self._workers[worker_idx], no_restart=True)
            if not self._closed:
                self._workers[worker_idx] = self._spawn_worker()
                self._slot_caches[worker_idx] = _WorkerSlotCache()
                self._idle.append(worker_idx)
            raise
        except Exception:
            self._idle.append(worker_idx)
            raise

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self.drain()
        finally:
            for w in self._workers:
                with contextlib.suppress(Exception):
                    ray.kill(w, no_restart=True)
            self._workers.clear()
            self._slot_caches.clear()
            self._idle.clear()


class StatelessRayDispatcher(ComputePoolProtocol):
    """Sliding-window dispatcher backed by stateless pure Ray remote tasks."""

    def __init__(
        self,
        config: Config,
        *,
        config_ref: Any | None = None,
        pool_size: int | None = None,
    ) -> None:
        from ._tasks import (
            pure_task_adsorption,
            pure_task_apply_chunk,
            pure_task_dimer,
            pure_task_match_chunk,
            pure_task_match_unique_chunk,
            pure_task_neb,
            pure_task_optimization,
            pure_task_recycle_event,
        )

        self._config = config
        self._config_ref = ray.put(config) if config_ref is None else config_ref
        self._ncpus = max(1, int(config.parallel_ncpus_for_tasks))
        self._ngpus = max(
            0.0, float(getattr(config, "parallel_ngpus_for_tasks", 0.0))
        )
        self._size = (
            max(1, int(pool_size))
            if pool_size is not None
            else compute_pool_size(config)
        )
        self._task_map = {
            "run_optimization": pure_task_optimization,
            "run_dimer": pure_task_dimer,
            "run_adsorption": pure_task_adsorption,
            "run_neb": pure_task_neb,
            "run_match_chunk": pure_task_match_chunk,
            "run_match_unique_chunk": pure_task_match_unique_chunk,
            "run_apply_chunk": pure_task_apply_chunk,
            "run_recycle_event": pure_task_recycle_event,
        }
        self._inflight: dict[Any, Any] = {}

    @property
    def size(self) -> int:
        return self._size

    @property
    def inflight_count(self) -> int:
        return len(self._inflight)

    def has_idle(self) -> bool:
        return len(self._inflight) < self._size

    def submit(
        self,
        method: str,
        *args: Any,
        meta: Any = None,
        **kwargs: Any,
    ) -> Any:
        task_fn = self._task_map[method]
        opts: dict[str, Any] = {"num_cpus": self._ncpus}
        if self._ngpus > 0.0:
            opts["num_gpus"] = self._ngpus
        ref = task_fn.options(**opts).remote(self._config_ref, *args, **kwargs)
        self._inflight[ref] = meta
        return ref

    def wait_batch(
        self,
        *,
        max_returns: int = 16,
        timeout: float | None = 0.0,
    ) -> list[tuple[Any, Any, BaseException | None]]:
        if not self._inflight:
            return []
        refs = list(self._inflight)
        done = _wait_ready_refs(
            refs,
            max_returns=max_returns,
            timeout=timeout,
        )
        metas = [self._inflight.pop(ref) for ref in done]
        try:
            values = ray.get(done)
        except Exception:
            values = None
        if values is not None:
            return [
                (res, meta, None)
                for res, meta in zip(values, metas, strict=True)
            ]
        out: list[tuple[Any, Any, BaseException | None]] = []
        for ref, meta in zip(done, metas, strict=True):
            try:
                out.append((ray.get(ref), meta, None))
            except Exception as exc:
                out.append((None, meta, exc))
        return out

    def drain(self) -> list[tuple[Any, Any, BaseException | None]]:
        collected: list[tuple[Any, Any, BaseException | None]] = []
        while self._inflight:
            collected.extend(
                self.wait_batch(max_returns=len(self._inflight), timeout=None)
            )
        return collected

    def run_one(self, method: str, *args: Any, **kwargs: Any) -> Any:
        task_fn = self._task_map[method]
        opts: dict[str, Any] = {"num_cpus": self._ncpus}
        if self._ngpus > 0.0:
            opts["num_gpus"] = self._ngpus
        ref = task_fn.options(**opts).remote(self._config_ref, *args, **kwargs)
        return ray.get(ref)

    def close(self) -> None:
        self.drain()


def create_compute_pool(
    config: Config,
    *,
    config_ref: Any | None = None,
    pool_size: int | None = None,
) -> ComputePoolProtocol:
    """Instantiate the configured Ray compute worker pool or task dispatcher."""
    mode = str(getattr(config, "ray_worker_mode", "actor_pool")).lower()
    if mode == "actor_pool":
        return RayComputeWorkerPool(
            config,
            config_ref=config_ref,
            pool_size=pool_size,
        )
    if mode == "stateless_tasks":
        return StatelessRayDispatcher(
            config,
            config_ref=config_ref,
            pool_size=pool_size,
        )
    raise ValueError(
        f"Unknown ray_worker_mode {mode!r}. "
        "Choose 'actor_pool' or 'stateless_tasks'."
    )
