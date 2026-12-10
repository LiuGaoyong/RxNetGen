"""Persistent Ray compute-worker actor pool and stateless dispatcher.

Each compute worker actor keeps the ASE/MLIP calculator warm inside its process
(via ``get_calculator``), holds no reference to ``RayNetworkActor``, and never
reads or writes network storage directly.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from typing import Any

import numpy as np
import ray
from ase import Atoms
from graphatoms.system import Cluster, Gas, SysGraph, System

from rxnetgen.config import Config
from rxnetgen.network._attempt import AttemptSpec, KnownEventFingerprint
from rxnetgen.parallel._base import pin_worker_threads
from rxnetgen.reaction import ApplyPayload, EventBase
from rxnetgen.runner.common._helper import (
    compute_apply_chunk,
    compute_match,
    compute_match_unique_chunk,
    get_calculator,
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

__all__ = [
    "ComputePoolProtocol",
    "RayComputeWorkerPool",
    "StatelessRayDispatcher",
    "compute_pool_size",
    "create_compute_pool",
]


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
        if bool(getattr(config, "pin_worker_threads", True)):
            ncpus = max(1, int(getattr(config, "parallel_ncpus_for_tasks", 1)))
            pin_worker_threads(ncpus)
        # Eagerly warm the per-process calculator cache when possible.
        try:
            get_calculator(config)
        except Exception:
            pass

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
        cluster: Cluster,
        cluster_key: str,
        *,
        attempt_spec: AttemptSpec | None = None,
        known_events: Mapping[str, KnownEventFingerprint] | None = None,
        known_sps: tuple[list[str], np.ndarray, np.ndarray | None]
        | None = None,
        soft_modes: np.ndarray | None = None,
        gas_cache: Mapping[str, Gas] | None = None,
        for_system: str = "",
        allow_fixed_bonds_change: bool = False,
        allow_desorption: bool | str = "all",
        allow_metal_element_in_gas: bool = False,
        deep_copy: bool = True,
    ) -> HelperDimerResult:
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
        gas: Gas,
        graph: Cluster | System,
        cluster_key: str,
        gas_key: str,
        *,
        initial_atoms: Atoms | None = None,
        adsorbate_atoms: Atoms | None = None,
        for_system: str = "",
        known_events: Mapping[str, KnownEventFingerprint] | None = None,
        allow_fixed_atoms_adsorption: bool = False,
        deep_copy: bool = True,
        irun: int = 0,
    ) -> HelperAdsorptionResult:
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
        cluster: Cluster,
        cluster_key: str,
        intermediate_atoms: Atoms,
        final_atoms: Atoms,
        *,
        candidate_key: str = "",
        for_system: str = "",
        allow_fixed_bonds_change: bool = False,
        nimages: int = 5,
        deep_copy: bool = True,
    ) -> HelperNebResult:
        return compute_neb(
            config=self._config,
            cluster=cluster,
            cluster_key=cluster_key,
            intermediate_atoms=intermediate_atoms,
            final_atoms=final_atoms,
            candidate_key=candidate_key,
            for_system=for_system,
            allow_fixed_bonds_change=allow_fixed_bonds_change,
            nimages=nimages,
            simplify_in_worker=True,
            deep_copy=deep_copy,
        )

    def run_match_chunk(
        self,
        system: System,
        chunk_specs: list[tuple[str, bool, str, float]],
        pattern_store: Mapping[str, SysGraph],
    ) -> list[tuple[str, bool, np.ndarray | None]]:
        return _run_match_chunk_impl(
            self._config,
            system,
            chunk_specs,
            pattern_store,
        )

    def run_match_unique_chunk(
        self,
        system: System,
        unique_specs: list[tuple[str, float]],
        pattern_store: Mapping[str, SysGraph],
    ) -> list[tuple[str, float, np.ndarray | None]]:
        return _run_match_unique_chunk_impl(
            self._config,
            system,
            unique_specs,
            pattern_store,
        )

    def run_apply_chunk(
        self,
        system: System | Atoms,
        chunk_specs: list[tuple[str, bool, np.ndarray | None]],
        event_store: Mapping[str, EventBase | ApplyPayload],
        tolerance_store: Mapping[str, float],
        *,
        raise_when_fail: bool = False,
        parse_new_system: bool = False,
    ) -> list[tuple[str, bool, Atoms | System | str, float]]:
        return _run_apply_chunk_impl(
            self._config,
            system,
            chunk_specs,
            event_store,
            tolerance_store,
            raise_when_fail=raise_when_fail,
            parse_new_system=parse_new_system,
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
    """Return ready refs without sleeping when at least one task is done.

    When ``timeout is None`` (e.g. ``drain()``), blocks until ``n_req`` refs
    finish. Otherwise blocks until the first ref completes (0 ms extra sleep),
    then drains up to ``n_req - 1`` additional already-ready refs with
    ``timeout=0.0``.
    """
    n_req = min(max(1, int(max_returns)), len(refs))
    if timeout is None:
        done, _ = ray.wait(refs, num_returns=n_req)
        return list(done)
    done, remaining = ray.wait(refs, num_returns=1)
    if n_req > 1 and remaining:
        extra, _ = ray.wait(
            remaining,
            num_returns=min(n_req - 1, len(remaining)),
            timeout=0.0,
        )
        if extra:
            return list(done) + list(extra)
    return list(done)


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
        self._idle: deque[int] = deque(range(self._size))
        self._inflight: dict[Any, tuple[int, Any]] = {}
        self._closed = False

    def _spawn_worker(self) -> Any:
        opts: dict[str, Any] = {
            "num_cpus": self._ncpus,
            "max_concurrency": 1,
        }
        if self._ngpus > 0.0:
            opts["num_gpus"] = self._ngpus
        return _RayComputeWorker.options(**opts).remote(self._config_ref)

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
        worker_idx = self._idle.popleft()
        worker = self._workers[worker_idx]
        ref = getattr(worker, method).remote(*args, **kwargs)
        self._inflight[ref] = (worker_idx, meta)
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
            for (worker_idx, meta), res in zip(entries, values, strict=True):
                self._idle.append(worker_idx)
                out.append((res, meta, None))
            return out

        out = []
        for ref, (worker_idx, meta) in zip(done, entries, strict=True):
            try:
                res = ray.get(ref)
                self._idle.append(worker_idx)
                out.append((res, meta, None))
            except ray.exceptions.RayActorError as exc:
                # Worker crashed (e.g. calculator segfault/OOM): replace it
                # so the pool retains full capacity.
                try:
                    ray.kill(self._workers[worker_idx], no_restart=True)
                except Exception:
                    pass
                if not self._closed:
                    self._workers[worker_idx] = self._spawn_worker()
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
        ref = getattr(worker, method).remote(*args, **kwargs)
        try:
            res = ray.get(ref)
            self._idle.append(worker_idx)
            return res
        except ray.exceptions.RayActorError:
            try:
                ray.kill(self._workers[worker_idx], no_restart=True)
            except Exception:
                pass
            if not self._closed:
                self._workers[worker_idx] = self._spawn_worker()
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
                try:
                    ray.kill(w, no_restart=True)
                except Exception:
                    pass
            self._workers.clear()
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
