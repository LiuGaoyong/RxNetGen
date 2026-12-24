"""Backend-agnostic persistent compute worker for RxNetGen runners.

Implements :class:`_RxNetComputeWorker` using :class:`WorkerCacheMixin` and
declarative :class:`MethodCacheSpec` definitions from :mod:`arrayff.parallel`,
so ``LocalWorkerPool`` (single-node ``multiprocessing``), ``DaskWorkerPool``
(single- or multi-node ``dask`` / ``dask-mpi``), and ``RayWorkerPool`` share
the exact same warm-calculator worker implementation and per-worker cache
semantics without touching network storage.
"""

from __future__ import annotations

import contextlib
from collections.abc import Mapping
import os

import numpy as np
from arrayff.parallel.protocol import MethodCacheSpec, WorkerCacheMixin
from ase import Atoms
from graphatoms.system import Cluster, Gas, SysGraph, System

from rxnetgen.config import Config
from rxnetgen.network._attempt import AttemptSpec, KnownEventFingerprint
from rxnetgen.parallel import pin_worker_threads
from rxnetgen.reaction import ApplyPayload, EventBase, EventInfo
from rxnetgen.runner.common._helper import (
    compute_apply_chunk,
    compute_match,
    compute_match_unique_chunk,
    get_calculator,
    set_worker_config,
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
from rxnetgen.runner.common._recycling import (
    RecycleResult,
    compute_recycle_event,
)

__all__ = [
    "RXNETGEN_METHOD_CACHE_SPECS",
    "_RxNetComputeWorker",
    "_RxNetWorkerFactory",
]

_WORKER_LRU_MAX = 64
_WORKER_SYSTEM_LRU_MAX = 8

RXNETGEN_METHOD_CACHE_SPECS: dict[str, MethodCacheSpec] = {
    "run_dimer": MethodCacheSpec(
        lru_slots={0: ("cluster", _WORKER_LRU_MAX)},
        kw_latest_slots={
            "known_events": "known_events",
            "gas_cache": "gas_cache",
        },
        kw_lru_slots={
            "known_sps": ("known_sps", _WORKER_LRU_MAX),
            "soft_modes": ("soft_modes", _WORKER_LRU_MAX),
        },
        affinity_arg=0,
    ),
    "run_adsorption": MethodCacheSpec(
        lru_slots={
            0: ("gas", _WORKER_LRU_MAX),
            1: ("cluster", _WORKER_LRU_MAX),
        },
        kw_latest_slots={"known_events": "known_events"},
        affinity_arg=1,
    ),
    "run_neb": MethodCacheSpec(
        lru_slots={0: ("cluster", _WORKER_LRU_MAX)},
        affinity_arg=0,
    ),
    "run_match_chunk": MethodCacheSpec(
        lru_slots={0: ("system", _WORKER_SYSTEM_LRU_MAX)},
        latest_slots={2: "pattern_store"},
        affinity_arg=0,
    ),
    "run_match_unique_chunk": MethodCacheSpec(
        lru_slots={0: ("system", _WORKER_SYSTEM_LRU_MAX)},
        latest_slots={2: "pattern_store"},
        affinity_arg=0,
    ),
    "run_apply_chunk": MethodCacheSpec(
        lru_slots={0: ("system", _WORKER_SYSTEM_LRU_MAX)},
        latest_slots={
            2: "event_store",
            3: "tolerance_store",
        },
        affinity_arg=0,
    ),
    "run_recycle_event": MethodCacheSpec(
        lru_slots={0: ("system", _WORKER_SYSTEM_LRU_MAX)},
        affinity_arg=0,
    ),
}


class _RxNetComputeWorker(WorkerCacheMixin):
    """Persistent pure-compute worker keeping ASE/MLIP calculators warm."""

    def __init__(self, config: Config) -> None:
        self._config = config
        self._init_worker_cache()
        if bool(getattr(config, "pin_worker_threads", True)):
            ncpus = max(1, int(getattr(config, "parallel_ncpus_for_tasks", 1)))
            pin_worker_threads(ncpus)
        set_worker_config(config)
        with contextlib.suppress(Exception):
            if getattr(config, "calculator", None) is not None:
                get_calculator(config)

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
        """Relax a gas, cluster, or system without touching network storage."""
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
        cluster: Cluster | System,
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
        """Run one surface saddle search with cached cluster/SP state."""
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
        """Run one gas adsorption search with cached cluster/gas state."""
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
        cluster: Cluster | System,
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
    ) -> HelperNebResult:
        """Run one bulk NEB search with cached cluster state."""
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
        system: System,
        chunk_specs: list[tuple[str, bool, str, float]],
        pattern_store: Mapping[str, SysGraph],
    ) -> list[tuple[str, bool, np.ndarray | None]]:
        """Run a chunk of reaction pattern matches against ``system``."""
        results: list[tuple[str, bool, np.ndarray | None]] = []
        for rxn_key, is_forward, pattern_key, tolerance in chunk_specs:
            results.append(
                compute_match(
                    config=self._config,
                    system=system,
                    rxn_is_forward=is_forward,
                    rxn_key=rxn_key,
                    pattern=pattern_store[pattern_key],
                    tolerance=tolerance,
                )
            )
        return results

    def run_match_unique_chunk(
        self,
        system: System,
        unique_specs: list[tuple[str, float]],
        pattern_store: Mapping[str, SysGraph],
    ) -> list[tuple[str, float, np.ndarray | None]]:
        """Run a chunk of deduplicated pattern matches against ``system``."""
        return compute_match_unique_chunk(
            config=self._config,
            system=system,
            unique_specs=unique_specs,
            pattern_store=pattern_store,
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
        """Apply a chunk of reactions against ``system``."""
        return compute_apply_chunk(
            config=self._config,
            system=system,
            chunk_specs=chunk_specs,
            event_store=event_store,
            tolerance_store=tolerance_store,
            raise_when_fail=raise_when_fail,
            parse_new_system=parse_new_system,
        )

    def run_vib_chunk(
        self,
        base_atoms: Atoms,
        disp_specs: list[tuple[int, int, float]],
    ) -> list[tuple[int, int, float, np.ndarray]]:
        """Evaluate a chunk of finite-difference force displacements for FD vib.

        Enables single-state parallel Hessian assembly in ``otfkmc`` mode by
        distributing the ``6 * N_free`` displaced force evaluations across the
        persistent worker pool while keeping calculators warm.
        """
        calc = get_calculator(self._config)
        base_pos = np.asarray(base_atoms.get_positions(), dtype=float)
        work = base_atoms.copy()
        work.calc = calc
        out: list[tuple[int, int, float, np.ndarray]] = []
        for atom_idx, axis, delta in disp_specs:
            work.positions[:] = base_pos
            work.positions[int(atom_idx), int(axis)] += float(delta)
            calc.reset()
            forces = np.asarray(
                work.get_forces(apply_constraint=False), dtype=float
            ).copy()
            out.append((int(atom_idx), int(axis), float(delta), forces))
        return out

    def run_recycle_event(
        self,
        system: System,
        event: EventBase,
        match_row: np.ndarray,
        stored_info: EventInfo,
        *,
        is_forward: bool = True,
    ) -> RecycleResult:
        """Run on-demand local saddle recycling for one matched channel."""
        return compute_recycle_event(
            self._config,
            system,
            event,
            match_row,
            stored_info,
            is_forward=is_forward,
        )


class _RxNetWorkerFactory:
    """Picklable factory instantiating :class:`_RxNetComputeWorker`.

    Binds ``CUDA_VISIBLE_DEVICES`` round-robin across available GPUs per worker
    slot when ``config.parallel_ngpus_for_tasks > 0``.
    """

    def __init__(self, config: Config) -> None:
        self._config = config

    def __call__(self, slot: int) -> _RxNetComputeWorker:
        ngpu = float(getattr(self._config, "parallel_ngpus_for_tasks", 0.0))
        if ngpu > 0.0:
            raw_devs = os.environ.get("CUDA_VISIBLE_DEVICES", "")
            dev_list = [d.strip() for d in raw_devs.split(",") if d.strip()]
            if not dev_list:
                with contextlib.suppress(Exception):
                    import torch

                    n_cuda = int(torch.cuda.device_count())
                    if n_cuda > 0:
                        dev_list = [str(i) for i in range(n_cuda)]
            if len(dev_list) > 1:
                os.environ["CUDA_VISIBLE_DEVICES"] = dev_list[
                    int(slot) % len(dev_list)
                ]
        return _RxNetComputeWorker(self._config)
