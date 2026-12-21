"""The Ray-native runner base.

This module intentionally does not inherit from :class:`RunnerABC` and does
not keep a ``self.network``/``self.executor``.  The runner owns one network
Actor and calls Ray directly; the shared pure helpers extracted from the old
runner package are reused for system parsing and cluster enumeration.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import ray
from ase import Atoms
from ase.units import _e as _electron_charge
from ase.units import kB as _boltzmann_constant
from omegaconf import OmegaConf

from rxnetgen.config import (
    Config,
    event_requires_vibration,
    event_uses_lazy_vibration,
    validate_search_reuse_modes,
)
from rxnetgen.runner.common._base import (
    create_logger,
    find_clusters,
    parse_system,
    read_configured_batch_atoms,
)
from graphatoms.system import Cluster, Gas, System
from graphatoms.utils.bytestool import atomic_write_text

from ._actor import RayNetworkActorHandle, create_network_actor
from ._tasks import actor_call, pure_task_optimization, submit_task
from ._worker_pool import ComputePoolProtocol, create_compute_pool
import contextlib

__all__ = ["RayRunnerBase"]

_kB_in_JperK = _boltzmann_constant * _electron_charge


class RayRunnerBase:
    """Base class for the Ray-native runners."""

    def __init__(self, *, config: Config) -> None:
        validate_search_reuse_modes(config)
        self.config: Config = config
        self.path = Path(config.outputs)
        self.path.mkdir(parents=True, exist_ok=True)
        self._log_length = 80
        self.logger = create_logger(config, self.path)

        self._started_ray = False
        self._closed = False
        self._actor: RayNetworkActorHandle | None = None  # type: ignore[assignment]
        self._worker_pool: ComputePoolProtocol | None = None
        self._config_ref: Any | None = None
        # Cross-step incremental caches shared by RayExplorationMixin
        self._known_events_cache: dict[str, Any] = {}
        self._known_events_ref: Any | None = None
        self._gas_cache: dict[str, Gas] = {}
        self._gas_cache_ref: Any | None = None
        self._gas_refs: dict[str, Any] = {}
        self._cluster_refs: dict[str, Any] = {}
        try:
            self._init_ray()
            self._actor = create_network_actor(config)
            self._init_gases()
            if self._config_ref is None:
                self._config_ref = ray.put(self.config)
            self._init_gas_numbers()
            self._init_run_state()
            # Spawn compute workers asynchronously after gas_sticking is
            # normalized and the network actor is ready.
            if self._worker_pool is None:
                self._worker_pool = create_compute_pool(
                    self.config, config_ref=self._config_ref
                )
        except Exception:
            self.close()
            if self._started_ray and ray.is_initialized():
                with contextlib.suppress(Exception):
                    ray.shutdown()
            raise

        self.logger.info("=" * self._log_length)
        self.logger.info("The Configuration:\n" + OmegaConf.to_yaml(config))
        self.logger.info(f"self.path floder : {self.path}")
        self.logger.info("=" * self._log_length)

    def __del__(self) -> None:
        logger = getattr(self, "logger", None)
        if logger is not None:
            with contextlib.suppress(Exception):
                logger.remove()

    # ------------------------------------------------------------------
    #                        initialization
    # ------------------------------------------------------------------
    def _init_ray(self) -> None:
        from arrayff.parallel.runtime import ensure_ray_initialized

        if ray.is_initialized():
            return
        pworkers = int(self.config.parallel_workers)
        addr = os.environ.get("RAY_ADDRESS")
        include_dash = (
            False
            if (addr is None and "RXNETGEN_RAY_DASHBOARD" not in os.environ)
            else None
        )
        started = ensure_ray_initialized(
            address=addr,
            num_cpus=(
                None if (addr is not None or pworkers <= 0) else pworkers
            ),
            include_dashboard=include_dash,
            disable_uv_runtime_env=(
                "RAY_ENABLE_UV_RUN_RUNTIME_ENV" not in os.environ
            ),
            ignore_reinit_error=True,
            install_hint="pip install 'rxnetgen[ray]'",
        )
        if started:
            self._started_ray = True

    @property
    def actor(self) -> RayNetworkActorHandle:
        return self._actor

    @property
    def worker_pool(self) -> ComputePoolProtocol:
        """Return the persistent compute worker pool (created lazily)."""
        pool = getattr(self, "_worker_pool", None)
        if pool is None:
            cfg_ref = getattr(self, "_config_ref", None)
            if cfg_ref is None and ray.is_initialized():
                cfg_ref = ray.put(self.config)
                self._config_ref = cfg_ref
            pool = create_compute_pool(self.config, config_ref=cfg_ref)
            self._worker_pool = pool
        return pool

    def _run_optimization(
        self,
        *,
        graph: Any,
        graph_label: str,
        allow_hash_change: bool,
        allow_not_connected: bool,
        run_vibration: bool,
        deep_copy: bool = True,
    ) -> Any:
        """Run one optimization on the worker pool without resource deadlock."""
        if (
            getattr(self, "_worker_pool", None) is not None
            or getattr(self.config, "parallel_ncpus_for_tasks", None)
            is not None
        ):
            return self.worker_pool.run_one(
                "run_optimization",
                graph,
                graph_label,
                allow_hash_change=allow_hash_change,
                allow_not_connected=allow_not_connected,
                run_vibration=run_vibration,
                deep_copy=deep_copy,
            )
        return ray.get(
            submit_task(
                pure_task_optimization,
                config=self.config,
                graph=graph,
                graph_label=graph_label,
                allow_hash_change=allow_hash_change,
                allow_not_connected=allow_not_connected,
                run_vibration=run_vibration,
                deep_copy=deep_copy,
            )
        )

    def _gas_box_volume(self) -> float:
        length = self.config.gas_pressure_cache_box_length
        return (length * 1e-10) ** 3

    def _kBT_in_J(self) -> float:
        return float(self.config.event.temperature) * _kB_in_JperK

    def _init_gases(self) -> None:
        basic = actor_call(self._actor, "metadata_basic")
        gas_name_set = sorted(
            set(basic.gas_sticking.keys())
            | set(self.config.initial_gas_pressure.keys())
        )

        new_gas_sticking_dct: dict[str, float] = {}
        self.gas_number_dct: dict[str, float] = {}
        self._gas_lst: list[Gas] = []
        if gas_name_set:
            raw_entries: list[tuple[str, float, Gas, str]] = []
            for gas_name in gas_name_set:
                s = self.config.event.gas_sticking.get(gas_name, 1.0)
                sticking = float(s) if s is not None else 1.0
                gas = Gas.from_name(
                    name_or_smiles=gas_name,
                    sticking=sticking,
                    parse_bonds=self.config.bonds,  # type: ignore
                )
                gas_k = gas.get_key_for_metadata()
                raw_entries.append((gas_name, sticking, gas, gas_k))
                new_gas_sticking_dct[gas.smiles] = sticking

            # Normalize gas_sticking on config before putting _config_ref or
            # spawning worker actors so workers see normalized SMILES keys.
            self.config.event.gas_sticking = dict(new_gas_sticking_dct)
            self._config_ref = ray.put(self.config)

            unique_keys = list(dict.fromkeys(k for _, _, _, k in raw_entries))
            cached_graphs: dict[str, Gas] = actor_call(
                self._actor, "batch_read_sysgraphs", unique_keys, "gas", False
            )
            resolved_gas: dict[str, Gas] = {
                gk: g for gk, g in cached_graphs.items() if isinstance(g, Gas)
            }

            to_opt: list[tuple[str, Gas, str]] = []
            seen_opt: set[str] = set()
            for gas_name, _, gas, gas_k in raw_entries:
                if gas_k not in resolved_gas and gas_k not in seen_opt:
                    seen_opt.add(gas_k)
                    to_opt.append((gas_name, gas, gas_k))

            if to_opt:
                pool = self.worker_pool
                opt_results: dict[str, tuple[str, Any]] = {}
                idx = 0
                while idx < len(to_opt) or pool.inflight_count > 0:
                    while idx < len(to_opt) and pool.has_idle():
                        g_name, g_obj, g_key = to_opt[idx]
                        pool.submit(
                            "run_optimization",
                            g_obj,
                            g_key,
                            meta=(g_name, g_key),
                            allow_hash_change=False,
                            allow_not_connected=False,
                            run_vibration=(
                                event_requires_vibration(self.config.event)
                                or event_uses_lazy_vibration(self.config.event)
                            ),
                            deep_copy=True,
                        )
                        idx += 1
                    for res, meta, exc in pool.wait_batch(
                        max_returns=max(1, pool.inflight_count),
                        timeout=0.0,
                    ):
                        g_name, g_key = meta
                        if exc is not None:
                            raise exc
                        opt_results[g_key] = (g_name, res)

                writes: list[tuple[Gas, str]] = []
                for g_name, _, g_key in to_opt:
                    _, result = opt_results[g_key]
                    if result is None or result.result is None:
                        msg = f"Failed to optimize gas({g_name})."
                        self.logger.error(msg)
                        raise ValueError(msg)
                    opt_gas = result.result
                    resolved_gas[g_key] = opt_gas
                    writes.append((opt_gas, "gas"))
                    self.logger.info(
                        f"Optimized gas({g_name}) in "
                        f"{result.cost_time or 0.0:.2f} seconds."
                    )
                if writes:
                    actor_call(self._actor, "batch_write_sysgraph", writes)

            V, kBT = self._gas_box_volume(), self._kBT_in_J()
            for gas_name, sticking, _, gas_k in raw_entries:
                gas = resolved_gas[gas_k]
                self._gas_lst.append(gas)
                p = self.config.initial_gas_pressure.get(gas_name, 0.0)
                self.gas_number_dct[gas_k] = p * V / kBT
                new_gas_sticking_dct[gas.smiles] = sticking

        actor_call(self._actor, "set_gas_sticking", new_gas_sticking_dct)
        self.config.event.gas_sticking = new_gas_sticking_dct
        self._gas_sticking = dict(new_gas_sticking_dct)
        if self._config_ref is None:
            self._config_ref = ray.put(self.config)
        actor_call(self._actor, "persistence")
        self.logger.info(f"New gas sticking dict: {new_gas_sticking_dct}")

    def _init_gas_numbers(self) -> None:
        if str(self.config.run_type).lower() != "otfkmc":
            return
        gas_number_path = self.path.joinpath("gas_number.json")
        if self.config.restart and gas_number_path.exists():
            with gas_number_path.open() as f:
                self.gas_number_dct.update(json.load(f))
            self.logger.info(f"Load gas number dict from {gas_number_path}")
        else:
            self.persist_gas_number_dct()

    def _init_run_state(self) -> None:
        """Hook for subclasses to initialize run-specific state."""

    # ------------------------------------------------------------------
    #                          properties
    # ------------------------------------------------------------------
    @property
    def gas_lst(self) -> list[Gas]:
        if len(self._gas_sticking) != 0:
            return self._gas_lst
        return []

    @property
    def gas_pressure_dct(self) -> dict[str, float]:
        V, kBT = self._gas_box_volume(), self._kBT_in_J()
        result: dict[str, float] = {}
        for gas_key, N in self.gas_number_dct.items():
            N = float(0.0 if N <= 0 else N)
            result[gas_key] = N * kBT / V
        return result

    def persist_gas_number_dct(self) -> None:
        atomic_write_text(
            self.path.joinpath("gas_number.json"),
            json.dumps(self.gas_number_dct, indent=4),
        )

    # ------------------------------------------------------------------
    #                        system helpers
    # ------------------------------------------------------------------
    def get_system_for(self, inp: Atoms | None) -> System:
        return parse_system(self.config, inp, self.logger)

    def get_batch_system_for(self) -> list[System]:
        if self.config.run_type == "rxngen":
            batch = read_configured_batch_atoms(self.config)
            if batch is not None:
                filename, frames = batch
                self.logger.info(f"Read the system list from {filename}")
                return [self.get_system_for(atoms) for atoms in frames]
        return [self.get_system_for(None)]

    def analysis(
        self,
        system: System | Atoms | None,
        *,
        active_mask: np.ndarray | None = None,
    ) -> tuple[dict[tuple[bool, int, str], Cluster], str, float]:
        from rxnetgen.runner.common._incremental import fast_state_key

        if not isinstance(system, System):
            system = self.get_system_for(system)
        opt_sys_enabled = bool(self.config.exploration.optimization_for_system)
        try:
            is_small_sys = len(system) <= 2000
        except TypeError:
            is_small_sys = True
        sys_k = (
            system.get_key_for_metadata(False)
            if opt_sys_enabled or is_small_sys
            else fast_state_key(system)
        )
        if (opt_sys_enabled or is_small_sys) and actor_call(
            self._actor, "contain_sysgraph", sys_k, "system"
        ):
            loaded = actor_call(
                self._actor, "read_sysgraph", sys_k, "system", False
            )
            assert isinstance(loaded, System)
            system = loaded
            self.logger.info(f"Load system({sys_k}) from database.")
        elif bool(self.config.exploration.optimization_for_system):
            result = self._run_optimization(
                graph=system,
                graph_label=sys_k,
                allow_hash_change=True,
                allow_not_connected=False,
                run_vibration=False,
                deep_copy=True,
            )
            if result.result is None:  # type: ignore
                self.logger.warning(result.message)  # type: ignore
                self.logger.info(
                    f"Optimization system({sys_k}) failed. skip it."
                )
                return {}, "", np.nan
            if not isinstance(result.result, System):  # type: ignore
                msg = f"Unknown type of output: {type(result.result)}"  # type: ignore
                self.logger.error(msg)
                raise ValueError(msg)
            system = result.result  # type: ignore
            actor_call(self._actor, "write_sysgraph", system, "system")
            self.logger.info(
                f"Optimization system({sys_k}) successfully. E={system.energy}"
            )

        if float(self.config.geometry.tolerance) > 0:
            # The ITLEE pass reads and writes the equivalence registry, which
            # the actor owns; run it there to keep the single-writer rule.
            if active_mask is not None:
                result, energy = actor_call(
                    self._actor,
                    "find_clusters",
                    system,
                    self.gas_lst,
                    active_mask,
                )
            else:
                result, energy = actor_call(
                    self._actor, "find_clusters", system, self.gas_lst
                )
            self.logger.info(
                f"Find {len(result)} ITLEE-unique cluster for "
                f"system={system.hash}."
            )
        else:
            result, energy = find_clusters(
                self.config,
                system,
                self.gas_lst,
                self.logger,
                active_mask=active_mask,
            )
        out_sys_k = (
            system.get_key_for_metadata(False)
            if opt_sys_enabled or is_small_sys
            else sys_k
        )
        return result, out_sys_k, energy

    def _optimize_ray_systems_batch(
        self,
        to_opt: list[tuple[str, System]],
        resolved: dict[str, System | None],
    ) -> None:
        """Relax uncached systems on the Ray worker pool and persist them."""
        pool = self.worker_pool
        opt_out: dict[str, Any] = {}
        idx = 0
        while idx < len(to_opt) or pool.inflight_count > 0:
            while idx < len(to_opt) and pool.has_idle():
                sk, s_obj = to_opt[idx]
                pool.submit(
                    "run_optimization",
                    s_obj,
                    sk,
                    meta=sk,
                    allow_hash_change=True,
                    allow_not_connected=False,
                    run_vibration=False,
                    deep_copy=True,
                )
                idx += 1
            for res, sk, exc in pool.wait_batch(
                max_returns=max(1, pool.inflight_count),
                timeout=0.0,
            ):
                if exc is not None:
                    self.logger.warning(f"Ray worker failure: {exc}")
                    opt_out[sk] = None
                else:
                    opt_out[sk] = res

        writes: list[tuple[System, str]] = []
        for sk, _ in to_opt:
            res = opt_out.get(sk)
            if res is None or res.result is None:
                if res is not None:
                    self.logger.warning(res.message)
                self.logger.info(f"Optimization system({sk}) failed. skip it.")
                resolved[sk] = None
                continue
            if not isinstance(res.result, System):
                msg = f"Unknown type of output: {type(res.result)}"
                self.logger.error(msg)
                raise ValueError(msg)
            opt_sys = res.result
            resolved[sk] = opt_sys
            writes.append((opt_sys, "system"))
            self.logger.info(
                f"Optimization system({sk}) successfully. E={opt_sys.energy}"
            )
        if writes:
            actor_call(self._actor, "batch_write_sysgraph", writes)

    def _build_ray_cluster_map(
        self,
        valid_keys: list[str],
        valid_systems: list[System],
    ) -> dict[str, tuple[dict[tuple[bool, int, str], Cluster], str, float]]:
        """Enumerate unique clusters for ``valid_systems``."""
        cluster_map: dict[
            str, tuple[dict[tuple[bool, int, str], Cluster], str, float]
        ] = {}
        if not valid_systems:
            return cluster_map
        if float(self.config.geometry.tolerance) > 0:
            fc_results = actor_call(
                self._actor,
                "find_clusters_batch",
                valid_systems,
                self.gas_lst,
            )
            for sk, opt_sys, (res_dct, energy) in zip(
                valid_keys, valid_systems, fc_results, strict=True
            ):
                self.logger.info(
                    f"Find {len(res_dct)} ITLEE-unique cluster for "
                    f"system={opt_sys.hash}."
                )
                cluster_map[sk] = (
                    res_dct,
                    opt_sys.get_key_for_metadata(False),
                    energy,
                )
            return cluster_map

        for sk, opt_sys in zip(valid_keys, valid_systems, strict=True):
            res_dct, energy = find_clusters(
                self.config,
                opt_sys,
                self.gas_lst,
                self.logger,
            )
            cluster_map[sk] = (
                res_dct,
                opt_sys.get_key_for_metadata(False),
                energy,
            )
        return cluster_map

    def analysis_batch(
        self,
        systems: dict[str, System | Atoms | None],
    ) -> dict[str, tuple[dict[tuple[bool, int, str], Cluster], str, float]]:
        """Analyze multiple systems with batched cache checks & parallel opt."""
        if len(systems) <= 1:
            return {k: self.analysis(v) for k, v in systems.items()}

        parsed: dict[str, tuple[System, str]] = {}
        unique_sys: dict[str, System] = {}
        for req_key, sys_obj in systems.items():
            sys_parsed = (
                sys_obj
                if isinstance(sys_obj, System)
                else self.get_system_for(sys_obj)
            )
            sys_k = sys_parsed.get_key_for_metadata(False)
            parsed[req_key] = (sys_parsed, sys_k)
            unique_sys.setdefault(sys_k, sys_parsed)

        cached_systems: dict[str, System] = actor_call(
            self._actor,
            "batch_read_sysgraphs",
            list(unique_sys.keys()),
            "system",
            False,
        )
        resolved: dict[str, System | None] = {}
        to_opt: list[tuple[str, System]] = []
        opt_enabled = bool(self.config.exploration.optimization_for_system)
        for sys_k, sys_obj in unique_sys.items():
            if sys_k in cached_systems:
                loaded_s = cached_systems[sys_k]
                resolved[sys_k] = (
                    loaded_s
                    if isinstance(loaded_s, System)
                    else System.from_ase(loaded_s)  # type: ignore[arg-type]
                )
                self.logger.info(f"Load system({sys_k}) from database.")
            elif opt_enabled:
                to_opt.append((sys_k, sys_obj))
            else:
                resolved[sys_k] = sys_obj

        if to_opt:
            self._optimize_ray_systems_batch(to_opt, resolved)

        valid_keys = [sk for sk in unique_sys if resolved.get(sk) is not None]
        valid_systems = [
            resolved[sk]  # type: ignore[misc]
            for sk in valid_keys
            if resolved[sk] is not None
        ]
        cluster_map = self._build_ray_cluster_map(valid_keys, valid_systems)
        return {
            req_key: cluster_map.get(orig_sk, ({}, "", float("nan")))
            for req_key, (_, orig_sk) in parsed.items()
        }

    def _check_reconstruction(self, rxn_key: str, rmsd: float) -> None:
        """Run the ITLEE L3a reconstruction check on the actor (if enabled)."""
        if float(self.config.geometry.tolerance) <= 0:
            return
        ok, delta, limit = actor_call(
            self._actor, "record_reconstruction", rxn_key, rmsd
        )
        if not ok:
            self.logger.warning(
                "reconstruction_failure "
                f"rmsd={rmsd:.4f} limit={limit:.4f} delta={delta:.4f}"
            )

    def _check_reconstructions_batch(
        self,
        items: list[tuple[str, float]],
    ) -> None:
        """Run batched ITLEE L3a reconstruction checks in one actor RPC."""
        if not items or float(self.config.geometry.tolerance) <= 0:
            return
        results = actor_call(self._actor, "record_reconstruction_batch", items)
        for _, rmsd, ok, delta, limit in results:
            if not ok:
                self.logger.warning(
                    "reconstruction_failure "
                    f"rmsd={rmsd:.4f} limit={limit:.4f} delta={delta:.4f}"
                )

    # ------------------------------------------------------------------
    #                           lifecycle
    # ------------------------------------------------------------------
    def close(self) -> None:
        """Drain compute workers, persist the network, and stop the actor."""
        if getattr(self, "_closed", False):
            return
        self._closed = True
        pool = getattr(self, "_worker_pool", None)
        actor = getattr(self, "_actor", None)
        try:
            if pool is not None:
                pool.close()
                self._worker_pool = None
        finally:
            try:
                if actor is not None:
                    try:
                        actor_call(actor, "persistence")
                    finally:
                        ray.kill(actor, no_restart=True)  # type: ignore
            finally:
                logger = getattr(self, "logger", None)
                if logger is not None:
                    with contextlib.suppress(Exception):
                        logger.remove()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def run(self) -> None:
        raise NotImplementedError
