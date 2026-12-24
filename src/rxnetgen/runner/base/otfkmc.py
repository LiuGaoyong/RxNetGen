"""The steps for the on-the-fly KMC simulation."""

from collections import defaultdict
import contextlib
import json
import math
from time import perf_counter
from typing import Any, override

import numpy as np
import pandas as pd
from ase import Atoms
from ase.io import read
from ase.io.trajectory import TrajectoryWriter
from pydantic import BaseModel

from graphatoms.system import System
from rxnetgen.config import Config, RecyclingConfig, SuperbasinConfig
from rxnetgen.network._superbasin import (
    ChannelRate,
    SuperbasinDecision,
    SuperbasinManager,
    state_key_for_superbasin,
)
from rxnetgen.runner.common._helper import (
    _tolerance_for_cluster,
    compute_apply,
    compute_bkl_nmatched_override,
    compute_match_unique_chunk,
    pattern_can_match_system,
    record_reconstruction,
    system_match_signature,
)
from rxnetgen.runner.common._incremental import (
    IncrementalKMCState,
    IncrementalTransition,
    advance_system_incrementally,
    fast_state_key,
)
from rxnetgen.runner.common._recycling import (
    RecycleCache,
    RecycleResult,
    compute_recycle_event,
    recycle_event_on_system,
    select_recycle_candidates,
    verify_applied_product,
)
from rxnetgen.reaction import (
    Adsorption,
    ApplyPayload,
    Desorption,
    select_match_row_for_apply,
)

from rxnetgen.runner.exploration import ExplorationBase

__all__ = ["OTFKMC"]


class OTFKMCInfo(BaseModel):
    time: float = 0.0
    energy: float = 0
    energy_real: float = np.nan
    env_pressure_dct: str = r"{}"
    select_rxn_key: str = "Initial"
    select_rxn_forward: bool = True
    cost_exploration: float = 0
    cost_matching: float = 0
    cost_other: float = 0
    kmc_mode: str = "bkl"
    rate_scale: float = 1.0
    superbasin_size: int = 1
    recycled: bool = False


def update_gas_number(
    selected_rxn: Adsorption | Desorption | ApplyPayload,
    gas_number_dct: dict[str, float],
    logger,
) -> None:
    """Update the gas number dictionary after an adsorption/desorption step."""
    assert selected_rxn.G is not None, "The gas must be not None."
    gas_key = selected_rxn.G.get_key_for_metadata()
    if gas_key not in gas_number_dct:
        gas_number_dct[gas_key] = 0.0
        logger.info(f"Add gas {gas_key} to the gas number dct.")
    is_adsorption = (
        isinstance(selected_rxn, Adsorption)
        if isinstance(selected_rxn, Adsorption | Desorption)
        else len(selected_rxn.R) < len(selected_rxn.P)
    )
    if is_adsorption:
        gas_number_dct[gas_key] -= 1.0
        logger.info(f"Remove 1 gas({gas_key}).")
    else:
        gas_number_dct[gas_key] += 1.0
        logger.info(f"Add 1 gas({gas_key}).")


_MAX_EXPLORATION_RETRIES = 3


class OTFKMC(ExplorationBase):
    """The class for the on-the-fly KMC simulation."""

    @override
    def __init__(self, *, config: Config) -> None:
        super().__init__(config=config)
        self._pattern_cache: dict[str, Any] = {}
        self._pattern_cache_ver: int = 0
        self._payload_cache: dict[str, ApplyPayload] = {}
        self._explored_rigid_keys: dict[str, float] = {}
        self._inc_state = IncrementalKMCState()
        rec_cfg = getattr(self.config, "recycling", None) or RecyclingConfig()
        self._recycle_cache = RecycleCache(
            max_entries=int(getattr(rec_cfg, "cache_max_entries", 2048))
        )
        sb_cfg = getattr(self.config, "superbasin", None) or SuperbasinConfig()
        self._superbasin = SuperbasinManager(
            sb_cfg,
            temperature=float(self.config.event.temperature),
        )
        self._superbasin_path = self.path.joinpath("superbasin.json")
        self.__traj_path = self.path.joinpath("otfkmc.traj")
        self.__info_path = self.path.joinpath("info.csv")
        if self.config.restart and self.__info_path.exists():
            self.__df_data = [
                OTFKMCInfo(**row.to_dict())  # type: ignore
                for _, row in pd.read_csv(self.__info_path).iterrows()
            ]
            self.__persisted_info_rows = len(self.__df_data)
            self.__traj = TrajectoryWriter(self.__traj_path, mode="a")
            if len(self.__df_data) > 0 and self.__traj_path.exists():
                self.__atoms = read(self.__traj_path, index=-1)  # type:ignore
                assert isinstance(self.__atoms, Atoms)
                self.__skip_restart_traj_dup = True
            else:
                self.__atoms = None
                self.__skip_restart_traj_dup = False
            if self._superbasin.enabled and self._superbasin_path.exists():
                self._superbasin.load(self._superbasin_path)
        else:
            self.__traj = TrajectoryWriter(self.__traj_path, mode="w")
            self.__df_data: list[OTFKMCInfo] = [OTFKMCInfo()]
            self.__persisted_info_rows = 0
            self.__atoms: Atoms | None = None
            self.__skip_restart_traj_dup = False

    @override
    def close(self) -> None:
        if (
            getattr(self, "_superbasin", None) is not None
            and self._superbasin.enabled
        ):
            with contextlib.suppress(Exception):
                self._superbasin.save(self._superbasin_path)
        traj = getattr(self, "_OTFKMC__traj", None)
        if traj is not None:
            with contextlib.suppress(Exception):
                traj.close()
        super().close()

    def _get_apply_payload(self, rxn_key: str) -> ApplyPayload:
        payload = self._payload_cache.get(rxn_key)
        if payload is None:
            _, payload = self.network.read_event_for_apply(rxn_key)
            self._payload_cache[rxn_key] = payload
        return payload

    def _execute_recycle_misses_pool(
        self,
        system: System,
        misses: list[tuple[str, bool, np.ndarray]],
    ) -> list[RecycleResult]:
        """Run uncached local saddle recycling on ``self.worker_pool``."""
        pool = self.worker_pool
        sys_key = f"sys:{fast_state_key(system)}"
        sys_arg: Any = system
        handles: list[Any] = []
        if getattr(pool.capabilities, "is_distributed", False):
            scatter_fn = getattr(pool, "scatter", None)
            if callable(scatter_fn):
                sys_arg = scatter_fn(system, broadcast=True)
                handles.append(sys_arg)
        results: list[RecycleResult] = []
        next_idx = 0
        try:
            while next_idx < len(misses) or pool.inflight_count > 0:
                while next_idx < len(misses) and pool.has_idle:
                    rxn_key, is_forward, best_row = misses[next_idx]
                    next_idx += 1
                    info, ev = self.network.read_event(rxn_key)
                    pool.submit(
                        "run_recycle_event",
                        sys_arg,
                        ev,
                        best_row,
                        info,
                        meta=(rxn_key, is_forward),
                        cache_keys={0: sys_key},
                        is_forward=is_forward,
                    )
                if pool.inflight_count == 0:
                    break
                cap = max(16, int(pool.size) // 2)
                for res, meta_pair, exc in pool.wait_batch(
                    max_returns=min(cap, pool.inflight_count), timeout=None
                ):
                    if exc is not None:
                        rk, fwd = meta_pair
                        results.append(
                            RecycleResult(
                                rxn_key=rk,
                                is_forward=fwd,
                                success=False,
                                rate_corrected=None,
                                message=f"Recycle worker error: {exc}",
                            )
                        )
                    else:
                        results.append(res)
        finally:
            for h in handles:
                rel = getattr(h, "release", None)
                if callable(rel):
                    with contextlib.suppress(Exception):
                        rel()
        return results

    def _execute_recycle_misses(
        self,
        system: System,
        misses: list[tuple[str, bool, np.ndarray]],
        *,
        eff_workers: int,
        is_serial: bool,
    ) -> list[RecycleResult]:
        """Run uncached local saddle recycling tasks serially or in parallel."""
        if is_serial or eff_workers <= 1 or len(misses) == 1:
            out: list[RecycleResult] = []
            for rxn_key, is_forward, best_row in misses:
                info, ev = self.network.read_event(rxn_key)
                out.append(
                    recycle_event_on_system(
                        self.config,
                        system,
                        ev,
                        best_row,
                        info,
                        is_forward=is_forward,
                    )
                )
            return out

        if getattr(self, "worker_pool", None) is not None:
            return self._execute_recycle_misses_pool(system, misses)

        from rxnetgen.parallel._shm import SharedSystemHandle

        worker_cfg = (
            None
            if getattr(self.executor, "has_worker_config", False)
            else self.config
        )
        max_inflight = max(2, eff_workers * 2)
        next_idx = 0
        futures: list[Any] = []
        results: list[RecycleResult] = []
        with SharedSystemHandle.for_executor(system, self.executor) as sys_arg:
            while next_idx < len(misses) or futures:
                while next_idx < len(misses) and len(futures) < max_inflight:
                    rxn_key, is_forward, best_row = misses[next_idx]
                    next_idx += 1
                    info, ev = self.network.read_event(rxn_key)
                    futures.append(
                        self.executor.submit(
                            compute_recycle_event,
                            worker_cfg,
                            sys_arg,
                            ev,
                            best_row,
                            info,
                            is_forward=is_forward,
                        )
                    )
                if not futures:
                    break
                batch_res, futures = self.executor.wait_batch(
                    futures, max_returns=max(16, eff_workers // 2)
                )
                results.extend(batch_res)
        return results

    def _run_recycling(
        self,
        *,
        system: System,
        sys_key: str,
        channels: list[ChannelRate],
        matching_dct: dict[tuple[str, bool], np.ndarray],
        eff_workers: int,
        is_serial: bool,
    ) -> tuple[dict[tuple[str, bool], float] | None, set[tuple[str, bool]]]:
        rec_cfg = getattr(self.config, "recycling", None) or RecyclingConfig()
        if str(getattr(rec_cfg, "mode", "off")).lower() == "off":
            return None, set()
        candidates = select_recycle_candidates(
            rec_cfg,
            system,
            channels,
            matching_dct,
            self._get_apply_payload,
            self.gas_pressure_dct,
        )
        if not candidates:
            return None, set()

        overrides: dict[tuple[str, bool], float] = {}
        recycled_keys: set[tuple[str, bool]] = set()
        misses: list[tuple[str, bool, np.ndarray]] = []
        for rxn_key, is_forward, best_row in candidates:
            cached = self._recycle_cache.get(sys_key, rxn_key, is_forward)
            if cached is None:
                misses.append((rxn_key, is_forward, best_row))
            elif cached.rate_corrected is not None:
                overrides[(rxn_key, is_forward)] = float(cached.rate_corrected)
                if cached.success:
                    recycled_keys.add((rxn_key, is_forward))

        if misses:
            for res in self._execute_recycle_misses(
                system, misses, eff_workers=eff_workers, is_serial=is_serial
            ):
                self._recycle_cache.put(
                    sys_key, res.rxn_key, res.is_forward, res
                )
                if res.rate_corrected is not None:
                    overrides[(res.rxn_key, res.is_forward)] = float(
                        res.rate_corrected
                    )
                    if res.success:
                        recycled_keys.add((res.rxn_key, res.is_forward))
                self.logger.info(self._reformat_message(res.message))

        if not overrides:
            return None, recycled_keys
        tot_after = sum(
            ch.total_rate(self.gas_pressure_dct, overrides) for ch in channels
        )
        if tot_after <= 0.0:
            self.logger.warning(
                self._reformat_message(
                    "All recycled channels collapsed to zero rate; "
                    "falling back to cataloged rates for this step."
                )
            )
            return None, set()
        return overrides, recycled_keys

    @property
    def istep(self) -> int:
        return len(self.__df_data) - 1

    def _prepare_step_and_check_stop(
        self, atoms: Atoms | None
    ) -> System | None:
        """Resolve ``System``, persist CSV/trajectory, check termination."""
        from rxnetgen.runner.common._engine import persist_kmc_info_rows

        df_data = self.__df_data
        system = (
            self._inc_state.current_system
            if self._inc_state.current_system is not None
            else self.get_system_for(atoms)
        )
        self._inc_state.current_system = system
        self.__persisted_info_rows = persist_kmc_info_rows(
            self.__info_path, df_data, self.__persisted_info_rows
        )
        if self.__skip_restart_traj_dup:
            self.__skip_restart_traj_dup = False
        else:
            self.__traj.write(system.to_ase())
            backend = getattr(self.__traj, "backend", None)
            fd = getattr(backend, "fd", None)
            if fd is not None and hasattr(fd, "flush"):
                with contextlib.suppress(Exception):
                    fd.flush()

        if df_data[-1].time > float(self.config.max_times):
            self.logger.info(
                self._reformat_message(
                    f"Max time {self.config.max_times:.2f}"
                    f"(now={df_data[-1].time:.2f}) is "
                    "reached, stop the KMC simulation."
                )
            )
            return None
        if self.istep >= int(self.config.max_steps):
            self.logger.info(
                self._reformat_message(
                    f"Max steps {self.config.max_steps} is "
                    "reached, stop the KMC simulation."
                )
            )
            return None
        return system

    def _run_step_exploration(
        self, system: System, otfkmc_info: OTFKMCInfo
    ) -> tuple[bool, float]:
        """Run incremental, rigid-substrate O(1), or full exploration."""
        start = perf_counter()
        sub_policy = getattr(self, "_substrate_policy", None)
        rigid_key: str | None = None
        if (
            sub_policy is not None
            and sub_policy.use_rigid_substrate_key
            and sub_policy.n_clean_substrate is not None
        ):
            from rxnetgen.runner.common._substrate import (
                build_substrate_reference,
                canonical_rigid_substrate_key,
            )

            if self._substrate_reference is None:
                self._substrate_reference = build_substrate_reference(
                    system,
                    n_clean_substrate=sub_policy.n_clean_substrate,
                    parse_bonds=self.config.bonds,
                )
            rigid_key = canonical_rigid_substrate_key(
                system,
                n_clean_substrate=sub_policy.n_clean_substrate,
                reference_substrate=self._substrate_reference,
                bonds=self.config.bonds,
            )
            if rigid_key in self._explored_rigid_keys:
                cached_e = self._explored_rigid_keys[rigid_key]
                otfkmc_info.energy_real = cached_e
                otfkmc_info.cost_exploration = perf_counter() - start
                self.logger.info(
                    self._reformat_message(
                        f"O(1) rigid-substrate cache hit for {rigid_key}; "
                        "skipping redundant exploration."
                    )
                )
                return True, cached_e

        local_mask = self._inc_state.local_active_mask_for_exploration(
            self.config, system
        )
        if local_mask is not None:
            try:
                expl_success, energy_real = self.explore(
                    system, active_mask=local_mask
                )
            except TypeError:
                expl_success, energy_real = self.explore(system)
        else:
            expl_success, energy_real = self.explore(system)
        if expl_success and rigid_key is not None:
            self._explored_rigid_keys[rigid_key] = float(energy_real)
        otfkmc_info.energy_real = energy_real
        elapsed = perf_counter() - start
        otfkmc_info.cost_exploration = elapsed
        sys_log_key = fast_state_key(system)
        if expl_success:
            self._inc_state.has_completed_full_exploration = True
            self.logger.info(
                self._reformat_message(
                    f"Exploration finished by {elapsed:.2f} s "
                    f"for system={sys_log_key}"
                )
            )
            self.logger.info(self._reformat_message("-" * self._log_length))
        else:
            self.logger.warning(
                self._reformat_message(
                    f"Exploration failed by {elapsed:.2f} s "
                    f"for system={sys_log_key}"
                )
            )
        return expl_success, energy_real

    def _run_global_match_chunks_pool(
        self,
        system: System,
        slices: list[list[tuple[str, float]]],
        pattern_store: dict[str, Any],
    ) -> list[tuple[str, float, np.ndarray | None]]:
        """Dispatch deduplicated pattern-match chunks onto ``worker_pool``."""
        pool = self.worker_pool
        sys_key = f"sys:{fast_state_key(system)}"
        pat_key = f"pat:{self._pattern_cache_ver}"
        sys_arg: Any = system
        pat_arg: Any = dict(pattern_store)
        handles: list[Any] = []
        if getattr(pool.capabilities, "is_distributed", False):
            scatter_fn = getattr(pool, "scatter", None)
            if callable(scatter_fn):
                sys_arg = scatter_fn(system, broadcast=True)
                pat_arg = scatter_fn(pat_arg, broadcast=True)
                handles.extend((sys_arg, pat_arg))
        out_flat: list[tuple[str, float, np.ndarray | None]] = []
        n_i = 0
        try:
            while n_i < len(slices) or pool.inflight_count > 0:
                while n_i < len(slices) and pool.has_idle:
                    sub_sp = slices[n_i]
                    n_i += 1
                    pool.submit(
                        "run_match_unique_chunk",
                        sys_arg,
                        sub_sp,
                        pat_arg,
                        meta=sub_sp,
                        cache_keys={0: sys_key, 2: pat_key},
                    )
                if pool.inflight_count == 0:
                    break
                cap = max(16, int(pool.size) // 2)
                for c_res, _, exc in pool.wait_batch(
                    max_returns=min(cap, pool.inflight_count), timeout=None
                ):
                    if exc is not None:
                        raise RuntimeError(
                            f"Pattern matching worker failed: {exc}"
                        ) from exc
                    out_flat.extend(c_res)
        finally:
            for h in handles:
                rel = getattr(h, "release", None)
                if callable(rel):
                    with contextlib.suppress(Exception):
                        rel()
        return out_flat

    def _run_global_match_chunks(
        self,
        system: System,
        specs_to_run: list[tuple[str, float]],
        *,
        is_serial: bool,
        eff_workers: int,
        min_chunk: int,
    ) -> list[tuple[str, float, np.ndarray | None]]:
        """Execute global pattern matching serially or across worker pool."""
        if not specs_to_run:
            return []
        pattern_store = self._pattern_cache
        if is_serial or eff_workers <= 1 or len(specs_to_run) <= min_chunk:
            return compute_match_unique_chunk(
                self.config, system, specs_to_run, pattern_store
            )
        chunk_size = max(
            1, int(getattr(self.config, "ray_match_chunk_size", 64))
        )
        eff_c = max(
            min_chunk,
            min(
                chunk_size,
                math.ceil(len(specs_to_run) / max(1, eff_workers * 2)),
            ),
        )
        slices = [
            specs_to_run[i : i + eff_c]
            for i in range(0, len(specs_to_run), eff_c)
        ]
        if getattr(self, "worker_pool", None) is not None:
            return self._run_global_match_chunks_pool(
                system, slices, pattern_store
            )
        from rxnetgen.parallel._shm import SharedSystemHandle

        w_cfg = (
            None
            if getattr(self.executor, "has_worker_config", False)
            else self.config
        )
        max_inf = max(2, eff_workers * 2)
        n_i = 0
        futs: list[Any] = []
        out_flat: list[tuple[str, float, np.ndarray | None]] = []
        with SharedSystemHandle.for_executor(system, self.executor) as sys_arg:
            while n_i < len(slices) or futs:
                while n_i < len(slices) and len(futs) < max_inf:
                    sub_sp = slices[n_i]
                    n_i += 1
                    sub_st = {pk: pattern_store[pk] for pk, _ in sub_sp}
                    futs.append(
                        self.executor.submit(
                            compute_match_unique_chunk,
                            w_cfg,
                            sys_arg,
                            sub_sp,
                            sub_st,
                        )
                    )
                if not futs:
                    break
                b_res, futs = self.executor.wait_batch(
                    futs, max_returns=max(16, eff_workers // 2)
                )
                for c_res in b_res:
                    out_flat.extend(c_res)
        return out_flat

    def _solve_step_matching(
        self,
        system: System,
        otfkmc_info: OTFKMCInfo,
    ) -> tuple[dict[tuple[str, bool], np.ndarray], str, bool, int]:
        """Match cataloged patterns against ``system`` and filter clashes."""
        from rxnetgen.runner.common._engine import (
            filter_matching_steric_clashes,
        )

        start = perf_counter()
        reuse_mode = str(
            getattr(self.config.event, "reuse_mode", "subgraph")
        ).lower()
        sys_sig = system_match_signature(system)
        use_tol = float(self.config.geometry.tolerance) > 0.0
        pat_to_rxns: dict[tuple[str, float], list[tuple[str, bool]]] = (
            defaultdict(list)
        )
        pattern_store = self._pattern_cache
        nsubmit = 0
        for rxn_key in self.network.metadata.table.key_rxn:
            info = self.network.read_event_info(rxn_key)
            tol = (
                float(
                    _tolerance_for_cluster(
                        self.config, self.network, info.for_cluster
                    )
                )
                if use_tol
                else 0.0
            )
            for is_forward, pat_key in (
                (True, info.key_r),
                (False, info.key_p),
            ):
                nsubmit += 1
                if pat_key not in pattern_store:
                    pattern_store[pat_key] = self.network.read_sysgraph(
                        pat_key, "minima", True
                    )
                    self._pattern_cache_ver += 1
                if pattern_can_match_system(
                    sys_sig,
                    pattern_store[pat_key],
                    tolerance=tol,
                    reuse_mode=reuse_mode,
                ):
                    pat_to_rxns[(pat_key, tol)].append((rxn_key, is_forward))

        unique_specs = list(pat_to_rxns.keys())
        is_serial = self._is_serial_backend()
        eff_workers = (
            self._window_size()
            if hasattr(self, "_window_size")
            else max(1, int(getattr(self.executor, "nworkers", 1)))
        )
        min_chunk = 2 if use_tol else 8
        pat_matches = self._inc_state.solve_unique_patterns(
            self.config,
            system,
            unique_specs,
            pattern_store,
            lambda sp: self._run_global_match_chunks(
                system,
                sp,
                is_serial=is_serial,
                eff_workers=eff_workers,
                min_chunk=min_chunk,
            ),
        )
        matching_dct: dict[tuple[str, bool], np.ndarray] = {}
        for (pat_key, tol), single_match_res in pat_matches.items():
            if single_match_res is None:
                continue
            if not isinstance(single_match_res, np.ndarray):
                msg = (
                    "Matching result is not a numpy array."
                    f"Its type is {type(single_match_res)}."
                )
                self.logger.error(self._reformat_message(msg))
                raise AssertionError(msg)
            for rxn_key, rxn_is_forward in pat_to_rxns[(pat_key, tol)]:
                matching_dct[(rxn_key, rxn_is_forward)] = single_match_res

        matching_dct, n_dropped = filter_matching_steric_clashes(
            self.config, system, matching_dct, self._get_apply_payload
        )
        if n_dropped > 0:
            self.logger.info(
                self._reformat_message(
                    f"Steric clash filter dropped {n_dropped} "
                    "colliding reaction channels."
                )
            )
        otfkmc_info.cost_matching = perf_counter() - start
        msg = (
            f"Matching finished for {nsubmit} reactions "
            f"({len(unique_specs)} unique patterns after pre-filter) "
            f"by {otfkmc_info.cost_matching:.2f} seconds, "
            f"got {len(matching_dct)} reactions can be applied."
        )
        self.logger.info(self._reformat_message(msg))
        if len(matching_dct) == 0:
            msg = "No reaction can be applied."
            self.logger.error(self._reformat_message(msg))
            raise AssertionError(msg)
        self.logger.info(self._reformat_message("-" * self._log_length))
        return matching_dct, reuse_mode, is_serial, eff_workers

    def _select_and_apply_kmc_transition(
        self,
        system: System,
        sys_key: str,
        rec_cfg: RecyclingConfig,
        sb_decision: SuperbasinDecision,
        channels: list[ChannelRate],
        matching_dct: dict[tuple[str, bool], np.ndarray],
        nmatched_override: dict[tuple[str, bool], int] | None,
    ) -> tuple[
        pd.DataFrame | None,
        str,
        bool,
        float,
        float,
        np.ndarray | None,
        Any,
        ApplyPayload,
        Atoms,
        float,
        IncrementalTransition,
        bool,
        str,
    ]:
        """Select channel via MCAMC/BKL, apply it, and verify product graph."""
        from rxnetgen.runner.common._engine import (
            compute_product_must_intersect,
        )

        verify_prod = bool(getattr(rec_cfg, "verify_product_graph", False))
        max_retries = (
            max(0, int(getattr(rec_cfg, "max_apply_retries", 3)))
            if verify_prod
            else 0
        )
        blocked_channels: set[tuple[str, bool]] = set()
        for attempt_idx in range(max_retries + 1):
            if sb_decision.mcamc_jump is not None and attempt_idx == 0:
                jump = sb_decision.mcamc_jump
                selected_rxn_key = jump.rxn_key
                rxn_is_forward = jump.is_forward
                dt, rate_tot = jump.dt, jump.rate_tot
                match_mode = jump.match_mode
                apply_base: System | Atoms = (
                    System.from_ase(
                        atoms=jump.exit_atoms,
                        parse_bonds=self.config.bonds,  # type: ignore[arg-type]
                        parse_atoms_is_outer_or_not=True,
                    )
                    if match_mode is None
                    else jump.exit_atoms
                )
                prev_state_for_sb = jump.exit_state_key
                was_mcamc_jump = True
                df: pd.DataFrame | None = None
            else:
                eff_overrides: dict[tuple[str, bool], float] | None = None
                if sb_decision.rate_overrides is not None or blocked_channels:
                    eff_overrides = dict(sb_decision.rate_overrides or {})
                    for bk in blocked_channels:
                        eff_overrides[bk] = 0.0
                df, selected_rxn_key, rxn_is_forward, dt, rate_tot = (
                    self.network.metadata.bkl_solver(
                        matching_dct=matching_dct,
                        env_pressure=self.gas_pressure_dct,
                        nmatched_override=nmatched_override,
                        rate_overrides=eff_overrides,
                    )
                )
                match_mode = matching_dct[(selected_rxn_key, rxn_is_forward)]
                apply_base = system
                prev_state_for_sb = sys_key
                was_mcamc_jump = False

            selected_info, sel_payload = self.network.read_event_for_apply(
                selected_rxn_key
            )
            eff_payload = (
                sel_payload if rxn_is_forward else sel_payload.reversed
            )
            if not rxn_is_forward:
                selected_info = selected_info.reversed
            if match_mode is not None and not isinstance(
                match_mode, np.ndarray
            ):
                msg = "The match_mode is not a numpy array."
                self.logger.error(self._reformat_message(msg))
                raise AssertionError(msg)

            sel_tol = _tolerance_for_cluster(
                self.config, self.network, selected_info.for_cluster
            )
            chosen_row = (
                select_match_row_for_apply(
                    eff_payload.R,
                    apply_base,
                    match_mode,
                    select_mode="random",
                    p_graph=eff_payload.P,
                    g_graph=eff_payload.G,
                )
                if match_mode is not None
                else None
            )
            _, _, apply_result, rmsd = compute_apply(
                config=self.config,
                system=apply_base,
                rxn_key=selected_rxn_key,
                forward=rxn_is_forward,
                match_mode=(
                    chosen_row if chosen_row is not None else match_mode
                ),
                rxn=sel_payload,
                raise_when_fail=True,
                tolerance=sel_tol,
                select_mode="random",
            )
            if not isinstance(apply_result, Atoms):
                msg = (
                    "Apply result is not a ase.Atoms object."
                    f"Its type is {type(apply_result)}."
                )
                self.logger.error(self._reformat_message(msg))
                raise AssertionError(msg)
            cand_transition = advance_system_incrementally(
                self.config,
                system,
                apply_result,
                payload=eff_payload,
                selected_row=chosen_row,
                was_mcamc_jump=was_mcamc_jump,
            )
            if verify_prod and not was_mcamc_jump:
                prod_must = compute_product_must_intersect(
                    system, cand_transition, eff_payload, chosen_row
                )
                if not verify_applied_product(
                    self.config,
                    cand_transition.next_system,
                    eff_payload.P,
                    tolerance=sel_tol,
                    must_intersect=prod_must,
                ):
                    self.logger.warning(
                        self._reformat_message(
                            "Product-graph verification failed for "
                            f"rxn={selected_rxn_key} (fwd={rxn_is_forward}, "
                            f"attempt={attempt_idx + 1}/{max_retries + 1})."
                        )
                    )
                    record_reconstruction(
                        config=self.config,
                        network=self.network,
                        for_cluster=selected_info.for_cluster,
                        rmsd=float("inf"),
                        n_atoms=min(len(eff_payload.R), len(eff_payload.P)),
                    )
                    blocked_channels.add((selected_rxn_key, rxn_is_forward))
                    rem_ov = dict(sb_decision.rate_overrides or {})
                    for bk in blocked_channels:
                        rem_ov[bk] = 0.0
                    rem_rate = sum(
                        ch.total_rate(self.gas_pressure_dct, rem_ov)
                        for ch in channels
                    )
                    if attempt_idx < max_retries and rem_rate > 0.0:
                        continue
                    msg = (
                        "All candidate channels failed product-graph "
                        f"verification at step {self.istep}."
                    )
                    self.logger.error(self._reformat_message(msg))
                    raise RuntimeError(msg)

            return (
                df,
                selected_rxn_key,
                rxn_is_forward,
                dt,
                rate_tot,
                match_mode,
                selected_info,
                eff_payload,
                apply_result,
                rmsd,
                cand_transition,
                was_mcamc_jump,
                prev_state_for_sb,
            )

        msg = (
            "All candidate channels failed product-graph "
            f"verification at step {self.istep}."
        )
        self.logger.error(self._reformat_message(msg))
        raise RuntimeError(msg)

    def _finalize_kmc_step(
        self,
        *,
        otfkmc_info: OTFKMCInfo,
        step_start: float,
        df: pd.DataFrame | None,
        sb_decision: SuperbasinDecision,
        recycled_keys: set[tuple[str, bool]],
        channels: list[ChannelRate],
        selected_rxn_key: str,
        rxn_is_forward: bool,
        dt: float,
        rate_tot: float,
        match_mode: np.ndarray | None,
        selected_info: Any,
        eff_payload: ApplyPayload,
        rmsd: float,
        cand_transition: IncrementalTransition,
        was_mcamc_jump: bool,
        prev_state_for_sb: str,
    ) -> None:
        """Log, update gas/reconstruction/superbasin state, and record step."""
        df_data = self.__df_data
        otfkmc_info.select_rxn_key = selected_rxn_key
        otfkmc_info.select_rxn_forward = rxn_is_forward
        otfkmc_info.time = df_data[-1].time + dt
        otfkmc_info.kmc_mode = (
            "mcamc" if was_mcamc_jump else sb_decision.kmc_mode
        )
        otfkmc_info.rate_scale = float(sb_decision.rate_scale)
        otfkmc_info.superbasin_size = int(sb_decision.superbasin_size)
        otfkmc_info.recycled = (
            selected_rxn_key,
            rxn_is_forward,
        ) in recycled_keys
        if df is not None:
            self.logger.info(f"Matched dataframe: \n{df}")
        elif sb_decision.mcamc_jump is not None:
            j = sb_decision.mcamc_jump
            self.logger.info(
                f"MCAMC superbasin escape (size={j.superbasin_size}, "
                f"exit_state={j.exit_state_key}, "
                f"mean_tau={j.mean_escape_time:.4e} s, "
                f"p_exit={j.exit_probability:.4f})"
            )
        self.logger.info(f"KMC delta time: {dt} second")
        self.logger.info(f"KMC total rate: {rate_tot} /s")
        self.logger.info(f"Selected reaction is forward: {rxn_is_forward}")
        self.logger.info(f"Selected reaction: {selected_rxn_key}")
        self.logger.info(f"Selected reaction info: {selected_info}")
        self.logger.info(f"Reaction match indexes: {match_mode}")

        if eff_payload.G is not None:
            update_gas_number(eff_payload, self.gas_number_dct, self.logger)
            self.persist_gas_number_dct()
        recon_ok, recon_delta, recon_limit = record_reconstruction(
            config=self.config,
            network=self.network,
            for_cluster=selected_info.for_cluster,
            rmsd=rmsd,
            n_atoms=min(len(eff_payload.R), len(eff_payload.P)),
        )
        if not recon_ok:
            self.logger.warning(
                self._reformat_message(
                    "reconstruction_failure "
                    f"rmsd={rmsd:.4f} limit={recon_limit:.4f} "
                    f"delta={recon_delta:.4f}"
                )
            )
        next_sys = self._inc_state.record_step_transition(cand_transition)
        if self._superbasin.enabled:
            site_sig = ""
            if match_mode is not None:
                mm_arr = np.asarray(match_mode, dtype=int)
                if mm_arr.ndim == 1 and mm_arr.size > 0:
                    site_sig = ",".join(str(i) for i in sorted(mm_arr.tolist()))
            sb_next_key = state_key_for_superbasin(
                next_sys,
                tolerance=float(
                    getattr(self.config.geometry, "tolerance", 0.0)
                ),
                include_geometry=(
                    str(getattr(self.config.recycling, "mode", "off")).lower()
                    != "off"
                ),
            )
            self._superbasin.record_transition(
                prev_state=prev_state_for_sb,
                next_state=sb_next_key,
                rxn_key=selected_rxn_key,
                is_forward=rxn_is_forward,
                has_gas=eff_payload.G is not None,
                prev_channels=channels,
                env_pressure=self.gas_pressure_dct,
                was_mcamc_jump=was_mcamc_jump,
                site_signature=site_sig,
            )
            sb_every = max(
                1,
                int(getattr(self.config.superbasin, "persist_every_steps", 20)),
            )
            if (self.istep + 1) % sb_every == 0:
                self._superbasin.save(self._superbasin_path)
        self.logger.info(
            f"Apply Rxn {selected_rxn_key} "
            f"Successfully, RMSD: {rmsd:.4f}.\n {selected_info}"
        )
        otfkmc_info.cost_other = perf_counter() - step_start
        base_energy = df_data[-1].energy
        if (
            was_mcamc_jump
            and sb_decision.mcamc_jump is not None
            and np.isfinite(sb_decision.mcamc_jump.exit_state_energy)
        ):
            base_energy = float(sb_decision.mcamc_jump.exit_state_energy)
        otfkmc_info.energy = base_energy + selected_info.dE
        otfkmc_info.env_pressure_dct = json.dumps(self.gas_pressure_dct)
        df_data.append(otfkmc_info)
        self.logger.info(f"Step {self.istep} End")
        self.logger.info("=" * 50)

    @override
    def run(self) -> None:
        """Run the simulation for the given number of steps."""
        from rxnetgen.runner.common._engine import prepare_superbasin_decision

        atoms: Atoms | None = self.__atoms
        n_expl_fail = 0
        try:
            while True:
                otfkmc_info = OTFKMCInfo()
                self.logger.info("=" * self._log_length)
                self.logger.info(f"Step {self.istep} Start")
                self.logger.info("-" * self._log_length)

                system = self._prepare_step_and_check_stop(atoms)
                if system is None:
                    break

                expl_success, energy_real = self._run_step_exploration(
                    system, otfkmc_info
                )
                if not expl_success:
                    n_expl_fail += 1
                    if n_expl_fail >= _MAX_EXPLORATION_RETRIES:
                        self.logger.error(
                            self._reformat_message(
                                f"Exploration failed {n_expl_fail} times in a "
                                "row for the same system, stop the KMC "
                                "simulation."
                            )
                        )
                        break
                    continue
                n_expl_fail = 0

                matching_dct, reuse_mode, is_serial, eff_workers = (
                    self._solve_step_matching(system, otfkmc_info)
                )

                step_start = perf_counter()
                nmatched_override = compute_bkl_nmatched_override(
                    self.network, matching_dct, reuse_mode=reuse_mode
                )
                rec_cfg = (
                    getattr(self.config, "recycling", None) or RecyclingConfig()
                )
                sys_key = (
                    state_key_for_superbasin(
                        system,
                        tolerance=float(
                            getattr(self.config.geometry, "tolerance", 0.0)
                        ),
                        include_geometry=(
                            str(getattr(rec_cfg, "mode", "off")).lower()
                            != "off"
                        ),
                    )
                    if self._superbasin.enabled
                    else fast_state_key(system)
                )
                need_channels = (
                    self._superbasin.enabled
                    or str(getattr(rec_cfg, "mode", "off")).lower() != "off"
                    or bool(getattr(rec_cfg, "verify_product_graph", False))
                )
                channels = (
                    self.network.metadata.build_channels(
                        matching_dct, nmatched_override=nmatched_override
                    )
                    if need_channels
                    else []
                )
                recycle_overrides, recycled_keys = self._run_recycling(
                    system=system,
                    sys_key=sys_key,
                    channels=channels,
                    matching_dct=matching_dct,
                    eff_workers=eff_workers,
                    is_serial=is_serial,
                )
                sb_decision = prepare_superbasin_decision(
                    self._superbasin,
                    rec_cfg,
                    system,
                    sys_key,
                    energy_real,
                    channels,
                    matching_dct,
                    self.gas_pressure_dct,
                    recycle_overrides,
                )
                (
                    df,
                    selected_rxn_key,
                    rxn_is_forward,
                    dt,
                    rate_tot,
                    match_mode,
                    selected_info,
                    eff_payload,
                    atoms,
                    rmsd,
                    cand_transition,
                    was_mcamc_jump,
                    prev_state_for_sb,
                ) = self._select_and_apply_kmc_transition(
                    system,
                    sys_key,
                    rec_cfg,
                    sb_decision,
                    channels,
                    matching_dct,
                    nmatched_override,
                )
                self._finalize_kmc_step(
                    otfkmc_info=otfkmc_info,
                    step_start=step_start,
                    df=df,
                    sb_decision=sb_decision,
                    recycled_keys=recycled_keys,
                    channels=channels,
                    selected_rxn_key=selected_rxn_key,
                    rxn_is_forward=rxn_is_forward,
                    dt=dt,
                    rate_tot=rate_tot,
                    match_mode=match_mode,
                    selected_info=selected_info,
                    eff_payload=eff_payload,
                    rmsd=rmsd,
                    cand_transition=cand_transition,
                    was_mcamc_jump=was_mcamc_jump,
                    prev_state_for_sb=prev_state_for_sb,
                )
        finally:
            if self._superbasin.enabled:
                with contextlib.suppress(Exception):
                    self._superbasin.save(self._superbasin_path)
            with contextlib.suppress(Exception):
                self.__traj.close()
            with contextlib.suppress(Exception):
                self.logger.remove()
