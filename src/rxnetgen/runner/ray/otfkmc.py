"""Ray-native on-the-fly KMC runner."""

from __future__ import annotations

import contextlib
import json
import math
from time import perf_counter
from typing import Any, override

import numpy as np
import pandas as pd
import ray
from ase import Atoms
from ase.io import read
from ase.io.trajectory import TrajectoryWriter

from rxnetgen.config import Config, RecyclingConfig, SuperbasinConfig
from rxnetgen.network._superbasin import (
    ChannelRate,
    SuperbasinDecision,
    SuperbasinManager,
)
from rxnetgen.reaction import (
    ApplyPayload,
    count_distinct_graph_matches,
    moved_reactant_atoms,
    select_match_row_for_apply,
)
from graphatoms.system.bonds import count_distinct_sites
from rxnetgen.runner.base.otfkmc import (
    _MAX_EXPLORATION_RETRIES,
    OTFKMCInfo,
    update_gas_number,
)
from rxnetgen.runner.common._helper import (
    compute_apply,
    pattern_can_match_system,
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
    select_recycle_candidates,
    verify_applied_product,
)
from graphatoms.system import SysGraph, System

from ._expl import RayExplorationMixin
from ._runner import RayRunnerBase
from ._tasks import actor_call

__all__ = ["RayOTFKMC", "OTFKMCInfo"]


class RayOTFKMC(RayExplorationMixin, RayRunnerBase):
    """On-the-fly KMC using a Ray-native runner and a network actor."""

    def __init__(self, *, config: Config) -> None:
        super().__init__(config=config)

    @override
    def _init_run_state(self) -> None:
        self._pattern_cache: dict[str, SysGraph] = {}
        self._pattern_ref: Any | None = None
        self._payload_cache: dict[str, ApplyPayload] = {}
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
        self._traj_path = self.path.joinpath("otfkmc.traj")
        self._info_path = self.path.joinpath("info.csv")
        if self.config.restart and self._info_path.exists():
            self._df_data = [
                OTFKMCInfo(**row.to_dict())  # type: ignore
                for _, row in pd.read_csv(self._info_path).iterrows()
            ]
            self._persisted_info_rows = len(self._df_data)
            self._traj = TrajectoryWriter(self._traj_path, mode="a")
            if len(self._df_data) > 0 and self._traj_path.exists():
                atoms = read(self._traj_path, index=-1)
                assert isinstance(atoms, Atoms)
                self._atoms: Atoms | None = atoms
                self._skip_restart_traj_dup = True
            else:
                self._atoms = None
                self._skip_restart_traj_dup = False
            if self._superbasin.enabled and self._superbasin_path.exists():
                self._superbasin.load(self._superbasin_path)
        else:
            self._traj = TrajectoryWriter(self._traj_path, mode="w")
            self._df_data: list[OTFKMCInfo] = [OTFKMCInfo()]
            self._persisted_info_rows = 0
            self._atoms = None
            self._skip_restart_traj_dup = False

    @override
    def close(self) -> None:
        if (
            getattr(self, "_superbasin", None) is not None
            and self._superbasin.enabled
        ):
            with contextlib.suppress(Exception):
                self._superbasin.save(self._superbasin_path)
        traj = getattr(self, "_traj", None)
        if traj is not None:
            with contextlib.suppress(Exception):
                traj.close()
        super().close()

    def _ensure_payloads(self, rxn_keys: list[str]) -> None:
        missing = [
            k for k in dict.fromkeys(rxn_keys) if k not in self._payload_cache
        ]
        if not missing:
            return
        new_payloads, _ = actor_call(
            self.actor,
            "export_apply_bundle_light",
            missing,
            list(self._payload_cache.keys()),
        )
        self._payload_cache.update(new_payloads)

    def _execute_ray_recycle_misses(
        self,
        system: System,
        misses: list[tuple[str, bool, np.ndarray]],
        system_ref_holder: list[Any] | None,
    ) -> list[RecycleResult]:
        """Dispatch uncached saddle recycling tasks on ``self.worker_pool``."""
        ev_bundle = actor_call(
            self.actor,
            "read_events_for_recycle",
            [rk for rk, _, _ in misses],
        )
        if system_ref_holder is not None:
            if not system_ref_holder:
                system_ref_holder.append(ray.put(system))
            system_ref = system_ref_holder[0]
        else:
            system_ref = ray.put(system)

        pool = self.worker_pool
        idx = 0
        results: list[RecycleResult] = []
        while idx < len(misses) or pool.inflight_count > 0:
            while idx < len(misses) and pool.has_idle():
                rk, fwd, row = misses[idx]
                info, ev = ev_bundle[rk]
                pool.submit(
                    "run_recycle_event",
                    system_ref,
                    ev,
                    row,
                    info,
                    is_forward=fwd,
                )
                idx += 1
            for res, _, exc in pool.wait_batch(
                max_returns=max(1, pool.inflight_count),
                timeout=0.0,
            ):
                if exc is not None:
                    raise exc
                results.append(res)
        return results

    def _run_recycling(
        self,
        *,
        system: System,
        sys_key: str,
        channels: list[ChannelRate],
        matching_dct: dict[tuple[str, bool], np.ndarray],
        system_ref_holder: list[Any] | None = None,
    ) -> tuple[dict[tuple[str, bool], float] | None, set[tuple[str, bool]]]:
        rec_cfg = getattr(self.config, "recycling", None) or RecyclingConfig()
        if str(getattr(rec_cfg, "mode", "off")).lower() == "off":
            return None, set()

        self._ensure_payloads([ch.rxn_key for ch in channels])
        candidates = select_recycle_candidates(
            rec_cfg,
            system,
            channels,
            matching_dct,
            lambda rk: self._payload_cache[rk],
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
            for res in self._execute_ray_recycle_misses(
                system, misses, system_ref_holder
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
                self.logger.info(res.message)

        if not overrides:
            return None, recycled_keys
        tot_after = sum(
            ch.total_rate(self.gas_pressure_dct, overrides) for ch in channels
        )
        if tot_after <= 0.0:
            self.logger.warning(
                "All recycled channels collapsed to zero rate; "
                "falling back to cataloged rates for this step."
            )
            return None, set()
        return overrides, recycled_keys

    @property
    def istep(self) -> int:
        return len(self._df_data) - 1

    def _run_ray_global_match_batch(
        self,
        system: System,
        specs_to_run: list[tuple[str, float]],
        system_ref_holder: list[Any] | None,
    ) -> list[tuple[str, float, np.ndarray | None]]:
        """Dispatch global match chunks onto ``self.worker_pool``."""
        if not specs_to_run:
            return []
        if system_ref_holder is not None:
            if not system_ref_holder:
                system_ref_holder.append(ray.put(system))
            sys_ref = system_ref_holder[0]
        else:
            sys_ref = ray.put(system)
        pat_ref = self._pattern_ref
        pool = self.worker_pool
        c_size = max(1, int(getattr(self.config, "ray_match_chunk_size", 64)))
        e_chunk = max(
            1,
            min(c_size, math.ceil(len(specs_to_run) / max(1, pool.size * 2))),
        )
        sub_chunks = [
            specs_to_run[i : i + e_chunk]
            for i in range(0, len(specs_to_run), e_chunk)
        ]
        out_flat: list[tuple[str, float, np.ndarray | None]] = []
        c_idx = 0
        while c_idx < len(sub_chunks) or pool.inflight_count > 0:
            while c_idx < len(sub_chunks) and pool.has_idle():
                pool.submit(
                    "run_match_unique_chunk",
                    sys_ref,
                    sub_chunks[c_idx],
                    pat_ref,
                )
                c_idx += 1
            for res_batch, _, exc in pool.wait_batch(
                max_returns=max(1, pool.inflight_count),
                timeout=0.0,
            ):
                if exc is not None:
                    raise exc
                out_flat.extend(res_batch)
        return out_flat

    def _solve_matching(
        self,
        system: System,
        *,
        system_ref_holder: list[Any] | None = None,
    ) -> dict:
        key_rxns = actor_call(self.actor, "key_rxn")
        if not key_rxns:
            return {}
        pattern_cache = getattr(self, "_pattern_cache", None)
        if pattern_cache is None:
            pattern_cache = {}
            self._pattern_cache = pattern_cache
        unique_pat_specs, pat_to_rxns, new_patterns = actor_call(
            self.actor,
            "export_dedup_match_bundle",
            key_rxns,
            list(pattern_cache.keys()),
        )
        if not unique_pat_specs:
            return {}
        if new_patterns or getattr(self, "_pattern_ref", None) is None:
            pattern_cache.update(new_patterns)
            self._pattern_ref = ray.put(pattern_cache)

        reuse_mode = str(
            getattr(self.config.event, "reuse_mode", "subgraph")
        ).lower()
        sys_sig = system_match_signature(system)
        filtered_specs = [
            (pat_key, tol)
            for pat_key, tol in unique_pat_specs
            if pattern_can_match_system(
                sys_sig,
                pattern_cache[pat_key],
                tolerance=tol,
                reuse_mode=reuse_mode,
            )
        ]
        if not filtered_specs:
            self._inc_state.solve_unique_patterns(
                self.config, system, [], pattern_cache, lambda _sp: []
            )
            return {}

        pat_matches = self._inc_state.solve_unique_patterns(
            self.config,
            system,
            filtered_specs,
            pattern_cache,
            lambda sp: self._run_ray_global_match_batch(
                system, sp, system_ref_holder
            ),
        )
        matching_dct: dict[tuple[str, bool], np.ndarray] = {}
        for (pat_key, tol), single_match_res in pat_matches.items():
            if single_match_res is not None:
                for rxn_key, rxn_is_forward in pat_to_rxns[(pat_key, tol)]:
                    matching_dct[(rxn_key, rxn_is_forward)] = single_match_res
        return matching_dct

    def _apply_reaction(
        self,
        system: System,
        selected_rxn_key: str,
        match_mode: np.ndarray,
        rxn_is_forward: bool,
    ) -> tuple[Atoms | str, float]:
        payload_store, tol_store = actor_call(
            self.actor, "export_apply_bundle_light", [selected_rxn_key]
        )
        results = self.worker_pool.run_one(
            "run_apply_chunk",
            system,
            [(selected_rxn_key, rxn_is_forward, match_mode)],
            payload_store,
            tol_store,
            raise_when_fail=True,
        )
        _, _, apply_result, rmsd = results[0]
        return apply_result, rmsd

    def _prepare_ray_step_and_check_stop(
        self, atoms: Atoms | None
    ) -> System | None:
        """Resolve ``System``, persist CSV/trajectory, check termination."""
        from rxnetgen.runner.common._engine import persist_kmc_info_rows

        df_data = self._df_data
        system = (
            self._inc_state.current_system
            if self._inc_state.current_system is not None
            else self.get_system_for(atoms)
        )
        self._inc_state.current_system = system
        self._persisted_info_rows = persist_kmc_info_rows(
            self._info_path, df_data, self._persisted_info_rows
        )
        if self._skip_restart_traj_dup:
            self._skip_restart_traj_dup = False
        else:
            self._traj.write(system.to_ase())

        if df_data[-1].time > float(self.config.max_times):
            self.logger.info(
                f"Max time {self.config.max_times:.2f}"
                f"(now={df_data[-1].time:.2f}) is reached, stop."
            )
            return None
        if self.istep >= int(self.config.max_steps):
            self.logger.info(
                f"Max steps {self.config.max_steps} is reached, stop."
            )
            return None
        return system

    def _run_ray_step_exploration(
        self, system: System, otfkmc_info: OTFKMCInfo
    ) -> tuple[bool, float]:
        """Run incremental or full Ray exploration for ``system``."""
        start = perf_counter()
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
        otfkmc_info.energy_real = energy_real
        elapsed = perf_counter() - start
        otfkmc_info.cost_exploration = elapsed
        sys_log_key = fast_state_key(system)
        if not expl_success:
            self.logger.warning(
                f"Exploration failed by {elapsed:.2f} s "
                f"for system={sys_log_key}"
            )
            return False, energy_real
        self._inc_state.has_completed_full_exploration = True
        self.logger.info(
            f"Exploration finished by {elapsed:.2f} s for system={sys_log_key}"
        )
        self.logger.info("-" * self._log_length)
        return True, energy_real

    def _compute_ray_nmatched_dct(
        self,
        matching_dct: dict[tuple[str, bool], np.ndarray],
        reuse_mode: str,
    ) -> dict[tuple[str, bool], int]:
        """Compute distinct site multiplicities for ``matching_dct``."""
        if reuse_mode == "graph":
            self._ensure_payloads([rk for rk, _ in matching_dct])
            out: dict[tuple[str, bool], int] = {}
            for (rk, fwd), mm in matching_dct.items():
                pl = self._payload_cache[rk]
                eff = pl if fwd else pl.reversed
                out[(rk, fwd)] = count_distinct_graph_matches(
                    mm, moved_reactant_atoms(r=eff.R, p=eff.P, g=eff.G)
                )
            return out
        return {k: count_distinct_sites(mm) for k, mm in matching_dct.items()}

    def _select_and_apply_ray_kmc_transition(
        self,
        system: System,
        sys_key: str,
        rec_cfg: RecyclingConfig,
        sb_decision: SuperbasinDecision,
        channels: list[ChannelRate],
        matching_dct: dict[tuple[str, bool], np.ndarray],
        nmatched_dct: dict[tuple[str, bool], int],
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
        """Select channel via MCAMC/Actor-BKL, apply, and verify product."""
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
                bkl_args: tuple[Any, ...] = (
                    (nmatched_dct, self.gas_pressure_dct, eff_overrides)
                    if eff_overrides is not None
                    else (nmatched_dct, self.gas_pressure_dct)
                )
                df, selected_rxn_key, rxn_is_forward, dt, rate_tot = actor_call(
                    self.actor, "bkl_solver", *bkl_args
                )
                match_mode = matching_dct[(selected_rxn_key, rxn_is_forward)]
                apply_base = system
                prev_state_for_sb = sys_key
                was_mcamc_jump = False

            selected_info, sel_payload, sel_tol = actor_call(
                self.actor, "read_event_apply_info", selected_rxn_key
            )
            eff_payload = (
                sel_payload if rxn_is_forward else sel_payload.reversed
            )
            if not rxn_is_forward:
                selected_info = selected_info.reversed
            if match_mode is not None and not isinstance(
                match_mode, np.ndarray
            ):
                raise AssertionError("The match_mode is not a numpy array.")

            chosen_row = (
                select_match_row_for_apply(
                    eff_payload.R,
                    apply_base,
                    match_mode,
                    select_mode="random",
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
                raise AssertionError(
                    "Apply result is not a ase.Atoms object."
                    f"Its type is {type(apply_result)}."
                )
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
                        "Product-graph verification failed for "
                        f"rxn={selected_rxn_key} (fwd={rxn_is_forward}, "
                        f"attempt={attempt_idx + 1}/{max_retries + 1})."
                    )
                    self._check_reconstruction(selected_rxn_key, float("inf"))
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
                    self.logger.error(msg)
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
        self.logger.error(msg)
        raise RuntimeError(msg)

    def _finalize_ray_kmc_step(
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
        df_data = self._df_data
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
        self._check_reconstruction(selected_rxn_key, rmsd)
        next_sys = self._inc_state.record_step_transition(cand_transition)
        if self._superbasin.enabled:
            self._superbasin.record_transition(
                prev_state=prev_state_for_sb,
                next_state=fast_state_key(next_sys),
                rxn_key=selected_rxn_key,
                is_forward=rxn_is_forward,
                has_gas=eff_payload.G is not None,
                prev_channels=channels,
                env_pressure=self.gas_pressure_dct,
                was_mcamc_jump=was_mcamc_jump,
            )
            sb_every = max(
                1,
                int(getattr(self.config.superbasin, "persist_every_steps", 20)),
            )
            if (self.istep + 1) % sb_every == 0:
                self._superbasin.save(self._superbasin_path)
        self.logger.info(
            f"Apply Rxn {selected_rxn_key} Successfully, "
            f"RMSD: {rmsd:.4f}.\n {selected_info}"
        )
        otfkmc_info.cost_other = perf_counter() - step_start
        otfkmc_info.energy = df_data[-1].energy + selected_info.dE
        otfkmc_info.env_pressure_dct = json.dumps(self.gas_pressure_dct)
        df_data.append(otfkmc_info)
        self.logger.info(f"Step {self.istep} End")
        self.logger.info("=" * 50)

    @override
    def run(self) -> None:
        from rxnetgen.runner.common._engine import (
            filter_matching_steric_clashes,
            prepare_superbasin_decision,
        )

        atoms = self._atoms
        n_expl_fail = 0
        try:
            while True:
                otfkmc_info = OTFKMCInfo()
                self.logger.info("=" * self._log_length)
                self.logger.info(f"Step {self.istep} Start")
                self.logger.info("-" * self._log_length)

                system = self._prepare_ray_step_and_check_stop(atoms)
                if system is None:
                    break

                expl_success, energy_real = self._run_ray_step_exploration(
                    system, otfkmc_info
                )
                if not expl_success:
                    n_expl_fail += 1
                    if n_expl_fail >= _MAX_EXPLORATION_RETRIES:
                        self.logger.error(
                            f"Exploration failed {n_expl_fail} times in a row "
                            "for the same system, stop the KMC simulation."
                        )
                        break
                    continue
                n_expl_fail = 0

                step_sys_ref: list[Any] = []
                start = perf_counter()
                matching_dct = self._solve_matching(
                    system, system_ref_holder=step_sys_ref
                )
                if matching_dct and bool(
                    getattr(self.config.geometry, "steric_clash_check", False)
                ):
                    self._ensure_payloads([rk for rk, _ in matching_dct])
                    matching_dct, n_dropped = filter_matching_steric_clashes(
                        self.config,
                        system,
                        matching_dct,
                        lambda rk: self._payload_cache[rk],
                    )
                    if n_dropped > 0:
                        self.logger.info(
                            f"Steric clash filter dropped {n_dropped} "
                            "colliding reaction channels."
                        )
                otfkmc_info.cost_matching = perf_counter() - start
                self.logger.info(
                    f"Matching finished by {otfkmc_info.cost_matching:.2f} "
                    f"seconds, got {len(matching_dct)} reactions can be "
                    "applied."
                )
                if len(matching_dct) == 0:
                    msg = "No reaction can be applied."
                    self.logger.error(msg)
                    raise AssertionError(msg)

                step_start = perf_counter()
                rec_cfg = (
                    getattr(self.config, "recycling", None) or RecyclingConfig()
                )
                reuse_mode = str(
                    getattr(self.config.event, "reuse_mode", "subgraph")
                ).lower()
                nmatched_dct = self._compute_ray_nmatched_dct(
                    matching_dct, reuse_mode
                )
                sys_key = fast_state_key(system)
                need_channels = (
                    self._superbasin.enabled
                    or str(getattr(rec_cfg, "mode", "off")).lower() != "off"
                    or bool(getattr(rec_cfg, "verify_product_graph", False))
                )
                channels = (
                    actor_call(
                        self.actor,
                        "build_channels_for_matching",
                        nmatched_dct,
                    )
                    if need_channels
                    else []
                )
                recycle_overrides, recycled_keys = self._run_recycling(
                    system=system,
                    sys_key=sys_key,
                    channels=channels,
                    matching_dct=matching_dct,
                    system_ref_holder=step_sys_ref,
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
                ) = self._select_and_apply_ray_kmc_transition(
                    system,
                    sys_key,
                    rec_cfg,
                    sb_decision,
                    channels,
                    matching_dct,
                    nmatched_dct,
                )
                self._finalize_ray_kmc_step(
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
            self._traj.close()
