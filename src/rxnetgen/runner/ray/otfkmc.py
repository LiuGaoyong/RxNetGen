"""Ray-native on-the-fly KMC runner."""

from __future__ import annotations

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
from rxnetgen.reaction import ApplyPayload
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
from rxnetgen.runner.common._recycling import (
    RecycleCache,
    RecycleResult,
    filter_steric_clashes,
    select_recycle_candidates,
    verify_applied_product,
)
from graphatoms.system import SysGraph, System
from graphatoms.utils.bytestool import atomic_write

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
            self._traj = TrajectoryWriter(self._traj_path, mode="a")
            if len(self._df_data) > 0:
                atoms = read(self._traj_path, index=-1)
                assert isinstance(atoms, Atoms)
                self._atoms: Atoms | None = atoms
            else:
                self._atoms = None
            if self._superbasin.enabled and self._superbasin_path.exists():
                self._superbasin.load(self._superbasin_path)
        else:
            self._traj = TrajectoryWriter(self._traj_path, mode="w")
            self._df_data: list[OTFKMCInfo] = [OTFKMCInfo()]
            self._atoms = None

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

    def _run_recycling(
        self,
        *,
        system: System,
        sys_key: str,
        channels: list[ChannelRate],
        matching_dct: dict[tuple[str, bool], np.ndarray],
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
            if cached is not None:
                if cached.rate_corrected is not None:
                    overrides[(rxn_key, is_forward)] = float(
                        cached.rate_corrected
                    )
                    if cached.success:
                        recycled_keys.add((rxn_key, is_forward))
            else:
                misses.append((rxn_key, is_forward, best_row))

        if misses:
            ev_bundle = actor_call(
                self.actor,
                "read_events_for_recycle",
                [rk for rk, _, _ in misses],
            )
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

            for res in results:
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

    def _solve_matching(self, system: System) -> dict:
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
            return {}

        system_ref = ray.put(system)
        pattern_ref = self._pattern_ref
        pool = self.worker_pool
        chunk_size = max(
            1, int(getattr(self.config, "ray_match_chunk_size", 64))
        )
        eff_chunk = max(
            1,
            min(
                chunk_size,
                math.ceil(len(filtered_specs) / max(1, pool.size * 2)),
            ),
        )
        chunks = [
            filtered_specs[i : i + eff_chunk]
            for i in range(0, len(filtered_specs), eff_chunk)
        ]
        matching_dct: dict[tuple[str, bool], np.ndarray] = {}
        idx = 0
        while idx < len(chunks) or pool.inflight_count > 0:
            while idx < len(chunks) and pool.has_idle():
                pool.submit(
                    "run_match_unique_chunk",
                    system_ref,
                    chunks[idx],
                    pattern_ref,
                )
                idx += 1
            for res, _, exc in pool.wait_batch(
                max_returns=max(1, pool.inflight_count),
                timeout=0.0,
            ):
                if exc is not None:
                    raise exc
                for pat_key, tol, single_match_res in res:
                    if single_match_res is not None:
                        for rxn_key, rxn_is_forward in pat_to_rxns[
                            (pat_key, tol)
                        ]:
                            matching_dct[(rxn_key, rxn_is_forward)] = (
                                single_match_res
                            )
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

    @override
    def run(self) -> None:
        atoms = self._atoms
        df_data = self._df_data

        if self.istep == 0:
            system = self.get_system_for(None)
            self._traj.write(
                Atoms(
                    numbers=system.numbers,
                    positions=system.positions,
                    pbc=system.is_periodic,
                    cell=system.ase_cell,
                )
            )

        n_expl_fail = 0
        try:
            while True:
                otfkmc_info = OTFKMCInfo()
                self.logger.info("=" * self._log_length)
                self.logger.info(f"Step {self.istep} Start")
                self.logger.info("-" * self._log_length)

                system = self.get_system_for(atoms)
                data = [i.model_dump() for i in df_data]
                atomic_write(
                    self._info_path,
                    writer=lambda p: pd.DataFrame(data).to_csv(p),
                )
                self._traj.write(system.to_ase())
                if df_data[-1].time > float(self.config.max_times):
                    self.logger.info(
                        f"Max time {self.config.max_times:.2f}"
                        f"(now={df_data[-1].time:.2f}) is reached, stop."
                    )
                    break
                elif self.istep >= int(self.config.max_steps):
                    self.logger.info(
                        f"Max steps {self.config.max_steps} is reached, stop."
                    )
                    break

                start = perf_counter()
                expl_success, energy_real = self.explore(system)
                otfkmc_info.energy_real = energy_real
                end = perf_counter()
                otfkmc_info.cost_exploration = end - start
                if not expl_success:
                    self.logger.warning(
                        f"Exploration failed by {end - start:.2f} s "
                        f"for system={system.get_key_for_metadata()}"
                    )
                    # Same system next round: bound the retries (see OTFKMC).
                    n_expl_fail += 1
                    if n_expl_fail >= _MAX_EXPLORATION_RETRIES:
                        self.logger.error(
                            f"Exploration failed {n_expl_fail} times in a row "
                            "for the same system, stop the KMC simulation."
                        )
                        break
                    continue
                n_expl_fail = 0
                self.logger.info(
                    f"Exploration finished by {end - start:.2f} s "
                    f"for system={system.get_key_for_metadata()}"
                )
                self.logger.info("-" * self._log_length)

                # 3 step: graph matching
                start = perf_counter()
                matching_dct = self._solve_matching(system)
                if matching_dct and bool(
                    getattr(self.config.geometry, "steric_clash_check", False)
                ):
                    clash_scale = float(
                        getattr(self.config.geometry, "steric_clash_scale", 0.6)
                    )
                    self._ensure_payloads([rk for rk, _ in matching_dct])
                    filtered_dct: dict[tuple[str, bool], np.ndarray] = {}
                    n_dropped = 0
                    for (rxn_key, is_forward), mm in matching_dct.items():
                        payload = self._payload_cache[rxn_key]
                        eff_p = payload if is_forward else payload.reversed
                        kept = filter_steric_clashes(
                            system, eff_p, mm, scale=clash_scale
                        )
                        if kept is not None:
                            filtered_dct[(rxn_key, is_forward)] = kept
                        else:
                            n_dropped += 1
                    if n_dropped > 0:
                        self.logger.info(
                            f"Steric clash filter dropped {n_dropped} "
                            "colliding reaction channels."
                        )
                    matching_dct = filtered_dct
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

                # 4-5 step: recycling, superbasin / BKL, apply & verify
                start = perf_counter()
                rec_cfg = (
                    getattr(self.config, "recycling", None) or RecyclingConfig()
                )
                sys_key = system.get_key_for_metadata(False)
                need_channels = (
                    self._superbasin.enabled
                    or str(getattr(rec_cfg, "mode", "off")).lower() != "off"
                    or bool(getattr(rec_cfg, "verify_product_graph", False))
                )
                channels = (
                    actor_call(
                        self.actor,
                        "build_channels_for_matching",
                        matching_dct,
                    )
                    if need_channels
                    else []
                )
                recycle_overrides, recycled_keys = self._run_recycling(
                    system=system,
                    sys_key=sys_key,
                    channels=channels,
                    matching_dct=matching_dct,
                )

                if self._superbasin.enabled:
                    self._superbasin.register_state(
                        sys_key,
                        energy=energy_real,
                        atoms=system.to_ase(
                            exclude_energetics=True,
                            exclude_bond_attibutes=True,
                        ),
                        channels=channels,
                        match_modes=matching_dct,
                    )
                    sb_decision = self._superbasin.prepare_step(
                        sys_key,
                        channels,
                        self.gas_pressure_dct,
                        base_rate_overrides=recycle_overrides,
                    )
                else:
                    sb_decision = SuperbasinDecision(
                        kmc_mode="bkl",
                        rate_overrides=recycle_overrides,
                    )

                verify_prod = bool(
                    getattr(rec_cfg, "verify_product_graph", False)
                )
                max_retries = (
                    max(0, int(getattr(rec_cfg, "max_apply_retries", 3)))
                    if verify_prod
                    else 0
                )
                blocked_channels: set[tuple[str, bool]] = set()
                df: pd.DataFrame | None = None
                was_mcamc_jump = False
                prev_state_for_sb = sys_key
                selected_rxn_key = ""
                rxn_is_forward = True
                dt = 0.0
                rate_tot = 0.0
                match_mode: np.ndarray | None = None
                selected_info: Any = None
                sel_payload: ApplyPayload | None = None
                eff_payload: ApplyPayload | None = None
                apply_result: Atoms | str = ""
                rmsd = 0.0

                for attempt_idx in range(max_retries + 1):
                    if sb_decision.mcamc_jump is not None and attempt_idx == 0:
                        jump = sb_decision.mcamc_jump
                        selected_rxn_key = jump.rxn_key
                        rxn_is_forward = jump.is_forward
                        dt = jump.dt
                        rate_tot = jump.rate_tot
                        match_mode = jump.match_mode
                        apply_base: System | Atoms = jump.exit_atoms
                        prev_state_for_sb = jump.exit_state_key
                        was_mcamc_jump = True
                        df = None
                    else:
                        eff_overrides: dict[tuple[str, bool], float] | None = (
                            None
                        )
                        if (
                            sb_decision.rate_overrides is not None
                            or blocked_channels
                        ):
                            eff_overrides = dict(
                                sb_decision.rate_overrides or {}
                            )
                            for bk in blocked_channels:
                                eff_overrides[bk] = 0.0
                        if eff_overrides is not None:
                            bkl_result = actor_call(
                                self.actor,
                                "bkl_solver",
                                matching_dct,
                                self.gas_pressure_dct,
                                eff_overrides,
                            )
                        else:
                            bkl_result = actor_call(
                                self.actor,
                                "bkl_solver",
                                matching_dct,
                                self.gas_pressure_dct,
                            )
                        (
                            df,
                            selected_rxn_key,
                            rxn_is_forward,
                            dt,
                            rate_tot,
                        ) = bkl_result
                        match_mode = matching_dct[
                            (selected_rxn_key, rxn_is_forward)
                        ]
                        apply_base = system
                        prev_state_for_sb = sys_key
                        was_mcamc_jump = False

                    selected_info, sel_payload, sel_tol = actor_call(
                        self.actor,
                        "read_event_apply_info",
                        selected_rxn_key,
                    )
                    eff_payload = (
                        sel_payload if rxn_is_forward else sel_payload.reversed
                    )
                    if not rxn_is_forward:
                        selected_info = selected_info.reversed
                    if not isinstance(match_mode, np.ndarray):
                        raise AssertionError(
                            "The match_mode is not a numpy array."
                        )

                    _, _, apply_result, rmsd = compute_apply(
                        config=self.config,
                        system=apply_base,
                        rxn_key=selected_rxn_key,
                        forward=rxn_is_forward,
                        match_mode=match_mode,
                        rxn=sel_payload,
                        raise_when_fail=True,
                        tolerance=sel_tol,
                    )
                    if (
                        verify_prod
                        and not was_mcamc_jump
                        and isinstance(apply_result, Atoms)
                    ):
                        if not verify_applied_product(
                            self.config,
                            apply_result,
                            eff_payload.P,
                            tolerance=sel_tol,
                        ):
                            self.logger.warning(
                                "Product-graph verification failed for "
                                f"rxn={selected_rxn_key} "
                                f"(fwd={rxn_is_forward}, "
                                f"attempt={attempt_idx + 1}/{max_retries + 1})."
                            )
                            self._check_reconstruction(
                                selected_rxn_key, float("inf")
                            )
                            blocked_channels.add(
                                (selected_rxn_key, rxn_is_forward)
                            )
                            rem_overrides = dict(
                                sb_decision.rate_overrides or {}
                            )
                            for bk in blocked_channels:
                                rem_overrides[bk] = 0.0
                            rem_rate = sum(
                                ch.total_rate(
                                    self.gas_pressure_dct, rem_overrides
                                )
                                for ch in channels
                            )
                            if attempt_idx < max_retries and rem_rate > 0.0:
                                continue
                    break

                assert eff_payload is not None and selected_info is not None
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
                self.logger.info(
                    f"Selected reaction is forward: {rxn_is_forward}"
                )
                self.logger.info(f"Selected reaction: {selected_rxn_key}")
                self.logger.info(f"Selected reaction info: {selected_info}")
                self.logger.info(f"Reaction match indexes: {match_mode}")

                if not isinstance(apply_result, Atoms):
                    msg = "Apply result is not a ase.Atoms object."
                    msg += f"Its type is {type(apply_result)}."
                    raise AssertionError(msg)
                atoms = apply_result
                if eff_payload.G is not None:
                    update_gas_number(
                        eff_payload,
                        self.gas_number_dct,
                        self.logger,
                    )
                    self.persist_gas_number_dct()
                self._check_reconstruction(selected_rxn_key, rmsd)
                if self._superbasin.enabled:
                    next_sys = System.from_ase(
                        atoms=atoms,
                        parse_bonds=self.config.bonds,  # type: ignore
                        parse_atoms_is_outer_or_not=True,
                    )
                    self._superbasin.record_transition(
                        prev_state=prev_state_for_sb,
                        next_state=next_sys.get_key_for_metadata(False),
                        rxn_key=selected_rxn_key,
                        is_forward=rxn_is_forward,
                        has_gas=eff_payload.G is not None,
                        prev_channels=channels,
                        env_pressure=self.gas_pressure_dct,
                        was_mcamc_jump=was_mcamc_jump,
                    )
                    self._superbasin.save(self._superbasin_path)
                self.logger.info(
                    f"Apply Rxn {selected_rxn_key} Successfully, "
                    f"RMSD: {rmsd:.4f}.\n {selected_info}"
                )
                otfkmc_info.cost_other = perf_counter() - start
                otfkmc_info.energy = df_data[-1].energy + selected_info.dE
                otfkmc_info.env_pressure_dct = json.dumps(self.gas_pressure_dct)
                df_data.append(otfkmc_info)
                self.logger.info(f"Step {self.istep} End")
                self.logger.info("=" * 50)
        finally:
            self._traj.close()
