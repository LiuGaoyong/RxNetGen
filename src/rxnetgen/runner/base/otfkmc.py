"""The steps for the on-the-fly KMC simulation."""

from collections import defaultdict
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
from rxnetgen.runner.common._recycling import (
    RecycleCache,
    RecycleResult,
    compute_recycle_event,
    filter_steric_clashes,
    recycle_event_on_system,
    select_recycle_candidates,
    verify_applied_product,
)
from rxnetgen.reaction import Adsorption, ApplyPayload, Desorption
from graphatoms.utils.bytestool import atomic_write

from ._expl import ExplorationBase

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
        self.__traj_path = self.path.joinpath("otfkmc.traj")
        self.__info_path = self.path.joinpath("info.csv")
        if self.config.restart and self.__info_path.exists():
            self.__df_data = [
                OTFKMCInfo(**row.to_dict())  # type: ignore
                for _, row in pd.read_csv(self.__info_path).iterrows()
            ]
            self.__traj = TrajectoryWriter(self.__traj_path, mode="a")
            if len(self.__df_data) > 0:
                self.__atoms = read(self.__traj_path, index=-1)  # type:ignore
                assert isinstance(self.__atoms, Atoms)
            else:
                self.__atoms = None
            if self._superbasin.enabled and self._superbasin_path.exists():
                self._superbasin.load(self._superbasin_path)
        else:
            self.__traj = TrajectoryWriter(self.__traj_path, mode="w")
            self.__df_data: list[OTFKMCInfo] = [OTFKMCInfo()]
            self.__atoms: Atoms | None = None

    def _get_apply_payload(self, rxn_key: str) -> ApplyPayload:
        payload = self._payload_cache.get(rxn_key)
        if payload is None:
            _, payload = self.network.read_event_for_apply(rxn_key)
            self._payload_cache[rxn_key] = payload
        return payload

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
            results: list[RecycleResult] = []
            if is_serial or eff_workers <= 1 or len(misses) == 1:
                for rxn_key, is_forward, best_row in misses:
                    info, ev = self.network.read_event(rxn_key)
                    results.append(
                        recycle_event_on_system(
                            self.config,
                            system,
                            ev,
                            best_row,
                            info,
                            is_forward=is_forward,
                        )
                    )
            else:
                worker_cfg = (
                    None
                    if getattr(self.executor, "has_worker_config", False)
                    else self.config
                )
                futures = []
                for rxn_key, is_forward, best_row in misses:
                    info, ev = self.network.read_event(rxn_key)
                    futures.append(
                        self.executor.submit(
                            compute_recycle_event,
                            worker_cfg,
                            system,
                            ev,
                            best_row,
                            info,
                            is_forward=is_forward,
                        )
                    )
                while futures:
                    batch_res, futures = self.executor.wait_batch(futures)
                    results.extend(batch_res)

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
    def istep(self) -> int:  #  the current step number
        return len(self.__df_data) - 1

    @override
    def run(self) -> None:
        """Run the simulation for the given number of steps."""

        atoms: Atoms | None = self.__atoms
        df_data: list[OTFKMCInfo] = self.__df_data

        if self.istep == 0:
            system = self.get_system_for(None)
            self.__traj.write(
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

                # -------------------------------------------
                # prepare: System, Persistence, Criteria
                # -------------------------------------------
                system = self.get_system_for(atoms)
                data = [i.model_dump() for i in df_data]
                atomic_write(
                    self.__info_path,
                    writer=lambda p: pd.DataFrame(data).to_csv(p),
                )
                self.__traj.write(system.to_ase())
                if df_data[-1].time > float(self.config.max_times):
                    self.logger.info(
                        self._reformat_message(
                            f"Max time {self.config.max_times:.2f}"
                            + f"(now={df_data[-1].time:.2f}) is "
                            + "reached, stop the KMC simulation."
                        )
                    )
                    break
                elif self.istep >= int(self.config.max_steps):
                    self.logger.info(
                        self._reformat_message(
                            f"Max steps {self.config.max_steps} is "
                            + "reached, stop the KMC simulation."
                        )
                    )
                    break

                # -------------------------------------------
                # 1-2 step: analyze the system & exploration
                # -------------------------------------------
                start = perf_counter()
                expl_success, energy_real = self.explore(system)
                otfkmc_info.energy_real = energy_real
                end = perf_counter()
                otfkmc_info.cost_exploration = end - start
                if expl_success:
                    msg = f"Exploration finished by {end - start:.2f} s "
                    msg += f"for system={system.get_key_for_metadata()}"
                    self.logger.info(self._reformat_message(msg))
                    msg = "-" * self._log_length
                    self.logger.info(self._reformat_message(msg))
                else:
                    msg = f"Exploration failed by {end - start:.2f} s "
                    msg += f"for system={system.get_key_for_metadata()}"
                    self.logger.warning(self._reformat_message(msg))
                    # The system is unchanged, so an unbounded retry loops
                    # forever; allow a few retries for transient failures.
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

                # -------------------------------------------
                # 3 step: graph matching (deduplicated & pre-filtered)
                # -------------------------------------------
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
                        if pattern_can_match_system(
                            sys_sig,
                            pattern_store[pat_key],
                            tolerance=tol,
                            reuse_mode=reuse_mode,
                        ):
                            pat_to_rxns[(pat_key, tol)].append(
                                (rxn_key, is_forward)
                            )

                unique_specs = list(pat_to_rxns.keys())
                chunk_size = max(
                    1, int(getattr(self.config, "ray_match_chunk_size", 64))
                )
                matching_dct: dict[tuple[str, bool], np.ndarray] = {}
                is_serial = str(self.config.parallel).lower() == "serial"
                eff_workers = (
                    self._window_size()
                    if hasattr(self, "_window_size")
                    else max(1, int(getattr(self.executor, "nworkers", 1)))
                )
                min_chunk = 2 if use_tol else 8
                if (
                    is_serial
                    or eff_workers <= 1
                    or len(unique_specs) <= min_chunk
                ):
                    chunk_results = [
                        compute_match_unique_chunk(
                            self.config, system, unique_specs, pattern_store
                        )
                    ]
                else:
                    eff_chunk = max(
                        min_chunk,
                        min(
                            chunk_size,
                            math.ceil(
                                len(unique_specs) / max(1, eff_workers * 2)
                            ),
                        ),
                    )
                    worker_cfg = (
                        None
                        if getattr(self.executor, "has_worker_config", False)
                        else self.config
                    )
                    futures: list = []
                    for i in range(0, len(unique_specs), eff_chunk):
                        sub_specs = unique_specs[i : i + eff_chunk]
                        sub_store = {
                            pk: pattern_store[pk] for pk, _ in sub_specs
                        }
                        futures.append(
                            self.executor.submit(
                                compute_match_unique_chunk,
                                worker_cfg,
                                system,
                                sub_specs,
                                sub_store,
                            )
                        )
                    chunk_results = []
                    while futures:
                        batch_res, futures = self.executor.wait_batch(futures)
                        chunk_results.extend(batch_res)
                for chunk_res in chunk_results:
                    for pat_key, tol, single_match_res in chunk_res:
                        if single_match_res is not None:
                            if not isinstance(single_match_res, np.ndarray):
                                msg = "Matching result is not a numpy array."
                                msg += f"Its type is {type(single_match_res)}."
                                self.logger.error(self._reformat_message(msg))
                                raise AssertionError(msg)
                            for rxn_key, rxn_is_forward in pat_to_rxns[
                                (pat_key, tol)
                            ]:
                                matching_dct[(rxn_key, rxn_is_forward)] = (
                                    single_match_res
                                )
                if bool(
                    getattr(self.config.geometry, "steric_clash_check", False)
                ):
                    clash_scale = float(
                        getattr(self.config.geometry, "steric_clash_scale", 0.6)
                    )
                    filtered_dct: dict[tuple[str, bool], np.ndarray] = {}
                    n_dropped = 0
                    for (rxn_key, is_forward), mm in matching_dct.items():
                        payload = self._get_apply_payload(rxn_key)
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
                            self._reformat_message(
                                f"Steric clash filter dropped {n_dropped} "
                                "colliding reaction channels."
                            )
                        )
                    matching_dct = filtered_dct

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

                # -------------------------------------------
                # 4-5 step: recycling, superbasin / BKL, apply & verify
                # -------------------------------------------
                start = perf_counter()
                nmatched_override = compute_bkl_nmatched_override(
                    self.network, matching_dct, reuse_mode=reuse_mode
                )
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
                        bkl_result = self.network.metadata.bkl_solver(
                            matching_dct=matching_dct,
                            env_pressure=self.gas_pressure_dct,
                            nmatched_override=nmatched_override,
                            rate_overrides=eff_overrides,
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

                    selected_info, sel_payload = (
                        self.network.read_event_for_apply(selected_rxn_key)
                    )
                    eff_payload = (
                        sel_payload if rxn_is_forward else sel_payload.reversed
                    )
                    if not rxn_is_forward:
                        selected_info = selected_info.reversed
                    if not isinstance(match_mode, np.ndarray):
                        msg = "The match_mode is not a numpy array."
                        self.logger.error(self._reformat_message(msg))
                        raise AssertionError(msg)

                    sel_tol = _tolerance_for_cluster(
                        self.config, self.network, selected_info.for_cluster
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
                                self._reformat_message(
                                    "Product-graph verification failed for "
                                    f"rxn={selected_rxn_key} "
                                    f"(fwd={rxn_is_forward}, "
                                    f"attempt={attempt_idx + 1}/"
                                    f"{max_retries + 1})."
                                )
                            )
                            record_reconstruction(
                                config=self.config,
                                network=self.network,
                                for_cluster=selected_info.for_cluster,
                                rmsd=float("inf"),
                                n_atoms=min(
                                    len(eff_payload.R), len(eff_payload.P)
                                ),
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

                if isinstance(apply_result, Atoms):
                    atoms = apply_result
                else:
                    msg = "Apply result is not a ase.Atoms object."
                    msg += f"Its type is {type(apply_result)}."
                    self.logger.error(self._reformat_message(msg))
                    raise AssertionError(msg)
                if eff_payload.G is not None:
                    update_gas_number(
                        eff_payload,
                        self.gas_number_dct,
                        self.logger,
                    )
                    # Persist now so a restart does not reuse stale gas counts.
                    self.persist_gas_number_dct()
                n_recon = min(len(eff_payload.R), len(eff_payload.P))
                recon_ok, recon_delta, recon_limit = record_reconstruction(
                    config=self.config,
                    network=self.network,
                    for_cluster=selected_info.for_cluster,
                    rmsd=rmsd,
                    n_atoms=n_recon,
                )
                if not recon_ok:
                    self.logger.warning(
                        self._reformat_message(
                            "reconstruction_failure "
                            f"rmsd={rmsd:.4f} limit={recon_limit:.4f} "
                            f"delta={recon_delta:.4f}"
                        )
                    )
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
                    f"Apply Rxn {selected_rxn_key} "
                    + f"Successfully, RMSD: {rmsd:.4f}.\n {selected_info}"
                )
                otfkmc_info.cost_other = perf_counter() - start
                otfkmc_info.energy = df_data[-1].energy + selected_info.dE
                otfkmc_info.env_pressure_dct = json.dumps(self.gas_pressure_dct)
                df_data.append(otfkmc_info)  # `istep += 1`
                self.logger.info(f"Step {self.istep} End")
                self.logger.info("=" * 50)
        finally:
            self.__traj.close()
