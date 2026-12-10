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

from rxnetgen.config import Config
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
        else:
            self._traj = TrajectoryWriter(self._traj_path, mode="w")
            self._df_data: list[OTFKMCInfo] = [OTFKMCInfo()]
            self._atoms = None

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
                otfkmc_info.cost_matching = perf_counter() - start
                self.logger.info(
                    f"Matching finished by {perf_counter() - start:.2f} "
                    f"seconds, got {len(matching_dct)} reactions can be "
                    "applied."
                )
                if len(matching_dct) == 0:
                    msg = "No reaction can be applied."
                    self.logger.error(msg)
                    raise AssertionError(msg)

                # 4 step: select a reaction (BKL)
                start = perf_counter()
                bkl_result = actor_call(
                    self.actor,
                    "bkl_solver",
                    matching_dct,
                    self.gas_pressure_dct,
                )
                df, selected_rxn_key, rxn_is_forward, dt, rate_tot = bkl_result
                otfkmc_info.select_rxn_key = selected_rxn_key
                otfkmc_info.select_rxn_forward = rxn_is_forward
                otfkmc_info.time = df_data[-1].time + dt
                selected_info, sel_payload, sel_tol = actor_call(
                    self.actor,
                    "read_event_apply_info",
                    selected_rxn_key,
                )
                match_mode = matching_dct[(selected_rxn_key, rxn_is_forward)]
                eff_payload = (
                    sel_payload if rxn_is_forward else sel_payload.reversed
                )
                if not rxn_is_forward:
                    selected_info = selected_info.reversed
                if not isinstance(match_mode, np.ndarray):
                    raise AssertionError("The match_mode is not a numpy array.")
                self.logger.info(f"Matched dataframe: \n{df}")
                self.logger.info(f"KMC delta time: {dt} second")
                self.logger.info(f"KMC total rate: {rate_tot} /s")
                self.logger.info(
                    f"Selected reaction is forward: {rxn_is_forward}"
                )
                self.logger.info(f"Selected reaction: {selected_rxn_key}")
                self.logger.info(f"Selected reaction info: {selected_info}")
                self.logger.info(f"Reaction match indexes: {match_mode}")

                # 5. update the system directly on driver (TS-free, 0 extra RPC)
                _, _, apply_result, rmsd = compute_apply(
                    config=self.config,
                    system=system,
                    rxn_key=selected_rxn_key,
                    forward=rxn_is_forward,
                    match_mode=match_mode,
                    rxn=sel_payload,
                    raise_when_fail=True,
                    tolerance=sel_tol,
                )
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
