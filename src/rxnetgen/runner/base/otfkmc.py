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

from rxnetgen.config import Config
from rxnetgen.runner.common._helper import (
    _tolerance_for_cluster,
    compute_apply,
    compute_bkl_nmatched_override,
    compute_match_unique_chunk,
    pattern_can_match_system,
    record_reconstruction,
    system_match_signature,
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
        else:
            self.__traj = TrajectoryWriter(self.__traj_path, mode="w")
            self.__df_data: list[OTFKMCInfo] = [OTFKMCInfo()]
            self.__atoms: Atoms | None = None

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
                # 4 step: select a reaction (BKL)
                # -------------------------------------------
                start = perf_counter()
                nmatched_override = compute_bkl_nmatched_override(
                    self.network, matching_dct, reuse_mode=reuse_mode
                )
                bkl_result = self.network.metadata.bkl_solver(
                    matching_dct=matching_dct,
                    env_pressure=self.gas_pressure_dct,
                    nmatched_override=nmatched_override,
                )
                df, selected_rxn_key, rxn_is_forward, dt, rate_tot = bkl_result
                otfkmc_info.select_rxn_key = selected_rxn_key
                otfkmc_info.select_rxn_forward = rxn_is_forward
                otfkmc_info.time = df_data[-1].time + dt
                selected_info, sel_payload = self.network.read_event_for_apply(
                    selected_rxn_key
                )
                match_mode = matching_dct[(selected_rxn_key, rxn_is_forward)]
                eff_payload = (
                    sel_payload if rxn_is_forward else sel_payload.reversed
                )
                if not rxn_is_forward:
                    selected_info = selected_info.reversed
                if not isinstance(match_mode, np.ndarray):
                    msg = "The match_mode is not a numpy array."
                    self.logger.error(self._reformat_message(msg))
                    raise AssertionError(msg)
                self.logger.info(f"Matched dataframe: \n{df}")
                self.logger.info(f"KMC delta time: {dt} second")
                self.logger.info(f"KMC total rate: {rate_tot} /s")
                self.logger.info(
                    f"Selected reaction is forward: {rxn_is_forward}"
                )
                self.logger.info(f"Selected reaction: {selected_rxn_key}")
                self.logger.info(f"Selected reaction info: {selected_info}")
                self.logger.info(f"Reaction match indexes: {match_mode}")

                # -------------------------------------------
                # 5. update the system (in-memory, TS-free)
                # -------------------------------------------
                sel_tol = _tolerance_for_cluster(
                    self.config, self.network, selected_info.for_cluster
                )
                (_, _, apply_result, rmsd) = compute_apply(
                    config=self.config,
                    system=system,
                    rxn_key=selected_rxn_key,
                    forward=rxn_is_forward,
                    match_mode=match_mode,
                    rxn=sel_payload,
                    raise_when_fail=True,
                    tolerance=sel_tol,
                )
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
