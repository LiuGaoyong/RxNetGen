"""The steps for the on-the-fly KMC simulation."""

from collections import defaultdict
import math
from pathlib import Path
from time import perf_counter
from typing import Any, override

from ase import Atoms

from graphatoms.base import OurBaseModel
from rxnetgen.config import Config
from rxnetgen.runner.common._helper import (
    _tolerance_for_cluster,
    compute_apply_chunk,
    pattern_can_match_system,
    record_reconstruction,
    system_match_signature,
)
from graphatoms.system import System

from ._expl import ExplorationBase

__all__ = ["ReactionNetworkGenerator"]


class MatchApplyRecorder(OurBaseModel):
    #          system_key:  (rxn_key, is_forward)
    record: dict[str, set[tuple[str, bool]]] = defaultdict(set)

    def persist(self, path: str | Path) -> None:
        self.write_json(filename=Path(path))

    @override
    def _string(self) -> str:
        return self.record.__str__()


class ReactionNetworkGenerator(ExplorationBase):
    """The class for the reaction network exploration."""

    @override
    def __init__(self, *, config: Config) -> None:
        super().__init__(config=config)
        self._apply_payload_cache: dict[str, Any] = {}
        fname = "match_apply_recorder.json"
        self.__path = self.path.joinpath(fname)
        if not self.config.restart:
            self.__match_apply_recorder = MatchApplyRecorder()
            self.__match_apply_recorder.persist(self.__path)
            self.__initial_system_dct: dict[str, System] = {
                sys.get_key_for_metadata(use_positions_uuid=False): sys
                for sys in self.get_batch_system_for()
            }
        else:
            self.__match_apply_recorder = (
                MatchApplyRecorder.model_validate_json(
                    json_data=self.__path.read_text(),
                )
            )
            self.__initial_system_dct = self.__system_dct_from_db

    @property
    def __explred_systems(self) -> set[str]:
        return set(self.__match_apply_recorder.record.keys())

    @property
    def __system_dct_from_db(self) -> dict[str, System]:
        return {
            k: System.from_ase(
                v,
                parse_bonds=self.config.bonds,  # type: ignore
                parse_atoms_is_outer_or_not=True,
            )
            for k, v in self.network.db_system.items()
        }

    @override
    def run(self) -> None:
        """Run the simulation for the given number of steps."""
        system_dct: dict[str, System] = self.__initial_system_dct
        self.__istep = 0
        for self.__istep in range(self.config.max_steps):
            un_explred_systems: dict[str, System] = {
                k: v
                for k, v in system_dct.items()
                if k not in self.__explred_systems
            }
            if len(un_explred_systems) == 0:
                msg = f"Istep={self.__istep}: No system left to explore."
                self.logger.info(self._reformat_message(msg))
                break
            else:
                msg = f"Istep={self.__istep}: Explore "
                msg += f"{len(un_explred_systems)} systems."
                self.logger.info(self._reformat_message(msg))
            if hasattr(self, "explore_systems"):
                start = perf_counter()
                res_map = self.explore_systems(un_explred_systems)  # type: ignore[attr-defined]
                end = perf_counter()
                n_ok = sum(1 for ok, _ in res_map.values() if ok)
                msg = (
                    f"Istep={self.__istep}: Pipelined exploration finished for "
                    f"{n_ok}/{len(un_explred_systems)} systems in "
                    f"{end - start:.2f} s."
                )
                self.logger.info(self._reformat_message(msg))
            else:
                for sys_key, system in un_explred_systems.items():
                    start = perf_counter()
                    expl_success, _ = self.explore(system)
                    end = perf_counter()
                    if expl_success:
                        msg = f"Istep={self.__istep}: Exploration finished by "
                        msg += f"{end - start:.2f} s for system={sys_key}"
                        self.logger.info(self._reformat_message(msg))
                        msg = "-" * self._log_length
                        self.logger.info(self._reformat_message(msg))
                    else:
                        msg = f"Istep={self.__istep}: Exploration failed by "
                        msg += f"{end - start:.2f} s for system={sys_key}"
                        self.logger.warning(self._reformat_message(msg))
            system_dct = self.__match_and_apply(system_dct)
        self.logger.info("-" * self._log_length)
        msg = f"Istep={self.__istep}: Simulation finished."
        self.logger.info(self._reformat_message(msg))

    def __match_and_apply(self, dct: dict[str, System]) -> dict[str, System]:
        # ---------------------------------------------
        # pre-filter & batch TS-free apply chunks
        # ---------------------------------------------
        start = perf_counter()
        key_rxns = list(self.network.metadata.table.key_rxn)
        if not key_rxns:
            return dct

        use_tol = float(self.config.geometry.tolerance) > 0.0
        reuse_mode = str(
            getattr(self.config.event, "reuse_mode", "subgraph")
        ).lower()
        payload_store = self._apply_payload_cache
        tol_store: dict[str, float] = {}
        for rxn_key in key_rxns:
            if rxn_key not in payload_store:
                info, payload = self.network.read_event_for_apply(rxn_key)
                payload_store[rxn_key] = payload
            else:
                info = self.network.read_event_info(rxn_key)
            tol_store[rxn_key] = (
                float(
                    _tolerance_for_cluster(
                        self.config, self.network, info.for_cluster
                    )
                )
                if use_tol
                else 0.0
            )

        chunk_size = max(
            1, int(getattr(self.config, "ray_match_chunk_size", 64))
        )
        is_serial = str(self.config.parallel).lower() == "serial"
        sys_specs: list[tuple[str, System, list[tuple[str, bool, None]]]] = []
        total_pairs = 0
        for sys_key, system in list(dct.items()):
            # `record` is a plain dict after a restart (JSON round trip).
            record = self.__match_apply_recorder.record.setdefault(
                sys_key, set()
            )
            sys_sig = system_match_signature(system)
            specs: list[tuple[str, bool, None]] = []
            for is_forward in (True, False):
                for rxn_key in key_rxns:
                    if (rxn_key, is_forward) in record:
                        continue
                    pl = payload_store[rxn_key]
                    pat = pl.R if is_forward else pl.P
                    if not pattern_can_match_system(
                        sys_sig,
                        pat,
                        tolerance=tol_store[rxn_key],
                        reuse_mode=reuse_mode,
                    ):
                        record.add((rxn_key, is_forward))
                        continue
                    specs.append((rxn_key, is_forward, None))
            if specs:
                total_pairs += len(specs)
                sys_specs.append((sys_key, system, specs))

        eff_workers = (
            self._window_size()
            if hasattr(self, "_window_size")
            else max(1, int(getattr(self.executor, "nworkers", 1)))
        )
        min_chunk = 2 if use_tol else 4
        eff_chunk = (
            chunk_size
            if is_serial or eff_workers <= 1 or total_pairs <= min_chunk
            else max(
                min_chunk,
                min(
                    chunk_size,
                    math.ceil(total_pairs / max(1, eff_workers * 2)),
                ),
            )
        )
        pending_chunks: list[
            tuple[str, System, list[tuple[str, bool, None]]]
        ] = []
        for sys_key, system, specs in sys_specs:
            for i in range(0, len(specs), eff_chunk):
                pending_chunks.append(
                    (sys_key, system, specs[i : i + eff_chunk])
                )

        msg = (
            f"Istep={self.__istep}: Submit {total_pairs} match and apply pairs "
            f"in {len(pending_chunks)} chunks by "
            f"{perf_counter() - start:.2f} seconds"
        )
        self.logger.info(self._reformat_message(msg))

        # -----------------------------------------------------------
        # execute apply chunks (in-process for serial, pool otherwise)
        # -----------------------------------------------------------
        completed_chunks: list[tuple[str, list]] = []
        if is_serial or eff_workers <= 1 or len(pending_chunks) <= 1:
            for sys_key, system, chunk in pending_chunks:
                completed_chunks.append(
                    (
                        sys_key,
                        compute_apply_chunk(
                            self.config,
                            system,
                            chunk,
                            payload_store,
                            tol_store,
                            raise_when_fail=False,
                            parse_new_system=True,
                        ),
                    )
                )
        else:
            worker_cfg = (
                None
                if getattr(self.executor, "has_worker_config", False)
                else self.config
            )
            futures: list = []
            for sys_key, system, chunk in pending_chunks:
                sub_payloads = {rk: payload_store[rk] for rk, _, _ in chunk}
                sub_tols = {rk: tol_store[rk] for rk, _, _ in chunk}
                fut = self.executor.submit(
                    compute_apply_chunk,
                    worker_cfg,
                    system,
                    chunk,
                    sub_payloads,
                    sub_tols,
                    raise_when_fail=False,
                    parse_new_system=True,
                )
                futures.append(fut)
            while futures:
                batch_res, futures = self.executor.wait_batch(futures)
                for res_chunk in batch_res:
                    completed_chunks.append(("", res_chunk))

        recon_updated = False
        for sys_key_hint, res_chunk in completed_chunks:
            for rxn_key, forward, apply_result, rmsd in res_chunk:
                if sys_key_hint:
                    self.__match_apply_recorder.record.setdefault(
                        sys_key_hint, set()
                    ).add((rxn_key, forward))
                if isinstance(apply_result, System | Atoms):
                    new_system = (
                        apply_result
                        if isinstance(apply_result, System)
                        else System.from_ase(
                            apply_result,
                            parse_bonds=self.config.bonds,  # type: ignore
                            parse_atoms_is_outer_or_not=True,
                        )
                    )
                    new_sys_key = new_system.get_key_for_metadata(False)
                    dct[new_sys_key] = new_system
                    info = self.network.read_event_info(rxn_key)
                    pl = payload_store[rxn_key]
                    n_recon = min(len(pl.R), len(pl.P))
                    recon_ok, recon_delta, recon_limit = record_reconstruction(
                        config=self.config,
                        network=self.network,
                        for_cluster=info.for_cluster,
                        rmsd=rmsd,
                        n_atoms=n_recon,
                        persist=False,
                    )
                    recon_updated = True
                    if not recon_ok:
                        self.logger.warning(
                            self._reformat_message(
                                "reconstruction_failure "
                                f"rmsd={rmsd:.4f} limit={recon_limit:.4f} "
                                f"delta={recon_delta:.4f}"
                            )
                        )
                    msg = f"Apply for rxn_key={rxn_key}(fwd={forward}) "
                    msg += (
                        f"Successfully, RMSD={rmsd:.4f}, System={new_sys_key}"
                    )
                    self.logger.info(self._reformat_message(msg))
                elif isinstance(apply_result, str):
                    msg = f"Apply for rxn_key={rxn_key}(fwd={forward}) "
                    msg += f"failed. Its error message is '{apply_result}'."
                    self.logger.info(self._reformat_message(msg))
                else:
                    msg = "Apply result is not a ase.Atoms/System/str object."
                    msg += f"Its type is {type(apply_result)}."
                    self.logger.error(self._reformat_message(msg))
                    raise AssertionError(msg)

        if (
            recon_updated
            and use_tol
            and bool(self.config.geometry.reconstruction_check)
        ):
            self.network.persistence_equivalence()

        # Mark all submitted pairs completed after execution finishes.
        for sys_key, _, chunk in pending_chunks:
            rec = self.__match_apply_recorder.record.setdefault(sys_key, set())
            for rxn_key, forward, _ in chunk:
                rec.add((rxn_key, forward))
        self.__match_apply_recorder.persist(self.__path)
        return dct
