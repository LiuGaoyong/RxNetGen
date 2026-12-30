"""The steps for the on-the-fly KMC simulation."""

from collections import defaultdict
import contextlib
import math
from pathlib import Path
from time import perf_counter
from typing import Any, override

import numpy as np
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

from rxnetgen.runner.exploration import ExplorationBase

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
        self._apply_store_ver: int = 0
        self._failed_systems: set[str] = set()
        fname = "match_apply_recorder.json"
        self.__path = self.path.joinpath(fname)
        if self.config.restart and self.__path.exists():
            self.__match_apply_recorder = (
                MatchApplyRecorder.model_validate_json(
                    json_data=self.__path.read_text(),
                )
            )
            db_systems = self.__system_dct_from_db
            self.__initial_system_dct = (
                db_systems
                if db_systems
                else {
                    sys.get_key_for_metadata(use_positions_uuid=False): sys
                    for sys in self.get_batch_system_for()
                }
            )
        else:
            self.__match_apply_recorder = MatchApplyRecorder()
            self.__match_apply_recorder.persist(self.__path)
            self.__initial_system_dct: dict[str, System] = {
                sys.get_key_for_metadata(use_positions_uuid=False): sys
                for sys in self.get_batch_system_for()
            }

    @property
    def __explred_systems(self) -> set[str]:
        return set(self.__match_apply_recorder.record.keys())

    @property
    def __system_dct_from_db(self) -> dict[str, System]:
        return {
            k: self.network.read_sysgraph(k, "system", False)  # type: ignore[misc]
            for k in self.network.db_system
        }

    def _passes_rxngen_pruning(
        self,
        system: System,
        current_count: int,
        min_energy_ev: float | None = None,
    ) -> tuple[bool, str]:
        """Apply ``config.rxngen`` combinatorial pruning guardrails."""
        rg_cfg = getattr(self.config, "rxngen", None)
        if rg_cfg is None:
            return True, ""
        max_sys = int(getattr(rg_cfg, "max_systems", -1))
        if max_sys > 0 and current_count >= max_sys:
            return False, f"max_systems={max_sys} reached"

        is_ads = getattr(system, "is_adsorbate", None)
        ads_idx = (
            np.flatnonzero(np.asarray(is_ads, dtype=bool))
            if is_ads is not None
            else np.empty(0, dtype=int)
        )
        max_ads_atoms = int(getattr(rg_cfg, "max_adsorbate_atoms", -1))
        if max_ads_atoms >= 0 and int(ads_idx.size) > max_ads_atoms:
            return (
                False,
                f"adsorbate atoms {ads_idx.size} > {max_ads_atoms}",
            )

        max_ads_mols = int(getattr(rg_cfg, "max_adsorbate_molecules", -1))
        if max_ads_mols >= 0 and ads_idx.size > 0:
            # Count connected components inside the adsorbate subgraph.
            g_sub = system.get_igraph().induced_subgraph(ads_idx.tolist())
            n_mols = len(g_sub.connected_components())
            if n_mols > max_ads_mols:
                return (
                    False,
                    f"adsorbate molecules {n_mols} > {max_ads_mols}",
                )

        max_elem = getattr(rg_cfg, "max_element_counts", None) or {}
        if max_elem and ads_idx.size > 0:
            from ase.data import chemical_symbols

            counts: dict[str, int] = defaultdict(int)
            for z in np.asarray(system.numbers, dtype=int)[ads_idx].tolist():
                counts[chemical_symbols[int(z)]] += 1
            for sym, limit in max_elem.items():
                if int(limit) >= 0 and counts.get(str(sym), 0) > int(limit):
                    return (
                        False,
                        f"adsorbate {sym} count {counts[str(sym)]} > {limit}",
                    )

        max_de = float(getattr(rg_cfg, "max_energy_above_min_ev", -1.0))
        if (
            max_de > 0.0
            and min_energy_ev is not None
            and system.energy is not None
            and float(system.energy) - float(min_energy_ev) > max_de
        ):
            return (
                False,
                f"energy {system.energy:.3f} exceeds min+{max_de:.3f} eV",
            )
        return True, ""

    @override
    def run(self) -> None:
        """Run the simulation for the given number of steps."""
        system_dct: dict[str, System] = self.__initial_system_dct
        rg_cfg = getattr(self.config, "rxngen", None)
        frontier_mode = (
            str(getattr(rg_cfg, "frontier_mode", "wave")).lower()
            if rg_cfg is not None
            else "wave"
        )
        self.__istep = 0
        for step_idx in range(self.config.max_steps):
            self.__istep = step_idx
            un_explred_systems: dict[str, System] = {
                k: v
                for k, v in system_dct.items()
                if k not in self.__explred_systems
                and k not in self._failed_systems
            }
            if len(un_explred_systems) == 0:
                msg = f"Istep={self.__istep}: No system left to explore."
                self.logger.info(self._reformat_message(msg))
                break
            # In streaming mode, process frontier in worker-sized slices so new
            # products are discovered and pruned incrementally without waves.
            if frontier_mode == "streaming":
                eff_w = max(1, self._window_size())
                slice_keys = list(un_explred_systems.keys())[: max(1, eff_w)]
                un_explred_systems = {
                    k: un_explred_systems[k] for k in slice_keys
                }
            msg = (
                f"Istep={self.__istep}: Explore "
                f"{len(un_explred_systems)} systems "
                f"(frontier_mode={frontier_mode})."
            )
            self.logger.info(self._reformat_message(msg))
            if hasattr(self, "explore_systems"):
                start = perf_counter()
                res_map = self.explore_systems(un_explred_systems)  # type: ignore[attr-defined]
                end = perf_counter()
                n_ok = 0
                for sk, (ok, _) in res_map.items():
                    if ok:
                        n_ok += 1
                        self.__match_apply_recorder.record.setdefault(sk, set())
                    else:
                        self._failed_systems.add(sk)
                        system_dct.pop(sk, None)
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
                        self.__match_apply_recorder.record.setdefault(
                            sys_key, set()
                        )
                        msg = f"Istep={self.__istep}: Exploration finished by "
                        msg += f"{end - start:.2f} s for system={sys_key}"
                        self.logger.info(self._reformat_message(msg))
                        msg = "-" * self._log_length
                        self.logger.info(self._reformat_message(msg))
                    else:
                        self._failed_systems.add(sys_key)
                        system_dct.pop(sys_key, None)
                        msg = f"Istep={self.__istep}: Exploration failed by "
                        msg += f"{end - start:.2f} s for system={sys_key}"
                        self.logger.warning(self._reformat_message(msg))
            system_dct = self.__match_and_apply(system_dct)
        self.logger.info("-" * self._log_length)
        msg = f"Istep={self.__istep}: Simulation finished."
        self.logger.info(self._reformat_message(msg))
        with contextlib.suppress(Exception):
            self.logger.remove()

    def _prepare_rxngen_apply_chunks(
        self,
        dct: dict[str, System],
        key_rxns: list[str],
    ) -> tuple[
        dict[str, Any],
        dict[str, float],
        list[tuple[str, System, list[tuple[str, bool, None]]]],
        int,
        int,
    ]:
        """Build pre-filtered ``pending_chunks`` for local ``rxngen`` step."""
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

        sys_specs: list[tuple[str, System, list[tuple[str, bool, None]]]] = []
        total_pairs = 0
        for sys_key, system in list(dct.items()):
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

        chunk_size = max(
            1, int(getattr(self.config, "ray_match_chunk_size", 64))
        )
        is_serial = self._is_serial_backend()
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
        return (
            payload_store,
            tol_store,
            pending_chunks,
            total_pairs,
            eff_workers,
        )

    def _execute_rxngen_apply_chunks_pool(
        self,
        pending_chunks: list[tuple[str, System, list[tuple[str, bool, None]]]],
        payload_store: dict[str, Any],
        tol_store: dict[str, float],
    ) -> list[tuple[str, list[Any]]]:
        """Run ``run_apply_chunk`` across ``self.worker_pool`` with caching."""
        pool = self.worker_pool
        self._apply_store_ver += 1
        ver = self._apply_store_ver
        ev_key = f"ev:{ver}"
        tol_key = f"tol:{ver}"
        is_dist = bool(getattr(pool.capabilities, "is_distributed", False))
        scatter_fn = getattr(pool, "scatter", None) if is_dist else None
        handles: list[Any] = []
        ev_arg: Any = dict(payload_store)
        tol_arg: Any = dict(tol_store)
        if callable(scatter_fn):
            ev_arg = scatter_fn(ev_arg, broadcast=True)
            tol_arg = scatter_fn(tol_arg, broadcast=True)
            handles.extend((ev_arg, tol_arg))
        sys_args: dict[str, Any] = {}
        completed_chunks: list[tuple[str, list[Any]]] = []
        next_idx = 0
        try:
            while next_idx < len(pending_chunks) or pool.inflight_count > 0:
                while next_idx < len(pending_chunks) and pool.has_idle:
                    sys_key, system, chunk = pending_chunks[next_idx]
                    next_idx += 1
                    s_arg = sys_args.get(sys_key)
                    if s_arg is None:
                        s_arg = (
                            scatter_fn(system, broadcast=True)
                            if callable(scatter_fn)
                            else system
                        )
                        if callable(scatter_fn):
                            handles.append(s_arg)
                        sys_args[sys_key] = s_arg
                    pool.submit(
                        "run_apply_chunk",
                        s_arg,
                        chunk,
                        ev_arg,
                        tol_arg,
                        meta=sys_key,
                        cache_keys={
                            0: f"sys:{sys_key}",
                            2: ev_key,
                            3: tol_key,
                        },
                        raise_when_fail=False,
                        parse_new_system=True,
                    )
                if pool.inflight_count == 0:
                    break
                cap = max(16, int(pool.size) // 2)
                for res_chunk, sk_done, exc in pool.wait_batch(
                    max_returns=min(cap, pool.inflight_count), timeout=None
                ):
                    if exc is not None:
                        raise RuntimeError(
                            f"Apply worker failed for system={sk_done}: {exc}"
                        ) from exc
                    completed_chunks.append((str(sk_done), res_chunk))
        finally:
            for h in handles:
                rel = getattr(h, "release", None)
                if callable(rel):
                    with contextlib.suppress(Exception):
                        rel()
        return completed_chunks

    def _execute_rxngen_apply_chunks(
        self,
        pending_chunks: list[tuple[str, System, list[tuple[str, bool, None]]]],
        payload_store: dict[str, Any],
        tol_store: dict[str, float],
        *,
        eff_workers: int,
    ) -> list[tuple[str, list[Any]]]:
        """Run ``compute_apply_chunk`` serially or over worker pool."""
        is_serial = self._is_serial_backend()
        if is_serial or eff_workers <= 1 or len(pending_chunks) <= 1:
            return [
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
                for sys_key, system, chunk in pending_chunks
            ]

        if getattr(self, "worker_pool", None) is not None:
            return self._execute_rxngen_apply_chunks_pool(
                pending_chunks, payload_store, tol_store
            )

        from rxnetgen.parallel._shm import SharedSystemHandle

        worker_cfg = (
            None
            if getattr(self.executor, "has_worker_config", False)
            else self.config
        )
        max_inflight = max(2, eff_workers * 2)
        rem_per_sys: dict[str, int] = defaultdict(int)
        for sk_c, _, _ in pending_chunks:
            rem_per_sys[sk_c] += 1
        shm_handles: dict[str, SharedSystemHandle] = {}
        fut_to_sys: dict[Any, str] = {}
        futures: list[Any] = []
        completed_chunks: list[tuple[str, list[Any]]] = []
        next_idx = 0
        try:
            while next_idx < len(pending_chunks) or futures:
                while (
                    next_idx < len(pending_chunks)
                    and len(futures) < max_inflight
                ):
                    sys_key, system, chunk = pending_chunks[next_idx]
                    next_idx += 1
                    handle = shm_handles.get(sys_key)
                    if handle is None:
                        handle = SharedSystemHandle.for_executor(
                            system, self.executor
                        )
                        shm_handles[sys_key] = handle
                    sub_payloads = {rk: payload_store[rk] for rk, _, _ in chunk}
                    sub_tols = {rk: tol_store[rk] for rk, _, _ in chunk}
                    fut = self.executor.submit(
                        compute_apply_chunk,
                        worker_cfg,
                        handle.payload,
                        chunk,
                        sub_payloads,
                        sub_tols,
                        raise_when_fail=False,
                        parse_new_system=True,
                    )
                    fut_to_sys[fut] = sys_key
                    futures.append(fut)
                if not futures:
                    break
                prev_set = set(futures)
                batch_res, futures = self.executor.wait_batch(
                    futures, max_returns=max(16, eff_workers // 2)
                )
                for dfut in prev_set - set(futures):
                    sk_done = fut_to_sys.pop(dfut, "")
                    if sk_done:
                        rem_per_sys[sk_done] -= 1
                        if rem_per_sys[sk_done] <= 0:
                            h_done = shm_handles.pop(sk_done, None)
                            if h_done is not None:
                                h_done.__exit__(None, None, None)
                for res_chunk in batch_res:
                    completed_chunks.append(("", res_chunk))
        finally:
            for h_rem in shm_handles.values():
                h_rem.__exit__(None, None, None)
            shm_handles.clear()
        return completed_chunks

    def _harvest_rxngen_apply_results(
        self,
        dct: dict[str, System],
        completed_chunks: list[tuple[str, list[Any]]],
        payload_store: dict[str, Any],
    ) -> bool:
        """Record generated systems and L3a reconstruction outcomes."""
        recon_updated = False
        for sys_key_hint, res_chunk in completed_chunks:
            for rxn_key, forward, apply_result, rmsd in res_chunk:
                if sys_key_hint:
                    self.__match_apply_recorder.record.setdefault(
                        sys_key_hint, set()
                    ).add((rxn_key, forward))
                if isinstance(apply_result, System | Atoms):
                    from rxnetgen.runner.common._substrate import (
                        apply_substrate_policy_to_graph,
                        strip_all_fixed_for_graphatoms,
                    )

                    new_system: System = (
                        apply_substrate_policy_to_graph(
                            self.config, apply_result
                        )
                        if isinstance(apply_result, System)
                        else apply_substrate_policy_to_graph(
                            self.config,
                            System.from_ase(
                                strip_all_fixed_for_graphatoms(apply_result),
                                parse_bonds=self.config.bonds,  # type: ignore[arg-type]
                                parse_atoms_is_outer_or_not=True,
                            ),
                        )
                    )  # type: ignore[assignment]
                    new_sys_key = new_system.get_key_for_metadata(False)
                    if new_sys_key not in dct:
                        energies = [
                            float(s.energy)
                            for s in dct.values()
                            if s.energy is not None
                        ]
                        min_e = min(energies) if energies else None
                        ok_keep, prune_reason = self._passes_rxngen_pruning(
                            new_system, len(dct), min_energy_ev=min_e
                        )
                        if not ok_keep:
                            self.logger.info(
                                self._reformat_message(
                                    f"Pruned candidate system={new_sys_key}: "
                                    f"{prune_reason}"
                                )
                            )
                            continue
                        dct[new_sys_key] = new_system
                    info = self.network.read_event_info(rxn_key)
                    pl = payload_store[rxn_key]
                    recon_ok, recon_delta, recon_limit = record_reconstruction(
                        config=self.config,
                        network=self.network,
                        for_cluster=info.for_cluster,
                        rmsd=rmsd,
                        n_atoms=min(len(pl.R), len(pl.P)),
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
                    msg = (
                        f"Apply for rxn_key={rxn_key}(fwd={forward}) "
                        f"Successfully, RMSD={rmsd:.4f}, System={new_sys_key}"
                    )
                    self.logger.info(self._reformat_message(msg))
                elif isinstance(apply_result, str):
                    msg = (
                        f"Apply for rxn_key={rxn_key}(fwd={forward}) "
                        f"failed. Its error message is '{apply_result}'."
                    )
                    self.logger.info(self._reformat_message(msg))
                else:
                    msg = (
                        "Apply result is not a ase.Atoms/System/str object."
                        f"Its type is {type(apply_result)}."
                    )
                    self.logger.error(self._reformat_message(msg))
                    raise AssertionError(msg)
        return recon_updated

    def __match_and_apply(self, dct: dict[str, System]) -> dict[str, System]:
        start = perf_counter()
        key_rxns = list(self.network.metadata.table.key_rxn)
        if not key_rxns:
            self.__match_apply_recorder.persist(self.__path)
            return dct

        (
            payload_store,
            tol_store,
            pending_chunks,
            total_pairs,
            eff_workers,
        ) = self._prepare_rxngen_apply_chunks(dct, key_rxns)
        msg = (
            f"Istep={self.__istep}: Submit {total_pairs} match and apply pairs "
            f"in {len(pending_chunks)} chunks by "
            f"{perf_counter() - start:.2f} seconds"
        )
        self.logger.info(self._reformat_message(msg))

        completed_chunks = self._execute_rxngen_apply_chunks(
            pending_chunks,
            payload_store,
            tol_store,
            eff_workers=eff_workers,
        )
        recon_updated = self._harvest_rxngen_apply_results(
            dct, completed_chunks, payload_store
        )
        use_tol = float(self.config.geometry.tolerance) > 0.0
        if (
            recon_updated
            and use_tol
            and bool(self.config.geometry.reconstruction_check)
        ):
            self.network.persistence_equivalence()

        for sys_key, _, chunk in pending_chunks:
            rec = self.__match_apply_recorder.record.setdefault(sys_key, set())
            for rxn_key, forward, _ in chunk:
                rec.add((rxn_key, forward))
        self.__match_apply_recorder.persist(self.__path)
        return dct
