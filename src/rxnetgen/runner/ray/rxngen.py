"""Ray-native reaction-network generation runner."""

from __future__ import annotations

import math
from time import perf_counter
from typing import Any, override

import ray
from ase import Atoms

from rxnetgen.config import Config
from rxnetgen.runner.base.rxngen import MatchApplyRecorder
from rxnetgen.runner.common._helper import (
    pattern_can_match_system,
    system_match_signature,
)
from graphatoms.system import System

from ._expl import RayExplorationMixin
from ._runner import RayRunnerBase
from ._tasks import actor_call

__all__ = ["RayReactionNetworkGenerator"]


class RayReactionNetworkGenerator(RayExplorationMixin, RayRunnerBase):
    """Reaction-network generation using the Ray-native runner."""

    def __init__(self, *, config: Config) -> None:
        super().__init__(config=config)

    @override
    def _init_run_state(self) -> None:
        self._apply_payload_cache: dict[str, Any] = {}
        self._apply_event_ref: Any | None = None
        fname = "match_apply_recorder.json"
        self._match_apply_path = self.path.joinpath(fname)
        if not self.config.restart:
            self._match_apply_recorder = MatchApplyRecorder()
            self._match_apply_recorder.persist(self._match_apply_path)
            self._initial_system_dct: dict[str, System] = {
                sys.get_key_for_metadata(use_positions_uuid=False): sys
                for sys in self.get_batch_system_for()
            }
        else:
            self._match_apply_recorder = MatchApplyRecorder.model_validate_json(
                json_data=self._match_apply_path.read_text(),
            )
            self._initial_system_dct = self._system_dct_from_db

    @property
    def _explored_systems(self) -> set[str]:
        return set(self._match_apply_recorder.record.keys())

    @property
    def _system_dct_from_db(self) -> dict[str, System]:
        return {
            k: System.from_ase(
                v,
                parse_bonds=self.config.bonds,  # type: ignore
                parse_atoms_is_outer_or_not=True,
            )
            for k, v in actor_call(self.actor, "db_system_items").items()  # type: ignore
        }

    @override
    def run(self) -> None:
        system_dct: dict[str, System] = self._initial_system_dct
        self._istep = 0
        for self._istep in range(self.config.max_steps):
            unexplored = {
                k: v
                for k, v in system_dct.items()
                if k not in self._explored_systems
            }
            if len(unexplored) == 0:
                self.logger.info(
                    f"Istep={self._istep}: No system left to explore."
                )
                break
            self.logger.info(
                f"Istep={self._istep}: Explore {len(unexplored)} systems "
                "(cross-system pipelined)."
            )
            start = perf_counter()
            expl_map = self.explore_systems(unexplored)
            end = perf_counter()
            n_ok = sum(1 for ok, _ in expl_map.values() if ok)
            self.logger.info(
                f"Istep={self._istep}: Pipelined exploration finished for "
                f"{n_ok}/{len(unexplored)} systems in {end - start:.2f} s."
            )
            system_dct = self._match_and_apply(system_dct)
        self.logger.info("-" * self._log_length)
        self.logger.info(f"Istep={self._istep}: Simulation finished.")

    def _match_and_apply(
        self,
        dct: dict[str, System],
    ) -> dict[str, System]:
        record = self._match_apply_recorder.record
        key_rxns = actor_call(self.actor, "key_rxn")
        if not key_rxns:
            return dct

        # Gather all pending (sys_key, rxn_key, is_forward) tasks
        per_sys_specs: dict[str, list[tuple[str, bool, None]]] = {}
        needed_rxns: set[str] = set()
        for sys_key in dct:
            rec = record.setdefault(sys_key, set())
            specs: list[tuple[str, bool, None]] = []
            for is_forward in (True, False):
                for rxn_key in key_rxns:
                    if (rxn_key, is_forward) not in rec:
                        specs.append((rxn_key, is_forward, None))
                        needed_rxns.add(rxn_key)
            if specs:
                per_sys_specs[sys_key] = specs

        if not needed_rxns:
            return dct

        payload_cache = getattr(self, "_apply_payload_cache", None)
        if payload_cache is None:
            payload_cache = {}
            self._apply_payload_cache = payload_cache
        cached_needed = [rk for rk in needed_rxns if rk in payload_cache]
        if cached_needed:
            new_payloads, tol_store = actor_call(
                self.actor,
                "export_apply_bundle_light",
                sorted(needed_rxns),
                cached_needed,
            )
        else:
            new_payloads, tol_store = actor_call(
                self.actor,
                "export_apply_bundle_light",
                sorted(needed_rxns),
            )
        if new_payloads or getattr(self, "_apply_event_ref", None) is None:
            payload_cache.update(new_payloads)
            self._apply_event_ref = ray.put(payload_cache)
        payload_store = payload_cache
        event_ref = self._apply_event_ref
        tol_ref = ray.put(tol_store)
        pool = self.worker_pool
        chunk_size = max(
            1, int(getattr(self.config, "ray_match_chunk_size", 64))
        )

        reuse_mode = str(
            getattr(self.config.event, "reuse_mode", "subgraph")
        ).lower()
        surviving_per_sys: list[
            tuple[str, Any, list[tuple[str, bool, None]]]
        ] = []
        total_pairs = 0
        for sys_key, specs in per_sys_specs.items():
            sys_obj = dct[sys_key]
            sys_sig = system_match_signature(sys_obj)
            rec = record.setdefault(sys_key, set())
            surviving: list[tuple[str, bool, None]] = []
            for rxn_key, is_forward, mm in specs:
                pl = payload_store[rxn_key]
                pat = pl.R if is_forward else pl.P
                if not pattern_can_match_system(
                    sys_sig,
                    pat,
                    tolerance=tol_store[rxn_key],
                    reuse_mode=reuse_mode,
                ):
                    rec.add((rxn_key, is_forward))
                    continue
                surviving.append((rxn_key, is_forward, mm))
            if not surviving:
                continue
            sys_ref = ray.put(sys_obj)
            total_pairs += len(surviving)
            surviving_per_sys.append((sys_key, sys_ref, surviving))

        eff_chunk = max(
            1,
            min(
                chunk_size,
                math.ceil(max(1, total_pairs) / max(1, pool.size * 2)),
            ),
        )
        work_chunks: list[tuple[str, Any, list[tuple[str, bool, None]]]] = []
        for sys_key, sys_ref, surviving in surviving_per_sys:
            for i in range(0, len(surviving), eff_chunk):
                work_chunks.append(
                    (sys_key, sys_ref, surviving[i : i + eff_chunk])
                )

        self.logger.info(
            f"Istep={self._istep}: Submit {total_pairs} match and apply pairs "
            f"in {len(work_chunks)} chunks (chunk_size={eff_chunk})."
        )

        recon_items: list[tuple[str, float]] = []
        idx = 0
        while idx < len(work_chunks) or pool.inflight_count > 0:
            while idx < len(work_chunks) and pool.has_idle():
                sys_key, sys_ref, chunk = work_chunks[idx]
                pool.submit(
                    "run_apply_chunk",
                    sys_ref,
                    chunk,
                    event_ref,
                    tol_ref,
                    meta=sys_key,
                    raise_when_fail=False,
                    parse_new_system=True,
                )
                idx += 1
            for res_chunk, sys_key, exc in pool.wait_batch(
                max_returns=max(1, pool.inflight_count),
                timeout=0.0,
            ):
                if exc is not None:
                    raise exc
                rec = record.setdefault(sys_key, set())
                for rxn_key, forward, apply_result, rmsd in res_chunk:
                    rec.add((rxn_key, forward))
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
                        recon_items.append((rxn_key, float(rmsd)))
                        self.logger.info(
                            f"Apply for rxn_key={rxn_key}(fwd={forward}) "
                            f"Successfully, RMSD={rmsd:.4f}, "
                            f"System={new_sys_key}"
                        )
                    elif isinstance(apply_result, str):
                        self.logger.info(
                            f"Apply for rxn_key={rxn_key}(fwd={forward}) "
                            f"failed. Its error message is '{apply_result}'."
                        )
                    else:
                        raise AssertionError(
                            "Apply result is not a ase.Atoms/System/str. "
                            f"Its type is {type(apply_result)}."
                        )

        if recon_items:
            self._check_reconstructions_batch(recon_items)

        # Persist only after results complete so a crash cannot skip unfinished
        # match/apply pairs on restart.
        self._match_apply_recorder.persist(self._match_apply_path)
        return dct
