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
        self._failed_systems: set[str] = set()
        fname = "match_apply_recorder.json"
        self._match_apply_path = self.path.joinpath(fname)
        if self.config.restart and self._match_apply_path.exists():
            self._match_apply_recorder = MatchApplyRecorder.model_validate_json(
                json_data=self._match_apply_path.read_text(),
            )
            db_systems = self._system_dct_from_db
            self._initial_system_dct = (
                db_systems
                if db_systems
                else {
                    sys.get_key_for_metadata(use_positions_uuid=False): sys
                    for sys in self.get_batch_system_for()
                }
            )
        else:
            self._match_apply_recorder = MatchApplyRecorder()
            self._match_apply_recorder.persist(self._match_apply_path)
            self._initial_system_dct: dict[str, System] = {
                sys.get_key_for_metadata(use_positions_uuid=False): sys
                for sys in self.get_batch_system_for()
            }

    @property
    def _explored_systems(self) -> set[str]:
        return set(self._match_apply_recorder.record.keys())

    @property
    def _system_dct_from_db(self) -> dict[str, System]:
        return dict(actor_call(self.actor, "db_system_graphs"))  # type: ignore[arg-type]

    @override
    def run(self) -> None:
        system_dct: dict[str, System] = self._initial_system_dct
        self._istep = 0
        for step_idx in range(self.config.max_steps):
            self._istep = step_idx
            unexplored = {
                k: v
                for k, v in system_dct.items()
                if k not in self._explored_systems
                and k not in self._failed_systems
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
            n_ok = 0
            for sk, (ok, _) in expl_map.items():
                if ok:
                    n_ok += 1
                    self._match_apply_recorder.record.setdefault(sk, set())
                else:
                    self._failed_systems.add(sk)
                    system_dct.pop(sk, None)
            self.logger.info(
                f"Istep={self._istep}: Pipelined exploration finished for "
                f"{n_ok}/{len(unexplored)} systems in {end - start:.2f} s."
            )
            system_dct = self._match_and_apply(system_dct)
        self.logger.info("-" * self._log_length)
        self.logger.info(f"Istep={self._istep}: Simulation finished.")

    def _fetch_apply_bundle_refs(
        self,
        needed_rxns: set[str],
    ) -> tuple[dict[str, Any], dict[str, float], Any, Any]:
        """Fetch incremental ``ApplyPayload`` cache and broadcast Ray refs."""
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
        return (
            payload_cache,
            tol_store,
            self._apply_event_ref,
            ray.put(tol_store),
        )

    def _build_ray_rxngen_chunks(
        self,
        dct: dict[str, System],
        per_sys_specs: dict[str, list[tuple[str, bool, None]]],
        payload_store: dict[str, Any],
        tol_store: dict[str, float],
    ) -> tuple[
        list[tuple[str, System, list[tuple[str, bool, None]]]],
        dict[str, int],
        int,
        int,
    ]:
        """Pre-filter specs by signature and slice into worker chunks."""
        record = self._match_apply_recorder.record
        reuse_mode = str(
            getattr(self.config.event, "reuse_mode", "subgraph")
        ).lower()
        surviving_per_sys: list[
            tuple[str, System, list[tuple[str, bool, None]]]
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
            if surviving:
                total_pairs += len(surviving)
                surviving_per_sys.append((sys_key, sys_obj, surviving))

        chunk_size = max(
            1, int(getattr(self.config, "ray_match_chunk_size", 64))
        )
        eff_chunk = max(
            1,
            min(
                chunk_size,
                math.ceil(
                    max(1, total_pairs) / max(1, self.worker_pool.size * 2)
                ),
            ),
        )
        work_chunks: list[tuple[str, System, list[tuple[str, bool, None]]]] = []
        rem_chunks_per_sys: dict[str, int] = {}
        for sys_key, sys_obj, surviving in surviving_per_sys:
            n_ch = 0
            for i in range(0, len(surviving), eff_chunk):
                work_chunks.append(
                    (sys_key, sys_obj, surviving[i : i + eff_chunk])
                )
                n_ch += 1
            rem_chunks_per_sys[sys_key] = n_ch
        return work_chunks, rem_chunks_per_sys, total_pairs, eff_chunk

    def _harvest_ray_apply_chunk(
        self,
        dct: dict[str, System],
        sys_key: str,
        res_chunk: list[Any],
        recon_items: list[tuple[str, float]],
    ) -> None:
        """Ingest one completed Ray apply chunk into ``dct`` and recorder."""
        rec = self._match_apply_recorder.record.setdefault(sys_key, set())
        for rxn_key, forward, apply_result, rmsd in res_chunk:
            rec.add((rxn_key, forward))
            if isinstance(apply_result, System | Atoms):
                new_system = (
                    apply_result
                    if isinstance(apply_result, System)
                    else System.from_ase(
                        apply_result,
                        parse_bonds=self.config.bonds,  # type: ignore[arg-type]
                        parse_atoms_is_outer_or_not=True,
                    )
                )
                new_sys_key = new_system.get_key_for_metadata(False)
                dct[new_sys_key] = new_system
                recon_items.append((rxn_key, float(rmsd)))
                self.logger.info(
                    f"Apply for rxn_key={rxn_key}(fwd={forward}) "
                    f"Successfully, RMSD={rmsd:.4f}, System={new_sys_key}"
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

    def _match_and_apply(
        self,
        dct: dict[str, System],
    ) -> dict[str, System]:
        record = self._match_apply_recorder.record
        key_rxns = actor_call(self.actor, "key_rxn")
        if not key_rxns:
            self._match_apply_recorder.persist(self._match_apply_path)
            return dct

        per_sys_specs: dict[str, list[tuple[str, bool, None]]] = {}
        needed_rxns: set[str] = set()
        for sys_key in dct:
            rec = record.setdefault(sys_key, set())
            specs = [
                (rxn_key, is_forward, None)
                for is_forward in (True, False)
                for rxn_key in key_rxns
                if (rxn_key, is_forward) not in rec
            ]
            if specs:
                per_sys_specs[sys_key] = specs
                needed_rxns.update(rk for rk, _, _ in specs)

        if not needed_rxns:
            return dct

        payload_store, tol_store, event_ref, tol_ref = (
            self._fetch_apply_bundle_refs(needed_rxns)
        )
        work_chunks, rem_chunks_per_sys, total_pairs, eff_chunk = (
            self._build_ray_rxngen_chunks(
                dct, per_sys_specs, payload_store, tol_store
            )
        )
        self.logger.info(
            f"Istep={self._istep}: Submit {total_pairs} match and apply pairs "
            f"in {len(work_chunks)} chunks (chunk_size={eff_chunk})."
        )

        pool = self.worker_pool
        recon_items: list[tuple[str, float]] = []
        active_sys_refs: dict[str, Any] = {}
        max_drain = max(16, pool.size // 2)
        idx = 0
        while idx < len(work_chunks) or pool.inflight_count > 0:
            while idx < len(work_chunks) and pool.has_idle():
                sys_key, sys_obj, chunk = work_chunks[idx]
                sys_ref = active_sys_refs.get(sys_key)
                if sys_ref is None:
                    sys_ref = ray.put(sys_obj)
                    active_sys_refs[sys_key] = sys_ref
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
                rem_chunks_per_sys[sys_key] -= 1
                if rem_chunks_per_sys[sys_key] <= 0:
                    active_sys_refs.pop(sys_key, None)
                idx += 1
            for res_chunk, sys_key, exc in pool.wait_batch(
                max_returns=min(max_drain, max(1, pool.inflight_count)),
                timeout=0.0,
            ):
                if exc is not None:
                    raise exc
                self._harvest_ray_apply_chunk(
                    dct, sys_key, res_chunk, recon_items
                )

        if recon_items:
            self._check_reconstructions_batch(recon_items)
        self._match_apply_recorder.persist(self._match_apply_path)
        return dct
