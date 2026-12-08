"""Exploration orchestration for the Ray-native runners.

The mixin assumes the concrete runner provides ``analysis``, ``gas_lst``,
``gas_pressure_dct`` and ``actor``; it does not use ``self.network`` or an
executor.
"""

from __future__ import annotations

from collections import defaultdict
from time import perf_counter
from typing import Any

import numpy as np
import ray
from ase import Atoms

from rxnetgen.runner.common._helper_tasks import (
    HelperAdsorptionResult,
    HelperDimerResult,
    HelperNebResult,
    HelperResult,
)
from rxnetgen.runner.exploration import classify_clusters
from graphatoms.system import Cluster, Gas, System
from rxnetgen.utils.adsorption import Helper
from rxnetgen.utils.aseqhull import get_voronoi_candidates

from ._tasks import (
    actor_call,
    submit_task,
    task_adsorption,
    task_dimer,
    task_neb,
    task_optimization,
    wait_one,
)

__all__ = ["RayExplorationMixin"]


class RayExplorationMixin:
    """Ray-native implementation of the v2 exploration algorithm."""

    def explore(
        self,
        system: System | Atoms | None = None,
    ) -> tuple[bool, float]:
        dct, system_key, energy = self.analysis(system)
        if system_key == "":
            return False, energy

        config_ref = ray.put(self.config)
        dct = self._optimize_clusters(dct, config_ref=config_ref)
        lst_4bulk, lst_4surface, lst_4adsorption = classify_clusters(
            self.config,
            dct,
        )
        msg = f"The system {system_key} will be explored"
        msg += f" with {len(lst_4bulk)}-bulk,{len(lst_4adsorption)}"
        msg += f"-adsorption,{len(lst_4surface)}-surface."
        self.logger.info(msg)

        refs: list = []
        dimer_refs: dict[str, list] = defaultdict(list)
        if len(lst_4bulk) > 0:
            refs.extend(
                self._submit_bulk(
                    lst_4bulk,
                    system_key=system_key,
                    config_ref=config_ref,
                )
            )
        for cluster in lst_4adsorption:
            cluster_ref = ray.put(cluster)
            for gas in self.gas_lst:
                refs.extend(
                    self._submit_adsorption(
                        cluster,
                        gas,
                        system_key=system_key,
                        config_ref=config_ref,
                        cluster_ref=cluster_ref,
                    )
                )
        for cluster in lst_4surface:
            cluster_key = cluster.get_key_for_metadata(False)
            if actor_call(
                self.actor,
                "exploration_can_be_finished",
                float(self.config.exploration.maxconfidence),
                cluster_key,
            ):
                self.logger.info(
                    f"the cluster {cluster_key} has been explored."
                )
                continue
            cluster_ref = ray.put(cluster)
            for _ in range(int(self.config.exploration.maxtry)):
                ref = submit_task(
                    task_dimer,
                    actor=self.actor,
                    config=self.config,
                    config_ref=config_ref,
                    cluster=cluster_ref,
                    for_system=system_key,
                    allow_metal_element_in_gas=False,
                    allow_fixed_bonds_change=False,
                    allow_desorption="all",
                    deep_copy=True,
                )
                refs.append(ref)
                dimer_refs[cluster_key].append(ref)
        self._collect(refs, dimer_refs=dimer_refs)
        return True, energy

    # ------------------------------------------------------------------
    #                          optimization
    # ------------------------------------------------------------------
    def _optimize_clusters(
        self,
        dct: dict[tuple[bool, int, str], Cluster],
        *,
        config_ref: Any | None = None,
    ) -> dict[tuple[bool, int, str], Cluster]:
        start = perf_counter()
        self.logger.info(f"Start to optimize the {len(dct)} cluster.")
        optimized: dict[tuple[bool, int, str], Cluster] = {}
        pending: dict = {}
        for label, cluster in dct.items():
            key = cluster.get_key_for_metadata()
            cached = actor_call(
                self.actor,
                "object_has_been_optimized",
                cluster,
            )
            if cached is not None:
                optimized[label] = cached
                self.logger.info(f"Read '{key}' from the DB for {cached}.")
                continue
            ref = submit_task(
                task_optimization,
                actor=self.actor,
                config=self.config,
                config_ref=config_ref,
                graph=cluster,
                graph_label=key,
                allow_hash_change=False,
                allow_not_connected=False,
                run_vibration=True,
                deep_copy=True,
            )
            pending[ref] = label

        while len(pending) > 0:
            done, _ = ray.wait(list(pending), num_returns=1)
            ref = done[0]
            label = pending.pop(ref)
            result = ray.get(ref)
            self.logger.info(result.message)
            if result.result is None:
                continue
            graph_opt = result.result
            if isinstance(graph_opt, Gas):
                type_ = "gas"
            elif isinstance(graph_opt, Cluster):
                type_ = "cluster"
            elif isinstance(graph_opt, System):
                type_ = "system"
            else:
                raise ValueError(f"Unknown type: {type(graph_opt)}")
            actor_call(self.actor, "write_sysgraph", graph_opt, type_)
            optimized[label] = graph_opt

        actor_call(self.actor, "persistence")
        self.logger.info(
            "All optimization jobs are done in "
            f"{perf_counter() - start:.2f} seconds."
        )
        return optimized

    # ------------------------------------------------------------------
    #                          submission
    # ------------------------------------------------------------------
    def _bulk_candidates(
        self,
        cluster: Cluster,
    ) -> list[tuple[str, Atoms, Atoms]]:
        """Return unexplored Voronoi NEB candidates for a bulk cluster."""
        cluster_key = cluster.get_key_for_metadata(False)
        atoms = cluster.to_ase(
            exclude_bond_attibutes=True,
            exclude_energetics=True,
        ).copy()
        all_candidates: list[tuple[str, Atoms, Atoms]] = []
        for index in np.unique(cluster.idx_core):
            all_candidates.extend(get_voronoi_candidates(atoms, int(index)))
        if not all_candidates:
            return []
        unexplored = set(
            actor_call(
                self.actor,
                "filter_bulk_candidates",
                cluster_key,
                [key for key, _, _ in all_candidates],
            )
        )
        return [
            (key, inter, final)
            for key, inter, final in all_candidates
            if key in unexplored
        ]

    def _submit_bulk(
        self,
        lst: list[Cluster],
        *,
        system_key: str = "",
        config_ref: Any | None = None,
    ) -> list:
        """Submit bulk NEB tasks for every unexplored Voronoi candidate."""
        refs: list = []
        for cluster in lst:
            cluster_key = cluster.get_key_for_metadata(False)
            candidates = self._bulk_candidates(cluster)
            if len(candidates) == 0:
                self.logger.info(
                    f"The bulk exploration for {cluster_key} is finished."
                )
                continue
            cluster_ref = ray.put(cluster)
            for key, intermediate_atoms, final_atoms in candidates:
                refs.append(
                    submit_task(
                        task_neb,
                        actor=self.actor,
                        config=self.config,
                        config_ref=config_ref,
                        cluster=cluster_ref,
                        intermediate_atoms=intermediate_atoms,
                        final_atoms=final_atoms,
                        candidate_key=key,
                        for_system=system_key,
                        allow_fixed_bonds_change=False,
                        deep_copy=True,
                    )
                )
            self.logger.info(
                f"Submit {len(candidates)} NEB tasks for "
                f"the bulk cluster {cluster_key}."
            )
        return refs

    def _submit_adsorption(
        self,
        cluster: Cluster,
        gas: Gas,
        *,
        system_key: str = "",
        config_ref: Any | None = None,
        cluster_ref: Any | None = None,
    ) -> list:
        cluster_key = cluster.get_key_for_metadata(False)
        gas_key = gas.get_key_for_metadata(False)
        graph_label = f"{cluster_key}_{gas_key}"

        if actor_call(
            self.actor,
            "exploration_can_be_finished",
            float(self.config.exploration.maxconfidence),
            cluster_key,
            gas_key,
        ):
            self.logger.info(
                f"The adsorption for {cluster_key} with {gas_key} "
                "has been explored."
            )
            return []

        assert cluster.ncore > 0, "graph must have core"
        adsorption_helper = Helper(
            atoms=cluster.to_ase(
                exclude_bond_attibutes=True,
                exclude_energetics=True,
            ).copy(),
            adsorbate=gas,
            core=np.unique(cluster.idx_core),
            nfibonacci=int(self.config.exploration.nfibonacci),
            distance_lst=np.arange(
                self.config.exploration.min_distance,
                self.config.exploration.max_distance,
                self.config.exploration.step_distance,
            ),
            use_direct=True,
            use_raw=True,
        )
        maxtry = int(self.config.exploration.maxtry)
        lst = np.arange(1, adsorption_helper.nrun).astype(int)
        if adsorption_helper.nrun > maxtry:
            lst = np.random.choice(lst, size=maxtry - 1, replace=False)
        np.random.shuffle(lst)
        lst = np.append([0], lst)
        gas_ref = ray.put(gas)
        refs = []
        for irun in lst:
            refs.append(
                submit_task(
                    task_adsorption,
                    actor=self.actor,
                    gas=gas_ref,
                    config=self.config,
                    config_ref=config_ref,
                    graph=cluster if cluster_ref is None else cluster_ref,
                    for_system=system_key,
                    initial_atoms=adsorption_helper(irun=irun).copy(),
                    graph_label=graph_label,
                    raise_when_fail=False,
                    deep_copy=True,
                )
            )
        self.logger.info(
            f"Submit {len(lst)}(nrun={adsorption_helper.nrun})"
            f" adsorption tasks for {cluster_key} with {gas_key}"
        )
        return refs

    # ------------------------------------------------------------------
    #                           collection
    # ------------------------------------------------------------------
    def _collect(
        self,
        refs: list,
        *,
        dimer_refs: dict[str, list] | None = None,
    ) -> None:
        graph_label_seq: set[str] = set()
        pending = list(refs)
        tracked_dimer = dimer_refs if dimer_refs is not None else {}
        confidence = float(self.config.exploration.maxconfidence)
        while len(pending) > 0:
            result, pending = wait_one(pending)
            if not isinstance(result, HelperResult):
                raise NotImplementedError(
                    f"Unknown type {type(result)}, and the value is {result}."
                )
            self.logger.info(result.message)
            if isinstance(result, HelperAdsorptionResult):
                graph_label_seq.add(f"{result.for_cluster}_{result.for_gas}")
            elif isinstance(result, HelperDimerResult):
                cluster_key = result.for_cluster
                if cluster_key in tracked_dimer and (
                    result.has_been_finished
                    or actor_call(
                        self.actor,
                        "exploration_can_be_finished",
                        confidence,
                        cluster_key,
                    )
                ):
                    cluster_refs = tracked_dimer.pop(cluster_key)
                    pending_set = set(pending)
                    to_cancel = [r for r in cluster_refs if r in pending_set]
                    for r in to_cancel:
                        ray.cancel(r, force=False)
                    if to_cancel:
                        cancel_set = set(to_cancel)
                        pending = [r for r in pending if r not in cancel_set]
                        self.logger.info(
                            f"Finish exploration for {cluster_key}; "
                            f"canceled {len(to_cancel)} pending dimer tasks."
                        )
            elif isinstance(result, HelperNebResult):
                pass
            else:
                raise NotImplementedError(f"Unknown type {type(result)}")

        for graph_label in graph_label_seq:
            actor_call(self.actor, "add_adsorption", graph_label)
        actor_call(self.actor, "persistence")
