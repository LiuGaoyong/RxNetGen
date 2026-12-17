from collections.abc import Callable
from time import perf_counter
from typing import Any

import numpy as np
from ase import Atoms

from rxnetgen.config import (
    event_requires_vibration,
    event_uses_lazy_vibration,
)
from rxnetgen.runner.common import (
    RunnerABC,
    helper_adsorption,
    helper_dimer,
    helper_neb,
    helper_optimization,
)
from rxnetgen.runner.common._base import system_is_ready_for_exploration
from rxnetgen.runner.common._orchestrator import (
    build_adsorption_items,
    build_bulk_candidates,
)
from graphatoms.system import Cluster, Gas, SysGraph, System
from rxnetgen.utils.adsorption import Helper


class ExplorationBase(RunnerABC):
    def _first_step(
        self,
        system: System | Atoms | None,
    ) -> tuple[dict[tuple[bool, int, str], Cluster], str, float]:
        """Return the dictionary of clusters & system key.

        Returns:
            dct (dict[tuple[bool, int, str], Cluster]):
            system_key (str): the system key.
            energy_opt (float): the optimized energy.
        """
        dct, system_key, energy = self.analysis(system=system)
        result: dict[tuple[bool, int, str], Cluster] = (  # type: ignore
            self.__batch_optimization_parallel(
                container=dct,  # type: ignore
                raise_on_failed=False,
            )
        )
        self.network.persistence()
        return result, system_key, energy

    def __batch_optimization_parallel(
        self,
        container: list[SysGraph] | dict[Any, SysGraph],
        raise_on_failed: bool = True,
    ) -> list[SysGraph] | dict[Any, SysGraph]:
        """Optimize the container in parallel mode."""
        if isinstance(container, list):
            dct = self.__batch_optimization_parallel(
                container={
                    i: cluster  # type: ignore
                    for i, cluster in enumerate(container)
                },
                raise_on_failed=raise_on_failed,
            )
            if not isinstance(dct, dict):
                msg = f"Unknown type of output: {type(dct)}"
                self.logger.error(self._reformat_message(msg))
                raise ValueError(msg)
            return [dct[i] for i in sorted(dct.keys())]

        elif isinstance(container, dict):
            start, msg = perf_counter(), "sysgraph"
            msg = f"Start to optimize the {len(container)} {msg}."
            self.logger.info(self._reformat_message(msg))
            result: dict[Any, SysGraph] = {}
            futures: list = []

            # -------------------------------------------------
            # Submit the sysgraph optimization to the executor
            # -------------------------------------------------
            for label, sysgraph in container.items():
                key: str = sysgraph.get_key_for_metadata()
                sysgraph_opt = self.network.object_has_been_optimized(sysgraph)
                if sysgraph_opt is not None:
                    result[label] = v = sysgraph_opt
                    msg = f"Read '{key}' from the DB for {v}."
                    self.logger.info(self._reformat_message(msg))
                    continue
                else:
                    futures.append(
                        self.executor.submit(
                            helper_optimization,
                            config=self.config,
                            graph_label=label,
                            graph=sysgraph,
                            allow_hash_change=False,
                            allow_not_connected=False,
                            raise_when_fail=False,
                            run_vibration=(
                                event_requires_vibration(self.config.event)
                                or event_uses_lazy_vibration(self.config.event)
                            ),
                        )
                    )
            msg = f"Submit the optimization {len(futures)} jobs"
            msg += f" by {perf_counter() - start:.2f} seconds."
            self.logger.info(self._reformat_message(msg))

            # -------------------------------------------------
            # Wait for the sysgraph optimization to finish
            # -------------------------------------------------
            while len(futures) > 0:
                future_result, futures = self.executor.wait(futures)  # type: ignore
                # split result from the function of `helper_optimization`
                sysgraph_or_msg, (label, _), cost_time = future_result
                if isinstance(sysgraph_or_msg, Gas | Cluster | System):
                    msg: str = f"Optimization (success): {sysgraph_or_msg}."
                    if isinstance(sysgraph_or_msg, Gas):
                        self.network.write_sysgraph(sysgraph_or_msg, "gas")
                    elif isinstance(sysgraph_or_msg, Cluster):
                        self.network.write_sysgraph(sysgraph_or_msg, "cluster")
                    else:
                        self.network.write_sysgraph(sysgraph_or_msg, "system")
                    result[label] = sysgraph_or_msg
                elif isinstance(sysgraph_or_msg, str):
                    msg = str(sysgraph_or_msg)
                    if raise_on_failed:
                        self.logger.error(self._reformat_message(msg))
                        raise RuntimeError(msg)
                else:
                    msg = f"Unknown type: {type(sysgraph_or_msg)}"
                    self.logger.error(self._reformat_message(msg))
                    raise ValueError(msg)
                msg = f"CostTime={cost_time:.2f} for {msg}"
                self.logger.info(self._reformat_message(msg))
            self.logger.info(
                self._reformat_message(
                    "All optimization jobs are done in "
                    f"{perf_counter() - start:.2f} seconds."
                )
            )
            return result
        else:
            msg = f"Unknown type of container: {type(container)}"
            self.logger.error(self._reformat_message(msg))
            raise ValueError(msg)

    def explore(
        self,
        system: System | Atoms | None = None,
    ) -> tuple[bool, float]:
        """Explore the system, and return whether it is explored successfully and the final energy."""  # noqa: E501
        search_mode = str(
            getattr(self.config.exploration, "search_mode", "cluster")
        ).lower()
        if search_mode == "system":
            sys_parsed = (
                system
                if isinstance(system, System)
                else self.get_system_for(system)
            )
            existing = self.network.object_has_been_optimized(sys_parsed)
            if isinstance(existing, System) and system_is_ready_for_exploration(
                self.config, existing
            ):
                opt_sys: System = existing
            else:
                start_sys = (
                    existing if isinstance(existing, System) else sys_parsed
                )
                sys_or_msg, _, _ = helper_optimization(
                    graph=start_sys,
                    config=self.config,
                    allow_hash_change=True,
                    allow_not_connected=False,
                    raise_when_fail=False,
                    run_vibration=event_requires_vibration(self.config.event),
                    deep_copy=True,
                )
                if not isinstance(sys_or_msg, System):
                    return False, float("nan")
                opt_sys = sys_or_msg
                self.network.write_sysgraph(opt_sys, "system")
            system_key = opt_sys.get_key_for_metadata(False)
            energy = (
                float("nan")
                if opt_sys.energy is None
                else float(opt_sys.energy)
            )
            if bool(self.config.exploration.allow_explore_bulk):
                self.__second_step_bulk([opt_sys], system_key=system_key)
            for gas in self.gas_lst:
                self.__second_step_adsorption(
                    gas=gas,
                    cluster=opt_sys,
                    system_key=system_key,
                )
            self.__second_step_surface(cluster=opt_sys, system_key=system_key)
            self.network.persistence()
            return True, energy

        # 1 step: analyze the system
        dct, system_key, energy = self._first_step(system)
        if system_key == "":
            return False, energy

        # 2 step: exploration
        ncore_4_adspt = int(self.config.exploration.max_ncore_for_surface)
        if bool(self.config.exploration.surface_only_explore_single_core):
            ncore_4_surface = 1
        else:
            ncore_4_surface = ncore_4_adspt
        # 2.1 group the clusters ... ...
        lst_4bulk: list[Cluster] = []
        lst_4surface: list[Cluster] = []
        lst_4adsorption: list[Cluster] = []
        for (is_surface, ncore, _), v in dct.items():  # type: ignore
            if is_surface:
                if ncore <= ncore_4_surface:
                    lst_4surface.append(v)
                if ncore <= ncore_4_adspt:
                    lst_4adsorption.append(v)
            else:
                lst_4bulk.append(v)
        msg = f"The system {system_key} will be explored"
        msg += f" with {len(lst_4bulk)}-bulk,{len(lst_4adsorption)}"
        msg += f"-adsorption,{len(lst_4surface)}-surface."
        self.logger.info(self._reformat_message(msg))
        # 2.2 exploration for each cluster ... ...
        if len(lst_4bulk) > 0:
            self.__second_step_bulk(
                lst_4bulk,
                system_key=system_key,
            )
        if len(lst_4adsorption) > 0:
            for cluster in lst_4adsorption:
                for gas in self.gas_lst:
                    self.__second_step_adsorption(
                        gas=gas,
                        cluster=cluster,
                        system_key=system_key,
                    )
        if len(lst_4surface) > 0:
            for cluster in lst_4surface:
                self.__second_step_surface(
                    cluster=cluster,
                    system_key=system_key,
                )
        self.network.persistence()
        return True, energy

    def __second_step_surface(
        self,
        cluster: Cluster | System,
        system_key: str = "",
    ) -> None:
        # -----------------------------------------------------------
        # check if the cluster has been explored
        # -----------------------------------------------------------
        cluster_key = cluster.get_key_for_metadata(False)
        if self.network.exploration_can_be_finished(
            confidence=self.config.exploration.maxconfidence,
            cluster_key=cluster_key,
        ):
            msg = f"the cluster {cluster_key} has been explored."
            self.logger.info(self._reformat_message(msg))
            return

        # -----------------------------------------------------------
        # check if the cluster is at a minimum & prepare something
        # -----------------------------------------------------------
        need_vib = event_requires_vibration(self.config.event)
        if not cluster.check_minima(
            fmax=float(self.config.event.max_force),
            fqmin=float(self.config.event.min_frequency),
            only_force=not need_vib,
        ):
            msg = f"Cluster {cluster_key} is not at a minimum."
            self.logger.error(self._reformat_message(msg))
            raise AssertionError(msg)
        start: float = perf_counter()
        futures: list = []

        # -----------------------------------------------------------
        # submit dimer tasks to executor
        # -----------------------------------------------------------
        for _ in range(int(self.config.exploration.maxtry)):
            futures.append(
                self.executor.submit(
                    helper_dimer,
                    config=self.config,
                    graph_label=cluster_key,
                    allow_fixed_bonds_change=False,
                    graph=cluster.model_copy(deep=True),
                    raise_when_fail=False,
                    displacement=None,
                )
            )
        self.logger.info(
            self._reformat_message(
                f"Submit {len(futures)} dimer tasks by "
                f"{perf_counter() - start:.2f} seconds"
            )
        )

        # -----------------------------------------------------------
        # wait for the dimer tasks to finish
        # -----------------------------------------------------------
        while len(futures) > 0:
            future_result, futures = self.executor.wait(futures)  # type: ignore
            event, _, cost_time, _ = future_result
            label = self.network.found(
                event,
                for_gas=None,
                for_cluster=cluster_key,
                for_system=system_key,
                kind="dimer",
                persist=False,
            )
            if label.startswith("fail"):
                msg = f"Dimer search {label} by {cost_time:.2f}"
                msg += f" seconds because of {event}"
                self.logger.info(self._reformat_message(msg))
            else:
                msg = "Dimer search successfully, and got "
                msg += f"{label} by {cost_time:.2f} seconds."
                if str(event) not in label:
                    msg += f" Simplify original {event} by threshold "
                    msg += f"{self.config.event.simplified_threshold:.2f}"
                self.logger.info(self._reformat_message(msg))
            if self.network.exploration_can_be_finished(
                confidence=self.config.exploration.maxconfidence,
                cluster_key=cluster_key,
            ):
                msg = "Finish exploration for "
                msg += f"{cluster_key} with confidence "
                msg += f"{self.config.exploration.maxconfidence:.2f}."
                msg += f" {len(futures)} dimer tasks left."
                msg += " They will be canceled."
                self.logger.info(self._reformat_message(msg))
                for future in futures:
                    self.executor.cancel(future)
                break
        self.network.persistence()

    def _2step_ads_submit(
        self,
        gas: Gas,
        cluster: Cluster | System,
        *args,
        helper_adsorption_func: Callable = helper_adsorption,
        for_system: str = "",
        **kwargs,
    ) -> list[Any]:
        """The second step for the on-the-fly KMC simulation."""
        cluster_key = cluster.get_key_for_metadata(False)
        gas_key = gas.get_key_for_metadata(False)
        graph_label = f"{cluster_key}_{gas_key}"

        # ---------------------------------------------
        # check if the adsorption has been explored
        # ---------------------------------------------
        if self.network.exploration_can_be_finished(
            confidence=self.config.exploration.maxconfidence,
            cluster_key=cluster_key,
            gas_key=gas_key,
        ):
            msg = f"The adsorption for {cluster_key} with "
            msg += f"{gas_key} has been explored."
            self.logger.info(self._reformat_message(msg))
            return []

        if isinstance(cluster, System):
            items = build_adsorption_items(
                self.config,
                cluster,
                gas,
                for_system=for_system or cluster_key,
            )
            futures: list = []
            start = perf_counter()
            for item in items:
                submit_kwargs: dict[str, Any] = dict(
                    config=self.config,
                    graph=cluster,
                    gas=gas,
                    adsorbate_atoms=item.adsorbate_atoms,
                    graph_label=graph_label,
                    raise_when_fail=False,
                    deep_copy=True,
                )
                if for_system:
                    submit_kwargs["for_system"] = for_system
                futures.append(
                    self.executor.submit(
                        helper_adsorption_func,
                        **submit_kwargs,
                    )
                )
            self.logger.info(
                self._reformat_message(
                    f"Submit {len(items)} adsorption tasks by "
                    f"{perf_counter() - start:.2f} seconds for "
                    f"{cluster_key} with {gas_key}"
                )
            )
            return futures

        # ---------------------------------------------
        # build helper for adsorption
        # ---------------------------------------------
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

        # ---------------------------------------------
        # submit adsorption tasks to executor
        # ---------------------------------------------
        futures: list = []
        start: float = perf_counter()
        maxtry = int(self.config.exploration.maxtry)
        lst = np.arange(1, adsorption_helper.nrun).astype(int)
        if adsorption_helper.nrun > maxtry:
            lst = np.random.choice(lst, size=maxtry - 1, replace=False)
        np.random.shuffle(lst)
        lst = np.append([0], lst)
        for irun in lst:
            submit_kwargs: dict[str, Any] = dict(
                config=self.config,
                graph=cluster,
                gas=gas,
                initial_atoms=adsorption_helper.__call__(irun=irun).copy(),
                graph_label=graph_label,
                raise_when_fail=False,
                deep_copy=True,
            )
            if for_system:
                submit_kwargs["for_system"] = for_system
            futures.append(
                self.executor.submit(
                    helper_adsorption_func,
                    **submit_kwargs,
                )
            )
        self.logger.info(
            self._reformat_message(
                f"Submit {len(lst)}(nrun={adsorption_helper.nrun})"
                f" adsorption tasks by {perf_counter() - start:.2f}"
                f" seconds for {cluster_key} with {gas_key}"
            )
        )
        return futures

    def __second_step_adsorption(
        self,
        gas: Gas,
        cluster: Cluster | System,
        system_key: str = "",
    ) -> None:
        gas_key = gas.get_key_for_metadata(False)
        cluster_key = cluster.get_key_for_metadata(False)
        futures = self._2step_ads_submit(gas, cluster)
        graph_label = f"{cluster_key}_{gas_key}"

        # -----------------------------------------------------------
        # wait for the adsorption tasks to finish
        # -----------------------------------------------------------
        confidence = self.config.exploration.maxconfidence
        while len(futures) > 0:
            future_result, futures = self.executor.wait(futures)  # type: ignore
            event, _, cost_time, _ = future_result
            event_label = self.network.found(
                event,
                for_gas=gas_key,
                for_cluster=cluster_key,
                for_system=system_key,
                kind="adsorption",
                persist=False,
            )
            if event_label.startswith("fail"):
                msg = f"Adsorption search {event_label} by {cost_time:.2f}"
                msg += f" seconds because of {event}"
                self.logger.info(self._reformat_message(msg))
            else:
                msg = "Adsorption search successfully, and got "
                msg += f"{event_label} by {cost_time:.2f} seconds."
                if str(event) not in event_label:
                    msg += f" Simplify original {event} by threshold "
                    msg += f"{self.config.event.simplified_threshold:.2f}"
                self.logger.info(self._reformat_message(msg))
            if self.network.exploration_can_be_finished(
                confidence=confidence,
                cluster_key=cluster_key,
                gas_key=gas_key,
            ):
                msg = f"Finish exploration for {cluster_key} and {gas_key}"
                msg += f"with confidence {confidence:.2f}. {len(futures)}"
                msg += " adsorption tasks left. They will be canceled."
                self.logger.info(self._reformat_message(msg))
                for future in futures:
                    self.executor.cancel(future)
                break
        self.network.recorder.adsorption.add(graph_label)
        self.network.persistence()

    def _2step_bulk_candidates(
        self,
        cluster: Cluster | System,
    ) -> list[tuple[str, Atoms, Atoms]]:
        """Get the unexplored NEB candidates of a bulk cluster or system."""
        return build_bulk_candidates(
            cluster,
            self.network.recorder.bulk,
            config=self.config,
        )

    def _2step_bulk_submit(
        self,
        cluster: Cluster | System,
        candidates: list[tuple[str, Atoms, Atoms]],
        *args,
        helper_neb_func: Callable = helper_neb,
        **kwargs,
    ) -> list[Any]:
        """Submit the NEB tasks of the unexplored candidates."""
        cluster_key = cluster.get_key_for_metadata(False)
        futures: list = []
        start: float = perf_counter()
        for key, intermediate_atoms, final_atoms in candidates:
            futures.append(
                self.executor.submit(
                    helper_neb_func,
                    config=self.config,
                    graph=cluster.model_copy(deep=True),
                    graph_label=f"{cluster_key}|{key}",
                    intermediate_atoms=intermediate_atoms,
                    final_atoms=final_atoms,
                    allow_fixed_bonds_change=False,
                    raise_when_fail=False,
                )
            )
        msg = f"Submit {len(futures)} NEB tasks for the bulk cluster "
        msg += f"{cluster_key} by {perf_counter() - start:.2f} seconds."
        self.logger.info(self._reformat_message(msg))
        return futures

    def __second_step_bulk(
        self,
        lst: list[Cluster] | list[System] | list[Cluster | System],
        system_key: str = "",
    ) -> None:
        """The second step for the bulk exploration (by NEB).

        Note: the exploration of a bulk cluster is finished when all the
        NEB candidates (i.e. the `aseqhull` list of that cluster) have been
        explored.  There is no confidence based early stopping here, so no
        submitted task is canceled.
        """
        for cluster in lst:
            cluster_key = cluster.get_key_for_metadata(False)
            candidates = self._2step_bulk_candidates(cluster)
            if len(candidates) == 0:
                msg = f"The bulk exploration for {cluster_key} is finished."
                self.logger.info(self._reformat_message(msg))
                continue
            futures = self._2step_bulk_submit(cluster, candidates)
            while len(futures) > 0:
                future_result, futures = self.executor.wait(futures)  # type: ignore
                event, (label, _), cost_time, _ = future_result
                event_label = self.network.found(
                    event,
                    for_gas=None,
                    for_cluster=cluster_key,
                    for_system=system_key,
                    kind="bulk",
                    persist=False,
                )
                # record the explored candidate, so a restart will skip it
                key = str(label).split("|", 1)[-1]
                self.network.recorder.bulk.add(f"{cluster_key}@{key}")
                if str(event_label).startswith("fail"):
                    msg = f"NEB search {event_label} by {cost_time:.2f}"
                    msg += f" seconds because of {event}"
                    self.logger.info(self._reformat_message(msg))
                else:
                    msg = "NEB search successfully, and got "
                    msg += f"{event_label} by {cost_time:.2f} seconds."
                    self.logger.info(self._reformat_message(msg))
            msg = f"Finish the bulk exploration for {cluster_key}: "
            msg += f"all the {len(candidates)} NEB candidates are explored."
            self.logger.info(self._reformat_message(msg))
            self.network.persistence()
