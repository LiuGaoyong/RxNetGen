from collections import defaultdict
from typing import Any

from ase import Atoms

from rxnetgen.config import Config
from rxnetgen.network._recorder import OldNewRecorder4Confidence
from rxnetgen.parallel import executor_map
from rxnetgen.runner.base._expl import ExplorationBase as _Base
from rxnetgen.runner.common._helper import get_calculator
from rxnetgen.runner.common._helper_tasks import (
    HelperAdsorptionResult,
    HelperDimerResult,
    HelperNebResult,
    HelperResult,
    helper_adsorption,
    helper_dimer,
    helper_neb,
)
from rxnetgen.utils.asetools import call_dimer_displace
from graphatoms.system import Cluster, System


def classify_clusters(
    config: Config,
    dct: dict[tuple[bool, int, str], Cluster],
) -> tuple[list[Cluster], list[Cluster], list[Cluster]]:
    """Split the clusters into bulk, surface and adsorption groups."""
    ncore_4_adspt = int(config.exploration.max_ncore_for_surface)
    if bool(config.exploration.surface_only_explore_single_core):
        ncore_4_surface = 1
    else:
        ncore_4_surface = ncore_4_adspt
    lst_4bulk: list[Cluster] = []
    lst_4surface: list[Cluster] = []
    lst_4adsorption: list[Cluster] = []
    for (is_surface, ncore, _), v in dct.items():
        if is_surface:
            if ncore <= ncore_4_surface:
                lst_4surface.append(v)
            if ncore <= ncore_4_adspt:
                lst_4adsorption.append(v)
        else:
            lst_4bulk.append(v)
    return lst_4bulk, lst_4surface, lst_4adsorption


class ExplorationBase(_Base):
    def explore(
        self,
        system: System | Atoms | None = None,
    ) -> tuple[bool, float]:
        is_, eng, futures = self.submit(system)
        self.collect(futures)
        return is_, eng

    def collect(self, futures: list) -> None:
        """Collect the results from the futures."""
        threshold_str = f"{self.config.event.simplified_threshold:.2f}"
        confidence = float(self.config.exploration.maxconfidence)
        dimer_futures: dict[str, list[Any]] = getattr(
            self, "_dimer_futures", {}
        )
        graph_label_seq: set[str] = set()
        while len(futures) > 0:
            future_result, futures = self.executor.wait(futures)  # type: ignore
            if isinstance(future_result, HelperResult):
                msg = future_result.message
                if isinstance(future_result, HelperAdsorptionResult):
                    if future_result.result is not None:
                        event = future_result.result
                        event_label = self.network.found(
                            for_cluster=future_result.for_cluster,
                            for_gas=future_result.for_gas,
                            for_system=future_result.for_system,
                            persist=True,
                            event=event,
                        )
                        if str(event) not in event_label:
                            msg += f" Simplify original {event} by "
                            msg += f"threshold {threshold_str}"
                    gas_key = future_result.for_gas
                    cluster_key = future_result.for_cluster
                    graph_label = f"{cluster_key}_{gas_key}"
                    graph_label_seq.add(graph_label)
                elif isinstance(future_result, HelperDimerResult):
                    cluster_key = future_result.for_cluster
                    if future_result.result is not None:
                        event = future_result.result
                        event_label = self.network.found(
                            event=event,
                            for_cluster=cluster_key,
                            for_gas=None,
                            for_system=future_result.for_system,
                            persist=True,
                        )
                        if str(event) not in event_label:
                            msg += f" Simplify original {event} by threshold "
                            msg += threshold_str
                    elif future_result.is_failed:
                        self.network.found(
                            future_result.message,
                            for_cluster=cluster_key,
                            for_gas=None,
                            for_system=future_result.for_system,
                            persist=True,
                        )
                    elif future_result.is_skipped:
                        self.network.recorder.cluster.setdefault(
                            cluster_key,
                            OldNewRecorder4Confidence(),
                        ).found_skip()
                    if self.network.exploration_can_be_finished(
                        confidence=confidence,
                        cluster_key=cluster_key,
                    ):
                        pending_for_cluster = dimer_futures.pop(cluster_key, [])
                        to_drop = {
                            id(f)
                            for f in pending_for_cluster
                            if any(f is cur for cur in futures)
                        }
                        if to_drop:
                            for f in pending_for_cluster:
                                if id(f) in to_drop:
                                    self.executor.cancel(f)
                            futures = [
                                f for f in futures if id(f) not in to_drop
                            ]
                            cancel_msg = (
                                f"Finish exploration for {cluster_key} with "
                                f"confidence {confidence:.2f}. "
                                f"Canceled {len(to_drop)} remaining dimer "
                                "tasks."
                            )
                            self.logger.info(self._reformat_message(cancel_msg))
                elif isinstance(future_result, HelperNebResult):
                    if future_result.result is not None:
                        event = future_result.result
                        event_label = self.network.found(
                            event=event,
                            for_cluster=future_result.for_cluster,
                            for_gas=None,
                            for_system=future_result.for_system,
                            persist=True,
                        )
                        if str(event) not in event_label:
                            msg += " Simplify original "
                            msg += f"{event} by threshold {threshold_str}"
                    else:
                        self.network.found(
                            future_result.message,
                            for_cluster=future_result.for_cluster,
                            for_gas=None,
                            for_system=future_result.for_system,
                            persist=True,
                        )
                    # record the explored candidate, so a restart will skip it
                    graph_label = future_result.for_cluster
                    graph_label += f"@{future_result.candidate_key}"
                    self.network.recorder.bulk.add(graph_label)
                else:
                    raise NotImplementedError(
                        f"Unknown type {type(future_result)}"  #
                    )
                self.logger.info(self._reformat_message(msg))
            else:
                raise NotImplementedError(
                    f"Unknown type {type(future_result)}, "  #
                    f"and the value is {future_result}."
                )
        for graph_label in graph_label_seq:
            self.network.recorder.adsorption.add(graph_label)
        dimer_futures.clear()
        self.network.persistence()

    def submit(
        self,
        system: System | Atoms | None = None,
    ) -> tuple[bool, float, list]:
        """Submit the system exploration.

        Returns:
            whether it is explored successfully
            the final energy.
        """
        dct, system_key, energy = self._first_step(system)
        if system_key == "":
            return False, energy, []

        # 2 step: exploration (only submit)
        # 2.1 group the clusters ... ...
        lst_4bulk, lst_4surface, lst_4adsorption = classify_clusters(
            self.config,
            dct,
        )
        msg = f"The system {system_key} will be explored"
        msg += f" with {len(lst_4bulk)}-bulk,{len(lst_4adsorption)}"
        msg += f"-adsorption,{len(lst_4surface)}-surface."
        self.logger.info(self._reformat_message(msg))
        # 2.2 exploration for each cluster ... ...
        futures = []
        self._dimer_futures: dict[str, list[Any]] = defaultdict(list)
        if len(lst_4bulk) > 0:
            futures.extend(
                self.__second_step_bulk(
                    lst_4bulk,
                    system_key=system_key,
                )
            )
        if len(lst_4adsorption) > 0:
            for cluster in lst_4adsorption:
                for gas in self.gas_lst:
                    futures.extend(
                        self._2step_ads_submit(
                            helper_adsorption_func=helper_adsorption,
                            cluster=cluster,
                            gas=gas,
                            for_system=system_key,
                        )
                    )
        if len(lst_4surface) > 0:
            thetacutoff = float(self.config.exploration.thetacutoff)
            confidence = float(self.config.exploration.maxconfidence)
            maxtry = int(self.config.exploration.maxtry)
            calc = get_calculator(self.config) if thetacutoff > 0 else None
            for cluster in lst_4surface:
                cluster_key = cluster.get_key_for_metadata(False)
                if self.network.exploration_can_be_finished(
                    confidence=confidence,
                    cluster_key=cluster_key,
                ):
                    self.logger.info(
                        self._reformat_message(
                            f"the cluster {cluster_key} has been explored."
                        )
                    )
                    continue
                fn_params: list[dict[str, Any]] = []
                for _ in range(maxtry):
                    disp = None
                    if thetacutoff > 0:
                        assert calc is not None
                        disp = call_dimer_displace(
                            atoms=cluster.to_ase().copy(),
                            parse_mask_from_atoms=True,
                            calc=calc,
                            mask=None,
                        )
                        can_skip, cosine = (
                            self.network.exploration_can_be_skipped(
                                cluster_key=cluster_key,
                                thetacutoff=thetacutoff,
                                diffpositions=disp,
                            )
                        )
                        if can_skip:
                            self.network.recorder.cluster.setdefault(
                                cluster_key,
                                OldNewRecorder4Confidence(),
                            ).found_skip()
                            self.logger.info(
                                self._reformat_message(
                                    f"Skip to submit dimer task for "
                                    f"{cluster_key}, cosine={cosine:.2f}"
                                )
                            )
                            continue
                    fn_params.append(
                        dict(
                            cluster=cluster,
                            config=self.config,
                            allow_metal_element_in_gas=False,
                            allow_fixed_bonds_change=False,
                            allow_desorption="all",
                            displacement=disp,
                            for_system=system_key,
                            deep_copy=True,
                        )
                    )
                if fn_params:
                    submitted = list(
                        executor_map(
                            fn=helper_dimer,
                            executor=self.executor,
                            fn_params=fn_params,
                            only_submit=True,
                        )
                    )
                    self._dimer_futures[cluster_key].extend(submitted)
                    futures.extend(submitted)
        return True, energy, futures

    def __second_step_bulk(
        self,
        lst: list[Cluster],
        system_key: str = "",
    ) -> list:
        """Submit the NEB tasks of the bulk exploration.

        Note: the exploration of a bulk cluster is finished when all the
        NEB candidates (i.e. the `aseqhull` list of that cluster) have been
        explored, so every remaining candidate is submitted at once and no
        task is canceled.
        """
        futures: list = []
        for cluster in lst:
            cluster_key = cluster.get_key_for_metadata(False)
            candidates = self._2step_bulk_candidates(cluster)
            if len(candidates) == 0:
                msg = f"The bulk exploration for {cluster_key} is finished."
                self.logger.info(self._reformat_message(msg))
                continue
            futures.extend(
                executor_map(
                    fn=helper_neb,
                    executor=self.executor,
                    fn_params=[
                        dict(
                            cluster=cluster,
                            config=self.config,
                            intermediate_atoms=intermediate_atoms,
                            final_atoms=final_atoms,
                            candidate_key=key,
                            for_system=system_key,
                            allow_fixed_bonds_change=False,
                            deep_copy=True,
                        )
                        for key, intermediate_atoms, final_atoms in candidates
                    ],
                    only_submit=True,
                )
            )
            msg = f"Submit {len(candidates)} NEB tasks for "
            msg += f"the bulk cluster {cluster_key}."
            self.logger.info(self._reformat_message(msg))
        return futures
