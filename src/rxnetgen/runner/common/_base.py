import json
import os
import sys
from abc import abstractmethod
from collections.abc import Iterable
from pathlib import Path
from typing import Any

os.environ["LOGURU_FORMAT"] = LOGURU_FORMAT = (
    "<green>{time:YYYY-MM-DD HH:mm:ss.SSS}</green>"
    + " | <level>{level: ^8}</level> | "
    + "<level>{message}</level>"
)

import hydra
import numpy as np
from ase import Atoms
from ase.io import iread
from ase.units import _e as _electron_charge
from ase.units import kB as _boltzmann_constant
from loguru._logger import Core, Logger
from omegaconf import DictConfig, OmegaConf

from rxnetgen.config import (
    Config,
    event_requires_vibration,
    event_uses_lazy_vibration,
    validate_search_reuse_modes,
)
from rxnetgen.config.atoms import AseReadAtomsConfig
from rxnetgen.network import ReactionNetwork
from rxnetgen.network._equivalence import EquivalenceRegistry
from rxnetgen.parallel import get_executor
from graphatoms.system import Cluster, Gas, System
from graphatoms.utils.bytestool import atomic_write_text
from graphatoms.utils.parser import hydra_parse

from ._helper import helper_optimization

_kB_in_JperK = _boltzmann_constant * _electron_charge
LOGURU_FORMAT = os.environ["LOGURU_FORMAT"]
LOGURU_FORMAT_LENGTH = 37


def _unique_clusters_by_itlee(
    values: list[Cluster],
    keys: list[tuple[bool, int, str]],
    candidates: np.ndarray,
    tolerance: float,
    equivalence: EquivalenceRegistry,
    *,
    allow_reflection: bool = False,
    use_hash_bucket: bool = False,
    max_branches: int = 200_000,
    max_compare_per_bucket: int = 1000,
) -> np.ndarray:
    """Merge local environments that are ITLEE-equivalent.

    Exact graph hashes are still used as a fast first pass by the caller.
    This second pass deliberately bypasses the hash veto: the WL hash used
    by GraphAtoms is not a canonical form, and using it as a veto would
    turn thermal/coordination fluctuations into false-new environments.
    """
    representatives: list[int] = []
    buckets: dict[tuple[bool, int, int, tuple], list[int]] = {}
    fields = ("numbers", "is_core", "is_fix", "is_adsorbate")
    for raw_idx in candidates:
        idx = int(raw_idx)
        cluster = values[idx]
        surface, ncore, cluster_key = keys[idx]
        bucket = (
            surface,
            ncore,
            cluster.natoms,
            tuple(np.sort(cluster.numbers).tolist()),
        )
        members = buckets.setdefault(bucket, [])
        merged = False
        for rep_idx in members[:max_compare_per_bucket]:
            rep = values[rep_idx]
            rep_key = keys[rep_idx][2]
            delta = min(
                equivalence.get_delta(cluster_key, default=tolerance),
                equivalence.get_delta(rep_key, default=tolerance),
            )
            if cluster.is_equivalent(
                rep,
                method="itlee",
                tolerance=delta,
                use_hash_bucket=use_hash_bucket,
                fields=fields,
                allow_reflection=allow_reflection,
                max_branches=max_branches,
            ):
                merged = True
                break
        if merged:
            continue
        if cluster_key not in equivalence.clusters:
            equivalence.set_delta(cluster_key, tolerance)
        if len(members) < max_compare_per_bucket:
            members.append(idx)
        representatives.append(idx)
    return np.asarray(representatives, dtype=int)


def create_logger(config: Config, path: Path) -> Logger:
    """Create the runner logger for the given output directory."""
    loglevel = str(config.loglevel).upper()
    logger = Logger(
        core=Core(),
        exception=None,
        depth=0,
        record=False,
        lazy=False,
        colors=False,
        raw=False,
        capture=True,
        patchers=[],
        extra={},
    )
    logger.add(sys.stderr, level=loglevel, format=LOGURU_FORMAT)
    outlogfile = config.logfile
    assert outlogfile is not None
    logname = Path(str(outlogfile)).name
    if logname != "-":
        logger.add(
            path.joinpath(logname),
            level=loglevel,
            format=LOGURU_FORMAT,
        )
    return logger


def system_is_ready_for_exploration(config: Config, system: System) -> bool:
    """Return True if ``system`` is already relaxed (and has frequencies)."""
    need_vib = event_requires_vibration(
        config.event
    ) or event_uses_lazy_vibration(config.event)
    if need_vib and system.frequencies is None:
        return False
    return bool(
        system.check_minima(
            fmax=float(config.event.max_force),
            fqmin=float(config.event.min_frequency),
            only_force=not need_vib,
        )
    )


def parse_system(
    config: Config,
    inp: Atoms | None,
    logger: Logger,
) -> System:
    """Parse a system from the configuration or from an ``Atoms`` object."""
    if inp is None:
        try:
            result: System = hydra_parse(config.system, System)
        except Exception:
            atoms = hydra_parse(config.system, Atoms)
            result = System.from_ase(
                atoms=atoms,
                parse_bonds=config.bonds,  # type: ignore
                parse_atoms_is_outer_or_not=True,
            )
        if config.system.get("attach_is_adsorbate", True):
            result = result.model_copy(
                update=dict(
                    is_adsorbate=np.zeros_like(result.is_outer, dtype=bool)
                ),
                deep=False,
            )
    elif isinstance(inp, Atoms):
        result = System.from_ase(
            atoms=inp,
            parse_bonds=config.bonds,  # type: ignore
            parse_atoms_is_outer_or_not=True,
        )
    else:
        msg = f"Unknown type of input: {type(inp)}"
        logger.error(msg)
        raise ValueError(msg)

    assert isinstance(result, System)
    assert result.pair is not None
    assert result.is_outer is not None
    logger.info(f"Read the system: {result}")
    return result


def find_clusters(
    config: Config,
    system: System,
    gas_lst: list[Gas],
    logger: Logger | None = None,
    equivalence: EquivalenceRegistry | None = None,
) -> tuple[dict[tuple[bool, int, str], Cluster], float]:
    """Enumerate the unique clusters of a system for exploration.

    Exact graph hashes are deduplicated first. When
    `config.geometry.tolerance > 0` and `equivalence` is given, an ITLEE
    pass then merges geometrically equivalent local environments.
    """
    oesc = bool(config.exploration.surface_only_explore_single_core)
    if oesc and len(gas_lst) == 0:
        max_ncore = 1
    else:
        max_ncore = int(config.exploration.max_ncore_for_surface)

    values: list[Cluster] = []
    keys: list[tuple[bool, int, str]] = []
    for core in system.get_site_core(max_ncore=max_ncore):  # type: ignore
        idx_core = np.unique(np.where(core)).astype(int)  # type: ignore
        values.append(
            Cluster.from_select(
                system,
                idx_core,
                env_threshold=config.site.env_threshold,
                max_moved_threshold=config.site.max_moved_threshold,
                method=config.site.method,
            )
        )
        keys.append((True, len(idx_core), values[-1].hash))
    if bool(config.exploration.allow_explore_bulk):
        if system.is_outer is None:
            msg = "System.is_outer is None."
            raise ValueError(msg)
        if system.is_fix is None:
            is_moved = np.ones_like(system.is_outer, dtype=bool)
        else:
            is_moved = np.logical_not(system.is_fix)
        is_inner = np.logical_not(system.is_outer)
        mask = np.logical_and(is_inner, is_moved)
        for idx in np.unique(np.where(mask)).astype(int):
            values.append(
                Cluster.from_select(
                    system,
                    np.array([idx]),
                    env_threshold=config.site.env_threshold,
                    max_moved_threshold=config.site.max_moved_threshold,
                    method=config.site.method,
                )
            )
            keys.append((False, 1, values[-1].hash))

    _, idxs = np.unique([i.hash for i in values], return_index=True)
    n_exact = len(idxs)
    geometry = config.geometry
    tolerance = float(geometry.tolerance)
    if tolerance > 0 and equivalence is not None:
        idxs = _unique_clusters_by_itlee(
            values=values,
            keys=keys,
            candidates=idxs,
            tolerance=tolerance,
            equivalence=equivalence,
            allow_reflection=bool(geometry.allow_reflection),
            use_hash_bucket=bool(geometry.use_hash_bucket),
            max_branches=int(geometry.max_branches),
        )
    if logger is not None:
        logger.info(
            f"Find {len(values)} cluster for system="
            f"{system.hash}. And {n_exact} exact-unique, "
            f"{len(idxs)} ITLEE-unique cluster."
        )
    result = {keys[int(id)]: values[int(id)] for id in idxs}
    energy = np.nan if system.energy is None else system.energy
    return result, energy


class RunnerABC:
    """The base class for all classes.

    It provides:
        1. basic configuration (omegaconf.DictConfig)
        2. output directory (pathlib.Path)
    """

    def __init__(self, *, config: Config) -> None:
        assert isinstance(config, DictConfig | Config)
        self.config: Config = config
        self.path = Path(config.outputs)
        self.path.mkdir(parents=True, exist_ok=True)

        # Logger Configuration
        loglevel = str(config.loglevel).upper()
        try:
            hydracfg = hydra.core.hydra_config.HydraConfig.get()  # type: ignore
            outlogfile = str(hydracfg.job_logging.handlers.file.filename)
        except Exception:
            outlogfile = hydracfg = None
        outlogfile = config.logfile
        assert outlogfile is not None
        outlogfile = str(outlogfile)

        # Logger Setting
        self.logger = log = create_logger(config, self.path)

        # logging directory configuration
        if hydracfg is not None:
            output_dir = hydracfg.runtime.output_dir
        else:
            output_dir = config.outputs
        output_dir = Path(output_dir).absolute()
        self._log_length = 80  # the maximum length of the line in loguru
        log.info("=" * self._log_length)
        log.info("The Configuration:\n" + OmegaConf.to_yaml(config))
        log.info(f"Working floder   : {os.getcwd()}")
        log.info(f"self.path floder : {self.path}")
        log.info(f"Output floder    : {output_dir}")
        log.info(f"Output logfile   : {outlogfile}")
        log.info(f"Output loglevel  : {loglevel.upper()}")
        log.info("=" * self._log_length)

        # check parallel mode
        parallel = str(config.parallel).lower()
        if hydracfg is not None and hydracfg.mode == "MULTIRUN":
            if parallel != "serial":
                msg = (
                    "Please delete '--multirun,-m' option "
                    "when running this script. The multirun "
                    "mode is not supported because this program "
                    f"will be parallelized by '{parallel}' innerly."
                )
                self.logger.error(self._reformat_message(msg))
                raise ValueError(msg)
        if parallel not in [
            "serial",
            "multiprocessing",
            "ray",
        ]:
            msg = (
                f"Invalid parallel mode: {parallel}. Please choose one from "
                "'serial', 'multiprocessing', 'ray'."
            )
            self.logger.error(self._reformat_message(msg))
            raise ValueError(msg)
        # check run_type
        if self.config.run_type not in ["otfkmc", "rxngen"]:
            msg = f"Invalid run_type: {self.config.run_type}."
            msg += " Please choose one from 'otfkmc', 'rxngen'."
            self.logger.error(self._reformat_message(msg))
            raise ValueError(msg)
        validate_search_reuse_modes(self.config)

        T = self.config.event.temperature
        self.__kBT_in_J = T * _kB_in_JperK
        gas_box_length = self.config.gas_pressure_cache_box_length
        self.__gas_box_volume: float = (gas_box_length * 1e-10) ** 3  # m^3
        self.network = ReactionNetwork.from_config(
            self.config, restart=None, remote_mode=False
        )
        gas_name_set = sorted(
            set(self.network.metadata.basic.gas_sticking.keys())
            | set(self.config.initial_gas_pressure.keys())
        )
        new_gas_sticking_dct: dict[str, float] = {}
        self.gas_number_dct: dict[str, float] = {}
        self.__gas_lst: list[Gas] = []

        # Parse all gases first so gas_sticking is normalized before creating
        # multiprocessing workers (which receive a frozen worker_config copy).
        parsed_gases: list[tuple[str, float, Gas, str]] = []
        cached_gases: dict[str, Gas] = {}
        to_opt_gases: list[tuple[str, float, Gas, str]] = []
        for gas_name in gas_name_set:
            s = self.config.event.gas_sticking.get(gas_name, 1.0)
            sticking = float(s) if s is not None else 1.0
            gas = Gas.from_name(
                name_or_smiles=gas_name,
                sticking=sticking,
                parse_bonds=self.config.bonds,  # type: ignore
            )
            gas_k = gas.get_key_for_metadata()
            parsed_gases.append((gas_name, sticking, gas, gas_k))
            new_gas_sticking_dct[gas.smiles] = sticking
            if gas_k in self.network.db_gas:
                loaded_gas = self.network.read_sysgraph(gas_k, "gas")
                assert isinstance(loaded_gas, Gas)
                cached_gases[gas_name] = loaded_gas
            else:
                to_opt_gases.append((gas_name, sticking, gas, gas_k))

        self.config.event.gas_sticking = new_gas_sticking_dct

        pworkers = int(self.config.parallel_workers)
        pworkers: int | None = None if pworkers <= 0 else pworkers
        self.executor = get_executor(
            backend=parallel,
            nworkers=pworkers,
            ncpus_for_tasks=self.config.parallel_ncpus_for_tasks,
            pin_worker_threads=bool(
                getattr(self.config, "pin_worker_threads", True)
            ),
            worker_config=self.config,
            reserve_driver_cpus=int(
                getattr(self.config, "ray_reserve_driver_cpus", -1)
            ),
        )

        if len(to_opt_gases) > 1 and parallel == "multiprocessing":
            from ._helper_tasks import (
                HelperOptimizationResult,
                compute_optimization,
            )

            worker_cfg = (
                None
                if getattr(self.executor, "has_worker_config", False)
                else self.config
            )
            gas_futs = [
                self.executor.submit(
                    compute_optimization,
                    config=worker_cfg,
                    graph=gas,
                    graph_label=gas_name,
                    allow_hash_change=False,
                    allow_not_connected=False,
                    run_vibration=(
                        event_requires_vibration(self.config.event)
                        or event_uses_lazy_vibration(self.config.event)
                    ),
                    deep_copy=True,
                )
                for gas_name, _, gas, _ in to_opt_gases
            ]
            try:
                while gas_futs:
                    batch_res, gas_futs = self.executor.wait_batch(gas_futs)
                    for opt_res in batch_res:
                        assert isinstance(opt_res, HelperOptimizationResult)
                        gname = str(opt_res.graph_label)
                        if isinstance(opt_res.result, Gas):
                            cached_gases[gname] = opt_res.result
                            msg = (
                                f"Optimized gas({gname}) in "
                                f"{opt_res.cost_time:.2f} seconds."
                            )
                            self.logger.info(self._reformat_message(msg))
                        else:
                            msg = (
                                f"Failed to optimize gas({gname}): "
                                f"{opt_res.message}"
                            )
                            self.logger.error(self._reformat_message(msg))
                            raise ValueError(msg)
            except Exception:
                self.executor.shutdown()
                raise
        else:
            for gas_name, _, gas, _ in to_opt_gases:
                opt_gas, _, cost_time = helper_optimization(
                    config=self.config,
                    graph=gas,
                    raise_when_fail=True,
                    allow_hash_change=False,
                    allow_not_connected=False,
                    run_vibration=(
                        event_requires_vibration(self.config.event)
                        or event_uses_lazy_vibration(self.config.event)
                    ),
                    deep_copy=True,
                )
                msg = f"Optimized gas({gas_name}) in {cost_time:.2f} seconds."
                self.logger.info(self._reformat_message(msg))
                if not isinstance(opt_gas, Gas):
                    msg = f"Failed to optimize gas({gas_name})."
                    self.logger.error(self._reformat_message(msg))
                    raise ValueError(msg)
                cached_gases[gas_name] = opt_gas

        for gas_name, sticking, _, gas_k in parsed_gases:
            gas = cached_gases[gas_name]
            self.__gas_lst.append(gas)
            self.network.write_sysgraph(gas, type="gas")
            p = self.config.initial_gas_pressure.get(gas_name, 0.0)
            V, kBT = self.__gas_box_volume, self.__kBT_in_J
            self.gas_number_dct[gas_k] = p * V / kBT
            new_gas_sticking_dct[gas.smiles] = sticking
        self.network.metadata.basic.gas_sticking = new_gas_sticking_dct
        self.config.event.gas_sticking = new_gas_sticking_dct
        log.info("=" * self._log_length)
        log.info(f"New gas sticking dict: {new_gas_sticking_dct}")
        log.info("The Configuration:\n" + OmegaConf.to_yaml(self.config))
        log.info("Update the Configuration of `gas_sticking`.")
        log.info("=" * self._log_length)
        log.info(
            "The configuration of network-metadata:\n"
            + OmegaConf.to_yaml(self.network.metadata.basic)
        )
        log.info("=" * self._log_length)

        msg = f"Gas number dict: {self.gas_number_dct}"
        self.logger.info(self._reformat_message(msg))
        self.__gas_number_path = self.path.joinpath("gas_number.json")
        if self.config.run_type.lower() == "otfkmc":
            if self.config.restart:
                self.load_gas_number_dct()
                msg1 = f"Load gas number dict from {self.__gas_number_path}"
                msg2 = f"Gas number dict(reload): {self.gas_number_dct}"
                self.logger.info(self._reformat_message(msg1))
                self.logger.info(self._reformat_message(msg2))
            else:
                self.persist_gas_number_dct()
                msg = f"Persist gas number dict to {self.__gas_number_path}"
                self.logger.info(self._reformat_message(msg))

        # persist the network for restart. [gas list]
        self.network.persistence()

    def _reformat_message(self, msg: str) -> str:
        return self.network.reformat_message(msg)

    @property
    def gas_lst(self) -> list[Gas]:
        if len(self.network.metadata.basic.gas_sticking) != 0:
            return self.__gas_lst
        else:
            return []

    @property
    def gas_pressure_dct(self) -> dict[str, float]:
        """Get the gas pressure for each gas for this simulation.

        Returns:
            dict[str, float]: the gas pressure for each gas for this simulation.
        """
        V, kBT = self.__gas_box_volume, self.__kBT_in_J
        result: dict[str, float] = {}
        for gas_key, N in self.gas_number_dct.items():
            N = float(0.0 if N <= 0 else N)
            result[gas_key] = N * kBT / V
        return result

    def persist_gas_number_dct(self) -> None:
        """Persist the gas number dct to file."""
        atomic_write_text(
            self.__gas_number_path,
            json.dumps(self.gas_number_dct, indent=4),
        )

    def load_gas_number_dct(self) -> None:
        """Load the gas number dct from file."""
        with open(self.__gas_number_path) as f:
            dct: dict[str, float] = json.load(f)
        self.gas_number_dct.update(dct)

    @abstractmethod
    def run(self, *args, **kwargs) -> Any:
        """Run the class."""

    def get_batch_system_for(self) -> list[System]:
        """Get the batch of systems for the Reaction Network."""
        if self.config.run_type == "rxngen":
            if isinstance(self.config.atoms, AseReadAtomsConfig):
                msg = "Read the system list from "
                msg += f"{self.config.atoms.filename}"
                self.logger.info(self._reformat_message(msg))
                lst: Iterable[Atoms] = iread(self.config.atoms.filename)
                return [self.get_system_for(inp=atoms) for atoms in lst]
        return [self.get_system_for(inp=None)]

    def get_system_for(self, inp: Atoms | None) -> System:
        """Get the system object for exploration.

        if inp is None:
            parse system for first step from config
        else:
            convert inp to System object

        Returns:
            System: the system object for exploration.
        """
        return parse_system(self.config, inp, self.logger)

    def analysis(
        self,
        *args,
        system: System | Atoms | None,
        **kwargs,
    ) -> tuple[dict[tuple[bool, int, str], Cluster], str, float]:
        """Return the dictionary of clusters & system key.

        Returns:
            dct (dict[tuple[bool, int, str], Cluster]):
            system_key (str): the system key.
            energy_opt (float): the optimized energy.
        """
        if not isinstance(system, System):
            system = self.get_system_for(system)
        if not isinstance(system, System):
            msg = f"Unknown type of input: {type(system)}"
            self.logger.error(self._reformat_message(msg))
            raise ValueError(msg)
        sys_k = system.get_key_for_metadata(False)
        if self.network.contain_sysgraph(sys_k, "system"):
            loaded = self.network.read_sysgraph(sys_k, "system", False)
            assert isinstance(loaded, System)
            system = loaded
            msg = f"Load system({sys_k}) from database."
            self.logger.info(self._reformat_message(msg))
        else:
            if bool(self.config.exploration.optimization_for_system):
                system_or_msg, _, _ = helper_optimization(
                    graph=system,
                    config=self.config,
                    allow_hash_change=True,
                    allow_not_connected=False,
                    raise_when_fail=False,
                    run_vibration=False,
                    graph_label=None,
                    deep_copy=True,
                )
                if isinstance(system_or_msg, str):
                    self.logger.warning(self._reformat_message(system_or_msg))
                    msg = f"Optimization system({sys_k}) failed. skip it."
                    self.logger.info(self._reformat_message(msg))
                    return {}, "", np.nan
                elif not isinstance(system_or_msg, System):
                    msg = f"Unknown type of output: {type(system_or_msg)}"
                    self.logger.error(self._reformat_message(msg))
                    raise ValueError(msg)
                else:
                    system = system_or_msg
                    msg = f"Optimization system({sys_k}) "
                    msg += f"successfully. E={system.energy}"
                    self.logger.info(self._reformat_message(msg))
                    self.network.write_sysgraph(system, "system")

        result, energy = find_clusters(
            self.config,
            system,
            self.gas_lst,
            self.logger,
            equivalence=self.network.equivalence,
        )
        return result, system.get_key_for_metadata(False), energy

    def analysis_batch(
        self,
        systems: dict[str, System | Atoms | None],
    ) -> dict[str, tuple[dict[tuple[bool, int, str], Cluster], str, float]]:
        """Analyze multiple systems, parallelizing uncached relaxations."""
        if (
            len(systems) <= 1
            or str(self.config.parallel).lower() == "serial"
            or not bool(self.config.exploration.optimization_for_system)
        ):
            return {
                req_key: self.analysis(system=sys_obj)
                for req_key, sys_obj in systems.items()
            }

        from ._helper_tasks import (
            HelperOptimizationResult,
            compute_optimization,
        )

        resolved_systems: dict[str, System] = {}
        to_opt: dict[str, System] = {}
        req_to_initial_key: dict[str, str] = {}

        for req_key, sys_obj in systems.items():
            if not isinstance(sys_obj, System):
                sys_obj = self.get_system_for(sys_obj)
            if not isinstance(sys_obj, System):
                msg = f"Unknown type of input: {type(sys_obj)}"
                self.logger.error(self._reformat_message(msg))
                raise ValueError(msg)
            sys_k = sys_obj.get_key_for_metadata(False)
            req_to_initial_key[req_key] = sys_k
            if sys_k in resolved_systems or sys_k in to_opt:
                continue
            if self.network.contain_sysgraph(sys_k, "system"):
                loaded = self.network.read_sysgraph(sys_k, "system", False)
                assert isinstance(loaded, System)
                resolved_systems[sys_k] = loaded
                msg = f"Load system({sys_k}) from database."
                self.logger.info(self._reformat_message(msg))
            else:
                to_opt[sys_k] = sys_obj

        failed_keys: set[str] = set()
        if len(to_opt) == 1:
            sys_k, sys_obj = next(iter(to_opt.items()))
            system_or_msg, _, _ = helper_optimization(
                graph=sys_obj,
                config=self.config,
                allow_hash_change=True,
                allow_not_connected=False,
                raise_when_fail=False,
                run_vibration=False,
                graph_label=None,
                deep_copy=True,
            )
            if isinstance(system_or_msg, str):
                self.logger.warning(self._reformat_message(system_or_msg))
                msg = f"Optimization system({sys_k}) failed. skip it."
                self.logger.info(self._reformat_message(msg))
                failed_keys.add(sys_k)
            elif not isinstance(system_or_msg, System):
                msg = f"Unknown type of output: {type(system_or_msg)}"
                self.logger.error(self._reformat_message(msg))
                raise ValueError(msg)
            else:
                msg = (
                    f"Optimization system({sys_k}) "
                    f"successfully. E={system_or_msg.energy}"
                )
                self.logger.info(self._reformat_message(msg))
                self.network.write_sysgraph(system_or_msg, "system")
                resolved_systems[sys_k] = system_or_msg
        elif len(to_opt) > 1:
            worker_cfg = (
                None
                if getattr(self.executor, "has_worker_config", False)
                else self.config
            )
            futures = [
                self.executor.submit(
                    compute_optimization,
                    config=worker_cfg,
                    graph=sys_obj,
                    graph_label=sys_k,
                    allow_hash_change=True,
                    allow_not_connected=False,
                    run_vibration=False,
                    deep_copy=True,
                )
                for sys_k, sys_obj in to_opt.items()
            ]
            while futures:
                batch_res, futures = self.executor.wait_batch(futures)
                for opt_res in batch_res:
                    assert isinstance(opt_res, HelperOptimizationResult)
                    sys_k = str(opt_res.graph_label)
                    if isinstance(opt_res.result, System):
                        msg = (
                            f"Optimization system({sys_k}) "
                            f"successfully. E={opt_res.result.energy}"
                        )
                        self.logger.info(self._reformat_message(msg))
                        self.network.write_sysgraph(opt_res.result, "system")
                        resolved_systems[sys_k] = opt_res.result
                    else:
                        self.logger.warning(
                            self._reformat_message(opt_res.message)
                        )
                        msg = f"Optimization system({sys_k}) failed. skip it."
                        self.logger.info(self._reformat_message(msg))
                        failed_keys.add(sys_k)

        out: dict[
            str, tuple[dict[tuple[bool, int, str], Cluster], str, float]
        ] = {}
        cluster_cache: dict[
            str, tuple[dict[tuple[bool, int, str], Cluster], str, float]
        ] = {}
        for req_key in systems:
            sys_k = req_to_initial_key[req_key]
            if sys_k in failed_keys or sys_k not in resolved_systems:
                out[req_key] = ({}, "", np.nan)
                continue
            if sys_k not in cluster_cache:
                sys_resolved = resolved_systems[sys_k]
                res_dct, energy = find_clusters(
                    self.config,
                    sys_resolved,
                    self.gas_lst,
                    self.logger,
                    equivalence=self.network.equivalence,
                )
                cluster_cache[sys_k] = (
                    res_dct,
                    sys_resolved.get_key_for_metadata(False),
                    energy,
                )
            out[req_key] = cluster_cache[sys_k]
        return out
