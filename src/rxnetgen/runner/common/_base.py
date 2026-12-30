import json
import os
import sys
from abc import abstractmethod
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
from ase.io import read as ase_read
from ase.units import _e as _electron_charge
from ase.units import kB as _boltzmann_constant
from loguru._logger import Core, Logger
from omegaconf import DictConfig, OmegaConf

from rxnetgen.config import (
    Config,
    event_requires_vibration,
    event_uses_lazy_vibration,
    validate_search_reuse_modes,
    validate_simplified_threshold_for_structures,
)
from rxnetgen.config.atoms import AseReadAtomsConfig
from rxnetgen.network import ReactionNetwork
from rxnetgen.network._equivalence import EquivalenceRegistry
from rxnetgen.parallel import get_executor, resolve_rxnetgen_parallel
from rxnetgen.runner.common._substrate import (
    apply_substrate_policy_to_graph,
    resolve_substrate_policy,
    strip_all_fixed_for_graphatoms,
)
from graphatoms.system import Cluster, Gas, SysGraph, System
from graphatoms.utils.bytestool import atomic_write_text
from graphatoms.utils.parser import hydra_parse

from ._helper import helper_optimization
import contextlib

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
            atoms = strip_all_fixed_for_graphatoms(
                hydra_parse(config.system, Atoms)
            )
            result = System.from_ase(
                atoms=atoms,
                parse_bonds=config.bonds,  # type: ignore
                parse_atoms_is_outer_or_not=True,
            )
        if config.system.get("attach_is_adsorbate", True) and (
            result.is_adsorbate is None
        ):
            result = result.model_copy(
                update=dict(
                    is_adsorbate=np.zeros_like(result.is_outer, dtype=bool)
                ),
                deep=False,
            )
    elif isinstance(inp, Atoms):
        result = System.from_ase(
            atoms=strip_all_fixed_for_graphatoms(inp),
            parse_bonds=config.bonds,  # type: ignore
            parse_atoms_is_outer_or_not=True,
        )
    else:
        msg = f"Unknown type of input: {type(inp)}"
        logger.error(msg)
        raise ValueError(msg)

    assert isinstance(result, System)
    result = apply_substrate_policy_to_graph(config, result)  # type: ignore[assignment]
    assert result.pair is not None
    assert result.is_outer is not None
    validate_simplified_threshold_for_structures(
        config, [result], logger=logger
    )
    logger.info(f"Read the system: {result}")
    return result


def read_configured_batch_atoms(
    config: Config,
) -> tuple[str, list[Atoms]] | None:
    """Read multi-frame trajectory if ``config.atoms`` specifies a file read."""
    atoms_cfg = getattr(config, "atoms", None)
    if atoms_cfg is None:
        return None
    filename: str | None = None
    if isinstance(atoms_cfg, AseReadAtomsConfig):
        filename = str(atoms_cfg.filename)
    elif isinstance(atoms_cfg, DictConfig):
        cfg_type = OmegaConf.get_type(atoms_cfg)
        target = str(atoms_cfg.get("_target_", ""))
        if (
            cfg_type is AseReadAtomsConfig or target == "ase.io.read"
        ) and atoms_cfg.get("filename") is not None:
            filename = str(atoms_cfg.filename)
    if not filename:
        return None
    frames = ase_read(filename, index=":")
    if isinstance(frames, Atoms):
        return filename, [frames]
    return filename, list(frames)


def _collect_bulk_clusters_for_system(
    config: Config,
    system: System,
    spatial_index: Any,
    active_mask: np.ndarray | None,
) -> list[Cluster]:
    """Carve bulk single-core clusters for inner unfixed atoms."""
    if system.is_outer is None:
        raise ValueError("System.is_outer is None.")
    is_moved = (
        np.ones_like(system.is_outer, dtype=bool)
        if system.is_fix is None
        else np.logical_not(system.is_fix)
    )
    mask = np.logical_and(np.logical_not(system.is_outer), is_moved)
    if active_mask is not None:
        mask = np.logical_and(mask, np.asarray(active_mask, dtype=bool))
    bulk_cores = [
        np.array([int(idx)], dtype=np.int32) for idx in np.flatnonzero(mask)
    ]
    if not bulk_cores:
        return []
    return Cluster.batch_from_select(
        system,
        bulk_cores,
        env_threshold=config.site.env_threshold,
        max_moved_threshold=config.site.max_moved_threshold,
        method=config.site.method,
        spatial_index=spatial_index,
    )


def find_clusters(
    config: Config,
    system: System,
    gas_lst: list[Gas],
    logger: Logger | None = None,
    equivalence: EquivalenceRegistry | None = None,
    *,
    active_mask: np.ndarray | None = None,
) -> tuple[dict[tuple[bool, int, str], Cluster], float]:
    """Enumerate the unique clusters of a system for exploration."""
    oesc = bool(config.exploration.surface_only_explore_single_core)
    max_ncore = (
        1
        if oesc and len(gas_lst) == 0
        else int(config.exploration.max_ncore_for_surface)
    )
    spatial_cutoff = (
        max(6.0, float(config.site.env_threshold))
        if str(config.site.method).lower() == "distance"
        else 6.0
    )
    spatial_index = system.get_spatial_index(cutoff=spatial_cutoff)

    values: list[Cluster] = []
    keys: list[tuple[bool, int, str]] = []
    eff_surface_active = (
        np.asarray(active_mask, dtype=bool)
        & np.asarray(system.is_outer, dtype=bool)
        if active_mask is not None and system.is_outer is not None
        else None
    )
    cores_by_k = system.get_site_cores(
        max_ncore=max_ncore,
        surface_only=True,
        active=eff_surface_active,
    )
    for k in range(1, max_ncore + 1):
        cores_k = cores_by_k.get(k)
        if cores_k is None or len(cores_k) == 0:
            continue
        for c in Cluster.batch_from_select(
            system,
            cores_k,
            env_threshold=config.site.env_threshold,
            max_moved_threshold=config.site.max_moved_threshold,
            method=config.site.method,
            spatial_index=spatial_index,
        ):
            values.append(c)
            keys.append((True, k, c.hash))

    if bool(config.exploration.allow_explore_bulk):
        for c in _collect_bulk_clusters_for_system(
            config, system, spatial_index, active_mask
        ):
            values.append(c)
            keys.append((False, 1, c.hash))

    seen_keys: set[tuple[bool, int, str]] = set()
    unique_idxs = [
        idx
        for idx, key in enumerate(keys)
        if not (key in seen_keys or seen_keys.add(key))  # type: ignore[func-returns-value]
    ]
    idxs = np.asarray(unique_idxs, dtype=int)
    n_exact = len(idxs)
    geometry = config.geometry
    tolerance = float(geometry.tolerance)
    if tolerance > 0 and equivalence is not None and len(idxs) > 0:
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
    result = {keys[int(i)]: values[int(i)] for i in idxs}
    energy = np.nan if system.energy is None else system.energy
    return result, energy


class RunnerABC:
    """The base class for all classes.

    It provides:
        1. basic configuration (omegaconf.DictConfig)
        2. output directory (pathlib.Path)
    """

    def __init__(self, *, config: Config) -> None:
        if not isinstance(config, DictConfig | Config):
            raise TypeError(
                f"Expected Config or DictConfig, got {type(config)}"
            )
        self.config: Config = config
        if str(getattr(config, "parallel", "")).lower() in (
            "dask-mpi",
            "dask_mpi",
        ):
            from arrayff.parallel.backends.dask import bootstrap_dask_mpi

            ncpus_init = max(
                1, int(getattr(config, "parallel_ncpus_for_tasks", 1))
            )
            pin_init = bool(getattr(config, "pin_worker_threads", True))
            iface_init = getattr(config, "parallel_interface", None)
            bootstrap_dask_mpi(
                worker_threads=ncpus_init if pin_init else 1,
                interface=str(iface_init) if iface_init else None,
            )
        self.path = Path(config.outputs)
        self.path.mkdir(parents=True, exist_ok=True)

        loglevel = str(config.loglevel).upper()
        try:
            hydracfg = hydra.core.hydra_config.HydraConfig.get()  # type: ignore
        except Exception:
            hydracfg = None
        if config.logfile is None:
            raise ValueError("config.logfile must not be None.")
        outlogfile = str(config.logfile)

        self.logger = log = create_logger(config, self.path)
        output_dir = Path(
            hydracfg.runtime.output_dir
            if hydracfg is not None
            else config.outputs
        ).absolute()
        self._log_length = 80
        log.info("=" * self._log_length)
        log.info("The Configuration:\n" + OmegaConf.to_yaml(config))
        log.info(f"Working floder   : {os.getcwd()}")
        log.info(f"self.path floder : {self.path}")
        log.info(f"Output floder    : {output_dir}")
        log.info(f"Output logfile   : {outlogfile}")
        log.info(f"Output loglevel  : {loglevel.upper()}")
        log.info("=" * self._log_length)

        parallel = self._validate_runner_mode(hydracfg)
        self._validate_initial_simplified_threshold()
        T = self.config.event.temperature
        self.__kBT_in_J = T * _kB_in_JperK
        gas_box_length = self.config.gas_pressure_cache_box_length
        self.__gas_box_volume: float = (gas_box_length * 1e-10) ** 3
        self.network = ReactionNetwork.from_config(
            self.config, restart=None, remote_mode=False
        )
        self._substrate_policy = resolve_substrate_policy(self.config)
        self._substrate_reference: Any = None
        self.gas_number_dct: dict[str, float] = {}
        self.__gas_lst: list[Gas] = []
        self._initialize_gases_and_executor(parallel)
        self.logger.info(
            "The configuration of network-metadata:\n"
            + OmegaConf.to_yaml(self.network.metadata.basic)
        )
        self.logger.info("=" * self._log_length)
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
        self.network.persistence()

    def _validate_runner_mode(self, hydracfg: Any) -> str:
        """Validate and auto-resolve ``parallel`` backend and ``run_type``."""
        raw_pw = int(self.config.parallel_workers)
        ncpus = max(1, int(getattr(self.config, "parallel_ncpus_for_tasks", 1)))
        reserve = int(getattr(self.config, "ray_reserve_driver_cpus", -1))
        parallel, resolved_workers = resolve_rxnetgen_parallel(
            str(self.config.parallel),
            parallel_workers=raw_pw,
            ncpus_for_tasks=ncpus,
            reserve_driver_cpus=reserve,
            logger=self.logger,
        )
        self._resolved_parallel: str = parallel
        self._resolved_workers: int = int(resolved_workers)
        if (
            hydracfg is not None
            and hydracfg.mode == "MULTIRUN"
            and parallel != "serial"
        ):
            msg = (
                "Please delete '--multirun,-m' option "
                "when running this script. The multirun "
                "mode is not supported because this program "
                f"will be parallelized by '{parallel}' innerly."
            )
            self.logger.error(self._reformat_message(msg))
            raise ValueError(msg)
        if self.config.run_type not in ["otfkmc", "rxngen"]:
            msg = (
                f"Invalid run_type: {self.config.run_type}. "
                "Please choose one from 'otfkmc', 'rxngen'."
            )
            self.logger.error(self._reformat_message(msg))
            raise ValueError(msg)
        validate_search_reuse_modes(self.config)
        return parallel

    def _validate_initial_simplified_threshold(self) -> None:
        """Fail fast before network/pool init if cutoff violates cell bounds."""
        structures: list[Atoms | SysGraph] = []
        if self.config.run_type == "rxngen":
            try:
                batch = read_configured_batch_atoms(self.config)
            except Exception:
                batch = None
            if batch is not None:
                structures.extend(batch[1])
        if not structures and getattr(self.config, "system", None) is not None:
            try:
                obj = hydra_parse(self.config.system, object)
            except Exception:
                obj = None
            if isinstance(obj, Atoms | SysGraph):
                structures.append(obj)
            elif isinstance(obj, list):
                structures.extend(
                    st for st in obj if isinstance(st, Atoms | SysGraph)
                )
        if not structures and getattr(self.config, "atoms", None) is not None:
            try:
                obj = hydra_parse(self.config.atoms, object)  # type: ignore[arg-type]
            except Exception:
                obj = None
            if isinstance(obj, Atoms | SysGraph):
                structures.append(obj)
            elif isinstance(obj, list):
                structures.extend(
                    st for st in obj if isinstance(st, Atoms | SysGraph)
                )
        if structures:
            validate_simplified_threshold_for_structures(
                self.config, structures, logger=self.logger
            )

    def _build_worker_pool(self, parallel: str, pworkers: int | None) -> Any:
        """Create a persistent ``arrayff.parallel`` worker pool."""
        from arrayff.parallel import (
            compute_worker_slots,
            detect_available_cpus,
            get_worker_pool,
        )
        from rxnetgen.runner.common._compute_worker import (
            RXNETGEN_METHOD_CACHE_SPECS,
            _RxNetWorkerFactory,
        )

        # Allow external MPIWorkerPoolSession (from ``rxnetgen.runner:run``)
        # to inject its rank-0 pool directly without re-entering SPMD dispatch.
        injected = getattr(self, "_injected_worker_pool", None)
        if injected is not None:
            return injected

        ncpus = max(1, int(getattr(self.config, "parallel_ncpus_for_tasks", 1)))
        pin = bool(getattr(self.config, "pin_worker_threads", True))
        reserve = int(getattr(self.config, "ray_reserve_driver_cpus", -1))
        pool_kw: dict[str, Any] = {
            "worker_threads": ncpus if pin else 1,
            "method_cache_specs": RXNETGEN_METHOD_CACHE_SPECS,
        }
        req_size: int | None = pworkers
        if parallel == "multiprocessing":
            total_cpus = detect_available_cpus()
            if req_size is None:
                req_size = compute_worker_slots(
                    total_cpus,
                    cpus_per_worker=ncpus,
                    reserve_driver_cpus=reserve,
                )
        elif parallel == "ray":
            ngpus = float(getattr(self.config, "parallel_ngpus_for_tasks", 0.0))
            pool_kw["cpus_per_worker"] = ncpus
            if ngpus > 0.0:
                pool_kw["gpus_per_worker"] = ngpus
            addr = getattr(self.config, "parallel_address", None)
            if addr:
                pool_kw["address"] = str(addr)
        elif parallel in ("dask", "dask-mpi"):
            addr = getattr(self.config, "parallel_address", None)
            sched_file = getattr(self.config, "parallel_scheduler_file", None)
            iface = getattr(self.config, "parallel_interface", None)
            if parallel == "dask" and addr:
                pool_kw["address"] = str(addr)
            if parallel == "dask" and sched_file:
                pool_kw["scheduler_file"] = str(sched_file)
            if iface:
                pool_kw["interface"] = str(iface)
            if parallel == "dask-mpi":
                pool_kw["shutdown_mpi_on_exit"] = True
        elif parallel == "mpi":
            from arrayff.parallel import MPIWorkerPoolSession

            self._mpi_session = MPIWorkerPoolSession(
                _RxNetWorkerFactory(self.config),
                size=req_size,
                worker_threads=ncpus if pin else 1,
                method_cache_specs=RXNETGEN_METHOD_CACHE_SPECS,
            )
            pool_or_none = self._mpi_session.__enter__()
            return pool_or_none
        return get_worker_pool(
            _RxNetWorkerFactory(self.config),
            backend=parallel,
            size=req_size,
            **pool_kw,
        )

    def _resolve_canonical_gas_entries(
        self,
    ) -> list[tuple[str, float, Gas, str]]:
        """Deduplicate gas identifiers by canonical metadata key.

        Prefers caller-supplied names (``initial_gas_pressure``, then
        ``config.event.gas_sticking``) over legacy SMILES aliases loaded from
        restarted ``metadata-basic.json`` files.
        """
        gas_cache_by_name: dict[str, tuple[Gas, str]] = {}

        def _parse_gas_key(name: str) -> tuple[Gas, str]:
            cached = gas_cache_by_name.get(name)
            if cached is not None:
                return cached
            gas_obj = Gas.from_name(
                name_or_smiles=name,
                sticking=1.0,
                parse_bonds=self.config.bonds,  # type: ignore
            )
            pair = (gas_obj, gas_obj.get_key_for_metadata())
            gas_cache_by_name[name] = pair
            return pair

        def _sticking_by_canon(
            mapping: dict[str, Any],
        ) -> dict[str, float]:
            resolved: dict[str, float] = {}
            for raw_k, raw_v in mapping.items():
                if raw_v is not None:
                    _, ck = _parse_gas_key(raw_k)
                    resolved.setdefault(ck, float(raw_v))
            return resolved

        cfg_stick = _sticking_by_canon(self.config.event.gas_sticking)
        meta_stick = _sticking_by_canon(
            self.network.metadata.basic.gas_sticking
        )

        chosen_name_by_canon: dict[str, str] = {}
        for source_keys in (
            sorted(self.config.initial_gas_pressure.keys()),
            sorted(self.config.event.gas_sticking.keys()),
            sorted(self.network.metadata.basic.gas_sticking.keys()),
        ):
            for raw_name in source_keys:
                _, ck_raw = _parse_gas_key(raw_name)
                chosen_name_by_canon.setdefault(ck_raw, raw_name)

        entries: list[tuple[str, float, Gas, str]] = []
        for gas_name in sorted(chosen_name_by_canon.values()):
            base_gas, gas_k = _parse_gas_key(gas_name)
            s = self.config.event.gas_sticking.get(gas_name)
            if s is not None:
                sticking = float(s)
            else:
                sticking = cfg_stick.get(gas_k, meta_stick.get(gas_k, 1.0))
            gas = (
                base_gas
                if base_gas.sticking == sticking
                else base_gas.model_copy(update={"sticking": sticking})
            )
            entries.append((gas_name, sticking, gas, gas_k))
        return entries

    def _initialize_gases_and_executor(self, parallel: str) -> None:
        """Parse gases, create worker pool/executor, and relax gases."""
        parsed_gases = self._resolve_canonical_gas_entries()
        new_gas_sticking_dct: dict[str, float] = {}
        cached_gases: dict[str, Gas] = {}
        to_opt_gases: list[tuple[str, float, Gas, str]] = []
        for gas_name, sticking, gas, gas_k in parsed_gases:
            # Preserve the user's original gas identifier (e.g. "CH3OH", "H2O")
            # rather than gas.smiles ("CO", "O") so restarts never misparse
            # methanol/water as carbon monoxide / atomic oxygen via ASE names.
            new_gas_sticking_dct[gas_name] = sticking
            if gas_k in self.network.db_gas:
                loaded_gas = self.network.read_sysgraph(gas_k, "gas")
                if not isinstance(loaded_gas, Gas):
                    raise TypeError(f"Expected Gas for {gas_k}")
                cached_gases[gas_name] = loaded_gas
            else:
                to_opt_gases.append((gas_name, sticking, gas, gas_k))

        self.config.event.gas_sticking = new_gas_sticking_dct
        raw_pw = int(self.config.parallel_workers)
        pworkers: int | None = None if raw_pw <= 0 else raw_pw
        self.worker_pool: Any = None
        if parallel in ("multiprocessing", "ray", "dask", "dask-mpi", "mpi"):
            self.worker_pool = self._build_worker_pool(parallel, pworkers)
            self.executor = get_executor(backend="serial")
        else:
            self.executor = get_executor(backend="serial")
        self._optimize_missing_gases(parallel, to_opt_gases, cached_gases)

        for gas_name, sticking, _, gas_k in parsed_gases:
            gas = cached_gases[gas_name]
            self.__gas_lst.append(gas)
            self.network.write_sysgraph(gas, type="gas")
            p = self.config.initial_gas_pressure.get(gas_name, 0.0)
            self.gas_number_dct[gas_k] = (
                p * self.__gas_box_volume / self.__kBT_in_J
            )
            new_gas_sticking_dct[gas_name] = sticking
        self.network.metadata.basic.gas_sticking = new_gas_sticking_dct
        self.config.event.gas_sticking = new_gas_sticking_dct
        log = self.logger
        log.info("=" * self._log_length)
        log.info(f"New gas sticking dict: {new_gas_sticking_dct}")
        log.info("The Configuration:\n" + OmegaConf.to_yaml(self.config))
        log.info("Update the Configuration of `gas_sticking`.")
        log.info("=" * self._log_length)

    def _optimize_missing_gases_pool(
        self,
        to_opt_gases: list[tuple[str, float, Gas, str]],
        cached_gases: dict[str, Gas],
        run_vib: bool,
    ) -> None:
        """Relax uncached gases concurrently on ``self.worker_pool``."""
        from ._helper_tasks import HelperOptimizationResult

        pool = self.worker_pool
        idx = 0
        try:
            while idx < len(to_opt_gases) or pool.inflight_count > 0:
                while idx < len(to_opt_gases) and pool.has_idle:
                    gas_name, _, gas, _ = to_opt_gases[idx]
                    idx += 1
                    pool.submit(
                        "run_optimization",
                        gas,
                        gas_name,
                        meta=gas_name,
                        allow_hash_change=False,
                        allow_not_connected=False,
                        run_vibration=run_vib,
                        deep_copy=True,
                    )
                if pool.inflight_count == 0:
                    break
                for opt_res, meta_name, exc in pool.wait_batch(
                    max_returns=max(1, pool.inflight_count), timeout=None
                ):
                    if exc is not None:
                        raise RuntimeError(
                            f"Failed to optimize gas({meta_name}): {exc}"
                        ) from exc
                    if not isinstance(opt_res, HelperOptimizationResult):
                        raise TypeError("Unexpected optimization result.")
                    gname = str(opt_res.graph_label)
                    if not isinstance(opt_res.result, Gas):
                        msg = (
                            f"Failed to optimize gas({gname}): "
                            f"{opt_res.message}"
                        )
                        self.logger.error(self._reformat_message(msg))
                        raise ValueError(msg)
                    cached_gases[gname] = opt_res.result
                    msg = (
                        f"Optimized gas({gname}) in "
                        f"{opt_res.cost_time:.2f} seconds."
                    )
                    self.logger.info(self._reformat_message(msg))
        except Exception:
            pool.close()
            raise

    def _optimize_missing_gases(
        self,
        parallel: str,
        to_opt_gases: list[tuple[str, float, Gas, str]],
        cached_gases: dict[str, Gas],
    ) -> None:
        """Optimize any gases not yet stored in ``network.db_gas``."""
        run_vib = event_requires_vibration(
            self.config.event
        ) or event_uses_lazy_vibration(self.config.event)
        if len(to_opt_gases) > 1 and self.worker_pool is not None:
            self._optimize_missing_gases_pool(
                to_opt_gases, cached_gases, run_vib
            )
            return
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
                    run_vibration=run_vib,
                    deep_copy=True,
                )
                for gas_name, _, gas, _ in to_opt_gases
            ]
            try:
                while gas_futs:
                    batch_res, gas_futs = self.executor.wait_batch(gas_futs)
                    for opt_res in batch_res:
                        if not isinstance(opt_res, HelperOptimizationResult):
                            raise TypeError("Unexpected optimization result.")
                        gname = str(opt_res.graph_label)
                        if not isinstance(opt_res.result, Gas):
                            msg = (
                                f"Failed to optimize gas({gname}): "
                                f"{opt_res.message}"
                            )
                            self.logger.error(self._reformat_message(msg))
                            raise ValueError(msg)
                        cached_gases[gname] = opt_res.result
                        msg = (
                            f"Optimized gas({gname}) in "
                            f"{opt_res.cost_time:.2f} seconds."
                        )
                        self.logger.info(self._reformat_message(msg))
            except Exception:
                self.executor.shutdown()
                raise
            return

        for gas_name, _, gas, _ in to_opt_gases:
            opt_gas, _, cost_time = helper_optimization(
                config=self.config,
                graph=gas,
                raise_when_fail=True,
                allow_hash_change=False,
                allow_not_connected=False,
                run_vibration=run_vib,
                deep_copy=True,
            )
            msg = f"Optimized gas({gas_name}) in {cost_time:.2f} seconds."
            self.logger.info(self._reformat_message(msg))
            if not isinstance(opt_gas, Gas):
                msg = f"Failed to optimize gas({gas_name})."
                self.logger.error(self._reformat_message(msg))
                raise ValueError(msg)
            cached_gases[gas_name] = opt_gas

    def _reformat_message(self, msg: str) -> str:
        net = getattr(self, "network", None)
        return net.reformat_message(msg) if net is not None else msg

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
        """Load the gas number dct from file (initializing if absent)."""
        if not self.__gas_number_path.exists():
            self.persist_gas_number_dct()
            return
        with open(self.__gas_number_path) as f:
            dct: dict[str, float] = json.load(f)
        self.gas_number_dct.update(dct)

    @abstractmethod
    def run(self, *args, **kwargs) -> Any:
        """Run the class."""

    def get_batch_system_for(self) -> list[System]:
        """Get the batch of systems for the Reaction Network."""
        if self.config.run_type == "rxngen":
            batch = read_configured_batch_atoms(self.config)
            if batch is not None:
                filename, frames = batch
                msg = f"Read the system list from {filename}"
                self.logger.info(self._reformat_message(msg))
                return [self.get_system_for(inp=atoms) for atoms in frames]
        return [self.get_system_for(inp=None)]

    def close(self) -> None:
        """Release worker pool, executor, database, and logger handlers."""
        if getattr(self, "_closed", False):
            return
        self._closed = True
        mpi_session = getattr(self, "_mpi_session", None)
        if mpi_session is not None:
            with contextlib.suppress(Exception):
                mpi_session.__exit__(None, None, None)
            self._mpi_session = None
            self.worker_pool = None
        worker_pool = getattr(self, "worker_pool", None)
        if (
            worker_pool is not None
            and getattr(self, "_injected_worker_pool", None) is None
        ):
            with contextlib.suppress(Exception):
                worker_pool.close()
        executor = getattr(self, "executor", None)
        if executor is not None:
            with contextlib.suppress(Exception):
                executor.shutdown(wait=True)
        network = getattr(self, "network", None)
        if network is not None and hasattr(network, "close"):
            with contextlib.suppress(Exception):
                network.close()
        logger = getattr(self, "logger", None)
        if logger is not None:
            with contextlib.suppress(Exception):
                logger.remove()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def __del__(self) -> None:
        with contextlib.suppress(Exception):
            self.close()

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
        from ._incremental import fast_state_key

        opt_sys_enabled = bool(self.config.exploration.optimization_for_system)
        sys_k = (
            system.get_key_for_metadata(False)
            if opt_sys_enabled or len(self.network.db_system) > 0
            else fast_state_key(system)
        )
        if len(self.network.db_system) > 0 and self.network.contain_sysgraph(
            sys_k, "system"
        ):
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
            active_mask=kwargs.get("active_mask"),
        )
        return result, sys_k, energy

    def _optimize_uncached_systems_batch(
        self,
        to_opt: dict[str, System],
        resolved_systems: dict[str, System],
    ) -> set[str]:
        """Relax uncached systems in ``to_opt`` and return failed keys."""
        from ._helper_tasks import (
            HelperOptimizationResult,
            compute_optimization,
        )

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
            return failed_keys

        if len(to_opt) > 1 and getattr(self, "worker_pool", None) is not None:
            return self._optimize_uncached_systems_pool(
                to_opt, resolved_systems
            )

        if len(to_opt) > 1:
            worker_cfg = (
                None
                if getattr(self.executor, "has_worker_config", False)
                else self.config
            )
            eff_nw = max(1, int(getattr(self.executor, "nworkers", 1)))
            max_inflight = max(2, eff_nw * 2)
            opt_items = list(to_opt.items())
            next_idx = 0
            futures: list[Any] = []
            while next_idx < len(opt_items) or futures:
                while next_idx < len(opt_items) and len(futures) < max_inflight:
                    sys_k_sub, sys_obj_sub = opt_items[next_idx]
                    next_idx += 1
                    futures.append(
                        self.executor.submit(
                            compute_optimization,
                            config=worker_cfg,
                            graph=sys_obj_sub,
                            graph_label=sys_k_sub,
                            allow_hash_change=True,
                            allow_not_connected=False,
                            run_vibration=False,
                            deep_copy=True,
                        )
                    )
                if not futures:
                    break
                batch_res, futures = self.executor.wait_batch(
                    futures, max_returns=max(16, eff_nw // 2)
                )
                for opt_res in batch_res:
                    if not isinstance(opt_res, HelperOptimizationResult):
                        raise TypeError("Unexpected optimization result.")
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
        return failed_keys

    def _optimize_uncached_systems_pool(
        self,
        to_opt: dict[str, System],
        resolved_systems: dict[str, System],
    ) -> set[str]:
        """Relax uncached systems concurrently on ``self.worker_pool``."""
        from ._helper_tasks import HelperOptimizationResult

        pool = self.worker_pool
        failed_keys: set[str] = set()
        opt_items = list(to_opt.items())
        next_idx = 0
        while next_idx < len(opt_items) or pool.inflight_count > 0:
            while next_idx < len(opt_items) and pool.has_idle:
                sys_k_sub, sys_obj_sub = opt_items[next_idx]
                next_idx += 1
                pool.submit(
                    "run_optimization",
                    sys_obj_sub,
                    sys_k_sub,
                    meta=sys_k_sub,
                    allow_hash_change=True,
                    allow_not_connected=False,
                    run_vibration=False,
                    deep_copy=True,
                )
            if pool.inflight_count == 0:
                break
            cap = max(16, int(pool.size) // 2)
            for opt_res, meta_k, exc in pool.wait_batch(
                max_returns=min(cap, pool.inflight_count), timeout=None
            ):
                if exc is not None:
                    self.logger.warning(
                        self._reformat_message(
                            f"Optimization system({meta_k}) failed: {exc}"
                        )
                    )
                    failed_keys.add(str(meta_k))
                    continue
                if not isinstance(opt_res, HelperOptimizationResult):
                    raise TypeError("Unexpected optimization result.")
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
                    self.logger.warning(self._reformat_message(opt_res.message))
                    msg = f"Optimization system({sys_k}) failed. skip it."
                    self.logger.info(self._reformat_message(msg))
                    failed_keys.add(sys_k)
        return failed_keys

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
                if not isinstance(loaded, System):
                    raise TypeError(f"Expected System for {sys_k}")
                resolved_systems[sys_k] = loaded
                msg = f"Load system({sys_k}) from database."
                self.logger.info(self._reformat_message(msg))
            else:
                to_opt[sys_k] = sys_obj

        failed_keys = self._optimize_uncached_systems_batch(
            to_opt, resolved_systems
        )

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
