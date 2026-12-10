import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

os.environ["HYDRA_FULL_ERROR"] = "1"
import hydra
from hydra.core.config_store import ConfigStore
from omegaconf import MISSING, OmegaConf

from .atoms import AseReadAtomsConfig, AtomsConfig
from .atoms import OctahedronAtomsConfig as OctAtomsConfig
from .bonds import BondsConfig, RawBondsConfig
from .calculator import CalcConfig, EMTCalcConfig
from .calculator import NequipCalcConfig as NequipConfig

CONFIG_DIR = Path(__file__).parent


@dataclass
class SiteConfig:
    method: str = "distance"  # or hop
    env_threshold: float = 15  # the environment threshold
    max_moved_threshold: float = 8  # the maximum moved threshold


@dataclass
class GeometryConfig:
    """Run-level ITLEE geometric-tolerance settings."""

    tolerance: float = 0.0
    allow_reflection: bool = False
    use_hash_bucket: bool = False
    reconstruction_check: bool = True
    delta_halving: bool = True
    max_branches: int = 200_000


@dataclass
class ExplConfig:
    search_mode: str = "cluster"  # cluster, system
    maxtry: int = 1000
    maxconfidence: float = 10
    max_ncore_for_surface: int = 3  # 4, 5, 6
    optimization_for_system: bool = True
    surface_only_explore_single_core: bool = True
    allow_multiple_adsorption: bool = False
    allow_explore_bulk: bool = False
    # < 0 disables IP-SPS; > 0 enables batch-frozen Known-SP IP-SPS (degrees)
    thetacutoff: float = -1
    step_distance: float = 0.4  # the step distance for adsorption
    min_distance: float = 1.0  # the minimum distance for adsorption
    max_distance: float = 3.0  # the maximum distance for adsorption
    nfibonacci: int = 10  # the number of fibonacci points for adsorption
    # Stopping, deterministic seeding, pre-vib dedup, IP-SPS & persistence
    stopping_rule: str = "legacy"  # legacy, batch_plateau, fixed_budget
    batch_size: int = 16
    plateau_batches: int = 2
    rng_seed: int | None = 42
    seed_strategy: str = "gauss_seeded"  # gauss_seeded, local_bank
    downhill_kick_step: float = 0.15  # Angstrom along normalized TS mode
    skip_product_vib_on_known: bool = True
    skip_ts_vib_on_known_sp: bool = False  # aggressive pre-TS-vib dedup
    pre_ts_vib_angle_deg: float = 5.0  # max dR angle (deg) for pre-TS dedup
    pre_ts_vib_mode_cos: float = 0.95  # min |cos| with known SP eigenmode
    pre_vib_energy_tol: float = 0.05  # eV electronic energy tolerance
    local_bank_soft_modes: int = 8  # L0 Hessian soft modes cached per cluster
    local_bank_gauss_ratio: float = 0.25  # L3 Gaussian fallback fraction
    local_bank_disp_std: float = 0.10  # Angstrom scale for local_bank seeds
    ip_sps_interval: int = 10
    ip_sps_min_disp: float = 0.2  # Angstrom min ||dR|| before IP-SPS check
    ip_sps_min_neg_steps: int = 2
    ip_sps_audit_stride: int = 16
    ip_sps_auto_halve: bool = False
    persist_interval_seconds: float = 30.0
    persist_every_n_new: int = 10
    discard_late_results: bool = True
    record_trajectories: bool = False


@dataclass
class EventConfig:
    db_format: str = "folder"
    reuse_mode: str = "subgraph"  # subgraph, graph
    check_frequency: bool = True  # whether to check the frequency
    max_force: float = 0.05  # eV / Angstrom
    min_frequency: float = 10.0  # cm^-1
    min_frequency_for_ts: float = 20.0  # cm^-1
    simplified_threshold: float = 7.0  # the simplified threshold for event
    gas_sticking: dict[str, float] = field(default_factory=dict)  # MISSING
    temperature: float = 300
    # Cluster-consistent local vibration DOF pruning (default "all" = disabled)
    vib_mode: str = "all"  # all, dimer_mask, radius
    vib_radius: float = -1.0  # Angstrom around idx_core when vib_mode="radius"


@dataclass
class OptConfig:
    method: str = "lbfgs"
    fmax: float = 0.05
    steps: int = 200


@dataclass
class Config:
    atoms: AtomsConfig = MISSING
    bonds: BondsConfig = MISSING
    system: Any = MISSING

    calculator: CalcConfig = MISSING

    outputs: str = "."
    max_steps: int = 100000
    max_times: float = 1000.0  # seconds
    run_type: str = "otfkmc"  # otfkmc, rxngen
    gas_pressure_cache_box_length: float = 1e4  # in Angstrom
    initial_gas_pressure: dict[str, float] = field(default_factory=dict)
    # the initial gas pressure only effect for `OTFKMC`, and the key of
    # `initial_gas_pressure` must be the same as the key of `gas_sticking`
    # 2. if the key of `initial_gas_pressure` is not in `gas_sticking`, then the initial gas pressure is 0.0    # noqa: E501
    # 1. if the key of `gas_sticking` is not in `initial_gas_pressure`, then the gas sticking is 1.0            # noqa: E501

    parallel_workers: int = 0  # 0 means use all cores
    parallel_ncpus_for_tasks: int = (
        1  # the number of cpus for tasks, only effect for `parallel=ray` # noqa: E501
    )
    parallel_ngpus_for_tasks: float = 0.0  # fractional GPU per Ray worker
    ray_worker_mode: str = "actor_pool"  # actor_pool, stateless_tasks
    ray_match_chunk_size: int = 64  # reactions per batched match/apply task
    ray_reserve_driver_cpus: int = (
        -1
    )  # -1=auto (reserve 1 CPU when >=4 CPUs & auto-sized), 0=none, >0=exact
    pin_worker_threads: bool = True  # pin OMP/BLAS/PyTorch threads per worker
    parallel: str = "serial"  # serial, multiprocessing, ray
    loglevel: str = "info"  # Literal["debug", "info", "warning", "error"]
    logfile: str = "log.txt"
    restart: bool = True
    debug: bool = False

    site: SiteConfig = field(default_factory=SiteConfig)
    geometry: GeometryConfig = field(default_factory=GeometryConfig)
    exploration: ExplConfig = field(default_factory=ExplConfig)
    event: EventConfig = field(default_factory=EventConfig)
    optimizer: OptConfig = field(default_factory=OptConfig)


def validate_search_reuse_modes(config: Config) -> tuple[str, str]:
    """Validate and normalize ``search_mode`` and ``reuse_mode``.

    Returns:
        ``(search_mode, reuse_mode)`` in lowercase.
    """
    search_mode = str(
        getattr(config.exploration, "search_mode", "cluster")
    ).lower()
    reuse_mode = str(getattr(config.event, "reuse_mode", "subgraph")).lower()
    if search_mode not in ("cluster", "system"):
        raise ValueError(
            f"Invalid exploration.search_mode={search_mode!r}. "
            "Choose 'cluster' or 'system'."
        )
    if reuse_mode not in ("subgraph", "graph"):
        raise ValueError(
            f"Invalid event.reuse_mode={reuse_mode!r}. "
            "Choose 'subgraph' or 'graph'."
        )
    if search_mode == "cluster" and reuse_mode == "graph":
        raise ValueError(
            "Invalid mode combination: exploration.search_mode='cluster' "
            "cannot be combined with event.reuse_mode='graph'."
        )
    if (
        search_mode == "system"
        and reuse_mode == "subgraph"
        and float(config.event.simplified_threshold) <= 0.0
    ):
        raise ValueError(
            "exploration.search_mode='system' with event.reuse_mode='subgraph' "
            "requires event.simplified_threshold > 0 (or set "
            "event.reuse_mode='graph')."
        )
    return search_mode, reuse_mode


def effective_simplified_threshold(event_cfg: EventConfig) -> float:
    """Return effective simplification radius (0.0 for full-graph reuse)."""
    if str(getattr(event_cfg, "reuse_mode", "subgraph")).lower() == "graph":
        return 0.0
    return float(event_cfg.simplified_threshold)


cs = ConfigStore.instance()
cs.store(name="base_config", node=Config)
cs.store(group="atoms", name="atoms_aseread", node=AseReadAtomsConfig)
cs.store(group="atoms", name="atoms_octahedron", node=OctAtomsConfig)
cs.store(group="bonds", name="bonds_raw", node=RawBondsConfig)
cs.store(group="calculator", name="calc_emt", node=EMTCalcConfig)
cs.store(group="calculator", name="calc_nequip", node=NequipConfig)


@hydra.main(
    config_path=CONFIG_DIR.as_posix(),
    config_name="run",
    version_base=None,
)
def print_config(cfg: Config) -> None:
    print(OmegaConf.to_yaml(cfg))
    print("""
hydra:
  run:
    dir: ${outputs}
  verbose: ${debug}
""")
