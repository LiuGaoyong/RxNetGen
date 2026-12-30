import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

os.environ["HYDRA_FULL_ERROR"] = "1"
import hydra
from hydra.core.config_store import ConfigStore
from omegaconf import MISSING, OmegaConf

from ._cell_check import (
    estimate_first_neighbor_radius,  # noqa: F401
    periodic_cell_heights,  # noqa: F401
    recommended_simplified_threshold,  # noqa: F401
    validate_simplified_threshold_for_structures,  # noqa: F401
)
from .atoms import AseReadAtomsConfig, AtomsConfig
from .atoms import OctahedronAtomsConfig as OctAtomsConfig
from .bonds import BondsConfig, RawBondsConfig
from .calculator import ArrayFFCalcConfig, CalcConfig, EMTCalcConfig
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
    relax_coordination: bool = False
    use_hash_bucket: bool = False
    reconstruction_check: bool = True
    delta_halving: bool = True
    max_branches: int = 200_000
    steric_clash_check: bool = False
    steric_clash_scale: float = 0.6


@dataclass
class ExplConfig:
    search_mode: str = "cluster"  # cluster, system
    maxtry: int = 1000
    maxconfidence: float = 10
    max_ncore_for_surface: int = 3  # 4, 5, 6
    optimization_for_system: bool = True
    surface_only_explore_single_core: bool = True
    allow_explore_bulk: bool = False
    # < 0 disables IP-SPS; > 0 enables batch-frozen Known-SP IP-SPS (degrees)
    thetacutoff: float = -1
    step_distance: float = 0.4  # the step distance for adsorption
    min_distance: float = 1.0  # the minimum distance for adsorption
    max_distance: float = 3.0  # the maximum distance for adsorption
    nfibonacci: int = 10  # the number of fibonacci points for adsorption
    # Stopping, deterministic seeding, pre-vib dedup, IP-SPS & persistence
    # legacy, batch_plateau, fixed_budget, good_turing, rate_weighted
    stopping_rule: str = "legacy"
    good_turing_delta: float = 0.05  # unseen mass / flux upper bound target
    min_l0_l1_complete: bool = False  # floor: finish L0+L1 before stopping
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
    # Deterministic double-buffered epoch-lagged IP-SPS (batch b reads b-2)
    ip_sps_epoch_lag: bool = True
    max_speculation_window: int = 32
    # Local relaxation radius for large systems (<= 0 uses auto threshold)
    system_relax_radius: float = -1.0
    # Thermally accessible window (eOn-style, in units of kB*T; < 0 disables)
    taw_kbt: float = -1.0
    taw_buffer_kbt: float = 0.0
    taw_zpe_margin_ev: float = 0.25
    persist_interval_seconds: float = 30.0
    persist_every_n_new: int = 10
    discard_late_results: bool = True
    record_trajectories: bool = False


@dataclass
class EventConfig:
    db_format: str = "folder"
    reuse_mode: str = "subgraph"  # subgraph, graph
    check_frequency: bool = True  # whether to check the frequency
    # harmonic_tst, fixed, lazy_harmonic, vineyard
    prefactor_mode: str = "harmonic_tst"
    default_prefactor: float = 1e13  # 1/s when prefactor_mode == "fixed"
    tunneling_mode: str = "none"  # none, wigner, bell, eckart
    conformer_energy_tol: float = 0.05  # eV tolerance for multi-pathway #p1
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
class SaddleConfig:
    """Saddle-point search backend and algorithm parameters."""

    method: str = "ase_dimer"  # ase_dimer, lanczos, gpr_dimer, artn
    lanczos_max_iter: int = 15
    lanczos_tol: float = 1e-2
    lanczos_fd_step: float = 1e-2  # Angstrom
    lanczos_translator: str = "lbfgs"  # lbfgs, fire
    lanczos_max_step: float = 0.2  # Angstrom per translation step
    gpr_inner_steps: int = 60
    gpr_trust_radius: float = 0.25  # Angstrom max displacement per GP cycle
    gpr_sigma_tol: float = 0.05  # eV/Angstrom predicted force std guardrail
    gpr_max_train: int = 60  # max exact points before exact Lanczos fallback
    gpr_max_dof: int = 45  # fallback to Lanczos if 3*n_free > gpr_max_dof
    gpr_length_scale: float = 1.0  # Angstrom
    gpr_noise: float = 1e-5
    # ARTn (Jay 2020/2022, Poberznik 2024 pARTn) parameters
    artn_ninit: int = 3  # 0 enables r-ARTn refinement from guessed TS
    artn_push_step_size: float = 0.2  # Angstrom initial push step
    artn_eigen_step_size: float = 0.2  # Angstrom max eigenvector push step
    artn_eigval_thr: float = -0.05  # eV/Angstrom^2 inflection threshold
    artn_nsmooth: int = 3  # smooth mixing steps (Jay 2020 Eq. 1)
    artn_neigen: int = 1  # eigenvector pushes per perp-relax macro-step
    artn_nperp_limitation: list[int] = field(
        default_factory=lambda: [4, 8, 12, 16, -1]
    )
    artn_nnewchance: int = 0  # retries on lost negative curvature
    artn_etot_diff_limit: float = 0.0  # >0 aborts if dE exceeds limit (eV)
    # Negative-curvature threshold (eV / Angstrom^2) when check_frequency=False
    min_ts_curvature: float = 0.01


@dataclass
class RecyclingConfig:
    """On-demand local saddle recycling and post-apply guardrails."""

    mode: str = "off"  # off, rmsd_triggered, top_k, all
    rmsd_threshold: float = 0.15  # Angstrom trigger for rmsd_triggered
    top_k: int = 5  # dominant rate channels for top_k mode
    active_radius: float = 6.0  # Angstrom free region around reaction atoms
    # <= 0 or inf -> Method A (full system + FixAtoms outside active_radius)
    # > 0 finite  -> Method B (cut local super-cluster of this radius)
    cluster_cutoff_radius: float = -1.0
    max_steps: int = 50  # short saddle re-convergence budget
    recompute_vib: bool = False  # False uses thermodynamic-cycle correction
    verify_connectivity: bool = False  # +/- downhill connectivity check
    verify_product_graph: bool = False  # post-apply product topology check
    max_apply_retries: int = 3  # resample retries on clash or basin jump
    # Auto-enable local relaxation & Method B local super-cluster for N > thresh
    auto_local_recycle_natoms: int = 500
    cache_max_entries: int = 2048


@dataclass
class SuperbasinConfig:
    """Coarse-graining / fast-slow acceleration for OTF-KMC."""

    scheme: str = "none"  # none, askmc, reaction_scaling, mcamc
    askmc_nf: int = 10  # crossing threshold before barrier raising
    askmc_alpha: float = 0.5  # rate damping factor per raise (0 < alpha < 1)
    askmc_gamma: float = 10.0  # min k_fast / k_slow_max separation ratio
    askmc_barrier_cap_ev: float = 0.0  # <= 0 disables hard barrier cap
    askmc_reset_on_escape: bool = True
    qe_flux_tol: float = 0.1  # |n_fwd - n_rev| / (n_fwd + n_rev)
    # MCAMC grouping: transition_counting, energy_level, rate
    mcamc_grouping: str = "transition_counting"
    mcamc_transition_threshold: int = 5
    mcamc_rate_threshold: float = 1e6  # 1/s for grouping="rate"
    mcamc_energy_window_ev: float = 0.3  # eV for grouping="energy_level"
    mcamc_max_basin_size: int = 128
    mcamc_cond_limit: float = 1e12  # fallback to BKL if ill-conditioned
    require_certified_basin: bool = False  # block accel on uncertified basins
    persist_every_steps: int = 20


@dataclass
class OptConfig:
    method: str = "lbfgs"
    fmax: float = 0.05
    steps: int = 200


@dataclass
class AdsorptionSearchConfig:
    """Configuration for ``adsorption`` (>=0.4) candidate generation."""

    ladder: str = "L2"  # L1..L5 angular coverage ladder or custom angle deg
    use_rotamers: bool = True  # RDKit hybridization-aware RotamerEnsemble
    max_rotamers: int = 16
    filter_scale: float = 0.85  # GeometryFilter contact scale
    max_strain: float | None = None  # optional AdsorbateStrainFilter cutoff
    strain_model: str = "power_repulsion"  # power_repulsion, mie
    dedup_method: str = "local_bliss"  # local_bliss, bliss, bondlist, none
    exclude_adsorbate_atoms: bool = True
    max_per_core: int = 8
    reduce_method: str = "bliss"  # bliss, wl


@dataclass
class SubstrateConfig:
    """Fixed / rigid substrate policy for RxnGen and OTF-KMC."""

    # from_atoms, none, all, z_below, indices
    fix_mode: str = "from_atoms"
    fix_z_below: float | None = None
    fix_indices: list[int] = field(default_factory=list)
    n_clean_substrate: int | None = None
    use_rigid_substrate_key: bool = False
    allow_adsorbate_substrate_bond_changes: bool = True


@dataclass
class RxnGenConfig:
    """Multi-state frontier scheduling and pruning guardrails for ``rxngen``."""

    frontier_mode: str = "wave"  # wave, streaming
    max_adsorbate_molecules: int = -1  # <= 0 disables
    max_adsorbate_atoms: int = -1  # <= 0 disables
    max_systems: int = -1  # <= 0 disables
    max_energy_above_min_ev: float = -1.0  # <= 0 disables
    max_element_counts: dict[str, int] = field(default_factory=dict)


@dataclass
class UncertaintyConfig:
    """Committee-MLIP uncertainty quarantine for active-learning OOD safety."""

    enabled: bool = False
    force_std_max_ev_a: float = 0.35
    energy_std_max_ev: float = 0.15
    quarantine_path: str = "ood_active_learning.xyz"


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
    parallel: str = (
        "auto"  # auto, serial, multiprocessing, ray, dask, dask-mpi, mpi
    )
    parallel_address: str | None = None  # Dask scheduler address (tcp://...)
    parallel_scheduler_file: str | None = None  # Dask scheduler JSON file
    parallel_interface: str | None = None  # Network interface for Dask/MPI
    loglevel: str = "info"  # Literal["debug", "info", "warning", "error"]
    logfile: str = "log.txt"
    restart: bool = True
    debug: bool = False

    site: SiteConfig = field(default_factory=SiteConfig)
    geometry: GeometryConfig = field(default_factory=GeometryConfig)
    exploration: ExplConfig = field(default_factory=ExplConfig)
    event: EventConfig = field(default_factory=EventConfig)
    saddle: SaddleConfig = field(default_factory=SaddleConfig)
    recycling: RecyclingConfig = field(default_factory=RecyclingConfig)
    superbasin: SuperbasinConfig = field(default_factory=SuperbasinConfig)
    optimizer: OptConfig = field(default_factory=OptConfig)
    adsorption: AdsorptionSearchConfig = field(
        default_factory=AdsorptionSearchConfig
    )
    substrate: SubstrateConfig = field(default_factory=SubstrateConfig)
    rxngen: RxnGenConfig = field(default_factory=RxnGenConfig)
    uncertainty: UncertaintyConfig = field(default_factory=UncertaintyConfig)


def _validate_event_config(ev_cfg: Any) -> None:
    """Validate ``event`` configuration section."""
    pmode = str(getattr(ev_cfg, "prefactor_mode", "harmonic_tst")).lower()
    if pmode not in ("harmonic_tst", "fixed", "lazy_harmonic", "vineyard"):
        raise ValueError(
            f"Invalid event.prefactor_mode={pmode!r}. "
            "Choose 'harmonic_tst', 'fixed', 'lazy_harmonic', or 'vineyard'."
        )
    tmode = str(getattr(ev_cfg, "tunneling_mode", "none")).lower()
    if tmode not in ("none", "wigner", "bell", "eckart"):
        raise ValueError(
            f"Invalid event.tunneling_mode={tmode!r}. "
            "Choose 'none', 'wigner', 'bell', or 'eckart'."
        )
    if pmode == "vineyard" and not bool(
        getattr(ev_cfg, "check_frequency", True)
    ):
        raise ValueError(
            "event.prefactor_mode='vineyard' requires "
            "event.check_frequency=True."
        )
    for name, default in (
        ("default_prefactor", 1e13),
        ("temperature", 300.0),
        ("max_force", 0.05),
    ):
        if float(getattr(ev_cfg, name, default)) <= 0.0:
            raise ValueError(f"event.{name} must be positive.")
    for name, default in (
        ("min_frequency", 10.0),
        ("min_frequency_for_ts", 20.0),
        ("conformer_energy_tol", 0.05),
        ("simplified_threshold", 7.0),
    ):
        if float(getattr(ev_cfg, name, default)) < 0.0:
            raise ValueError(f"event.{name} must be >= 0.")
    vmode = str(getattr(ev_cfg, "vib_mode", "all")).lower()
    if vmode not in ("all", "dimer_mask", "radius"):
        raise ValueError(
            f"Invalid event.vib_mode={vmode!r}. "
            "Choose 'all', 'dimer_mask', or 'radius'."
        )
    if vmode == "radius" and float(getattr(ev_cfg, "vib_radius", -1.0)) <= 0.0:
        raise ValueError(
            "event.vib_mode='radius' requires event.vib_radius > 0."
        )
    stick_map = getattr(ev_cfg, "gas_sticking", None) or {}
    for g_k, s_val in stick_map.items():
        if s_val is not None and not (0.0 <= float(s_val) <= 1.0):
            raise ValueError(
                f"event.gas_sticking[{g_k!r}] must lie in [0, 1], "
                f"got {s_val!r}."
            )


def _validate_event_and_geometry_config(config: Config) -> None:
    """Validate ``event`` and ``geometry`` configuration sections."""
    ev_cfg = getattr(config, "event", None)
    if ev_cfg is not None:
        _validate_event_config(ev_cfg)

    geom_cfg = getattr(config, "geometry", None)
    if geom_cfg is not None:
        if float(getattr(geom_cfg, "tolerance", 0.0)) < 0.0:
            raise ValueError("geometry.tolerance must be >= 0.")
        if int(getattr(geom_cfg, "max_branches", 200_000)) < 1:
            raise ValueError("geometry.max_branches must be >= 1.")
        if float(getattr(geom_cfg, "steric_clash_scale", 0.6)) <= 0.0:
            raise ValueError("geometry.steric_clash_scale must be positive.")


def _validate_exploration_config(expl_cfg: Any) -> None:
    """Validate ``exploration`` configuration section."""
    if float(getattr(expl_cfg, "taw_buffer_kbt", 0.0)) < 0.0:
        raise ValueError("exploration.taw_buffer_kbt must be >= 0.")
    for name, default in (
        ("maxtry", 1000),
        ("batch_size", 16),
        ("max_speculation_window", 32),
        ("max_ncore_for_surface", 3),
        ("plateau_batches", 2),
    ):
        if int(getattr(expl_cfg, name, default)) < 1:
            raise ValueError(f"exploration.{name} must be >= 1.")
    srule = str(getattr(expl_cfg, "stopping_rule", "legacy")).lower()
    if srule not in (
        "legacy",
        "batch_plateau",
        "fixed_budget",
        "good_turing",
        "rate_weighted",
    ):
        raise ValueError(
            f"Invalid exploration.stopping_rule={srule!r}. Choose "
            "'legacy', 'batch_plateau', 'fixed_budget', 'good_turing', "
            "or 'rate_weighted'."
        )
    gt_delta = float(getattr(expl_cfg, "good_turing_delta", 0.05))
    if not (0.0 < gt_delta < 1.0):
        raise ValueError("exploration.good_turing_delta must lie in (0, 1).")
    if float(getattr(expl_cfg, "downhill_kick_step", 0.15)) <= 0.0:
        raise ValueError("exploration.downhill_kick_step must be > 0.")
    seed_strat = str(getattr(expl_cfg, "seed_strategy", "gauss_seeded")).lower()
    if seed_strat not in ("gauss_seeded", "local_bank"):
        raise ValueError(
            f"Invalid exploration.seed_strategy={seed_strat!r}. "
            "Choose 'gauss_seeded' or 'local_bank'."
        )
    g_ratio = float(getattr(expl_cfg, "local_bank_gauss_ratio", 0.25))
    if not (0.0 <= g_ratio <= 1.0):
        raise ValueError(
            "exploration.local_bank_gauss_ratio must lie in [0, 1]."
        )


def _validate_exploration_and_opt_config(config: Config) -> None:
    """Validate ``exploration``, ``optimizer``, and top-level run limits."""
    expl_cfg = getattr(config, "exploration", None)
    if expl_cfg is not None:
        _validate_exploration_config(expl_cfg)

    opt_cfg = getattr(config, "optimizer", None)
    if opt_cfg is not None:
        if float(getattr(opt_cfg, "fmax", 0.05)) <= 0.0:
            raise ValueError("optimizer.fmax must be positive.")
        if int(getattr(opt_cfg, "steps", 200)) < 0:
            raise ValueError("optimizer.steps must be >= 0.")

    if int(getattr(config, "max_steps", 100000)) < 0:
        raise ValueError("max_steps must be >= 0.")
    if float(getattr(config, "max_times", 1000.0)) < 0.0:
        raise ValueError("max_times must be >= 0.")
    if float(getattr(config, "gas_pressure_cache_box_length", 1e4)) <= 0.0:
        raise ValueError("gas_pressure_cache_box_length must be positive.")
    if int(getattr(config, "parallel_workers", 0)) < 0:
        raise ValueError("parallel_workers must be >= 0.")
    if int(getattr(config, "parallel_ncpus_for_tasks", 1)) < 1:
        raise ValueError("parallel_ncpus_for_tasks must be >= 1.")
    p_init = getattr(config, "initial_gas_pressure", None) or {}
    for g_k, p_val in p_init.items():
        if float(p_val) < 0.0:
            raise ValueError(
                f"initial_gas_pressure[{g_k!r}] must be >= 0, got {p_val!r}."
            )


def _validate_artn_config(saddle_cfg: Any) -> None:
    """Validate ARTn parameters inside ``SaddleConfig``."""
    if int(getattr(saddle_cfg, "artn_ninit", 3)) < 0:
        raise ValueError("saddle.artn_ninit must be >= 0.")
    if float(getattr(saddle_cfg, "artn_push_step_size", 0.2)) <= 0.0:
        raise ValueError("saddle.artn_push_step_size must be positive.")
    if float(getattr(saddle_cfg, "artn_eigen_step_size", 0.2)) <= 0.0:
        raise ValueError("saddle.artn_eigen_step_size must be positive.")
    if float(getattr(saddle_cfg, "artn_eigval_thr", -0.05)) >= 0.0:
        raise ValueError("saddle.artn_eigval_thr must be negative.")
    if int(getattr(saddle_cfg, "artn_nsmooth", 3)) < 0:
        raise ValueError("saddle.artn_nsmooth must be >= 0.")
    if int(getattr(saddle_cfg, "artn_neigen", 1)) < 1:
        raise ValueError("saddle.artn_neigen must be >= 1.")
    if int(getattr(saddle_cfg, "artn_nnewchance", 0)) < 0:
        raise ValueError("saddle.artn_nnewchance must be >= 0.")


def _validate_saddle_config(saddle_cfg: Any) -> None:
    """Validate ``saddle`` configuration section."""
    smethod = str(getattr(saddle_cfg, "method", "ase_dimer")).lower()
    if smethod not in ("ase_dimer", "lanczos", "gpr_dimer", "artn"):
        raise ValueError(
            f"Invalid saddle.method={smethod!r}. "
            "Choose 'ase_dimer', 'lanczos', 'gpr_dimer', or 'artn'."
        )
    trans = str(getattr(saddle_cfg, "lanczos_translator", "lbfgs")).lower()
    if trans not in ("lbfgs", "fire", "rfo"):
        raise ValueError(
            f"Invalid saddle.lanczos_translator={trans!r}. "
            "Choose 'lbfgs', 'fire', or 'rfo'."
        )
    if int(getattr(saddle_cfg, "lanczos_max_iter", 15)) < 1:
        raise ValueError("saddle.lanczos_max_iter must be >= 1.")
    for name, default in (
        ("lanczos_tol", 1e-2),
        ("lanczos_fd_step", 1e-2),
        ("lanczos_max_step", 0.2),
    ):
        if float(getattr(saddle_cfg, name, default)) <= 0.0:
            raise ValueError(f"saddle.{name} must be positive.")
    if float(getattr(saddle_cfg, "min_ts_curvature", 0.01)) < 0.0:
        raise ValueError("saddle.min_ts_curvature must be >= 0.")
    _validate_artn_config(saddle_cfg)


def _validate_recycling_config(rec_cfg: Any) -> None:
    """Validate ``recycling`` configuration section."""
    rmode = str(getattr(rec_cfg, "mode", "off")).lower()
    if rmode not in ("off", "rmsd_triggered", "top_k", "all"):
        raise ValueError(
            f"Invalid recycling.mode={rmode!r}. "
            "Choose 'off', 'rmsd_triggered', 'top_k', or 'all'."
        )
    if float(getattr(rec_cfg, "active_radius", 6.0)) <= 0.0:
        raise ValueError("recycling.active_radius must be positive.")
    if float(getattr(rec_cfg, "rmsd_threshold", 0.15)) < 0.0:
        raise ValueError("recycling.rmsd_threshold must be >= 0.")
    for name, default in (
        ("top_k", 5),
        ("max_steps", 50),
        ("cache_max_entries", 2048),
    ):
        if int(getattr(rec_cfg, name, default)) < 1:
            raise ValueError(f"recycling.{name} must be >= 1.")


def _validate_superbasin_config(sb_cfg: Any) -> None:
    """Validate ``superbasin`` configuration section."""
    scheme = str(getattr(sb_cfg, "scheme", "none")).lower()
    if scheme not in ("none", "askmc", "reaction_scaling", "mcamc"):
        raise ValueError(
            f"Invalid superbasin.scheme={scheme!r}. "
            "Choose 'none', 'askmc', 'reaction_scaling', or 'mcamc'."
        )
    if int(getattr(sb_cfg, "askmc_nf", 10)) < 1:
        raise ValueError("superbasin.askmc_nf must be >= 1.")
    alpha = float(getattr(sb_cfg, "askmc_alpha", 0.5))
    if not (0.0 < alpha < 1.0):
        raise ValueError("superbasin.askmc_alpha must be in (0, 1).")
    if float(getattr(sb_cfg, "askmc_gamma", 10.0)) < 1.0:
        raise ValueError("superbasin.askmc_gamma must be >= 1.0.")
    if float(getattr(sb_cfg, "qe_flux_tol", 0.1)) <= 0.0:
        raise ValueError("superbasin.qe_flux_tol must be positive.")
    if int(getattr(sb_cfg, "mcamc_transition_threshold", 5)) < 1:
        raise ValueError("superbasin.mcamc_transition_threshold must be >= 1.")
    if int(getattr(sb_cfg, "mcamc_max_basin_size", 128)) < 2:
        raise ValueError("superbasin.mcamc_max_basin_size must be >= 2.")
    if float(getattr(sb_cfg, "mcamc_cond_limit", 1e12)) < 1.0:
        raise ValueError("superbasin.mcamc_cond_limit must be >= 1.0.")
    grp = str(getattr(sb_cfg, "mcamc_grouping", "transition_counting")).lower()
    if grp not in ("transition_counting", "energy_level", "rate"):
        raise ValueError(
            f"Invalid superbasin.mcamc_grouping={grp!r}. "
            "Choose 'transition_counting', 'energy_level', or 'rate'."
        )


def _validate_saddle_recycling_superbasin_config(config: Config) -> None:
    """Validate ``saddle``, ``recycling``, and ``superbasin`` sections."""
    saddle_cfg = getattr(config, "saddle", None)
    if saddle_cfg is not None:
        _validate_saddle_config(saddle_cfg)
    rec_cfg = getattr(config, "recycling", None)
    if rec_cfg is not None:
        _validate_recycling_config(rec_cfg)
    sb_cfg = getattr(config, "superbasin", None)
    if sb_cfg is not None:
        _validate_superbasin_config(sb_cfg)


def _validate_modern_sections(config: Config) -> None:
    """Validate ``substrate``, ``rxngen``, ``adsorption``, ``uncertainty``."""
    sub_cfg = getattr(config, "substrate", None)
    if sub_cfg is not None:
        fmode = str(getattr(sub_cfg, "fix_mode", "from_atoms")).lower()
        if fmode not in ("from_atoms", "none", "all", "z_below", "indices"):
            raise ValueError(
                f"Invalid substrate.fix_mode={fmode!r}. "
                "Choose 'from_atoms', 'none', 'all', 'z_below', or 'indices'."
            )
        if fmode == "z_below" and getattr(sub_cfg, "fix_z_below", None) is None:
            raise ValueError(
                "substrate.fix_mode='z_below' requires substrate.fix_z_below."
            )

    rg_cfg = getattr(config, "rxngen", None)
    if rg_cfg is not None:
        fm = str(getattr(rg_cfg, "frontier_mode", "wave")).lower()
        if fm not in ("wave", "streaming"):
            raise ValueError(
                f"Invalid rxngen.frontier_mode={fm!r}. "
                "Choose 'wave' or 'streaming'."
            )

    ads_cfg = getattr(config, "adsorption", None)
    if ads_cfg is not None:
        dm = str(getattr(ads_cfg, "dedup_method", "local_bliss")).lower()
        if dm not in ("local_bliss", "bliss", "bondlist", "none"):
            raise ValueError(
                f"Invalid adsorption.dedup_method={dm!r}. "
                "Choose 'local_bliss', 'bliss', 'bondlist', or 'none'."
            )

    uq_cfg = getattr(config, "uncertainty", None)
    if uq_cfg is not None:
        if float(getattr(uq_cfg, "force_std_max_ev_a", 0.35)) <= 0.0:
            raise ValueError("uncertainty.force_std_max_ev_a must be positive.")
        if float(getattr(uq_cfg, "energy_std_max_ev", 0.15)) <= 0.0:
            raise ValueError("uncertainty.energy_std_max_ev must be positive.")


def validate_config_options(config: Config) -> None:
    """Validate saddle, prefactor, recycling, TAW, and superbasin options."""
    _validate_event_and_geometry_config(config)
    _validate_exploration_and_opt_config(config)
    _validate_saddle_recycling_superbasin_config(config)
    _validate_modern_sections(config)


def validate_search_reuse_modes(config: Config) -> tuple[str, str]:
    """Validate and normalize ``search_mode``, ``reuse_mode`` and options.

    Returns:
        ``(search_mode, reuse_mode)`` in lowercase.
    """
    validate_config_options(config)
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


def event_requires_vibration(event_cfg: EventConfig) -> bool:
    """Return True if R/TS/P vibrations are computed eagerly during search."""
    if not bool(getattr(event_cfg, "check_frequency", True)):
        return False
    pmode = str(getattr(event_cfg, "prefactor_mode", "harmonic_tst")).lower()
    return pmode in ("harmonic_tst", "vineyard")


def event_uses_lazy_vibration(event_cfg: EventConfig) -> bool:
    """Return True if vibrations are deferred until an event is kept."""
    if not bool(getattr(event_cfg, "check_frequency", True)):
        return False
    pmode = str(getattr(event_cfg, "prefactor_mode", "harmonic_tst")).lower()
    return pmode == "lazy_harmonic"


def effective_taw_ev(
    expl_cfg: ExplConfig,
    temperature: float,
) -> tuple[float | None, float]:
    """Return ``(taw_ev, buffer_ev)`` in eV, or ``(None, 0.0)`` if disabled."""
    taw_kbt = float(getattr(expl_cfg, "taw_kbt", -1.0))
    if taw_kbt <= 0.0:
        return None, 0.0
    from ase.units import kB

    kbt_ev = float(kB) * float(temperature)
    buf_kbt = max(0.0, float(getattr(expl_cfg, "taw_buffer_kbt", 0.0)))
    return taw_kbt * kbt_ev, buf_kbt * kbt_ev


cs = ConfigStore.instance()
cs.store(name="base_config", node=Config)
cs.store(group="atoms", name="atoms_aseread", node=AseReadAtomsConfig)
cs.store(group="atoms", name="atoms_octahedron", node=OctAtomsConfig)
cs.store(group="bonds", name="bonds_raw", node=RawBondsConfig)
cs.store(group="calculator", name="calc_emt", node=EMTCalcConfig)
cs.store(group="calculator", name="calc_arrayff", node=ArrayFFCalcConfig)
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
