"""Facade re-exporting calculation, saddle-search, and matching helpers.

Sub-modules:

* :mod:`._calc_cache`: per-process calculator cache and thread pinning.
* :mod:`._opt_vib`: geometry optimization, vibrations, and L0 soft modes.
* :mod:`._dimer_search`: dimer/saddle search with IP-SPS and pre-vib dedup.
* :mod:`._neb_adsorption`: bulk Voronoi NEB and gas adsorption helpers.
* :mod:`._matching`: subgraph/full-graph matching, ITLEE, and batch apply.
"""

from __future__ import annotations

from graphatoms.system import System

from rxnetgen.network import ReactionNetwork

from ._calc_cache import (
    _CALCULATOR_CACHE,
    _NEB_CALCULATOR_POOL,
    _calculator_cache_key,
    _extract_cached_energy_and_fmax,
    _maybe_pin_threads,
    get_calculator,
    get_neb_calculators,
    resolve_worker_config,
    set_worker_config,
)
from ._dimer_search import (
    DimerComputeDetail,
    _match_known_sp_for_pre_ts_vib,
    _matches_known_fingerprint,
    _orient_downhill_mode,
    _provisional_event_hash,
    helper_dimer,
    helper_dimer_detailed,
)
from ._matching import (
    _PATTERN_SIG_CACHE,
    SystemMatchSignature,
    _fast_int_counts,
    _geometry_settings,
    _get_pattern_signature,
    _match_graph_isomorphism,
    _match_pattern,
    _PatternMatchSignature,
    _reuse_mode_from_config,
    _tolerance_for_cluster,
    compute_apply,
    compute_apply_chunk,
    compute_bkl_nmatched_override,
    compute_match,
    compute_match_unique_chunk,
    helper_apply,
    helper_match,
    pattern_can_match_system,
    record_reconstruction,
    system_match_signature,
)
from ._neb_adsorption import (
    AdsorptionComputeDetail,
    helper_adsorption,
    helper_adsorption_detailed,
    helper_neb,
)
from ._opt_vib import (
    OptimizationComputeDetail,
    __helper_vibration,
    helper_optimization,
    helper_optimization_detailed,
)

__all__ = [
    "AdsorptionComputeDetail",
    "DimerComputeDetail",
    "OptimizationComputeDetail",
    "ReactionNetwork",
    "System",
    "SystemMatchSignature",
    "_CALCULATOR_CACHE",
    "_NEB_CALCULATOR_POOL",
    "_PATTERN_SIG_CACHE",
    "_PatternMatchSignature",
    "__helper_vibration",
    "_calculator_cache_key",
    "_extract_cached_energy_and_fmax",
    "_fast_int_counts",
    "_geometry_settings",
    "_get_pattern_signature",
    "_match_graph_isomorphism",
    "_match_known_sp_for_pre_ts_vib",
    "_match_pattern",
    "_matches_known_fingerprint",
    "_maybe_pin_threads",
    "_orient_downhill_mode",
    "_provisional_event_hash",
    "_reuse_mode_from_config",
    "_tolerance_for_cluster",
    "compute_apply",
    "compute_apply_chunk",
    "compute_bkl_nmatched_override",
    "compute_match",
    "compute_match_unique_chunk",
    "get_calculator",
    "get_neb_calculators",
    "helper_adsorption",
    "helper_adsorption_detailed",
    "helper_apply",
    "helper_dimer",
    "helper_dimer_detailed",
    "helper_match",
    "helper_neb",
    "helper_optimization",
    "helper_optimization_detailed",
    "pattern_can_match_system",
    "record_reconstruction",
    "resolve_worker_config",
    "set_worker_config",
    "system_match_signature",
]
