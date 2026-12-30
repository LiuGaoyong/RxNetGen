"""Pattern/system matching, ITLEE tolerance checks, and batch application."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping, Sequence
import dataclasses as dc
from typing import Any, Literal

import numpy as np
from ase import Atoms
from graphatoms.system import SysGraph, System

from rxnetgen.config import Config
from rxnetgen.network import ReactionNetwork
from rxnetgen.reaction import (
    ApplyPayload,
    EventBase,
    graph_isomorphism_match,
)
from rxnetgen.reaction._graph_ops import (
    _orthogonal_rmsd_batch,
    _pattern_spanning_edges,
    _unwrap_coords_along_tree,
    _unwrap_coords_batch_along_tree,
    count_distinct_reaction_pathways_from_gens,
    reaction_automorphism_generators,
)

from ._calc_cache import resolve_worker_config

_BKL_AUT_CACHE_MAX = 4096

__all__ = [
    "SystemMatchSignature",
    "_PATTERN_SIG_CACHE",
    "_PatternMatchSignature",
    "_fast_int_counts",
    "_geometry_settings",
    "_get_network_aut_gens",
    "_get_pattern_signature",
    "_match_graph_isomorphism",
    "_match_pattern",
    "_reuse_mode_from_config",
    "_supports_itlee_equiv",
    "_tolerance_for_cluster",
    "compute_apply",
    "compute_apply_chunk",
    "compute_bkl_nmatched_override",
    "compute_match",
    "compute_match_unique_chunk",
    "helper_apply",
    "helper_match",
    "pattern_can_match_system",
    "record_reconstruction",
    "system_match_signature",
]


def _geometry_settings(config: Config) -> tuple[float, bool, int]:
    geometry = config.geometry
    return (
        float(geometry.tolerance),
        bool(geometry.allow_reflection),
        int(geometry.max_branches),
    )


def _tolerance_for_cluster(
    config: Config,
    network: ReactionNetwork,
    cluster_key: str,
) -> float:
    tolerance, _, _ = _geometry_settings(config)
    if tolerance <= 0:
        return 0.0
    return min(
        tolerance,
        network.equivalence.get_delta(cluster_key, default=tolerance),
    )


def record_reconstruction(
    config: Config,
    network: ReactionNetwork,
    for_cluster: str,
    rmsd: float,
    n_atoms: int,
    *,
    persist: bool = True,
    max_false_reuse_rate: float = 0.25,
    min_window_samples: int = 4,
) -> tuple[bool, float, float]:
    """Record L3a reconstruction check via per-atom RMSD & windowing.

    Compares the per-atom Kabsch RMSD directly against ``delta`` (preventing
    ``1/sqrt(N)`` shrinkage for larger local clusters) and gates
    ``delta_halving`` on the sliding-window false-reuse rate so isolated noisy
    reconstructions do not collapse ``delta`` monotonically.
    """
    del n_atoms
    geometry = config.geometry
    if not bool(geometry.reconstruction_check):
        return True, 0.0, float("inf")
    tolerance = float(geometry.tolerance)
    if tolerance <= 0:
        return True, 0.0, float("inf")
    delta = min(
        tolerance,
        network.equivalence.get_delta(for_cluster, default=tolerance),
    )
    limit = float(delta)
    if float(rmsd) > limit:
        network.equivalence.record_failure(for_cluster, default=tolerance)
        if bool(geometry.delta_halving):
            win_rate = network.equivalence.recent_false_reuse_rate(
                for_cluster, min_samples=min_window_samples
            )
            if win_rate is not None and win_rate > float(max_false_reuse_rate):
                network.equivalence.halve(for_cluster, default=tolerance)
        if persist:
            network.persistence_equivalence()
        return False, delta, limit
    network.equivalence.record_attempt(for_cluster, default=tolerance)
    if persist:
        network.persistence_equivalence()
    return True, delta, limit


@dc.dataclass(frozen=True)
class SystemMatchSignature:
    """Fast zero-false-negative pre-filter signature for a ``System``."""

    natoms: int
    elem_counts: dict[int, int]
    color_counts: dict[int, int] | None
    nbonds: int
    graph_hash: str | None = None
    is_periodic: bool = False
    allow_periodic_itlee: bool = False


@dc.dataclass(frozen=True)
class _PatternMatchSignature:
    """Cached composition & node-color signature for a reaction pattern."""

    natoms: int
    nbonds: int
    elem_counts: tuple[tuple[int, int], ...]
    color_counts: tuple[tuple[int, int], ...] | None
    graph_hash: str | None
    is_periodic: bool = False
    allow_periodic_itlee: bool = False


_PatternSigKey = tuple[str, int, int, bool, bool]
_PATTERN_SIG_CACHE: OrderedDict[_PatternSigKey, _PatternMatchSignature] = (
    OrderedDict()
)
_PATTERN_SIG_CACHE_MAX = 16384


def _fast_int_counts(arr: np.ndarray) -> dict[int, int]:
    uniq, cnts = np.unique(np.asarray(arr, dtype=np.int64), return_counts=True)
    return dict(zip(uniq.tolist(), cnts.tolist(), strict=True))


def _supports_itlee_equiv(system: SysGraph, pattern: SysGraph) -> bool:
    """Return True iff ``pattern.get_itlee_equiv(system, ...)`` is valid.

    Enforces ``GraphAtoms``'s geometric contract explicitly: finite point
    clouds (``not is_periodic``) are supported, whereas periodic graphs
    require both objects to opt in via ``_allow_periodic_itlee = True``.
    """
    sys_per = bool(getattr(system, "is_periodic", False))
    pat_per = bool(getattr(pattern, "is_periodic", False))
    if not sys_per and not pat_per:
        return True
    return bool(getattr(system, "_allow_periodic_itlee", False)) and bool(
        getattr(pattern, "_allow_periodic_itlee", False)
    )


def _get_pattern_signature(pattern: SysGraph) -> _PatternMatchSignature | None:
    pat_numbers = getattr(pattern, "numbers", None)
    if pat_numbers is None:
        return None
    natoms = int(len(pat_numbers))
    pat_pair = getattr(pattern, "pair", None)
    nbonds = int(len(pat_pair)) if pat_pair is not None else 0
    pat_hash = getattr(pattern, "hash", None)
    hash_str = str(pat_hash) if pat_hash is not None else None
    is_periodic = bool(getattr(pattern, "is_periodic", False))
    allow_periodic_itlee = bool(
        getattr(pattern, "_allow_periodic_itlee", False)
    )
    cache_key = (
        (hash_str, natoms, nbonds, is_periodic, allow_periodic_itlee)
        if hash_str is not None
        else None
    )
    if cache_key is not None:
        cached = _PATTERN_SIG_CACHE.get(cache_key)
        if cached is not None:
            return cached

    u_z, c_z = np.unique(
        np.asarray(pat_numbers, dtype=np.int64), return_counts=True
    )
    elem_tup = tuple(zip(u_z.tolist(), c_z.tolist(), strict=True))

    pat_colors = getattr(pattern, "node_colors", None)
    col_tup: tuple[tuple[int, int], ...] | None = None
    if pat_colors is not None:
        u_c, c_c = np.unique(
            np.asarray(pat_colors, dtype=np.int64), return_counts=True
        )
        col_tup = tuple(zip(u_c.tolist(), c_c.tolist(), strict=True))

    sig = _PatternMatchSignature(
        natoms=natoms,
        nbonds=nbonds,
        elem_counts=elem_tup,
        color_counts=col_tup,
        graph_hash=hash_str,
        is_periodic=is_periodic,
        allow_periodic_itlee=allow_periodic_itlee,
    )
    if cache_key is not None:
        _PATTERN_SIG_CACHE[cache_key] = sig
        while len(_PATTERN_SIG_CACHE) > _PATTERN_SIG_CACHE_MAX:
            _PATTERN_SIG_CACHE.popitem(last=False)
    return sig


def system_match_signature(system: System) -> SystemMatchSignature | None:
    """Compute element/color multiset, bond count & hash for ``system`` once."""
    numbers = getattr(system, "numbers", None)
    if numbers is None:
        return None
    elem_counts = _fast_int_counts(numbers)
    raw_colors = getattr(system, "node_colors", None)
    color_counts = (
        _fast_int_counts(raw_colors) if raw_colors is not None else None
    )
    pair = getattr(system, "pair", None)
    nbonds = len(pair) if pair is not None else 0
    graph_hash = getattr(system, "hash", None)
    return SystemMatchSignature(
        natoms=int(len(numbers)),
        elem_counts=elem_counts,
        color_counts=color_counts,
        nbonds=int(nbonds),
        graph_hash=str(graph_hash) if graph_hash is not None else None,
        is_periodic=bool(getattr(system, "is_periodic", False)),
        allow_periodic_itlee=bool(
            getattr(system, "_allow_periodic_itlee", False)
        ),
    )


def _pattern_can_match_full_graph(
    sys_sig: SystemMatchSignature,
    pat_sig: _PatternMatchSignature,
    tolerance: float,
) -> bool:
    """Pre-filter for ``reuse_mode='graph'`` full-graph isomorphism."""
    if pat_sig.natoms != sys_sig.natoms:
        return False
    if len(pat_sig.elem_counts) != len(sys_sig.elem_counts):
        return False
    for z, cnt in pat_sig.elem_counts:
        if sys_sig.elem_counts.get(z, 0) != cnt:
            return False
    supports_itlee = (not sys_sig.is_periodic and not pat_sig.is_periodic) or (
        sys_sig.allow_periodic_itlee and pat_sig.allow_periodic_itlee
    )
    if float(tolerance) > 0.0 and supports_itlee:
        return True
    if pat_sig.nbonds != sys_sig.nbonds:
        return False
    if (
        sys_sig.graph_hash is not None
        and pat_sig.graph_hash is not None
        and pat_sig.graph_hash != sys_sig.graph_hash
    ):
        return False
    if pat_sig.color_counts is None or sys_sig.color_counts is None:
        return True
    if len(pat_sig.color_counts) != len(sys_sig.color_counts):
        return False
    return all(
        sys_sig.color_counts.get(col, 0) == cnt
        for col, cnt in pat_sig.color_counts
    )


def _pattern_can_match_subgraph(
    sys_sig: SystemMatchSignature,
    pat_sig: _PatternMatchSignature,
    tolerance: float,
) -> bool:
    """Pre-filter for ``reuse_mode='subgraph'`` subgraph matching."""
    if pat_sig.natoms > sys_sig.natoms:
        return False
    for z, cnt in pat_sig.elem_counts:
        if sys_sig.elem_counts.get(z, 0) < cnt:
            return False
    if float(tolerance) > 0.0:
        return True
    if pat_sig.nbonds > sys_sig.nbonds:
        return False
    if (
        pat_sig.natoms == sys_sig.natoms
        and pat_sig.color_counts is not None
        and sys_sig.color_counts is not None
    ):
        return all(
            sys_sig.color_counts.get(col, 0) >= cnt
            for col, cnt in pat_sig.color_counts
        )
    return True


def pattern_can_match_system(
    sys_sig: SystemMatchSignature | None,
    pattern: SysGraph,
    tolerance: float = 0.0,
    reuse_mode: str = "subgraph",
) -> bool:
    """Zero-false-negative pre-filter before subgraph or full-graph matching."""
    if sys_sig is None:
        return True
    pat_sig = _get_pattern_signature(pattern)
    if pat_sig is None:
        return True
    if str(reuse_mode).lower() == "graph":
        return _pattern_can_match_full_graph(sys_sig, pat_sig, tolerance)
    return _pattern_can_match_subgraph(sys_sig, pat_sig, tolerance)


def _match_graph_isomorphism(
    config: Config,
    system: System,
    pattern: SysGraph,
    *,
    tolerance: float = 0.0,
) -> np.ndarray | None:
    """Match ``pattern`` against ``system`` via full-graph isomorphism."""
    if len(system) != len(pattern):
        return None
    _, allow_reflection, max_branches = _geometry_settings(config)
    if float(tolerance) <= 0.0:
        return graph_isomorphism_match(system, pattern)

    exact = graph_isomorphism_match(system, pattern)
    if exact is not None:
        tree = _pattern_spanning_edges(pattern)
        pos_pat = (
            _unwrap_coords_along_tree(
                pattern.positions, tree, pattern.ase_cell, pattern.ase_pbc
            )
            if pattern.is_periodic
            else np.asarray(pattern.positions, dtype=float)
        )
        pos_sys = np.asarray(system.positions, dtype=float)
        pos_batch = pos_sys[exact]
        if system.is_periodic:
            pos_batch = _unwrap_coords_batch_along_tree(
                pos_batch, tree, system.ase_cell, system.ase_pbc
            )
        _, rmsds = _orthogonal_rmsd_batch(
            pos_pat, pos_batch, allow_reflection=allow_reflection
        )
        keep = rmsds <= float(tolerance) + 1e-12
        if bool(np.any(keep)):
            return np.asarray(exact[keep], dtype=np.int32)

    if not _supports_itlee_equiv(system, pattern):
        return None
    itlee_res = pattern.get_itlee_equiv(
        system,
        tolerance=float(tolerance),
        allow_reflection=allow_reflection,
        max_branches=max_branches,
    )
    if itlee_res is None:
        return None
    perm = np.asarray(itlee_res.permutation, dtype=np.int32)
    return perm.reshape(1, -1)


def _reuse_mode_from_config(config: Any) -> str:
    """Safely extract ``event.reuse_mode`` (defaults to ``'subgraph'``)."""
    event_cfg = getattr(config, "event", None)
    return str(getattr(event_cfg, "reuse_mode", "subgraph")).lower()


def _select_subgraph_algorithm(
    system: System,
    pattern: SysGraph,
    must_intersect: np.ndarray | None,
) -> Literal["lad", "vf2"]:
    """Delegate algorithm choice to ``graphatoms.system.subiso``."""
    from graphatoms.system.subiso import select_subgraph_algorithm

    if must_intersect is not None:
        return "lad"
    try:
        if len(system) < 512:
            return "lad"
    except TypeError:
        return "lad"
    pat_colors = getattr(pattern, "node_colors", None)
    sys_colors = getattr(system, "node_colors", None)
    if pat_colors is None or sys_colors is None:
        return "lad"
    return select_subgraph_algorithm(
        sys_colors,
        pat_colors,
        high_multiplicity_threshold=256,
        has_anchor_constraint=False,
    )


def _match_pattern(
    config: Config,
    system: System,
    pattern: SysGraph,
    *,
    tolerance: float = 0.0,
    must_intersect: np.ndarray | None = None,
) -> np.ndarray | None:
    """Dispatch pattern matching according to ``config.event.reuse_mode``."""
    reuse_mode = _reuse_mode_from_config(config)
    check_induced = getattr(pattern, "check_induced_graph", None)
    if reuse_mode == "graph" or (
        callable(check_induced) and not check_induced()
    ):
        res = _match_graph_isomorphism(
            config, system, pattern, tolerance=tolerance
        )
        if res is not None and must_intersect is not None:
            m_arr = np.asarray(must_intersect, dtype=np.intp).ravel()
            if m_arr.size == 0:
                return None
            m_mask = np.zeros(len(system), dtype=bool)
            m_mask[m_arr] = True
            rows_2d = res.reshape(1, -1) if res.ndim == 1 else res
            keep = np.any(m_mask[rows_2d], axis=1)
            return rows_2d[keep] if np.any(keep) else None
        return res

    algo = _select_subgraph_algorithm(system, pattern, must_intersect)
    _, allow_reflection, max_branches = _geometry_settings(config)
    relax_cn = bool(getattr(config.geometry, "relax_coordination", False))
    if float(tolerance) > 0.0:
        result = system.get_match_mode(  # type: ignore[call-overload]
            pattern=pattern,
            algorithm=algo,
            return_match_target=False,
            only_number_color=False,
            only_count=False,
            use_itlee=True,
            tolerance=float(tolerance),
            other_tolerance=float(tolerance),
            relax_coordination=relax_cn,
            allow_reflection=allow_reflection,
            max_branches=max_branches,
            must_intersect=must_intersect,
        )
    else:
        result = system.get_match_mode(  # type: ignore[call-overload]
            pattern=pattern,
            algorithm=algo,
            return_match_target=False,
            only_number_color=False,
            only_count=False,
            must_intersect=must_intersect,
        )
    if isinstance(result, int):
        raise TypeError("Expected match-mode array or None, got integer count.")
    if result is None or isinstance(result, np.ndarray):
        return result
    return np.asarray(result, dtype=np.int32)


def _get_network_aut_gens(
    network: ReactionNetwork,
    rxn_key: str,
    is_forward: bool,
) -> tuple[int, tuple[np.ndarray, ...]]:
    """Return cached ``(n_r, aut_gens)`` without re-reading ``db_ts``."""
    cache: (
        OrderedDict[tuple[str, bool], tuple[int, tuple[np.ndarray, ...]]] | None
    ) = getattr(network, "_bkl_aut_gens_cache", None)
    if cache is None:
        cache = OrderedDict()
        network._bkl_aut_gens_cache = cache  # type: ignore[attr-defined]
    key = (str(rxn_key), bool(is_forward))
    cached = cache.get(key)
    if cached is not None:
        cache.move_to_end(key)
        return cached
    info, payload = network.read_event_for_apply(rxn_key)
    eff = payload if is_forward else payload.reversed
    t_graph: SysGraph | None = None
    if info.key_t is not None and network.contain_sysgraph(info.key_t, "ts"):
        t_graph = network.read_sysgraph(info.key_t, "ts", True)
    gens = tuple(
        reaction_automorphism_generators(eff.R, eff.P, t=t_graph, g=eff.G)
    )
    entry = (len(eff.R), gens)
    cache[key] = entry
    while len(cache) > _BKL_AUT_CACHE_MAX:
        cache.popitem(last=False)
    return entry


def compute_bkl_nmatched_override(
    network: ReactionNetwork,
    matching_dct: Mapping[tuple[str, bool], np.ndarray],
    reuse_mode: str = "subgraph",
) -> dict[tuple[str, bool], int]:
    """Compute exact distinct reaction-pathway counts via ``Aut(R -> T -> P)``.

    Uses right-coset partitioning of ``Aut_R(R -> T -> P)`` for both
    ``"subgraph"`` and ``"graph"`` reuse modes so pathway degeneracies (such as
    fcc(111) top <-> bridge 6x vs 2x) obey exact microscopic reversibility.
    Caches per-event ``Aut_R`` generators on ``network`` so repeated KMC steps
    never re-read ``db_ts``.
    """
    del reuse_mode
    out: dict[tuple[str, bool], int] = {}
    for (rxn_key, is_forward), mm in matching_dct.items():
        if isinstance(mm, int | np.integer):
            out[(rxn_key, is_forward)] = int(mm)
            continue
        n_r, gens = _get_network_aut_gens(network, rxn_key, is_forward)
        out[(rxn_key, is_forward)] = count_distinct_reaction_pathways_from_gens(
            mm, n_r=n_r, gens=gens
        )
    return out


def compute_match(
    config: Config,
    system: System,
    rxn_is_forward: bool,
    rxn_key: str,
    pattern: SysGraph,
    tolerance: float = 0.0,
    sys_sig: SystemMatchSignature | None = None,
) -> tuple[str, bool, np.ndarray | None]:
    """Match a system against a pre-read reaction pattern."""
    reuse_mode = _reuse_mode_from_config(config)
    sig = sys_sig if sys_sig is not None else system_match_signature(system)
    if not pattern_can_match_system(
        sig, pattern, tolerance=tolerance, reuse_mode=reuse_mode
    ):
        return rxn_key, rxn_is_forward, None
    result = _match_pattern(config, system, pattern, tolerance=tolerance)
    return rxn_key, rxn_is_forward, result


def compute_match_unique_chunk(
    config: Config | None,
    system: System | Any,
    unique_specs: Sequence[tuple[str, float]],
    pattern_store: Mapping[str, SysGraph],
) -> list[tuple[str, float, np.ndarray | None]]:
    """Match deduplicated ``(pat_key, tolerance)`` pairs against ``system``."""
    from rxnetgen.parallel._shm import resolve_shared_system

    sys_resolved = resolve_shared_system(system)
    cfg = resolve_worker_config(config)
    sys_sig = system_match_signature(sys_resolved)
    out: list[tuple[str, float, np.ndarray | None]] = []
    for pat_key, tol in unique_specs:
        pattern = pattern_store[pat_key]
        _, _, res = compute_match(
            config=cfg,
            system=sys_resolved,
            rxn_is_forward=True,
            rxn_key=pat_key,
            pattern=pattern,
            tolerance=tol,
            sys_sig=sys_sig,
        )
        out.append((pat_key, tol, res))
    return out


def _apply_event_with_select_mode(
    rxn: Any,
    system: System | Atoms,
    matched_indxs: np.ndarray | None,
    select_mode: Literal["min_rmsd", "random", "first"],
) -> tuple[Atoms, float]:
    """Invoke ``rxn.apply`` passing ``select_mode`` only when non-default."""
    if not hasattr(rxn, "apply"):
        raise TypeError(f"Unsupported rxn type: {type(rxn)}")
    if matched_indxs is None:
        if select_mode == "min_rmsd":
            return rxn.apply(system)
        return rxn.apply(system, select_mode=select_mode)
    if select_mode == "min_rmsd":
        return rxn.apply(system, matched_indxs=matched_indxs)
    return rxn.apply(
        system,
        matched_indxs=matched_indxs,
        select_mode=select_mode,
    )


def _no_match_outcome(
    rxn_key: str,
    forward: bool,
    tolerance: float,
    raise_when_fail: bool,
) -> tuple[str, bool, str, float]:
    msg = "no tolerant graph match" if tolerance > 0 else "no graph match"
    if tolerance <= 0 and raise_when_fail:
        raise ValueError(msg)
    return rxn_key, forward, msg, np.inf


def compute_apply(
    config: Config,
    system: System | Atoms,
    rxn_key: str,
    forward: bool,
    match_mode: np.ndarray | None,
    rxn: EventBase | ApplyPayload,
    raise_when_fail: bool = True,
    tolerance: float = 0.0,
    sys_sig: SystemMatchSignature | None = None,
    select_mode: Literal["min_rmsd", "random", "first"] = "min_rmsd",
) -> tuple[str, bool, Atoms | str, float]:
    """Apply a pre-read reaction (or TS-free ``ApplyPayload``) to a system."""
    from rxnetgen.runner.common import _helper

    eff_rxn = rxn if forward else rxn.reversed
    reuse_mode = _reuse_mode_from_config(config)
    try:
        if match_mode is None:
            if not isinstance(system, _helper.System):
                atoms, rmsd = _apply_event_with_select_mode(
                    eff_rxn, system, None, select_mode
                )
                return rxn_key, forward, atoms, rmsd
            sig = (
                sys_sig
                if sys_sig is not None
                else system_match_signature(system)
            )
            if not pattern_can_match_system(
                sig, eff_rxn.R, tolerance=tolerance, reuse_mode=reuse_mode
            ):
                return _no_match_outcome(
                    rxn_key, forward, tolerance, raise_when_fail
                )
            if tolerance <= 0 and reuse_mode != "graph":
                atoms, rmsd = _apply_event_with_select_mode(
                    eff_rxn, system, None, select_mode
                )
                return rxn_key, forward, atoms, rmsd
            match_mode = _match_pattern(
                config, system, eff_rxn.R, tolerance=tolerance
            )
            if match_mode is None:
                return _no_match_outcome(
                    rxn_key, forward, tolerance, raise_when_fail
                )
        atoms, rmsd = _apply_event_with_select_mode(
            eff_rxn, system, match_mode, select_mode
        )
        return rxn_key, forward, atoms, rmsd
    except Exception as exc:
        if raise_when_fail:
            raise
        return rxn_key, forward, str(exc), np.inf


def _prefill_catalog_match_cache(
    sys_resolved: System,
    chunk_specs: Sequence[tuple[str, bool, np.ndarray | None]],
    event_store: Mapping[str, EventBase | ApplyPayload],
    tolerance_store: Mapping[str, float],
    sys_sig: SystemMatchSignature | None,
    local_match_cache: dict[tuple[str, float], np.ndarray | None],
) -> None:
    """Batch-match exact (tol == 0) subgraph patterns via CatalogMatcher."""
    exact_pats: dict[str, SysGraph] = {}
    for rxn_key, forward, match_mode in chunk_specs:
        if (
            match_mode is not None
            or float(tolerance_store.get(rxn_key, 0.0)) > 0.0
        ):
            continue
        ev = event_store[rxn_key]
        pat = ev.R if forward else ev.P
        check_ind = getattr(pat, "check_induced_graph", None)
        if callable(check_ind) and not check_ind():
            continue
        pk = pat.get_key_for_metadata(use_positions_uuid=True)
        if pk in exact_pats or (pk, 0.0) in local_match_cache:
            continue
        if sys_sig is not None and not pattern_can_match_system(
            sys_sig, pat, tolerance=0.0, reuse_mode="subgraph"
        ):
            local_match_cache[(pk, 0.0)] = None
        else:
            exact_pats[pk] = pat
    if len(exact_pats) < 4:
        return
    import graphatoms.system as _ga_sys

    catalog_cls: Any = getattr(_ga_sys, "CatalogMatcher", None)
    if catalog_cls is None:
        return
    matcher = catalog_cls()
    for pk, pat in exact_pats.items():
        matcher.add(pk, pat)
    cat_out = matcher.match_target(sys_resolved, only_number_color=False)
    for pk in exact_pats:
        mm_cat = cat_out.get(pk)
        local_match_cache[(pk, 0.0)] = (
            None if mm_cat is None else np.asarray(mm_cat, dtype=np.int32)
        )


def _parse_applied_system(
    cfg: Config,
    sys_resolved: Any,
    apply_res: Atoms,
    *,
    is_sys: bool,
    ev: EventBase | ApplyPayload,
    forward: bool,
    eff_match: np.ndarray | None,
) -> System:
    """Convert applied ``Atoms`` to ``System``, incrementally when possible."""
    if is_sys:
        from ._incremental import advance_system_incrementally

        eff_ev = ev if forward else ev.reversed
        sel_row: np.ndarray | None = None
        if eff_match is not None:
            mm_arr = np.asarray(eff_match)
            if mm_arr.ndim == 1:
                sel_row = mm_arr
            elif mm_arr.ndim == 2 and len(mm_arr) == 1:
                sel_row = mm_arr[0]
        return advance_system_incrementally(
            cfg,
            sys_resolved,
            apply_res,
            payload=eff_ev,
            selected_row=sel_row,
        ).next_system
    from rxnetgen.runner.common import _helper

    from ._substrate import (
        apply_substrate_policy_to_graph,
        strip_all_fixed_for_graphatoms,
    )

    return apply_substrate_policy_to_graph(
        cfg,
        _helper.System.from_ase(
            strip_all_fixed_for_graphatoms(apply_res),
            parse_bonds=cfg.bonds,  # type: ignore[arg-type]
            parse_atoms_is_outer_or_not=True,
        ),
    )  # type: ignore[return-value]


def compute_apply_chunk(
    config: Config | None,
    system: System | Atoms | Any,
    chunk_specs: Sequence[tuple[str, bool, np.ndarray | None]],
    event_store: Mapping[str, EventBase | ApplyPayload],
    tolerance_store: Mapping[str, float],
    *,
    raise_when_fail: bool = False,
    parse_new_system: bool = False,
) -> list[tuple[str, bool, Atoms | System | str, float]]:
    """Apply a chunk of reactions to ``system`` with CatalogMatcher & reuse."""
    from rxnetgen.parallel._shm import resolve_shared_system
    from rxnetgen.runner.common import _helper

    sys_resolved = resolve_shared_system(system)
    cfg = resolve_worker_config(config)
    reuse_mode = _reuse_mode_from_config(cfg)
    is_sys = isinstance(sys_resolved, _helper.System)
    sys_sig = system_match_signature(sys_resolved) if is_sys else None
    local_match_cache: dict[tuple[str, float], np.ndarray | None] = {}

    if is_sys and reuse_mode == "subgraph":
        _prefill_catalog_match_cache(
            sys_resolved,
            chunk_specs,
            event_store,
            tolerance_store,
            sys_sig,
            local_match_cache,
        )

    results: list[tuple[str, bool, Atoms | System | str, float]] = []

    for rxn_key, forward, match_mode in chunk_specs:
        ev = event_store[rxn_key]
        tol = float(tolerance_store.get(rxn_key, 0.0))
        eff_match = match_mode
        if eff_match is None and is_sys:
            pat = ev.R if forward else ev.P
            cache_k = (pat.get_key_for_metadata(use_positions_uuid=True), tol)
            if cache_k not in local_match_cache:
                if sys_sig is not None and not pattern_can_match_system(
                    sys_sig, pat, tolerance=tol, reuse_mode=reuse_mode
                ):
                    local_match_cache[cache_k] = None
                else:
                    local_match_cache[cache_k] = _match_pattern(
                        cfg, sys_resolved, pat, tolerance=tol
                    )
            eff_match = local_match_cache[cache_k]
            if eff_match is None:
                msg = "no tolerant graph match" if tol > 0 else "no graph match"
                if raise_when_fail:
                    raise ValueError(msg)
                results.append((rxn_key, forward, msg, np.inf))
                continue

        rk, fwd, apply_res, rmsd = compute_apply(
            config=cfg,
            system=sys_resolved,
            rxn_key=rxn_key,
            forward=forward,
            match_mode=eff_match,
            rxn=ev,
            raise_when_fail=raise_when_fail,
            tolerance=tol,
            sys_sig=sys_sig,
        )
        if parse_new_system and isinstance(apply_res, Atoms):
            parsed = _parse_applied_system(
                cfg,
                sys_resolved,
                apply_res,
                is_sys=is_sys,
                ev=ev,
                forward=forward,
                eff_match=eff_match,
            )
            results.append((rk, fwd, parsed, rmsd))
        else:
            results.append((rk, fwd, apply_res, rmsd))
    return results


def helper_match(
    config: Config,
    system: System,
    rxn_is_forward: bool,
    rxn_key: str,
) -> tuple[str, bool, np.ndarray | None]:
    """Helper function for matching process."""
    from rxnetgen.runner.common import _helper

    network = _helper.ReactionNetwork.from_config(
        config=config, restart=True, remote_mode=True
    )
    info = network.read_event_info(rxn_key)
    pattern = network.read_sysgraph(
        info.key_r if rxn_is_forward else info.key_p,
        "minima",
        True,
    )
    return compute_match(
        config,
        system,
        rxn_is_forward,
        rxn_key,
        pattern,
        tolerance=_tolerance_for_cluster(config, network, info.for_cluster),
    )


def helper_apply(
    rxn_key: str,
    config: Config,
    system: System | Atoms,
    match_mode: np.ndarray | None,
    raise_when_fail: bool = True,
    forward: bool = True,
) -> tuple[str, bool, Atoms | str, float]:
    """Helper function for applying a stored reaction to ``system``."""
    from rxnetgen.runner.common import _helper

    network = _helper.ReactionNetwork.from_config(
        config=config, restart=True, remote_mode=True
    )
    info = network.read_event_info(rxn_key)
    _, rxn = network.read_event(rxn_key)
    return compute_apply(
        config=config,
        system=system,
        rxn_key=rxn_key,
        forward=forward,
        match_mode=match_mode,
        rxn=rxn,
        raise_when_fail=raise_when_fail,
        tolerance=_tolerance_for_cluster(config, network, info.for_cluster),
    )
