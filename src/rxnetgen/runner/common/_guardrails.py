"""Geometric guardrails: steric clash filtering, RMSD, and product checks."""

from __future__ import annotations

from typing import Any

import numpy as np
from ase import Atoms
from ase.data import covalent_radii as COV_RADII
from ase.geometry import find_mic
from graphatoms.system import SysGraph, System

from rxnetgen.config import Config
from rxnetgen.reaction import ApplyPayload, EventBase
from rxnetgen.reaction._event import (
    _pattern_spanning_edges,
    _unwrap_coords_along_tree,
    _unwrap_coords_batch_along_tree,
    normalize_match_row,
    normalize_match_rows,
)
from rxnetgen.reaction._geometry_apply import _unwrap_adsorbate_positions_from_p
from rxnetgen.reaction._graph_ops import _orthogonal_rmsd_batch

__all__ = [
    "_match_row_to_sys_indices",
    "best_match_rmsd",
    "filter_steric_clashes",
    "verify_applied_product",
]


def _match_row_to_sys_indices(
    match_row: np.ndarray,
    n_r: int,
) -> np.ndarray:
    """Return ``sys_idx[r_idx]`` for one 1D compact or legacy match row."""
    return normalize_match_row(match_row, n_r=n_r).astype(int, copy=False)


def best_match_rmsd(
    system: System | Atoms,
    payload: ApplyPayload | EventBase,
    match_mode: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Return ``(best_row, min_rmsd)`` over ``match_mode`` via Kabsch."""
    arr = np.asarray(match_mode, dtype=int)
    pos_sys_all = (
        np.asarray(system.positions, dtype=float)
        if isinstance(system, System)
        else np.asarray(system.get_positions(), dtype=float)
    )
    tree = _pattern_spanning_edges(payload.R)
    pos_r = (
        _unwrap_coords_along_tree(
            payload.R.positions, tree, payload.R.ase_cell, payload.R.ase_pbc
        )
        if payload.R.is_periodic
        else np.asarray(payload.R.positions, dtype=float)
    )
    if isinstance(system, System):
        use_sys_pbc = bool(system.is_periodic)
        sys_cell: Any = system.ase_cell if use_sys_pbc else None
        sys_pbc: Any = system.ase_pbc if use_sys_pbc else False
    else:
        use_sys_pbc = bool(np.any(np.asarray(system.pbc, dtype=bool)))
        sys_cell = system.cell
        sys_pbc = system.pbc
    n_r = len(payload.R)
    rows = arr.reshape(1, -1) if arr.ndim == 1 else arr
    compact_rows, _ = normalize_match_rows(rows, n_r=n_r)
    pos_batch = pos_sys_all[compact_rows]
    if use_sys_pbc:
        pos_batch = _unwrap_coords_batch_along_tree(
            pos_batch, tree, sys_cell, sys_pbc
        )
    _, rmsds = _orthogonal_rmsd_batch(pos_r, pos_batch, allow_reflection=True)
    best_idx = int(np.argmin(rmsds))
    return rows[best_idx], float(rmsds[best_idx])


def _pairwise_clash(
    pos: np.ndarray,
    nums: np.ndarray,
    cell: Any,
    pbc: np.ndarray,
    *,
    scale: float,
) -> bool:
    """Return True if any pair in ``(pos, nums)`` sterically clashes."""
    m = len(pos)
    if m <= 1:
        return False
    radii = np.asarray(COV_RADII[nums], dtype=float)
    use_pbc = bool(np.any(pbc))
    for a in range(m - 1):
        delta = pos[a + 1 :] - pos[a]
        if use_pbc:
            _, dists = find_mic(delta, cell, pbc=pbc)  # type: ignore[arg-type]
        else:
            dists = np.linalg.norm(delta, axis=1)
        if bool(np.any(dists < float(scale) * (radii[a] + radii[a + 1 :]))):
            return True
    return False


def _prepare_clash_template(
    payload: ApplyPayload | EventBase,
) -> tuple[
    list[tuple[int, int]],
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    bool,
    bool,
    np.ndarray | None,
    np.ndarray | None,
]:
    """Precompute reactant tree, displacements, and adsorbate offsets."""
    r_graph = payload.R
    p_graph = payload.P
    n_r = len(r_graph)
    n_p = len(p_graph)
    tree = _pattern_spanning_edges(r_graph)
    pos_r = (
        _unwrap_coords_along_tree(
            r_graph.positions, tree, r_graph.ase_cell, r_graph.ase_pbc
        )
        if r_graph.is_periodic
        else np.asarray(r_graph.positions, dtype=float)
    )

    n_common = min(n_r, n_p)
    raw_diff = np.asarray(p_graph.positions[:n_common], dtype=float) - (
        np.asarray(r_graph.positions[:n_common], dtype=float)
    )
    if r_graph.is_periodic:
        raw_diff, _ = find_mic(
            raw_diff,
            r_graph.ase_cell,
            pbc=r_graph.ase_pbc,  # type: ignore[arg-type]
        )
    moved_pat_idxs = np.flatnonzero(np.linalg.norm(raw_diff, axis=1) > 1e-3)

    is_ads = payload.G is not None and n_p > n_r
    is_des = payload.G is not None and n_r > n_p
    ads_pos_p: np.ndarray | None = None
    ads_nums: np.ndarray | None = None
    if is_ads:
        ads_nums = np.asarray(p_graph.numbers[n_r:], dtype=int)
        ads_pos_p = _unwrap_adsorbate_positions_from_p(
            p_graph, n_r, pos_r, raw_diff
        )
    centroid_r = np.mean(pos_r, axis=0)
    return (
        tree,
        pos_r,
        centroid_r,
        raw_diff,
        moved_pat_idxs,
        is_ads,
        is_des,
        ads_pos_p,
        ads_nums,
    )


def filter_steric_clashes(
    system: System,
    payload: ApplyPayload | EventBase,
    match_mode: np.ndarray,
    *,
    scale: float = 0.6,
) -> np.ndarray | None:
    """Filter out match rows whose applied geometry creates steric clashes.

    Uses ``system.get_spatial_index()`` in O(M * n_r * log N_local) without
    cloning ``system`` or ``Atoms`` per candidate row.
    """
    n_r = len(payload.R)
    n_p = len(payload.P)
    rows_compact, was_1d = normalize_match_rows(
        match_mode, n_r=n_r, n_sys=len(system)
    )
    if len(rows_compact) == 0:
        return None

    (
        tree,
        pos_r,
        centroid_r,
        raw_diff,
        moved_pat_idxs,
        is_ads,
        is_des,
        ads_pos_p,
        ads_nums,
    ) = _prepare_clash_template(payload)

    sys_pos_all = np.asarray(system.positions, dtype=float)
    sys_nums_all = np.asarray(system.numbers, dtype=int)
    use_sys_pbc = bool(system.is_periodic)
    sys_cell = system.ase_cell if use_sys_pbc else None
    sys_pbc = (
        np.asarray(system.ase_pbc, dtype=bool)
        if use_sys_pbc
        else np.zeros(3, dtype=bool)
    )

    max_cov = float(
        max(
            np.max(COV_RADII[sys_nums_all]),
            np.max(COV_RADII[payload.P.numbers]),
        )
    )
    clash_cutoff = max(4.5, 2.2 * float(scale) * max_cov + 0.5)
    spatial_index = system.get_spatial_index(cutoff=clash_cutoff)

    pos_batch = sys_pos_all[rows_compact]
    if use_sys_pbc:
        pos_batch = _unwrap_coords_batch_along_tree(
            pos_batch, tree, sys_cell, sys_pbc
        )
    rot_batch, _ = _orthogonal_rmsd_batch(
        pos_r, pos_batch, allow_reflection=True
    )

    valid_rows: list[np.ndarray] = []
    for row_idx, row in enumerate(rows_compact):
        pos_sys = pos_batch[row_idx]
        rot_mat = rot_batch[row_idx]

        query_pos_parts: list[np.ndarray] = []
        query_num_parts: list[np.ndarray] = []
        excl_parts: list[np.ndarray] = []

        if moved_pat_idxs.size > 0:
            moved_sys = row[moved_pat_idxs]
            moved_new_pos = sys_pos_all[moved_sys] + (
                raw_diff[moved_pat_idxs] @ rot_mat
            )
            query_pos_parts.append(moved_new_pos)
            query_num_parts.append(sys_nums_all[moved_sys])
            excl_parts.append(moved_sys)

        if is_des:
            excl_parts.append(row[n_p:n_r])
        elif is_ads and ads_pos_p is not None and ads_nums is not None:
            centroid_sys = np.mean(pos_sys, axis=0)
            new_ads_pos = ((ads_pos_p - centroid_r) @ rot_mat) + centroid_sys
            query_pos_parts.append(new_ads_pos)
            query_num_parts.append(ads_nums)

        if not query_pos_parts:
            valid_rows.append(row)
            continue

        q_pos = np.vstack(query_pos_parts)
        q_nums = np.concatenate(query_num_parts)
        excl = np.unique(np.concatenate(excl_parts)) if excl_parts else None

        if _pairwise_clash(
            q_pos, q_nums, sys_cell, sys_pbc, scale=float(scale)
        ):
            continue
        if spatial_index.has_steric_clash(
            q_pos,
            q_nums,
            exclude_indices=excl,
            scale=float(scale),
        ):
            continue
        valid_rows.append(row)

    if not valid_rows:
        return None
    if was_1d:
        return valid_rows[0]
    return np.asarray(valid_rows, dtype=np.int32)


def verify_applied_product(
    config: Config,
    candidate_atoms: Atoms | System,
    expected_product: SysGraph,
    *,
    tolerance: float = 0.0,
    must_intersect: np.ndarray | None = None,
) -> bool:
    """Return True if ``candidate_atoms`` matches ``expected_product``."""
    from . import _helper
    from ._substrate import (
        apply_substrate_policy_to_graph,
        strip_all_fixed_for_graphatoms,
    )

    try:
        cand_sys = (
            candidate_atoms
            if isinstance(candidate_atoms, System)
            else apply_substrate_policy_to_graph(
                config,
                System.from_ase(
                    atoms=strip_all_fixed_for_graphatoms(candidate_atoms),
                    parse_bonds=config.bonds,  # type: ignore[arg-type]
                    parse_atoms_is_outer_or_not=True,
                ),
            )
        )
        assert isinstance(cand_sys, System)
        matched = _helper._match_pattern(
            config,
            cand_sys,
            expected_product,
            tolerance=float(tolerance),
            must_intersect=must_intersect,
        )
        return matched is not None and len(matched) > 0
    except Exception:
        return False
