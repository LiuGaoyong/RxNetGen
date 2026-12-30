"""Kabsch alignment and single-site geometric application for KMC events."""

from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np
from ase import Atoms
from ase.constraints import FixAtoms
from ase.geometry import find_mic
from graphatoms.geometry.rotation import kabsch
from graphatoms.system import Gas, SysGraph

from ._graph_ops import (
    _orthogonal_rmsd,
    _pattern_spanning_edges,
    _unwrap_coords_along_tree,
    normalize_match_row,
)

__all__ = [
    "_align_pattern_to_atoms",
    "_unwrap_adsorbate_positions_from_p",
    "apply_adsorption_once",
    "apply_desorption_once",
    "apply_reaction_once",
]


def _unwrap_adsorbate_positions_from_p(
    p_graph: SysGraph,
    n_r: int,
    pos_r: np.ndarray,
    raw_diff: np.ndarray,
) -> np.ndarray:
    """BFS-unwrap adsorbate atoms ``[n_r : len(p_graph)]`` from host frame."""
    n_p = len(p_graph)
    ads_pos = np.array(p_graph.positions[n_r:], dtype=float, copy=True)
    if not p_graph.is_periodic or n_r <= 0 or n_p <= n_r:
        return ads_pos
    p_raw = np.asarray(p_graph.positions, dtype=float)
    cell = p_graph.ase_cell
    pbc = p_graph.ase_pbc

    unwrapped = np.empty((n_p, 3), dtype=float)
    unwrapped[:n_r] = pos_r[:n_r] + raw_diff[:n_r]
    visited = np.zeros(n_p, dtype=bool)
    visited[:n_r] = True

    ig = p_graph.get_igraph()
    queue: deque[int] = deque(range(n_r))
    while queue:
        u = queue.popleft()
        for nbr in ig.neighbors(u):
            v = int(nbr)
            if not visited[v]:
                d_uv, _ = find_mic(
                    p_raw[v] - p_raw[u],
                    cell,
                    pbc=pbc,  # type: ignore[arg-type]
                )
                unwrapped[v] = unwrapped[u] + np.asarray(d_uv, dtype=float)
                visited[v] = True
                queue.append(v)

    # Handle physisorbed/disconnected adsorbate components via nearest host.
    while not bool(np.all(visited[n_r:])):
        rem = np.flatnonzero(~visited)
        best_d = float("inf")
        best_h = 0
        best_v = int(rem[0])
        best_vec = np.zeros(3, dtype=float)
        for v in rem.tolist():
            vecs, dists = find_mic(
                p_raw[v] - p_raw[:n_r],
                cell,
                pbc=pbc,  # type: ignore[arg-type]
            )
            h_i = int(np.argmin(dists))
            if float(dists[h_i]) < best_d:
                best_d = float(dists[h_i])
                best_h = h_i
                best_v = v
                best_vec = np.asarray(vecs[h_i], dtype=float)
        unwrapped[best_v] = unwrapped[best_h] + best_vec
        visited[best_v] = True
        queue.append(best_v)
        while queue:
            u = queue.popleft()
            for nbr in ig.neighbors(u):
                v = int(nbr)
                if not visited[v]:
                    d_uv, _ = find_mic(
                        p_raw[v] - p_raw[u],
                        cell,
                        pbc=pbc,  # type: ignore[arg-type]
                    )
                    unwrapped[v] = unwrapped[u] + np.asarray(d_uv, dtype=float)
                    visited[v] = True
                    queue.append(v)
    return unwrapped[n_r:]


def _align_pattern_to_atoms(
    r_graph: SysGraph,
    atoms: Atoms,
    matched_indxs: list[int] | np.ndarray,
    *,
    allow_reflection: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Align ``r_graph`` onto ``atoms`` with periodic MIC unwrapping.

    Returns orthogonal ``3x3`` matrix ``rot_mat`` satisfying
    ``(pos_r - centroid_r) ~= (pos_sys - centroid_sys) @ rot_mat.T`` so the
    inverse mapping back to ``atoms`` frame is simply ``vec @ rot_mat``.
    Allows ``O(3)`` reflections by default for parity-invariant PESs (e.g.
    ``C_3v`` mirror planes on fcc(111)).
    """
    if not isinstance(atoms, Atoms):
        raise TypeError(f"Expected ase.Atoms, got {type(atoms)}.")
    n_r = len(r_graph)
    sys_idx = normalize_match_row(matched_indxs, n_r=n_r, n_sys=len(atoms))
    tree = _pattern_spanning_edges(r_graph)
    pos_r = (
        _unwrap_coords_along_tree(
            r_graph.positions, tree, r_graph.ase_cell, r_graph.ase_pbc
        )
        if r_graph.is_periodic
        else np.asarray(r_graph.positions, dtype=float)
    )
    pos_sys = _unwrap_coords_along_tree(
        atoms.positions[sys_idx], tree, atoms.cell, atoms.pbc
    )
    if allow_reflection:
        rot_mat, rmsd = _orthogonal_rmsd(pos_r, pos_sys, allow_reflection=True)
    else:
        rot, _, rmsd = kabsch(A=pos_r, B=pos_sys)
        rot_mat = np.asarray(rot.as_matrix(), dtype=float)
    centroid_r = np.mean(pos_r, axis=0)
    centroid_sys = np.mean(pos_sys, axis=0)
    return sys_idx, rot_mat, pos_r, centroid_r, centroid_sys, float(rmsd)


def _fixed_indices_from_atoms(atoms: Atoms) -> np.ndarray:
    """Return sorted fixed indices from ``FixAtoms`` or ``is_fix``."""
    n = len(atoms)
    if n == 0:
        return np.empty(0, dtype=int)
    fixed = np.zeros(n, dtype=bool)
    for con in atoms.constraints or ():
        if isinstance(con, FixAtoms):
            idx = np.asarray(con.get_indices(), dtype=int)
            fixed[idx[(idx >= 0) & (idx < n)]] = True
    if not np.any(fixed) and "is_fix" in atoms.info:
        arr = np.asarray(atoms.info["is_fix"], dtype=bool)
        if len(arr) == n:
            fixed = arr
    return np.flatnonzero(fixed)


def _apply_fixed_constraint(atoms_out: Atoms, fixed_idx: np.ndarray) -> Atoms:
    """Attach ``FixAtoms`` and ``info['is_fix']`` to ``atoms_out``."""
    n = len(atoms_out)
    valid = fixed_idx[(fixed_idx >= 0) & (fixed_idx < n)]
    if valid.size > 0:
        atoms_out.set_constraint(FixAtoms(indices=valid.tolist()))
        mask = np.zeros(n, dtype=bool)
        mask[valid] = True
        atoms_out.info["is_fix"] = mask
    return atoms_out


def apply_reaction_once(
    r_graph: SysGraph,
    p_graph: SysGraph,
    atoms: Atoms,
    matched_indxs: list[int] | np.ndarray,
    info: dict[str, Any] | None = None,
) -> tuple[Atoms, float]:
    """Apply an atom-conserving (or common-prefix) displacement once."""
    out_info = dict(atoms.info) if info is None else dict(info)
    out_info.pop("is_outer", None)
    fixed_idx = _fixed_indices_from_atoms(atoms)
    sys_idx, rot_mat, _, _, _, rmsd = _align_pattern_to_atoms(
        r_graph, atoms, matched_indxs
    )
    n = min(len(r_graph), len(p_graph), len(sys_idx))
    raw_diff = np.asarray(p_graph.positions[:n], dtype=float) - np.asarray(
        r_graph.positions[:n], dtype=float
    )
    if r_graph.is_periodic:
        raw_diff, _ = find_mic(
            raw_diff,
            r_graph.ase_cell,
            pbc=r_graph.ase_pbc,  # type: ignore[arg-type]
        )
    geom = atoms.positions.copy()
    geom[sys_idx[:n], :] += raw_diff @ rot_mat
    if fixed_idx.size > 0:
        # Enforce strict 0.0 A drift on fixed substrate atoms.
        geom[fixed_idx] = atoms.positions[fixed_idx]
    out_atoms = Atoms(
        numbers=atoms.numbers,
        positions=geom,
        cell=atoms.cell,
        pbc=atoms.pbc,
        info=out_info,
    )
    _apply_fixed_constraint(out_atoms, fixed_idx)
    return out_atoms, rmsd


def apply_adsorption_once(
    r_graph: SysGraph,
    p_graph: SysGraph,
    atoms: Atoms,
    matched_indxs: list[int] | np.ndarray,
    info: dict[str, Any] | None = None,
) -> tuple[Atoms, float]:
    """Apply an adsorption event once without requiring vibrational data."""
    out_info = dict(atoms.info) if info is None else dict(info)
    out_info.pop("is_outer", None)
    out_info.pop("is_core", None)
    fixed_idx = _fixed_indices_from_atoms(atoms)
    sys_idx, rot_mat, pos_r, centroid_r, centroid_sys, rmsd = (
        _align_pattern_to_atoms(r_graph, atoms, matched_indxs)
    )
    n_r = len(r_graph)
    n_ads = len(p_graph) - n_r
    if n_ads <= 0:
        raise ValueError(
            f"Adsorption requires len(P) > len(R), got {len(p_graph)} <= {n_r}."
        )

    raw_diff = np.asarray(p_graph.positions[:n_r], dtype=float) - np.asarray(
        r_graph.positions[:n_r], dtype=float
    )
    if p_graph.is_periodic:
        raw_diff, _ = find_mic(
            raw_diff,
            p_graph.ase_cell,
            pbc=p_graph.ase_pbc,  # type: ignore[arg-type]
        )
    ads_pos_p = _unwrap_adsorbate_positions_from_p(
        p_graph, n_r, pos_r, raw_diff
    )

    geom_host = atoms.positions.copy()
    geom_host[sys_idx, :] += raw_diff @ rot_mat
    if fixed_idx.size > 0:
        geom_host[fixed_idx] = atoms.positions[fixed_idx]
    ads_pos_sys = (ads_pos_p - centroid_r) @ rot_mat + centroid_sys

    if "is_fix" in out_info and out_info["is_fix"] is not None:
        out_info["is_fix"] = np.append(
            np.asarray(out_info["is_fix"], dtype=bool),
            np.zeros(n_ads, dtype=bool),
        )
    base_ads = out_info.get("is_adsorbate")
    out_info["is_adsorbate"] = np.append(
        np.zeros(len(atoms), dtype=bool)
        if base_ads is None
        else np.asarray(base_ads, dtype=bool),
        np.ones(n_ads, dtype=bool),
    )

    new_numbers = np.concatenate(
        [atoms.numbers, np.asarray(p_graph.numbers[n_r:], dtype=int)]
    )
    new_positions = np.vstack([geom_host, ads_pos_sys])
    out_atoms = Atoms(
        numbers=new_numbers,
        positions=new_positions,
        cell=atoms.cell,
        pbc=atoms.pbc,
        info=out_info,
    )
    _apply_fixed_constraint(out_atoms, fixed_idx)
    return out_atoms, rmsd


def apply_desorption_once(
    r_graph: SysGraph,
    p_graph: SysGraph,
    g_graph: Gas,
    atoms: Atoms,
    matched_indxs: list[int] | np.ndarray,
    info: dict[str, Any] | None = None,
) -> tuple[Atoms, float]:
    """Apply a desorption event once without requiring vibrational data."""
    out_info = dict(atoms.info) if info is None else dict(info)
    out_info.pop("is_outer", None)
    sys_idx = normalize_match_row(
        matched_indxs, n_r=len(r_graph), n_sys=len(atoms)
    )
    result, rmsd = apply_reaction_once(
        r_graph, p_graph, atoms, sys_idx, info=out_info
    )
    n_p = len(p_graph)
    n_r = len(r_graph)
    del_sys_idxs = sys_idx[n_p:n_r]
    if len(del_sys_idxs) != len(g_graph):
        raise ValueError(
            "The matched gas atoms do not agree with the gas molecule."
        )
    mask_4_delete = np.zeros(len(result), dtype=bool)
    mask_4_delete[del_sys_idxs] = True
    del result[mask_4_delete]
    for k, v in list(result.info.items()):
        if (
            k.startswith("is_")
            and isinstance(v, np.ndarray)
            and len(v) == len(mask_4_delete)
        ):
            result.info[k] = v[~mask_4_delete]
    return result, rmsd
