"""Kabsch alignment and single-site geometric application for KMC events."""

from __future__ import annotations

from typing import Any

import numpy as np
from ase import Atoms
from ase.geometry import find_mic
from graphatoms.geometry.rotation import kabsch
from graphatoms.system import Gas, SysGraph

from ._graph_ops import (
    _pattern_spanning_edges,
    _unwrap_coords_along_tree,
    normalize_match_row,
)

__all__ = [
    "_align_pattern_to_atoms",
    "apply_adsorption_once",
    "apply_desorption_once",
    "apply_reaction_once",
]


def _align_pattern_to_atoms(
    r_graph: SysGraph,
    atoms: Atoms,
    matched_indxs: list[int] | np.ndarray,
) -> tuple[np.ndarray, Any, np.ndarray, np.ndarray, np.ndarray, float]:
    """Kabsch-align ``r_graph`` onto ``atoms`` with periodic MIC unwrapping."""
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
    rot, _, rmsd = kabsch(A=pos_r, B=pos_sys)
    centroid_r = np.mean(pos_r, axis=0)
    centroid_sys = np.mean(pos_sys, axis=0)
    return sys_idx, rot, pos_r, centroid_r, centroid_sys, float(rmsd)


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
    sys_idx, rot, _, _, _, rmsd = _align_pattern_to_atoms(
        r_graph, atoms, matched_indxs
    )
    rot_inv = rot.inv()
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
    geom[sys_idx[:n], :] += rot_inv.apply(raw_diff)
    return (
        Atoms(
            numbers=atoms.numbers,
            positions=geom,
            cell=atoms.cell,
            pbc=atoms.pbc,
            info=out_info,
        ),
        rmsd,
    )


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
    sys_idx, rot, pos_r, centroid_r, centroid_sys, rmsd = (
        _align_pattern_to_atoms(r_graph, atoms, matched_indxs)
    )
    rot_inv = rot.inv()
    n_r = len(r_graph)
    n_ads = len(p_graph) - n_r
    if n_ads <= 0:
        raise ValueError(
            f"Adsorption requires len(P) > len(R), got {len(p_graph)} <= {n_r}."
        )

    raw_diff = np.asarray(p_graph.positions[:n_r], dtype=float) - np.asarray(
        r_graph.positions[:n_r], dtype=float
    )
    ads_pos_p = np.array(p_graph.positions[n_r:], dtype=float, copy=True)
    if p_graph.is_periodic:
        raw_diff, _ = find_mic(
            raw_diff,
            p_graph.ase_cell,
            pbc=p_graph.ase_pbc,  # type: ignore[arg-type]
        )
        ads_delta, _ = find_mic(
            ads_pos_p - np.asarray(p_graph.positions[0], dtype=float),
            p_graph.ase_cell,
            pbc=p_graph.ase_pbc,  # type: ignore[arg-type]
        )
        ads_pos_p = (pos_r[0] + raw_diff[0]) + ads_delta

    geom_host = atoms.positions.copy()
    geom_host[sys_idx, :] += rot_inv.apply(raw_diff)
    ads_pos_sys = rot_inv.apply(ads_pos_p - centroid_r) + centroid_sys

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
    return (
        Atoms(
            numbers=new_numbers,
            positions=new_positions,
            cell=atoms.cell,
            pbc=atoms.pbc,
            info=out_info,
        ),
        rmsd,
    )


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
