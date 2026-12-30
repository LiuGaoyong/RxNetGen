"""Pre-simulation validation of ``event.simplified_threshold`` vs cell size.

Ensures that for ``event.reuse_mode='subgraph'`` with a positive simplification
cutoff, the periodic simulation cell is large enough to preserve at least one
non-self-wrapping first-nearest-neighbor shell (``r_1hop < h_min / 2``) and
that ``event.simplified_threshold`` lies inside ``[r_1hop, h_min / 2)``.
"""

from __future__ import annotations

from collections.abc import Sequence
import math
from typing import TYPE_CHECKING, Any

import numpy as np
from ase import Atoms
from ase.data import covalent_radii
from ase.geometry import find_mic
from graphatoms.system import SysGraph, System

if TYPE_CHECKING:
    from rxnetgen.config import Config

__all__ = [
    "estimate_first_neighbor_radius",
    "periodic_cell_heights",
    "recommended_simplified_threshold",
    "validate_simplified_threshold_for_structures",
]


def _extract_cell_and_pbc(
    structure: Atoms | SysGraph,
) -> tuple[np.ndarray | None, np.ndarray]:
    """Return ``(cell_3x3, pbc_3)`` for an ASE ``Atoms`` or ``SysGraph``."""
    if isinstance(structure, Atoms):
        cell = np.asarray(structure.cell.array, dtype=float)
        pbc = np.asarray(structure.pbc, dtype=bool).reshape(3)
        return cell, pbc
    if not bool(getattr(structure, "is_periodic", False)):
        return None, np.zeros(3, dtype=bool)
    cell = np.asarray(structure.ase_cell.array, dtype=float)
    pbc = np.asarray(structure.ase_pbc, dtype=bool).reshape(3)
    return cell, pbc


def _complete_orthonormal_basis(vectors: list[np.ndarray]) -> np.ndarray:
    """Complete 1 or 2 linearly independent 3D vectors to a 3x3 matrix."""
    basis = [np.asarray(v, dtype=float) for v in vectors]
    candidates = [
        np.array([1.0, 0.0, 0.0]),
        np.array([0.0, 1.0, 0.0]),
        np.array([0.0, 0.0, 1.0]),
    ]
    for cand in candidates:
        if len(basis) >= 3:
            break
        vec = cand.copy()
        for b in basis:
            denom = float(np.dot(b, b))
            if denom > 1e-12:
                vec = vec - (float(np.dot(vec, b)) / denom) * b
        norm = float(np.linalg.norm(vec))
        if norm > 1e-6:
            basis.append(vec / norm)
    return np.vstack(basis[:3])


def periodic_cell_heights(
    cell: np.ndarray | None,
    pbc: np.ndarray | Sequence[bool] | None,
) -> np.ndarray:
    """Return perpendicular face-to-face heights along active periodic axes.

    Works for 1D, 2D, and 3D orthogonal, hexagonal, and triclinic cells by
    computing ``h_i = 1 / ||(A^{-1})[:, i]||_2`` on active periodic lattice
    vectors (completing zero non-periodic axes with orthonormal vectors).
    """
    if cell is None or pbc is None:
        return np.empty(0, dtype=float)
    cell_arr = np.asarray(cell, dtype=float)
    if cell_arr.shape != (3, 3):
        return np.empty(0, dtype=float)
    pbc_arr = np.asarray(pbc, dtype=bool).reshape(3)
    norms = np.linalg.norm(cell_arr, axis=1)
    active = [int(i) for i in range(3) if bool(pbc_arr[i]) and norms[i] > 1e-6]
    if not active:
        return np.empty(0, dtype=float)
    if len(active) == 1:
        return np.array([float(norms[active[0]])], dtype=float)

    work = cell_arr.copy()
    if len(active) < 3:
        completed = _complete_orthonormal_basis([cell_arr[i] for i in active])
        inactive = [i for i in range(3) if i not in active]
        for slot, row_idx in enumerate(inactive):
            work[row_idx] = completed[len(active) + slot]
    try:
        inv_cell = np.linalg.inv(work)
    except np.linalg.LinAlgError:
        return np.array([float(norms[i]) for i in active], dtype=float)
    heights = [
        1.0 / max(float(np.linalg.norm(inv_cell[:, i])), 1e-12) for i in active
    ]
    return np.asarray(heights, dtype=float)


def _fallback_neighbor_radius(numbers: np.ndarray, bonds: Any) -> float:
    """Estimate first-neighbor bond cutoff from covalent radii when unbonded."""
    if numbers.size == 0:
        return 0.0
    max_r = float(
        np.max([covalent_radii[int(z)] for z in np.unique(numbers).tolist()])
    )
    mult = 1.0
    plus = 0.45
    if bonds is not None:
        cfg = (
            bonds.get("cfg")
            if isinstance(bonds, dict)
            else getattr(bonds, "cfg", None)
        )
        if cfg is not None:
            raw_m = (
                cfg.get("multiply_factor")
                if isinstance(cfg, dict)
                else getattr(cfg, "multiply_factor", None)
            )
            raw_p = (
                cfg.get("plus_factor")
                if isinstance(cfg, dict)
                else getattr(cfg, "plus_factor", None)
            )
            if raw_m is not None:
                mult = float(raw_m)
            if raw_p is not None:
                plus = float(raw_p)
    return float(2.0 * max_r * mult + plus)


def estimate_first_neighbor_radius(
    structure: Atoms | SysGraph,
    bonds: Any = None,
) -> float:
    """Return the first-nearest-neighbor shell radius (max MIC bond length).

    Parses the structure's bond graph under ``bonds`` when given an ASE
    ``Atoms`` instance and returns the maximum MIC bond distance among bonded
    pairs. Falls back to the covalent bond cutoff if the structure has no
    bonds yet.
    """
    if isinstance(structure, SysGraph):
        graph = structure
    else:
        from rxnetgen.runner.common._substrate import (
            strip_all_fixed_for_graphatoms,
        )

        cleaned = strip_all_fixed_for_graphatoms(structure.copy())
        graph = System.from_ase(
            atoms=cleaned,
            parse_bonds=bonds,  # type: ignore[arg-type]
            parse_atoms_is_outer_or_not=False,
        )

    if graph.pair is not None and len(graph.pair) > 0:
        pairs = graph.P
        pos = np.asarray(graph.positions, dtype=float)
        diff = pos[pairs[:, 1]] - pos[pairs[:, 0]]
        if graph.is_periodic:
            _, lengths = find_mic(
                diff,
                graph.ase_cell,
                pbc=graph.ase_pbc,  # type: ignore[arg-type]
            )
            return float(np.max(lengths))
        return float(np.max(np.linalg.norm(diff, axis=1)))
    return _fallback_neighbor_radius(
        np.asarray(graph.numbers, dtype=int), bonds
    )


def recommended_simplified_threshold(
    min_height: float,
    min_neighbor_radius: float,
    *,
    default_cap: float = 7.0,
) -> float | None:
    """Compute a safe ``event.simplified_threshold`` inside ``[r_1hop, h/2)``.

    Returns ``None`` when ``h_min / 2 <= r_1hop`` (the periodic cell is too
    small to preserve even one non-self-wrapping neighbor shell).
    """
    r_low = max(0.0, float(min_neighbor_radius))
    if not math.isfinite(min_height):
        return round(min(float(default_cap), max(r_low + 0.5, 4.0)), 1)
    r_high = 0.5 * float(min_height)
    if r_high <= r_low + 1e-3:
        return None
    raw = min(float(default_cap), max(r_low + 0.1, 0.40 * float(min_height)))
    if raw >= r_high:
        raw = 0.5 * (r_low + r_high)
    # Round to 0.1 A while staying strictly within [r_low, r_high).
    sug = round(raw, 1)
    if sug >= r_high:
        sug = math.floor((r_high - 0.05) * 10.0) / 10.0
    if sug < r_low:
        sug = math.ceil(r_low * 10.0) / 10.0
    if sug >= r_high:
        sug = round(0.5 * (r_low + r_high), 2)
    return float(sug)


def validate_simplified_threshold_for_structures(
    config: Config,
    structures: Sequence[Atoms | SysGraph],
    *,
    logger: Any | None = None,
) -> None:
    """Validate ``event.simplified_threshold`` against cell size & 1-hop shell.

    Enforces ``r_1hop <= simplified_threshold < h_min / 2`` prior to running
    a simulation whenever ``event.reuse_mode='subgraph'`` uses a positive
    simplification cutoff. Logs an error and raises ``ValueError`` with
    concrete remediation guidance if the periodic cell is too small or the
    threshold falls outside the feasible window.
    """
    from rxnetgen.config import effective_simplified_threshold

    eff_thresh = effective_simplified_threshold(config.event)
    if eff_thresh <= 0.0 or not structures:
        return

    bonds = getattr(config, "bonds", None)
    min_h = float("inf")
    tightest_heights: np.ndarray = np.empty(0, dtype=float)
    r_1hop = 0.0
    for st in structures:
        cell, pbc = _extract_cell_and_pbc(st)
        heights = periodic_cell_heights(cell, pbc)
        if heights.size > 0:
            cur_min = float(np.min(heights))
            if cur_min < min_h:
                min_h = cur_min
                tightest_heights = heights
        r_cur = estimate_first_neighbor_radius(st, bonds=bonds)
        if r_cur > r_1hop:
            r_1hop = r_cur

    has_periodic = math.isfinite(min_h)
    r_upper = 0.5 * min_h if has_periodic else float("inf")
    suggested = recommended_simplified_threshold(min_h, r_1hop)

    def _abort(msg: str) -> None:
        if logger is not None:
            logger.error(msg)
        raise ValueError(msg)

    # Case 1: Periodic cell itself is too small to preserve 1 non-wrapping shell
    if has_periodic and r_upper <= r_1hop + 1e-3:
        h_str = ", ".join(f"{val:.2f}" for val in tightest_heights.tolist())
        target_h = 2.5 * r_1hop
        repeats = [
            max(1, int(math.ceil(target_h / max(float(val), 1e-6))))
            for val in tightest_heights.tolist()
        ]
        _abort(
            f"Periodic simulation cell is too small for subgraph "
            f"simplification (event.reuse_mode='subgraph'): minimum periodic "
            f"face-to-face height h_min={min_h:.2f} A gives half-cell "
            f"non-self-wrapping limit h_min/2={r_upper:.2f} A <= "
            f"first-neighbor shell radius r_1hop={r_1hop:.2f} A "
            f"(periodic cell heights=[{h_str}] A). No simplified_threshold "
            f"can preserve even one neighbor shell without wrapping across "
            f"periodic boundaries. Recommended: enlarge the periodic "
            f"supercell to h_min > {2.0 * r_1hop:.2f} A (ideally >= "
            f"{target_h:.2f} A; e.g. repeat factors {repeats} along the "
            f"periodic axes), or switch to event.reuse_mode='graph'."
        )

    # Case 2: Cutoff too small to retain even 1 first-neighbor shell
    if r_1hop > 0.0 and eff_thresh < r_1hop - 1e-6:
        win = (
            f"[{r_1hop:.2f}, {r_upper:.2f}) A"
            if has_periodic
            else f">= {r_1hop:.2f} A"
        )
        sug_str = f"{suggested:.1f} A" if suggested is not None else win
        _abort(
            f"event.simplified_threshold={eff_thresh:.2f} A is too small to "
            f"retain even one first-nearest-neighbor shell around a reacting "
            f"core (structure max 1-hop bond length r_1hop={r_1hop:.2f} A). "
            f"Feasible window: {win}. Recommended: set "
            f"event.simplified_threshold={sug_str}."
        )

    # Case 3: Cutoff too large for periodic cell (wraps / collapses to full box)
    if has_periodic and eff_thresh >= r_upper:
        h_str = ", ".join(f"{val:.2f}" for val in tightest_heights.tolist())
        sug_str = (
            f"{suggested:.1f} A"
            if suggested is not None
            else f"< {r_upper:.2f} A"
        )
        _abort(
            f"event.simplified_threshold={eff_thresh:.2f} A is too large for "
            f"the periodic simulation cell (minimum periodic face-to-face "
            f"height h_min={min_h:.2f} A, half-cell non-self-wrapping limit "
            f"h_min/2={r_upper:.2f} A, periodic cell heights=[{h_str}] A; "
            f"1-hop shell radius r_1hop={r_1hop:.2f} A). A cutoff >= h_min/2 "
            f"wraps across periodic boundaries and collapses simplified "
            f"patterns to the full unit cell. Feasible window: "
            f"[{r_1hop:.2f}, {r_upper:.2f}) A. Recommended: set "
            f"event.simplified_threshold={sug_str} (or enlarge the supercell "
            f"to h_min > {2.0 * eff_thresh:.2f} A, or switch to "
            f"event.reuse_mode='graph')."
        )

    # Non-blocking warning when inside the legal window but close to h_min / 2
    if (
        has_periodic
        and suggested is not None
        and eff_thresh > suggested + 1e-6
        and logger is not None
    ):
        logger.warning(
            f"event.simplified_threshold={eff_thresh:.2f} A is within the "
            f"legal half-cell limit h_min/2={r_upper:.2f} A (h_min={min_h:.2f} "
            f"A) but above the conservative margin {suggested:.1f} A; "
            f"multi-atom events may occasionally span the full cell."
        )
