"""Compact match-row normalization, site selection, and graph simplification."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from ase import Atoms
from ase.geometry import find_mic
from graphatoms.geometry.rotation import kabsch
from graphatoms.system import Cluster, Gas, SysGraph
from graphatoms.system.bonds import count_distinct_sites
from graphatoms.utils.bytestool import hash_string

if TYPE_CHECKING:
    from collections.abc import Sequence

    import igraph

__all__ = [
    "_moved_atoms_by_graph",
    "_pattern_spanning_edges",
    "_select_match_row",
    "_unwrap_coords_along_tree",
    "compute_event_hash",
    "count_distinct_graph_matches",
    "graph_isomorphism_match",
    "moved_reactant_atoms",
    "normalize_match_row",
    "normalize_match_rows",
    "select_match_row_for_apply",
    "simplify_rtgp_graphs",
]


def compute_event_hash(
    r: SysGraph,
    p: SysGraph,
    t: SysGraph | None = None,
    g: Gas | None = None,
) -> str:
    """Compute the canonical hash of an event from its graph components."""
    t_h = t.hash if t is not None else ""
    g_h = g.hash if g is not None else ""
    v = ",".join([*sorted([r.hash, p.hash]), t_h, g_h])
    return hash_string(v)


def _moved_atoms_by_graph(
    r: SysGraph,
    p: SysGraph,
    t: SysGraph | None = None,
) -> set[int]:
    """Return atom indices whose bonding changes between R and P/T."""
    graph_node_moved: set[int] = set()
    g0: igraph.Graph = r.get_igraph()
    for g1 in [i.get_igraph() for i in [p, t] if i is not None]:
        for g2 in [g1.difference(g0), g0.difference(g1)]:
            for e in g2.es:
                for vid in e.tuple:
                    graph_node_moved.add(vid)
    return graph_node_moved


def _adsorption_moved_atoms(r: SysGraph, p: SysGraph) -> set[int]:
    n_r, n_p = len(r), len(p)
    moved: set[int] = set()
    g_p = p.get_igraph()
    for gas_vid in range(n_r, n_p):
        for nbr in g_p.neighbors(gas_vid):
            if nbr < n_r:
                moved.add(int(nbr))
    g_r = r.get_igraph()
    r_edges = {tuple(sorted(e.tuple)) for e in g_r.es}
    p_host_edges = {
        tuple(sorted(e.tuple))
        for e in g_p.es
        if e.tuple[0] < n_r and e.tuple[1] < n_r
    }
    for u, v in r_edges ^ p_host_edges:
        moved.add(int(u))
        moved.add(int(v))
    return moved


def moved_reactant_atoms(
    r: SysGraph,
    p: SysGraph,
    t: SysGraph | None = None,
    g: Gas | None = None,
    *,
    min_distance: float = 0.1,
) -> set[int]:
    """Return reactant atom indices involved in the event."""
    n_r = len(r)
    n_p = len(p)
    if g is not None and n_p > n_r:
        moved = _adsorption_moved_atoms(r, p)
    elif g is not None and n_r > n_p:
        moved = set()
        g_r = r.get_igraph()
        for gas_vid in range(n_p, n_r):
            moved.add(int(gas_vid))
            for nbr in g_r.neighbors(gas_vid):
                moved.add(int(nbr))
    else:
        moved = {v for v in _moved_atoms_by_graph(r=r, p=p, t=t) if v < n_r}

    if not moved:
        n_common = min(n_r, n_p)
        if n_common > 0:
            disp = np.linalg.norm(
                p.positions[:n_common] - r.positions[:n_common], axis=1
            )
            moved = {int(i) for i in np.flatnonzero(disp >= min_distance)}
    return moved if moved else set(range(n_r))


def _convert_legacy_target_rows(rows: np.ndarray, n_r: int) -> np.ndarray:
    if (
        rows.shape[1] > n_r
        and not np.any(rows[:, :n_r] < 0)
        and np.all(rows[:, n_r:] < 0)
    ):
        return rows[:, :n_r].astype(np.int32, copy=True)
    out = np.empty((rows.shape[0], n_r), dtype=np.int32)
    for m, row in enumerate(rows):
        sel = (row >= 0) & (row < n_r)
        if int(np.count_nonzero(sel)) != n_r or len(np.unique(row[sel])) != n_r:
            raise ValueError(
                "Each reactant atom must be matched to exactly one atom."
            )
        out[m, row[sel]] = np.flatnonzero(sel).astype(np.int32)
    return out


def normalize_match_rows(
    match_mode: list[int] | np.ndarray,
    n_r: int,
    n_sys: int | None = None,
) -> tuple[np.ndarray, bool]:
    """Normalize 1D/2D match indices to compact ``int32 (M, n_r)`` rows."""
    arr = np.asarray(match_mode, dtype=np.int64)
    was_1d = arr.ndim == 1
    if was_1d:
        rows = arr.reshape(1, -1)
    elif arr.ndim == 2:
        rows = arr
    else:
        raise ValueError(
            "The `matched_indxs` should be either a 1D or 2D array."
        )

    if rows.shape[0] == 0:
        return np.empty((0, n_r), dtype=np.int32), was_1d

    if np.any(rows < 0):
        rows_compact = _convert_legacy_target_rows(rows, n_r)
    else:
        if rows.shape[1] != n_r:
            raise ValueError(
                f"Compact match rows must have width n_r={n_r}, "
                f"got shape {rows.shape}."
            )
        for row in rows:
            if len(np.unique(row)) != n_r:
                raise ValueError(
                    "Each reactant atom must be matched to a distinct atom."
                )
        rows_compact = rows.astype(np.int32, copy=False)

    if (
        n_sys is not None
        and rows_compact.size > 0
        and (
            int(rows_compact.min()) < 0 or int(rows_compact.max()) >= int(n_sys)
        )
    ):
        raise ValueError(f"Matched atom indices lie outside [0, {int(n_sys)}).")
    return rows_compact, was_1d


def normalize_match_row(
    match_row: list[int] | np.ndarray,
    n_r: int,
    n_sys: int | None = None,
) -> np.ndarray:
    """Normalize a single 1D match row to compact ``int32 (n_r,)``."""
    rows, _ = normalize_match_rows(match_row, n_r=n_r, n_sys=n_sys)
    if len(rows) != 1:
        raise ValueError(f"Expected a single match row, got {len(rows)} rows.")
    return rows[0]


def _pattern_spanning_edges(graph: SysGraph) -> list[tuple[int, int]]:
    """Return BFS ``(parent, child)`` pairs for MIC coordinate unwrapping."""
    n = len(graph)
    if n <= 1:
        return []
    ig = graph.get_igraph()
    seen = np.zeros(n, dtype=bool)
    edges: list[tuple[int, int]] = []
    for root in range(n):
        if seen[root]:
            continue
        vids, _, parents = ig.bfs(root)
        for v in vids:
            v_i = int(v)
            seen[v_i] = True
            if v_i != 0:
                p_i = int(parents[v_i])
                edges.append((0 if p_i == v_i else p_i, v_i))
    return edges


def _unwrap_coords_along_tree(
    coords: np.ndarray,
    tree: list[tuple[int, int]],
    cell: Any,
    pbc: np.ndarray | Sequence[bool] | bool,
) -> np.ndarray:
    """Unwrap ``(k, 3)`` coordinates into one contiguous MIC frame."""
    pbc_arr = np.asarray(pbc, dtype=bool)
    if len(coords) <= 1 or not bool(np.any(pbc_arr)):
        return np.asarray(coords, dtype=float)
    out = np.array(coords, dtype=float, copy=True)
    for parent, child in tree:
        delta, _ = find_mic(
            out[child] - out[parent],
            cell,
            pbc=pbc_arr,  # type: ignore[arg-type]
        )
        out[child] = out[parent] + delta
    return out


def _select_match_row(
    r_graph: SysGraph,
    atoms: Atoms | SysGraph,
    rows: np.ndarray,
    *,
    select_mode: Literal["min_rmsd", "random", "first"] = "min_rmsd",
    rng: np.random.Generator | int | None = None,
) -> np.ndarray:
    """Select one match row in O(M * n_r) without cloning ``Atoms``."""
    if len(rows) == 1:
        return rows[0]
    tree = _pattern_spanning_edges(r_graph)
    pos_r = (
        _unwrap_coords_along_tree(
            r_graph.positions, tree, r_graph.ase_cell, r_graph.ase_pbc
        )
        if r_graph.is_periodic
        else np.asarray(r_graph.positions, dtype=float)
    )
    if isinstance(atoms, SysGraph):
        use_pbc = bool(atoms.is_periodic)
        host_cell: Any = atoms.ase_cell if use_pbc else None
        host_pbc: Any = atoms.ase_pbc if use_pbc else False
    else:
        use_pbc = bool(np.any(np.asarray(atoms.pbc, dtype=bool)))
        host_cell = atoms.cell
        host_pbc = atoms.pbc
    pos_all = np.asarray(atoms.positions, dtype=float)

    rmsds = np.empty(len(rows), dtype=float)
    for i, row in enumerate(rows):
        pos_sys = (
            _unwrap_coords_along_tree(pos_all[row], tree, host_cell, host_pbc)
            if use_pbc
            else pos_all[row]
        )
        _, _, rmsd_val = kabsch(A=pos_r, B=pos_sys)
        rmsds[i] = float(rmsd_val)

    eff_mode = (
        "random"
        if (select_mode == "min_rmsd" and rng is not None)
        else select_mode
    )
    if eff_mode == "min_rmsd":
        return rows[int(np.argmin(rmsds))]

    site_best: dict[bytes, tuple[float, int]] = {}
    sorted_rows = np.sort(rows, axis=1)
    for i in range(len(rows)):
        key = sorted_rows[i].tobytes()
        cur = site_best.get(key)
        r_i = float(rmsds[i])
        if cur is None or r_i < cur[0]:
            site_best[key] = (r_i, i)

    site_entries = list(site_best.values())
    if eff_mode == "first" or len(site_entries) == 1:
        return rows[site_entries[0][1]]

    min_r = min(r for r, _ in site_entries)
    tol_r = max(1e-2, 0.05 * min_r)
    valid_idxs = [idx for r, idx in site_entries if r <= min_r + tol_r]
    if len(valid_idxs) == 1:
        return rows[valid_idxs[0]]
    if rng is None:
        return rows[valid_idxs[int(np.random.randint(0, len(valid_idxs)))]]
    gen = (
        rng
        if isinstance(rng, np.random.Generator)
        else np.random.default_rng(rng)
    )
    return rows[valid_idxs[int(gen.integers(0, len(valid_idxs)))]]


def select_match_row_for_apply(
    r_graph: SysGraph,
    host: Atoms | SysGraph,
    match_mode: np.ndarray,
    *,
    select_mode: Literal["min_rmsd", "random", "first"] = "random",
    rng: np.random.Generator | int | None = None,
) -> np.ndarray:
    """Normalize ``match_mode`` and return selected 1D ``int32`` row."""
    rows, _ = normalize_match_rows(
        match_mode, n_r=len(r_graph), n_sys=len(host)
    )
    return _select_match_row(
        r_graph, host, rows, select_mode=select_mode, rng=rng
    )


def count_distinct_graph_matches(
    match_mode: np.ndarray,
    moved_r_atoms: set[int] | list[int] | np.ndarray,
    *,
    n_r: int | None = None,
) -> int:
    """Count distinct symmetry-equivalent reaction sites across match rows."""
    arr = np.asarray(match_mode)
    if arr.ndim == 1:
        return 1 if arr.size > 0 else 0
    if arr.ndim != 2 or arr.shape[0] == 0:
        return 0
    moved_arr = np.asarray(
        sorted(set(int(i) for i in moved_r_atoms)), dtype=np.intp
    )
    if moved_arr.size == 0:
        return 1
    if np.any(arr < 0):
        inferred_nr = int(n_r) if n_r is not None else int(np.max(arr)) + 1
        arr, _ = normalize_match_rows(arr, n_r=inferred_nr)
    return max(1, int(count_distinct_sites(arr, active_cols=moved_arr)))


def graph_isomorphism_match(
    system: SysGraph,
    pattern: SysGraph,
) -> np.ndarray | None:
    """Return exact VF2 full-graph isomorphisms from pattern to system."""
    if (
        len(system) != len(pattern)
        or system.nbonds != pattern.nbonds
        or system.hash != pattern.hash
        or not np.array_equal(np.sort(system.numbers), np.sort(pattern.numbers))
    ):
        return None
    isos = system.get_igraph().get_isomorphisms_vf2(
        pattern.get_igraph(),
        color1=system.node_colors.tolist(),
        color2=pattern.node_colors.tolist(),
    )
    return np.asarray(isos, dtype=np.int32) if isos else None


def _sub_rtgp_graphs(
    r: SysGraph,
    t: SysGraph | None,
    g: Gas | None,
    p: SysGraph,
    *,
    nmax: int,
    sub: np.ndarray,
    gas_moved: list[int],
    exclude_energetics: bool = False,
) -> tuple[list[SysGraph | None], np.ndarray]:
    drop_idxs = np.array([], dtype=sub.dtype)
    result: list[SysGraph | None] = []
    for i in [r, t, g, p]:
        if i is None or isinstance(i, Gas):
            result.append(i)
        elif isinstance(i, SysGraph):
            sub_i = (
                np.append(sub, gas_moved)
                if len(i) == nmax
                else np.setdiff1d(sub, gas_moved)
            )
            item = Cluster.select2sysgraph(
                i,
                sub_idxs=sub_i,
                exclude_energetics=exclude_energetics,
            )  # type: ignore
            if not item.is_connected:
                biggest = item.connected_components_biggest
                arr = np.setdiff1d(np.arange(len(item)), biggest)
                drop_idxs = np.append(drop_idxs, sub_i[arr])
            result.append(item)
        else:
            raise TypeError(f"Unknown type: {type(i)}")
    return result, np.setdiff1d(np.unique(drop_idxs), gas_moved)


def simplify_rtgp_graphs(
    r: SysGraph,
    p: SysGraph,
    t: SysGraph | None = None,
    g: Gas | None = None,
    *,
    env_hop: int = 1,
    env_radius: float = 5.0,
    exclude_energetics: bool = False,
) -> tuple[SysGraph, SysGraph | None, Gas | None, SysGraph]:
    """Simplify ``(R, P, T, G)`` graphs without validating frequencies."""
    moved = np.asarray(list(_moved_atoms_by_graph(r=r, p=p, t=t)), dtype=int)
    nmax = max(len(r), len(p))
    nmin = min(len(r), len(p))
    gas_moved = list(range(nmin, nmax))
    moved = np.setdiff1d(moved, gas_moved)
    if len(moved) == 0:
        raise ValueError(
            "Cannot simplify the event: no non-gas atom changes its "
            "bonding between R and P."
        )

    sub1_r = r._get_neighbor_igraph(moved, hop=env_hop)
    sub1_p = p._get_neighbor_igraph(moved, hop=env_hop)
    sub1 = np.setdiff1d(np.append(sub1_r, sub1_p), gas_moved)
    if t is not None:
        sub1_t = t._get_neighbor_igraph(moved, hop=env_hop)
        sub1 = np.setdiff1d(np.append(sub1, sub1_t), gas_moved)

    radius = max(1e-6, float(env_radius))
    if r.is_periodic:
        from graphatoms.geometry.neighbors import mic_pairs_within

        _, j_hit, _ = mic_pairs_within(
            r.positions[moved],
            r.positions,
            cell=r.ase_cell.array,
            pbc=r.ase_pbc,
            cutoff=radius,
        )
        sub = np.unique(j_hit)
    else:
        pos = r.positions[moved, :].reshape(-1, len(moved), 3)
        d = np.linalg.norm(r.positions[:, np.newaxis, :] - pos, axis=-1).min(-1)
        sub = np.argwhere(d < radius).flatten()
    sub = np.unique(np.append(sub1, sub))

    rtgp: list[SysGraph | None] = []
    for _ in range(10):
        rtgp, drop_idxs = _sub_rtgp_graphs(
            r=r,
            t=t,
            g=g,
            p=p,
            nmax=nmax,
            sub=sub,
            gas_moved=gas_moved,
            exclude_energetics=exclude_energetics,
        )
        if len(drop_idxs) == 0:
            break
        sub = np.setdiff1d(sub, drop_idxs)

    r_sub, t_sub, g_sub, p_sub = rtgp
    if not isinstance(r_sub, SysGraph) or not isinstance(p_sub, SysGraph):
        raise ValueError("Simplified R and P must be SysGraph instances.")
    if g_sub is not None and not isinstance(g_sub, Gas):
        raise TypeError(f"Expected Gas for G, got {type(g_sub)}.")
    if t_sub is not None and not isinstance(t_sub, SysGraph):
        raise TypeError(f"Expected SysGraph for T, got {type(t_sub)}.")
    return r_sub, t_sub, g_sub, p_sub
