"""Compact match-row normalization, site selection, and graph simplification."""

from __future__ import annotations

from collections import OrderedDict
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from ase import Atoms
from ase.geometry import find_mic
from graphatoms.system import Cluster, Gas, SysGraph
from graphatoms.system.bonds import count_distinct_sites
from graphatoms.utils.bytestool import hash_string

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    import igraph

__all__ = [
    "_moved_atoms_by_graph",
    "_orthogonal_rmsd",
    "_orthogonal_rmsd_batch",
    "_pattern_spanning_edges",
    "_select_match_row",
    "_unwrap_coords_along_tree",
    "_unwrap_coords_batch_along_tree",
    "compute_event_hash",
    "count_distinct_graph_matches",
    "count_distinct_reaction_pathways",
    "count_distinct_reaction_pathways_from_gens",
    "graph_isomorphism_match",
    "moved_reactant_atoms",
    "normalize_match_row",
    "normalize_match_rows",
    "partition_reaction_pathway_cosets",
    "partition_rows_by_aut_gens",
    "reaction_automorphism_generators",
    "reaction_automorphism_order",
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
            diff = p.positions[:n_common] - r.positions[:n_common]
            if r.is_periodic:
                _, disp = find_mic(
                    diff,
                    r.ase_cell,
                    pbc=r.ase_pbc,  # type: ignore[arg-type]
                )
            else:
                disp = np.linalg.norm(diff, axis=1)
            moved = {int(i) for i in np.flatnonzero(disp >= min_distance)}
    return moved if moved else set(range(n_r))


_AUT_GENS_CACHE: OrderedDict[
    tuple[str, str, str, str], tuple[tuple[int, ...], ...]
] = OrderedDict()
_AUT_GENS_CACHE_MAX = 2048


def _build_joint_reaction_graph(
    r: SysGraph,
    p: SysGraph,
    t: SysGraph | None = None,
) -> tuple[Any, list[int], int]:
    """Build edge-subdivided joint ``(R, T, P)`` graph and vertex colors."""
    import igraph

    n_r = len(r)
    n_p = len(p)
    n_tot = max(n_r, n_p)
    if t is not None:
        n_tot = max(n_tot, len(t))

    r_cols = np.asarray(r.node_colors, dtype=int)
    p_cols = np.asarray(p.node_colors, dtype=int)
    t_cols = np.asarray(t.node_colors, dtype=int) if t is not None else None
    r_nums = np.asarray(r.numbers, dtype=int)
    p_nums = np.asarray(p.numbers, dtype=int)
    t_nums = np.asarray(t.numbers, dtype=int) if t is not None else None

    # If no bond changes exist (purely geometric rearrangement / distortion),
    # distinguish geometrically moved atoms in vertex coloring so Aut(R->T->P)
    # breaks symmetry along the displaced coordinates.
    geom_moved: set[int] = set()
    if len(_moved_atoms_by_graph(r=r, p=p, t=t)) == 0:
        n_common = min(n_r, n_p)
        if n_common > 0:
            diff_rp = np.asarray(p.positions[:n_common], dtype=float) - (
                np.asarray(r.positions[:n_common], dtype=float)
            )
            if r.is_periodic:
                _, d_rp = find_mic(
                    diff_rp,
                    r.ase_cell,
                    pbc=r.ase_pbc,  # type: ignore[arg-type]
                )
            else:
                d_rp = np.linalg.norm(diff_rp, axis=1)
            geom_moved.update(int(i) for i in np.flatnonzero(d_rp >= 0.05))
        if t is not None and min(n_r, len(t)) > 0:
            nc_t = min(n_r, len(t))
            diff_rt = np.asarray(t.positions[:nc_t], dtype=float) - (
                np.asarray(r.positions[:nc_t], dtype=float)
            )
            if r.is_periodic:
                _, d_rt = find_mic(
                    diff_rt,
                    r.ase_cell,
                    pbc=r.ase_pbc,  # type: ignore[arg-type]
                )
            else:
                d_rt = np.linalg.norm(diff_rt, axis=1)
            geom_moved.update(int(i) for i in np.flatnonzero(d_rt >= 0.05))

    atom_palette: dict[tuple[int, int, int, int, int], int] = {}
    atom_colors: list[int] = []
    for i in range(n_tot):
        z_i = (
            int(r_nums[i])
            if i < n_r
            else (
                int(p_nums[i])
                if i < n_p
                else (int(t_nums[i]) if t_nums is not None else 0)
            )
        )
        cr = int(r_cols[i]) if i < n_r else -1
        cp = int(p_cols[i]) if i < n_p else -1
        ct = int(t_cols[i]) if t_cols is not None and i < len(t_cols) else -1
        gm = 1 if i in geom_moved else 0
        key = (z_i, cr, cp, ct, gm)
        cid = atom_palette.get(key)
        if cid is None:
            cid = len(atom_palette)
            atom_palette[key] = cid
        atom_colors.append(cid)

    edge_masks: dict[tuple[int, int], int] = {}
    for bit, graph in ((1, r), (2, p), (4, t)):
        if graph is None:
            continue
        pair = getattr(graph, "pair", None)
        if pair is None or len(pair) == 0:
            continue
        for raw_u, raw_v in np.asarray(pair, dtype=int):
            u, v = int(raw_u), int(raw_v)
            if u == v:
                continue
            e = (u, v) if u < v else (v, u)
            edge_masks[e] = edge_masks.get(e, 0) | bit

    base_edge_color = len(atom_palette) + 1
    edges_sub: list[tuple[int, int]] = []
    colors = list(atom_colors)
    next_vid = n_tot
    for (u, v), mask in sorted(edge_masks.items()):
        edges_sub.append((u, next_vid))
        edges_sub.append((next_vid, v))
        colors.append(base_edge_color + mask)
        next_vid += 1

    g_joint = igraph.Graph(n=next_vid, edges=edges_sub, directed=False)
    return g_joint, colors, n_r


def reaction_automorphism_generators(
    r: SysGraph,
    p: SysGraph,
    t: SysGraph | None = None,
    g: Gas | None = None,
) -> list[np.ndarray]:
    """Return BLISS generators of ``Aut(R->T->P)`` on ``V(R)``."""
    cache_key = (
        str(r.hash),
        str(p.hash),
        str(t.hash) if t is not None else "",
        str(g.hash) if g is not None else "",
    )
    cached = _AUT_GENS_CACHE.get(cache_key)
    if cached is not None:
        _AUT_GENS_CACHE.move_to_end(cache_key)
        return [np.asarray(perm, dtype=np.int32) for perm in cached]

    g_joint, colors, n_r = _build_joint_reaction_graph(r, p, t)
    raw_gens = g_joint.automorphism_group(color=colors, sh="fl")
    ident = tuple(range(n_r))
    seen: set[tuple[int, ...]] = set()
    kept: list[tuple[int, ...]] = []
    for gen in raw_gens:
        proj = tuple(int(gen[i]) for i in range(n_r))
        if proj != ident and proj not in seen:
            seen.add(proj)
            kept.append(proj)

    kept_tup = tuple(kept)
    _AUT_GENS_CACHE[cache_key] = kept_tup
    while len(_AUT_GENS_CACHE) > _AUT_GENS_CACHE_MAX:
        _AUT_GENS_CACHE.popitem(last=False)
    return [np.asarray(perm, dtype=np.int32) for perm in kept_tup]


def _compose_perm(p1: tuple[int, ...], p2: tuple[int, ...]) -> tuple[int, ...]:
    """Return composition ``p1 o p2`` (i.e. ``i -> p1[p2[i]]``)."""
    return tuple(p1[p2[i]] for i in range(len(p1)))


def _invert_perm(p: tuple[int, ...]) -> tuple[int, ...]:
    """Return inverse permutation of ``p``."""
    inv = [0] * len(p)
    for i, target in enumerate(p):
        inv[target] = i
    return tuple(inv)


def _schreier_sims_order(gens: list[tuple[int, ...]], n: int) -> int:
    """Compute exact order of a finite permutation group via Schreier-Sims."""
    if not gens or n <= 1:
        return 1
    ident = tuple(range(n))
    cur_gens = [g for g in gens if g != ident]
    if not cur_gens:
        return 1

    # Pick first moved point as base point.
    base = next(
        (i for i in range(n) if any(g[i] != i for g in cur_gens)),
        None,
    )
    if base is None:
        return 1

    # BFS orbit of ``base`` with Schreier transversals u[pt] mapping base -> pt.
    transversal: dict[int, tuple[int, ...]] = {base: ident}
    queue = [base]
    while queue:
        pt = queue.pop()
        u_pt = transversal[pt]
        for g in cur_gens:
            nxt = g[pt]
            if nxt not in transversal:
                transversal[nxt] = _compose_perm(g, u_pt)
                queue.append(nxt)

    # Schreier generators for the point stabilizer of ``base``.
    stab_set: set[tuple[int, ...]] = set()
    for pt, u_pt in transversal.items():
        for g in cur_gens:
            g_u = _compose_perm(g, u_pt)
            u_nxt = transversal[g[pt]]
            sch = _compose_perm(_invert_perm(u_nxt), g_u)
            if sch != ident:
                stab_set.add(sch)

    # Prune redundant Schreier generators via Sims filter (at most n*(n-1)/2).
    table: dict[tuple[int, int], tuple[int, ...]] = {}
    pruned: list[tuple[int, ...]] = []
    for perm in stab_set:
        cur = perm
        for idx in range(n):
            img = cur[idx]
            if img != idx:
                key = (idx, img)
                existing = table.get(key)
                if existing is None:
                    table[key] = cur
                    pruned.append(cur)
                    break
                cur = _compose_perm(_invert_perm(existing), cur)

    return len(transversal) * _schreier_sims_order(pruned, n)


def reaction_automorphism_order(
    r: SysGraph,
    p: SysGraph,
    t: SysGraph | None = None,
    g: Gas | None = None,
) -> int:
    """Return exact order ``|Aut(R -> T -> P)|`` projected onto ``V(R)``."""
    gens = reaction_automorphism_generators(r, p, t=t, g=g)
    if not gens:
        return 1
    return _schreier_sims_order(
        [tuple(int(v) for v in perm.tolist()) for perm in gens],
        len(r),
    )


def partition_rows_by_aut_gens(
    rows: np.ndarray,
    gens: Sequence[np.ndarray],
) -> list[list[int]]:
    """Partition match rows into right cosets generated by ``gens``."""
    m = len(rows)
    if m == 0:
        return []
    if m == 1:
        return [[0]]

    if not gens:
        # Deduplicate exact identical rows if any.
        seen_rows: dict[tuple[int, ...], list[int]] = {}
        for i in range(m):
            key = tuple(int(v) for v in rows[i].tolist())
            seen_rows.setdefault(key, []).append(i)
        return list(seen_rows.values())

    # Right cosets preserve the unordered set of matched system atoms.
    buckets: dict[bytes, list[int]] = {}
    sorted_rows = np.sort(rows, axis=1)
    for i in range(m):
        buckets.setdefault(sorted_rows[i].tobytes(), []).append(i)

    cosets: list[list[int]] = []
    for bucket in buckets.values():
        if len(bucket) == 1:
            cosets.append(bucket)
            continue
        tuple_to_idxs: dict[tuple[int, ...], list[int]] = {}
        for i in bucket:
            key = tuple(int(v) for v in rows[i].tolist())
            tuple_to_idxs.setdefault(key, []).append(i)
        visited: set[tuple[int, ...]] = set()
        for start_key in tuple_to_idxs:
            if start_key in visited:
                continue
            orbit_keys: list[tuple[int, ...]] = [start_key]
            visited.add(start_key)
            q_idx = 0
            while q_idx < len(orbit_keys):
                cur_key = orbit_keys[q_idx]
                q_idx += 1
                for gen in gens:
                    nxt_key = tuple(cur_key[int(j)] for j in gen)
                    if nxt_key not in visited and nxt_key in tuple_to_idxs:
                        visited.add(nxt_key)
                        orbit_keys.append(nxt_key)
            comp: list[int] = []
            for k in orbit_keys:
                comp.extend(tuple_to_idxs[k])
            cosets.append(comp)
    return cosets


def partition_reaction_pathway_cosets(
    rows: np.ndarray,
    r: SysGraph,
    p: SysGraph,
    t: SysGraph | None = None,
    g: Gas | None = None,
) -> list[list[int]]:
    """Partition match rows into right cosets of ``Aut_R(R -> T -> P)``."""
    m = len(rows)
    if m == 0:
        return []
    if m == 1:
        return [[0]]
    gens = reaction_automorphism_generators(r, p, t=t, g=g)
    return partition_rows_by_aut_gens(rows, gens)


def count_distinct_reaction_pathways_from_gens(
    match_mode: np.ndarray,
    n_r: int,
    gens: Sequence[np.ndarray],
) -> int:
    """Count distinct reaction pathways from precomputed ``Aut_R`` gens."""
    arr = np.asarray(match_mode)
    if arr.ndim == 1:
        return 1 if arr.size > 0 else 0
    if arr.ndim != 2 or arr.shape[0] == 0:
        return 0
    rows, _ = normalize_match_rows(arr, n_r=int(n_r))
    if len(rows) == 0:
        return 0
    return max(1, len(partition_rows_by_aut_gens(rows, gens)))


def count_distinct_reaction_pathways(
    match_mode: np.ndarray,
    r: SysGraph,
    p: SysGraph,
    t: SysGraph | None = None,
    g: Gas | None = None,
) -> int:
    """Count distinct reaction pathways ``M_R / |Aut_R(R -> T -> P)|``."""
    arr = np.asarray(match_mode)
    if arr.ndim == 1:
        return 1 if arr.size > 0 else 0
    if arr.ndim != 2 or arr.shape[0] == 0:
        return 0
    rows, _ = normalize_match_rows(arr, n_r=len(r))
    if len(rows) == 0:
        return 0
    return max(
        1,
        len(partition_reaction_pathway_cosets(rows, r=r, p=p, t=t, g=g)),
    )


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
                edges.append((0 if (p_i < 0 or p_i == v_i) else p_i, v_i))
    return edges


def _mic_displacements(
    diff: np.ndarray,
    cell: Any,
    pbc_arr: np.ndarray,
) -> np.ndarray:
    """Apply exact MIC to ``diff`` using fast ``arrayff.neighbors``."""
    cell_arr = np.asarray(
        cell.array if hasattr(cell, "array") else cell, dtype=float
    )
    if cell_arr.shape == (3, 3) and abs(float(np.linalg.det(cell_arr))) > 1e-12:
        from arrayff.neighbors import displacements_mic

        return np.asarray(
            displacements_mic(diff, cell_arr, pbc_arr), dtype=float
        )
    delta, _ = find_mic(diff, cell, pbc=pbc_arr)  # type: ignore[arg-type]
    return np.asarray(delta, dtype=float)


def _unwrap_coords_along_tree(
    coords: np.ndarray,
    tree: list[tuple[int, int]],
    cell: Any,
    pbc: np.ndarray | Sequence[bool] | bool,
) -> np.ndarray:
    """Unwrap ``(k, 3)`` coordinates into one contiguous MIC frame."""
    pbc_arr = np.asarray(pbc, dtype=bool)
    if len(coords) <= 1 or not bool(np.any(pbc_arr)) or not tree:
        return np.asarray(coords, dtype=float)
    out = np.array(coords, dtype=float, copy=True)
    for parent, child in tree:
        delta = _mic_displacements(out[child] - out[parent], cell, pbc_arr)
        out[child] = out[parent] + delta
    return out


def _unwrap_coords_batch_along_tree(
    coords_batch: np.ndarray,
    tree: list[tuple[int, int]],
    cell: Any,
    pbc: np.ndarray | Sequence[bool] | bool,
) -> np.ndarray:
    """Vectorized MIC unwrapping for ``(M, k, 3)`` coordinate batches."""
    arr = np.asarray(coords_batch, dtype=float)
    pbc_arr = np.asarray(pbc, dtype=bool)
    if (
        arr.ndim != 3
        or arr.shape[0] == 0
        or arr.shape[1] <= 1
        or not bool(np.any(pbc_arr))
        or not tree
    ):
        return arr
    out = np.array(arr, dtype=float, copy=True)
    for parent, child in tree:
        delta = _mic_displacements(
            out[:, child] - out[:, parent], cell, pbc_arr
        )
        out[:, child] = out[:, parent] + delta
    return out


def _orthogonal_rmsd_batch(
    pos_r: np.ndarray,
    pos_batch: np.ndarray,
    *,
    allow_reflection: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Return batched ``(M, 3, 3)`` rotations and ``(M,)`` RMSDs."""
    m = int(pos_batch.shape[0])
    if m == 0:
        return np.empty((0, 3, 3), dtype=float), np.empty(0, dtype=float)
    if len(pos_r) == 0:
        return (
            np.broadcast_to(np.eye(3, dtype=float), (m, 3, 3)).copy(),
            np.zeros(m, dtype=float),
        )
    a_c = pos_r - np.mean(pos_r, axis=0)
    b_c = pos_batch - np.mean(pos_batch, axis=1, keepdims=True)
    cov = np.einsum("mni,nj->mij", b_c, a_c)
    u, _, vt = np.linalg.svd(cov)
    rot = np.matmul(np.swapaxes(vt, 1, 2), np.swapaxes(u, 1, 2))
    if not allow_reflection:
        neg = np.linalg.det(rot) < 0.0
        if bool(np.any(neg)):
            vt_adj = vt[neg].copy()
            vt_adj[:, -1, :] *= -1.0
            rot[neg] = np.matmul(
                np.swapaxes(vt_adj, 1, 2), np.swapaxes(u[neg], 1, 2)
            )
    aligned = np.einsum("mni,mji->mnj", b_c, rot)
    residual = a_c[None, :, :] - aligned
    rmsds = np.sqrt(
        np.mean(np.einsum("mni,mni->mn", residual, residual), axis=1)
    )
    return rot, rmsds


def _orthogonal_rmsd(
    pos_r: np.ndarray,
    pos_sys: np.ndarray,
    *,
    allow_reflection: bool = True,
) -> tuple[np.ndarray, float]:
    """Return optimal ``R`` (``O(3)`` or ``SO(3)``) and RMSD aligning B -> A.

    Because every Born-Oppenheimer / MLIP PES is parity-invariant (``O(3)``),
    allowing improper orthogonal reflections (e.g. ``C_3v`` mirror planes on
    fcc(111)) aligns mirror-equivalent reaction pathways with zero RMSD and
    preserves exact 2D isotropy and microscopic reversibility.
    """
    if len(pos_r) == 0:
        return np.eye(3, dtype=float), 0.0
    a_c = pos_r - np.mean(pos_r, axis=0)
    b_c = pos_sys - np.mean(pos_sys, axis=0)
    u, _, vt = np.linalg.svd(b_c.T @ a_c)
    rot_mat = vt.T @ u.T
    if (not allow_reflection) and np.linalg.det(rot_mat) < 0.0:
        vt_adj = vt.copy()
        vt_adj[-1, :] *= -1.0
        rot_mat = vt_adj.T @ u.T
    residual = a_c - b_c @ rot_mat.T
    rmsd = float(np.sqrt(np.mean(np.einsum("ij,ij->i", residual, residual))))
    return rot_mat, rmsd


def _coset_min_sig(rows: np.ndarray, idxs: Sequence[int]) -> str:
    """Return canonical minimum-tuple signature for ``rows[idxs]``."""
    min_tup = min(tuple(int(x) for x in rows[i].tolist()) for i in idxs)
    return ",".join(str(x) for x in min_tup)


def _sample_site_entry(
    rows: np.ndarray,
    site_entries: list[tuple[float, int, str]],
    *,
    rng: np.random.Generator | int | None,
    tolerance: float | None,
    site_weights: Mapping[str, float] | None,
    default_site_weight: float,
) -> np.ndarray:
    """Sample one site representative row uniformly or rate-weighted."""
    gen = (
        rng
        if isinstance(rng, np.random.Generator)
        else (np.random.default_rng(rng) if rng is not None else None)
    )
    min_r = min(r for r, _, _ in site_entries)
    rmsd_cap = min_r + max(1e-2, 0.05 * min_r)
    if tolerance is not None and float(tolerance) > 0.0:
        rmsd_cap = max(rmsd_cap, float(tolerance) + 1e-6)

    if site_weights is not None:
        weights = np.asarray(
            [
                max(0.0, float(site_weights[sig]))
                if sig in site_weights
                else (
                    max(0.0, float(default_site_weight))
                    if r <= rmsd_cap
                    else 0.0
                )
                for r, _, sig in site_entries
            ],
            dtype=float,
        )
        w_sum = float(np.sum(weights))
        if np.isfinite(w_sum) and w_sum > 0.0:
            probs = weights / w_sum
            u = (
                float(np.random.random())
                if gen is None
                else float(gen.random())
            )
            pick = int(
                min(
                    np.searchsorted(np.cumsum(probs), u, side="right"),
                    len(site_entries) - 1,
                )
            )
            return rows[site_entries[pick][1]]

    valid_idxs = [idx for r, idx, _ in site_entries if r <= rmsd_cap]
    if not valid_idxs:
        valid_idxs = [site_entries[0][1]]
    if len(valid_idxs) == 1:
        return rows[valid_idxs[0]]
    if gen is None:
        return rows[valid_idxs[int(np.random.randint(0, len(valid_idxs)))]]
    return rows[valid_idxs[int(gen.integers(0, len(valid_idxs)))]]


def _select_match_row(
    r_graph: SysGraph,
    atoms: Atoms | SysGraph,
    rows: np.ndarray,
    *,
    select_mode: Literal["min_rmsd", "random", "first"] = "min_rmsd",
    rng: np.random.Generator | int | None = None,
    p_graph: SysGraph | None = None,
    t_graph: SysGraph | None = None,
    g_graph: Gas | None = None,
    allow_reflection: bool = True,
    aut_gens: Sequence[np.ndarray] | None = None,
    tolerance: float | None = None,
    site_weights: Mapping[str, float] | None = None,
    default_site_weight: float = 1.0,
) -> np.ndarray:
    """Select one match row in O(M * n_r) without cloning ``Atoms``.

    When ``p_graph`` or ``aut_gens`` is supplied and ``select_mode='random'``,
    samples across distinct reaction-pathway right cosets of
    ``Aut_R(R -> T -> P)`` (uniformly or weighted by ``site_weights``) rather
    than collapsing all orientations on the same unordered atom set,
    preserving 2D isotropy and microscopic reversibility.
    """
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
    pos_batch = pos_all[rows]
    if use_pbc:
        pos_batch = _unwrap_coords_batch_along_tree(
            pos_batch, tree, host_cell, host_pbc
        )
    _, rmsds = _orthogonal_rmsd_batch(
        pos_r, pos_batch, allow_reflection=allow_reflection
    )

    eff_mode = (
        "random"
        if (select_mode == "min_rmsd" and rng is not None)
        else select_mode
    )
    if eff_mode == "min_rmsd" and site_weights is None:
        return rows[int(np.argmin(rmsds))]

    need_sig = site_weights is not None
    site_entries: list[tuple[float, int, str]] = []
    cosets: list[list[int]] | None = None
    if aut_gens is not None:
        cosets = partition_rows_by_aut_gens(rows, aut_gens)
    elif p_graph is not None:
        cosets = partition_reaction_pathway_cosets(
            rows,
            r=r_graph,
            p=p_graph,
            t=t_graph,
            g=g_graph,
        )
    if cosets is not None:
        for comp in cosets:
            best_i = min(comp, key=lambda idx: float(rmsds[idx]))
            sig = _coset_min_sig(rows, comp) if need_sig else ""
            site_entries.append((float(rmsds[best_i]), best_i, sig))
    else:
        site_best: dict[bytes, tuple[float, int, list[int]]] = {}
        sorted_rows = np.sort(rows, axis=1)
        for i in range(len(rows)):
            key = sorted_rows[i].tobytes()
            cur = site_best.get(key)
            r_i = float(rmsds[i])
            if cur is None:
                site_best[key] = (r_i, i, [i])
            else:
                cur[2].append(i)
                if r_i < cur[0]:
                    site_best[key] = (r_i, i, cur[2])
        for r_val, best_i, idxs in site_best.values():
            sig = _coset_min_sig(rows, idxs) if need_sig else ""
            site_entries.append((r_val, best_i, sig))

    if eff_mode == "first" or len(site_entries) == 1:
        return rows[site_entries[0][1]]

    return _sample_site_entry(
        rows,
        site_entries,
        rng=rng,
        tolerance=tolerance,
        site_weights=site_weights,
        default_site_weight=default_site_weight,
    )


def select_match_row_for_apply(
    r_graph: SysGraph,
    host: Atoms | SysGraph,
    match_mode: np.ndarray,
    *,
    select_mode: Literal["min_rmsd", "random", "first"] = "random",
    rng: np.random.Generator | int | None = None,
    p_graph: SysGraph | None = None,
    t_graph: SysGraph | None = None,
    g_graph: Gas | None = None,
    aut_gens: Sequence[np.ndarray] | None = None,
    tolerance: float | None = None,
    site_weights: Mapping[str, float] | None = None,
    default_site_weight: float = 1.0,
) -> np.ndarray:
    """Normalize ``match_mode`` and return selected 1D ``int32`` row."""
    rows, _ = normalize_match_rows(
        match_mode, n_r=len(r_graph), n_sys=len(host)
    )
    return _select_match_row(
        r_graph,
        host,
        rows,
        select_mode=select_mode,
        rng=rng,
        p_graph=p_graph,
        t_graph=t_graph,
        g_graph=g_graph,
        aut_gens=aut_gens,
        tolerance=tolerance,
        site_weights=site_weights,
        default_site_weight=default_site_weight,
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

    sub1_r = r.get_neighbors(moved, hop=env_hop)
    sub1_p = p.get_neighbors(moved, hop=env_hop)
    sub1 = np.setdiff1d(np.append(sub1_r, sub1_p), gas_moved)
    if t is not None:
        sub1_t = t.get_neighbors(moved, hop=env_hop)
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
