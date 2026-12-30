import numpy as np
from ase import Atoms
from ase.data import covalent_radii as COV_R
from ase.geometry import find_mic
from scipy.spatial import Voronoi


def _format_pos_key(pos_3d: np.ndarray) -> str:
    """Return a restart-stable 2-decimal key for a 3D coordinate."""
    x, y, z = (round(float(v), 2) + 0.0 for v in pos_3d)
    return f"{x:.2f},{y:.2f},{z:.2f}"


def _key_of_positions(atoms: Atoms, index: int) -> str:
    """Get a hashable & restart-stable key of the `index`-th position."""
    return _format_pos_key(atoms.positions[index])


def _collect_3d_voronoi_edges(
    vor: Voronoi,
    first_set: set[int],
    center_proj: np.ndarray,
) -> list[tuple[int, int]]:
    """Collect 3D ridge edges crossing out of ``first_set`` within 10 A."""
    edges: list[tuple[int, int]] = []
    for ridge in vor.ridge_vertices:
        n_rv = len(ridge)
        if n_rv < 2 or not any(v in first_set for v in ridge):
            continue
        for idx in range(n_rv):
            first = int(ridge[idx])
            second = int(ridge[(idx + 1) % n_rv])
            if first < 0 or second < 0:
                continue
            in1 = first in first_set
            in2 = second in first_set
            if in1 == in2:
                continue
            d = max(
                float(np.linalg.norm(vor.vertices[first] - center_proj)),
                float(np.linalg.norm(vor.vertices[second] - center_proj)),
            )
            if d <= 10.0:
                edges.append((first, second) if in1 else (second, first))
    return edges


def _collect_2d_voronoi_edges(
    vor: Voronoi,
    first_set: set[int],
    center_proj: np.ndarray,
) -> list[tuple[int, int]]:
    """Collect 2D region edges crossing out of ``first_set`` within 10 A."""
    edges: list[tuple[int, int]] = []
    for region in vor.regions:
        if not any(v in first_set for v in region):
            continue
        for idx, first in enumerate(region):
            second = region[idx + 1] if idx < len(region) - 1 else region[0]
            if first < 0 or second < 0:
                continue
            d = max(
                float(np.linalg.norm(vor.vertices[first] - center_proj)),
                float(np.linalg.norm(vor.vertices[second] - center_proj)),
            )
            if d > 10.0:
                continue
            if first in first_set and second not in first_set:
                edges.append((first, second))
            elif first not in first_set and second in first_set:
                edges.append((second, first))
    return edges


def _periodic_local_cloud(
    pos_all: np.ndarray,
    nums_all: np.ndarray,
    index: int,
    cell: np.ndarray,
    pbc: np.ndarray,
    local_cutoff: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Collect all periodic images within ``local_cutoff`` (min 3x3x3 tile)."""
    center_pos = pos_all[int(index)]
    # Determine per-axis tile radius covering local_cutoff (at least 1 on PBC).
    cell_arr = np.asarray(cell, dtype=float)
    vol = abs(float(np.linalg.det(cell_arr)))
    ranges: list[range] = []
    for ax in range(3):
        if not bool(pbc[ax]):
            ranges.append(range(0, 1))
            continue
        other = [j for j in range(3) if j != ax]
        area = float(
            np.linalg.norm(np.cross(cell_arr[other[0]], cell_arr[other[1]]))
        )
        height = vol / area if area > 1e-12 else 0.0
        n_rep = (
            max(1, min(3, int(np.ceil(float(local_cutoff) / height))))
            if height > 1e-6
            else 1
        )
        ranges.append(range(-n_rep, n_rep + 1))

    # First bring all atoms to the MIC nearest image around center_pos so the
    # 3x3x3 periodic shell is centered symmetrically around center_pos.
    rel_mic, _ = find_mic(
        pos_all - center_pos,
        cell_arr,
        pbc=pbc,  # type: ignore[arg-type]
    )
    base_pos = center_pos + np.asarray(rel_mic, dtype=float)

    pts_parts: list[np.ndarray] = []
    nums_parts: list[np.ndarray] = []
    dists_parts: list[np.ndarray] = []
    local_center = -1
    n_seen = 0
    for sx in ranges[0]:
        for sy in ranges[1]:
            for sz in ranges[2]:
                shift = sx * cell_arr[0] + sy * cell_arr[1] + sz * cell_arr[2]
                img = base_pos + shift
                d_img = np.linalg.norm(img - center_pos, axis=1)
                mask = d_img <= float(local_cutoff)
                is_zero_shift = sx == 0 and sy == 0 and sz == 0
                if is_zero_shift:
                    mask[int(index)] = True
                kept = np.flatnonzero(mask)
                if kept.size == 0:
                    continue
                if is_zero_shift:
                    local_center = n_seen + int(
                        np.searchsorted(kept, int(index))
                    )
                pts_parts.append(img[kept])
                nums_parts.append(nums_all[kept])
                dists_parts.append(d_img[kept])
                n_seen += int(kept.size)

    if not pts_parts or local_center < 0:
        return (
            np.empty((0, 3), dtype=float),
            np.empty(0, dtype=int),
            np.empty(0, dtype=float),
            -1,
        )
    return (
        np.vstack(pts_parts),
        np.concatenate(nums_parts),
        np.concatenate(dists_parts),
        local_center,
    )


def get_voronoi_edge_positions(
    atoms: Atoms,
    index: int,
    *,
    select: tuple[bool, bool, bool] = (True, True, True),
    local_cutoff: float = 8.0,
) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """Compute Voronoi-edge ``(key, inter_pos, final_pos)`` in O(local)."""
    n_total = len(atoms)
    if n_total < 4:
        return []
    pos_all = np.asarray(atoms.positions, dtype=float)
    nums_all = np.asarray(atoms.numbers, dtype=int)
    center_pos = pos_all[int(index)]
    pbc = np.asarray(atoms.get_pbc(), dtype=bool)
    use_pbc = bool(np.any(pbc))

    if use_pbc:
        pts_3d, local_nums, local_dists, local_center = _periodic_local_cloud(
            pos_all,
            nums_all,
            int(index),
            np.asarray(atoms.get_cell().array, dtype=float),
            pbc,
            float(local_cutoff),
        )
        if len(pts_3d) < 4 or local_center < 0:
            return []
    elif n_total > 64:
        dists_all = np.linalg.norm(pos_all - center_pos, axis=1)
        keep_mask = dists_all <= float(local_cutoff)
        keep_mask[int(index)] = True
        local_sys_idxs = np.flatnonzero(keep_mask)
        if len(local_sys_idxs) < 4:
            return []
        local_center = int(np.searchsorted(local_sys_idxs, int(index)))
        pts_3d = pos_all[local_sys_idxs]
        local_nums = nums_all[local_sys_idxs]
        local_dists = dists_all[local_sys_idxs]
    else:
        local_center = int(index)
        pts_3d = pos_all.copy()
        local_nums = nums_all
        local_dists = np.linalg.norm(pos_all - center_pos, axis=1)

    sel_arr = np.asarray(select, dtype=bool)
    pts_proj = pts_3d[:, sel_arr]
    if len(pts_proj) <= int(np.count_nonzero(sel_arr)) + 1:
        return []
    try:
        vor = Voronoi(pts_proj)
    except Exception:
        return []

    bond_cut = COV_R[int(nums_all[int(index)])] + COV_R[local_nums] + 0.3
    nbr_1hop = np.flatnonzero(
        (local_dists < bond_cut) & (np.arange(len(local_nums)) != local_center)
    )
    if nbr_1hop.size == 0:
        return []
    nbr_1hop_points = vor.points[np.append(nbr_1hop, [local_center])]
    nbr_1hop_min_point = np.min(nbr_1hop_points, axis=0)
    nbr_1hop_max_point = np.max(nbr_1hop_points, axis=0)
    first_lst = [
        i
        for i in vor.regions[vor.point_region[local_center]]
        if (
            i >= 0
            and np.all(vor.vertices[i] >= nbr_1hop_min_point)
            and np.all(vor.vertices[i] <= nbr_1hop_max_point)
        )
    ]
    if not first_lst:
        return []

    first_set = set(first_lst)
    center_proj = vor.points[local_center]
    lst = (
        _collect_3d_voronoi_edges(vor, first_set, center_proj)
        if int(np.count_nonzero(sel_arr)) >= 3
        else _collect_2d_voronoi_edges(vor, first_set, center_proj)
    )
    specs: list[tuple[str, np.ndarray, np.ndarray]] = []
    seen_keys: set[str] = set()
    for first, second in sorted(set(lst)):
        inter_3d = center_pos.copy()
        final_3d = center_pos.copy()
        inter_3d[sel_arr] = vor.vertices[first]
        final_3d[sel_arr] = vor.vertices[second]
        key = f"{index}-{_format_pos_key(inter_3d)}>{_format_pos_key(final_3d)}"
        if key in seen_keys:
            continue
        seen_keys.add(key)
        specs.append((key, inter_3d, final_3d))
    specs.sort(key=lambda item: item[0])
    return specs


def get_voronoi_lst(
    atoms: Atoms,
    index: int,
    *args,
    select: tuple[bool, bool, bool] = (True, True, True),
    **kwargs,
) -> list[tuple[Atoms, Atoms]]:
    """Get the voronoi list of the i-th atom in the atoms object."""
    specs = get_voronoi_edge_positions(atoms, index, select=select)
    result: list[tuple[Atoms, Atoms]] = []
    for _, inter_3d, final_3d in specs:
        inter_at = atoms.copy()
        final_at = atoms.copy()
        inter_at.positions[index] = inter_3d
        final_at.positions[index] = final_3d
        result.append((inter_at, final_at))
    return result


def get_voronoi_candidates(
    atoms: Atoms,
    index: int,
    *,
    select: tuple[bool, bool, bool] = (True, True, True),
) -> list[tuple[str, Atoms, Atoms]]:
    """Get the NEB candidates around the `index`-th atom."""
    specs = get_voronoi_edge_positions(atoms, index, select=select)
    candidates: list[tuple[str, Atoms, Atoms]] = []
    for key, inter_3d, final_3d in specs:
        inter_at = atoms.copy()
        final_at = atoms.copy()
        inter_at.positions[index] = inter_3d
        final_at.positions[index] = final_3d
        candidates.append((key, inter_at, final_at))
    return candidates


if __name__ == "__main__":
    from pathlib import Path

    from ase.cluster.octahedron import Octahedron
    from ase.io.animation import write_animation
    from ase.visualize import view  # type: ignore  # noqa: F401

    from graphatoms.system import SysGraph  # type: ignore  # noqa: F401

    atoms = Octahedron("Cu", 8)
    del atoms[atoms.positions[:, 2] > 0.1]
    del atoms[atoms.positions[:, 2] < -0.1]
    i, z_select = 28, False
    i, z_select = 22, False
    atoms.numbers[i] = 79

    this_dir = Path(__file__).parent
    fpath = this_dir / "../../../tests/data/for-match/adsorption/Pd58CO.npz"
    sys = SysGraph.read_npz(fpath.as_posix())  # type: ignore
    atoms = sys.to_ase()
    i, z_select = 58, True

    lst, _lst = [], get_voronoi_lst(atoms, i, select=(True, True, z_select))
    for item in _lst:
        item = [atoms.copy(), *item]
        assert len(item) == 3
        for image in item:
            image.numbers[image.positions[:, 2] >= 0.1] = 2
            print(len(lst), image.positions[i])
            lst.append(image)
    view(lst)
    fname = this_dir / "../../../examples/aseqhull/aseqhull.gif"
    write_animation(fname, lst, save_parameters={"fps": 3})
