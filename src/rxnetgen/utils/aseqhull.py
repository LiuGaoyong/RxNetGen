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
        rel_all, dists_all = find_mic(
            pos_all - center_pos,
            atoms.get_cell(),
            pbc=pbc,  # type: ignore[arg-type]
        )
        unwrapped_all = center_pos + rel_all
    else:
        unwrapped_all = pos_all
        dists_all = np.linalg.norm(pos_all - center_pos, axis=1)

    if use_pbc or n_total > 64:
        keep_mask = dists_all <= float(local_cutoff)
        keep_mask[int(index)] = True
        local_sys_idxs = np.flatnonzero(keep_mask)
        if len(local_sys_idxs) < 4:
            return []
        local_center = int(np.searchsorted(local_sys_idxs, int(index)))
        pts_3d = unwrapped_all[local_sys_idxs]
        local_nums = nums_all[local_sys_idxs]
        local_dists = dists_all[local_sys_idxs]
    else:
        local_center = int(index)
        pts_3d = unwrapped_all.copy()
        local_nums = nums_all
        local_dists = dists_all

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
    for k, (first, second) in enumerate(sorted(set(lst))):
        inter_3d = center_pos.copy()
        final_3d = center_pos.copy()
        inter_3d[sel_arr] = vor.vertices[first]
        final_3d[sel_arr] = vor.vertices[second]
        key = (
            f"{index}-{k}-{_format_pos_key(inter_3d)}>"
            f"{_format_pos_key(final_3d)}"
        )
        specs.append((key, inter_3d, final_3d))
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
