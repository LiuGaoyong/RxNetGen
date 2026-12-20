"""Layered deterministic local seed bank (L0-L3) for dimer searches.

Implements the P2 seed-generation design from ``roundtable-event-search.md``:

* **L0 (Hessian soft modes)**: lowest positive vibrational modes of the
  optimized reactant cluster (cached in ``scheduler.npz``), expanded over
  ``+/-`` directions.  Gracefully skipped when absent (e.g. legacy restarts).
* **L1 (Local structured primitives)**: single-atom Fibonacci sphere directions
  on core/adsorbate atoms plus bond-stretch and concerted-pair modes on free
  bonds incident to the active core, rotated deterministically per cluster.
* **L2 (Local low-dimensional scrambled Sobol QMC)**: Owen-scrambled Sobol
  sampling on the nearest ``m <= 5`` active free atoms (``d_eff <= 15``) with
  a per-batch random orthogonal rotation.
* **L3 (Masked Gaussian fallback)**: periodic full-``3N_free`` Gaussian slots
  interleaved in every batch (controlled by ``gauss_ratio``) so collective
  rearrangements always retain nonzero discovery probability.
"""

from __future__ import annotations

from collections import OrderedDict
import hashlib
from typing import TYPE_CHECKING

import numpy as np
from ase.geometry import find_mic
from graphatoms.system import SysGraph

if TYPE_CHECKING:
    from rxnetgen.network._attempt import AttemptSpec

__all__ = [
    "extract_soft_modes",
    "generate_local_bank_displacement",
]


def _stable_seed(*parts: object) -> int:
    payload = ":".join(str(p) for p in parts).encode("utf-8")
    digest = hashlib.blake2b(payload, digest_size=8).digest()
    return int.from_bytes(digest, "little") & 0x7FFFFFFF


def _canonicalize_sign(vec: np.ndarray) -> np.ndarray:
    """Ensure the first significant component of ``vec`` is positive."""
    v = np.asarray(vec, dtype=float).reshape(-1)
    nz = np.flatnonzero(np.abs(v) > 1e-8)
    if len(nz) > 0 and v[nz[0]] < 0.0:
        return -v
    return v


def _random_orthogonal(dim: int, rng: np.random.Generator) -> np.ndarray:
    """Draw a deterministic random orthogonal matrix via QR factorization."""
    if dim <= 1:
        return np.ones((dim, dim), dtype=float)
    mat = rng.normal(size=(dim, dim))
    q, r = np.linalg.qr(mat)
    diag = np.sign(np.diag(r))
    diag[diag == 0.0] = 1.0
    return q * diag


def _fibonacci_sphere(n_points: int) -> np.ndarray:
    """Return ``n_points`` quasi-uniform unit vectors on the unit sphere."""
    if n_points <= 0:
        return np.zeros((0, 3), dtype=float)
    if n_points == 1:
        return np.array([[0.0, 0.0, 1.0]], dtype=float)
    golden = np.pi * (3.0 - np.sqrt(5.0))
    idx = np.arange(n_points, dtype=float)
    y = 1.0 - (idx / float(n_points - 1)) * 2.0
    radius = np.sqrt(np.maximum(0.0, 1.0 - y * y))
    theta = golden * idx
    x = np.cos(theta) * radius
    z = np.sin(theta) * radius
    pts = np.stack([x, y, z], axis=1)
    norms = np.linalg.norm(pts, axis=1, keepdims=True)
    return np.divide(pts, norms, out=np.zeros_like(pts), where=norms > 0.0)


def extract_soft_modes(
    graph: SysGraph,
    frequencies: np.ndarray,
    modes: np.ndarray,
    *,
    mask: np.ndarray | None = None,
    max_modes: int = 8,
    fqmin: float = 10.0,
) -> np.ndarray | None:
    """Extract normalized low-frequency positive modes projected onto ``mask``.

    Returns an array of shape ``(K, 3 * n_free)`` with ``K <= max_modes``, or
    ``None`` when no valid positive modes exist.
    """
    if max_modes <= 0:
        return None
    if mask is None:
        from rxnetgen.network._attempt import compute_dimer_mask

        mask = compute_dimer_mask(graph)
    mask_arr = np.asarray(mask, dtype=bool)
    n_free = int(np.count_nonzero(mask_arr))
    if n_free == 0:
        return None

    freq_arr = np.asarray(frequencies, dtype=float).reshape(-1)
    modes_arr = np.asarray(modes, dtype=float)
    if modes_arr.ndim != 3 or modes_arr.shape[0] != len(freq_arr):
        return None
    if modes_arr.shape[1] != graph.natoms or modes_arr.shape[2] != 3:
        return None

    order = np.argsort(freq_arr)
    selected: list[np.ndarray] = []
    for idx in order:
        if freq_arr[idx] <= float(fqmin):
            continue
        vec = modes_arr[idx][mask_arr].reshape(-1)
        norm = float(np.linalg.norm(vec))
        if norm <= 1e-6:
            continue
        unit = _canonicalize_sign(vec / norm)
        # Skip nearly duplicate projected modes
        if any(abs(float(np.dot(unit, prev))) > 0.98 for prev in selected):
            continue
        selected.append(unit)
        if len(selected) >= max_modes:
            break
    if not selected:
        return None
    return np.vstack(selected)


def _active_free_atoms(graph: SysGraph, mask: np.ndarray) -> np.ndarray:
    """Return sorted active atoms (core + adsorbate) intersected with mask."""
    free_idx = np.flatnonzero(mask)
    if len(free_idx) == 0:
        return free_idx
    active: set[int] = set()
    if getattr(graph, "idx_core", None) is not None:
        for i in np.asarray(graph.idx_core, dtype=int).reshape(-1):
            if 0 <= i < graph.natoms and mask[i]:
                active.add(int(i))
    is_ads = getattr(graph, "is_adsorbate", None)
    if is_ads is not None:
        for i in np.flatnonzero(np.asarray(is_ads, dtype=bool)):
            if mask[i]:
                active.add(int(i))
    if not active:
        return free_idx
    return np.asarray(sorted(active), dtype=int)


_L1_BANK_CACHE: OrderedDict[tuple[str, int, int, int], list[np.ndarray]] = (
    OrderedDict()
)
_L1_BANK_CACHE_MAX = 256


def _collect_l1_active_bonds(
    graph: SysGraph,
    mask: np.ndarray,
    active_set: set[int],
) -> list[tuple[float, int, int, np.ndarray]]:
    """Collect sorted active bond unit vectors ``(dist, i, j, unit_vec)``."""
    pair = getattr(graph, "pair", None)
    if pair is None or len(pair) == 0:
        return []
    positions = np.asarray(graph.positions, dtype=float)
    use_pbc = bool(getattr(graph, "is_periodic", False))
    cell = graph.ase_cell if use_pbc else None
    pbc = graph.ase_pbc if use_pbc else None
    bonds: list[tuple[float, int, int, np.ndarray]] = []
    seen_pairs: set[tuple[int, int]] = set()
    for raw_i, raw_j in np.asarray(pair, dtype=int):
        i, j = int(raw_i), int(raw_j)
        if i == j or not (mask[i] and mask[j]):
            continue
        if i not in active_set and j not in active_set:
            continue
        edge = (i, j) if i < j else (j, i)
        if edge in seen_pairs:
            continue
        seen_pairs.add(edge)
        delta = positions[edge[1]] - positions[edge[0]]
        if use_pbc:
            delta_mic, dist_arr = find_mic(
                delta,
                cell,
                pbc=pbc,  # type: ignore[arg-type]
            )
            delta = np.asarray(delta_mic, dtype=float).reshape(3)
            dist = float(np.asarray(dist_arr).reshape(-1)[0])
        else:
            dist = float(np.linalg.norm(delta))
        if dist > 1e-6:
            bonds.append((dist, edge[0], edge[1], delta / dist))
    bonds.sort(key=lambda item: (item[0], item[1], item[2]))
    return bonds


def _build_l1_primitives(
    graph: SysGraph,
    mask: np.ndarray,
    *,
    rot_rng: np.random.Generator,
    max_single_atoms: int = 6,
    n_sphere_dirs: int = 6,
    max_bonds: int = 12,
) -> list[np.ndarray]:
    """Build unit-norm L1 structured displacement vectors over ``mask``."""
    free_idx = np.flatnonzero(mask)
    n_free = len(free_idx)
    if n_free == 0:
        return []
    pos_to_slot = {int(a): s for s, a in enumerate(free_idx)}
    active = _active_free_atoms(graph, mask)
    active_set = set(active.tolist())

    rot3 = _random_orthogonal(3, rot_rng)
    sphere_dirs = _fibonacci_sphere(n_sphere_dirs) @ rot3.T

    candidates: list[np.ndarray] = []
    for atom_i in active[:max_single_atoms]:
        slot = pos_to_slot[int(atom_i)]
        for u in sphere_dirs:
            vec = np.zeros((n_free, 3), dtype=float)
            vec[slot] = u
            candidates.append(vec.reshape(-1))

    bonds = _collect_l1_active_bonds(graph, mask, active_set)
    inv_sqrt2 = 1.0 / np.sqrt(2.0)
    for _, i, j, u in bonds[:max_bonds]:
        si, sj = pos_to_slot[i], pos_to_slot[j]
        for sign in (1.0, -1.0):
            v_stretch = np.zeros((n_free, 3), dtype=float)
            v_stretch[si] = -sign * inv_sqrt2 * u
            v_stretch[sj] = sign * inv_sqrt2 * u
            candidates.append(v_stretch.reshape(-1))
        for sign in (1.0, -1.0):
            v_pair = np.zeros((n_free, 3), dtype=float)
            v_pair[si] = sign * inv_sqrt2 * u
            v_pair[sj] = sign * inv_sqrt2 * u
            candidates.append(v_pair.reshape(-1))

    unique: list[np.ndarray] = []
    for vec in candidates:
        norm = float(np.linalg.norm(vec))
        if norm <= 1e-12:
            continue
        unit = vec / norm
        if any(float(np.dot(unit, prev)) > 0.98 for prev in unique):
            continue
        unique.append(unit)
    return unique


def _l2_sobol_direction(
    graph: SysGraph,
    mask: np.ndarray,
    *,
    qmc_idx: int,
    batch_seed: int,
    disp_std: float,
    max_sub_atoms: int = 5,
) -> np.ndarray:
    """Generate one L2 scrambled Sobol displacement in a local subspace."""
    from scipy.special import ndtri
    from scipy.stats.qmc import Sobol

    free_idx = np.flatnonzero(mask)
    n_free = len(free_idx)
    if n_free == 0:
        return np.zeros((graph.natoms, 3), dtype=float)

    active = _active_free_atoms(graph, mask)
    positions = np.asarray(graph.positions, dtype=float)
    if bool(getattr(graph, "is_periodic", False)):
        anchor = positions[int(active[0])]
        rel_act, _ = find_mic(
            positions[active] - anchor,
            graph.ase_cell,
            pbc=graph.ase_pbc,  # type: ignore[arg-type]
        )
        centroid = anchor + np.mean(rel_act, axis=0)
        _, dists = find_mic(
            positions[free_idx] - centroid,
            graph.ase_cell,
            pbc=graph.ase_pbc,  # type: ignore[arg-type]
        )
        dists = np.asarray(dists, dtype=float).reshape(-1)
    else:
        centroid = np.mean(positions[active], axis=0)
        dists = np.linalg.norm(positions[free_idx] - centroid, axis=1)
    order = np.argsort(dists, kind="mergesort")
    sub_atoms = free_idx[order[: min(max_sub_atoms, n_free)]]
    d_eff = 3 * len(sub_atoms)

    sampler = Sobol(d=d_eff, scramble=True, seed=int(batch_seed))
    if qmc_idx > 0:
        sampler.fast_forward(int(qmc_idx))
    u = sampler.random(1)[0]
    z = ndtri(np.clip(u, 1e-6, 1.0 - 1e-6))

    rot_rng = np.random.default_rng(_stable_seed(batch_seed, "l2_rot"))
    rot = _random_orthogonal(d_eff, rot_rng)
    z_rot = (rot @ z).reshape(-1, 3)

    # Scale smoothly to local physical amplitude and clamp per-atom norm.
    norm = float(np.linalg.norm(z_rot))
    target_norm = float(disp_std) * float(np.sqrt(min(d_eff, 6)))
    if norm > 1e-12:
        z_rot = z_rot * (target_norm / norm)
    max_atom = float(np.max(np.linalg.norm(z_rot, axis=1)))
    cap = 2.5 * float(disp_std)
    if max_atom > cap and max_atom > 1e-12:
        z_rot = z_rot * (cap / max_atom)

    disp = np.zeros((graph.natoms, 3), dtype=float)
    disp[sub_atoms] = z_rot
    return disp


def generate_local_bank_displacement(
    graph: SysGraph,
    spec: AttemptSpec,
    *,
    soft_modes: np.ndarray | None = None,
    disp_std: float = 0.10,
    gauss_ratio: float = 0.25,
) -> np.ndarray:
    """Generate a deterministic layered L0-L3 local displacement matrix.

    The returned ``(natoms, 3)`` array is strictly zero outside
    :func:`rxnetgen.network._attempt.compute_dimer_mask`.
    """
    from rxnetgen.network._attempt import compute_dimer_mask

    mask = compute_dimer_mask(graph)
    free_idx = np.flatnonzero(mask)
    n_free = len(free_idx)
    disp = np.zeros((graph.natoms, 3), dtype=float)
    if n_free == 0:
        return disp

    dir_id = max(0, int(spec.dir_id))
    batch_id = max(0, int(spec.batch_id))
    attempt_seed = (
        int(spec.seed)
        if spec.seed is not None
        else _stable_seed(spec.cluster_key, dir_id)
    )
    cluster_seed = _stable_seed(spec.cluster_key, "local_bank_l1")
    batch_seed = _stable_seed(spec.cluster_key, "local_bank_batch", batch_id)

    # L3 periodic Gaussian fallback slots preserve full 3N_free completeness.
    ratio = float(np.clip(gauss_ratio, 0.0, 1.0))
    if ratio >= 1.0:
        rng = np.random.default_rng(attempt_seed)
        disp[free_idx] = rng.normal(
            loc=0.0, scale=float(disp_std), size=(n_free, 3)
        )
        return disp

    if ratio > 0.0:
        g_stride = max(2, int(round(1.0 / ratio)))
        if (dir_id % g_stride) == (g_stride - 1):
            rng = np.random.default_rng(attempt_seed)
            disp[free_idx] = rng.normal(
                loc=0.0, scale=float(disp_std), size=(n_free, 3)
            )
            return disp
        local_idx = dir_id - ((dir_id + 1) // g_stride)
    else:
        local_idx = dir_id

    scale_norm = float(disp_std) * float(np.sqrt(3.0))

    # L0: cached Hessian soft modes expanded over +/- signs.
    l0_modes: np.ndarray | None = None
    if soft_modes is not None:
        arr = np.asarray(soft_modes, dtype=float)
        if arr.ndim == 2 and arr.shape[0] > 0 and arr.shape[1] == 3 * n_free:
            l0_modes = arr
    n_l0 = 2 * len(l0_modes) if l0_modes is not None else 0
    if l0_modes is not None and local_idx < n_l0:
        k = local_idx // 2
        sign = 1.0 if (local_idx % 2 == 0) else -1.0
        vec = l0_modes[k]
        v_norm = float(np.linalg.norm(vec))
        if v_norm > 1e-12:
            disp[free_idx] = (sign * scale_norm / v_norm) * vec.reshape(
                n_free, 3
            )
            return disp

    # L1: local structured primitives (cached per cluster geometry & mask).
    l1_idx = local_idx - n_l0
    pos_hash = int(
        np.round(np.sum(np.asarray(graph.positions, dtype=float)) * 1e4)
    )
    l1_cache_key = (str(spec.cluster_key), graph.natoms, n_free, pos_hash)
    l1_bank = _L1_BANK_CACHE.get(l1_cache_key)
    if l1_bank is not None:
        _L1_BANK_CACHE.move_to_end(l1_cache_key)
    else:
        l1_bank = _build_l1_primitives(
            graph,
            mask,
            rot_rng=np.random.default_rng(cluster_seed),
        )
        _L1_BANK_CACHE[l1_cache_key] = l1_bank
        while len(_L1_BANK_CACHE) > _L1_BANK_CACHE_MAX:
            _L1_BANK_CACHE.popitem(last=False)
    if l1_idx < len(l1_bank):
        disp[free_idx] = (scale_norm * l1_bank[l1_idx]).reshape(n_free, 3)
        return disp

    # L2: local low-dimensional scrambled Sobol QMC with batch rotation.
    qmc_idx = l1_idx - len(l1_bank)
    return _l2_sobol_direction(
        graph,
        mask,
        qmc_idx=qmc_idx,
        batch_seed=batch_seed,
        disp_std=float(disp_std),
    )
