"""Thin adsorption pose-generation wrapper backed by ``adsorption`` (>=0.3.3).

Delegates site-resolved approach directions, molecular orientations, adaptive
contact distances, pairwise steric screening, and four-view rendering to
:mod:`adsorption` (built on ``graphatoms >= 4.1``), while keeping ``matplotlib``
strictly lazy inside :func:`plot`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from adsorption.base.pipeline import AdsorptionConfigurationPipeline
from adsorption.filters import GeometryFilter
from adsorption.generate import AdsorptionConfigurationGenerator, Sampling
from adsorption.geometry import (
    ExplicitSites,
    GraphAtomsSites,
    compute_site_frame,
    generate_adsorption_poses,
)
import numpy as np
from ase import Atom, Atoms
from ase.build import molecule
from graphatoms.system import Cluster, Gas, SysGraph, System
from numpy.typing import ArrayLike

__all__ = [
    "AdsorptionConfigurationGenerator",
    "AdsorptionConfigurationPipeline",
    "DirectAdsorption",
    "ExplicitSites",
    "GeometryFilter",
    "GraphAtomsSites",
    "Helper",
    "RawAdsorption",
    "Sampling",
    "generate_adsorption_candidates",
    "plot",
]

_DEFAULT_DISTANCE_LST = np.arange(1.0, 5.0, 0.2)
_DEFAULT_DISTANCE_LST.flags.writeable = False


def _coerce_host_atoms_and_graph(
    atoms: Atoms | System | Cluster | SysGraph,
    *,
    parse_bonds: Mapping[str, Any] | None = None,
) -> tuple[Atoms, SysGraph]:
    bonds_cfg = {"method": "raw"} if parse_bonds is None else dict(parse_bonds)
    if isinstance(atoms, Atoms):
        host_atoms = atoms.copy()
        host_atoms.constraints = None
        host_atoms.calc = None
        host_sys = System.from_ase(
            atoms=host_atoms,
            parse_bonds=bonds_cfg,
            parse_atoms_is_outer_or_not=False,
        )
        return host_atoms, host_sys
    if isinstance(atoms, SysGraph):
        host_atoms = atoms.to_ase(
            exclude_bond_attibutes=True,
            exclude_energetics=True,
        )
        host_atoms.constraints = None
        host_atoms.calc = None
        return host_atoms, atoms
    raise TypeError(f"Unsupported host structure type: {type(atoms)}")


def _coerce_gas_and_atoms(
    adsorbate: Atoms | Gas | Atom | str,
    *,
    parse_bonds: Mapping[str, Any] | None = None,
) -> tuple[Gas, Atoms]:
    bonds_cfg = {"method": "raw"} if parse_bonds is None else dict(parse_bonds)
    if isinstance(adsorbate, Gas):
        gas = adsorbate
    elif isinstance(adsorbate, str):
        try:
            gas = Gas.from_name(adsorbate)
        except Exception:
            gas = Gas.from_ase(molecule(adsorbate), parse_bonds=bonds_cfg)
    elif isinstance(adsorbate, Atom):
        at = Atoms([adsorbate.symbol], positions=[adsorbate.position])
        gas = Gas.from_ase(at, parse_bonds=bonds_cfg)
    elif isinstance(adsorbate, Atoms):
        gas = Gas.from_ase(adsorbate, parse_bonds=bonds_cfg)
    else:
        raise TypeError(f"Unsupported adsorbate type: {type(adsorbate)}")
    gas_atoms = Atoms(
        numbers=np.asarray(gas.numbers, dtype=int),
        positions=np.asarray(gas.positions, dtype=float),
    )
    return gas, gas_atoms


def _coerce_core_indices(core: ArrayLike | int) -> np.ndarray:
    arr = np.asarray(core, dtype=int).ravel()
    if arr.size == 0:
        raise ValueError("`core` must contain at least one atom index.")
    return arr


def _combine_host_and_pose(
    host_atoms: Atoms,
    gas_numbers: np.ndarray,
    pose_positions: np.ndarray,
) -> Atoms:
    out = host_atoms.copy()
    out.constraints = None
    out.calc = None
    out.info = {}
    ads = Atoms(
        numbers=np.asarray(gas_numbers, dtype=int),
        positions=np.asarray(pose_positions, dtype=float),
    )
    return out + ads


def _resolve_adsorption_anchor(
    adsorbate_index: Literal["com"] | int | None,
) -> str | int:
    if isinstance(adsorbate_index, int):
        return int(adsorbate_index)
    return "com"


def generate_adsorption_candidates(
    host: Atoms | System | Cluster | SysGraph,
    cores: Sequence[np.ndarray | Sequence[int]],
    adsorbate: Atoms | Gas | Atom | str,
    *,
    max_per_core: int = 8,
    nfibonacci: int = 12,
    adsorbate_index: Literal["com"] | int | None = None,
    filter_scale: float = 0.85,
    parse_bonds: Mapping[str, Any] | None = None,
) -> list[np.ndarray]:
    """Generate clash-screened ``(n_gas, 3)`` poses via :mod:`adsorption`.

    Builds a single multi-site :class:`AdsorptionConfigurationGenerator` with
    adaptive contact distances on the outward site hemisphere and filters
    candidates with :class:`GeometryFilter`. Falls back to
    :func:`adsorption.geometry.generate_adsorption_poses` when a site has no
    explicit neighbor shell.
    """
    if not cores:
        return []
    host_atoms, host_sys = _coerce_host_atoms_and_graph(
        host, parse_bonds=parse_bonds
    )
    gas, gas_atoms = _coerce_gas_and_atoms(adsorbate, parse_bonds=parse_bonds)
    n_sub = len(host_atoms)
    core_lists = [_coerce_core_indices(c).tolist() for c in cores]
    anchor = _resolve_adsorption_anchor(adsorbate_index)
    n_oa = max(2, min(24, int(nfibonacci)))
    n_rot = 1 if len(gas_atoms) <= 1 else max(2, min(8, int(nfibonacci) // 2))

    poses: list[np.ndarray] = []
    try:
        site_src = ExplicitSites(core_lists)
        gen = AdsorptionConfigurationGenerator(
            host_atoms,
            site_src,
            gas_atoms,
            n_oa=n_oa,
            n_rot=n_rot,
            n_d=2,
            d_mode="adaptive",
            hemisphere=True,
            anchor=anchor,  # type: ignore[arg-type]
        )
        for scale in (float(filter_scale), 0.55):
            geom_filter = GeometryFilter(scale=scale, floor_check="off")
            pipeline = AdsorptionConfigurationPipeline(gen, [geom_filter])
            per_site_counts: dict[int, int] = {}
            for rec in pipeline.accepted():
                s_idx = int(rec.trial.meta.get("site", 0))
                if per_site_counts.get(s_idx, 0) >= int(max_per_core):
                    continue
                per_site_counts[s_idx] = per_site_counts.get(s_idx, 0) + 1
                poses.append(rec.trial.atoms.positions[n_sub:].copy())
                if len(poses) >= int(max_per_core) * len(core_lists):
                    break
            if poses:
                return poses
        for trial in gen.iter_component_starts():
            poses.append(trial.atoms.positions[n_sub:].copy())
        if poses:
            return poses
    except Exception:
        pass

    sp_idx = host_sys.get_spatial_index(cutoff=6.0)
    fb_anchor: Literal["auto", "com"] | Sequence[int] = (
        [int(adsorbate_index)]
        if isinstance(adsorbate_index, int)
        else ("com" if adsorbate_index == "com" else "auto")
    )
    for c_arr in core_lists:
        fb = generate_adsorption_poses(
            host_sys,
            np.asarray(c_arr, dtype=int),
            gas,
            max_poses=max(1, int(max_per_core)),
            spatial_index=sp_idx,
            anchor_mode=fb_anchor,
            clash_scale=0.50,
            n_azimuth=max(4, min(12, n_oa)),
            rng=0,
        )
        for p in fb:
            poses.append(np.array(p, dtype=float, copy=True))
    return poses


class RawAdsorption:
    """Single canonical normal-aligned adsorption pose generator."""

    def __init__(self, **kwargs: Any) -> None:
        self._kwargs = kwargs

    def __call__(
        self,
        atoms: Atoms | System | Cluster,
        adsorbate: Atoms | Gas | Atom | str,
        *,
        core: ArrayLike | int = 0,
        adsorbate_index: Literal["com"] | int | None = None,
        height_scale: float = 1.0,
        **kwargs: Any,
    ) -> tuple[Atoms, bool]:
        del kwargs
        host_atoms, host_sys = _coerce_host_atoms_and_graph(atoms)
        gas, _ = _coerce_gas_and_atoms(adsorbate)
        core_idx = _coerce_core_indices(core)
        poses = generate_adsorption_candidates(
            host_sys,
            [core_idx],
            gas,
            max_per_core=1,
            nfibonacci=4,
            adsorbate_index=adsorbate_index,
            filter_scale=0.80 * float(height_scale),
        )
        if poses:
            return (
                _combine_host_and_pose(host_atoms, gas.numbers, poses[0]),
                True,
            )
        frame = compute_site_frame(host_sys, core_idx)
        gas_pos = np.asarray(gas.positions, dtype=float)
        placed = (
            (gas_pos - gas_pos.mean(axis=0))
            + frame.center
            + (2.0 * float(height_scale) * frame.normal)
        )
        return _combine_host_and_pose(host_atoms, gas.numbers, placed), True


class DirectAdsorption(RawAdsorption):
    """Multi-orientation clash-screened adsorption pose generator."""


class Helper:
    """Indexed candidate iterator backed by ``adsorption`` v0.3.3."""

    def __init__(
        self,
        atoms: Atoms | System | Cluster,
        adsorbate: Atoms | Gas | Atom | str,
        core: ArrayLike | int = 0,
        use_direct: bool = True,
        use_raw: bool = True,
        *,
        nfibonacci: int = 100,
        distance_lst: np.ndarray = _DEFAULT_DISTANCE_LST,
        adsorbate_index: Literal["com"] | int | None = None,
        nbr1hop: ArrayLike | list[int] | None = None,
        debug: bool = False,
    ) -> None:
        if not (use_direct or use_raw):
            raise ValueError(
                "At least one of `use_direct` and `use_raw` must be True."
            )
        del nbr1hop, debug
        host_atoms, host_sys = _coerce_host_atoms_and_graph(atoms)
        self._host_atoms = host_atoms
        self._gas, _ = _coerce_gas_and_atoms(adsorbate)
        core_idx = _coerce_core_indices(core)
        max_budget = (
            1
            if not use_direct
            else max(
                8, min(64, int(nfibonacci) * max(1, len(distance_lst) // 4))
            )
        )
        poses_list = generate_adsorption_candidates(
            host_sys,
            [core_idx],
            self._gas,
            max_per_core=max_budget,
            nfibonacci=max(4, int(nfibonacci)),
            adsorbate_index=adsorbate_index,
        )
        if not poses_list:
            frame = compute_site_frame(host_sys, core_idx)
            g_pos = np.asarray(self._gas.positions, dtype=float)
            g_centered = g_pos - g_pos.mean(axis=0)
            for d in np.asarray(distance_lst, dtype=float)[:4]:
                poses_list.append(
                    g_centered + frame.center + float(d) * frame.normal
                )
        self._poses = poses_list
        self.nrun = len(self._poses)

    def __call__(self, irun: int = 0) -> Atoms:
        idx = int(irun)
        if idx < 0 or idx >= self.nrun:
            raise IndexError(
                f"Adsorption candidate index {idx} out of [0, {self.nrun})."
            )
        return _combine_host_and_pose(
            self._host_atoms, self._gas.numbers, self._poses[idx]
        )


def plot(atoms: Atoms, pngfname: Path | str) -> Path:
    """Render four views of ``atoms`` via ``adsorption.utils.plot``."""
    from adsorption.utils.plot import plot as _adsorption_plot

    return _adsorption_plot(atoms, Path(pngfname))
