"""Thin adsorption pose-generation wrapper backed by ``graphatoms.geometry``.

Delegates surface normal / local frame computation and clash-free pose
enumeration to :func:`graphatoms.geometry.compute_site_frame` and
:func:`graphatoms.geometry.generate_adsorption_poses`, keeping matplotlib
strictly lazy inside :func:`plot`.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
from ase import Atom, Atoms
from ase.build import molecule
from graphatoms.geometry import compute_site_frame, generate_adsorption_poses
from graphatoms.system import Cluster, Gas, SysGraph, System
from numpy.typing import ArrayLike

__all__ = ["DirectAdsorption", "Helper", "RawAdsorption", "plot"]


def _coerce_host_sysgraph(
    atoms: Atoms | System | Cluster | SysGraph,
) -> SysGraph:
    if isinstance(atoms, SysGraph):
        return atoms
    if isinstance(atoms, Atoms):
        return System.from_ase(
            atoms=atoms,
            parse_bonds={"method": "raw"},
            parse_atoms_is_outer_or_not=False,
        )
    raise TypeError(f"Unsupported host structure type: {type(atoms)}")


def _coerce_gas(adsorbate: Atoms | Gas | Atom | str) -> Gas:
    if isinstance(adsorbate, Gas):
        return adsorbate
    if isinstance(adsorbate, str):
        try:
            return Gas.from_name(adsorbate)
        except Exception:
            return Gas.from_ase(
                molecule(adsorbate), parse_bonds={"method": "raw"}
            )
    if isinstance(adsorbate, Atom):
        at = Atoms([adsorbate.symbol], positions=[adsorbate.position])
        return Gas.from_ase(at, parse_bonds={"method": "raw"})
    if isinstance(adsorbate, Atoms):
        return Gas.from_ase(adsorbate, parse_bonds={"method": "raw"})
    raise TypeError(f"Unsupported adsorbate type: {type(adsorbate)}")


def _coerce_core_indices(core: ArrayLike | int) -> np.ndarray:
    arr = np.asarray(core, dtype=int).ravel()
    if arr.size == 0:
        raise ValueError("`core` must contain at least one atom index.")
    return arr


def _combine_host_and_pose(
    host_atoms: Atoms,
    gas: Gas,
    pose_positions: np.ndarray,
) -> Atoms:
    out = host_atoms.copy()
    out.constraints = None
    out.calc = None
    out.info = {}
    ads = Atoms(
        numbers=np.asarray(gas.numbers, dtype=int),
        positions=np.asarray(pose_positions, dtype=float),
    )
    return out + ads


_DEFAULT_DISTANCE_LST = np.arange(1.0, 5.0, 0.2)
_DEFAULT_DISTANCE_LST.flags.writeable = False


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
        host_sys = _coerce_host_sysgraph(atoms)
        host_atoms = (
            atoms
            if isinstance(atoms, Atoms)
            else host_sys.to_ase(
                exclude_bond_attibutes=True, exclude_energetics=True
            )
        )
        gas = _coerce_gas(adsorbate)
        core_idx = _coerce_core_indices(core)
        anchor: Literal["auto", "com"] | Sequence[int]
        if adsorbate_index == "com":
            anchor = "com"
        elif isinstance(adsorbate_index, int):
            anchor = [int(adsorbate_index)]
        else:
            anchor = "auto"
        poses = generate_adsorption_poses(
            host_sys,
            core_idx,
            gas,
            max_poses=1,
            anchor_mode=anchor,
            height_scale=float(height_scale),
            clash_scale=0.45,
            n_azimuth=4,
            rng=0,
        )
        if len(poses) > 0:
            return _combine_host_and_pose(host_atoms, gas, poses[0]), True
        frame = compute_site_frame(host_sys, core_idx)
        gas_pos = np.asarray(gas.positions, dtype=float)
        com = gas_pos.mean(axis=0)
        placed = (gas_pos - com) + frame.center + 2.0 * frame.normal
        return _combine_host_and_pose(host_atoms, gas, placed), True


class DirectAdsorption(RawAdsorption):
    """Multi-orientation clash-screened adsorption pose generator."""


class Helper:
    """Indexed candidate iterator over ``generate_adsorption_poses``."""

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
        host_sys = _coerce_host_sysgraph(atoms)
        self._host_atoms = (
            atoms.copy()
            if isinstance(atoms, Atoms)
            else host_sys.to_ase(
                exclude_bond_attibutes=True, exclude_energetics=True
            )
        )
        self._gas = _coerce_gas(adsorbate)
        core_idx = _coerce_core_indices(core)
        anchor: Literal["auto", "com"] | Sequence[int]
        if adsorbate_index == "com":
            anchor = "com"
        elif isinstance(adsorbate_index, int):
            anchor = [int(adsorbate_index)]
        else:
            anchor = "auto"

        poses_list: list[np.ndarray] = []
        sp_idx = host_sys.get_spatial_index(cutoff=6.0)
        n_az = max(4, min(16, int(nfibonacci)))
        max_direct = max(
            8, min(64, int(nfibonacci) * max(1, len(distance_lst) // 4))
        )
        if use_raw:
            raw_p = generate_adsorption_poses(
                host_sys,
                core_idx,
                self._gas,
                max_poses=1,
                spatial_index=sp_idx,
                anchor_mode=anchor,
                clash_scale=0.45,
                n_azimuth=4,
                rng=0,
            )
            for p in raw_p:
                poses_list.append(np.array(p, dtype=float, copy=True))
        if use_direct:
            for scale_c in (0.70, 0.45):
                dir_p = generate_adsorption_poses(
                    host_sys,
                    core_idx,
                    self._gas,
                    max_poses=max_direct,
                    spatial_index=sp_idx,
                    anchor_mode=anchor,
                    clash_scale=scale_c,
                    n_azimuth=n_az,
                    rng=0,
                )
                if len(dir_p) > 0:
                    for p in dir_p:
                        poses_list.append(np.array(p, dtype=float, copy=True))
                    break
        if not poses_list:
            frame = compute_site_frame(host_sys, core_idx, spatial_index=sp_idx)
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
            self._host_atoms, self._gas, self._poses[idx]
        )


def plot(atoms: Atoms, pngfname: Path) -> None:
    """Render an orthographic projection of ``atoms`` (lazy matplotlib)."""
    import matplotlib.pyplot as plt
    from ase.visualize.plot import plot_atoms

    fig, ax = plt.subplots()
    plot_atoms(atoms, ax)
    fig.savefig(pngfname)
    plt.close(fig)
