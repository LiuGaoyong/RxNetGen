"""Adsorption candidate generation directly powered by ``adsorption`` (>=0.4).

Directly bridges :mod:`adsorption` primitives:
* :class:`adsorption.geometry.GraphAtomsSites` (BLISS orbit reduction,
  ``exclude_adsorbate_atoms=True``) and
  :class:`adsorption.geometry.ExplicitSites`;
* :class:`adsorption.generate.adsorbate.RotamerEnsemble` (RDKit
  hybridization-aware rotamers with clash screening);
* :meth:`adsorption.generate.Sampling.from_ladder` (L1–L5 coverage ladder);
* :class:`adsorption.generate.AdsorptionConfigurationGenerator` +
  :class:`adsorption.filters.GeometryFilter` (zero-Atoms batch fast path) +
  optional :class:`adsorption.filters.AdsorbateStrainFilter`;
* :class:`adsorption.dedup.TrialDeduplicator` / ``local_bliss_key`` for
  symmetry-aware pre-relaxation deduplication.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import inspect
import math
from pathlib import Path
from typing import Any, Literal

import adsorption.filters as _ads_filters
import adsorption.geometry as _ads_geometry
import numpy as np
from adsorption.base.pipeline import AdsorptionConfigurationPipeline
from adsorption.dedup import TrialDeduplicator, bliss_key, local_bliss_key
from adsorption.filters import GeometryFilter
from adsorption.generate import AdsorptionConfigurationGenerator, Sampling
from adsorption.generate.adsorbate import RotamerEnsemble
from adsorption.geometry import ExplicitSites, GraphAtomsSites
from ase import Atom, Atoms
from ase.build import molecule
from graphatoms.geometry.adsorption import (
    compute_site_frame as _ga_compute_site_frame,
    generate_adsorption_poses as _ga_generate_adsorption_poses,
)
from graphatoms.system import Cluster, Gas, SysGraph, System
from numpy.typing import ArrayLike

AdsorbateStrainFilter: Any = getattr(
    _ads_filters, "AdsorbateStrainFilter", None
)
compute_site_frame: Any = (
    getattr(_ads_geometry, "compute_site_frame", None) or _ga_compute_site_frame
)
generate_adsorption_poses: Any = (
    getattr(_ads_geometry, "generate_adsorption_poses", None)
    or _ga_generate_adsorption_poses
)


def _init_params(obj: Any) -> frozenset[str]:
    try:
        return frozenset(inspect.signature(obj).parameters.keys())
    except (TypeError, ValueError):
        return frozenset()


_ROTAMER_PARAMS = _init_params(RotamerEnsemble)
_GEN_PARAMS = _init_params(AdsorptionConfigurationGenerator.__init__)
_GEOM_FILTER_PARAMS = _init_params(GeometryFilter.__init__)
_GA_SITES_PARAMS = _init_params(GraphAtomsSites)
_LADDER_PRESETS: dict[str, tuple[float, float]] = {
    "L1": (45.0, 0.50),
    "L2": (32.0, 0.35),
    "L3": (24.0, 0.25),
    "L4": (18.0, 0.20),
    "L5": (14.0, 0.15),
}

__all__ = [
    "AdsorbateStrainFilter",
    "AdsorptionConfigurationGenerator",
    "AdsorptionConfigurationPipeline",
    "ExplicitSites",
    "GeometryFilter",
    "GraphAtomsSites",
    "RotamerEnsemble",
    "Sampling",
    "TrialDeduplicator",
    "generate_adsorption_candidates",
    "generate_adsorption_structures",
    "plot",
]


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
            exclude_bond_attributes=True,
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


def _resolve_adsorption_anchor(
    adsorbate_index: Literal["com"] | int | None,
) -> str | int:
    if isinstance(adsorbate_index, int):
        return int(adsorbate_index)
    return "com"


def _build_adsorbate_spec(
    gas: Gas,
    gas_atoms: Atoms,
    *,
    anchor: str | int,
    use_rotamers: bool,
    max_rotamers: int,
) -> Atoms | RotamerEnsemble:
    """Wrap flexible molecules in ``RotamerEnsemble(dihedrals='auto')``."""
    if not use_rotamers or len(gas_atoms) < 4:
        return gas_atoms
    smiles = getattr(gas, "smiles", None)
    if not smiles:
        return gas_atoms
    try:
        rot_kwargs: dict[str, Any] = {
            "max_rotamers": max(1, int(max_rotamers)),
            "anchor": anchor,
        }
        if "filter_clashes" in _ROTAMER_PARAMS:
            rot_kwargs["dihedrals"] = "auto"
            rot_kwargs["filter_clashes"] = True
        else:
            rot_kwargs["dihedrals"] = 3
        ens = RotamerEnsemble(str(smiles), **rot_kwargs)
        # Ensure exact atomic-number parity with ``gas`` before adopting.
        resolved = ens.resolve()
        sample = resolved[0].atoms if resolved else None
        if sample is not None and np.array_equal(
            np.asarray(sample.numbers, dtype=int),
            np.asarray(gas_atoms.numbers, dtype=int),
        ):
            return ens
    except Exception:
        pass
    return gas_atoms


def _build_dedup_stage(
    dedup_method: str,
    *,
    n_clean_substrate: int,
    reference_substrate: Any = None,
) -> TrialDeduplicator | None:
    dm = str(dedup_method).lower()
    if dm == "none":
        return None
    if dm == "local_bliss":
        return TrialDeduplicator(
            key=lambda trial: local_bliss_key(
                trial.atoms,
                n_substrate=n_clean_substrate,
                reference_substrate=reference_substrate,
            )
        )
    if dm == "bliss":
        return TrialDeduplicator(
            key=lambda trial: bliss_key(
                trial.atoms, n_substrate=n_clean_substrate
            )
        )
    return TrialDeduplicator()


def _sampling_from_ladder_compat(level: str | float) -> Sampling:
    """Resolve ``L1``..``L5`` or angle ladder compatibly on ``0.3.3+``."""
    from_ladder: Any = getattr(Sampling, "from_ladder", None)
    if from_ladder is not None:
        return from_ladder(
            level,
            hemisphere=True,
            d_mode="adaptive",
        )
    if isinstance(level, int | float) and not isinstance(level, bool):
        theta_deg = float(level)
        d_step = round(max(0.05, min(0.75, 0.25 * (theta_deg / 20.0))), 4)
    else:
        key = str(level).strip().upper()
        if key not in _LADDER_PRESETS:
            raise ValueError(f"Unknown ladder level {level!r}.")
        theta_deg, d_step = _LADDER_PRESETS[key]
    theta = math.radians(theta_deg)
    cap_area = 2.0 * math.pi * (1.0 - math.cos(theta))
    n_oa = max(4, int(math.ceil(1.25 * (4.0 * math.pi) / max(cap_area, 1e-12))))
    half_angle = 0.5 * theta
    ball_vol = (4.0 / 3.0) * math.pi * (half_angle**3)
    n_rot = max(4, int(math.ceil(1.5 * (math.pi**2) / max(ball_vol, 1e-12))))
    n_d = max(2, int(round(3.0 / d_step)) + 1)
    return Sampling(
        n_oa=n_oa,
        n_rot=n_rot,
        n_d=n_d,
        hemisphere=True,
        include_normal=True,
        d_mode="adaptive",
    )


def _build_sampling(
    *,
    ladder: str | None,
    nfibonacci: int,
    n_gas: int,
) -> Sampling | None:
    if ladder:
        try:
            return _sampling_from_ladder_compat(ladder)
        except Exception:
            pass
    n_oa = max(2, min(24, int(nfibonacci)))
    n_rot = 1 if n_gas <= 1 else max(2, min(8, int(nfibonacci) // 2))
    return Sampling(
        n_oa=n_oa,
        n_rot=n_rot,
        n_d=2,
        d_mode="adaptive",
        hemisphere=True,
    )


def _run_adsorption_pipeline_poses(
    host_atoms: Atoms,
    site_src: ExplicitSites | GraphAtomsSites,
    ads_spec: Atoms | RotamerEnsemble,
    *,
    sampling: Sampling | None,
    anchor: str | int,
    n_sub_clean: int,
    n_cores_explicit: int | None,
    max_per_core: int,
    filter_scale: float,
    max_strain: float | None,
    strain_model: Literal["power_repulsion", "mie"],
    dedup_method: str,
    reference_substrate: Any,
) -> list[np.ndarray]:
    n_host = len(host_atoms)
    gen_kwargs: dict[str, Any] = {
        "sampling": sampling,
        "anchor": anchor,
    }
    if "n_clean_substrate" in _GEN_PARAMS:
        gen_kwargs["n_clean_substrate"] = n_sub_clean
    gen = AdsorptionConfigurationGenerator(
        host_atoms,
        site_src,
        ads_spec,
        **gen_kwargs,
    )
    gen_sites = getattr(gen, "_sites", None)
    n_sites_est = (
        n_cores_explicit
        if n_cores_explicit is not None
        else max(1, len(gen_sites) if gen_sites is not None else 1)
    )
    cap_total = int(max_per_core) * n_sites_est
    dedup_stage = _build_dedup_stage(
        dedup_method,
        n_clean_substrate=n_sub_clean,
        reference_substrate=reference_substrate,
    )
    poses: list[np.ndarray] = []
    for scale in (float(filter_scale), 0.55):
        geom_kwargs: dict[str, Any] = {"scale": scale}
        if "floor_check" in _GEOM_FILTER_PARAMS:
            geom_kwargs["floor_check"] = "off"
        stages: list[Any] = [GeometryFilter(**geom_kwargs)]
        if (
            max_strain is not None
            and float(max_strain) > 0.0
            and AdsorbateStrainFilter is not None
        ):
            stages.append(
                AdsorbateStrainFilter(
                    max_strain=float(max_strain),
                    model=strain_model,
                )
            )
        if dedup_stage is not None:
            stages.append(dedup_stage)
        pipeline = AdsorptionConfigurationPipeline(gen, stages)
        per_site_counts: dict[int, int] = {}
        for rec in pipeline.accepted():
            s_idx = int(rec.trial.meta.get("site", 0))
            if per_site_counts.get(s_idx, 0) >= int(max_per_core):
                continue
            per_site_counts[s_idx] = per_site_counts.get(s_idx, 0) + 1
            poses.append(rec.trial.atoms.positions[n_host:].copy())
            if len(poses) >= cap_total:
                break
        if poses:
            return poses
    for trial in gen.iter_component_starts():
        poses.append(trial.atoms.positions[n_host:].copy())
    return poses


def _fallback_adsorption_poses(
    host_atoms: Atoms,
    host_sys: SysGraph,
    gas: Gas,
    core_lists: list[list[int]] | None,
    *,
    max_per_core: int,
    nfibonacci: int,
    adsorbate_index: Literal["com"] | int | None,
) -> list[np.ndarray]:
    sp_idx = host_sys.get_spatial_index(cutoff=6.0)
    fb_anchor: Literal["auto", "com"] | Sequence[int] = (
        [int(adsorbate_index)]
        if isinstance(adsorbate_index, int)
        else ("com" if adsorbate_index == "com" else "auto")
    )
    fallback_cores = (
        core_lists
        if core_lists is not None
        else [[int(np.argmax(host_atoms.positions[:, 2]))]]
    )
    poses: list[np.ndarray] = []
    for c_arr in fallback_cores:
        fb = generate_adsorption_poses(
            host_sys,
            np.asarray(c_arr, dtype=int),
            gas,
            max_poses=max(1, int(max_per_core)),
            spatial_index=sp_idx,
            anchor_mode=fb_anchor,
            clash_scale=0.50,
            n_azimuth=max(4, min(12, int(nfibonacci))),
            rng=0,
        )
        for p in fb:
            poses.append(np.array(p, dtype=float, copy=True))
    if not poses and fallback_cores:
        frame = compute_site_frame(
            host_sys, np.asarray(fallback_cores[0], dtype=int)
        )
        g_pos = np.asarray(gas.positions, dtype=float)
        poses.append(
            (g_pos - g_pos.mean(axis=0)) + frame.center + 2.0 * frame.normal
        )
    return poses


def generate_adsorption_candidates(
    host: Atoms | System | Cluster | SysGraph,
    cores: Sequence[np.ndarray | Sequence[int]] | None,
    adsorbate: Atoms | Gas | Atom | str,
    *,
    max_per_core: int = 8,
    nfibonacci: int = 12,
    adsorbate_index: Literal["com"] | int | None = None,
    filter_scale: float = 0.85,
    parse_bonds: Mapping[str, Any] | None = None,
    ladder: str | None = None,
    use_rotamers: bool = False,
    max_rotamers: int = 16,
    max_strain: float | None = None,
    strain_model: Literal["power_repulsion", "mie"] = "power_repulsion",
    dedup_method: str = "local_bliss",
    exclude_adsorbate_atoms: bool = True,
    reduce_method: Literal["bliss", "wl"] = "bliss",
    max_ncore: int = 3,
    n_clean_substrate: int | None = None,
    reference_substrate: Any = None,
) -> list[np.ndarray]:
    """Generate clash-screened, deduplicated ``(n_gas, 3)`` candidate poses.

    When ``cores`` is ``None``, automatically discovers symmetry-inequivalent
    exposed sites via :class:`GraphAtomsSites` with BLISS orbit reduction and
    ``exclude_adsorbate_atoms``. Otherwise uses :class:`ExplicitSites` for the
    given ``cores``.
    """
    host_atoms, host_sys = _coerce_host_atoms_and_graph(
        host, parse_bonds=parse_bonds
    )
    gas, gas_atoms = _coerce_gas_and_atoms(adsorbate, parse_bonds=parse_bonds)
    n_host = len(host_atoms)
    n_sub_clean = (
        int(n_clean_substrate)
        if n_clean_substrate is not None
        else (
            int(
                np.count_nonzero(~np.asarray(host_sys.is_adsorbate, dtype=bool))
            )
            if getattr(host_sys, "is_adsorbate", None) is not None
            else n_host
        )
    )
    anchor = _resolve_adsorption_anchor(adsorbate_index)
    ads_spec = _build_adsorbate_spec(
        gas,
        gas_atoms,
        anchor=anchor,
        use_rotamers=use_rotamers,
        max_rotamers=max_rotamers,
    )

    core_lists: list[list[int]] | None = None
    if cores is not None:
        if len(cores) == 0:
            return []
        core_lists = [_coerce_core_indices(c).tolist() for c in cores]
        site_src: ExplicitSites | GraphAtomsSites = ExplicitSites(core_lists)
    else:
        is_ads_raw = getattr(host_sys, "is_adsorbate", None)
        is_ads_tuple = (
            tuple(bool(x) for x in is_ads_raw)
            if is_ads_raw is not None
            else None
        )
        site_kwargs: dict[str, Any] = {
            "max_ncore": max(1, int(max_ncore)),
            "unique": True,
            "reduce_method": reduce_method,
        }
        if "exclude_adsorbate_atoms" in _GA_SITES_PARAMS:
            site_kwargs["exclude_adsorbate_atoms"] = bool(
                exclude_adsorbate_atoms
            )
            site_kwargs["is_adsorbate"] = is_ads_tuple
        elif bool(exclude_adsorbate_atoms) and is_ads_tuple is not None:
            site_kwargs["active"] = tuple(not x for x in is_ads_tuple)
        site_src = GraphAtomsSites(**site_kwargs)

    sampling = _build_sampling(
        ladder=ladder,
        nfibonacci=nfibonacci,
        n_gas=len(gas_atoms),
    )

    try:
        poses = _run_adsorption_pipeline_poses(
            host_atoms,
            site_src,
            ads_spec,
            sampling=sampling,
            anchor=anchor,
            n_sub_clean=n_sub_clean,
            n_cores_explicit=len(core_lists)
            if core_lists is not None
            else None,
            max_per_core=max_per_core,
            filter_scale=filter_scale,
            max_strain=max_strain,
            strain_model=strain_model,
            dedup_method=dedup_method,
            reference_substrate=reference_substrate,
        )
        if poses:
            return poses
    except Exception:
        pass

    return _fallback_adsorption_poses(
        host_atoms,
        host_sys,
        gas,
        core_lists,
        max_per_core=max_per_core,
        nfibonacci=nfibonacci,
        adsorbate_index=adsorbate_index,
    )


def generate_adsorption_structures(
    host: Atoms | System | Cluster | SysGraph,
    adsorbate: Atoms | Gas | Atom | str,
    *,
    cores: Sequence[np.ndarray | Sequence[int]] | None = None,
    **kwargs: Any,
) -> list[Atoms]:
    """Return combined ``Atoms`` candidate structures via ``adsorption``."""
    host_atoms, _ = _coerce_host_atoms_and_graph(host)
    gas, _ = _coerce_gas_and_atoms(adsorbate)
    poses = generate_adsorption_candidates(host, cores, gas, **kwargs)
    out: list[Atoms] = []
    for p in poses:
        combined = host_atoms.copy()
        combined.constraints = None
        combined.calc = None
        combined.info = {}
        ads = Atoms(
            numbers=np.asarray(gas.numbers, dtype=int),
            positions=np.asarray(p, dtype=float),
        )
        out.append(combined + ads)
    return out


def plot(atoms: Atoms, pngfname: Path | str) -> Path:
    """Render four views of ``atoms`` via ``adsorption.utils.plot``."""
    from adsorption.utils.plot import plot as _adsorption_plot

    return _adsorption_plot(atoms, Path(pngfname))
