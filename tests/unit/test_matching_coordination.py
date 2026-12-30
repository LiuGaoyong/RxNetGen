"""Tests for host-coordination strictness during tolerant subgraph matching."""

from __future__ import annotations

import numpy as np
from ase.build import fcc100
from graphatoms.system import Cluster, System
from omegaconf import OmegaConf

from rxnetgen.config import Config
from rxnetgen.runner.common._matching import _match_pattern


def _build_mismatched_cn_case() -> tuple[System, System]:
    """Build a Pd(100) host and a geometrically congruent wrong-CN motif."""
    slab = fcc100("Pd", (4, 4, 4), a=3.89, vacuum=8.0)
    system = System.from_ase(slab, parse_bonds={"method": "raw"})
    top_idx = int(np.argmax(system.positions[:, 2]))
    sub_idx = np.unique(
        np.append([top_idx], system.get_neighbors(np.array([top_idx]), hop=1))
    )
    exact_motif = Cluster.select2sysgraph(system, sub_idxs=sub_idx)
    assert exact_motif.coordination is not None
    bad_cn = np.asarray(exact_motif.coordination, dtype=np.uint8).copy()
    bad_cn[0] = np.uint8(int(bad_cn[0]) + 1)
    wrong_cn_motif = exact_motif.model_copy(update={"coordination": bad_cn})
    return system, wrong_cn_motif  # type: ignore[return-value]


def _make_matching_config(*, relax_coordination: bool | None = None) -> Config:
    """Create a minimal subgraph-matching Config with ITLEE tolerance."""
    base = OmegaConf.to_container(OmegaConf.structured(Config))
    assert isinstance(base, dict)
    base.update(
        {
            "atoms": {"_target_": "ase.Atoms"},
            "system": {"_target_": "ase.Atoms"},
            "bonds": {"method": "raw"},
            "calculator": {"_target_": "ase.calculators.emt.EMT"},
            "outputs": "unused",
        }
    )
    cfg = OmegaConf.create(base)
    cfg.event.reuse_mode = "subgraph"
    cfg.geometry.tolerance = 0.20
    if relax_coordination is not None:
        cfg.geometry.relax_coordination = relax_coordination
    return cfg  # type: ignore[return-value]


def test_match_pattern_strict_host_coordination_by_default() -> None:
    """Default tolerant matching must reject mismatched host coordination."""
    system, bad_cn_pattern = _build_mismatched_cn_case()
    cfg = _make_matching_config()
    assert cfg.geometry.relax_coordination is False

    matched = _match_pattern(
        cfg,
        system,
        bad_cn_pattern,
        tolerance=0.20,
    )
    assert matched is None


def test_match_pattern_optional_relax_coordination_fallback() -> None:
    """Explicit relax_coordination=True permits Pass-2 element fallback."""
    system, bad_cn_pattern = _build_mismatched_cn_case()
    cfg = _make_matching_config(relax_coordination=True)

    matched = _match_pattern(
        cfg,
        system,
        bad_cn_pattern,
        tolerance=0.20,
    )
    assert isinstance(matched, np.ndarray)
    assert matched.shape[0] > 0
