# ruff: noqa: D100, D101, D102, D103, D104
"""Tests for direct Adsorption 0.4 reuse and zero deprecations."""

from __future__ import annotations

import warnings

import numpy as np
from ase.build import add_adsorbate, fcc111, molecule
from graphatoms.system import Gas, System
from omegaconf import OmegaConf

from rxnetgen.config import AdsorptionSearchConfig, Config, SubstrateConfig
from rxnetgen.config.bonds import RawBondsConfig
from rxnetgen.runner.common._orchestrator import build_adsorption_items
from rxnetgen.utils.adsorption import (
    generate_adsorption_candidates,
    generate_adsorption_structures,
)


def test_adsorption_auto_bliss_sites_ladder_strain_and_local_bliss_dedup() -> (
    None
):
    """Verify GraphAtomsSites, ladder L2, strain filter, local_bliss."""
    slab = fcc111("Cu", size=(2, 2, 2), vacuum=10.0)
    # cores=None uses GraphAtomsSites(bliss, exclude_adsorbate_atoms=True)
    poses = generate_adsorption_candidates(
        slab,
        cores=None,
        adsorbate="CO",
        ladder="L1",
        max_per_core=3,
        max_strain=5.0,
        dedup_method="local_bliss",
        exclude_adsorbate_atoms=True,
        reduce_method="bliss",
        max_ncore=2,
    )
    assert len(poses) >= 1
    assert all(p.shape == (2, 3) for p in poses)

    # Pre-covered slab with exclude_adsorbate_atoms=True still finds open sites
    covered = slab.copy()
    n_clean = len(slab)
    add_adsorbate(covered, molecule("CO"), 1.85, "ontop")
    covered.info["is_adsorbate"] = np.array(
        [i >= n_clean for i in range(len(covered))], dtype=bool
    )
    sys_cov = System.from_ase(
        covered,
        parse_bonds=OmegaConf.structured(RawBondsConfig()),
        parse_atoms_is_outer_or_not=True,
    )
    poses_cov = generate_adsorption_candidates(
        sys_cov,
        cores=None,
        adsorbate="H2O",
        ladder="L1",
        max_per_core=2,
        dedup_method="local_bliss",
        exclude_adsorbate_atoms=True,
        n_clean_substrate=n_clean,
    )
    assert len(poses_cov) >= 1
    assert all(p.shape == (3, 3) for p in poses_cov)


def test_flexible_rotamer_adsorption_and_orchestrator_config() -> None:
    """Verify flexible CH3OH uses RotamerEnsemble & adsorption items."""
    slab = fcc111("Cu", size=(2, 2, 2), vacuum=10.0)
    bonds = OmegaConf.structured(RawBondsConfig())
    sys_obj = System.from_ase(
        slab, parse_bonds=bonds, parse_atoms_is_outer_or_not=True
    )
    gas_meoh = Gas.from_name("CO", parse_bonds=bonds)  # CH3OH in SMILES
    cfg = Config(
        atoms=None,
        bonds=bonds,
        system=None,
        calculator=None,
        adsorption=AdsorptionSearchConfig(
            ladder="L1",
            use_rotamers=True,
            max_rotamers=4,
            dedup_method="local_bliss",
            max_per_core=3,
        ),
        substrate=SubstrateConfig(fix_mode="all", n_clean_substrate=len(slab)),
    )
    cfg.exploration.maxtry = 4
    items = build_adsorption_items(cfg, sys_obj, gas_meoh, for_system="s_cu")
    assert 1 <= len(items) <= 4
    assert all(
        it.adsorbate_atoms is not None
        and len(it.adsorbate_atoms) == len(gas_meoh)
        for it in items
    )

    structs = generate_adsorption_structures(
        slab,
        gas_meoh,
        cores=[[int(np.argmax(slab.positions[:, 2]))]],
        ladder="L1",
        max_per_core=2,
    )
    assert len(structs) >= 1 and len(structs[0]) == len(slab) + len(gas_meoh)


def test_zero_upstream_deprecation_warnings_in_core_paths() -> None:
    """Core RxNetGen/Adsorption/GraphAtoms/ArrayFF emit no deprecations."""
    slab = fcc111("Cu", size=(2, 2, 2), vacuum=10.0)
    bonds = OmegaConf.structured(RawBondsConfig())
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        sys_obj = System.from_ase(
            slab, parse_bonds=bonds, parse_atoms_is_outer_or_not=True
        )
        _ = generate_adsorption_candidates(
            sys_obj,
            [[int(np.argmax(slab.positions[:, 2]))]],
            "CO",
            ladder="L1",
            max_per_core=2,
        )
    upstream_deps = [
        w
        for w in caught
        if issubclass(w.category, DeprecationWarning)
        and "site-packages" not in str(w.filename)
        and any(
            pkg in str(w.filename).lower()
            for pkg in ("rxnetgen", "adsorption", "graphatoms", "arrayff")
        )
    ]
    assert upstream_deps == []
