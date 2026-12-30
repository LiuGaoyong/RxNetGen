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


def test_covered_slab_adsorption_excludes_adsorbates_and_is_fast() -> None:
    """Covered rigid slab finds substrate-only BLISS sites and finishes fast."""
    import time

    from rxnetgen.config import ExplConfig
    from rxnetgen.runner.common._orchestrator import (
        _resolve_system_adsorption_cores,
    )
    from rxnetgen.runner.common._substrate import (
        apply_substrate_policy_to_graph,
    )

    slab = fcc111("Cu", size=(4, 4, 3), vacuum=12.0)
    n_clean = len(slab)
    top_idx = int(np.argmax(slab.positions[:, 2]))
    meoh = molecule("CH3OH")
    o_idx = next(
        i for i, sym in enumerate(meoh.get_chemical_symbols()) if sym == "O"
    )
    meoh.translate(-meoh.positions[o_idx])
    meoh.translate(slab.positions[top_idx] + np.array([0.0, 0.0, 2.0]))
    covered = slab + meoh
    is_ads = np.array([i >= n_clean for i in range(len(covered))], dtype=bool)
    covered.info["is_adsorbate"] = is_ads

    bonds = OmegaConf.structured(RawBondsConfig())
    cfg = Config(
        atoms=None,
        bonds=bonds,
        system=None,
        calculator=None,
        adsorption=AdsorptionSearchConfig(
            ladder="L2",
            use_rotamers=True,
            max_rotamers=8,
            dedup_method="local_bliss",
            exclude_adsorbate_atoms=True,
            max_per_core=3,
        ),
        substrate=SubstrateConfig(fix_mode="all", n_clean_substrate=n_clean),
        exploration=ExplConfig(maxtry=32, max_ncore_for_surface=3),
    )
    sys_cov = apply_substrate_policy_to_graph(
        cfg,
        System.from_ase(
            covered,
            parse_bonds=bonds,
            parse_atoms_is_outer_or_not=True,
            is_adsorbate=is_ads,
        ),
    )
    cores = _resolve_system_adsorption_cores(
        cfg,
        sys_cov,
        ads_cfg=cfg.adsorption,
        rng=np.random.default_rng(42),
        max_sites=24,
    )
    # Must discover multiple true substrate sites and NEVER include adsorbate
    # indices (>= n_clean).
    assert 4 <= len(cores) <= 24
    assert all(int(np.max(c)) < n_clean for c in cores)

    gas_h2o = Gas.from_name("H2O", parse_bonds=bonds)
    gas_meoh = Gas.from_name("CH3OH", parse_bonds=bonds)
    t0 = time.perf_counter()
    items_h2o = build_adsorption_items(cfg, sys_cov, gas_h2o, for_system="s1")
    items_meoh = build_adsorption_items(cfg, sys_cov, gas_meoh, for_system="s1")
    elapsed = time.perf_counter() - t0
    assert 1 <= len(items_h2o) <= 32
    assert 1 <= len(items_meoh) <= 32
    assert elapsed < 10.0, (
        f"Covered L2 adsorption took too long: {elapsed:.2f}s"
    )


def test_utils_adsorption_imports_standalone_without_cycle():
    """Importing ``rxnetgen.utils.adsorption`` first must not cycle."""
    import subprocess
    import sys

    proc = subprocess.run(
        [sys.executable, "-c", "import rxnetgen.utils.adsorption"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
