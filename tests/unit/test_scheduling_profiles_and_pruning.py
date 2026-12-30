# ruff: noqa: D100, D101, D102, D103, D104
"""Tests for OTF-KMC vs RxnGen scheduling, local masks, pruning."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from ase.build import add_adsorbate, fcc100, molecule
from ase.io import write as ase_write
from graphatoms.system import Cluster, System
from omegaconf import OmegaConf

from rxnetgen.config import (
    AseReadAtomsConfig,
    Config,
    EMTCalcConfig,
    EventConfig,
    ExplConfig,
    OptConfig,
    RawBondsConfig,
    RxnGenConfig,
    SiteConfig,
)
from rxnetgen.runner import ReactionNetworkGenerator
from rxnetgen.runner.common._incremental import IncrementalKMCState
from rxnetgen.runner.common._orchestrator import GlobalExplorationScheduler


def test_differentiated_otfkmc_vs_rxngen_scheduler_caps() -> None:
    """Verify OTF-KMC expands depth while RxnGen balances breadth."""
    slab = fcc100("Cu", size=(2, 2, 2), vacuum=10.0)
    bonds = OmegaConf.structured(RawBondsConfig())
    sys_obj = System.from_ase(
        slab, parse_bonds=bonds, parse_atoms_is_outer_or_not=True
    )
    c1 = Cluster.from_select(
        sys_obj,
        [0],
        env_threshold=5.0,
        max_moved_threshold=3.5,
        method="distance",
    )
    c2 = Cluster.from_select(
        sys_obj,
        [1],
        env_threshold=5.0,
        max_moved_threshold=3.5,
        method="distance",
    )

    cfg = Config(
        atoms=None,
        bonds=bonds,
        system=None,
        calculator=None,
        exploration=ExplConfig(
            batch_size=4,
            max_speculation_window=8,
            stopping_rule="legacy",
        ),
    )

    # OTF-KMC with P=16, 1 active cluster -> expands to saturate pool_size=16!
    sched_kmc = GlobalExplorationScheduler(
        cfg, max_inflight_per_cluster=4, pool_size=16, profile="otfkmc"
    )
    sched_kmc.register_surface_cluster(c1, for_system="s1")
    st_kmc = next(iter(sched_kmc.dimer_states.values()))
    assert sched_kmc._effective_dimer_cap(st_kmc, n_active=1) == 16

    # RxnGen with P=16, 8 active clusters -> zero-waste cap ceil(16/8)=2!
    sched_rg = GlobalExplorationScheduler(
        cfg, max_inflight_per_cluster=4, pool_size=16, profile="rxngen"
    )
    sched_rg.register_surface_cluster(c2, for_system="s1")
    st_rg = next(iter(sched_rg.dimer_states.values()))
    assert sched_rg._effective_dimer_cap(st_rg, n_active=8) == 2


@pytest.mark.parametrize("site_method", ["distance", "hop", "ase"])
def test_incremental_local_active_mask_supports_all_site_methods(
    site_method: str,
) -> None:
    """Verify local_active_mask_for_exploration for distance/hop/ase."""
    slab = fcc100("Cu", size=(10, 10, 2), vacuum=10.0)
    bonds = OmegaConf.structured(RawBondsConfig())
    sys_obj = System.from_ase(
        slab, parse_bonds=bonds, parse_atoms_is_outer_or_not=True
    )
    cfg = Config(
        atoms=None,
        bonds=bonds,
        system=None,
        calculator=None,
        site=SiteConfig(
            method=site_method,
            env_threshold=2.0 if site_method == "hop" else 3.0,
            max_moved_threshold=2.0,
        ),
        exploration=ExplConfig(optimization_for_system=False),
    )
    inc = IncrementalKMCState()
    inc.has_completed_full_exploration = True
    inc.last_perturbed_centers = np.array([slab.positions[0]], dtype=float)
    mask = inc.local_active_mask_for_exploration(cfg, sys_obj, min_natoms=32)
    assert mask is not None
    assert bool(mask[0]) is True
    assert int(np.count_nonzero(mask)) < len(sys_obj)


def test_rxngen_pruning_guardrails_and_streaming_frontier(
    tmp_path: Path,
) -> None:
    """Verify max_adsorbate_atoms/molecules/elements/systems/energy pruning."""
    slab = fcc100("Cu", size=(3, 3, 2), vacuum=10.0)
    n_sub = len(slab)
    slab_p = tmp_path / "slab.traj"
    ase_write(slab_p.as_posix(), slab)

    cfg: Config = OmegaConf.structured(  # type: ignore[assignment]
        Config(
            atoms=AseReadAtomsConfig(filename=slab_p.as_posix()),
            bonds=RawBondsConfig(),
            system={
                "_target_": "ase.io.read",
                "filename": slab_p.as_posix(),
            },
            calculator=EMTCalcConfig(),
            outputs=(tmp_path / "rg_prune").as_posix(),
            max_steps=0,
            run_type="rxngen",
            parallel="serial",
            restart=False,
            logfile="-",
            event=EventConfig(
                check_frequency=False,
                prefactor_mode="fixed",
                simplified_threshold=3.2,
            ),
            rxngen=RxnGenConfig(
                frontier_mode="streaming",
                max_adsorbate_molecules=1,
                max_adsorbate_atoms=3,
                max_systems=5,
                max_energy_above_min_ev=1.5,
                max_element_counts={"C": 1, "O": 1},
            ),
            optimizer=OptConfig(fmax=0.2, steps=5),
        )
    )
    bonds = OmegaConf.structured(RawBondsConfig())
    with ReactionNetworkGenerator(config=cfg) as rg:
        # Candidate with 1 CO (2 atoms, C=1, O=1) -> passes
        s_co = slab.copy()
        add_adsorbate(s_co, molecule("CO"), 1.85, "ontop")
        s_co.info["is_adsorbate"] = np.array(
            [i >= n_sub for i in range(len(s_co))], dtype=bool
        )
        sys_co = System.from_ase(s_co, parse_bonds=bonds).update_energetics(
            energy=-10.0, fmax=0.0, frequencies=None
        )
        ok, _ = rg._passes_rxngen_pruning(
            sys_co, current_count=2, min_energy_ev=-11.0
        )
        assert ok is True

        # Exceeds max_energy_above_min_ev=1.5 -> pruned!
        ok_e, reason_e = rg._passes_rxngen_pruning(
            sys_co, current_count=2, min_energy_ev=-12.0
        )
        assert ok_e is False and "energy" in reason_e

        # Exceeds max_systems=5 -> pruned!
        ok_s, reason_s = rg._passes_rxngen_pruning(
            sys_co, current_count=5, min_energy_ev=-11.0
        )
        assert ok_s is False and "max_systems" in reason_s

        # Candidate with 2 CO molecules -> pruned by atoms/mols/elements.
        s_2co = s_co.copy()
        add_adsorbate(s_2co, molecule("CO"), 1.85, (2.5, 2.5))
        s_2co.info["is_adsorbate"] = np.array(
            [i >= n_sub for i in range(len(s_2co))], dtype=bool
        )
        sys_2co = System.from_ase(s_2co, parse_bonds=bonds)
        ok_2, _ = rg._passes_rxngen_pruning(sys_2co, current_count=2)
        assert ok_2 is False
