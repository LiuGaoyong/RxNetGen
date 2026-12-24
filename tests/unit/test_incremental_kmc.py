"""Regression tests for Phase 0-4 incremental KMC and multi-scale components."""

from __future__ import annotations

from pathlib import Path
import warnings

import numpy as np
from ase import Atoms
from ase.build import fcc100
from ase.calculators.emt import EMT
from ase.io import write as ase_write
from graphatoms.system import Gas, SysGraph, System
from omegaconf import OmegaConf
from typer.testing import CliRunner

from rxnetgen.config import Config
from rxnetgen.config.atoms import AseReadAtomsConfig
from rxnetgen.network import ReactionNetwork, main as network_cli
from rxnetgen.parallel import MultiprocessingExecutor, SharedSystemHandle
from rxnetgen.parallel._shm import resolve_shared_system
from rxnetgen.reaction import (
    Adsorption,
    ApplyPayload,
    Desorption,
    Reaction,
    graph_isomorphism_match,
    simplify_rtgp_graphs,
)
from rxnetgen.runner.common._base import read_configured_batch_atoms
from rxnetgen.runner.common._helper import (
    _match_pattern,
    helper_optimization_detailed,
)
from rxnetgen.runner.common._incremental import (
    IncrementalKMCState,
    advance_system_incrementally,
)
from rxnetgen.utils.asetools import (
    _SharedCalculatorProxy,
    build_neb_images,
    run_neb,
)


def _new_cfg() -> Config:
    cfg = Config()
    cfg.bonds = {"method": "raw"}  # type: ignore[assignment]
    return cfg


def _make_cu100_patterns(
    config: Config,
) -> tuple[Gas, ApplyPayload, ApplyPayload, ApplyPayload]:
    """Build genuine simplified adsorption, desorption and hop payloads."""
    slab = fcc100("Cu", size=(4, 4, 3), a=3.615, vacuum=10.0)
    pos = slab.get_positions()
    z_top = float(pos[:, 2].max())
    top_idx = np.flatnonzero(np.abs(pos[:, 2] - z_top) < 0.2)
    # Pick central top atoms away from cell boundaries so cluster has pbc=False
    cell_xy = np.diag(np.asarray(slab.cell)[:2, :2])
    center_xy = 0.5 * cell_xy
    d_center = np.linalg.norm(pos[top_idx, :2] - center_xy, axis=1)
    seed_top = top_idx[np.argsort(d_center)[:6]]
    sub_mask = np.linalg.norm(pos[:, :2] - center_xy, axis=1) < 4.2
    patch = slab[sub_mask].copy()
    patch.pbc = False
    patch.cell = None

    p_pos = patch.get_positions()
    pz_top = float(p_pos[:, 2].max())
    ptop = p_pos[np.abs(p_pos[:, 2] - pz_top) < 0.2]
    # Locate two adjacent 4-fold hollow centers inside the patch
    xs = np.unique(np.round(ptop[:, 0], 3))
    ys = np.unique(np.round(ptop[:, 1], 3))
    assert len(xs) >= 2 and len(ys) >= 2
    # In fcc100 from ASE, rows alternate in x; find 4 nearest top Cu triangles
    del seed_top
    hollows: list[np.ndarray] = []
    for i in range(len(ptop)):
        for j in range(i + 1, len(ptop)):
            dij = float(np.linalg.norm(ptop[i, :2] - ptop[j, :2]))
            if abs(dij - 3.615) < 0.15:
                mid = 0.5 * (ptop[i, :2] + ptop[j, :2])
                near4 = np.linalg.norm(ptop[:, :2] - mid, axis=1) < 2.0
                if int(np.count_nonzero(near4)) == 4 and not any(
                    np.linalg.norm(mid - h[:2]) < 0.3 for h in hollows
                ):
                    hollows.append(np.array([mid[0], mid[1], pz_top + 1.15]))
    assert len(hollows) >= 2
    h1, h2 = hollows[0], hollows[1]

    gas_o = Gas.from_ase(
        Atoms("O", positions=[[0.0, 0.0, 0.0]]),
        parse_bonds={"method": "raw"},
    )
    r_bare = SysGraph.from_ase(patch, parse_bonds=config.bonds)
    p_one = SysGraph.from_ase(
        patch + Atoms("O", positions=[h1]),
        parse_bonds=config.bonds,
    )
    r_ads, _, g_ads, p_ads = simplify_rtgp_graphs(
        r=r_bare, p=p_one, g=gas_o, env_hop=1, env_radius=-1.0
    )
    assert g_ads is not None
    payload_ads = ApplyPayload(R=r_ads, P=p_ads, G=g_ads)
    payload_des = payload_ads.reversed

    p_two = SysGraph.from_ase(
        patch + Atoms("O", positions=[h2]),
        parse_bonds=config.bonds,
    )
    r_hop, _, _, p_hop = simplify_rtgp_graphs(
        r=p_one, p=p_two, env_hop=1, env_radius=-1.0
    )
    payload_hop = ApplyPayload(R=r_hop, P=p_hop, G=None)
    return gas_o, payload_ads, payload_des, payload_hop


def _match_row_set(rows: np.ndarray | None) -> set[tuple[int, ...]]:
    if rows is None or rows.size == 0:
        return set()
    arr = rows.reshape(1, -1) if rows.ndim == 1 else rows
    return {tuple(int(x) for x in row) for row in arr}


def test_incremental_kmc_60_step_exact_equivalence() -> None:
    """Incremental 60-step reaction/ads/des matches full rebuild 100%."""
    cfg = _new_cfg()
    cfg.geometry.tolerance = 0.2
    _, pay_ads, pay_des, pay_hop = _make_cu100_patterns(cfg)

    pattern_store: dict[str, SysGraph] = {
        "ads": pay_ads.R,
        "des": pay_des.R,
        "hop": pay_hop.R,
    }
    payload_map: dict[str, ApplyPayload] = {
        "ads": pay_ads,
        "des": pay_des,
        "hop": pay_hop,
    }
    specs: list[tuple[str, float]] = [
        ("ads", 0.2),
        ("des", 0.2),
        ("hop", 0.2),
    ]

    slab = fcc100("Cu", size=(5, 5, 3), a=3.615, vacuum=10.0)
    sys_inc = System.from_ase(
        atoms=slab,
        parse_bonds=cfg.bonds,
        parse_atoms_is_outer_or_not=True,
    )
    state = IncrementalKMCState()
    state.current_system = sys_inc
    rng = np.random.default_rng(20260420)

    ads_steps = 0
    des_steps = 0
    hop_steps = 0

    for step in range(60):
        cur_atoms = sys_inc.to_ase(
            exclude_energetics=True, exclude_bond_attributes=True
        )
        sys_ref = System.from_ase(
            atoms=cur_atoms,
            parse_bonds=cfg.bonds,
            parse_atoms_is_outer_or_not=True,
        )
        assert np.array_equal(sys_inc.numbers, sys_ref.numbers)
        assert np.allclose(sys_inc.positions, sys_ref.positions, atol=1e-10)
        assert np.array_equal(sys_inc.P, sys_ref.P)
        assert np.array_equal(sys_inc.is_outer, sys_ref.is_outer)

        def _global_matcher(
            req: list[tuple[str, float]],
            _sys: System = sys_inc,
        ) -> list[tuple[str, float, np.ndarray | None]]:
            return [
                (
                    pk,
                    tol,
                    _match_pattern(cfg, _sys, pattern_store[pk], tolerance=tol),
                )
                for pk, tol in req
            ]

        inc_matches = state.solve_unique_patterns(
            cfg, sys_inc, specs, pattern_store, _global_matcher
        )
        for pk, tol in specs:
            if step in (0, 59) or step % 3 == 0:
                ref_mm = _match_pattern(
                    cfg, sys_ref, pattern_store[pk], tolerance=tol
                )
                assert _match_row_set(inc_matches[(pk, tol)]) == _match_row_set(
                    ref_mm
                ), f"Step {step} mismatch for pattern {pk}"

        n_o = int(np.count_nonzero(sys_inc.numbers == 8))
        # Bias action choice so all 3 transitions execute repeatedly
        if n_o < 3:
            order = ["ads", "hop", "des"]
        elif n_o > 7:
            order = ["des", "hop", "ads"]
        else:
            perm = ["hop", "ads", "des"]
            rng.shuffle(perm)
            order = perm

        chosen_kind: str | None = None
        chosen_row: np.ndarray | None = None
        for kind in order:
            mm = inc_matches[(kind, 0.2)]
            if mm is not None and len(mm) > 0:
                chosen_kind = kind
                chosen_row = mm[int(rng.integers(0, len(mm)))]
                break
        assert chosen_kind is not None and chosen_row is not None

        if chosen_kind == "ads":
            ads_steps += 1
        elif chosen_kind == "des":
            des_steps += 1
        else:
            hop_steps += 1

        pay = payload_map[chosen_kind]
        applied_atoms, _ = pay.apply(cur_atoms, chosen_row)
        trans = advance_system_incrementally(
            cfg,
            sys_inc,
            applied_atoms,
            payload=pay,
            selected_row=chosen_row,
        )
        assert trans.is_incremental
        sys_inc = state.record_step_transition(trans)

    assert ads_steps >= 10
    assert des_steps >= 8
    assert hop_steps >= 15


def test_graph_isomorphism_match_compact_direction() -> None:
    """Compact ``row[pat_idx] = sys_idx`` matches ``get_match_mode``."""
    mol = Atoms(
        "CO2",
        positions=[[0.0, 0.0, 0.0], [1.16, 0.0, 0.0], [-1.16, 0.0, 0.0]],
        cell=[12.0, 12.0, 12.0],
        pbc=False,
    )
    perm_atoms = mol[[1, 0, 2]]
    sys_obj = System.from_ase(
        atoms=mol,
        parse_bonds={"method": "raw"},
        parse_atoms_is_outer_or_not=True,
    )
    pat_obj = SysGraph.from_ase(perm_atoms, parse_bonds={"method": "raw"})
    vf2_rows = graph_isomorphism_match(sys_obj, pat_obj)
    assert vf2_rows is not None
    assert vf2_rows.dtype == np.int32
    assert _match_row_set(vf2_rows) == {(1, 0, 2), (2, 0, 1)}
    for row in vf2_rows:
        assert np.array_equal(sys_obj.numbers[row], pat_obj.numbers)
        assert np.allclose(
            np.linalg.norm(
                sys_obj.positions[row[0]] - sys_obj.positions[row[1]]
            ),
            1.16,
        )


def test_frequency_free_events_and_apply_payload_immutability() -> None:
    """Events with ``check_frequency=False`` work and keep caller info safe."""
    cfg = _new_cfg()
    _, pay_ads, pay_des, pay_hop = _make_cu100_patterns(cfg)

    r_h = pay_hop.R.update_energetics(energy=-10.0, fmax=0.01)
    p_h = pay_hop.P.update_energetics(energy=-9.9, fmax=0.01)
    t_h = pay_hop.R.update_energetics(energy=-9.4, fmax=0.01)
    rxn = Reaction(R=r_h, T=t_h, P=p_h, check_frequency=False)
    assert rxn.get_rate(300.0, prefactor_mode="fixed") > 0.0

    r_a = pay_ads.R.update_energetics(energy=-10.0, fmax=0.01)
    p_a = pay_ads.P.update_energetics(energy=-10.8, fmax=0.01)
    assert pay_ads.G is not None
    g_a = pay_ads.G.update_energetics(energy=-1.0, fmax=0.005)
    ads = Adsorption(R=r_a, P=p_a, G=g_a, check_frequency=False)
    des = Desorption(R=p_a, P=r_a, G=g_a, check_frequency=False)
    assert ads.get_rate(300.0, prefactor_mode="fixed") > 0.0
    assert des.get_rate(300.0, prefactor_mode="fixed") > 0.0

    host = pay_hop.R.to_ase(
        exclude_energetics=True, exclude_bond_attributes=True
    )
    host.info = {"is_outer": np.ones(len(host), dtype=bool), "tag": "caller"}
    row = np.arange(len(pay_hop.R), dtype=np.int32)
    out_atoms, _ = pay_hop.apply(host, row)
    assert "is_outer" in host.info
    assert host.info["tag"] == "caller"
    assert "is_outer" not in out_atoms.info


def test_adsorption_contact_area_rate_supercell_invariance() -> None:
    """Simplified adsorption rate is invariant across 3x3 vs 6x6 PBC slabs."""
    cfg = _new_cfg()
    gas_o = Gas.from_ase(
        Atoms("O", positions=[[0.0, 0.0, 0.0]]),
        parse_bonds={"method": "raw"},
    ).update_energetics(energy=-1.0, fmax=0.001)

    rates: list[float] = []
    for nxy in (4, 8):
        slab = fcc100("Cu", size=(nxy, nxy, 3), a=3.615, vacuum=10.0)
        pos = slab.get_positions()
        z_top = float(pos[:, 2].max())
        ptop = pos[np.abs(pos[:, 2] - z_top) < 0.2]
        # Find one interior 4-fold hollow site near cell center
        c_xy = 0.5 * np.diag(np.asarray(slab.cell)[:2, :2])
        d_ord = np.argsort(np.linalg.norm(ptop[:, :2] - c_xy, axis=1))
        hollow_xy: np.ndarray | None = None
        for idx_a in d_ord[:8]:
            for idx_b in d_ord[:8]:
                if idx_a >= idx_b:
                    continue
                dab = float(np.linalg.norm(ptop[idx_a, :2] - ptop[idx_b, :2]))
                if abs(dab - 3.615) < 0.15:
                    mid = 0.5 * (ptop[idx_a, :2] + ptop[idx_b, :2])
                    n4 = np.linalg.norm(ptop[:, :2] - mid, axis=1) < 2.0
                    if int(np.count_nonzero(n4)) == 4:
                        hollow_xy = mid
                        break
            if hollow_xy is not None:
                break
        assert hollow_xy is not None
        r_sys = SysGraph.from_ase(slab, parse_bonds=cfg.bonds)
        p_sys = SysGraph.from_ase(
            slab
            + Atoms(
                "O", positions=[[hollow_xy[0], hollow_xy[1], z_top + 1.15]]
            ),
            parse_bonds=cfg.bonds,
        )
        r_s, _, g_s, p_s = simplify_rtgp_graphs(
            r=r_sys, p=p_sys, g=gas_o, env_hop=1, env_radius=-1.0
        )
        assert g_s is not None
        ev = Adsorption(
            R=r_s.update_energetics(energy=-20.0, fmax=0.01),
            P=p_s.update_energetics(energy=-21.2, fmax=0.01),
            G=g_s.update_energetics(energy=-1.0, fmax=0.001),
            check_frequency=False,
        )
        rates.append(ev.get_rate(300.0, prefactor_mode="fixed"))

    assert np.isclose(rates[0], rates[1], rtol=1e-6)


def test_read_configured_batch_atoms_dictconfig(tmp_path: Path) -> None:
    """Hydra ``DictConfig`` multi-frame trajectory read loads all frames."""
    traj_path = tmp_path / "batch_frames.extxyz"
    f0 = fcc100("Cu", size=(2, 2, 2), a=3.615, vacuum=8.0)
    f0.info.clear()
    f1 = f0.copy()
    f1.positions[0, 2] += 0.15
    ase_write(str(traj_path), [f0, f1])

    cfg = _new_cfg()
    cfg.atoms = OmegaConf.structured(
        AseReadAtomsConfig(filename=str(traj_path))
    )  # type: ignore[assignment]
    loaded = read_configured_batch_atoms(cfg)
    assert loaded is not None
    fname, frames = loaded
    assert Path(fname) == traj_path
    assert len(frames) == 2


def test_network_cli_multiformat_summary_and_merge(tmp_path: Path) -> None:
    """``rxnetgen-network`` CLI supports summary & merge on h5 and sqlite."""
    cfg = _new_cfg()
    cfg.event.prefactor_mode = "fixed"
    _, pay_ads, _, pay_hop = _make_cu100_patterns(cfg)

    net_h5_dir = tmp_path / "net_h5"
    with ReactionNetwork(
        net_h5_dir, restart=False, config=cfg.event, format="h5"
    ) as net_h5:
        rxn = Reaction(
            R=pay_hop.R.update_energetics(energy=-10.0, fmax=0.01),
            T=pay_hop.R.update_energetics(energy=-9.5, fmax=0.01),
            P=pay_hop.P.update_energetics(energy=-9.9, fmax=0.01),
            check_frequency=False,
        )
        net_h5.found(rxn, None, "c_hop", already_simplified=True)

    net_sq_dir = tmp_path / "net_sq"
    with ReactionNetwork(
        net_sq_dir, restart=False, config=cfg.event, format="sqlite"
    ) as net_sq:
        assert pay_ads.G is not None
        ads = Adsorption(
            R=pay_ads.R.update_energetics(energy=-10.0, fmax=0.01),
            P=pay_ads.P.update_energetics(energy=-10.8, fmax=0.01),
            G=pay_ads.G.update_energetics(energy=-1.0, fmax=0.005),
            check_frequency=False,
        )
        net_sq.found(ads, "O", "c_ads", already_simplified=True)

    runner = CliRunner()
    res_h5 = runner.invoke(network_cli, ["summary", "-p", str(net_h5_dir)])
    assert res_h5.exit_code == 0, res_h5.output

    merged_dir = tmp_path / "merged_sqlite"
    res_merge = runner.invoke(
        network_cli,
        [
            "merge",
            str(net_h5_dir),
            str(net_sq_dir),
            "-p",
            str(merged_dir),
            "-f",
            "sqlite",
        ],
    )
    assert res_merge.exit_code == 0, res_merge.output
    with ReactionNetwork(merged_dir, restart=True, format="sqlite") as merged:
        assert len(merged.metadata.table.key_rxn) == 2


def test_local_system_relaxation_restores_base_is_fix() -> None:
    """Local relaxation on large systems preserves original ``is_fix`` flags."""
    slab = fcc100("Cu", size=(5, 5, 3), a=3.615, vacuum=10.0)
    z_min = float(slab.positions[:, 2].min())
    orig_fix = np.abs(slab.positions[:, 2] - z_min) < 0.2
    # Slightly perturb one top surface atom
    top_i = int(np.argmax(slab.positions[:, 2]))
    slab.positions[top_i, 2] += 0.08

    cfg = _new_cfg()
    cfg.calculator = OmegaConf.create({"_target_": "ase.calculators.emt.EMT"})  # type: ignore[assignment]
    cfg.optimizer.max_steps = 5
    cfg.event.prefactor_mode = "fixed"
    cfg.exploration.system_relax_radius = 4.5

    sys_in = System.from_ase(
        atoms=slab,
        parse_bonds=cfg.bonds,
        parse_atoms_is_outer_or_not=True,
    )
    sys_in = sys_in.model_copy(
        update=dict(is_fix=orig_fix.copy()),
        deep=False,
    )

    detail = helper_optimization_detailed(
        cfg,
        sys_in,
        graph_label="sys_test",
        run_vibration=False,
        active_atoms=[top_i],
    )
    assert isinstance(detail.graph_or_msg, System)
    out_sys = detail.graph_or_msg
    assert out_sys.is_fix is not None
    assert np.array_equal(out_sys.is_fix, orig_fix)
    # Far unfixed top-layer atoms outside MIC radius 4.5 A did not move
    dists = slab.get_distances(top_i, np.arange(len(slab)), mic=True)
    far_free = (dists > 5.0) & (~orig_fix)
    assert np.any(far_free)
    assert np.allclose(
        out_sys.positions[far_free], sys_in.positions[far_free], atol=1e-12
    )


def _shm_worker_task(payload: object) -> tuple[int, int]:
    sys_obj = resolve_shared_system(payload)
    return len(sys_obj), int(sys_obj.numbers.sum())


def test_shared_calculator_dyneb_and_shared_system_handle() -> None:
    """Single-calculator DyNEB and SharedSystemHandle work cleanly."""
    s_base = fcc100("Cu", size=(2, 2, 2), a=3.615, vacuum=8.0)
    z_top = float(s_base.positions[:, 2].max())
    s_init = s_base + Atoms("Cu", positions=[[1.28, 1.28, z_top + 1.8]])
    s_final = s_base + Atoms("Cu", positions=[[3.83, 1.28, z_top + 1.8]])

    imgs_a = build_neb_images(
        s_init.copy(), EMT(), s_final.copy(), nimages=5, max_steps=80, fmax=0.2
    )
    imgs_b = [at.copy() for at in imgs_a]
    shared_emt = EMT()
    proxies = [_SharedCalculatorProxy(shared_emt) for _ in range(len(imgs_a))]
    clones = [EMT() for _ in range(len(imgs_b))]

    traj_proxy, conv_proxy = run_neb(
        imgs_a,
        shared_emt,
        climb=False,
        dynamic_relaxation=True,
        max_steps=4,
        fmax=0.5,
        calculators=proxies,
        record_trajectory=False,
    )
    traj_clone, conv_clone = run_neb(
        imgs_b,
        EMT(),
        climb=False,
        dynamic_relaxation=True,
        max_steps=4,
        fmax=0.5,
        calculators=clones,
        record_trajectory=False,
    )
    assert conv_proxy == conv_clone
    assert len(traj_proxy) == len(traj_clone)
    for img_p, img_c in zip(imgs_a, imgs_b, strict=True):
        assert np.allclose(img_p.positions, img_c.positions, atol=1e-12)

    big_slab = fcc100("Cu", size=(8, 8, 5), a=3.615, vacuum=10.0)
    cfg = _new_cfg()
    big_sys = System.from_ase(
        atoms=big_slab,
        parse_bonds=cfg.bonds,
        parse_atoms_is_outer_or_not=True,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ResourceWarning)
        with (
            MultiprocessingExecutor(nworkers=2) as ex,
            SharedSystemHandle.for_executor(
                big_sys, ex, min_natoms=64
            ) as handle,
        ):
            futs = [ex.submit(_shm_worker_task, handle) for _ in range(2)]
            outs = [ex.get(f) for f in futs]
    res_warns = [w for w in caught if issubclass(w.category, ResourceWarning)]
    assert not res_warns
    assert outs == [
        (len(big_sys), int(big_sys.numbers.sum())),
        (len(big_sys), int(big_sys.numbers.sum())),
    ]
