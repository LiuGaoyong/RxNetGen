"""Multi-scale (3,600 / 10,000 / 30,276 atoms) incremental KMC benchmark.

Benchmarks per-step System update + compact pattern-matching latency and
``tracemalloc`` peak memory allocation across periodic fcc(100) Cu slabs of
3.6k, 10k and 30.3k atoms, comparing:

1. Baseline global rebuild (``System.from_ase`` + global ``_match_pattern``);
2. Incremental engine (``advance_system_incrementally`` +
   ``IncrementalKMCState.solve_unique_patterns``) on ``graphatoms 4.1.0``.
"""

from __future__ import annotations

import argparse
from time import perf_counter
import tracemalloc

import numpy as np
from ase import Atoms
from ase.build import fcc100
from graphatoms.system import Gas, SysGraph, System

from rxnetgen.config import Config
from rxnetgen.reaction import ApplyPayload, simplify_rtgp_graphs
from rxnetgen.runner.common._helper import _match_pattern
from rxnetgen.runner.common._incremental import (
    IncrementalKMCState,
    advance_system_incrementally,
)


def _build_cu100_test_patterns(
    config: Config,
    *,
    nz: int = 4,
) -> tuple[dict[str, SysGraph], dict[str, ApplyPayload]]:
    """Construct simplified ontop adsorption, desorption and hop payloads."""
    slab = fcc100("Cu", size=(6, 6, nz), a=3.615, vacuum=10.0)
    pos = slab.get_positions()
    z_top = float(pos[:, 2].max())
    top_idx = np.flatnonzero(np.abs(pos[:, 2] - z_top) < 0.2)
    center_xy = 0.5 * np.diag(np.asarray(slab.cell)[:2, :2])
    ord_c = top_idx[
        np.argsort(np.linalg.norm(pos[top_idx, :2] - center_xy, axis=1))
    ]
    site_a = int(ord_c[0])
    site_b: int | None = None
    for cand in ord_c[1:]:
        d_ab = float(np.linalg.norm(pos[int(cand), :2] - pos[site_a, :2]))
        if abs(d_ab - 3.615 / np.sqrt(2.0)) < 0.15:
            site_b = int(cand)
            break
    assert site_b is not None

    h1 = pos[site_a] + np.array([0.0, 0.0, 1.82])
    h2 = pos[site_b] + np.array([0.0, 0.0, 1.82])
    gas_o = Gas.from_ase(
        Atoms("O", positions=[[0.0, 0.0, 0.0]]),
        parse_bonds={"method": "raw"},
    )
    r_bare = SysGraph.from_ase(slab, parse_bonds=config.bonds)
    p_one = SysGraph.from_ase(
        slab + Atoms("O", positions=[h1]),
        parse_bonds=config.bonds,
    )
    r_ads, _, g_ads, p_ads = simplify_rtgp_graphs(
        r=r_bare, p=p_one, g=gas_o, env_hop=1, env_radius=-1.0
    )
    assert g_ads is not None
    pay_ads = ApplyPayload(R=r_ads, P=p_ads, G=g_ads)
    pay_des = pay_ads.reversed

    p_two = SysGraph.from_ase(
        slab + Atoms("O", positions=[h2]),
        parse_bonds=config.bonds,
    )
    r_hop, _, _, p_hop = simplify_rtgp_graphs(
        r=p_one, p=p_two, env_hop=1, env_radius=-1.0
    )
    pay_hop = ApplyPayload(R=r_hop, P=p_hop, G=None)

    patterns = {"ads": pay_ads.R, "des": pay_des.R, "hop": pay_hop.R}
    payloads = {"ads": pay_ads, "des": pay_des, "hop": pay_hop}
    return patterns, payloads


def _row_set(rows: np.ndarray | None) -> set[tuple[int, ...]]:
    if rows is None or rows.size == 0:
        return set()
    arr = rows.reshape(1, -1) if rows.ndim == 1 else rows
    return {tuple(int(x) for x in r) for r in arr}


def _measure_inc_step(
    cfg: Config,
    state: IncrementalKMCState,
    sys_inc: System,
    next_atoms: Atoms,
    pay: ApplyPayload,
    chosen_row: np.ndarray,
    specs: list[tuple[str, float]],
    patterns: dict[str, SysGraph],
    *,
    trace_mem: bool = False,
) -> tuple[
    System,
    dict[tuple[str, float], np.ndarray | None],
    float,
    float | None,
]:
    if trace_mem:
        tracemalloc.start()
    t0 = perf_counter()
    trans = advance_system_incrementally(
        cfg, sys_inc, next_atoms, payload=pay, selected_row=chosen_row
    )
    assert trans.is_incremental
    sys_next = state.record_step_transition(trans)

    def _step_matcher(
        req: list[tuple[str, float]],
        _s: System = sys_next,
    ) -> list[tuple[str, float, np.ndarray | None]]:
        return [
            (pk, tol, _match_pattern(cfg, _s, patterns[pk], tolerance=tol))
            for pk, tol in req
        ]

    matches = state.solve_unique_patterns(
        cfg, sys_next, specs, patterns, _step_matcher
    )
    dt_ms = (perf_counter() - t0) * 1000.0
    peak_mb: float | None = None
    if trace_mem:
        _, peak_b = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        peak_mb = peak_b / (1024.0 * 1024.0)
    return sys_next, matches, dt_ms, peak_mb


def _measure_full_step(
    cfg: Config,
    next_atoms: Atoms,
    specs: list[tuple[str, float]],
    patterns: dict[str, SysGraph],
    *,
    trace_mem: bool = False,
) -> tuple[
    dict[tuple[str, float], np.ndarray | None],
    float,
    float | None,
]:
    if trace_mem:
        tracemalloc.start()
    t0 = perf_counter()
    sys_full = System.from_ase(
        atoms=next_atoms,
        parse_bonds=cfg.bonds,
        parse_atoms_is_outer_or_not=True,
    )
    full_matches = {
        (pk, tol): _match_pattern(cfg, sys_full, patterns[pk], tolerance=tol)
        for pk, tol in specs
    }
    dt_ms = (perf_counter() - t0) * 1000.0
    peak_mb: float | None = None
    if trace_mem:
        _, peak_b = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        peak_mb = peak_b / (1024.0 * 1024.0)
    return full_matches, dt_ms, peak_mb


def _run_scale_case(
    nxy: int,
    nz: int,
    n_steps: int,
) -> dict[str, float | int]:
    """Benchmark one ``(nxy, nxy, nz)`` slab over ``n_steps`` KMC steps."""
    cfg = Config()
    cfg.bonds = {"method": "raw"}  # type: ignore[assignment]
    cfg.geometry.tolerance = 0.0
    patterns, payloads = _build_cu100_test_patterns(cfg, nz=nz)
    specs = [(k, 0.0) for k in ("ads", "des", "hop")]

    slab = fcc100("Cu", size=(nxy, nxy, nz), a=3.615, vacuum=10.0)
    n_atoms_init = len(slab)

    sys_inc = System.from_ase(
        atoms=slab,
        parse_bonds=cfg.bonds,
        parse_atoms_is_outer_or_not=True,
    )
    state = IncrementalKMCState()
    state.current_system = sys_inc

    def _init_matcher(
        req: list[tuple[str, float]],
    ) -> list[tuple[str, float, np.ndarray | None]]:
        return [
            (pk, tol, _match_pattern(cfg, sys_inc, patterns[pk], tolerance=tol))
            for pk, tol in req
        ]

    inc_matches = state.solve_unique_patterns(
        cfg, sys_inc, specs, patterns, _init_matcher
    )

    rng = np.random.default_rng(42)
    action_cycle = ["ads", "ads", "hop", "hop", "des", "hop"]

    inc_times: list[float] = []
    full_times: list[float] = []
    inc_peak_mb = 0.0
    full_peak_mb = 0.0

    cur_atoms = slab.copy()
    for step_idx in range(n_steps):
        want_kind = action_cycle[step_idx % len(action_cycle)]
        mm = inc_matches.get((want_kind, 0.0))
        if mm is None or len(mm) == 0:
            want_kind = "ads"
            mm = inc_matches[("ads", 0.0)]
        assert mm is not None and len(mm) > 0
        chosen_row = mm[int(rng.integers(0, len(mm)))]
        pay = payloads[want_kind]
        next_atoms, _ = pay.apply(cur_atoms, chosen_row)

        do_mem = step_idx == n_steps - 1
        sys_inc, inc_matches, dt_inc, p_inc = _measure_inc_step(
            cfg,
            state,
            sys_inc,
            next_atoms,
            pay,
            chosen_row,
            specs,
            patterns,
            trace_mem=do_mem,
        )
        if not do_mem:
            inc_times.append(dt_inc)
        elif p_inc is not None:
            inc_peak_mb = p_inc

        # Time 1 clean full rebuild at step 0, and trace peak memory at end
        if step_idx == 0 or do_mem:
            full_matches, dt_full, p_full = _measure_full_step(
                cfg, next_atoms, specs, patterns, trace_mem=do_mem
            )
            if not do_mem:
                full_times.append(dt_full)
            elif p_full is not None:
                full_peak_mb = p_full
            for spec in specs:
                assert _row_set(inc_matches[spec]) == _row_set(
                    full_matches[spec]
                ), f"Mismatch on N={n_atoms_init} step={step_idx} {spec}"

        cur_atoms = next_atoms

    mean_inc = float(np.mean(inc_times))
    mean_full = float(np.mean(full_times))
    return {
        "n_atoms": n_atoms_init,
        "steps": n_steps,
        "full_ms": mean_full,
        "inc_ms": mean_inc,
        "speedup": mean_full / max(mean_inc, 1e-9),
        "full_peak_mb": full_peak_mb,
        "inc_peak_mb": inc_peak_mb,
        "mem_ratio": full_peak_mb / max(inc_peak_mb, 1e-9),
    }


def main() -> None:
    """Run 3.6k / 10k / 30.3k atom multi-scale incremental KMC benchmark."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--steps",
        type=int,
        default=6,
        help="KMC transitions per system scale (default: 6).",
    )
    args = parser.parse_args()

    cases = [(30, 4), (50, 4), (87, 4)]
    print(
        f"{'Atoms':>8} | {'Full (ms)':>10} | {'Incr (ms)':>10} | "
        f"{'Speedup':>8} | {'Full Peak MB':>12} | {'Incr Peak MB':>12}"
    )
    print("-" * 74)
    for nxy, nz in cases:
        stats = _run_scale_case(nxy, nz, max(2, int(args.steps)))
        print(
            f"{int(stats['n_atoms']):8d} | "
            f"{float(stats['full_ms']):10.2f} | "
            f"{float(stats['inc_ms']):10.2f} | "
            f"{float(stats['speedup']):7.2f}x | "
            f"{float(stats['full_peak_mb']):12.2f} | "
            f"{float(stats['inc_peak_mb']):12.2f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
