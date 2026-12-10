#!/usr/bin/env python3
"""Reproducible Ray scaling & efficiency benchmark on Pd344 (Pd-Cluster).

Benchmarks the Ray parallel backend on ``examples/Pd-Cluster/structure.xyz``
(344-atom Pd octahedron with 8 unique surface sites) across worker counts,
comparing:

* Strong scaling across worker counts (``1, 2, 4, auto`` or custom list).
* ``ray_worker_mode="actor_pool"`` vs ``"stateless_tasks"`` (optional).
* Driver/Actor CPU headroom (``ray_reserve_driver_cpus=-1`` vs ``0``).
* Optional CO adsorption workload (tests parallel ``_init_gases`` and compact
  ``adsorbate_atoms`` dispatch) and multi-step ``rxngen`` (tests parallel
  ``analysis_batch`` and dynamic match/apply chunking).
* Bit-for-bit event-hash reproducibility across all worker counts.

Usage:
    RAY_ENABLE_UV_RUN_RUNTIME_ENV=0 uv run --no-sync python \\
        examples/Pd-Cluster/benchmark_ray_scaling.py

    RAY_ENABLE_UV_RUN_RUNTIME_ENV=0 uv run --no-sync python \\
        examples/Pd-Cluster/benchmark_ray_scaling.py \\
        --preset standard --workers 1,2,4,auto --compare-modes --with-gas
"""

from __future__ import annotations

import argparse
import os
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("RAY_ENABLE_UV_RUN_RUNTIME_ENV", "0")

import ray
from ase.io import read
from omegaconf import OmegaConf

from rxnetgen.config import (
    AseReadAtomsConfig,
    Config,
    EMTCalcConfig,
    RawBondsConfig,
)
from rxnetgen.runner.common._helper import (
    _tolerance_for_cluster,
    compute_match_unique_chunk,
    pattern_can_match_system,
    system_match_signature,
)
from rxnetgen.runner.otfkmc import OTFKMC
from rxnetgen.runner.ray._tasks import actor_call
from rxnetgen.runner.ray.otfkmc import RayOTFKMC
from rxnetgen.runner.ray.rxngen import RayReactionNetworkGenerator

THIS_DIR = Path(__file__).resolve().parent
STRUCTURE_PATH = THIS_DIR / "structure.xyz"

PRESETS: dict[str, dict[str, float | int]] = {
    "fast": {
        "env_threshold": 10.0,
        "max_moved_threshold": 5.0,
        "maxtry": 8,
        "batch_size": 4,
        "nfibonacci": 4,
    },
    "standard": {
        "env_threshold": 12.0,
        "max_moved_threshold": 6.0,
        "maxtry": 16,
        "batch_size": 8,
        "nfibonacci": 6,
    },
    "full": {
        "env_threshold": 15.0,
        "max_moved_threshold": 8.0,
        "maxtry": 32,
        "batch_size": 16,
        "nfibonacci": 10,
    },
}


@dataclass
class BenchResult:
    """Timing and reproducibility metrics for one backend configuration."""

    backend: str
    label: str
    worker_mode: str
    req_workers: int
    reserve_cpus: int
    pool_size: int
    init_s: float
    explore_s: float
    match_s: float
    total_s: float
    n_events: int
    n_matches: int
    event_hashes: tuple[str, ...]


def _parse_workers_arg(spec: str, host_cpus: int) -> list[tuple[int, int, str]]:
    """Parse ``--workers`` into ``(parallel_workers, reserve_cpus, label)``."""
    out: list[tuple[int, int, str]] = []
    for raw in spec.split(","):
        tok = raw.strip().lower()
        if not tok:
            continue
        if tok == "auto":
            out.append((0, -1, "auto(reserve=1)"))
        elif tok == "full":
            out.append((0, 0, f"all({host_cpus},reserve=0)"))
        else:
            n = max(1, int(tok))
            out.append((n, 0, f"w={n}"))
    return out


def _build_config(
    *,
    outputs: str,
    preset: dict[str, float | int],
    req_workers: int,
    reserve_cpus: int,
    worker_mode: str,
    with_gas: bool,
    run_type: str,
    stopping_rule: str,
    parallel: str = "ray",
    max_steps: int = 2,
) -> Config:
    cfg = OmegaConf.structured(
        Config(
            outputs=outputs,
            restart=False,
            run_type=run_type,
            max_steps=max_steps,
            parallel=parallel,
            parallel_workers=req_workers,
            parallel_ncpus_for_tasks=1,
            ray_worker_mode=worker_mode,
            ray_reserve_driver_cpus=reserve_cpus,
            pin_worker_threads=True,
            loglevel="warning",
            calculator=EMTCalcConfig(),
            bonds=RawBondsConfig(),
            atoms=AseReadAtomsConfig(filename=str(STRUCTURE_PATH)),
            system={"_target_": "graphatoms.system.System.from_ase"},
        )
    )
    cfg.site.env_threshold = float(preset["env_threshold"])
    cfg.site.max_moved_threshold = float(preset["max_moved_threshold"])
    cfg.exploration.maxtry = int(preset["maxtry"])
    cfg.exploration.batch_size = int(preset["batch_size"])
    cfg.exploration.nfibonacci = int(preset["nfibonacci"])
    cfg.exploration.stopping_rule = stopping_rule
    cfg.exploration.plateau_batches = 2
    cfg.exploration.rng_seed = 42
    cfg.exploration.record_trajectories = False
    cfg.exploration.skip_product_vib_on_known = True
    cfg.event.vib_mode = "dimer_mask"
    if with_gas:
        cfg.event.gas_sticking = {"CO": 1.0}
        cfg.initial_gas_pressure = {"CO": 101325.0}
    else:
        cfg.event.gas_sticking = {}
        cfg.initial_gas_pressure = {}
    return cfg


def _solve_local_matching(runner: OTFKMC, sys_obj) -> int:
    """Measure local (serial/multiprocessing) pre-filtered unique matching."""
    sys_sig = system_match_signature(sys_obj)
    use_tol = float(runner.config.geometry.tolerance) > 0.0
    reuse_mode = str(
        getattr(runner.config.event, "reuse_mode", "subgraph")
    ).lower()
    pat_store = {}
    pat_to_rxns: dict[tuple[str, float], list[tuple[str, bool]]] = {}
    for rxn_key in runner.network.metadata.table.key_rxn:
        info = runner.network.read_event_info(rxn_key)
        tol = (
            float(
                _tolerance_for_cluster(
                    runner.config, runner.network, info.for_cluster
                )
            )
            if use_tol
            else 0.0
        )
        for is_fwd, pk in ((True, info.key_r), (False, info.key_p)):
            if pk not in pat_store:
                pat_store[pk] = runner.network.read_sysgraph(pk, "minima", True)
            if pattern_can_match_system(
                sys_sig, pat_store[pk], tolerance=tol, reuse_mode=reuse_mode
            ):
                pat_to_rxns.setdefault((pk, tol), []).append((rxn_key, is_fwd))
    unique_specs = list(pat_to_rxns.keys())
    res = compute_match_unique_chunk(
        runner.config, sys_obj, unique_specs, pat_store
    )
    matched = 0
    for pk, tol, arr in res:
        if arr is not None:
            matched += len(pat_to_rxns[(pk, tol)])
    return matched


def run_otfkmc_case(
    *,
    atoms,
    backend: str = "ray",
    label: str,
    preset: dict[str, float | int],
    req_workers: int,
    reserve_cpus: int,
    worker_mode: str,
    with_gas: bool,
    stopping_rule: str,
) -> BenchResult:
    """Run one cold-to-warm Pd344 exploration + matching benchmark."""
    if backend == "ray" and ray.is_initialized():
        ray.shutdown()
    with tempfile.TemporaryDirectory(prefix=f"rxnetgen_pd344_{backend}_") as td:
        cfg = _build_config(
            outputs=td,
            preset=preset,
            req_workers=req_workers,
            reserve_cpus=reserve_cpus,
            worker_mode=worker_mode,
            with_gas=with_gas,
            run_type="otfkmc",
            stopping_rule=stopping_rule,
            parallel=backend,
        )
        if backend == "ray":
            t0 = time.perf_counter()
            runner = RayOTFKMC(config=cfg)
            t_init = time.perf_counter() - t0
            pool_size = runner.worker_pool.size

            sys_obj = runner.get_system_for(atoms)
            t_e0 = time.perf_counter()
            ok, _ = runner.explore(sys_obj)
            t_expl = time.perf_counter() - t_e0
            if not ok:
                raise RuntimeError(f"Exploration failed for case {label}")

            t_m0 = time.perf_counter()
            matches = runner._solve_matching(sys_obj)
            t_match = time.perf_counter() - t_m0

            rxn_keys = tuple(sorted(actor_call(runner.actor, "key_rxn")))
            n_matches = len(matches)
            runner.close()
            ray.shutdown()
            mode_label = worker_mode
        else:
            t0 = time.perf_counter()
            local_runner = OTFKMC(config=cfg)
            t_init = time.perf_counter() - t0
            pool_size = local_runner._window_size()
            try:
                sys_obj = local_runner.get_system_for(atoms)
                t_e0 = time.perf_counter()
                ok, _ = local_runner.explore(sys_obj)
                t_expl = time.perf_counter() - t_e0
                if not ok:
                    raise RuntimeError(f"Exploration failed for case {label}")

                t_m0 = time.perf_counter()
                n_matches = _solve_local_matching(local_runner, sys_obj)
                t_match = time.perf_counter() - t_m0
                rxn_keys = tuple(
                    sorted(local_runner.network.metadata.table.key_rxn)
                )
            finally:
                local_runner.executor.shutdown()
            mode_label = "in_process" if backend == "serial" else "process_pool"

        return BenchResult(
            backend=backend,
            label=label,
            worker_mode=mode_label,
            req_workers=req_workers,
            reserve_cpus=reserve_cpus,
            pool_size=pool_size,
            init_s=t_init,
            explore_s=t_expl,
            match_s=t_match,
            total_s=t_expl + t_match,
            n_events=len(rxn_keys),
            n_matches=n_matches,
            event_hashes=rxn_keys,
        )


def run_rxngen_case(
    *,
    label: str,
    preset: dict[str, float | int],
    req_workers: int,
    reserve_cpus: int,
    worker_mode: str,
    stopping_rule: str,
    max_steps: int,
) -> tuple[int, float, int]:
    """Run a multi-step RayReactionNetworkGenerator benchmark."""
    if ray.is_initialized():
        ray.shutdown()
    with tempfile.TemporaryDirectory(prefix="rxnetgen_pd344_rxngen_") as td:
        cfg = _build_config(
            outputs=td,
            preset=preset,
            req_workers=req_workers,
            reserve_cpus=reserve_cpus,
            worker_mode=worker_mode,
            with_gas=False,
            run_type="rxngen",
            stopping_rule=stopping_rule,
            max_steps=max_steps,
        )
        cfg.geometry.tolerance = 0.15
        runner = RayReactionNetworkGenerator(config=cfg)
        pool_size = runner.worker_pool.size
        t0 = time.perf_counter()
        runner.run()
        elapsed = time.perf_counter() - t0
        n_events = len(actor_call(runner.actor, "key_rxn"))
        runner.close()
        ray.shutdown()
        return pool_size, elapsed, n_events


def _default_worker_spec(host_cpus: int) -> str:
    if host_cpus <= 2:
        return "1,2"
    if host_cpus <= 4:
        return "1,2,auto"
    if host_cpus <= 8:
        return "1,2,4,auto"
    return "1,4,8,16,auto"


def main() -> None:
    """CLI entrypoint for the Pd344 Ray scaling benchmark."""
    host_cpus = os.cpu_count() or 4
    parser = argparse.ArgumentParser(
        description="Benchmark Ray parallel backend scaling on Pd344."
    )
    parser.add_argument(
        "--preset",
        choices=tuple(PRESETS.keys()),
        default="fast",
        help="Site cutoff & dimer budget preset (default: fast).",
    )
    parser.add_argument(
        "--backends",
        default="ray",
        help=(
            "Comma-separated backends from {serial,multiprocessing,ray} or "
            "'all' (default: ray)."
        ),
    )
    parser.add_argument(
        "--workers",
        default=_default_worker_spec(host_cpus),
        help=(
            "Comma-separated worker specs: ints, 'auto' (reserve=1), "
            "or 'full' (reserve=0). Default adapts to host CPUs."
        ),
    )
    parser.add_argument(
        "--stopping-rule",
        choices=("fixed_budget", "legacy", "batch_plateau"),
        default="fixed_budget",
        help="Stopping rule for fair strong scaling (default: fixed_budget).",
    )
    parser.add_argument(
        "--compare-modes",
        action="store_true",
        help="Also compare stateless_tasks and reserve=0 at max workers.",
    )
    parser.add_argument(
        "--with-gas",
        action="store_true",
        help="Include CO adsorption (parallel gas opt & compact ads).",
    )
    parser.add_argument(
        "--rxngen",
        action="store_true",
        help="Also run a 2-step pipelined RayReactionNetworkGenerator check.",
    )
    args = parser.parse_args()

    preset = PRESETS[args.preset]
    atoms = read(STRUCTURE_PATH)
    cases = _parse_workers_arg(args.workers, host_cpus)
    raw_backends = [
        b.strip().lower() for b in args.backends.split(",") if b.strip()
    ]
    backends = (
        ["serial", "multiprocessing", "ray"]
        if "all" in raw_backends
        else raw_backends
    )

    print(
        f"Pd344 Backend Scaling Benchmark | backends={','.join(backends)} "
        f"host_cpus={host_cpus} preset={args.preset} "
        f"(env={preset['env_threshold']}, mov={preset['max_moved_threshold']}, "
        f"maxtry={preset['maxtry']}, batch={preset['batch_size']}) "
        f"rule={args.stopping_rule} gas={'CO' if args.with_gas else 'none'}"
    )
    print("-" * 112)

    results: list[BenchResult] = []
    for backend in backends:
        if backend == "serial":
            results.append(
                run_otfkmc_case(
                    atoms=atoms,
                    backend="serial",
                    label="w=1",
                    preset=preset,
                    req_workers=1,
                    reserve_cpus=0,
                    worker_mode="in_process",
                    with_gas=args.with_gas,
                    stopping_rule=args.stopping_rule,
                )
            )
            continue
        for req_w, resv, lbl in cases:
            results.append(
                run_otfkmc_case(
                    atoms=atoms,
                    backend=backend,
                    label=lbl,
                    preset=preset,
                    req_workers=req_w,
                    reserve_cpus=resv,
                    worker_mode="actor_pool",
                    with_gas=args.with_gas,
                    stopping_rule=args.stopping_rule,
                )
            )
        if backend == "ray" and args.compare_modes:
            results.append(
                run_otfkmc_case(
                    atoms=atoms,
                    backend="ray",
                    label="auto(stateless)",
                    preset=preset,
                    req_workers=0,
                    reserve_cpus=-1,
                    worker_mode="stateless_tasks",
                    with_gas=args.with_gas,
                    stopping_rule=args.stopping_rule,
                )
            )
            if host_cpus >= 4:
                results.append(
                    run_otfkmc_case(
                        atoms=atoms,
                        backend="ray",
                        label=f"all({host_cpus},reserve=0)",
                        preset=preset,
                        req_workers=0,
                        reserve_cpus=0,
                        worker_mode="actor_pool",
                        with_gas=args.with_gas,
                        stopping_rule=args.stopping_rule,
                    )
                )

    baseline = results[0]
    header = (
        f"{'Backend':<15} {'Case':<18} {'Mode':<15} {'P':>3} {'Init(s)':>8} "
        f"{'Explore(s)':>10} {'Match(s)':>9} {'Speedup':>8} "
        f"{'Eff(%)':>7} {'Events':>6} {'Parity':>7}"
    )
    print(header)
    print("-" * len(header))
    for r in results:
        speedup = baseline.explore_s / max(r.explore_s, 1e-9)
        eff = 100.0 * speedup / max(r.pool_size, 1)
        parity = "EXACT" if r.event_hashes == baseline.event_hashes else "DIFF"
        print(
            f"{r.backend:<15} {r.label:<18} {r.worker_mode:<15} "
            f"{r.pool_size:>3d} {r.init_s:>8.2f} {r.explore_s:>10.2f} "
            f"{r.match_s:>9.3f} {speedup:>7.2f}x {eff:>6.1f}% "
            f"{r.n_events:>6d} {parity:>7}"
        )

    if args.rxngen:
        print("\nPipelined RayReactionNetworkGenerator (2 steps, ITLEE=0.15):")
        for req_w, resv, lbl in [(1, 0, "w=1"), (0, -1, "auto(reserve=1)")]:
            p, dt, n_ev = run_rxngen_case(
                label=lbl,
                preset=preset,
                req_workers=req_w,
                reserve_cpus=resv,
                worker_mode="actor_pool",
                stopping_rule=args.stopping_rule,
                max_steps=2,
            )
            print(f"  {lbl:<16} P={p:>2d} | wall={dt:.2f}s | events={n_ev}")


if __name__ == "__main__":
    main()
