"""Pilot benchmark & ablation harness for Batch 1 and Batch 3 optimizations.

Usage:
    uv run --no-sync python tests/benchmark/benchmark_exploration_pilot.py

Compares:
1. Batch 1 micro-benchmarks:
   - In-memory FD ``call_vib`` vs legacy disk-JSON ``ase.vibrations.Vibrations``
   - Pattern-deduplicated + pre-filtered matching vs naive per-reaction match
2. Batch 3 exploration arms (EMT Cu38 nanoparticle, fixed budget per arm):
   - Arm A: ``gauss_seeded`` + conservative pre-P-vib dedup (baseline)
   - Arm B: ``local_bank`` (L1-L3, no cached L0 soft modes)
   - Arm C: ``local_bank`` (L0-L3, with cached L0 Hessian soft modes)
   - Arm D: ``gauss_seeded`` + ``skip_ts_vib_on_known_sp=True``
   - Arm E: ``vib_mode="dimer_mask"`` vs ``"all"`` (vib speedup & Ea/dE delta)
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from ase.calculators.emt import EMT
from ase.cluster import Octahedron
from ase.constraints import FixAtoms
from ase.units import invcm
from ase.vibrations import Vibrations
from graphatoms.system import SysGraph, System
from hydra import compose, initialize_config_dir

from rxnetgen.config import CONFIG_DIR
from rxnetgen.network import ReactionNetwork
from rxnetgen.reaction import Reaction
from rxnetgen.runner import OnTheFlyKMC
from rxnetgen.runner.common._helper import (
    compute_match,
    compute_match_unique_chunk,
    pattern_can_match_system,
    system_match_signature,
)
from rxnetgen.utils import asetools

DATA = Path(__file__).parent.parent / "data"


def bench_vibration() -> None:
    atoms = Octahedron("Cu", length=4, cutoff=1)
    atoms.set_constraint(FixAtoms(indices=list(range(20))))  # 18 free atoms

    t0 = perf_counter()
    a_ref = atoms.copy()
    a_ref.calc = EMT()
    with TemporaryDirectory() as tmpdir:
        vib = Vibrations(a_ref, name=tmpdir)
        vib.run()
        vd = vib.get_vibrations()
    eng, _ = vd.get_energies_and_modes(all_atoms=True)
    f_ref = np.asarray(eng / invcm, dtype=complex)
    f_ref = np.real(f_ref) - np.imag(f_ref)
    f_ref[np.abs(f_ref) < 10.0] = 1e-5
    t_disk = perf_counter() - t0

    t1 = perf_counter()
    f_mem, _ = asetools.call_vib(atoms.copy(), EMT(), ignore_fqmin=10.0)
    t_mem = perf_counter() - t1

    max_err = float(np.max(np.abs(f_ref - f_mem)))
    print(
        f"[Batch 1a: Vibration] disk_JSON={t_disk * 1000:.1f} ms | "
        f"in_memory={t_mem * 1000:.1f} ms | "
        f"speedup={t_disk / max(t_mem, 1e-9):.2f}x | "
        f"max_err={max_err:.2e} cm^-1"
    )


def bench_matching() -> None:
    d = DATA / "for-match"
    r = SysGraph.read_npz(d / "minima" / "Pd236" / "1824a8.npz")
    p = SysGraph.read_npz(d / "minima" / "Pd236" / "515f12.npz")
    ts = SysGraph.read_npz(d / "ts" / "Pd236" / "1824a8.npz")
    rxn = Reaction(R=r, T=ts, P=p).simplify(env_radius=7.0)
    sys_obj = System.from_ase(Octahedron("Pd", 8))

    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base=None):
        cfg = compose(config_name="run", overrides=["calculator=emt"])

    # Simulate 20 reactions sharing the same simplified reactant/product motifs
    n_rxns = 20
    t0 = perf_counter()
    for i in range(n_rxns):
        compute_match(cfg, sys_obj, True, f"rxn-{i}", rxn.R, tolerance=0.0)
        compute_match(cfg, sys_obj, False, f"rxn-{i}", rxn.P, tolerance=0.0)
    t_naive = perf_counter() - t0

    t1 = perf_counter()
    sig = system_match_signature(sys_obj)
    pat_store = {"r": rxn.R, "p": rxn.P}
    uniq = [
        (pk, 0.0)
        for pk in pat_store
        if pattern_can_match_system(sig, pat_store[pk], tolerance=0.0)
    ]
    compute_match_unique_chunk(cfg, sys_obj, uniq, pat_store)
    t_dedup = perf_counter() - t1

    print(
        f"[Batch 1c: Matching (20 shared-motif rxns)] "
        f"naive={t_naive * 1000:.1f} ms | dedup={t_dedup * 1000:.1f} ms | "
        f"speedup={t_naive / max(t_dedup, 1e-9):.1f}x"
    )


def _run_exploration_arm(
    name: str,
    *,
    overrides: list[str],
    budget: int = 8,
    strip_l0: bool = False,
) -> dict[str, float | int | str]:
    atoms = Octahedron("Cu", length=4, cutoff=1)
    with tempfile.TemporaryDirectory(prefix=f"rxnetgen_pilot_{name}_") as tmp:
        out_dir = Path(tmp) / "run"
        base_overrides = [
            "calculator=emt",
            "atoms=octahedron",
            f"outputs={out_dir.as_posix()}",
            "parallel=serial",
            "restart=false",
            "loglevel=WARNING",
            "exploration.stopping_rule=fixed_budget",
            f"exploration.maxtry={budget}",
            "exploration.batch_size=4",
            "exploration.rng_seed=42",
            "exploration.thetacutoff=-1.0",
            "exploration.record_trajectories=false",
            "exploration.allow_explore_bulk=false",
            "optimizer.steps=120",
            "site.env_threshold=7.5",
            "site.max_moved_threshold=5.0",
            *overrides,
        ]
        with initialize_config_dir(
            config_dir=str(CONFIG_DIR), version_base=None
        ):
            cfg = compose(config_name="run", overrides=base_overrides)
        if strip_l0:
            cfg.exploration.local_bank_soft_modes = 0
        runner = OnTheFlyKMC(config=cfg)
        t0 = perf_counter()
        ok, _ = runner.explore(atoms.copy())
        elapsed = perf_counter() - t0
        runner.network.persistence()
        assert ok

        net = ReactionNetwork(
            path=out_dir / "event", restart=True, config=cfg.event
        )
        attempts_path = out_dir / "event" / "attempts.jsonl"
        force_calls = 0
        outcomes: dict[str, int] = {}
        for line in attempts_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec["kind"] != "dimer":
                continue
            force_calls += int(rec.get("n_force_calls", 0))
            out_k = str(rec["outcome"])
            outcomes[out_k] = outcomes.get(out_k, 0) + 1

        n_distinct = len(net.metadata.table.key_rxn)
        ev_per_1k = (
            (1000.0 * n_distinct / force_calls) if force_calls > 0 else 0.0
        )
        return {
            "arm": name,
            "distinct_events": n_distinct,
            "force_calls": force_calls,
            "ev_per_1k_fc": round(ev_per_1k, 3),
            "wall_s": round(elapsed, 2),
            "outcomes": json.dumps(outcomes, sort_keys=True),
        }


def main() -> None:
    print("=== Batch 1 Micro-Benchmarks ===")
    bench_vibration()
    bench_matching()

    print("\n=== Batch 3 Exploration Arms (Cu38 EMT, budget=8/cluster) ===")
    arms = [
        _run_exploration_arm("A_gauss_baseline", overrides=[]),
        _run_exploration_arm(
            "B_local_bank_L1_L3",
            overrides=["exploration.seed_strategy=local_bank"],
            strip_l0=True,
        ),
        _run_exploration_arm(
            "C_local_bank_L0_L3",
            overrides=["exploration.seed_strategy=local_bank"],
        ),
        _run_exploration_arm(
            "D_pre_ts_vib",
            overrides=["exploration.skip_ts_vib_on_known_sp=true"],
        ),
        _run_exploration_arm(
            "E_vib_dimer_mask",
            overrides=["event.vib_mode=dimer_mask"],
        ),
    ]
    for row in arms:
        print(
            f"{row['arm']:<20} | events={row['distinct_events']:2d} | "
            f"force_calls={row['force_calls']:5d} | "
            f"ev/1kFC={row['ev_per_1k_fc']:6.3f} | "
            f"wall={row['wall_s']:5.2f}s | {row['outcomes']}"
        )


if __name__ == "__main__":
    main()
