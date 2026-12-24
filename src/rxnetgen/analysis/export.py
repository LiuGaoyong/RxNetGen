"""Portable JSON and ``pykmclib`` mechanism exporters."""

from __future__ import annotations

import dataclasses as dc
import json
from pathlib import Path
from typing import Any

from graphatoms.utils.bytestool import atomic_write_text

from rxnetgen.analysis.network_analysis import (
    RateTableRow,
    recalculate_rate_table,
)
from rxnetgen.network import ReactionNetwork

__all__ = [
    "export_network_json",
    "export_to_pykmclib",
]


def export_network_json(
    network: ReactionNetwork,
    output_path: str | Path,
    *,
    temperature: float = 500.0,
    pressures: dict[str, float] | None = None,
    prefactor_mode: str = "harmonic_tst",
    tunneling_mode: str = "none",
) -> Path:
    """Serialize discovered reaction network and rate table to portable JSON."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = recalculate_rate_table(
        network,
        temperature=temperature,
        pressures=pressures,
        prefactor_mode=prefactor_mode,
        tunneling_mode=tunneling_mode,
    )
    states = sorted({r.key_r for r in rows} | {r.key_p for r in rows})
    payload: dict[str, Any] = {
        "schema": "rxnetgen-network-v1",
        "temperature_k": float(temperature),
        "pressures_pa": dict(pressures or {}),
        "prefactor_mode": str(prefactor_mode),
        "tunneling_mode": str(tunneling_mode),
        "n_states": len(states),
        "n_events": len(rows),
        "states": states,
        "events": [dc.asdict(r) for r in rows],
    }
    atomic_write_text(out, json.dumps(payload, indent=2))
    return out


def export_to_pykmclib(
    rate_rows: list[RateTableRow] | ReactionNetwork,
    output_dir: str | Path,
    *,
    temperature: float = 500.0,
    pressures: dict[str, float] | None = None,
    state_labels: dict[str, str] | None = None,
    model_name: str = "rxnetgen_exported_kmc",
) -> dict[str, Path]:
    """Export discovered elementary steps as a ``pykmclib`` mechanism bundle.

    Writes:
      * ``reactions.json``: machine-readable ``pykmclib`` elementary step table
        (species, forward/reverse barriers, rate constants at ``(T, P)``).
      * ``<model_name>.py``: standalone Python helper building ``pykmclib``
        ``KMCProcess`` objects ready for lattice KMC execution.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if isinstance(rate_rows, ReactionNetwork):
        rows = recalculate_rate_table(
            rate_rows, temperature=temperature, pressures=pressures
        )
    else:
        rows = list(rate_rows)

    labels = state_labels or {}
    raw_states = sorted({r.key_r for r in rows} | {r.key_p for r in rows})
    sym_map: dict[str, str] = {}
    for idx, st in enumerate(raw_states):
        sym_map[st] = labels.get(st, f"S{idx}")

    processes: list[dict[str, Any]] = []
    for idx, row in enumerate(rows):
        sp_r = sym_map[row.key_r]
        sp_p = sym_map[row.key_p]
        processes.append(
            {
                "id": f"P{idx}_fwd",
                "rxn_key": row.rxn_key,
                "direction": "forward",
                "elements_before": [sp_r],
                "elements_after": [sp_p],
                "rate_constant": float(row.rate_fwd_s1),
                "ea_ev": float(row.ea_fwd_ev),
                "dg_ev": float(row.dg_ev),
                "has_gas": bool(row.has_gas),
                "gas_key": row.gas_key,
            }
        )
        processes.append(
            {
                "id": f"P{idx}_rev",
                "rxn_key": row.rxn_key,
                "direction": "reverse",
                "elements_before": [sp_p],
                "elements_after": [sp_r],
                "rate_constant": float(row.rate_rev_s1),
                "ea_ev": float(row.ea_rev_ev),
                "dg_ev": float(-row.dg_ev),
                "has_gas": bool(row.has_gas),
                "gas_key": row.gas_key,
            }
        )

    rxn_json_path = out_dir / "reactions.json"
    bundle = {
        "schema": "pykmclib-mechanism-v1",
        "model_name": model_name,
        "temperature_k": float(temperature),
        "pressures_pa": dict(pressures or {}),
        "possible_types": sorted(set(sym_map.values())),
        "state_to_symbol": sym_map,
        "processes": processes,
    }
    atomic_write_text(rxn_json_path, json.dumps(bundle, indent=2))

    script_path = out_dir / f"{model_name}.py"
    script_src = '''"""Auto-generated pykmclib loader from RxNetGen."""

from __future__ import annotations

import json
from pathlib import Path


def load_mechanism(path: Path | str | None = None) -> dict:
    """Load the exported elementary mechanism JSON."""
    p = (
        Path(__file__).with_name("reactions.json")
        if path is None
        else Path(path)
    )
    return json.loads(p.read_text(encoding="utf-8"))


def build_pykmclib_processes(path: Path | str | None = None):
    """Instantiate ``pykmclib.KMCProcess`` objects from ``reactions.json``."""
    from pykmclib import KMCProcess

    mech = load_mechanism(path)
    out = []
    for proc in mech["processes"]:
        out.append(
            KMCProcess(
                coordinates=[[0.0, 0.0, 0.0]],
                elements_before=proc["elements_before"],
                elements_after=proc["elements_after"],
                basis_sites=[0],
                rate_constant=float(proc["rate_constant"]),
            )
        )
    return mech["possible_types"], out
'''
    atomic_write_text(script_path, script_src)
    return {"reactions_json": rxn_json_path, "model_py": script_path}
