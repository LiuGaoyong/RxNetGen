"""Portable JSON and ``pykmclib`` mechanism exporters."""

from __future__ import annotations

import dataclasses as dc
import json
import math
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


def _sanitize_json_value(obj: Any) -> Any:
    """Recursively convert non-finite floats (``inf``/``nan``) to ``None``."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _sanitize_json_value(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json_value(v) for v in obj]
    if isinstance(obj, tuple):
        return [_sanitize_json_value(v) for v in obj]
    return obj


def _topology_state_key(key: str) -> str:
    """Strip trailing position UUID from ``<formula>-<hash>-<pos_uuid>``."""
    parts = str(key).split("-")
    if len(parts) >= 3:
        return "-".join(parts[:2])
    return str(key)


def _sanitize_pykmclib_symbol(sym: str, used: set[str]) -> str:
    """Replace ``'*'`` wildcard reserved by ``pykmclib`` with a safe label."""
    cand = "empty" if sym == "*" else sym.replace("*", "_star_")
    if not cand:
        cand = "empty"
    if cand not in used:
        return cand
    idx = 1
    while f"{cand}_{idx}" in used:
        idx += 1
    return f"{cand}_{idx}"


def export_network_json(
    network: ReactionNetwork,
    output_path: str | Path,
    *,
    temperature: float = 500.0,
    pressures: dict[str, float] | None = None,
    prefactor_mode: str = "harmonic_tst",
    tunneling_mode: str = "none",
    group_by_topology: bool = False,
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
    key_fn = _topology_state_key if group_by_topology else str
    event_dicts: list[dict[str, Any]] = []
    state_set: set[str] = set()
    for r in rows:
        kr = key_fn(r.key_r)
        kp = key_fn(r.key_p)
        state_set.add(kr)
        state_set.add(kp)
        d = dc.asdict(r)
        if group_by_topology:
            d["key_r"] = kr
            d["key_p"] = kp
        event_dicts.append(_sanitize_json_value(d))
    states = sorted(state_set)
    payload: dict[str, Any] = _sanitize_json_value(
        {
            "schema": "rxnetgen-network-v1",
            "temperature_k": float(temperature),
            "pressures_pa": dict(pressures or {}),
            "prefactor_mode": str(prefactor_mode),
            "tunneling_mode": str(tunneling_mode),
            "n_states": len(states),
            "n_events": len(event_dicts),
            "states": states,
            "events": event_dicts,
        }
    )
    atomic_write_text(out, json.dumps(payload, indent=2, allow_nan=False))
    return out


def export_to_pykmclib(
    rate_rows: list[RateTableRow] | ReactionNetwork,
    output_dir: str | Path,
    *,
    temperature: float = 500.0,
    pressures: dict[str, float] | None = None,
    state_labels: dict[str, str] | None = None,
    model_name: str = "rxnetgen_exported_kmc",
    prefactor_mode: str = "harmonic_tst",
    tunneling_mode: str = "none",
    group_by_topology: bool = False,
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
            rate_rows,
            temperature=temperature,
            pressures=pressures,
            prefactor_mode=prefactor_mode,
            tunneling_mode=tunneling_mode,
        )
    else:
        rows = list(rate_rows)

    key_fn = _topology_state_key if group_by_topology else str
    labels = state_labels or {}
    raw_states = sorted(
        {key_fn(r.key_r) for r in rows} | {key_fn(r.key_p) for r in rows}
    )
    sym_map: dict[str, str] = {}
    used_syms: set[str] = set()
    for idx, st in enumerate(raw_states):
        raw_sym = labels.get(st, f"S{idx}")
        safe_sym = _sanitize_pykmclib_symbol(str(raw_sym), used_syms)
        sym_map[st] = safe_sym
        used_syms.add(safe_sym)

    processes: list[dict[str, Any]] = []
    for idx, row in enumerate(rows):
        sp_r = sym_map[key_fn(row.key_r)]
        sp_p = sym_map[key_fn(row.key_p)]
        if sp_r == sp_p:
            # pykmclib rejects no-op self-flip processes where before == after.
            continue
        processes.append(
            _sanitize_json_value(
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
        )
        processes.append(
            _sanitize_json_value(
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
        )

    rxn_json_path = out_dir / "reactions.json"
    bundle = _sanitize_json_value(
        {
            "schema": "pykmclib-mechanism-v1",
            "model_name": model_name,
            "temperature_k": float(temperature),
            "pressures_pa": dict(pressures or {}),
            "possible_types": sorted(set(sym_map.values())),
            "state_to_symbol": sym_map,
            "processes": processes,
        }
    )
    atomic_write_text(
        rxn_json_path, json.dumps(bundle, indent=2, allow_nan=False)
    )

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
