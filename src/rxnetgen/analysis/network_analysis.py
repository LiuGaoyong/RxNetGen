"""Reaction-network post-processing: rates, pathways, and pruning."""

from __future__ import annotations

from collections import defaultdict
import dataclasses as dc
import heapq
import math
from typing import Any

from ase.units import kB

from rxnetgen.network import ReactionNetwork
from rxnetgen.reaction.xxsorption import STANDARD_PRESSURE_PA

__all__ = [
    "PathwayResult",
    "RateTableRow",
    "build_reaction_graph",
    "find_bottleneck_pathways",
    "prune_dead_end_branches",
    "recalculate_rate_table",
]


@dc.dataclass(frozen=True, slots=True)
class RateTableRow:
    """Recalculated kinetic & thermodynamic summary for one elementary event."""

    rxn_key: str
    key_r: str
    key_p: str
    has_gas: bool
    gas_key: str | None
    temperature: float
    pressure_pa: float
    ea_fwd_ev: float
    ea_rev_ev: float
    dg_ev: float
    rate_fwd_s1: float
    rate_rev_s1: float
    k_eq: float


@dc.dataclass(frozen=True, slots=True)
class PathwayResult:
    """One minimum-bottleneck or minimum-cost multi-step reaction pathway."""

    states: tuple[str, ...]
    steps: tuple[tuple[str, bool, float], ...]  # (rxn_key, is_forward, cost)
    bottleneck_ev: float
    total_cost: float


def recalculate_rate_table(
    network: ReactionNetwork,
    *,
    temperature: float,
    pressures: dict[str, float] | None = None,
    prefactor_mode: str = "harmonic_tst",
    tunneling_mode: str = "none",
    fqmin: float = 30.0,
    default_prefactor: float = 1e13,
) -> list[RateTableRow]:
    """Recalculate forward/reverse rates and ``K_eq`` at ``(T, P)``."""
    temp = float(temperature)
    p_map = pressures or {}
    rows: list[RateTableRow] = []
    for rxn_key in list(network.metadata.table.key_rxn):
        info, ev = network.read_event(rxn_key)
        gas_key = ev.G.get_key_for_metadata() if ev.G is not None else None
        p_val = (
            float(
                p_map.get(gas_key, p_map.get(ev.G.smiles, STANDARD_PRESSURE_PA))
            )
            if ev.G is not None and gas_key is not None
            else STANDARD_PRESSURE_PA
        )
        if p_val < 0.0:
            raise ValueError(f"Gas pressure must be >= 0, got {p_val}.")
        # Use standard reference pressure for thermodynamic free energies when
        # product partial pressure is 0.0 Pa so ideal-gas entropy never divides
        # by zero; kinetic adsorption flux still scales strictly with p_val.
        p_thermo = p_val if p_val > 0.0 else STANDARD_PRESSURE_PA
        ea_f = float(
            ev.get_Ea(
                temp,
                pressure=p_thermo,
                fqmin=fqmin,
                prefactor_mode=prefactor_mode,
            )
        )
        ev_rev = ev.reversed
        ea_r = float(
            ev_rev.get_Ea(
                temp,
                pressure=p_thermo,
                fqmin=fqmin,
                prefactor_mode=prefactor_mode,
            )
        )
        dg = float(
            ev.get_dE(
                temp,
                pressure=p_thermo,
                fqmin=fqmin,
                prefactor_mode=prefactor_mode,
            )
        )
        raw_rf = float(
            ev.get_rate(
                temp,
                pressure=p_thermo,
                fqmin=fqmin,
                prefactor_mode=prefactor_mode,
                default_prefactor=default_prefactor,
                tunneling_mode=tunneling_mode,
            )
        )
        raw_rr = float(
            ev_rev.get_rate(
                temp,
                pressure=p_thermo,
                fqmin=fqmin,
                prefactor_mode=prefactor_mode,
                default_prefactor=default_prefactor,
                tunneling_mode=tunneling_mode,
            )
        )
        is_ads_fwd = ev.G is not None and len(ev.P) > len(ev.R)
        is_ads_rev = ev.G is not None and len(ev.R) > len(ev.P)
        k_f = raw_rf * p_val if is_ads_fwd else raw_rf
        k_r = raw_rr * p_val if is_ads_rev else raw_rr
        if k_r > 0.0:
            k_eq = k_f / k_r
        elif is_ads_fwd and p_val == 0.0:
            k_eq = 0.0
        else:
            k_eq = math.exp(max(-700.0, min(700.0, -dg / (float(kB) * temp))))
        rows.append(
            RateTableRow(
                rxn_key=str(rxn_key),
                key_r=str(info.key_r),
                key_p=str(info.key_p),
                has_gas=ev.G is not None,
                gas_key=gas_key,
                temperature=temp,
                pressure_pa=p_val,
                ea_fwd_ev=ea_f,
                ea_rev_ev=ea_r,
                dg_ev=dg,
                rate_fwd_s1=k_f,
                rate_rev_s1=k_r,
                k_eq=k_eq,
            )
        )
    return rows


def build_reaction_graph(
    rate_rows: list[RateTableRow],
    *,
    as_networkx: bool = False,
) -> Any:
    """Build directed adjacency graph (or ``MultiDiGraph``) from rates."""
    adj: dict[str, list[tuple[str, str, bool, float, float]]] = defaultdict(
        list
    )
    for row in rate_rows:
        adj[row.key_r].append(
            (row.key_p, row.rxn_key, True, row.ea_fwd_ev, row.rate_fwd_s1)
        )
        adj[row.key_p].append(
            (row.key_r, row.rxn_key, False, row.ea_rev_ev, row.rate_rev_s1)
        )
    if not as_networkx:
        return dict(adj)
    import networkx as nx

    g = nx.MultiDiGraph()
    for row in rate_rows:
        g.add_edge(
            row.key_r,
            row.key_p,
            key=f"{row.rxn_key}:fwd",
            rxn_key=row.rxn_key,
            is_forward=True,
            ea_ev=row.ea_fwd_ev,
            rate=row.rate_fwd_s1,
            dg_ev=row.dg_ev,
        )
        g.add_edge(
            row.key_p,
            row.key_r,
            key=f"{row.rxn_key}:rev",
            rxn_key=row.rxn_key,
            is_forward=False,
            ea_ev=row.ea_rev_ev,
            rate=row.rate_rev_s1,
            dg_ev=-row.dg_ev,
        )
    return g


def _dijkstra_path(
    adj: dict[str, list[tuple[str, str, bool, float, float]]],
    source: str,
    target: str,
    *,
    metric: str = "bottleneck",
    banned_nodes: set[str] | None = None,
    banned_edges: set[tuple[str, str, str, bool]] | None = None,
) -> PathwayResult | None:
    """Shortest or minimax-bottleneck path from ``source`` to ``target``."""
    b_nodes = banned_nodes or set()
    b_edges = banned_edges or set()
    if source in b_nodes or target in b_nodes:
        return None
    # heap entries: (primary_cost, secondary_cost, node, path_nodes, path_steps)
    heap: list[
        tuple[
            float,
            float,
            str,
            tuple[str, ...],
            tuple[tuple[str, bool, float], ...],
        ]
    ] = [(0.0, 0.0, source, (source,), ())]
    best_seen: dict[str, tuple[float, float]] = {}

    while heap:
        c1, c2, u, p_nodes, p_steps = heapq.heappop(heap)
        prev = best_seen.get(u)
        if prev is not None and (c1, c2) > prev:
            continue
        best_seen[u] = (c1, c2)
        if u == target:
            bn = max((s[2] for s in p_steps), default=0.0)
            tot = sum(s[2] for s in p_steps)
            return PathwayResult(
                states=p_nodes,
                steps=p_steps,
                bottleneck_ev=float(bn),
                total_cost=float(tot),
            )
        for v, rk, fwd, ea, _rate in adj.get(u, ()):
            if v in b_nodes or v in p_nodes:
                continue
            if (u, v, rk, fwd) in b_edges:
                continue
            step_cost = max(0.0, float(ea))
            if metric == "bottleneck":
                nc1 = max(c1, step_cost) if p_steps else step_cost
                nc2 = c2 + step_cost
            else:
                nc1 = c1 + step_cost
                nc2 = max(c2, step_cost) if p_steps else step_cost
            if v in best_seen and (nc1, nc2) >= best_seen[v]:
                continue
            heapq.heappush(
                heap,
                (nc1, nc2, v, (*p_nodes, v), (*p_steps, (rk, fwd, step_cost))),
            )
    return None


def find_bottleneck_pathways(
    rate_rows: list[RateTableRow],
    source_key: str,
    target_key: str,
    *,
    k: int = 3,
    metric: str = "bottleneck",
) -> list[PathwayResult]:
    """Find top-``k`` loopless pathways via Yen's algorithm."""
    adj = build_reaction_graph(rate_rows, as_networkx=False)
    first = _dijkstra_path(adj, source_key, target_key, metric=metric)
    if first is None:
        return []
    found: list[PathwayResult] = [first]
    candidates: list[tuple[float, float, PathwayResult]] = []
    seen_sigs: set[tuple[tuple[str, ...], tuple[tuple[str, bool], ...]]] = {
        (first.states, tuple((rk, f) for rk, f, _ in first.steps))
    }

    for _ in range(1, max(1, int(k))):
        prev_path = found[-1]
        for i in range(len(prev_path.states) - 1):
            spur_node = prev_path.states[i]
            root_nodes = prev_path.states[: i + 1]
            root_steps = prev_path.steps[:i]
            banned_edges: set[tuple[str, str, str, bool]] = set()
            for p in found:
                if len(p.states) > i + 1 and p.states[: i + 1] == root_nodes:
                    rk, fwd, _ = p.steps[i]
                    banned_edges.add((p.states[i], p.states[i + 1], rk, fwd))
            banned_nodes = set(root_nodes[:-1])
            spur = _dijkstra_path(
                adj,
                spur_node,
                target_key,
                metric=metric,
                banned_nodes=banned_nodes,
                banned_edges=banned_edges,
            )
            if spur is None:
                continue
            full_nodes = (*root_nodes[:-1], *spur.states)
            full_steps = (*root_steps, *spur.steps)
            sig = (full_nodes, tuple((rk, f) for rk, f, _ in full_steps))
            if sig in seen_sigs:
                continue
            seen_sigs.add(sig)
            bn = max((s[2] for s in full_steps), default=0.0)
            tot = sum(s[2] for s in full_steps)
            cand = PathwayResult(
                states=full_nodes,
                steps=full_steps,
                bottleneck_ev=float(bn),
                total_cost=float(tot),
            )
            key = (bn, tot) if metric == "bottleneck" else (tot, bn)
            candidates.append((key[0], key[1], cand))

        if not candidates:
            break
        candidates.sort(key=lambda x: (x[0], x[1]))
        _, _, best = candidates.pop(0)
        found.append(best)
    return found


def prune_dead_end_branches(
    rate_rows: list[RateTableRow],
    *,
    protected_states: set[str] | tuple[str, ...] = (),
) -> list[RateTableRow]:
    """Iteratively prune degree-1 dead ends outside ``protected_states``."""
    protected = set(protected_states)
    active = list(rate_rows)
    while True:
        neighbors: dict[str, set[str]] = defaultdict(set)
        for row in active:
            if row.key_r != row.key_p:
                neighbors[row.key_r].add(row.key_p)
                neighbors[row.key_p].add(row.key_r)
        dead = {
            node
            for node, nbrs in neighbors.items()
            if len(nbrs) <= 1 and node not in protected
        }
        if not dead:
            break
        nxt = [
            row
            for row in active
            if row.key_r not in dead and row.key_p not in dead
        ]
        if len(nxt) == len(active):
            break
        active = nxt
    return active
