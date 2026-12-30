"""Dynamic catalyst evolution observables, PSD, and ablation replay.

Supports post-processing and live observation of off-lattice KMC trajectories
for dynamically evolving catalysts (segregation, oxide growth/reduction,
step-edge roughening, autonomous CO-oxidation oscillations, and event-category
ablation studies).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
import dataclasses as dc
import math
from typing import Any

import numpy as np
from ase import Atoms
from ase.geometry import find_mic
from scipy.signal import welch

__all__ = [
    "DynamicEvolutionObserver",
    "OxideSlowVariables",
    "OscillationDiagnostics",
    "compute_coordination_and_gcn",
    "compute_oxide_slow_variables",
    "compute_segregation_fractions",
    "compute_steinhardt_q4_q6",
    "compute_warren_cowley_sro",
    "compute_welch_oscillation_q",
    "replay_with_category_ablation",
]


@dc.dataclass(frozen=True, slots=True)
class OxideSlowVariables:
    """Three slow variables governing oxide-driven CO-oxidation oscillations."""

    theta_ox: float  # surface O / metal surface ratio
    s_ox: float  # subsurface O / total O fraction
    rho_step: float  # fraction of undercoordinated metal step/defect atoms


@dc.dataclass(frozen=True, slots=True)
class OscillationDiagnostics:
    """Welch Power Spectral Density & oscillation quality factor ``Q``."""

    peak_frequency_hz: float
    period_s: float
    fwhm_hz: float
    quality_factor_q: float
    peak_power: float
    frequencies_hz: np.ndarray
    psd: np.ndarray


def _neighbor_lists_mic(
    atoms: Atoms,
    cutoff: float,
    *,
    indices: Sequence[int] | None = None,
) -> dict[int, list[tuple[int, np.ndarray]]]:
    """Return ``{i: [(j, vec_ij), ...]}`` within ``cutoff`` under MIC."""
    pos = np.asarray(atoms.get_positions(), dtype=float)
    sel = (
        list(range(len(atoms)))
        if indices is None
        else [int(i) for i in indices]
    )
    use_pbc = bool(np.any(np.asarray(atoms.get_pbc(), dtype=bool)))
    cell = atoms.get_cell()
    pbc = atoms.get_pbc()
    out: dict[int, list[tuple[int, np.ndarray]]] = {i: [] for i in sel}
    if len(sel) <= 1:
        return out
    for idx_a, i in enumerate(sel):
        rem = sel[idx_a + 1 :]
        if not rem:
            continue
        diff = pos[rem] - pos[i]
        if use_pbc:
            diff_mic, dists = find_mic(diff, cell, pbc=pbc)  # type: ignore[arg-type]
            diff_arr = np.asarray(diff_mic, dtype=float)
            d_arr = np.asarray(dists, dtype=float)
        else:
            diff_arr = diff
            d_arr = np.linalg.norm(diff_arr, axis=1)
        hit = np.flatnonzero((d_arr > 1e-8) & (d_arr <= float(cutoff)))
        for h in hit.tolist():
            j = rem[h]
            v = diff_arr[h]
            out[i].append((j, v))
            out[j].append((i, -v))
    return out


def compute_coordination_and_gcn(
    atoms: Atoms,
    *,
    metal_symbols: set[str] | tuple[str, ...] | None = None,
    cutoff: float = 3.1,
    cn_max: float = 12.0,
) -> tuple[dict[int, int], dict[int, float]]:
    """Return metal coordination numbers (CN) and Calle-Vallejo GCN."""
    syms = atoms.get_chemical_symbols()
    if metal_symbols is None:
        m_idx = [i for i, s in enumerate(syms) if s not in ("H", "C", "N", "O")]
    else:
        m_set = set(metal_symbols)
        m_idx = [i for i, s in enumerate(syms) if s in m_set]
    nbrs = _neighbor_lists_mic(atoms, cutoff=cutoff, indices=m_idx)
    cn = {i: len(nbrs[i]) for i in m_idx}
    gcn = {
        i: float(sum(cn[j] for j, _ in nbrs[i]) / max(1.0, float(cn_max)))
        for i in m_idx
    }
    return cn, gcn


def compute_segregation_fractions(
    atoms: Atoms,
    solute_symbol: str,
    *,
    metal_symbols: set[str] | tuple[str, ...] | None = None,
    z_surface_tol: float = 1.2,
    z_subsurface_depth: float = 3.0,
) -> dict[str, float]:
    """Compute surface, subsurface, and bulk solute atomic fractions."""
    syms = atoms.get_chemical_symbols()
    pos = np.asarray(atoms.get_positions(), dtype=float)
    m_set = (
        set(metal_symbols)
        if metal_symbols is not None
        else {s for s in syms if s not in ("H", "C", "N", "O")}
    )
    m_idx = [i for i, s in enumerate(syms) if s in m_set]
    if not m_idx:
        return {"surface": 0.0, "subsurface": 0.0, "bulk": 0.0}
    z_vals = pos[m_idx, 2]
    z_max = float(np.max(z_vals))

    surf = [i for i in m_idx if z_max - pos[i, 2] <= float(z_surface_tol)]
    sub = [
        i
        for i in m_idx
        if float(z_surface_tol) < z_max - pos[i, 2] <= float(z_subsurface_depth)
    ]
    bulk = [i for i in m_idx if z_max - pos[i, 2] > float(z_subsurface_depth)]

    def _frac(group: list[int]) -> float:
        if not group:
            return 0.0
        return float(
            sum(1 for i in group if syms[i] == solute_symbol) / len(group)
        )

    return {
        "surface": _frac(surf),
        "subsurface": _frac(sub),
        "bulk": _frac(bulk),
    }


def compute_warren_cowley_sro(
    atoms: Atoms,
    species_a: str,
    species_b: str,
    *,
    cutoff: float = 3.1,
) -> float:
    """Compute Warren-Cowley short-range order ``alpha_AB = 1 - P(B|A) / x_B``.

    Negative values indicate heterometallic ordering (A-B preference, e.g.
    L10 PdZn); positive values indicate phase segregation/clustering.
    """
    syms = atoms.get_chemical_symbols()
    ab_idx = [i for i, s in enumerate(syms) if s in (species_a, species_b)]
    if not ab_idx:
        return 0.0
    n_b = sum(1 for i in ab_idx if syms[i] == species_b)
    x_b = float(n_b) / float(len(ab_idx))
    if x_b <= 0.0 or x_b >= 1.0:
        return 0.0
    nbrs = _neighbor_lists_mic(atoms, cutoff=cutoff, indices=ab_idx)
    a_tot_nbrs = 0
    a_b_nbrs = 0
    for i in ab_idx:
        if syms[i] != species_a:
            continue
        for j, _ in nbrs[i]:
            a_tot_nbrs += 1
            if syms[j] == species_b:
                a_b_nbrs += 1
    if a_tot_nbrs == 0:
        return 0.0
    p_b_given_a = float(a_b_nbrs) / float(a_tot_nbrs)
    return float(1.0 - p_b_given_a / x_b)


def _real_sph_ql(vecs: np.ndarray, l_val: int) -> float:
    """Compute single-atom Steinhardt ``q_l`` from unit bond vectors."""
    if len(vecs) == 0:
        return 0.0
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    u = vecs / np.maximum(norms, 1e-12)
    theta = np.arccos(np.clip(u[:, 2], -1.0, 1.0))  # polar [0, pi]
    phi = np.arctan2(u[:, 1], u[:, 0])  # azimuth [-pi, pi]
    try:
        from scipy.special import sph_harm_y

        q_ms = [
            complex(np.mean(sph_harm_y(l_val, m, theta, phi)))
            for m in range(-l_val, l_val + 1)
        ]
    except ImportError:
        from scipy.special import sph_harm  # type: ignore[attr-defined]

        q_ms = [
            complex(np.mean(sph_harm(m, l_val, phi, theta)))
            for m in range(-l_val, l_val + 1)
        ]
    sum_sq = sum(abs(v) ** 2 for v in q_ms)
    return float(math.sqrt((4.0 * math.pi / (2.0 * l_val + 1.0)) * sum_sq))


def compute_steinhardt_q4_q6(
    atoms: Atoms,
    *,
    indices: Sequence[int] | None = None,
    cutoff: float = 3.1,
) -> tuple[float, float]:
    """Return mean local Steinhardt bond-orientational order ``(Q4, Q6)``."""
    nbrs = _neighbor_lists_mic(atoms, cutoff=cutoff, indices=indices)
    q4s: list[float] = []
    q6s: list[float] = []
    for _i, pairs in nbrs.items():
        if not pairs:
            continue
        vecs = np.asarray([v for _, v in pairs], dtype=float)
        q4s.append(_real_sph_ql(vecs, 4))
        q6s.append(_real_sph_ql(vecs, 6))
    return (
        float(np.mean(q4s)) if q4s else 0.0,
        float(np.mean(q6s)) if q6s else 0.0,
    )


def _local_metal_z_top(
    point: np.ndarray,
    m_pos: np.ndarray,
    *,
    lat_r: float,
    cutoff_metal: float,
    use_pbc: bool,
    cell: Any,
    pbc: Any,
) -> float:
    """Return max z of locally adjacent metal atoms around ``point``."""
    diff_m = m_pos - point
    if use_pbc:
        diff_m, _ = find_mic(diff_m, cell, pbc=pbc)  # type: ignore[arg-type]
        diff_m = np.asarray(diff_m, dtype=float)
    d_xy = np.hypot(diff_m[:, 0], diff_m[:, 1])
    dz = diff_m[:, 2]
    local = (d_xy <= lat_r) & (np.abs(dz) <= float(cutoff_metal) + 1.5)
    if bool(np.any(local)):
        return float(point[2] + np.max(dz[local]))
    d3 = np.linalg.norm(diff_m, axis=1)
    k_near = min(4, len(d3))
    near_i = np.argpartition(d3, k_near - 1)[:k_near]
    return float(point[2] + np.max(dz[near_i]))


def _exposed_surface_metals(
    m_idx: list[int],
    m_pos: np.ndarray,
    *,
    lat_r: float,
    use_pbc: bool,
    cell: Any,
    pbc: Any,
) -> list[int]:
    """Return metal indices with no overhead metal within local cylinder."""
    surf_metals: list[int] = []
    for k_m, mi in enumerate(m_idx):
        diff_m = m_pos - m_pos[k_m]
        if use_pbc:
            diff_m, _ = find_mic(diff_m, cell, pbc=pbc)  # type: ignore[arg-type]
            diff_m = np.asarray(diff_m, dtype=float)
        d_xy = np.hypot(diff_m[:, 0], diff_m[:, 1])
        if not bool(np.any((d_xy <= lat_r) & (diff_m[:, 2] > 0.5))):
            surf_metals.append(mi)
    if surf_metals:
        return surf_metals
    z_max = float(np.max(m_pos[:, 2]))
    return [mi for k_m, mi in enumerate(m_idx) if z_max - m_pos[k_m, 2] <= 1.5]


def compute_oxide_slow_variables(
    atoms: Atoms,
    *,
    metal_symbols: set[str] | tuple[str, ...] = ("Pd", "Pt", "Rh", "Cu"),
    cutoff_metal: float = 3.1,
    step_cn_threshold: int = 7,
    subsurface_z_margin: float = 0.25,
) -> OxideSlowVariables:
    """Compute ``(theta_ox, s_ox, rho_step)`` for dynamic surface oxidation."""
    syms = atoms.get_chemical_symbols()
    pos = np.asarray(atoms.get_positions(), dtype=float)
    m_set = set(metal_symbols)
    m_idx = [i for i, s in enumerate(syms) if s in m_set]
    o_idx = [i for i, s in enumerate(syms) if s == "O"]
    if not m_idx:
        return OxideSlowVariables(theta_ox=0.0, s_ox=0.0, rho_step=0.0)

    cn, _ = compute_coordination_and_gcn(
        atoms, metal_symbols=m_set, cutoff=cutoff_metal
    )
    use_pbc = bool(np.any(np.asarray(atoms.get_pbc(), dtype=bool)))
    cell = atoms.get_cell()
    pbc = atoms.get_pbc()
    m_pos = pos[m_idx]
    lat_r = 0.9 * float(cutoff_metal)

    surf_metals = _exposed_surface_metals(
        m_idx, m_pos, lat_r=lat_r, use_pbc=use_pbc, cell=cell, pbc=pbc
    )
    n_surf = max(1, len(surf_metals))
    step_metals = [
        i for i in surf_metals if cn.get(i, 0) <= int(step_cn_threshold)
    ]
    rho_step = float(len(step_metals)) / float(n_surf)

    if not o_idx:
        return OxideSlowVariables(theta_ox=0.0, s_ox=0.0, rho_step=rho_step)

    # Exclude O bonded to C (CO*/CO2*) by checking C-O proximity <= 1.45 A.
    c_idx = [i for i, s in enumerate(syms) if s == "C"]
    ox_atoms: list[int] = []
    for oi in o_idx:
        if c_idx:
            diff = pos[c_idx] - pos[oi]
            if use_pbc:
                _, d = find_mic(diff, cell, pbc=pbc)  # type: ignore[arg-type]
            else:
                d = np.linalg.norm(diff, axis=1)
            if float(np.min(d)) <= 1.45:
                continue
        ox_atoms.append(oi)

    if not ox_atoms:
        return OxideSlowVariables(theta_ox=0.0, s_ox=0.0, rho_step=rho_step)

    n_sub = sum(
        1
        for oi in ox_atoms
        if pos[oi, 2]
        < _local_metal_z_top(
            pos[oi],
            m_pos,
            lat_r=lat_r,
            cutoff_metal=cutoff_metal,
            use_pbc=use_pbc,
            cell=cell,
            pbc=pbc,
        )
        - float(subsurface_z_margin)
    )
    n_surf_o = len(ox_atoms) - n_sub
    return OxideSlowVariables(
        theta_ox=float(n_surf_o) / float(n_surf),
        s_ox=float(n_sub) / float(len(ox_atoms)),
        rho_step=rho_step,
    )


def compute_welch_oscillation_q(
    times_s: Sequence[float] | np.ndarray,
    signal: Sequence[float] | np.ndarray,
    *,
    n_uniform: int = 1024,
) -> OscillationDiagnostics:
    """Zero-order-hold resample KMC series and compute Welch PSD/Q."""
    t_arr = np.asarray(times_s, dtype=float).ravel()
    y_arr = np.asarray(signal, dtype=float).ravel()
    if t_arr.size < 8 or t_arr[-1] <= t_arr[0]:
        return OscillationDiagnostics(
            peak_frequency_hz=0.0,
            period_s=float("inf"),
            fwhm_hz=float("inf"),
            quality_factor_q=0.0,
            peak_power=0.0,
            frequencies_hz=np.zeros(0, dtype=float),
            psd=np.zeros(0, dtype=float),
        )
    n_grid = max(64, int(n_uniform))
    t_uni = np.linspace(float(t_arr[0]), float(t_arr[-1]), n_grid)
    # Right-continuous zero-order hold matches Markov jump KMC trajectories.
    zoh_idx = np.clip(
        np.searchsorted(t_arr, t_uni, side="right") - 1, 0, y_arr.size - 1
    )
    y_uni = y_arr[zoh_idx]
    y_uni = y_uni - float(np.mean(y_uni))
    dt = float(t_uni[1] - t_uni[0])
    fs = 1.0 / max(dt, 1e-30)
    nperseg = min(n_grid, max(64, n_grid // 2))
    freqs, psd = welch(y_uni, fs=fs, nperseg=nperseg)
    if freqs.size <= 1:
        return OscillationDiagnostics(
            0.0, float("inf"), float("inf"), 0.0, 0.0, freqs, psd
        )
    # Exclude DC bin (index 0)
    idx_rel = int(np.argmax(psd[1:]))
    pk_idx = idx_rel + 1
    f0 = float(freqs[pk_idx])
    p0 = float(psd[pk_idx])
    half = 0.5 * p0

    left = pk_idx
    while left > 1 and psd[left] > half:
        left -= 1
    if left < pk_idx and psd[left] <= half < psd[left + 1]:
        denom_l = max(float(psd[left + 1] - psd[left]), 1e-300)
        frac_l = (half - float(psd[left])) / denom_l
        f_left = float(freqs[left]) + frac_l * float(
            freqs[left + 1] - freqs[left]
        )
    else:
        f_left = float(freqs[left])

    right = pk_idx
    while right < len(psd) - 1 and psd[right] > half:
        right += 1
    if right > pk_idx and psd[right] <= half < psd[right - 1]:
        denom_r = max(float(psd[right - 1] - psd[right]), 1e-300)
        frac_r = (float(psd[right - 1]) - half) / denom_r
        f_right = float(freqs[right - 1]) + frac_r * float(
            freqs[right] - freqs[right - 1]
        )
    else:
        f_right = float(freqs[right])

    df = float(freqs[1] - freqs[0])
    fwhm = max(1e-12 * max(df, 1e-30), float(f_right - f_left))
    q_val = float(f0 / fwhm) if fwhm > 0.0 else 0.0
    period = float(1.0 / f0) if f0 > 0.0 else float("inf")
    return OscillationDiagnostics(
        peak_frequency_hz=f0,
        period_s=period,
        fwhm_hz=fwhm,
        quality_factor_q=q_val,
        peak_power=p0,
        frequencies_hz=freqs,
        psd=psd,
    )


def replay_with_category_ablation(
    channels_by_state: Mapping[str, Sequence[tuple[str, str, float, str]]],
    *,
    initial_state: str,
    event_categories: Mapping[str, str],
    disabled_categories: set[str] | tuple[str, ...] = (),
    n_steps: int = 1000,
    seed: int = 42,
    tracked_events: set[str] | None = None,
) -> dict[str, Any]:
    """Replay a cataloged KMC network with selected event categories disabled.

    Each entry in ``channels_by_state[state]`` is
    ``(rxn_key, next_state, total_rate_s1, product_tag)``. Disabling categories
    (e.g. ``{"subsurface_oxide"}`` or ``{"metal_reconstruction"}``) enables
    clean causal ablation studies (Ch6 groups A–D).
    """
    disabled = set(disabled_categories)
    rng = np.random.default_rng(seed)
    state = str(initial_state)
    elapsed = 0.0
    rxn_counts: Counter[str] = Counter()
    prod_counts: Counter[str] = Counter()
    times_hist: list[float] = [0.0]
    state_hist: list[str] = [state]

    for _ in range(int(n_steps)):
        raw = channels_by_state.get(state, ())
        active = [
            item
            for item in raw
            if event_categories.get(item[0], "default") not in disabled
            and float(item[2]) > 0.0
        ]
        if not active:
            break
        rates = np.asarray([float(it[2]) for it in active], dtype=float)
        r_tot = float(np.sum(rates))
        if r_tot <= 0.0:
            break
        u1 = float(np.clip(rng.random(), 1e-15, 1.0 - 1e-15))
        dt = -math.log(u1) / r_tot
        cdf = np.cumsum(rates)
        chosen_idx = int(np.searchsorted(cdf, rng.random() * r_tot))
        chosen_idx = min(chosen_idx, len(active) - 1)
        rk, nxt, _, prod_tag = active[chosen_idx]
        elapsed += dt
        state = str(nxt)
        rxn_counts[rk] += 1
        if prod_tag:
            prod_counts[prod_tag] += 1
        times_hist.append(elapsed)
        state_hist.append(state)

    tofs = {
        k: (float(v) / elapsed if elapsed > 0.0 else 0.0)
        for k, v in prod_counts.items()
    }
    if tracked_events:
        for ev in tracked_events:
            rxn_counts.setdefault(ev, 0)
    return {
        "total_time_s": elapsed,
        "n_steps": len(times_hist) - 1,
        "rxn_counts": dict(rxn_counts),
        "product_counts": dict(prod_counts),
        "product_tofs": tofs,
        "times_s": times_hist,
        "states": state_hist,
    }


class DynamicEvolutionObserver:
    """Accumulates kinetic & structural observables across an OTF-KMC run."""

    def __init__(
        self,
        *,
        n_active_sites: float = 1.0,
        solute_symbol: str | None = None,
        alloy_pair: tuple[str, str] | None = None,
        track_oxide: bool = False,
        track_steinhardt: bool = False,
        product_events: Mapping[str, str] | None = None,
        cutoff: float = 3.1,
    ) -> None:
        self.n_active_sites = max(1e-12, float(n_active_sites))
        self.solute_symbol = solute_symbol
        self.alloy_pair = alloy_pair
        self.track_oxide = bool(track_oxide)
        self.track_steinhardt = bool(track_steinhardt)
        self.product_events = dict(product_events or {})
        self.cutoff = float(cutoff)

        self.times_s: list[float] = []
        self.rxn_flux: Counter[tuple[str, bool]] = Counter()
        self.product_counts: Counter[str] = Counter()
        self.records: list[dict[str, Any]] = []

    def observe(
        self,
        *,
        step: int,
        time_s: float,
        atoms: Atoms,
        rxn_key: str | None = None,
        is_forward: bool = True,
    ) -> dict[str, Any]:
        """Record one OTF-KMC frame and elementary transition."""
        self.times_s.append(float(time_s))
        if rxn_key is not None:
            self.rxn_flux[(str(rxn_key), bool(is_forward))] += 1
            prod = self.product_events.get(str(rxn_key))
            if prod:
                self.product_counts[prod] += 1 if is_forward else -1

        rec: dict[str, Any] = {"step": int(step), "time_s": float(time_s)}
        if self.solute_symbol:
            seg = compute_segregation_fractions(atoms, self.solute_symbol)
            rec["seg_surface"] = seg["surface"]
            rec["seg_subsurface"] = seg["subsurface"]
            rec["seg_bulk"] = seg["bulk"]
        if self.alloy_pair is not None:
            rec["warren_cowley_sro"] = compute_warren_cowley_sro(
                atoms,
                self.alloy_pair[0],
                self.alloy_pair[1],
                cutoff=self.cutoff,
            )
        if self.track_oxide:
            ox = compute_oxide_slow_variables(atoms, cutoff_metal=self.cutoff)
            rec["theta_ox"] = ox.theta_ox
            rec["s_ox"] = ox.s_ox
            rec["rho_step"] = ox.rho_step
        if self.track_steinhardt:
            q4, q6 = compute_steinhardt_q4_q6(atoms, cutoff=self.cutoff)
            rec["q4"] = q4
            rec["q6"] = q6
        self.records.append(rec)
        return rec

    def summary(self) -> dict[str, Any]:
        """Return aggregated TOF, selectivity, net flux, and metrics."""
        dt = (
            float(self.times_s[-1] - self.times_s[0])
            if len(self.times_s) >= 2
            else 0.0
        )
        tofs = {
            prod: (float(cnt) / (dt * self.n_active_sites) if dt > 0.0 else 0.0)
            for prod, cnt in self.product_counts.items()
        }
        pos_tot = sum(max(0.0, v) for v in tofs.values())
        sels = {
            prod: (max(0.0, v) / pos_tot if pos_tot > 0.0 else 0.0)
            for prod, v in tofs.items()
        }
        net_flux: dict[str, int] = {}
        keys = {rk for rk, _ in self.rxn_flux}
        for rk in sorted(keys):
            net_flux[rk] = int(
                self.rxn_flux.get((rk, True), 0)
                - self.rxn_flux.get((rk, False), 0)
            )
        return {
            "n_frames": len(self.records),
            "elapsed_s": dt,
            "product_tofs": tofs,
            "selectivities": sels,
            "net_flux": net_flux,
        }
