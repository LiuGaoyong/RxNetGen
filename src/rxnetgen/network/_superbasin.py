"""Superbasin and fast-slow acceleration for on-the-fly KMC simulations.

Implements three mutually selectable acceleration schemes controlled by
``config.superbasin.scheme``:

* ``"askmc"``: Accelerated Superbasin KMC (Chatterjee & Voter, J. Chem. Phys.
  132, 194101, 2010; eOn ``askmc``). Symmetrically damps forward and reverse
  rates of frequently crossed state-pair edges while keeping fast rates at
  least ``askmc_gamma`` times the fastest unscaled escape rate.
* ``"reaction_scaling"``: Catalytic quasi-equilibrium reaction-channel scaling
  (Dybeck et al., J. Chem. Theory Comput. 13, 1525, 2017). Symmetrically damps
  reversible ``rxn_key`` channels whose forward/reverse counts reach
  quasi-equilibrium across the surface (ideal for rapid adsorbate diffusion
  where global graph hashes change every hop).
* ``"mcamc"``: Monte Carlo with Absorbing Markov Chains (Novotny, Phys. Rev.
  Lett. 74, 1, 1995; Puchala et al., J. Chem. Phys. 132, 134104, 2010; eOn
  ``mcamc``). Analytically computes exact superbasin exit probabilities and
  mean first-passage escape times via ``(I - T)^T n = e_{s_0}``, treating all
  gas-exchange (adsorption/desorption) edges strictly as absorbing exits so
  gas pressures stay exact inside every superbasin.
"""

from __future__ import annotations

from collections import OrderedDict, defaultdict, deque
from collections.abc import Mapping
import dataclasses as dc
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Literal

import numpy as np
from ase import Atoms
from ase.constraints import FixAtoms
from ase.units import kB
from graphatoms.utils.bytestool import atomic_write_text

from rxnetgen.config import SuperbasinConfig

__all__ = [
    "ChannelRate",
    "MCAMCJump",
    "SuperbasinDecision",
    "SuperbasinManager",
    "canonical_site_signature",
    "sample_phase_type_escape_time",
    "state_key_for_superbasin",
]


def canonical_site_signature(rows: np.ndarray) -> str:
    """Return canonical coset signature ``min(tuple(r) for r in rows)``.

    Preserves ordered pathway identity (unlike ``sorted(row)`` which aliases
    distinct ordered reaction directions on the same unordered atom set).
    """
    arr = np.asarray(rows, dtype=int)
    if arr.size == 0:
        return ""
    rows_2d = arr.reshape(1, -1) if arr.ndim == 1 else arr
    min_tup = min(tuple(int(x) for x in r.tolist()) for r in rows_2d)
    return ",".join(str(i) for i in min_tup)


def _quantize_periodic_positions(
    pos: np.ndarray,
    cell: np.ndarray,
    pbc: np.ndarray,
    res: float,
) -> np.ndarray | None:
    """Quantize periodic axes on a cyclic grid ``mod N_axis``."""
    try:
        scaled = np.linalg.solve(cell.T, pos.T).T
    except np.linalg.LinAlgError:
        return None
    scaled_perp = scaled.copy()
    scaled_perp[:, pbc] = 0.0
    pos_perp = scaled_perp @ cell
    q_out = np.rint(pos_perp / res).astype(np.int64)
    for ax in range(3):
        if bool(pbc[ax]):
            norm_ax = float(np.linalg.norm(cell[ax]))
            n_bins = max(1, int(round(norm_ax / res)))
            q_out[:, ax] = np.mod(
                np.rint(scaled[:, ax] * float(n_bins)).astype(np.int64),
                n_bins,
            )
    return q_out


def state_key_for_superbasin(
    system: Any,
    *,
    tolerance: float = 0.0,
    include_geometry: bool = False,
    geom_resolution: float = 0.15,
) -> str:
    """Return topology or joint topology+geometry state key for superbasins.

    When ``include_geometry=True`` or ``tolerance > 0``, quantizes periodic
    axes on a cyclic fractional integer grid ``mod N_axis`` so identical
    periodic geometries wrapped or jittering across cell boundaries never
    split states.
    """
    base = str(getattr(system, "hash", ""))
    if not (include_geometry or float(tolerance) > 0.0):
        return base
    pos = np.asarray(getattr(system, "positions", []), dtype=float)
    if pos.size == 0:
        return base
    res = max(1e-3, float(geom_resolution))
    q: np.ndarray | None = None
    if bool(getattr(system, "is_periodic", False)):
        cell = np.asarray(
            getattr(system, "ase_cell", getattr(system, "cell", None)),
            dtype=float,
        )
        pbc = np.asarray(
            getattr(system, "ase_pbc", getattr(system, "pbc", False)),
            dtype=bool,
        )
        if cell.shape == (3, 3) and bool(np.any(pbc)):
            q = _quantize_periodic_positions(pos, cell, pbc, res)
    if q is None:
        q = np.rint(pos / res).astype(np.int64)
    digest = hashlib.blake2b(q.tobytes(), digest_size=8).hexdigest()
    return f"{base}:g{digest}"


def sample_phase_type_escape_time(
    Q: np.ndarray,
    start_idx: int,
    mean_escape_time: float,
    u: float,
) -> float:
    """Sample absorbing-chain phase-type escape time from sub-generator ``Q``.

    Solves ``S(t) = e_{i0}^T exp(Q t) 1 = 1 - u`` via bracketed monotone
    bisection. Falls back cleanly to quasi-stationary exponential
    ``-mean_escape_time * ln(1 - u)`` when ``m > 32``, stiffness exceeds
    ``1e6`` (where ``expm(Q t)`` loses precision), or survival values become
    non-finite / outside ``[0, 1]``.
    """
    target = float(np.clip(1.0 - float(u), 1e-12, 1.0 - 1e-12))
    t_exp = float(-mean_escape_time * math.log(target))
    m = int(Q.shape[0])
    if (
        m <= 1
        or m > 32
        or not math.isfinite(mean_escape_time)
        or mean_escape_time <= 0.0
    ):
        return t_exp
    max_diag = float(np.max(np.abs(np.diag(Q)))) if m > 0 else 0.0
    if not math.isfinite(max_diag) or (max_diag * mean_escape_time) > 1e6:
        return t_exp
    try:
        from scipy.linalg import expm

        ones = np.ones(m, dtype=float)

        def _surv(t_val: float) -> float:
            if t_val <= 0.0:
                return 1.0
            mat = expm(Q * t_val)
            if not bool(np.all(np.isfinite(mat))):
                raise ValueError("Non-finite matrix exponential.")
            val = float(np.dot(mat[start_idx], ones))
            if not math.isfinite(val) or val < -1e-6 or val > 1.0 + 1e-6:
                raise ValueError(f"Out-of-bounds survival value {val!r}.")
            return float(np.clip(val, 0.0, 1.0))

        lo = 0.0
        hi = max(t_exp, 1e-15)
        for _ in range(40):
            if _surv(hi) <= target:
                break
            lo = hi
            hi *= 2.0
        else:
            return t_exp

        t_cur = 0.5 * (lo + hi)
        for _ in range(48):
            val = _surv(t_cur)
            if abs(val - target) <= 1e-9 or (hi - lo) <= 1e-9 * max(1.0, t_cur):
                return float(t_cur)
            if val > target:
                lo = t_cur
            else:
                hi = t_cur
            t_cur = 0.5 * (lo + hi)
        return float(t_cur)
    except Exception:
        return t_exp


@dc.dataclass(frozen=True)
class ChannelRate:
    """One candidate outgoing reaction channel (or per-site micro-channel)."""

    rxn_key: str
    is_forward: bool
    nmatched: int
    base_rate: float  # 1/s (for adsorption: rate per Pa, before * P)
    has_gas: bool = False
    gas_key: str | None = None
    site_signature: str = ""

    def effective_rate(
        self,
        env_pressure: dict[str, float],
        rate_overrides: Mapping[tuple[str, bool], float] | None = None,
        site_rate_overrides: (
            Mapping[tuple[str, bool, str], float] | None
        ) = None,
    ) -> float:
        """Return effective per-site rate (1/s) at ``env_pressure``."""
        if self.site_signature and site_rate_overrides is not None:
            skey = (self.rxn_key, self.is_forward, self.site_signature)
            if skey in site_rate_overrides:
                return max(0.0, float(site_rate_overrides[skey]))
        key = (self.rxn_key, self.is_forward)
        if rate_overrides is not None and key in rate_overrides:
            return max(0.0, float(rate_overrides[key]))
        rate = float(self.base_rate)
        if self.is_forward and self.has_gas and self.gas_key is not None:
            rate *= float(env_pressure.get(self.gas_key, 0.0))
        return max(0.0, rate)

    def total_rate(
        self,
        env_pressure: dict[str, float],
        rate_overrides: Mapping[tuple[str, bool], float] | None = None,
        site_rate_overrides: (
            Mapping[tuple[str, bool, str], float] | None
        ) = None,
    ) -> float:
        """Return ``nmatched * effective_rate`` in ``1/s``."""
        return float(self.nmatched) * self.effective_rate(
            env_pressure, rate_overrides, site_rate_overrides
        )


@dc.dataclass(frozen=True)
class MCAMCJump:
    """Exact absorbing-Markov-chain escape transition out of a superbasin."""

    exit_state_key: str
    exit_atoms: Atoms
    rxn_key: str
    is_forward: bool
    match_mode: np.ndarray | None
    dt: float
    rate_tot: float
    superbasin_size: int
    mean_escape_time: float
    exit_probability: float
    exit_state_energy: float = float("nan")
    site_signature: str = ""


@dc.dataclass(frozen=True)
class SuperbasinDecision:
    """Action returned by :meth:`SuperbasinManager.prepare_step`."""

    kmc_mode: Literal["bkl", "askmc", "reaction_scaling", "mcamc"] = "bkl"
    rate_overrides: dict[tuple[str, bool], float] | None = None
    site_rate_overrides: dict[tuple[str, bool, str], float] | None = None
    mcamc_jump: MCAMCJump | None = None
    rate_scale: float = 1.0
    superbasin_size: int = 1


def _extract_atoms_fixed_indices(atoms: Atoms) -> np.ndarray:
    """Return sorted int32 fixed indices from ``FixAtoms`` or ``is_fix``."""
    n = len(atoms)
    if n == 0:
        return np.empty(0, dtype=np.int32)
    mask = np.zeros(n, dtype=bool)
    for con in atoms.constraints or ():
        if isinstance(con, FixAtoms):
            idx = np.asarray(con.get_indices(), dtype=int)
            mask[idx[(idx >= 0) & (idx < n)]] = True
    if not np.any(mask) and "is_fix" in atoms.info:
        arr = np.asarray(atoms.info["is_fix"], dtype=bool)
        if len(arr) == n:
            mask = arr
    return np.flatnonzero(mask).astype(np.int32)


def _extract_atoms_serializable_info(atoms: Atoms) -> dict[str, Any]:
    """Capture JSON-serializable metadata tags needed across MCAMC jumps."""
    out: dict[str, Any] = {}
    for key in ("is_fix", "is_adsorbate", "n_clean_substrate"):
        if key not in atoms.info or atoms.info[key] is None:
            continue
        val = atoms.info[key]
        if isinstance(val, np.ndarray):
            out[key] = val.tolist()
        elif isinstance(val, int | float | bool | str | list):
            out[key] = val
    return out


@dc.dataclass(frozen=True)
class _MCAMCAnchor:
    """Shared reference geometry for delta-patch storage inside a superbasin."""

    numbers: np.ndarray
    cell: np.ndarray
    pbc: np.ndarray
    base_positions: np.ndarray
    fixed_indices: np.ndarray = dc.field(
        default_factory=lambda: np.empty(0, dtype=np.int32)
    )
    info: dict[str, Any] = dc.field(default_factory=dict)


@dc.dataclass(frozen=True)
class _AtomsDeltaPatch:
    """Sparse coordinate diff relative to an :class:`_MCAMCAnchor`."""

    anchor_key: str
    changed_indices: np.ndarray  # int32 (k,)
    new_positions: np.ndarray  # float64 (k, 3)
    fixed_indices: np.ndarray | None = None
    info: dict[str, Any] | None = None

    def reconstruct(self, anchor: _MCAMCAnchor) -> Atoms:
        pos = anchor.base_positions.copy()
        if self.changed_indices.size > 0:
            pos[self.changed_indices] = self.new_positions
        raw_info = self.info if self.info is not None else anchor.info
        info_out: dict[str, Any] = {}
        for k, v in raw_info.items():
            if k in ("is_fix", "is_adsorbate") and isinstance(v, list):
                info_out[k] = np.asarray(v, dtype=bool)
            else:
                info_out[k] = v
        atoms = Atoms(
            numbers=anchor.numbers.copy(),
            positions=pos,
            cell=anchor.cell.copy(),
            pbc=anchor.pbc.copy(),
            info=info_out,
        )
        eff_fix = (
            self.fixed_indices
            if self.fixed_indices is not None
            else anchor.fixed_indices
        )
        if eff_fix.size > 0:
            valid = eff_fix[(eff_fix >= 0) & (eff_fix < len(atoms))]
            if valid.size > 0:
                atoms.set_constraint(FixAtoms(indices=valid.tolist()))
                if "is_fix" not in atoms.info:
                    fmask = np.zeros(len(atoms), dtype=bool)
                    fmask[valid] = True
                    atoms.info["is_fix"] = fmask
        return atoms


@dc.dataclass
class _MCAMCStateCache:
    """Cached outgoing channels, recycled rates, and geometry patch."""

    state_key: str
    energy: float
    channels: list[ChannelRate]
    match_modes: dict[tuple[Any, ...], np.ndarray]
    dest_map: dict[tuple[str, bool, str], str] = dc.field(default_factory=dict)
    rate_overrides: dict[tuple[str, bool], float] = dc.field(
        default_factory=dict
    )
    site_rate_overrides: dict[tuple[str, bool, str], float] = dc.field(
        default_factory=dict
    )
    certified: bool = True
    patch: _AtomsDeltaPatch | None = None
    _anchors_ref: dict[str, _MCAMCAnchor] | None = dc.field(
        default=None, repr=False
    )

    @property
    def atoms(self) -> Atoms | None:
        if self.patch is None or self._anchors_ref is None:
            return None
        anchor = self._anchors_ref.get(self.patch.anchor_key)
        if anchor is None:
            return None
        return self.patch.reconstruct(anchor)


class SuperbasinManager:
    """Manages AS-KMC, reaction scaling, and MCAMC state across KMC steps."""

    def __init__(
        self,
        config: SuperbasinConfig | None = None,
        *,
        temperature: float = 300.0,
    ) -> None:
        self.cfg = config if config is not None else SuperbasinConfig()
        self.scheme = str(getattr(self.cfg, "scheme", "none")).lower()
        self.temperature = float(temperature)
        self._kbt = float(kB) * self.temperature

        # AS-KMC state: undirected edge = (min(s_a, s_b), max(s_a, s_b), rxn)
        self._pair_crossings: OrderedDict[tuple[str, str, str], int] = (
            OrderedDict()
        )
        self._pair_scales: dict[tuple[str, str, str], float] = {}
        self._known_dest: OrderedDict[tuple[str, str, bool, str], str] = (
            OrderedDict()
        )
        self._known_dest_by_chan: dict[
            tuple[str, str, bool], dict[str, str]
        ] = {}
        self._known_chan_rate: OrderedDict[tuple[str, str, bool], float] = (
            OrderedDict()
        )
        self._state_chan_rates: OrderedDict[
            str, dict[tuple[str, bool], float]
        ] = OrderedDict()
        self._state_chan_nmatched: OrderedDict[
            str, dict[tuple[str, bool], int]
        ] = OrderedDict()
        self._state_site_rates: OrderedDict[
            str, dict[tuple[str, bool, str], float]
        ] = OrderedDict()
        self._basin_states: set[str] = set()
        self._certified_states: set[str] = set()
        self._max_cached_states: int = 2048

        # reaction_scaling state: per reversible rxn_key (with sliding window)
        self._rxn_counts: dict[str, list[int]] = {}
        self._rxn_window: dict[str, deque[bool]] = {}
        self._rxn_scales: dict[str, float] = {}
        self._rxn_dir_rates: dict[str, dict[bool, float]] = {}

        # MCAMC state graph & union-find superbasins (bounded LRU)
        self._mcamc_states: OrderedDict[str, _MCAMCStateCache] = OrderedDict()
        self._mcamc_anchors: dict[str, _MCAMCAnchor] = {}
        self._mcamc_pair_counts: OrderedDict[tuple[str, str], int] = (
            OrderedDict()
        )
        self._uf_parent: dict[str, str] = {}
        self._uf_members: dict[str, set[str]] = {}

    @property
    def enabled(self) -> bool:
        return self.scheme != "none"

    def _cap_alpha(self) -> float:
        cap = float(getattr(self.cfg, "askmc_barrier_cap_ev", 0.0))
        if cap <= 0.0 or self._kbt <= 0.0:
            return 0.0
        return float(math.exp(-cap / self._kbt))

    @staticmethod
    def _edge_key(s_a: str, s_b: str, rxn_key: str) -> tuple[str, str, str]:
        return (s_a, s_b, rxn_key) if s_a <= s_b else (s_b, s_a, rxn_key)

    @staticmethod
    def _state_pair(s_a: str, s_b: str) -> tuple[str, str]:
        return (s_a, s_b) if s_a <= s_b else (s_b, s_a)

    # ------------------------------------------------------------------
    #  Union-Find helpers for MCAMC superbasins
    # ------------------------------------------------------------------
    def _uf_find(self, s: str) -> str:
        if s not in self._uf_parent:
            self._uf_parent[s] = s
            self._uf_members[s] = {s}
            return s
        root = s
        while self._uf_parent[root] != root:
            root = self._uf_parent[root]
        while self._uf_parent[s] != root:
            nxt = self._uf_parent[s]
            self._uf_parent[s] = root
            s = nxt
        return root

    def _basin_members(self, s: str) -> list[str]:
        if s not in self._uf_parent:
            return [s]
        root = self._uf_find(s)
        members = self._uf_members.get(root)
        if members is not None:
            return sorted(members)
        return sorted(k for k in self._uf_parent if self._uf_find(k) == root)

    def _uf_union(self, s_a: str, s_b: str) -> bool:
        ra = self._uf_find(s_a)
        rb = self._uf_find(s_b)
        if ra == rb:
            return False
        ma = self._uf_members.setdefault(ra, {ra})
        mb = self._uf_members.setdefault(rb, {rb})
        max_sz = max(2, int(getattr(self.cfg, "mcamc_max_basin_size", 128)))
        if len(ma) + len(mb) > max_sz:
            return False
        if ra < rb:
            self._uf_parent[rb] = ra
            ma.update(mb)
            self._uf_members.pop(rb, None)
        else:
            self._uf_parent[ra] = rb
            mb.update(ma)
            self._uf_members.pop(ra, None)
        return True

    # ------------------------------------------------------------------
    #  State registration & pre-step preparation
    # ------------------------------------------------------------------
    def register_state(
        self,
        state_key: str,
        *,
        energy: float,
        atoms: Atoms | None,
        channels: list[ChannelRate],
        match_modes: dict[tuple[Any, ...], np.ndarray] | None = None,
        rate_overrides: Mapping[tuple[str, bool], float] | None = None,
        site_rate_overrides: (
            Mapping[tuple[str, bool, str], float] | None
        ) = None,
        certified: bool = True,
    ) -> None:
        """Cache a visited state's outgoing channels for MCAMC / AS-KMC."""
        if certified:
            self._certified_states.add(state_key)
        else:
            self._certified_states.discard(state_key)
        if self.scheme == "mcamc":
            root = self._uf_find(state_key)
            prev = self._mcamc_states.get(state_key)
            dest_map = dict(prev.dest_map) if prev is not None else {}
            merged_ov = dict(prev.rate_overrides) if prev is not None else {}
            if rate_overrides:
                merged_ov.update(
                    {
                        (str(k[0]), bool(k[1])): float(v)
                        for k, v in rate_overrides.items()
                    }
                )
            merged_site_ov = (
                dict(prev.site_rate_overrides) if prev is not None else {}
            )
            if site_rate_overrides:
                merged_site_ov.update(
                    {
                        (str(k[0]), bool(k[1]), str(k[2])): float(v)
                        for k, v in site_rate_overrides.items()
                    }
                )
            e_val = float(energy)
            if not np.isfinite(e_val) and prev is not None:
                e_val = prev.energy
            patch: _AtomsDeltaPatch | None = (
                prev.patch if prev is not None else None
            )
            if atoms is not None:
                nums = np.asarray(atoms.get_atomic_numbers(), dtype=np.int32)
                cell = np.asarray(atoms.get_cell().array, dtype=float)
                pbc = np.asarray(atoms.get_pbc(), dtype=bool)
                pos = np.asarray(atoms.get_positions(), dtype=float)
                fix_idx = _extract_atoms_fixed_indices(atoms)
                at_info = _extract_atoms_serializable_info(atoms)
                anchor_key = root
                anchor = self._mcamc_anchors.get(anchor_key)
                if (
                    anchor is None
                    or len(anchor.numbers) != len(nums)
                    or not np.array_equal(anchor.numbers, nums)
                    or not np.allclose(anchor.cell, cell, atol=1e-8)
                ):
                    anchor_key = state_key
                    anchor = self._mcamc_anchors.get(anchor_key)
                    if anchor is None:
                        anchor = _MCAMCAnchor(
                            numbers=nums.copy(),
                            cell=cell.copy(),
                            pbc=pbc.copy(),
                            base_positions=pos.copy(),
                            fixed_indices=fix_idx.copy(),
                            info=dict(at_info),
                        )
                        self._mcamc_anchors[anchor_key] = anchor
                        if root not in self._mcamc_anchors:
                            self._mcamc_anchors[root] = anchor
                            anchor_key = root
                diff_mask = np.any(
                    np.abs(pos - anchor.base_positions) > 1e-12, axis=1
                )
                chg_idx = np.flatnonzero(diff_mask).astype(np.int32)
                patch_fix = (
                    None
                    if np.array_equal(fix_idx, anchor.fixed_indices)
                    else fix_idx.copy()
                )
                patch_info = None if at_info == anchor.info else dict(at_info)
                patch = _AtomsDeltaPatch(
                    anchor_key=anchor_key,
                    changed_indices=chg_idx,
                    new_positions=pos[chg_idx].copy(),
                    fixed_indices=patch_fix,
                    info=patch_info,
                )
            self._mcamc_states[state_key] = _MCAMCStateCache(
                state_key=state_key,
                energy=e_val,
                channels=list(channels),
                match_modes=(
                    {k: np.array(v, copy=True) for k, v in match_modes.items()}
                    if match_modes is not None
                    else (prev.match_modes if prev is not None else {})
                ),
                dest_map=dest_map,
                rate_overrides=merged_ov,
                site_rate_overrides=merged_site_ov,
                certified=bool(certified),
                patch=patch,
                _anchors_ref=self._mcamc_anchors,
            )
            self._mcamc_states.move_to_end(state_key)
            evicted_any = False
            while len(self._mcamc_states) > self._max_cached_states:
                old_k, _ = self._mcamc_states.popitem(last=False)
                self._certified_states.discard(old_k)
                evicted_any = True
            if (
                evicted_any
                and len(self._mcamc_anchors) > self._max_cached_states
            ):
                live_anchors = {
                    st.patch.anchor_key
                    for st in self._mcamc_states.values()
                    if st.patch is not None
                }
                for ak in list(self._mcamc_anchors):
                    if ak not in live_anchors:
                        self._mcamc_anchors.pop(ak, None)

    def prepare_step(
        self,
        state_key: str,
        channels: list[ChannelRate],
        env_pressure: dict[str, float],
        *,
        base_rate_overrides: Mapping[tuple[str, bool], float] | None = None,
        base_site_rate_overrides: (
            Mapping[tuple[str, bool, str], float] | None
        ) = None,
        rng: np.random.Generator | None = None,
    ) -> SuperbasinDecision:
        """Compute either rate overrides (AS-KMC/scaling) or an MCAMC jump."""
        site_ov_copy = (
            dict(base_site_rate_overrides) if base_site_rate_overrides else None
        )
        if self.scheme == "none":
            return SuperbasinDecision(
                kmc_mode="bkl",
                rate_overrides=(
                    dict(base_rate_overrides)
                    if base_rate_overrides is not None
                    else None
                ),
                site_rate_overrides=site_ov_copy,
            )

        if self.scheme == "askmc":
            return self._prepare_askmc(
                state_key,
                channels,
                env_pressure,
                base_rate_overrides,
                base_site_rate_overrides,
            )

        if self.scheme == "reaction_scaling":
            return self._prepare_reaction_scaling(
                channels,
                env_pressure,
                base_rate_overrides,
                base_site_rate_overrides,
            )

        if self.scheme == "mcamc":
            jump = self._try_mcamc_escape(
                state_key,
                env_pressure,
                base_rate_overrides,
                base_site_rate_overrides=base_site_rate_overrides,
                rng=rng,
            )
            if jump is not None:
                return SuperbasinDecision(
                    kmc_mode="mcamc",
                    mcamc_jump=jump,
                    superbasin_size=jump.superbasin_size,
                )
            return SuperbasinDecision(
                kmc_mode="bkl",
                rate_overrides=(
                    dict(base_rate_overrides)
                    if base_rate_overrides is not None
                    else None
                ),
                site_rate_overrides=site_ov_copy,
                superbasin_size=len(self._basin_members(state_key)),
            )

        raise ValueError(f"Unknown superbasin scheme: {self.scheme!r}")

    def _resolve_askmc_channel_scales(
        self,
        state_key: str,
        ch: ChannelRate,
    ) -> tuple[float, dict[str, float]]:
        """Return ``(channel_avg_scale, per_sig_scales)`` for ``ch``."""
        sig_map = self._known_dest_by_chan.get(
            (state_key, ch.rxn_key, ch.is_forward)
        )
        if not sig_map:
            return 1.0, {}
        if ch.site_signature:
            dst = sig_map.get(ch.site_signature) or sig_map.get("")
            if dst is None:
                return 1.0, {}
            sc = float(
                self._pair_scales.get(
                    self._edge_key(state_key, dst, ch.rxn_key), 1.0
                )
            )
            return sc, ({ch.site_signature: sc} if sc < 1.0 else {})
        if "" in sig_map and len(sig_map) == 1:
            sc = float(
                self._pair_scales.get(
                    self._edge_key(state_key, sig_map[""], ch.rxn_key), 1.0
                )
            )
            return sc, {}
        n_tot = max(1, int(ch.nmatched))
        coset_items = [(s, d) for s, d in sig_map.items() if s != ""]
        if len(coset_items) > n_tot:
            coset_items = coset_items[-n_tot:]
        sc_map = {
            s: float(
                self._pair_scales.get(
                    self._edge_key(state_key, d, ch.rxn_key), 1.0
                )
            )
            for s, d in coset_items
        }
        if not sc_map or all(v >= 1.0 for v in sc_map.values()):
            return 1.0, {}
        n_unmapped = max(0, n_tot - len(sc_map))
        avg_sc = (float(n_unmapped) + sum(sc_map.values())) / float(n_tot)
        return avg_sc, sc_map

    def _apply_askmc_channel_damping(
        self,
        ch: ChannelRate,
        eff_r: float,
        avg_scale: float,
        sig_scales: dict[str, float],
        overrides: dict[tuple[str, bool], float],
        site_overrides: dict[tuple[str, bool, str], float],
    ) -> float:
        """Apply ``avg_scale`` / ``sig_scales`` to ``overrides``; return min."""
        key = (ch.rxn_key, ch.is_forward)
        if not sig_scales:
            overrides[key] = eff_r * avg_scale
            for (rk, fwd, s_sig), s_rate in list(site_overrides.items()):
                if rk == ch.rxn_key and fwd == ch.is_forward:
                    site_overrides[(rk, fwd, s_sig)] = s_rate * avg_scale
            return avg_scale
        n_tot = max(1, int(ch.nmatched))
        existing_sigs = [
            s_sig
            for (rk, fwd, s_sig) in site_overrides
            if rk == ch.rxn_key and fwd == ch.is_forward
        ]
        if existing_sigs:
            scaled_vals: list[float] = []
            for s_sig in existing_sigs:
                sc_i = sig_scales.get(s_sig, 1.0)
                s_key = (ch.rxn_key, ch.is_forward, s_sig)
                new_r = site_overrides[s_key] * sc_i
                site_overrides[s_key] = new_r
                scaled_vals.append(new_r)
            n_rem = max(0, n_tot - len(scaled_vals))
            overrides[key] = (sum(scaled_vals) + float(n_rem) * eff_r) / float(
                n_tot
            )
        else:
            overrides[key] = eff_r * avg_scale
            if n_tot > 1:
                for s_sig, sc_i in sig_scales.items():
                    site_overrides[(ch.rxn_key, ch.is_forward, s_sig)] = (
                        eff_r * sc_i
                    )
        return min(sig_scales.values())

    def _prepare_askmc(
        self,
        state_key: str,
        channels: list[ChannelRate],
        env_pressure: dict[str, float],
        base_rate_overrides: Mapping[tuple[str, bool], float] | None,
        base_site_rate_overrides: (
            Mapping[tuple[str, bool, str], float] | None
        ) = None,
    ) -> SuperbasinDecision:
        overrides: dict[tuple[str, bool], float] = (
            dict(base_rate_overrides) if base_rate_overrides is not None else {}
        )
        site_overrides: dict[tuple[str, bool, str], float] = (
            dict(base_site_rate_overrides)
            if base_site_rate_overrides is not None
            else {}
        )
        require_cert = bool(getattr(self.cfg, "require_certified_basin", False))
        if require_cert and (
            state_key not in self._certified_states
            or any(s not in self._certified_states for s in self._basin_states)
        ):
            return SuperbasinDecision(
                kmc_mode="bkl",
                rate_overrides=overrides if overrides else None,
                site_rate_overrides=site_overrides if site_overrides else None,
                rate_scale=1.0,
                superbasin_size=max(1, len(self._basin_states)),
            )
        state_rates: dict[tuple[str, bool], float] = {}
        state_nmatched: dict[tuple[str, bool], int] = {}
        min_scale = 1.0
        applied_any = False

        for ch in channels:
            key = (ch.rxn_key, ch.is_forward)
            eff_r = ch.effective_rate(
                env_pressure, base_rate_overrides, base_site_rate_overrides
            )
            tot_r = float(ch.nmatched) * eff_r
            self._known_chan_rate[(state_key, ch.rxn_key, ch.is_forward)] = (
                tot_r
            )
            state_rates[key] = tot_r
            state_nmatched[key] = max(1, int(ch.nmatched))
            avg_scale, sig_scales = self._resolve_askmc_channel_scales(
                state_key, ch
            )
            if avg_scale < 1.0 or any(v < 1.0 for v in sig_scales.values()):
                ch_min = self._apply_askmc_channel_damping(
                    ch, eff_r, avg_scale, sig_scales, overrides, site_overrides
                )
                min_scale = min(min_scale, ch_min)
                applied_any = True

        self._state_chan_rates[state_key] = state_rates
        self._state_chan_rates.move_to_end(state_key)
        self._state_chan_nmatched[state_key] = state_nmatched
        self._state_chan_nmatched.move_to_end(state_key)
        if base_site_rate_overrides:
            self._state_site_rates[state_key] = dict(base_site_rate_overrides)
            self._state_site_rates.move_to_end(state_key)
        else:
            self._state_site_rates.pop(state_key, None)
        while len(self._state_chan_rates) > self._max_cached_states:
            old_sk, _ = self._state_chan_rates.popitem(last=False)
            self._state_chan_nmatched.pop(old_sk, None)
            self._state_site_rates.pop(old_sk, None)
        while len(self._known_chan_rate) > 8 * self._max_cached_states:
            self._known_chan_rate.popitem(last=False)
        return SuperbasinDecision(
            kmc_mode="askmc" if applied_any else "bkl",
            rate_overrides=overrides if overrides else None,
            site_rate_overrides=site_overrides if site_overrides else None,
            rate_scale=min_scale,
            superbasin_size=max(1, len(self._basin_states)),
        )

    def _prepare_reaction_scaling(
        self,
        channels: list[ChannelRate],
        env_pressure: dict[str, float],
        base_rate_overrides: Mapping[tuple[str, bool], float] | None,
        base_site_rate_overrides: (
            Mapping[tuple[str, bool, str], float] | None
        ) = None,
    ) -> SuperbasinDecision:
        overrides: dict[tuple[str, bool], float] = (
            dict(base_rate_overrides) if base_rate_overrides is not None else {}
        )
        site_overrides: dict[tuple[str, bool, str], float] = (
            dict(base_site_rate_overrides)
            if base_site_rate_overrides is not None
            else {}
        )
        min_scale = 1.0
        applied_any = False
        for ch in channels:
            eff_r = ch.effective_rate(
                env_pressure, base_rate_overrides, base_site_rate_overrides
            )
            tot_r = float(ch.nmatched) * eff_r
            d_map = self._rxn_dir_rates.setdefault(ch.rxn_key, {})
            d_map[ch.is_forward] = tot_r
            scale = float(self._rxn_scales.get(ch.rxn_key, 1.0))
            if scale < 1.0:
                overrides[(ch.rxn_key, ch.is_forward)] = eff_r * scale
                for (rk, fwd, s_sig), s_rate in list(site_overrides.items()):
                    if rk == ch.rxn_key and fwd == ch.is_forward:
                        site_overrides[(rk, fwd, s_sig)] = s_rate * scale
                min_scale = min(min_scale, scale)
                applied_any = True

        return SuperbasinDecision(
            kmc_mode="reaction_scaling" if applied_any else "bkl",
            rate_overrides=overrides if overrides else None,
            site_rate_overrides=site_overrides if site_overrides else None,
            rate_scale=min_scale,
            superbasin_size=1,
        )

    @staticmethod
    def _route_mcamc_channel(
        st: _MCAMCStateCache,
        ch: ChannelRate,
        k_ch: float,
        i: int,
        idx_map: dict[str, int],
        internal_rates: list[tuple[int, float]],
        local_exits: list[tuple[ChannelRate, float]],
    ) -> None:
        """Route a micro-channel into internal hops or absorbing exits."""
        if ch.has_gas:
            local_exits.append((ch, k_ch))
            return
        sig_key = (ch.rxn_key, ch.is_forward, ch.site_signature)
        dest = st.dest_map.get(sig_key)
        if dest is None and ch.site_signature == "":
            site_dests = [
                (s_sig, d_sk)
                for (rk, fwd, s_sig), d_sk in st.dest_map.items()
                if rk == ch.rxn_key and fwd == ch.is_forward
            ]
            if len(site_dests) == 1 and (
                ch.nmatched <= 1 or site_dests[0][0] == ""
            ):
                dest = site_dests[0][1]
            elif len(site_dests) > 0 and ch.nmatched > 1:
                per_site = k_ch / float(ch.nmatched)
                mapped_n = min(len(site_dests), int(ch.nmatched))
                for _, d_sk in site_dests[:mapped_n]:
                    if d_sk in idx_map and idx_map[d_sk] != i:
                        internal_rates.append((idx_map[d_sk], per_site))
                    else:
                        local_exits.append((ch, per_site))
                rem_n = int(ch.nmatched) - mapped_n
                if rem_n > 0:
                    local_exits.append((ch, rem_n * per_site))
                return
        if dest is not None and dest in idx_map:
            j = idx_map[dest]
            if j != i:
                internal_rates.append((j, k_ch))
        else:
            local_exits.append((ch, k_ch))

    def _build_mcamc_transient_system(
        self,
        basin: list[str],
        state_key: str,
        env_pressure: dict[str, float],
        base_rate_overrides: Mapping[tuple[str, bool], float] | None,
        base_site_rate_overrides: (
            Mapping[tuple[str, bool, str], float] | None
        ) = None,
    ) -> (
        tuple[np.ndarray, np.ndarray, list[tuple[int, ChannelRate, float]]]
        | None
    ):
        """Assemble transient Markov matrix ``T``, ``K_out``, and ``exits``."""
        m = len(basin)
        idx_map = {sk: i for i, sk in enumerate(basin)}
        T = np.zeros((m, m), dtype=float)
        K_out = np.zeros(m, dtype=float)
        exits: list[tuple[int, ChannelRate, float]] = []

        for i, sk in enumerate(basin):
            st = self._mcamc_states[sk]
            ov: dict[tuple[str, bool], float] | None = (
                dict(st.rate_overrides) if st.rate_overrides else None
            )
            site_ov: dict[tuple[str, bool, str], float] | None = (
                dict(st.site_rate_overrides) if st.site_rate_overrides else None
            )
            if sk == state_key:
                if base_rate_overrides is not None:
                    ov = dict(ov) if ov is not None else {}
                    ov.update(base_rate_overrides)
                if base_site_rate_overrides is not None:
                    site_ov = dict(site_ov) if site_ov is not None else {}
                    site_ov.update(base_site_rate_overrides)
            internal_rates: list[tuple[int, float]] = []
            local_exits: list[tuple[ChannelRate, float]] = []
            for ch in st.channels:
                k_ch = ch.total_rate(env_pressure, ov, site_ov)
                if k_ch <= 0.0:
                    continue
                self._route_mcamc_channel(
                    st, ch, k_ch, i, idx_map, internal_rates, local_exits
                )

            k_sum = sum(k for _, k in internal_rates) + sum(
                k for _, k in local_exits
            )
            if k_sum <= 0.0:
                return None
            K_out[i] = k_sum
            for j, k_ch in internal_rates:
                T[i, j] += k_ch / k_sum
            for ch, k_ch in local_exits:
                exits.append((i, ch, k_ch))

        return (T, K_out, exits) if exits else None

    def _try_mcamc_escape(
        self,
        state_key: str,
        env_pressure: dict[str, float],
        base_rate_overrides: Mapping[tuple[str, bool], float] | None,
        *,
        base_site_rate_overrides: (
            Mapping[tuple[str, bool, str], float] | None
        ) = None,
        rng: np.random.Generator | None = None,
    ) -> MCAMCJump | None:
        basin = self._basin_members(state_key)
        m = len(basin)
        if m < 2:
            return None
        require_cert = bool(getattr(self.cfg, "require_certified_basin", False))
        for sk in basin:
            st = self._mcamc_states.get(sk)
            if st is None or st.patch is None or not st.channels:
                return None
            if require_cert and not st.certified:
                return None

        built = self._build_mcamc_transient_system(
            basin,
            state_key,
            env_pressure,
            base_rate_overrides,
            base_site_rate_overrides,
        )
        if built is None:
            return None
        T, K_out, exits = built
        i0 = basin.index(state_key)

        M = np.eye(m, dtype=float) - T
        cond_limit = float(getattr(self.cfg, "mcamc_cond_limit", 1e12))
        try:
            cond_val = float(np.linalg.cond(M))
        except Exception:
            return None
        if not np.isfinite(cond_val) or cond_val > cond_limit:
            return None

        e0 = np.zeros(m, dtype=float)
        e0[i0] = 1.0
        try:
            n_visits = np.linalg.solve(M.T, e0)
        except np.linalg.LinAlgError:
            return None

        if np.any(~np.isfinite(n_visits)) or float(np.min(n_visits)) < -1e-7:
            return None
        n_visits = np.maximum(0.0, n_visits)

        t_res = n_visits / K_out
        mean_escape_time = float(np.sum(t_res))
        if not np.isfinite(mean_escape_time) or mean_escape_time <= 0.0:
            return None

        exit_probs = np.asarray(
            [t_res[i] * k_ch for i, _, k_ch in exits], dtype=float
        )
        prob_sum = float(np.sum(exit_probs))
        if not np.isfinite(prob_sum) or abs(prob_sum - 1.0) > 1e-3:
            return None
        exit_probs = np.maximum(0.0, exit_probs) / prob_sum

        rho1, rho2 = np.random.random(2) if rng is None else rng.random(2)
        pick = int(
            min(
                np.searchsorted(np.cumsum(exit_probs), rho1),
                len(exits) - 1,
            )
        )
        exit_idx, exit_ch, _ = exits[pick]
        exit_sk = basin[exit_idx]
        exit_st = self._mcamc_states[exit_sk]
        if exit_st.atoms is None:
            return None
        mm = exit_st.match_modes.get(
            (exit_ch.rxn_key, exit_ch.is_forward, exit_ch.site_signature)
        )
        if mm is None:
            mm = exit_st.match_modes.get((exit_ch.rxn_key, exit_ch.is_forward))

        # Exact phase-type escape time from transient sub-generator Q:
        # Q[i, i] = -K_out[i], Q[i, j] = K_out[i] * T[i, j] (i != j).
        Q = T * K_out[:, None]
        np.fill_diagonal(Q, -K_out)
        dt = sample_phase_type_escape_time(Q, i0, mean_escape_time, float(rho2))
        return MCAMCJump(
            exit_state_key=exit_sk,
            exit_atoms=exit_st.atoms,
            rxn_key=exit_ch.rxn_key,
            is_forward=exit_ch.is_forward,
            match_mode=(mm.copy() if mm is not None else None),
            dt=dt,
            rate_tot=1.0 / mean_escape_time,
            superbasin_size=m,
            mean_escape_time=mean_escape_time,
            exit_probability=float(exit_probs[pick]),
            exit_state_energy=float(exit_st.energy),
            site_signature=exit_ch.site_signature,
        )

    # ------------------------------------------------------------------
    #  Post-step transition recording & basin/scaling updates
    # ------------------------------------------------------------------
    def record_transition(
        self,
        *,
        prev_state: str,
        next_state: str,
        rxn_key: str,
        is_forward: bool,
        has_gas: bool,
        prev_channels: list[ChannelRate] | None = None,
        env_pressure: dict[str, float] | None = None,
        was_mcamc_jump: bool = False,
        site_signature: str = "",
    ) -> None:
        """Update crossing counts, scaling factors, or MCAMC basin graph."""
        if self.scheme == "none":
            return
        pres = env_pressure if env_pressure is not None else {}

        if self.scheme == "askmc":
            self._record_askmc_transition(
                prev_state=prev_state,
                next_state=next_state,
                rxn_key=rxn_key,
                is_forward=is_forward,
                prev_channels=prev_channels,
                env_pressure=pres,
                site_signature=site_signature,
            )
            return

        if self.scheme == "reaction_scaling":
            self._record_reaction_scaling_transition(
                rxn_key=rxn_key,
                is_forward=is_forward,
                prev_channels=prev_channels,
                env_pressure=pres,
            )
            return

        if self.scheme == "mcamc":
            self._record_mcamc_transition(
                prev_state=prev_state,
                next_state=next_state,
                rxn_key=rxn_key,
                is_forward=is_forward,
                has_gas=has_gas,
                was_mcamc_jump=was_mcamc_jump,
                env_pressure=pres,
                site_signature=site_signature,
            )

    def _has_site_rates_for_chan(self, st_k: str, rk: str, fwd: bool) -> bool:
        """Return True if ``st_k`` has per-coset recycled rates on channel."""
        s_map = self._state_site_rates.get(st_k)
        if not s_map:
            return False
        return any(r_k == rk and f_w == fwd for (r_k, f_w, _) in s_map)

    def _edge_coset_rate(
        self, st_k: str, rk: str, fwd: bool, site_sig: str
    ) -> float | None:
        """Return unscaled transition rate of ``(st_k, rk, fwd, site_sig)``."""
        if site_sig:
            s_map = self._state_site_rates.get(st_k)
            if s_map and (rk, fwd, site_sig) in s_map:
                return float(s_map[(rk, fwd, site_sig)])
        tot_r = self._known_chan_rate.get((st_k, rk, fwd))
        if tot_r is None:
            return None
        if not site_sig:
            return float(tot_r)
        n_m = self._state_chan_nmatched.get(st_k, {}).get((rk, fwd), 1)
        return float(tot_r) / float(max(1, n_m))

    def _unscaled_flux_for_channel(
        self,
        st_k: str,
        rk_o: str,
        fwd_o: bool,
        tot_rate: float,
        nmatched: int,
        edge: tuple[str, str, str],
        site_sig: str = "",
    ) -> float:
        """Return unscaled rate contribution of ``(st_k, rk_o, fwd_o)``."""
        sig_map = self._known_dest_by_chan.get((st_k, rk_o, fwd_o))
        st_site_ov = self._state_site_rates.get(st_k)
        if st_site_ov and not site_sig:
            chan_ov = {
                s: float(r)
                for (rk, fw, s), r in st_site_ov.items()
                if rk == rk_o and fw == fwd_o
            }
            if chan_ov:
                unscaled_sum = 0.0
                for s, r_val in chan_ov.items():
                    dst = sig_map.get(s) if sig_map else None
                    if dst is not None:
                        e_other = self._edge_key(st_k, dst, rk_o)
                        if (
                            e_other == edge
                            or self._pair_scales.get(e_other, 1.0) < 1.0
                        ):
                            continue
                    unscaled_sum += r_val
                return unscaled_sum
        if not sig_map:
            return float(tot_rate)
        if site_sig:
            dst = sig_map.get(site_sig) or sig_map.get("")
            if dst is None:
                return float(tot_rate)
            e_other = self._edge_key(st_k, dst, rk_o)
            if e_other == edge or self._pair_scales.get(e_other, 1.0) < 1.0:
                return 0.0
            return float(tot_rate)
        if "" in sig_map and len(sig_map) == 1:
            e_other = self._edge_key(st_k, sig_map[""], rk_o)
            if e_other == edge or self._pair_scales.get(e_other, 1.0) < 1.0:
                return 0.0
            return float(tot_rate)
        n_tot = max(1, int(nmatched))
        coset_items = [(s, d) for s, d in sig_map.items() if s != ""]
        if len(coset_items) > n_tot:
            coset_items = coset_items[-n_tot:]
        n_fast_or_self = 0
        for _, dst in coset_items:
            e_other = self._edge_key(st_k, dst, rk_o)
            if e_other == edge or self._pair_scales.get(e_other, 1.0) < 1.0:
                n_fast_or_self += 1
        n_unscaled = max(0, n_tot - n_fast_or_self)
        return (float(n_unscaled) / float(n_tot)) * float(tot_rate)

    def _max_unscaled_channel_rate(
        self,
        *,
        edge: tuple[str, str, str],
        prev_state: str,
        next_state: str,
        rxn_key: str,
        is_forward: bool,
        prev_channels: list[ChannelRate] | None,
        env_pressure: dict[str, float],
    ) -> float:
        """Compute maximum rate among unscaled channels adjacent to ``edge``."""
        k_slow_max = 0.0
        for st_k, skip_ch in (
            (prev_state, (rxn_key, is_forward)),
            (next_state, (rxn_key, not is_forward)),
        ):
            nm_map = self._state_chan_nmatched.get(st_k, {})
            for (rk_o, fwd_o), r_o in self._state_chan_rates.get(
                st_k, {}
            ).items():
                if (
                    rk_o,
                    fwd_o,
                ) == skip_ch and not self._has_site_rates_for_chan(
                    st_k, rk_o, fwd_o
                ):
                    continue
                n_m = nm_map.get((rk_o, fwd_o), 1)
                k_slow_max = max(
                    k_slow_max,
                    self._unscaled_flux_for_channel(
                        st_k, rk_o, fwd_o, float(r_o), n_m, edge
                    ),
                )
        if prev_channels is None:
            return k_slow_max
        for ch in prev_channels:
            if (
                ch.rxn_key == rxn_key
                and ch.is_forward == is_forward
                and not self._has_site_rates_for_chan(
                    prev_state, ch.rxn_key, ch.is_forward
                )
            ):
                continue
            k_slow_max = max(
                k_slow_max,
                self._unscaled_flux_for_channel(
                    prev_state,
                    ch.rxn_key,
                    ch.is_forward,
                    ch.total_rate(env_pressure),
                    ch.nmatched,
                    edge,
                    ch.site_signature,
                ),
            )
        return k_slow_max

    def _set_known_dest(
        self,
        state_key: str,
        rxn_key: str,
        is_forward: bool,
        site_signature: str,
        dest_state: str,
    ) -> None:
        """Insert/refresh ``_known_dest`` and its per-channel secondary map."""
        full_k = (state_key, rxn_key, is_forward, site_signature)
        self._known_dest[full_k] = dest_state
        self._known_dest.move_to_end(full_k)
        chan_map = self._known_dest_by_chan.setdefault(
            (state_key, rxn_key, is_forward), {}
        )
        chan_map.pop(site_signature, None)
        chan_map[site_signature] = dest_state
        while len(self._known_dest) > 8 * self._max_cached_states:
            (ev_s, ev_rk, ev_fwd, ev_sig), _ = self._known_dest.popitem(
                last=False
            )
            sub = self._known_dest_by_chan.get((ev_s, ev_rk, ev_fwd))
            if sub is not None:
                sub.pop(ev_sig, None)
                if not sub:
                    self._known_dest_by_chan.pop((ev_s, ev_rk, ev_fwd), None)

    def _record_askmc_transition(
        self,
        *,
        prev_state: str,
        next_state: str,
        rxn_key: str,
        is_forward: bool,
        prev_channels: list[ChannelRate] | None,
        env_pressure: dict[str, float],
        site_signature: str = "",
    ) -> None:
        self._set_known_dest(
            prev_state, rxn_key, is_forward, site_signature, next_state
        )
        self._set_known_dest(
            next_state, rxn_key, not is_forward, site_signature, prev_state
        )
        edge = self._edge_key(prev_state, next_state, rxn_key)

        was_scaled = float(self._pair_scales.get(edge, 1.0)) < 1.0
        escaped = (
            bool(self._pair_scales)
            and not was_scaled
            and next_state not in self._basin_states
        )
        if escaped and bool(getattr(self.cfg, "askmc_reset_on_escape", True)):
            self._pair_crossings.clear()
            self._pair_scales.clear()
            self._basin_states.clear()
            return

        self._pair_crossings[edge] = self._pair_crossings.get(edge, 0) + 1
        self._pair_crossings.move_to_end(edge)
        while len(self._pair_crossings) > 8 * self._max_cached_states:
            self._pair_crossings.popitem(last=False)
        nf = max(1, int(getattr(self.cfg, "askmc_nf", 10)))
        if (
            prev_state == next_state
            or self._pair_crossings[edge] < nf
            or (self._pair_crossings[edge] % nf) != 0
        ):
            return

        alpha_step = float(getattr(self.cfg, "askmc_alpha", 0.5))
        gamma = float(getattr(self.cfg, "askmc_gamma", 10.0))
        old_scale = float(self._pair_scales.get(edge, 1.0))

        k_fwd = self._edge_coset_rate(
            prev_state, rxn_key, is_forward, site_signature
        )
        k_rev = self._edge_coset_rate(
            next_state, rxn_key, not is_forward, site_signature
        )
        cand_rates = [r for r in (k_fwd, k_rev) if r is not None and r > 0]
        k_edge_min = min(cand_rates) if cand_rates else 0.0
        k_slow_max = self._max_unscaled_channel_rate(
            edge=edge,
            prev_state=prev_state,
            next_state=next_state,
            rxn_key=rxn_key,
            is_forward=is_forward,
            prev_channels=prev_channels,
            env_pressure=env_pressure,
        )

        new_scale = old_scale * alpha_step
        if k_edge_min > 0.0 and k_slow_max > 0.0:
            new_scale = max(new_scale, (gamma * k_slow_max) / k_edge_min)
        cap_alpha = self._cap_alpha()
        if cap_alpha > 0.0:
            new_scale = max(new_scale, cap_alpha)
        new_scale = float(min(1.0, max(1e-15, new_scale)))
        if new_scale < 1.0:
            self._pair_scales[edge] = new_scale
            self._basin_states.add(prev_state)
            self._basin_states.add(next_state)

    def _record_reaction_scaling_transition(
        self,
        *,
        rxn_key: str,
        is_forward: bool,
        prev_channels: list[ChannelRate] | None,
        env_pressure: dict[str, float],
    ) -> None:
        is_scaled = float(self._rxn_scales.get(rxn_key, 1.0)) < 1.0
        counts = self._rxn_counts.setdefault(rxn_key, [0, 0])
        nf = max(1, int(getattr(self.cfg, "askmc_nf", 10)))
        win_len = max(20, 4 * nf)
        win = self._rxn_window.get(rxn_key)
        if win is None:
            win = deque(maxlen=win_len)
            self._rxn_window[rxn_key] = win
        n_f_prev = sum(1 for x in win if x)
        n_r_prev = len(win) - n_f_prev

        # A non-equilibrated slow reaction occurred -> reset scaling window.
        if (
            bool(self._rxn_scales)
            and not is_scaled
            and min(n_f_prev, n_r_prev) < nf
            and bool(getattr(self.cfg, "askmc_reset_on_escape", True))
        ):
            self._rxn_scales.clear()
            self._rxn_counts.clear()
            self._rxn_window.clear()
            self._rxn_dir_rates.clear()
            return

        counts[0 if is_forward else 1] += 1
        win.append(bool(is_forward))
        n_f = sum(1 for x in win if x)
        n_r = len(win) - n_f
        n_tot = len(win)
        qe_tol = max(0.0, float(getattr(self.cfg, "qe_flux_tol", 0.1)))
        alpha_step = min(
            1.0, max(1e-6, float(getattr(self.cfg, "askmc_alpha", 0.5)))
        )

        # Auto-unscale if a previously scaled channel loses quasi-equilibrium
        # inside the sliding window.
        if (
            is_scaled
            and n_tot >= nf
            and (abs(n_f - n_r) / n_tot) > 2.0 * qe_tol
        ):
            unscaled = float(self._rxn_scales[rxn_key]) / alpha_step
            if unscaled >= 1.0:
                self._rxn_scales.pop(rxn_key, None)
            else:
                self._rxn_scales[rxn_key] = unscaled
            return

        if (
            min(n_f, n_r) >= nf
            and ((counts[0] + counts[1]) % nf) == 0
            and (abs(n_f - n_r) / n_tot) <= qe_tol
        ):
            gamma = float(getattr(self.cfg, "askmc_gamma", 10.0))
            old_scale = float(self._rxn_scales.get(rxn_key, 1.0))

            d_rates = self._rxn_dir_rates.get(rxn_key, {})
            pos_rates = [r for r in d_rates.values() if r > 0.0]
            k_rxn_min = min(pos_rates) if pos_rates else 0.0

            k_slow_max = 0.0
            if prev_channels is not None:
                for ch in prev_channels:
                    if ch.rxn_key == rxn_key:
                        continue
                    if float(self._rxn_scales.get(ch.rxn_key, 1.0)) >= 1.0:
                        k_slow_max = max(
                            k_slow_max, ch.total_rate(env_pressure)
                        )

            new_scale = old_scale * alpha_step
            if k_rxn_min > 0.0 and k_slow_max > 0.0:
                new_scale = max(new_scale, (gamma * k_slow_max) / k_rxn_min)
            cap_alpha = self._cap_alpha()
            if cap_alpha > 0.0:
                new_scale = max(new_scale, cap_alpha)
            new_scale = float(min(1.0, max(1e-15, new_scale)))
            if new_scale < 1.0:
                self._rxn_scales[rxn_key] = new_scale

    def _record_mcamc_transition(
        self,
        *,
        prev_state: str,
        next_state: str,
        rxn_key: str,
        is_forward: bool,
        has_gas: bool,
        was_mcamc_jump: bool,
        env_pressure: dict[str, float],
        site_signature: str = "",
    ) -> None:
        # Never merge across gas-exchange transitions or self-loops.
        if has_gas or prev_state == next_state:
            return

        st_prev = self._mcamc_states.get(prev_state)
        if st_prev is not None:
            st_prev.dest_map[(rxn_key, is_forward, site_signature)] = next_state
        st_next = self._mcamc_states.get(next_state)
        if st_next is not None:
            st_next.dest_map[(rxn_key, not is_forward, site_signature)] = (
                prev_state
            )

        if was_mcamc_jump:
            return

        grouping = str(
            getattr(self.cfg, "mcamc_grouping", "transition_counting")
        ).lower()
        pair = self._state_pair(prev_state, next_state)
        self._mcamc_pair_counts[pair] = self._mcamc_pair_counts.get(pair, 0) + 1
        self._mcamc_pair_counts.move_to_end(pair)
        while len(self._mcamc_pair_counts) > 8 * self._max_cached_states:
            self._mcamc_pair_counts.popitem(last=False)

        if grouping == "transition_counting":
            thresh = max(
                1, int(getattr(self.cfg, "mcamc_transition_threshold", 5))
            )
            if self._mcamc_pair_counts[pair] >= thresh:
                self._uf_union(prev_state, next_state)
        elif grouping == "rate":
            r_thresh = float(getattr(self.cfg, "mcamc_rate_threshold", 1e6))
            if st_prev is not None and st_next is not None:
                k_f = max(
                    (
                        ch.total_rate(env_pressure)
                        for ch in st_prev.channels
                        if ch.rxn_key == rxn_key and ch.is_forward == is_forward
                    ),
                    default=0.0,
                )
                k_r = max(
                    (
                        ch.total_rate(env_pressure)
                        for ch in st_next.channels
                        if ch.rxn_key == rxn_key
                        and ch.is_forward == (not is_forward)
                    ),
                    default=0.0,
                )
                if k_f >= r_thresh and k_r >= r_thresh:
                    self._uf_union(prev_state, next_state)
        elif grouping == "energy_level":
            e_win = float(getattr(self.cfg, "mcamc_energy_window_ev", 0.3))
            if (
                st_prev is not None
                and st_next is not None
                and np.isfinite(st_prev.energy)
                and np.isfinite(st_next.energy)
            ) and abs(st_prev.energy - st_next.energy) <= e_win:
                self._uf_union(prev_state, next_state)

    # ------------------------------------------------------------------
    #  JSON persistence for restart
    # ------------------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        return {
            "scheme": self.scheme,
            "pair_crossings": [
                [k[0], k[1], k[2], int(v)]
                for k, v in self._pair_crossings.items()
            ],
            "pair_scales": [
                [k[0], k[1], k[2], float(v)]
                for k, v in self._pair_scales.items()
            ],
            "known_dest": [
                [k[0], k[1], bool(k[2]), str(k[3]), str(v)]
                for k, v in self._known_dest.items()
            ],
            "basin_states": sorted(self._basin_states),
            "certified_states": sorted(self._certified_states),
            "rxn_counts": {
                k: [int(v[0]), int(v[1])] for k, v in self._rxn_counts.items()
            },
            "rxn_window": {
                k: [bool(x) for x in v] for k, v in self._rxn_window.items()
            },
            "rxn_dir_rates": {
                k: {("fwd" if d else "rev"): float(r) for d, r in v.items()}
                for k, v in self._rxn_dir_rates.items()
            },
            "rxn_scales": {k: float(v) for k, v in self._rxn_scales.items()},
            "mcamc_pair_counts": [
                [k[0], k[1], int(v)] for k, v in self._mcamc_pair_counts.items()
            ],
            "uf_parent": dict(self._uf_parent),
            "mcamc_anchors": {
                ak: {
                    "numbers": anc.numbers.tolist(),
                    "cell": anc.cell.tolist(),
                    "pbc": anc.pbc.tolist(),
                    "base_positions": anc.base_positions.tolist(),
                    "fixed_indices": anc.fixed_indices.tolist(),
                    "info": dict(anc.info),
                }
                for ak, anc in self._mcamc_anchors.items()
            },
            "mcamc_states_meta": {
                sk: {
                    "energy": (
                        float(st.energy) if np.isfinite(st.energy) else None
                    ),
                    "certified": bool(st.certified),
                    "channels": [
                        [
                            ch.rxn_key,
                            bool(ch.is_forward),
                            int(ch.nmatched),
                            float(ch.base_rate),
                            bool(ch.has_gas),
                            ch.gas_key,
                            ch.site_signature,
                        ]
                        for ch in st.channels
                    ],
                    "dest_map": [
                        [rk, bool(fwd), str(sig), str(dst)]
                        for (rk, fwd, sig), dst in st.dest_map.items()
                    ],
                    "rate_overrides": [
                        [rk, bool(fwd), float(r)]
                        for (rk, fwd), r in st.rate_overrides.items()
                    ],
                    **(
                        {
                            "site_rate_overrides": [
                                [rk, bool(fwd), str(sig), float(r)]
                                for (
                                    rk,
                                    fwd,
                                    sig,
                                ), r in st.site_rate_overrides.items()
                            ]
                        }
                        if st.site_rate_overrides
                        else {}
                    ),
                    "patch": (
                        {
                            "anchor_key": st.patch.anchor_key,
                            "changed_indices": (
                                st.patch.changed_indices.tolist()
                            ),
                            "new_positions": st.patch.new_positions.tolist(),
                            "fixed_indices": (
                                st.patch.fixed_indices.tolist()
                                if st.patch.fixed_indices is not None
                                else None
                            ),
                            "info": (
                                dict(st.patch.info)
                                if st.patch.info is not None
                                else None
                            ),
                        }
                        if st.patch is not None
                        else None
                    ),
                }
                for sk, st in self._mcamc_states.items()
            },
        }

    def save(self, path: Path | str) -> None:
        if not self.enabled:
            return
        atomic_write_text(Path(path), json.dumps(self.to_dict(), indent=2))

    def load(self, path: Path | str) -> None:
        p = Path(path)
        if not p.exists():
            return
        data = json.loads(p.read_text())
        if str(data.get("scheme", "")).lower() != self.scheme:
            return
        self._pair_crossings = OrderedDict()
        for sa, sb, rk, cnt in data.get("pair_crossings", []):
            self._pair_crossings[(str(sa), str(sb), str(rk))] = int(cnt)
        self._pair_scales = {
            (str(sa), str(sb), str(rk)): float(sc)
            for sa, sb, rk, sc in data.get("pair_scales", [])
        }
        self._known_dest = OrderedDict()
        self._known_dest_by_chan = {}
        for item in data.get("known_dest", []):
            if len(item) == 5:
                sk, rk, fwd, sig, dst = item
                self._set_known_dest(
                    str(sk), str(rk), bool(fwd), str(sig), str(dst)
                )
            elif len(item) == 4:
                sk, rk, fwd, dst = item
                self._set_known_dest(str(sk), str(rk), bool(fwd), "", str(dst))
        self._basin_states = {str(s) for s in data.get("basin_states", [])}
        self._certified_states = {
            str(s) for s in data.get("certified_states", [])
        }
        self._rxn_counts = {
            str(k): [int(v[0]), int(v[1])]
            for k, v in data.get("rxn_counts", {}).items()
        }
        nf = max(1, int(getattr(self.cfg, "askmc_nf", 10)))
        win_len = max(20, 4 * nf)
        self._rxn_window = {
            str(k): deque((bool(x) for x in v), maxlen=win_len)
            for k, v in data.get("rxn_window", {}).items()
        }
        self._rxn_dir_rates = {
            str(k): {
                (d == "fwd" or d is True): float(r) for d, r in d_map.items()
            }
            for k, d_map in data.get("rxn_dir_rates", {}).items()
            if isinstance(d_map, dict)
        }
        self._rxn_scales = {
            str(k): float(v) for k, v in data.get("rxn_scales", {}).items()
        }
        self._mcamc_pair_counts = OrderedDict()
        for sa, sb, cnt in data.get("mcamc_pair_counts", []):
            self._mcamc_pair_counts[(str(sa), str(sb))] = int(cnt)
        self._uf_parent = {
            str(k): str(v) for k, v in data.get("uf_parent", {}).items()
        }
        self._uf_members = defaultdict(set)
        for node in list(self._uf_parent):
            root = self._uf_find(node)
            self._uf_members.setdefault(root, set()).add(node)
        self._uf_members = dict(self._uf_members)
        self._mcamc_states = OrderedDict()
        self._mcamc_anchors = {}
        for ak, anc_d in data.get("mcamc_anchors", {}).items():
            self._mcamc_anchors[str(ak)] = _MCAMCAnchor(
                numbers=np.asarray(anc_d["numbers"], dtype=np.int32),
                cell=np.asarray(anc_d["cell"], dtype=float),
                pbc=np.asarray(anc_d["pbc"], dtype=bool),
                base_positions=np.asarray(anc_d["base_positions"], dtype=float),
                fixed_indices=np.asarray(
                    anc_d.get("fixed_indices", []), dtype=np.int32
                ),
                info=dict(anc_d.get("info", {})),
            )
        for sk, meta in data.get("mcamc_states_meta", {}).items():
            e_raw = meta.get("energy")
            e_val = float(e_raw) if e_raw is not None else float("nan")
            ch_list = [
                ChannelRate(
                    rxn_key=str(c[0]),
                    is_forward=bool(c[1]),
                    nmatched=int(c[2]),
                    base_rate=float(c[3]),
                    has_gas=bool(c[4]),
                    gas_key=str(c[5]) if c[5] is not None else None,
                    site_signature=str(c[6]) if len(c) > 6 else "",
                )
                for c in meta.get("channels", [])
            ]
            d_map: dict[tuple[str, bool, str], str] = {}
            for item in meta.get("dest_map", []):
                if len(item) == 4:
                    rk, fwd, sig, dst = item
                    d_map[(str(rk), bool(fwd), str(sig))] = str(dst)
                elif len(item) == 3:
                    rk, fwd, dst = item
                    d_map[(str(rk), bool(fwd), "")] = str(dst)
            r_ov = {
                (str(rk), bool(fwd)): float(r)
                for rk, fwd, r in meta.get("rate_overrides", [])
            }
            sr_ov = {
                (str(rk), bool(fwd), str(sig)): float(r)
                for rk, fwd, sig, r in meta.get("site_rate_overrides", [])
            }
            p_raw = meta.get("patch")
            patch_obj = (
                _AtomsDeltaPatch(
                    anchor_key=str(p_raw["anchor_key"]),
                    changed_indices=np.asarray(
                        p_raw["changed_indices"], dtype=np.int32
                    ),
                    new_positions=np.asarray(
                        p_raw["new_positions"], dtype=float
                    ),
                    fixed_indices=(
                        np.asarray(p_raw["fixed_indices"], dtype=np.int32)
                        if p_raw.get("fixed_indices") is not None
                        else None
                    ),
                    info=(
                        dict(p_raw["info"])
                        if isinstance(p_raw.get("info"), dict)
                        else None
                    ),
                )
                if isinstance(p_raw, dict)
                else None
            )
            self._mcamc_states[str(sk)] = _MCAMCStateCache(
                state_key=str(sk),
                energy=e_val,
                channels=ch_list,
                match_modes={},
                dest_map=d_map,
                rate_overrides=r_ov,
                site_rate_overrides=sr_ov,
                certified=bool(meta.get("certified", True)),
                patch=patch_obj,
                _anchors_ref=self._mcamc_anchors,
            )
