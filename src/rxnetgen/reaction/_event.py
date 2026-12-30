"""Core KMC event models (``RTGP``, ``EventBase``, ``EventInfo``)."""

from __future__ import annotations

from abc import ABC, abstractmethod
import dataclasses as dc
from functools import cached_property
import inspect
import math
from typing import Any, Literal, Self, override

import numpy as np
from ase import Atoms
from ase.geometry import find_mic
from ase.units import _e, _hplanck, invcm, kB as _ase_kB
from ase.visualize import view as _ase_view
from graphatoms.base import OurFrozenModel
from graphatoms.system import Gas, SysGraph, System
from pydantic import BaseModel, PositiveFloat, PositiveInt, model_validator

from ._geometry_apply import (
    _align_pattern_to_atoms,
    apply_adsorption_once,
    apply_desorption_once,
    apply_reaction_once,
)
from ._graph_ops import (
    _moved_atoms_by_graph,
    _pattern_spanning_edges,
    _select_match_row,
    _unwrap_coords_along_tree,
    _unwrap_coords_batch_along_tree,
    compute_event_hash,
    count_distinct_graph_matches,
    count_distinct_reaction_pathways,
    count_distinct_reaction_pathways_from_gens,
    graph_isomorphism_match,
    moved_reactant_atoms,
    normalize_match_row,
    normalize_match_rows,
    partition_reaction_pathway_cosets,
    partition_rows_by_aut_gens,
    reaction_automorphism_generators,
    reaction_automorphism_order,
    select_match_row_for_apply,
    simplify_rtgp_graphs,
)

__all__ = [
    "ApplyPayload",
    "DEFAULT_CHECK_FMAX",
    "DEFAULT_CHECK_FQMIN",
    "EventBase",
    "EventInfo",
    "MoveABC",
    "RTGP",
    "_align_pattern_to_atoms",
    "_pattern_spanning_edges",
    "_select_match_row",
    "_unwrap_coords_along_tree",
    "_unwrap_coords_batch_along_tree",
    "apply_adsorption_once",
    "apply_desorption_once",
    "apply_reaction_once",
    "compute_event_hash",
    "compute_tunneling_kappa",
    "count_distinct_graph_matches",
    "count_distinct_reaction_pathways",
    "count_distinct_reaction_pathways_from_gens",
    "free_energy_clamped",
    "graph_isomorphism_match",
    "h",
    "kB",
    "moved_reactant_atoms",
    "normalize_match_row",
    "partition_rows_by_aut_gens",
    "normalize_match_rows",
    "partition_reaction_pathway_cosets",
    "reaction_automorphism_generators",
    "reaction_automorphism_order",
    "select_match_row_for_apply",
    "simplify_rtgp_graphs",
]

h = _hplanck / _e  # Planck constant in eV*s
kB = _ase_kB  # Boltzmann constant in eV/K
DEFAULT_CHECK_FMAX = 0.1
DEFAULT_CHECK_FQMIN = 5.0

_GL_NODES_64, _GL_WEIGHTS_64 = np.polynomial.legendre.leggauss(64)
_LAG_NODES_64, _LAG_WEIGHTS_64 = np.polynomial.laguerre.laggauss(64)

_LOW_FREQ_SUPPORT_CACHE: dict[type[Any], bool] = {}


def _supports_low_freq_treatment(cls: type[Any]) -> bool:
    """Return whether ``cls.get_free_energy`` accepts ``low_freq_treatment``."""
    cached = _LOW_FREQ_SUPPORT_CACHE.get(cls)
    if cached is not None:
        return cached
    try:
        params = inspect.signature(cls.get_free_energy).parameters
        ok = "low_freq_treatment" in params
    except (AttributeError, TypeError, ValueError):
        ok = False
    _LOW_FREQ_SUPPORT_CACHE[cls] = ok
    return ok


def free_energy_clamped(
    struct: SysGraph,
    *,
    fqmin: float = 30.0,
    temp: float = 300.0,
    pressure: float | None = None,
    force_fallback: bool = False,
) -> float:
    """Compute Truhlar-clamped free energy compatibly on ``graphatoms>=4.2.0``.

    Delegates directly to ``struct.get_free_energy(..., low_freq_treatment=
    "clamp")`` when supported (``graphatoms>=4.2.1``). On ``graphatoms 4.2.0``:

    * :class:`graphatoms.system.Gas` already uses Truhlar clamping by default;
    * surface/cluster :class:`graphatoms.system.SysGraph` structures evaluate
      the exact clamped ``HarmonicThermo`` expression matching ``4.2.1``.
    """
    if not force_fallback and _supports_low_freq_treatment(type(struct)):
        fn: Any = struct.get_free_energy
        kwargs: dict[str, Any] = {
            "fqmin": float(fqmin),
            "temp": float(temp),
            "low_freq_treatment": "clamp",
        }
        if pressure is not None:
            kwargs["pressure"] = float(pressure)
        return float(fn(**kwargs))

    if isinstance(struct, Gas):
        pres = 101325.0 if pressure is None else float(pressure)
        return float(
            struct.get_free_energy(
                fqmin=float(fqmin),
                temp=float(temp),
                pressure=pres,
            )
        )

    e_elec = struct.energy
    if e_elec is None:
        raise ValueError("Electronic energy must be populated.")
    e_val = float(e_elec)
    if struct.frequencies is None:
        return e_val
    freqs = np.asarray(struct.frequencies, dtype=float).ravel()
    pos = freqs[freqs > 0.0]
    if pos.size == 0:
        return e_val
    evib = np.maximum(pos, abs(float(fqmin))) * float(invcm)
    t_val = float(temp)
    if t_val == 0.0:
        return float(e_val + 0.5 * float(np.sum(evib)))
    from ase.thermochemistry import HarmonicThermo

    thermo = HarmonicThermo(
        vib_energies=evib,  # type: ignore[arg-type]
        potentialenergy=e_val,
        ignore_imag_modes=True,
    )
    return float(thermo.get_helmholtz_energy(temperature=t_val, verbose=False))


def _eckart_log_transmission(
    e1: np.ndarray,
    e2: np.ndarray,
    alpha1: float,
    alpha2: float,
    hw_ev: float,
) -> np.ndarray:
    """Overflow-free log-space 1D asymmetric Eckart transmission ``log T(E)``.

    Uses ``cosh(p + q) - cosh(|p - q|) = 2 sinh(p) sinh(q)`` so deep low-T
    tunneling never overflows ``cosh`` or cancels catastrophically.
    """
    scale = (2.0 * math.sqrt(alpha1 * alpha2)) / (
        math.sqrt(alpha1) + math.sqrt(alpha2)
    )
    pref = 2.0 * math.pi / hw_ev
    p = scale * np.sqrt(np.maximum(0.0, pref * e1))
    q = scale * np.sqrt(np.maximum(0.0, pref * e2))
    z = p + q
    pos = (p > 0.0) & (q > 0.0)
    log_t = np.full_like(z, -np.inf, dtype=float)
    if not bool(np.any(pos)):
        return log_t
    pp = p[pos]
    qq = q[pos]
    zz = z[pos]
    log_num = (
        pp
        + qq
        + np.log(np.maximum(-np.expm1(-2.0 * pp), 1e-300))
        + np.log(np.maximum(-np.expm1(-2.0 * qq), 1e-300))
    )
    disc = 4.0 * alpha1 * alpha2 - (math.pi**2)
    if disc >= 0.0:
        d2pi = math.sqrt(disc)
        log_2cz = zz + np.log1p(np.exp(-2.0 * zz))
        log_2cd = d2pi + math.log1p(math.exp(-2.0 * d2pi))
        log_2den = np.logaddexp(log_2cz, log_2cd)
    else:
        cd = math.cos(math.sqrt(-disc))
        log_2den = np.where(
            zz > 20.0,
            zz
            + np.log(
                np.maximum(
                    1.0 + 2.0 * cd * np.exp(-zz) + np.exp(-2.0 * zz), 1e-300
                )
            ),
            np.log(
                np.maximum(2.0 * (np.cosh(np.minimum(zz, 20.0)) + cd), 1e-300)
            ),
        )
    log_t[pos] = np.minimum(0.0, log_num - log_2den)
    return log_t


def _eckart_transmission(
    e1: np.ndarray,
    e2: np.ndarray,
    alpha1: float,
    alpha2: float,
    hw_ev: float,
) -> np.ndarray:
    """Overflow-free 1D asymmetric Eckart transmission probability ``T(E)``."""
    return np.exp(_eckart_log_transmission(e1, e2, alpha1, alpha2, hw_ev))


def _logsumexp_1d(log_vals: np.ndarray) -> float:
    """Return ``log(sum(exp(log_vals)))`` safely for 1D arrays."""
    finite = log_vals[np.isfinite(log_vals)]
    if finite.size == 0:
        return -math.inf
    m_val = float(np.max(finite))
    return m_val + float(np.log(np.sum(np.exp(finite - m_val))))


def compute_tunneling_kappa(
    nu_imag_cm1: float,
    temperature: float,
    *,
    mode: str = "none",
    ea_fwd_ev: float | None = None,
    ea_rev_ev: float | None = None,
) -> float:
    """Compute a microscopic-reversibility-preserving tunneling factor kappa.

    All supported modes (``"none"``, ``"wigner"``, ``"bell"``, ``"eckart"``)
    are strictly symmetric under ``ea_fwd_ev <-> ea_rev_ev`` so
    ``kappa_fwd == kappa_rev`` identically.
    """
    m = str(mode).lower()
    if m == "none":
        return 1.0
    if m not in ("wigner", "bell", "eckart"):
        raise ValueError(
            f"Unsupported tunneling_mode={mode!r}. "
            "Choose 'none', 'wigner', 'bell', or 'eckart'."
        )
    nu = abs(float(nu_imag_cm1))
    temp = float(temperature)
    if nu <= 1e-6 or temp <= 0.0:
        return 1.0
    kbt = float(kB) * temp
    hw_ev = nu * float(invcm)
    u = hw_ev / kbt

    if m == "wigner":
        return float(1.0 + (u * u) / 24.0)

    if ea_fwd_ev is None or ea_rev_ev is None:
        return float(1.0 + (u * u) / 24.0)
    v1 = float(ea_fwd_ev)
    v2 = float(ea_rev_ev)
    if not (math.isfinite(v1) and math.isfinite(v2)) or min(v1, v2) <= 1e-6:
        return 1.0

    v0 = min(v1, v2)
    beta_v0 = v0 / kbt
    # Integrate t = (E - E_TS) / (kB*T) on [-beta_v0, 0] + [0, inf).
    t_neg = 0.5 * beta_v0 * (_GL_NODES_64 - 1.0)
    w_neg = 0.5 * beta_v0 * _GL_WEIGHTS_64
    t_pos = _LAG_NODES_64
    w_pos = _LAG_WEIGHTS_64
    log_w_neg = np.log(np.maximum(w_neg, 1e-300))

    if m == "bell":
        slope = (2.0 * math.pi) / u
        # Below barrier: overflow-free log(w * exp(-t) / (1 + exp(-slope*t)))
        log_terms_neg = log_w_neg - t_neg - np.logaddexp(0.0, -slope * t_neg)
        log_int_neg = _logsumexp_1d(log_terms_neg)
        log_p_pos = -np.logaddexp(0.0, -slope * t_pos)
        int_pos = float(np.sum(w_pos * np.exp(log_p_pos)))
        if log_int_neg > 700.0:
            return float(math.exp(700.0))
        int_neg = (
            0.0 if not math.isfinite(log_int_neg) else math.exp(log_int_neg)
        )
        return float(max(1.0, int_neg + int_pos))

    # Asymmetric 1D Eckart transmission (symmetric in v1 <-> v2).
    alpha1 = 2.0 * math.pi * v1 / hw_ev
    alpha2 = 2.0 * math.pi * v2 / hw_ev
    e1_neg = v1 + t_neg * kbt
    e2_neg = v2 + t_neg * kbt
    log_t_neg = _eckart_log_transmission(e1_neg, e2_neg, alpha1, alpha2, hw_ev)
    log_int_neg = _logsumexp_1d(log_w_neg - t_neg + log_t_neg)
    e1_pos = v1 + t_pos * kbt
    e2_pos = v2 + t_pos * kbt
    trans_pos = _eckart_transmission(e1_pos, e2_pos, alpha1, alpha2, hw_ev)
    int_pos = float(np.sum(w_pos * trans_pos))
    if log_int_neg > 700.0:
        return float(math.exp(700.0))
    int_neg = 0.0 if not math.isfinite(log_int_neg) else math.exp(log_int_neg)
    return float(max(1.0, int_neg + int_pos))


def _fmt_opt_float(val: float | None) -> str:
    """Format an optional float without crashing when ``val is None``."""
    return "None" if val is None else f"{float(val):.3f}"


def _fmt_minima_diag(label: str, graph: SysGraph) -> str:
    fq_part = (
        f"Fqmin={', '.join(f'{i:.3f}' for i in graph.frequencies[:3])}"
        f"|Threshold={DEFAULT_CHECK_FQMIN}"
        if graph.frequencies is not None
        else ""
    )
    return (
        f"The {label} should be a minima. "
        f"Fmax={_fmt_opt_float(graph.fmax)}|Threshold={DEFAULT_CHECK_FMAX}, "
        f"{fq_part}"
    )


class MoveABC(ABC):
    """Abstract base class for state-transition moves."""

    @abstractmethod
    def apply(
        self,
        atoms: System,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        """Apply this move to the given system."""


class RTGP(OurFrozenModel):
    """Frozen validated container for ``(R, T, G, P)`` reaction graphs."""

    R: SysGraph
    T: SysGraph | None = None
    G: Gas | None = None
    P: SysGraph
    check_frequency: bool = True

    @model_validator(mode="after")
    def __check_something(self) -> Self:
        self.__check_basic()
        self.__chech_gas()
        self.__check_ts()
        return self

    def __check_basic(self) -> None:
        only_force = not bool(self.check_frequency)
        if not isinstance(self.R, self.P.__class__):
            raise ValueError("The `R` and `P` should be of the same class.")
        if not self.R.check_minima(
            fmax=DEFAULT_CHECK_FMAX,
            fqmin=DEFAULT_CHECK_FQMIN,
            only_force=only_force,
        ):
            raise ValueError(_fmt_minima_diag("reactant", self.R))
        if not self.P.check_minima(
            fmax=DEFAULT_CHECK_FMAX,
            fqmin=DEFAULT_CHECK_FQMIN,
            only_force=only_force,
        ):
            raise ValueError(_fmt_minima_diag("product", self.P))
        if not self.R.is_connected:
            raise ValueError("The `R` should be a connected graph.")
        if not self.P.is_connected:
            raise ValueError("The `P` should be a connected graph.")
        if self.R.is_periodic != self.P.is_periodic:
            raise ValueError(
                "The `R` and `P` should be of the same periodicity."
            )
        if self.R.is_orthorhombic != self.P.is_orthorhombic:
            raise ValueError(
                "The `R` and `P` should be of the same orthorhombicity."
            )
        if not np.allclose(self.R.ase_cell, self.P.ase_cell):
            raise ValueError("The `R` and `P` should have the same cell.")

        if self.R.hash == self.P.hash:
            key_r = self.R.get_key_for_metadata(use_positions_uuid=True)
            key_p = self.P.get_key_for_metadata(use_positions_uuid=True)
            if key_r == key_p:
                raise ValueError(
                    "The `R` and `P` should have different uuid. (Note: this "
                    f"reaction's R & P have the same hash={self.R.hash}.)"
                )

        if self.T is None and self.G is None:
            raise ValueError("At least one of `T` and `G` should be not None.")

    def __chech_gas(self) -> None:
        if self.G is None:
            return
        only_force = not bool(self.check_frequency)
        if not self.G.check_minima(
            fmax=DEFAULT_CHECK_FMAX,
            fqmin=DEFAULT_CHECK_FQMIN,
            only_force=only_force,
        ):
            raise ValueError(_fmt_minima_diag("gas", self.G))
        n = abs(len(self.P) - len(self.R))
        if len(self.G) != int(n):
            raise ValueError(
                "The number of gas atoms should match the difference in "
                "the number of atoms between the product and reactant."
            )
        small, big = sorted([self.R, self.P], key=len)
        z = np.append(small.numbers, self.G.numbers)
        if not np.array_equal(z, big.numbers):
            raise ValueError(
                "The combined numbers of the small `R/P` and "
                "gas should match the numbers of the big `R/P`."
            )

    def __check_ts(self) -> None:
        if self.T is None:
            return
        if bool(self.check_frequency) or self.T.frequencies is not None:
            ts_ok = self.T.check_ts(
                fmax=DEFAULT_CHECK_FMAX, fqmin=DEFAULT_CHECK_FQMIN
            )
        else:
            ts_ok = (
                self.T.natoms > 1
                and self.T.energy is not None
                and self.T.fmax is not None
                and float(self.T.fmax) <= DEFAULT_CHECK_FMAX
            )
        if not ts_ok:
            fq_part = (
                f"Fqmin={','.join(f'{i:.3f}' for i in self.T.frequencies[:3])}"
                f"|Threshold={DEFAULT_CHECK_FQMIN}"
                if self.T.frequencies is not None
                else ""
            )
            raise ValueError(
                "The `T` should be a transition state. "
                f"Fmax={_fmt_opt_float(self.T.fmax)}"
                f"|Threshold={DEFAULT_CHECK_FMAX}, {fq_part}"
            )
        if not isinstance(self.T, self.R.__class__):
            raise ValueError("The `R` and `T` should be of the same class.")
        if len(self.T) != max(len(self.R), len(self.P)):
            raise ValueError(
                "The number of atoms in the transition state should equal "
                "the maximum number of atoms in the reactant and product."
            )

    @override
    def _string(self) -> str:
        r_fml = self.R.symbols.get_chemical_formula("metal")
        p_fml = self.P.symbols.get_chemical_formula("metal")
        before, after = f"{r_fml}:{self.R.hash}", f"{p_fml}:{self.P.hash}"
        if self.G is not None:
            gas_fml = self.G.symbols.get_chemical_formula("metal")
            if len(self.R) < len(self.P):
                before = f"{gas_fml} + {before}"
            else:
                after = f"{gas_fml} + {after}"
        if self.T is None:
            ts = "none"
        else:
            ts_fml = self.T.symbols.get_chemical_formula("metal")
            ts = f"{ts_fml}:{self.T.hash}"
        return f"{before} --> {ts} --> {after}"

    @cached_property
    @override
    def hash(self) -> str:
        return compute_event_hash(r=self.R, p=self.P, t=self.T, g=self.G)

    def analysis_moved_atoms_by_geometry(
        self,
        min_distance: PositiveFloat = 0.05,
    ) -> set[int]:
        """Return atom indices displaced by at least ``min_distance``."""
        n = min(len(i) for i in [self.R, self.P, self.T] if i is not None)
        r_geom, p_geom = self.R.positions[:n, :], self.P.positions[:n, :]
        use_pbc = bool(self.R.is_periodic)

        def _dists(a: np.ndarray, b: np.ndarray) -> np.ndarray:
            diff = a - b
            if use_pbc:
                _, d = find_mic(
                    diff,
                    self.R.ase_cell,
                    pbc=self.R.ase_pbc,  # type: ignore[arg-type]
                )
                return np.asarray(d, dtype=float)
            return np.linalg.norm(diff, axis=1)

        rp_var = _dists(r_geom, p_geom) < min_distance
        if self.T is not None:
            t_geom = self.T.positions[:n, :]
            rt_var = _dists(r_geom, t_geom) < min_distance
            tp_var = _dists(t_geom, p_geom) < min_distance
            rp_var = rp_var & rt_var & tp_var
        return {i for i in range(n) if not rp_var[i]}

    def analysis_moved_atoms_by_graph(self) -> set[int]:
        """Return atom indices whose bonding changes across ``R, T, P``."""
        return _moved_atoms_by_graph(r=self.R, p=self.P, t=self.T)

    def simplify(
        self,
        *args: Any,
        env_hop: PositiveInt = 1,
        env_radius: PositiveFloat = 5.0,
        **kwargs: Any,
    ) -> Self:
        """Simplify the event by removing spectator atoms."""
        del args, kwargs
        r, t, g, p = simplify_rtgp_graphs(
            r=self.R,
            p=self.P,
            t=self.T,
            g=self.G,
            env_hop=int(env_hop),
            env_radius=float(env_radius),
            exclude_energetics=False,
        )
        return self.__class__(
            R=r,
            T=t,
            G=g,
            P=p,
            check_frequency=self.check_frequency,
        )

    @property
    def reversed(self) -> Self:
        return self.__class__(
            R=self.P,
            G=self.G,
            T=self.T,
            P=self.R,
            check_frequency=self.check_frequency,
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, self.__class__):
            return False
        return self.hash == other.hash

    def view(self) -> Any:
        """Visualize ``R, T, G, P`` in ASE GUI."""
        lst = [
            getattr(self, k)
            for k in ("R", "T", "G", "P")
            if getattr(self, k) is not None
        ]
        return _ase_view([i.to_ase() for i in lst])


def _resolve_apply_inputs(
    r_graph: SysGraph,
    atoms: System | Atoms,
    matched_indxs: list[int] | np.ndarray | None,
    *,
    select_mode: Literal["min_rmsd", "random", "first"] = "min_rmsd",
    rng: np.random.Generator | int | None = None,
    p_graph: SysGraph | None = None,
    t_graph: SysGraph | None = None,
    g_graph: Gas | None = None,
) -> tuple[Atoms, np.ndarray, dict[str, Any]]:
    if matched_indxs is None:
        if not isinstance(atoms, System):
            raise TypeError(
                "The `atoms` should be a System when `matched_indxs` is None."
            )
        matched_indxs = (
            atoms.get_match_mode(r_graph)  # type: ignore[assignment]
            if r_graph.check_induced_graph()
            else graph_isomorphism_match(atoms, r_graph)
        )
        if matched_indxs is None:
            raise ValueError("no graph match")

    work_atoms = (
        atoms
        if isinstance(atoms, Atoms)
        else atoms.to_ase(
            exclude_energetics=True,
            exclude_bond_attributes=True,
        )
    )
    info = work_atoms.info.copy()
    info.pop("is_outer", None)

    rows, was_1d = normalize_match_rows(
        matched_indxs, n_r=len(r_graph), n_sys=len(work_atoms)
    )
    if len(rows) == 0:
        raise ValueError("no graph match")
    chosen = (
        rows[0]
        if was_1d or len(rows) == 1
        else _select_match_row(
            r_graph,
            work_atoms,
            rows,
            select_mode=select_mode,
            rng=rng,
            p_graph=p_graph,
            t_graph=t_graph,
            g_graph=g_graph,
        )
    )
    return work_atoms, chosen, info


class EventBase(RTGP, MoveABC):
    """Base class for all KMC events (reaction, adsorption, desorption)."""

    @model_validator(mode="after")
    def __check_something(self) -> Self:
        if not (
            self.is_reaction_LH
            or self.is_reaction_ER
            or self.is_adsorption
            or self.is_desorption
        ):
            raise ValueError(
                "The event must be a Langmuir-Hinshelwood reaction, "
                "Eley-Rideal reaction, adsorption, or desorption."
            )
        return self

    def _align_to_atoms(
        self,
        atoms: Atoms,
        matched_indxs: list[int] | np.ndarray,
    ) -> tuple[np.ndarray, Any, np.ndarray, np.ndarray, float]:
        """Compute Kabsch alignment mapping ``self.R`` onto ``atoms``."""
        sys_idx, rot, _, centroid_r, centroid_sys, rmsd = (
            _align_pattern_to_atoms(self.R, atoms, matched_indxs)
        )
        return sys_idx, rot, centroid_r, centroid_sys, rmsd

    def apply_once(
        self,
        atoms: Atoms,
        matched_indxs: list[int] | np.ndarray,
        info: dict[str, Any] | None = None,
    ) -> tuple[Atoms, float]:
        """Apply the event once to ``atoms``."""
        return apply_reaction_once(
            self.R, self.P, atoms, matched_indxs, info=info
        )

    @override
    def apply(
        self,
        atoms: System | Atoms,
        *args: Any,
        matched_indxs: list[int] | np.ndarray | None = None,
        select_mode: Literal["min_rmsd", "random", "first"] = "min_rmsd",
        rng: np.random.Generator | int | None = None,
        **kwargs: Any,
    ) -> tuple[Atoms, float]:
        del args, kwargs
        work_atoms, chosen, info = _resolve_apply_inputs(
            self.R,
            atoms,
            matched_indxs,
            select_mode=select_mode,
            rng=rng,
            p_graph=self.P,
            t_graph=self.T,
            g_graph=self.G,
        )
        return self.apply_once(
            matched_indxs=chosen,
            atoms=work_atoms,
            info=info,
        )

    def get_electronic_Ea(self) -> float:
        """Return the raw PES activation energy ``E(T) - E(R)`` in eV."""
        if self.T is None:
            raise ValueError("The transition state must be not None.")
        if self.T.energy is None or self.R.energy is None:
            raise ValueError("Electronic energies must be populated on R & T.")
        return float(self.T.energy) - float(self.R.energy)

    def get_electronic_dE(self) -> float:
        """Return the raw PES reaction energy ``E(P) - E(R)`` in eV."""
        if self.P.energy is None or self.R.energy is None:
            raise ValueError("Electronic energies must be populated on R & P.")
        return float(self.P.energy) - float(self.R.energy)

    def get_vineyard_prefactor(
        self,
        fqmin: PositiveFloat = 30.0,
        *,
        low_freq_treatment: Literal["clamp", "drop"] = "clamp",
    ) -> float:
        """Compute the classical Vineyard hTST prefactor in ``1/s``.

        With ``low_freq_treatment='clamp'`` (Truhlar default), genuine low real
        modes (``> 1.0 cm^-1``) below ``fqmin`` are clamped to ``fqmin`` rather
        than dropped so reactant and transition-state modes stay paired in
        exact ``(k, k-1)`` correspondence across the ``fqmin`` boundary.
        """
        from ase.units import _c

        if self.T is None:
            raise ValueError("The transition state must be not None.")
        if self.R.frequencies is None or self.T.frequencies is None:
            raise ValueError(
                "Vineyard prefactor requires frequencies on both R and T."
            )
        r_freq = np.asarray(self.R.frequencies, dtype=float)
        t_freq = np.asarray(self.T.frequencies, dtype=float)
        floor = float(fqmin)
        if low_freq_treatment == "drop":
            r_pos = np.sort(r_freq[r_freq >= floor])
            t_pos = np.sort(t_freq[t_freq >= floor])
        else:
            # Exclude rigid-body/fixed zero modes (<= 1.0 cm^-1) and TS imag
            # modes (< 0), then Truhlar-clamp genuine soft modes to ``fqmin``.
            zero_cut = min(1.0, 0.5 * floor)
            r_real = r_freq[r_freq > zero_cut]
            t_real = t_freq[t_freq > zero_cut]
            r_pos = np.sort(np.maximum(r_real, floor))
            t_pos = np.sort(np.maximum(t_real, floor))
        if r_pos.size == 0:
            raise ValueError(
                "Reactant has no positive modes above fqmin for Vineyard hTST."
            )
        k = min(int(r_pos.size), int(t_pos.size) + 1)
        r_sel = r_pos[-k:]
        t_sel = t_pos[-(k - 1) :] if k > 1 else np.array([], dtype=float)
        c_cm_s = float(_c) * 100.0
        log_nu = (
            float(np.log(c_cm_s))
            + float(np.sum(np.log(r_sel)))
            - (float(np.sum(np.log(t_sel))) if t_sel.size > 0 else 0.0)
        )
        return float(np.exp(log_nu))

    def get_tunneling_kappa(
        self,
        temperature: PositiveFloat = 300.0,
        *,
        tunneling_mode: str = "none",
    ) -> float:
        """Return symmetric tunneling transmission factor ``kappa(T)``."""
        mode = str(tunneling_mode).lower()
        if mode == "none" or self.T is None or self.T.frequencies is None:
            return 1.0
        freqs = np.asarray(self.T.frequencies, dtype=float)
        neg = freqs[freqs < 0.0]
        if neg.size == 0:
            return 1.0
        nu_imag = float(abs(np.min(neg)))
        ea_f: float | None = None
        ea_r: float | None = None
        if (
            self.T.energy is not None
            and self.R.energy is not None
            and self.P.energy is not None
        ):
            e_t = float(self.T.energy)
            ea_f = e_t - float(self.R.energy)
            ea_r = e_t - float(self.P.energy)
            if self.G is not None and self.G.energy is not None:
                e_g = float(self.G.energy)
                if len(self.P) > len(self.R):
                    ea_f -= e_g
                elif len(self.R) > len(self.P):
                    ea_r -= e_g
        return compute_tunneling_kappa(
            nu_imag,
            float(temperature),
            mode=mode,
            ea_fwd_ev=ea_f,
            ea_rev_ev=ea_r,
        )

    def _lazy_vib_missing(self) -> bool:
        """Return True if any endpoint/TS/polyatomic-gas lacks frequencies."""
        if self.R.frequencies is None or self.P.frequencies is None:
            return True
        if self.T is not None and self.T.frequencies is None:
            return True
        return (
            self.G is not None
            and self.G.natoms > 1
            and self.G.frequencies is None
        )

    def get_Ea(
        self,
        temperature: PositiveFloat = 300.0,
        *args: Any,
        fqmin: PositiveFloat = 30.0,
        prefactor_mode: str = "harmonic_tst",
        **kwargs: Any,
    ) -> float:
        """Return the activation energy (in eV) of the event."""
        del args, kwargs
        if self.T is None:
            raise ValueError("The transition state must be not None.")
        pmode = str(prefactor_mode).lower()
        if pmode in ("fixed", "vineyard") or (
            pmode == "lazy_harmonic" and self._lazy_vib_missing()
        ):
            return self.get_electronic_Ea()
        e_t = free_energy_clamped(self.T, fqmin=fqmin, temp=temperature)
        e_r = free_energy_clamped(self.R, fqmin=fqmin, temp=temperature)
        return e_t - e_r

    def get_dE(
        self,
        temperature: PositiveFloat = 300.0,
        *args: Any,
        fqmin: PositiveFloat = 30.0,
        prefactor_mode: str = "harmonic_tst",
        **kwargs: Any,
    ) -> float:
        """Return the reaction free-energy / PES change (in eV)."""
        del args, kwargs
        pmode = str(prefactor_mode).lower()
        if pmode in ("fixed", "vineyard") or (
            pmode == "lazy_harmonic" and self._lazy_vib_missing()
        ):
            return self.get_electronic_dE()
        e_p = free_energy_clamped(self.P, fqmin=fqmin, temp=temperature)
        e_r = free_energy_clamped(self.R, fqmin=fqmin, temp=temperature)
        return e_p - e_r

    def get_rate(
        self,
        temperature: PositiveFloat = 300.0,
        *args: Any,
        fqmin: PositiveFloat = 30.0,
        prefactor_mode: str = "harmonic_tst",
        default_prefactor: PositiveFloat = 1e13,
        tunneling_mode: str = "none",
        **kwargs: Any,
    ) -> float:
        """Return the forward rate constant (in 1/s) by TST or Vineyard hTST."""
        pmode = str(prefactor_mode).lower()
        ea = self.get_Ea(
            temperature,
            *args,
            fqmin=fqmin,
            prefactor_mode=pmode,
            **kwargs,
        )
        if abs(ea) > 80:
            raise ValueError(
                f"The activation energy is too large. Ea={ea:.2f}eV"
            )
        z = float(np.clip(-ea / (kB * temperature), -np.inf, 80))
        if pmode == "fixed" or (
            pmode == "lazy_harmonic" and self._lazy_vib_missing()
        ):
            prefactor = float(default_prefactor)
        elif pmode == "vineyard":
            prefactor = self.get_vineyard_prefactor(fqmin=fqmin)
        else:
            prefactor = self._get_kBT_h(temperature)
        kappa = self.get_tunneling_kappa(
            temperature, tunneling_mode=tunneling_mode
        )
        return float(kappa * prefactor * float(np.exp(z)))

    @staticmethod
    def _get_kBT_h(temperature: PositiveFloat = 300.0) -> float:
        """Return ``kB * T / h`` in ``1/s``."""
        return kB * temperature / h

    @property
    def is_reaction(self) -> bool:
        """Whether the event has a transition state of matching atom count."""
        n = int(max(len(self.R), len(self.P)))
        return self.T is not None and len(self.T) == n

    @property
    def is_reaction_LH(self) -> bool:
        """Whether the event is a Langmuir-Hinshelwood surface reaction."""
        return self.is_reaction and self.G is None

    @property
    def is_reaction_ER(self) -> bool:
        """Whether the event is an Eley-Rideal gas-surface reaction."""
        return (
            self.is_reaction
            and self.G is not None
            and (
                len(self.P) == len(self.R) + len(self.G)
                or len(self.R) == len(self.P) + len(self.G)
            )
        )

    @property
    def is_adsorption(self) -> bool:
        """Whether the event is a barrierless adsorption."""
        return (
            self.T is None
            and self.G is not None
            and len(self.P) == len(self.R) + len(self.G)
        )

    @property
    def is_desorption(self) -> bool:
        """Whether the event is a barrierless desorption."""
        return (
            self.T is None
            and self.G is not None
            and len(self.R) == len(self.P) + len(self.G)
        )


class EventInfo(BaseModel):
    """Tabulated kinetic & thermodynamic metadata for one stored event."""

    key_rxn: str
    key_r: str
    key_g: str | None
    key_t: str | None
    key_p: str
    Ea_forword: float
    rate_forword: float
    rate_reversed: float
    Ea_reversed: float
    for_cluster: str
    for_system: str
    dE: float

    def to_dict(self) -> dict[str, float | str | None]:
        return {k: getattr(self, k) for k in type(self).model_fields}

    @property
    def reversed(self) -> Self:
        return self.__class__(
            key_rxn=self.key_rxn,
            key_r=self.key_p,
            key_g=self.key_g,
            key_t=self.key_t,
            key_p=self.key_r,
            Ea_forword=self.Ea_reversed,
            rate_forword=self.rate_reversed,
            rate_reversed=self.rate_forword,
            Ea_reversed=self.Ea_forword,
            for_cluster=self.for_cluster,
            for_system=self.for_system,
            dE=self.dE * -1.0,
        )

    @classmethod
    def from_event(
        cls,
        event: EventBase,
        for_cluster: str,
        for_system: str,
        *,
        temperature: float = 300,
        fqmin: float = 30.0,
        prefactor_mode: str = "harmonic_tst",
        default_prefactor: float = 1e13,
        tunneling_mode: str = "none",
        **kwargs: Any,
    ) -> Self:
        del kwargs
        reversed_event = event.reversed
        eff_fqmin = float(fqmin)
        rate_kw: dict[str, Any] = dict(
            fqmin=eff_fqmin,
            prefactor_mode=prefactor_mode,
            default_prefactor=default_prefactor,
            tunneling_mode=tunneling_mode,
        )
        return cls(
            key_rxn=event.hash,
            key_r=event.R.get_key_for_metadata(use_positions_uuid=True),
            key_g=(
                event.G.get_key_for_metadata(use_positions_uuid=False)
                if event.G is not None
                else None
            ),
            key_t=(
                event.T.get_key_for_metadata(use_positions_uuid=True)
                if event.T is not None
                else None
            ),
            key_p=event.P.get_key_for_metadata(use_positions_uuid=True),
            Ea_forword=event.get_Ea(
                temperature,
                fqmin=eff_fqmin,
                prefactor_mode=prefactor_mode,
            ),
            rate_forword=event.get_rate(temperature, **rate_kw),
            rate_reversed=reversed_event.get_rate(temperature, **rate_kw),
            Ea_reversed=reversed_event.get_Ea(
                temperature,
                fqmin=eff_fqmin,
                prefactor_mode=prefactor_mode,
            ),
            dE=event.get_dE(
                temperature,
                fqmin=eff_fqmin,
                prefactor_mode=prefactor_mode,
            ),
            for_cluster=for_cluster,
            for_system=for_system,
        )


@dc.dataclass(frozen=True)
class ApplyPayload:
    """Lightweight TS-free payload for applying an event to a system."""

    R: SysGraph
    P: SysGraph
    G: Gas | None = None

    @property
    def reversed(self) -> ApplyPayload:
        return ApplyPayload(R=self.P, P=self.R, G=self.G)

    def _align_to_atoms(
        self,
        atoms: Atoms,
        matched_indxs: list[int] | np.ndarray,
    ) -> tuple[np.ndarray, Any, np.ndarray, np.ndarray, float]:
        sys_idx, rot, _, centroid_r, centroid_sys, rmsd = (
            _align_pattern_to_atoms(self.R, atoms, matched_indxs)
        )
        return sys_idx, rot, centroid_r, centroid_sys, rmsd

    def apply_once(
        self,
        atoms: Atoms,
        matched_indxs: list[int] | np.ndarray,
        info: dict[str, Any] | None = None,
    ) -> tuple[Atoms, float]:
        if self.G is not None:
            if len(self.R) < len(self.P):
                return apply_adsorption_once(
                    self.R, self.P, atoms, matched_indxs, info=info
                )
            return apply_desorption_once(
                self.R, self.P, self.G, atoms, matched_indxs, info=info
            )
        return apply_reaction_once(
            self.R, self.P, atoms, matched_indxs, info=info
        )

    def apply(
        self,
        atoms: System | Atoms,
        matched_indxs: list[int] | np.ndarray | None = None,
        *,
        select_mode: Literal["min_rmsd", "random", "first"] = "min_rmsd",
        rng: np.random.Generator | int | None = None,
    ) -> tuple[Atoms, float]:
        work_atoms, chosen, info = _resolve_apply_inputs(
            self.R,
            atoms,
            matched_indxs,
            select_mode=select_mode,
            rng=rng,
            p_graph=self.P,
            g_graph=self.G,
        )
        return self.apply_once(
            matched_indxs=chosen,
            atoms=work_atoms,
            info=info,
        )
