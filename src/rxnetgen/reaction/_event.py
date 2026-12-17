from __future__ import annotations

from abc import ABC, abstractmethod
import dataclasses as dc
from functools import cached_property
from typing import TYPE_CHECKING, Any, Self, override

import numpy as np
from ase import Atoms
from ase.units import _e, _hplanck, kB
from ase.visualize import view as _ase_view
from pydantic import BaseModel, PositiveFloat, PositiveInt, model_validator

from graphatoms.base import OurFrozenModel
from graphatoms.geometry.rotation import kabsch
from graphatoms.system import Cluster, Gas, SysGraph, System
from graphatoms.utils.bytestool import hash_string

if TYPE_CHECKING:
    import igraph

h = _hplanck / _e  # Planck constant in eV
kB = kB  # Boltzmann constant in eV/K
DEFAULT_CHECK_FMAX = 0.1
DEFAULT_CHECK_FQMIN = 5.0


def compute_event_hash(
    r: SysGraph,
    p: SysGraph,
    t: SysGraph | None = None,
    g: Gas | None = None,
) -> str:
    """Compute the canonical hash of an event from its graph components.

    This depends only on the graph hashes of ``R``, ``P``, ``T``, and ``G``
    (independent of vibrational frequencies) and is symmetric under swapping
    ``R`` and ``P``.
    """
    t_h = t.hash if t is not None else ""
    g_h = g.hash if g is not None else ""
    v = ",".join([*sorted([r.hash, p.hash]), t_h, g_h])
    return hash_string(v)


def _moved_atoms_by_graph(
    r: SysGraph,
    p: SysGraph,
    t: SysGraph | None = None,
) -> set[int]:
    """Return atom indices whose bonding changes between R and P/T."""
    graph_node_moved: set[int] = set()
    g0: igraph.Graph = r.get_igraph()
    for g1 in [i.get_igraph() for i in [p, t] if i is not None]:
        for g2 in [g1.difference(g0), g0.difference(g1)]:
            for e in g2.es:
                for vid in e.tuple:
                    graph_node_moved.add(vid)
    return graph_node_moved


def moved_reactant_atoms(
    r: SysGraph,
    p: SysGraph,
    t: SysGraph | None = None,
    g: Gas | None = None,
    *,
    min_distance: float = 0.1,
) -> set[int]:
    """Return reactant atom indices involved in the event.

    Used to compute site multiplicity under full-graph isomorphism reuse so
    automorphisms that only permute spectator atoms do not inflate the rate,
    while distinct symmetry-equivalent reaction sites are counted accurately.
    """
    n_r = len(r)
    n_p = len(p)
    moved: set[int] = set()

    if g is not None and n_p > n_r:
        # Adsorption: R atoms bonded to newly adsorbed gas atoms in P, plus any
        # host bond changes between R and P[:n_r].
        g_p = p.get_igraph()
        for gas_vid in range(n_r, n_p):
            for nbr in g_p.neighbors(gas_vid):
                if nbr < n_r:
                    moved.add(int(nbr))
        g_r = r.get_igraph()
        r_edges = {tuple(sorted(e.tuple)) for e in g_r.es}
        p_host_edges = {
            tuple(sorted(e.tuple))
            for e in g_p.es
            if e.tuple[0] < n_r and e.tuple[1] < n_r
        }
        for u, v in r_edges ^ p_host_edges:
            moved.add(int(u))
            moved.add(int(v))
    elif g is not None and n_r > n_p:
        # Desorption: the desorbing gas atoms in R[n_p:] plus their R anchors.
        g_r = r.get_igraph()
        for gas_vid in range(n_p, n_r):
            moved.add(int(gas_vid))
            for nbr in g_r.neighbors(gas_vid):
                moved.add(int(nbr))
    else:
        moved = {v for v in _moved_atoms_by_graph(r=r, p=p, t=t) if v < n_r}

    if not moved:
        n_common = min(n_r, n_p)
        if n_common > 0:
            disp = np.linalg.norm(
                p.positions[:n_common] - r.positions[:n_common], axis=1
            )
            moved = {int(i) for i in np.flatnonzero(disp >= min_distance)}
    if not moved:
        moved = set(range(n_r))
    return moved


def count_distinct_graph_matches(
    match_mode: np.ndarray,
    moved_r_atoms: set[int] | list[int] | np.ndarray,
) -> int:
    """Count distinct symmetry-equivalent reaction sites in a full-graph match.

    Each row ``m`` of ``match_mode`` has ``m[sys_idx] = r_idx``.  Two
    automorphism mappings represent the same physical site if they map
    ``moved_r_atoms`` to the same subset of system atom indices.
    """
    arr = np.asarray(match_mode, dtype=int)
    if arr.ndim == 1:
        return 1 if arr.size > 0 else 0
    if arr.ndim != 2 or arr.shape[0] == 0:
        return 0
    moved_arr = np.asarray(
        sorted(set(int(i) for i in moved_r_atoms)), dtype=int
    )
    if moved_arr.size == 0:
        return 1
    seen: set[frozenset[int]] = set()
    for row in arr:
        sys_sites = frozenset(np.flatnonzero(np.isin(row, moved_arr)).tolist())
        seen.add(sys_sites)
    return max(1, len(seen))


def graph_isomorphism_match(
    system: SysGraph,
    pattern: SysGraph,
) -> np.ndarray | None:
    """Return exact VF2 full-graph isomorphisms from ``system`` to ``pattern``.

    Returns an ``(N_iso, N_atoms)`` int array where ``res[k, sys_idx]`` is the
    matched pattern index (matching ``BondGraph.get_match_mode`` with
    ``return_match_target=True``), or ``None`` when not isomorphic.
    """
    if len(system) != len(pattern):
        return None
    if system.nbonds != pattern.nbonds:
        return None
    if system.hash != pattern.hash:
        return None
    if not np.array_equal(np.sort(system.numbers), np.sort(pattern.numbers)):
        return None
    c_sys = system.node_colors.tolist()
    c_pat = pattern.node_colors.tolist()
    isos = system.get_igraph().get_isomorphisms_vf2(
        pattern.get_igraph(),
        color1=c_sys,
        color2=c_pat,
    )
    if not isos:
        return None
    return np.asarray(isos, dtype=int)


def _sub_rtgp_graphs(
    r: SysGraph,
    t: SysGraph | None,
    g: Gas | None,
    p: SysGraph,
    *,
    nmax: int,
    sub: np.ndarray,
    gas_moved: list[int],
    exclude_energetics: bool = False,
) -> tuple[list[SysGraph | None], np.ndarray]:
    drop_idxs = np.array([], dtype=sub.dtype)
    result: list[SysGraph | None] = []
    for i in [r, t, g, p]:
        if i is None or isinstance(i, Gas):
            result.append(i)
        elif isinstance(i, SysGraph):
            if len(i) == nmax:
                sub_i = np.append(sub, gas_moved)
            else:
                sub_i = np.setdiff1d(sub, gas_moved)
            item = Cluster.select2sysgraph(
                i,
                sub_idxs=sub_i,
                exclude_energetics=exclude_energetics,
            )  # type: ignore
            if not item.is_connected:
                biggest = item.connected_components_biggest
                arr = np.setdiff1d(np.arange(len(item)), biggest)
                # Map local disconnected indices back to original atom IDs
                # so indices beyond `len(sub)` (e.g. gas) cannot fail.
                drop_idxs = np.append(drop_idxs, sub_i[arr])
            result.append(item)
        else:
            raise TypeError(f"Unknown type: {type(i)}")
    return result, np.setdiff1d(np.unique(drop_idxs), gas_moved)


def simplify_rtgp_graphs(
    r: SysGraph,
    p: SysGraph,
    t: SysGraph | None = None,
    g: Gas | None = None,
    *,
    env_hop: int = 1,
    env_radius: float = 5.0,
    exclude_energetics: bool = False,
) -> tuple[SysGraph, SysGraph | None, Gas | None, SysGraph]:
    """Simplify ``(R, P, T, G)`` graphs without validating frequencies.

    Produces the exact same simplified subgraph tuple ``(r, t, g, p)`` as
    :meth:`RTGP.simplify`, enabling event deduplication before running
    expensive product vibrational analysis.
    """
    graph_node_moved = _moved_atoms_by_graph(r=r, p=p, t=t)
    moved: np.ndarray = np.asarray(list(graph_node_moved), dtype=int)
    nmax = max(len(r), len(p))
    nmin = min(len(r), len(p))
    gas_moved = list(range(nmin, nmax))
    moved = np.setdiff1d(moved, gas_moved)
    if len(moved) == 0:
        raise ValueError(
            "Cannot simplify the event: no non-gas atom changes its "
            "bonding between R and P."
        )

    sub1_r = r._get_neighbor_igraph(moved, hop=env_hop)
    sub1_p = p._get_neighbor_igraph(moved, hop=env_hop)
    sub1 = np.setdiff1d(np.append(sub1_r, sub1_p), gas_moved)
    if t is not None:
        sub1_t = t._get_neighbor_igraph(moved, hop=env_hop)
        sub1 = np.setdiff1d(np.append(sub1, sub1_t), gas_moved)

    pos = r.positions[moved, :].reshape(-1, len(moved), 3)
    radius = 1e-6 if env_radius < 1e-6 else env_radius
    v = r.positions[:, np.newaxis, :] - pos
    d = np.linalg.norm(v, axis=-1).min(-1)
    sub = np.argwhere(d < radius).flatten()
    sub = np.unique(np.append(sub1, sub))

    rtgp: list[SysGraph | None] = []
    for _ in range(10):
        rtgp, drop_idxs = _sub_rtgp_graphs(
            r=r,
            t=t,
            g=g,
            p=p,
            nmax=nmax,
            sub=sub,
            gas_moved=gas_moved,
            exclude_energetics=exclude_energetics,
        )
        if len(drop_idxs) == 0:
            break
        sub = np.setdiff1d(sub, drop_idxs)

    r_sub, t_sub, g_sub, p_sub = rtgp  # type: ignore
    assert isinstance(r_sub, SysGraph)
    assert isinstance(p_sub, SysGraph)
    assert g_sub is None or isinstance(g_sub, Gas)
    assert t_sub is None or isinstance(t_sub, SysGraph)
    return r_sub, t_sub, g_sub, p_sub


class MoveABC(ABC):
    """The base class for all moves."""

    @abstractmethod
    def apply(
        self,
        atoms: System,
        *args,
        **kwargs,
    ) -> Any:
        """Apply this move to the given atoms."""


class RTGP(OurFrozenModel):
    R: SysGraph
    T: SysGraph | None = None
    G: Gas | None = None
    P: SysGraph
    check_frequency: bool = True

    ########################################################################
    #                       Validation for the event.
    ########################################################################

    @model_validator(mode="after")
    def __check_something(self) -> Self:
        self.__check_basic()
        self.__chech_gas()
        self.__check_ts()
        return self

    def __check_basic(self) -> None:
        only_force = not bool(self.check_frequency)
        assert isinstance(self.R, self.P.__class__), (
            "The `R` and `P` should be of the same class."
        )
        assert self.R.check_minima(
            fmax=DEFAULT_CHECK_FMAX,
            fqmin=DEFAULT_CHECK_FQMIN,
            only_force=only_force,
        ), (
            "The reactant should be a minima. "
            + f"Fmax={self.R.fmax:.3f}|Threshold={DEFAULT_CHECK_FMAX}, "
            + (
                f"Fqmin={
                    ', '.join(
                        [
                            f'{i:.3f}'  # cm^-1
                            for i in self.R.frequencies[:3]
                        ]
                    )
                }|Threshold={DEFAULT_CHECK_FQMIN}"
                if self.R.frequencies is not None
                else ""
            )
        )
        assert self.P.check_minima(
            fmax=0.1,
            fqmin=5.0,
            only_force=only_force,
        ), (
            "The product should be a minima. "
            + f"Fmax={self.P.fmax:.3f}|Threshold={DEFAULT_CHECK_FMAX}, "
            + (
                f"Fqmin={
                    ','.join(
                        [
                            f'{i:.3f}'  # cm^-1
                            for i in self.P.frequencies[:3]
                        ]
                    )
                }|Threshold={DEFAULT_CHECK_FQMIN}"
                if self.P.frequencies is not None
                else ""
            )
        )
        assert self.R.is_connected, "The `R` should be a connected graph."
        assert self.P.is_connected, "The `P` should be a connected graph."
        assert self.R.is_periodic == self.P.is_periodic, (
            "The `R` and `P` should be of the same periodicity."
        )
        assert self.R.is_orthorhombic == self.P.is_orthorhombic, (
            "The `R` and `P` should be of the same orthorhombicity."
        )
        assert np.allclose(self.R.ase_cell, self.P.ase_cell), (
            "The `R` and `P` should have the same cell."
        )

        if self.R.hash == self.P.hash:
            key_r = self.R.get_key_for_metadata(use_positions_uuid=True)
            key_p = self.P.get_key_for_metadata(use_positions_uuid=True)
            assert key_r != key_p, (
                "The `R` and `P` should have different uuid. (Note: this "
                + f"reaction's R & P have the same hash={self.R.hash}.)"
            )

        assert any(i is not None for i in [self.T, self.G]), (
            "At least one of `T` and `G` should be not None."
        )

    def __chech_gas(self) -> None:
        if self.G is not None:
            only_force = not bool(self.check_frequency)
            assert self.G.check_minima(
                fmax=0.1,
                fqmin=5.0,
                only_force=only_force,
            ), (
                "The gas should be a minima."
                + f"Fmax={self.G.fmax:.3f}|Threshold={DEFAULT_CHECK_FMAX}, "
                + (
                    f"Fqmin={
                        ','.join(
                            [
                                f'{i:.3f}'  #
                                for i in self.G.frequencies[:3]
                            ]
                        )
                    }|Threshold={DEFAULT_CHECK_FQMIN}"
                    if self.G.frequencies is not None
                    else ""
                )
            )
            n = abs(len(self.P) - len(self.R))
            assert len(self.G) == int(n), (
                "The number of gas atoms should match the difference in "
                "the number of atoms between the product and reactant."
            )

            small, big = sorted([self.R, self.P], key=lambda x: len(x))
            z: np.ndarray = np.append(small.numbers, self.G.numbers)
            assert np.array_equal(z, big.numbers), (
                "The combined numbers of the small `R/P` and "
                "gas should match the numbers of the big `R/P`."
            )

    def __check_ts(self) -> None:
        if self.T is not None:
            if bool(self.check_frequency) or self.T.frequencies is not None:
                ts_ok = self.T.check_ts(fmax=0.1, fqmin=5.0)
            else:
                ts_ok = (
                    self.T.natoms > 1
                    and self.T.energy is not None
                    and self.T.fmax is not None
                    and float(self.T.fmax) <= DEFAULT_CHECK_FMAX
                )
            assert ts_ok, (
                "The `T` should be a transition state. "
                + f"Fmax={self.T.fmax:.3f}|Threshold={DEFAULT_CHECK_FMAX}, "
                + (
                    f"Fqmin={
                        ','.join(
                            [
                                f'{i:.3f}'  #
                                for i in self.T.frequencies[:3]
                            ]
                        )
                    }|Threshold={DEFAULT_CHECK_FQMIN}"
                    if self.T.frequencies is not None
                    else ""
                )
            )
            assert isinstance(self.T, self.R.__class__), (
                "The `R` and `T` should be of the same class."
            )
            assert len(self.T) == max(len(self.R), len(self.P)), (
                "The number of atoms in the transition state "
                "should be equal to the maximum number of "
                "atoms in the reactant and product."
            )

    ########################################################################
    #                   the magic methods for the event.
    ########################################################################

    @override  # for __str__ method of the base class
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
            ts = self.T.symbols.get_chemical_formula("metal")
            ts = f"{ts}:{self.T.hash}"
        return f"{before} --> {ts} --> {after}"

    @cached_property
    @override  # for __hash__ method of the base class
    def hash(self) -> str:
        return compute_event_hash(r=self.R, p=self.P, t=self.T, g=self.G)

    def analysis_moved_atoms_by_geometry(
        self,
        min_distance: PositiveFloat = 0.05,
    ) -> set[int]:
        """Analysis the moved atoms by geometry distance."""
        n = min(len(i) for i in [self.R, self.P, self.T] if i is not None)
        r_geom, p_geom = self.R.positions[:n, :], self.P.positions[:n, :]
        rp_var = np.linalg.norm(r_geom - p_geom, axis=1) < min_distance  # A
        if self.T is not None:
            t_geom = self.T.positions[:n, :]
            rt_var = np.linalg.norm(r_geom - t_geom, axis=1) < min_distance
            tp_var = np.linalg.norm(t_geom - p_geom, axis=1) < min_distance
            rp_var = rp_var & rt_var & tp_var  # unmoved across R, T and P
        return set(i for i in range(n) if not rp_var[i])

    def analysis_moved_atoms_by_graph(self) -> set[int]:
        """Analysis the moved atoms by graph theory."""
        return _moved_atoms_by_graph(r=self.R, p=self.P, t=self.T)

    def simplify(
        self,
        *args,
        env_hop: PositiveInt = 1,
        env_radius: PositiveFloat = 5.0,
        **kwargs,
    ) -> Self:
        """Simplify the event by removing the atoms that are not involved.

        Note: the union set of the moved atoms by the geometry distance
            and the graph theory distance is used to simplify the event.
        """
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

    def __eq__(self, other) -> bool:
        if not isinstance(other, self.__class__):
            return False
        else:
            return self.hash == other.hash

    def view(self) -> None:
        """View the event."""
        names, lst = [], []
        for k in ("R", "T", "G", "P"):
            v: SysGraph | None = getattr(self, k)
            if v is not None:
                names.append(k)
                lst.append(v)
        return _ase_view([i.to_ase() for i in lst])


class EventBase(RTGP, MoveABC):
    """The base class for all KMC events in the reaction process.

    An event is a change of the system, which can be a reaction, a diffusion,
    or a desorption, etc. It is defined by the change of the system, which
    can be represented by the change of the graph.
    """

    @model_validator(mode="after")
    def __check_something(self) -> Self:
        assert any(
            [
                self.is_reaction_LH,
                self.is_reaction_ER,
                self.is_adsorption,
                self.is_desorption,
            ]
        ), (
            "The event should be either a reaction based on "
            "Langmuir-Hinsher model, a reaction based on "
            "Eley-Rideal model, an adsorption or a desorption."
        )
        return self

    def _align_to_atoms(
        self,
        atoms: Atoms,
        matched_indxs: list[int] | np.ndarray,
    ) -> tuple[np.ndarray, Any, np.ndarray, np.ndarray, float]:
        """Compute Kabsch alignment mapping `self.R` onto matched `atoms`.

        Returns ``(_i, rot, centroid_r, centroid_sys, rmsd)`` where any point
        ``X`` in the event frame transforms to the system frame as
        ``rot.inv().apply(X - centroid_r) + centroid_sys``.
        """
        matched = np.asarray(matched_indxs, dtype=int).flatten()
        assert len(matched) == len(atoms)
        assert isinstance(atoms, Atoms)

        # matched[j] is the R index of system atom j (-1 = unmatched).
        # Find the system atom of each R index in one pass instead of an
        # O(n) search per R atom; each R index must appear exactly once.
        n_r = len(self.R)
        sel = (matched >= 0) & (matched < n_r)
        if np.count_nonzero(sel) != n_r or len(np.unique(matched[sel])) != n_r:
            raise ValueError(
                "Each reactant atom must be matched to exactly one atom."
            )
        _i = np.empty(n_r, dtype=int)
        _i[matched[sel]] = np.flatnonzero(sel)
        pos_r = self.R.positions
        pos_sys = atoms.positions[_i, :]
        rot, _, rmsd = kabsch(A=pos_r, B=pos_sys)
        centroid_r = np.mean(pos_r, axis=0)
        centroid_sys = np.mean(pos_sys, axis=0)
        return _i, rot, centroid_r, centroid_sys, float(rmsd)

    def apply_once(
        self,
        atoms: Atoms,
        matched_indxs: list[int] | np.ndarray,
        info: dict[str, Any] | None = None,
    ) -> tuple[Atoms, float]:
        """Apply the event once to the system."""
        if info is None:
            info = {}
        _i, rot, _, _, rmsd = self._align_to_atoms(atoms, matched_indxs)
        atoms.info = {}
        rot_inv = rot.inv()

        # Apply relative displacements in the system's frame without rotating
        # the original atoms.
        n = min(len(self.R), len(self.P), len(_i))
        pos_diff = rot_inv.apply(self.P.positions[:n] - self.R.positions[:n])
        geom = atoms.positions.copy()
        geom[_i[:n], :] += pos_diff

        return Atoms(
            numbers=atoms.numbers,
            positions=geom,
            cell=atoms.cell,
            pbc=atoms.pbc,
            info=info.copy(),
        ), rmsd

    @override
    def apply(
        self,
        atoms: System | Atoms,
        *args,
        matched_indxs: list[int] | np.ndarray | None = None,
        **kwargs,
    ) -> tuple[Atoms, float]:
        if matched_indxs is None:
            assert isinstance(atoms, System), (
                "The `atoms` should be a System "
                + "when `matched_indxs` is None."
            )
            if self.R.check_induced_graph():
                matched_indxs = atoms.get_match_mode(self.R)  # type: ignore
            else:
                matched_indxs = graph_isomorphism_match(atoms, self.R)
                if matched_indxs is None:
                    raise ValueError("no graph match")
        matched_indxs = np.asarray(matched_indxs, dtype=int)

        if not isinstance(atoms, Atoms):
            atoms = atoms.to_ase(
                exclude_energetics=True,
                exclude_bond_attibutes=True,
            )
        assert isinstance(atoms, Atoms)
        info: dict = atoms.info.copy()
        info.pop("is_outer", None)

        if matched_indxs.ndim == 1:
            return self.apply_once(
                matched_indxs=matched_indxs,
                atoms=atoms,
                info=info,
            )

        elif matched_indxs.ndim == 2:
            res_lst, rmsd_lst = [], []
            for i in range(len(matched_indxs)):
                res, rmsd = self.apply_once(
                    matched_indxs=matched_indxs[i, :],
                    atoms=atoms,
                    info=info,
                )
                res_lst.append(res)
                rmsd_lst.append(rmsd)
            i = int(np.argmin(rmsd_lst))
            return res_lst[i], rmsd_lst[i]
        else:
            raise ValueError(
                "The `matched_indxs` should be either a 1D or 2D array."
            )

    def get_electronic_Ea(self) -> float:
        """Return the raw PES activation energy ``E(T) - E(R)`` in eV."""
        assert self.T is not None, "The transition state must be not None."
        assert self.T.energy is not None and self.R.energy is not None, (
            "Electronic energies must be populated on R and T."
        )
        return float(self.T.energy) - float(self.R.energy)

    def get_electronic_dE(self) -> float:
        """Return the raw PES reaction energy ``E(P) - E(R)`` in eV."""
        assert self.P.energy is not None and self.R.energy is not None, (
            "Electronic energies must be populated on R and P."
        )
        return float(self.P.energy) - float(self.R.energy)

    def get_vineyard_prefactor(self, fqmin: PositiveFloat = 30.0) -> float:
        """Compute the classical Vineyard hTST prefactor in ``1/s``."""
        from ase.units import _c

        assert self.T is not None, "The transition state must be not None."
        assert (
            self.R.frequencies is not None and self.T.frequencies is not None
        ), "Vineyard prefactor requires frequencies on both R and T."
        r_pos = np.sort(
            np.asarray(self.R.frequencies, dtype=float)[
                np.asarray(self.R.frequencies, dtype=float) >= float(fqmin)
            ]
        )
        t_pos = np.sort(
            np.asarray(self.T.frequencies, dtype=float)[
                np.asarray(self.T.frequencies, dtype=float) >= float(fqmin)
            ]
        )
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

    def get_Ea(
        self,
        temperature: PositiveFloat = 300.0,
        *args,
        fqmin: PositiveFloat = 30.0,
        prefactor_mode: str = "harmonic_tst",
        **kwargs,
    ) -> float:
        """Get the activation energy (in eV) of the event."""
        assert self.T is not None, "The transition state must be not None."
        pmode = str(prefactor_mode).lower()
        if pmode in ("fixed", "vineyard") or (
            pmode == "lazy_harmonic"
            and (self.T.frequencies is None or self.R.frequencies is None)
        ):
            return self.get_electronic_Ea()
        e_T = self.T.get_free_energy(fqmin=fqmin, temp=temperature)
        e_R = self.R.get_free_energy(fqmin=fqmin, temp=temperature)
        return e_T - e_R

    def get_dE(
        self,
        temperature: PositiveFloat = 300.0,
        *args,
        fqmin: PositiveFloat = 30.0,
        prefactor_mode: str = "harmonic_tst",
        **kwargs,
    ) -> float:
        """Get the change in energy (in eV) of the event."""
        pmode = str(prefactor_mode).lower()
        if pmode in ("fixed", "vineyard") or (
            pmode == "lazy_harmonic"
            and (self.P.frequencies is None or self.R.frequencies is None)
        ):
            return self.get_electronic_dE()
        e_P = self.P.get_free_energy(fqmin=fqmin, temp=temperature)
        e_R = self.R.get_free_energy(fqmin=fqmin, temp=temperature)
        return e_P - e_R

    def get_rate(
        self,
        temperature: PositiveFloat = 300.0,
        *args,
        fqmin: PositiveFloat = 30.0,
        prefactor_mode: str = "harmonic_tst",
        default_prefactor: PositiveFloat = 1e13,
        **kwargs,
    ) -> float:
        """Get the rate (in 1/s) of the reaction by TST or Vineyard hTST."""
        pmode = str(prefactor_mode).lower()
        Ea = self.get_Ea(
            temperature,
            *args,
            fqmin=fqmin,
            prefactor_mode=pmode,
            **kwargs,
        )
        if abs(Ea) > 80:
            msg = f"The activation energy is too large. Ea={Ea:.2f}eV"
            raise ValueError(msg)
        z: float = -Ea / (kB * temperature)
        z = float(np.clip(z, -np.inf, 80))  # avoid overflow
        missing_freq = self.R.frequencies is None or (
            self.T.frequencies is None
            if self.T is not None
            else self.P.frequencies is None
        )
        if pmode == "fixed" or (pmode == "lazy_harmonic" and missing_freq):
            prefactor = float(default_prefactor)
        elif pmode == "vineyard":
            prefactor = self.get_vineyard_prefactor(fqmin=fqmin)
        else:
            prefactor = self._get_kBT_h(temperature)
        return prefactor * float(np.exp(z))

    @staticmethod
    def _get_kBT_h(temperature: PositiveFloat = 300.0) -> float:
        """Get the `kB*T/h`."""
        return kB * temperature / h

    ########################################################################
    #           Properties for checking the type of the event.
    ########################################################################
    @property
    def is_reaction(self) -> bool:
        """Whether the event is a reaction."""
        n = int(max(len(self.R), len(self.P)))
        return self.T is not None and len(self.T) == n

    @property
    def is_reaction_LH(self) -> bool:
        """Whether the event is a reaction based on Langmuir-Hinsher model."""
        return self.is_reaction and self.G is None

    @property
    def is_reaction_ER(self) -> bool:
        """Whether the event is a reaction based on Eley-Rideal model."""
        return (
            self.is_reaction
            and self.G is not None
            and (
                len(self.P) == len(self.R) + len(self.G)  #
                or len(self.R) == len(self.P) + len(self.G)
            )
        )

    @property
    def is_adsorption(self) -> bool:
        """Whether the event is an adsorption."""
        return (
            self.T is None
            and self.G is not None
            and len(self.P) == len(self.R) + len(self.G)
        )

    @property
    def is_desorption(self) -> bool:
        """Whether the event is a desorption."""
        return (
            self.T is None
            and self.G is not None
            and len(self.R) == len(self.P) + len(self.G)
        )


class EventInfo(BaseModel):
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
        return {k: getattr(self, k) for k in self.__pydantic_fields__}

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
        prefactor_mode: str = "harmonic_tst",
        default_prefactor: float = 1e13,
        **kwargs,
    ) -> Self:
        reversed_event = event.reversed
        rate_kw = dict(
            prefactor_mode=prefactor_mode,
            default_prefactor=default_prefactor,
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
            Ea_forword=event.get_Ea(temperature, prefactor_mode=prefactor_mode),
            rate_forword=event.get_rate(temperature, **rate_kw),
            rate_reversed=reversed_event.get_rate(temperature, **rate_kw),
            Ea_reversed=reversed_event.get_Ea(
                temperature, prefactor_mode=prefactor_mode
            ),
            dE=event.get_dE(temperature, prefactor_mode=prefactor_mode),
            for_cluster=for_cluster,
            for_system=for_system,
        )


@dc.dataclass(frozen=True)
class ApplyPayload:
    """Lightweight TS-free payload for applying an event to a system.

    Avoids loading transition-state graphs from disk (or sending them over Ray)
    during ``apply()``, which only depends on ``R``, ``P``, and optional ``G``.
    """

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
        matched = np.asarray(matched_indxs, dtype=int).flatten()
        assert len(matched) == len(atoms)
        assert isinstance(atoms, Atoms)
        n_r = len(self.R)
        sel = (matched >= 0) & (matched < n_r)
        if np.count_nonzero(sel) != n_r or len(np.unique(matched[sel])) != n_r:
            raise ValueError(
                "Each reactant atom must be matched to exactly one atom."
            )
        _i = np.empty(n_r, dtype=int)
        _i[matched[sel]] = np.flatnonzero(sel)
        pos_r = self.R.positions
        pos_sys = atoms.positions[_i, :]
        rot, _, rmsd = kabsch(A=pos_r, B=pos_sys)
        centroid_r = np.mean(pos_r, axis=0)
        centroid_sys = np.mean(pos_sys, axis=0)
        return _i, rot, centroid_r, centroid_sys, float(rmsd)

    def apply_once(
        self,
        atoms: Atoms,
        matched_indxs: list[int] | np.ndarray,
        info: dict[str, Any] | None = None,
    ) -> tuple[Atoms, float]:
        if self.G is not None:
            from rxnetgen.reaction.xxsorption import Adsorption, Desorption

            ev: EventBase
            if len(self.R) < len(self.P):
                ev = Adsorption(R=self.R, P=self.P, G=self.G)
            else:
                ev = Desorption(R=self.R, P=self.P, G=self.G)
            return ev.apply_once(
                atoms=atoms, matched_indxs=matched_indxs, info=info
            )
        if info is None:
            info = {}
        _i, rot, _, _, rmsd = self._align_to_atoms(atoms, matched_indxs)
        atoms.info = {}
        rot_inv = rot.inv()
        n = min(len(self.R), len(self.P), len(_i))
        pos_diff = rot_inv.apply(self.P.positions[:n] - self.R.positions[:n])
        geom = atoms.positions.copy()
        geom[_i[:n], :] += pos_diff
        return Atoms(
            numbers=atoms.numbers,
            positions=geom,
            cell=atoms.cell,
            pbc=atoms.pbc,
            info=info.copy(),
        ), rmsd

    def apply(
        self,
        atoms: System | Atoms,
        matched_indxs: list[int] | np.ndarray | None = None,
    ) -> tuple[Atoms, float]:
        if matched_indxs is None:
            assert isinstance(atoms, System), (
                "The `atoms` should be a System when `matched_indxs` is None."
            )
            if self.R.check_induced_graph():
                matched_indxs = atoms.get_match_mode(self.R)  # type: ignore
            else:
                matched_indxs = graph_isomorphism_match(atoms, self.R)
                if matched_indxs is None:
                    raise ValueError("no graph match")
        matched_indxs = np.asarray(matched_indxs, dtype=int)

        if not isinstance(atoms, Atoms):
            atoms = atoms.to_ase(
                exclude_energetics=True,
                exclude_bond_attibutes=True,
            )
        assert isinstance(atoms, Atoms)
        info: dict = atoms.info.copy()
        info.pop("is_outer", None)

        if matched_indxs.ndim == 1:
            return self.apply_once(
                matched_indxs=matched_indxs,
                atoms=atoms,
                info=info,
            )
        if matched_indxs.ndim == 2:
            res_lst, rmsd_lst = [], []
            for i in range(len(matched_indxs)):
                res, rmsd = self.apply_once(
                    matched_indxs=matched_indxs[i, :],
                    atoms=atoms,
                    info=info,
                )
                res_lst.append(res)
                rmsd_lst.append(rmsd)
            best = int(np.argmin(rmsd_lst))
            return res_lst[best], rmsd_lst[best]
        raise ValueError(
            "The `matched_indxs` should be either a 1D or 2D array."
        )


if __name__ == "__main__":
    from scipy import constants

    print("Boltzmann Constant:", constants.Boltzmann)
    print("Planck Constant:", constants.Planck)
    print("eV Unit:", constants.eV)
    print("---")

    temperature = 300.0  # K
    print("kBT: (in eV)", kB * temperature)
    print("Planck Constant: (in eV)", h)
    print(constants.Boltzmann * temperature / constants.Planck)
    print(kB * temperature / h)
