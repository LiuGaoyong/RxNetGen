"""Incremental 10^4-atom KMC state engine (local graph update & match closure).

Maintains the exact compact ``int32 (M, n_r)`` pattern-match table across KMC
steps in ``O(local)`` time using:

1. ``System.update_local_geometry``, ``System.add_adsorbate`` and
   ``System.remove_atoms(..., local_update=True)`` from ``graphatoms 4.1.0``
   to advance ``System`` without O(N) ``System.from_ase`` rebuilds;
2. ``O(N)`` ``old_to_new`` compaction remapping when desorption deletes atoms
   from the interior of ``System``;
3. Exact ``(Z, CN)`` coordination + bond + displacement closure invalidation
   paired with ``System.get_match_mode(..., must_intersect=core_changed_new)``,
   guaranteeing 100% set-equivalence with global matching.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import dataclasses as dc
from typing import Any

import numpy as np
from ase import Atoms
from graphatoms.system import SysGraph, System

from rxnetgen.config import Config
from rxnetgen.reaction import ApplyPayload, EventBase

from ._helper import (
    _match_pattern,
    _reuse_mode_from_config,
    pattern_can_match_system,
    system_match_signature,
)

__all__ = [
    "IncrementalKMCState",
    "IncrementalTransition",
    "advance_system_incrementally",
    "compute_core_changed_closure",
    "fast_state_key",
]

_FAST_KEY_NATOMS_THRESHOLD = 2000


def fast_state_key(
    system: System,
    *,
    threshold: int = _FAST_KEY_NATOMS_THRESHOLD,
) -> str:
    """Return a graph-invariant state key without O(N^2) BLISS stalls."""
    return system.get_key_for_metadata(
        False, method="auto", wl_threshold=int(threshold)
    )


def _encode_edges_int64(pair: np.ndarray | None) -> np.ndarray:
    """Pack undirected ``(u < v)`` int32 bond rows into sorted int64 keys."""
    if pair is None or pair.size == 0:
        return np.empty(0, dtype=np.int64)
    p = np.asarray(pair, dtype=np.int64).reshape(-1, 2)
    u = np.minimum(p[:, 0], p[:, 1])
    v = np.maximum(p[:, 0], p[:, 1])
    keys = (u << 32) | v
    return np.sort(keys)


def _build_old_to_new(n_old: int, removed_old: np.ndarray) -> np.ndarray:
    """Build ``int32 (n_old,)`` compaction map (``-1`` at ``removed_old``)."""
    rem = np.unique(np.asarray(removed_old, dtype=np.intp).ravel())
    if rem.size == 0:
        return np.arange(n_old, dtype=np.int32)
    rem_mask = np.zeros(n_old, dtype=bool)
    rem_mask[rem] = True
    keep = np.flatnonzero(~rem_mask)
    old_to_new = np.full(n_old, -1, dtype=np.int32)
    old_to_new[keep] = np.arange(len(keep), dtype=np.int32)
    return old_to_new


@dc.dataclass(slots=True)
class IncrementalTransition:
    """Summary of one incremental ``prev_sys -> next_sys`` KMC transition."""

    next_system: System
    old_to_new: np.ndarray | None
    removed_old_indices: np.ndarray
    perturbed_centers: np.ndarray
    is_incremental: bool = True


def _try_incremental_reaction(
    config: Config,
    prev_sys: System,
    applied_atoms: Atoms,
) -> IncrementalTransition:
    new_pos = np.asarray(applied_atoms.get_positions(), dtype=float)
    old_pos = np.asarray(prev_sys.positions, dtype=float)
    moved = np.flatnonzero(np.any(np.abs(new_pos - old_pos) > 1e-12, axis=1))
    if moved.size == 0:
        next_sys = prev_sys
        centers = np.empty((0, 3), dtype=float)
    else:
        next_sys = prev_sys.update_local_geometry(
            new_pos,
            moved,
            parse_bonds=config.bonds,  # type: ignore[arg-type]
            deep=False,
        )
        centers = new_pos[moved].copy()
    return IncrementalTransition(
        next_system=next_sys,
        old_to_new=None,
        removed_old_indices=np.empty(0, dtype=np.int32),
        perturbed_centers=centers,
        is_incremental=True,
    )


def _try_incremental_adsorption(
    config: Config,
    prev_sys: System,
    applied_atoms: Atoms,
) -> IncrementalTransition:
    n_old = len(prev_sys)
    new_pos = np.asarray(applied_atoms.get_positions(), dtype=float)
    old_pos = np.asarray(prev_sys.positions, dtype=float)
    moved_sub = np.flatnonzero(
        np.any(np.abs(new_pos[:n_old] - old_pos) > 1e-12, axis=1)
    )
    mid_sys = (
        prev_sys.update_local_geometry(
            new_pos[:n_old],
            moved_sub,
            parse_bonds=config.bonds,  # type: ignore[arg-type]
            deep=False,
        )
        if moved_sub.size > 0
        else prev_sys
    )
    if mid_sys.is_adsorbate is None:
        mid_sys = mid_sys.model_copy(
            update={"is_adsorbate": np.zeros(n_old, dtype=bool)},
            deep=False,
        )
    gas_atoms = applied_atoms[n_old:]
    next_sys = mid_sys.add_adsorbate(
        gas_atoms,
        local_update=True,
        parse_bonds=config.bonds,  # type: ignore[arg-type]
    )
    pts = [new_pos[n_old:]]
    if moved_sub.size > 0:
        pts.append(new_pos[moved_sub])
    return IncrementalTransition(
        next_system=next_sys,
        old_to_new=None,
        removed_old_indices=np.empty(0, dtype=np.int32),
        perturbed_centers=np.vstack(pts),
        is_incremental=True,
    )


def _try_incremental_desorption(
    config: Config,
    prev_sys: System,
    applied_atoms: Atoms,
    removed_old: np.ndarray,
) -> IncrementalTransition:
    n_old = len(prev_sys)
    rem_sorted = np.unique(np.asarray(removed_old, dtype=np.int32).ravel())
    old_to_new = _build_old_to_new(n_old, rem_sorted)
    removed_pos = np.asarray(prev_sys.positions, dtype=float)[rem_sorted].copy()
    rem_sys = prev_sys.remove_atoms(rem_sorted, local_update=True, deep=False)
    new_pos = np.asarray(applied_atoms.get_positions(), dtype=float)
    rem_pos = np.asarray(rem_sys.positions, dtype=float)
    moved_new = np.flatnonzero(
        np.any(np.abs(new_pos - rem_pos) > 1e-12, axis=1)
    )
    next_sys = (
        rem_sys.update_local_geometry(
            new_pos,
            moved_new,
            parse_bonds=config.bonds,  # type: ignore[arg-type]
            deep=False,
        )
        if moved_new.size > 0
        else rem_sys
    )
    pts = [removed_pos]
    if moved_new.size > 0:
        pts.append(new_pos[moved_new])
    return IncrementalTransition(
        next_system=next_sys,
        old_to_new=old_to_new,
        removed_old_indices=rem_sorted,
        perturbed_centers=np.vstack(pts),
        is_incremental=True,
    )


def advance_system_incrementally(
    config: Config,
    prev_sys: System,
    applied_atoms: Atoms,
    *,
    payload: ApplyPayload | EventBase | None = None,
    selected_row: np.ndarray | None = None,
    was_mcamc_jump: bool = False,
) -> IncrementalTransition:
    """Advance ``prev_sys`` to ``next_sys`` in O(local) time when possible."""
    n_old = len(prev_sys)
    n_new = len(applied_atoms)
    bonds_method = str(
        (config.bonds or {}).get("method", "raw")
        if isinstance(config.bonds, Mapping)
        else getattr(config.bonds, "method", "raw")
    )
    can_fast = (
        not was_mcamc_jump
        and bonds_method == "raw"
        and prev_sys.pair is not None
        and prev_sys.is_outer is not None
    )
    from ._substrate import (
        apply_substrate_policy_to_graph,
        strip_all_fixed_for_graphatoms,
    )

    if can_fast:
        try:
            tr: IncrementalTransition | None = None
            if n_new == n_old and np.array_equal(
                prev_sys.numbers, applied_atoms.numbers
            ):
                tr = _try_incremental_reaction(config, prev_sys, applied_atoms)
            elif (
                n_new > n_old
                and payload is not None
                and payload.G is not None
                and np.array_equal(
                    prev_sys.numbers, applied_atoms.numbers[:n_old]
                )
            ):
                tr = _try_incremental_adsorption(
                    config, prev_sys, applied_atoms
                )
            elif (
                n_new < n_old
                and payload is not None
                and payload.G is not None
                and selected_row is not None
            ):
                n_p = len(payload.P)
                n_r = len(payload.R)
                row_1d = np.asarray(selected_row, dtype=np.int32).ravel()
                if len(row_1d) == n_r and (n_old - n_new) == (n_r - n_p):
                    rem_old = row_1d[n_p:n_r]
                    tr = _try_incremental_desorption(
                        config, prev_sys, applied_atoms, rem_old
                    )
            if tr is not None:
                pol_sys = apply_substrate_policy_to_graph(
                    config, tr.next_system
                )
                if isinstance(pol_sys, System):
                    return IncrementalTransition(
                        next_system=pol_sys,
                        old_to_new=tr.old_to_new,
                        removed_old_indices=tr.removed_old_indices,
                        perturbed_centers=tr.perturbed_centers,
                        is_incremental=tr.is_incremental,
                    )
                return tr
        except Exception:
            pass

    fallback_sys = apply_substrate_policy_to_graph(
        config,
        System.from_ase(
            atoms=strip_all_fixed_for_graphatoms(applied_atoms),
            parse_bonds=config.bonds,  # type: ignore[arg-type]
            parse_atoms_is_outer_or_not=True,
        ),
    )
    return IncrementalTransition(
        next_system=fallback_sys,
        old_to_new=None,
        removed_old_indices=np.empty(0, dtype=np.int32),
        perturbed_centers=np.empty((0, 3), dtype=float),
        is_incremental=False,
    )


def compute_core_changed_closure(
    prev_sys: System,
    next_sys: System,
    old_to_new: np.ndarray | None = None,
) -> np.ndarray | None:
    """Return sorted ``next_sys`` atom indices whose match status can change.

    Returns ``None`` if ``prev_sys`` and ``next_sys`` are not incrementally
    compatible (signaling a safe fallback to global matching).
    """
    n_old = len(prev_sys)
    n_new = len(next_sys)
    if old_to_new is not None:
        if len(old_to_new) != n_old:
            return None
        keep_old = np.flatnonzero(old_to_new >= 0)
        n_kept = len(keep_old)
    else:
        if n_new < n_old:
            return None
        keep_old = None
        n_kept = n_old

    if n_new < n_kept:
        return None

    prev_nums_kept = (
        prev_sys.numbers if keep_old is None else prev_sys.numbers[keep_old]
    )
    if not np.array_equal(prev_nums_kept, next_sys.numbers[:n_kept]):
        return None

    changed_parts: list[np.ndarray] = []

    # 1. Newly added atoms (adsorption)
    if n_new > n_kept:
        changed_parts.append(np.arange(n_kept, n_new, dtype=np.int32))

    # 2. (Z, CN) node color changes (captures broken desorption bonds too)
    prev_colors_kept = (
        prev_sys.node_colors
        if keep_old is None
        else prev_sys.node_colors[keep_old]
    )
    next_colors = next_sys.node_colors
    cn_diff = np.flatnonzero(next_colors[:n_kept] != prev_colors_kept)
    if cn_diff.size > 0:
        changed_parts.append(cn_diff.astype(np.int32))

    # 3. Coordinate displacement changes (captures ITLEE tolerance > 0 shifts)
    prev_pos_kept = (
        np.asarray(prev_sys.positions, dtype=float)
        if keep_old is None
        else np.asarray(prev_sys.positions, dtype=float)[keep_old]
    )
    next_pos = np.asarray(next_sys.positions, dtype=float)
    moved_diff = np.flatnonzero(
        np.any(np.abs(next_pos[:n_kept] - prev_pos_kept) > 1e-8, axis=1)
    )
    if moved_diff.size > 0:
        changed_parts.append(moved_diff.astype(np.int32))

    # 4. Exact bond-topology symmetric difference among kept atoms [0 .. n_kept)
    old_pair = prev_sys.P
    if old_pair.size > 0:
        if old_to_new is not None:
            u_m = old_to_new[old_pair[:, 0]]
            v_m = old_to_new[old_pair[:, 1]]
            both_kept = (u_m >= 0) & (v_m >= 0)
            broken = (u_m >= 0) ^ (v_m >= 0)
            if np.any(broken):
                surv_end = np.where(u_m[broken] >= 0, u_m[broken], v_m[broken])
                changed_parts.append(surv_end.astype(np.int32))
            remapped_old_pair = (
                np.column_stack([u_m[both_kept], v_m[both_kept]])
                if np.any(both_kept)
                else np.empty((0, 2), dtype=np.int32)
            )
        else:
            remapped_old_pair = old_pair
    else:
        remapped_old_pair = np.empty((0, 2), dtype=np.int32)

    next_pair = next_sys.P
    if next_pair.size > 0 and n_new > n_kept:
        keep_next_e = (next_pair[:, 0] < n_kept) & (next_pair[:, 1] < n_kept)
        next_pair_kept = next_pair[keep_next_e]
    else:
        next_pair_kept = next_pair

    old_keys = _encode_edges_int64(remapped_old_pair)
    new_keys = _encode_edges_int64(next_pair_kept)
    xor_keys = np.setxor1d(old_keys, new_keys, assume_unique=True)
    if xor_keys.size > 0:
        u_xor = (xor_keys >> 32).astype(np.int32)
        v_xor = (xor_keys & 0xFFFFFFFF).astype(np.int32)
        changed_parts.extend([u_xor, v_xor])

    if not changed_parts:
        return np.empty(0, dtype=np.int32)
    return np.unique(np.concatenate(changed_parts)).astype(np.int32)


def _merge_incremental_rows(
    old_rows: np.ndarray | None,
    new_rows: np.ndarray | None,
    *,
    old_to_new: np.ndarray | None,
    in_core_mask: np.ndarray,
) -> np.ndarray | None:
    """Remap ``old_rows``, evict core-touching rows, merge ``new_rows``."""
    surviving: np.ndarray | None = None
    if old_rows is not None and old_rows.size > 0:
        rows_2d = (
            old_rows.reshape(1, -1) if old_rows.ndim == 1 else old_rows
        ).astype(np.int32, copy=False)
        if old_to_new is not None:
            remapped = old_to_new[rows_2d]
            alive = np.all(remapped >= 0, axis=1)
            remapped = remapped[alive]
        else:
            remapped = rows_2d
        if len(remapped) > 0:
            untouched = ~np.any(in_core_mask[remapped], axis=1)
            if np.any(untouched):
                surviving = remapped[untouched]

    add_2d: np.ndarray | None = None
    if new_rows is not None and new_rows.size > 0:
        add_2d = (
            new_rows.reshape(1, -1) if new_rows.ndim == 1 else new_rows
        ).astype(np.int32, copy=False)

    if surviving is None:
        return add_2d
    if add_2d is None:
        return surviving
    return np.vstack([surviving, add_2d])


class IncrementalKMCState:
    """Stateful O(local) system & pattern-match tracker across OTF-KMC steps."""

    def __init__(self) -> None:
        self.current_system: System | None = None
        self.matched_system: System | None = None
        self.pending_old_to_new: np.ndarray | None = None
        self.last_perturbed_centers: np.ndarray = np.empty((0, 3), dtype=float)
        self.has_completed_full_exploration: bool = False
        self.raw_pat_matches: dict[tuple[str, float], np.ndarray | None] = {}
        self._catalog_matcher: Any = None
        self._catalog_keys: set[str] = set()

    def reset(self) -> None:
        """Clear cached incremental state (e.g. after MCAMC multi-hop jump)."""
        self.current_system = None
        self.matched_system = None
        self.pending_old_to_new = None
        self.last_perturbed_centers = np.empty((0, 3), dtype=float)
        self.has_completed_full_exploration = False
        self.raw_pat_matches.clear()

    def _sync_catalog_matcher(
        self,
        pattern_store: Mapping[str, SysGraph],
        pat_keys: Sequence[str],
    ) -> Any:
        """Maintain a ``graphatoms.system.CatalogMatcher`` when available."""
        import graphatoms.system as _ga_sys

        catalog_cls: Any = getattr(_ga_sys, "CatalogMatcher", None)
        if catalog_cls is None:
            return None
        if self._catalog_matcher is None:
            self._catalog_matcher = catalog_cls()
            self._catalog_keys.clear()
        for pk in pat_keys:
            if pk not in self._catalog_keys and pk in pattern_store:
                self._catalog_matcher.add(pk, pattern_store[pk])
                self._catalog_keys.add(pk)
        return self._catalog_matcher

    def record_step_transition(
        self,
        transition: IncrementalTransition,
    ) -> System:
        """Commit ``transition`` at the end of a verified KMC step."""
        self.current_system = transition.next_system
        if not transition.is_incremental:
            self.matched_system = None
            self.pending_old_to_new = None
            self.last_perturbed_centers = np.empty((0, 3), dtype=float)
            self.has_completed_full_exploration = False
            self.raw_pat_matches.clear()
        else:
            self.pending_old_to_new = transition.old_to_new
            self.last_perturbed_centers = transition.perturbed_centers
        return transition.next_system

    def local_active_mask_for_exploration(
        self,
        config: Config,
        system: System,
        *,
        min_natoms: int = 256,
    ) -> np.ndarray | None:
        """Return a local ``active`` mask around perturbed atoms if safe.

        Supports all ``site.method`` modes (``'distance'``, ``'hop'``, and
        ``'ase'``) so large-slab OTF-KMC re-explores only the newly perturbed
        neighborhood instead of re-carving the entire surface.
        """
        if (
            not self.has_completed_full_exploration
            or len(system) < int(min_natoms)
            or self.last_perturbed_centers.size == 0
            or bool(config.exploration.optimization_for_system)
        ):
            return None
        site_method = str(getattr(config.site, "method", "distance")).lower()
        if site_method not in ("distance", "hop", "ase"):
            return None
        env_thr = float(config.site.env_threshold)
        # Convert hop counts conservatively to Cartesian radius (~3.5 A/hop).
        r_cut = (
            max(6.0, env_thr * 3.5 + 4.5)
            if site_method == "hop"
            else (env_thr + 4.5)
        )
        sp_idx = system.get_spatial_index(cutoff=r_cut)
        _, near_idx = sp_idx.query_ball(
            self.last_perturbed_centers, r_cut, return_distances=False
        )
        if near_idx.size == 0 or near_idx.size >= int(0.65 * len(system)):
            return None
        mask = np.zeros(len(system), dtype=bool)
        mask[near_idx] = True
        return mask

    def _batch_exact_catalog_matches(
        self,
        system: System,
        pattern_store: Mapping[str, SysGraph],
        core_changed: np.ndarray,
        brand_new_set: set[tuple[str, float]],
    ) -> dict[str, np.ndarray | None]:
        """Batch-match tol==0 cached patterns via ``CatalogMatcher``."""
        if core_changed.size == 0:
            return {}
        exact_keys = [
            spec[0]
            for spec in self.raw_pat_matches
            if spec not in brand_new_set
            and float(spec[1]) <= 0.0
            and spec[0] in pattern_store
        ]
        if len(exact_keys) < 4:
            return {}
        matcher = self._sync_catalog_matcher(pattern_store, exact_keys)
        if matcher is None:
            return {}
        cat_out = matcher.match_target(
            system,
            must_intersect=core_changed,
            only_number_color=False,
        )
        return {pk: cat_out.get(pk) for pk in exact_keys}

    def solve_unique_patterns(
        self,
        config: Config,
        system: System,
        unique_specs: Sequence[tuple[str, float]],
        pattern_store: Mapping[str, SysGraph],
        global_batch_matcher: Callable[
            [list[tuple[str, float]]],
            Sequence[tuple[str, float, np.ndarray | None]],
        ],
    ) -> dict[tuple[str, float], np.ndarray | None]:
        """Update and return exact matches for ``unique_specs``."""
        reuse_mode = _reuse_mode_from_config(config)
        can_incremental = (
            reuse_mode == "subgraph"
            and self.matched_system is not None
            and bool(self.raw_pat_matches)
        )
        core_changed: np.ndarray | None = None
        if can_incremental and self.matched_system is not None:
            core_changed = compute_core_changed_closure(
                self.matched_system,
                system,
                self.pending_old_to_new,
            )
            if core_changed is None or core_changed.size > max(
                64, len(system) // 3
            ):
                can_incremental = False

        if not can_incremental:
            self.raw_pat_matches.clear()
            if unique_specs:
                for pat_key, tol, mm in global_batch_matcher(
                    list(unique_specs)
                ):
                    self.raw_pat_matches[(pat_key, tol)] = mm
            self.matched_system = system
            self.pending_old_to_new = None
            return {
                spec: self.raw_pat_matches.get(spec) for spec in unique_specs
            }

        assert core_changed is not None
        old_to_new = self.pending_old_to_new
        in_core_mask = np.zeros(len(system), dtype=bool)
        if core_changed.size > 0:
            in_core_mask[core_changed] = True

        brand_new_specs = [
            spec for spec in unique_specs if spec not in self.raw_pat_matches
        ]
        if brand_new_specs:
            for pat_key, tol, mm in global_batch_matcher(brand_new_specs):
                self.raw_pat_matches[(pat_key, tol)] = mm

        sys_sig = system_match_signature(system)
        brand_new_set = set(brand_new_specs)
        exact_results = self._batch_exact_catalog_matches(
            system, pattern_store, core_changed, brand_new_set
        )

        for spec in list(self.raw_pat_matches.keys()):
            if spec in brand_new_set:
                continue
            pat_key, tol = spec
            pat = pattern_store.get(pat_key)
            old_mm = self.raw_pat_matches[spec]
            if pat is None:
                self.raw_pat_matches.pop(spec, None)
                continue
            if core_changed.size == 0 or not pattern_can_match_system(
                sys_sig, pat, tolerance=tol, reuse_mode=reuse_mode
            ):
                local_new = None
            elif pat_key in exact_results and float(tol) <= 0.0:
                local_new = exact_results[pat_key]
            else:
                local_new = _match_pattern(
                    config,
                    system,
                    pat,
                    tolerance=tol,
                    must_intersect=core_changed,
                )
            self.raw_pat_matches[spec] = _merge_incremental_rows(
                old_mm,
                local_new,
                old_to_new=old_to_new,
                in_core_mask=in_core_mask,
            )

        self.matched_system = system
        self.pending_old_to_new = None
        return {spec: self.raw_pat_matches.get(spec) for spec in unique_specs}
