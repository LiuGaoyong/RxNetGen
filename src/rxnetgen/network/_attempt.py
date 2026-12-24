"""Deterministic exploration attempt specs, seeds, and audit records."""

from __future__ import annotations

import dataclasses as dc
import hashlib
import json
from datetime import datetime, UTC
from typing import Any, Literal

import numpy as np
from graphatoms.system import SysGraph

__all__ = [
    "AttemptAuditRecord",
    "AttemptKind",
    "AttemptOutcome",
    "AttemptSpec",
    "KnownEventFingerprint",
    "KnownSaddleVector",
    "compute_dimer_mask",
    "compute_event_fingerprint",
    "compute_vib_indices",
    "derive_attempt_seed",
    "extract_soft_modes",
    "generate_initial_displacement",
]

AttemptKind = Literal["dimer", "adsorption", "bulk"]
AttemptOutcome = Literal[
    "new",
    "old",
    "old_pre_vib",
    "old_pre_ts_vib",
    "old_early",
    "high_barrier",
    "high_barrier_buffered",
    "fail",
    "skip",
]


@dc.dataclass(frozen=True)
class AttemptSpec:
    """Deterministic specification for one surface dimer exploration attempt."""

    cluster_key: str
    dir_id: int
    batch_id: int
    seed: int | None
    strategy: str = "gauss_seeded"
    audit_no_ip_sps: bool = False
    effective_thetacutoff: float = -1.0
    pre_ts_vib_disabled: bool = False
    min_ea_ev: float | None = None
    for_system: str = ""


@dc.dataclass(frozen=True)
class KnownEventFingerprint:
    """Lightweight event fingerprint broadcast to workers for pre-vib dedup."""

    event_hash: str
    dE_elec: float | None = None
    Ea_elec: float | None = None


@dc.dataclass(frozen=True)
class KnownSaddleVector:
    """Batch-frozen known saddle displacement & mode vector for IP-SPS."""

    event_hash: str
    disp_flat: np.ndarray
    mode_flat: np.ndarray | None = None


@dc.dataclass
class AttemptAuditRecord:
    """Structured audit entry appended to ``attempts.jsonl`` per attempt."""

    attempt_id: str
    kind: AttemptKind
    cluster_key: str
    outcome: AttemptOutcome
    for_system: str = ""
    for_gas: str = ""
    dir_id: int | None = None
    batch_id: int | None = None
    seed: int | None = None
    strategy: str = ""
    event_hash: str = ""
    is_late: bool = False
    audit_no_ip_sps: bool = False
    early_angle_deg: float | None = None
    cost_time: float = 0.0
    n_force_calls: int = 0
    message: str = ""
    timestamp: str = dc.field(
        default_factory=lambda: datetime.now(UTC).isoformat()
    )

    def to_dict(self) -> dict[str, Any]:
        """Serialize the record to a JSON-compatible dictionary."""
        return dc.asdict(self)

    def to_json_line(self) -> str:
        """Serialize the record to a compact single-line JSON string."""
        return json.dumps(self.to_dict(), ensure_ascii=False)


def compute_event_fingerprint(
    event_hash: str,
    r: SysGraph,
    p: SysGraph,
    t: SysGraph | None = None,
    g: SysGraph | None = None,
) -> KnownEventFingerprint:
    """Compute a direction-symmetric electronic energy fingerprint.

    The fingerprint is invariant under swapping ``R`` and ``P`` (and between
    adsorption and its reversed desorption), matching the symmetry of
    ``EventBase.hash``.
    """
    e_r = getattr(r, "energy", None)
    e_p = getattr(p, "energy", None)
    if e_r is None or e_p is None:
        return KnownEventFingerprint(event_hash=event_hash)
    if g is not None:
        e_g = getattr(g, "energy", None)
        if e_g is None:
            return KnownEventFingerprint(event_hash=event_hash)
        e_small, e_big = (
            (float(e_r), float(e_p))
            if len(r) < len(p)
            else (float(e_p), float(e_r))
        )
        return KnownEventFingerprint(
            event_hash=event_hash,
            dE_elec=e_big - e_small - float(e_g),
            Ea_elec=None,
        )
    e_r_f, e_p_f = float(e_r), float(e_p)
    dE_sym = abs(e_p_f - e_r_f)
    ea_sym: float | None = None
    e_t = getattr(t, "energy", None) if t is not None else None
    if e_t is not None:
        ea_sym = float(e_t) - min(e_r_f, e_p_f)
    return KnownEventFingerprint(
        event_hash=event_hash,
        dE_elec=dE_sym,
        Ea_elec=ea_sym,
    )


def derive_attempt_seed(
    base_seed: int,
    cluster_key: str,
    dir_id: int,
) -> int:
    """Derive a deterministic 31-bit seed from ``(base_seed, cluster, dir)``.

    Uses BLAKE2b instead of Python's built-in ``hash()`` so the derived seed is
    invariant across processes and platforms.
    """
    payload = f"{int(base_seed)}:{cluster_key}:{int(dir_id)}".encode()
    digest = hashlib.blake2b(payload, digest_size=8).digest()
    return int.from_bytes(digest, "little") & 0x7FFFFFFF


def compute_dimer_mask(graph: SysGraph) -> np.ndarray:
    """Return the boolean atom mask moved during dimer searches.

    Excludes fixed atoms and fixed-adjacent substrate boundary atoms so fixed
    substrate bonds are not distorted, while keeping free adsorbate atoms
    (``is_adsorbate == True`` and not fixed) active even when bonded directly
    to a fixed rigid substrate.
    """
    mask: np.ndarray = np.ones(graph.natoms, dtype=bool)
    if len(graph.idx_fix) != 0:
        graph_dist = graph.get_hop_distance(graph.idx_fix)
        mask[graph_dist <= 1] = False
        is_ads = getattr(graph, "is_adsorbate", None)
        if is_ads is not None and len(is_ads) == graph.natoms:
            is_fix = np.zeros(graph.natoms, dtype=bool)
            is_fix[np.asarray(graph.idx_fix, dtype=int)] = True
            ads_free = np.asarray(is_ads, dtype=bool) & (~is_fix)
            mask[ads_free] = True
    return mask


def compute_vib_indices(
    graph: SysGraph,
    *,
    vib_mode: str = "all",
    vib_radius: float = -1.0,
) -> np.ndarray | None:
    """Return cluster-consistent atom indices to vibrate, or ``None`` for all.

    Always returns ``None`` for gas molecules or when ``vib_mode == "all"``.
    For ``"dimer_mask"`` and ``"radius"``, the returned subset must be computed
    from the reactant ``Cluster`` and reused verbatim across ``R``, ``TS``, and
    ``P`` so harmonic vibrational free energies remain strictly consistent.
    """
    mode = str(vib_mode).lower()
    if mode == "all":
        return None
    if graph.__class__.__name__ == "Gas":
        return None
    if mode == "dimer_mask":
        idx = np.flatnonzero(compute_dimer_mask(graph))
        return idx if len(idx) > 0 else None
    if mode == "radius":
        radius = float(vib_radius)
        if radius <= 0.0:
            raise ValueError(
                f"vib_radius must be > 0 when vib_mode='radius', got {radius}."
            )
        non_fix = np.ones(graph.natoms, dtype=bool)
        if len(graph.idx_fix) != 0:
            non_fix[np.asarray(graph.idx_fix, dtype=int)] = False
        core = (
            np.asarray(graph.idx_core, dtype=int).reshape(-1)
            if getattr(graph, "idx_core", None) is not None
            else np.asarray([], dtype=int)
        )
        if len(core) == 0:
            idx = np.flatnonzero(non_fix)
            return idx if len(idx) > 0 else None
        pos = np.asarray(graph.positions, dtype=float)
        if bool(getattr(graph, "is_periodic", False)):
            from ase.geometry import find_mic

            min_dist = np.full(len(pos), np.inf, dtype=float)
            for c_idx in core.tolist():
                _, d_mic = find_mic(
                    pos - pos[int(c_idx)],
                    graph.ase_cell,
                    pbc=graph.ase_pbc,  # type: ignore[arg-type]
                )
                min_dist = np.minimum(min_dist, np.asarray(d_mic, dtype=float))
        else:
            diff = pos[:, None, :] - pos[None, core, :]
            min_dist = np.min(np.linalg.norm(diff, axis=2), axis=1)
        selected = non_fix & (min_dist <= radius)
        # Always include core and adsorbate atoms that are not fixed.
        selected[core] = non_fix[core]
        is_ads = getattr(graph, "is_adsorbate", None)
        if is_ads is not None:
            selected |= non_fix & np.asarray(is_ads, dtype=bool)
        idx = np.flatnonzero(selected)
        return idx if len(idx) > 0 else None
    raise ValueError(
        f"Unsupported vib_mode {vib_mode!r}. "
        "Choose 'all', 'dimer_mask', or 'radius'."
    )


def generate_initial_displacement(
    graph: SysGraph,
    spec: AttemptSpec,
    *,
    gauss_std: float = 0.1,
    soft_modes: np.ndarray | None = None,
    local_bank_disp_std: float = 0.10,
    local_bank_gauss_ratio: float = 0.25,
) -> np.ndarray | None:
    """Generate a deterministic initial displacement matrix for a dimer attempt.

    Returns ``None`` when ``spec.seed is None`` and strategy is
    ``"gauss_seeded"`` (falling back to ASE's default random displacement).
    """
    if spec.strategy == "gauss_seeded":
        if spec.seed is None:
            return None
        rng = np.random.default_rng(spec.seed)
        mask = compute_dimer_mask(graph)
        disp = np.zeros((graph.natoms, 3), dtype=float)
        n_free = int(np.count_nonzero(mask))
        if n_free > 0:
            disp[mask] = rng.normal(
                loc=0.0,
                scale=float(gauss_std),
                size=(n_free, 3),
            )
        return disp
    if spec.strategy == "local_bank":
        from rxnetgen.network._seed_bank import generate_local_bank_displacement

        return generate_local_bank_displacement(
            graph,
            spec,
            soft_modes=soft_modes,
            disp_std=float(local_bank_disp_std),
            gauss_ratio=float(local_bank_gauss_ratio),
        )
    raise ValueError(f"Unsupported seed_strategy: {spec.strategy!r}")


from rxnetgen.network._seed_bank import extract_soft_modes  # noqa: E402
