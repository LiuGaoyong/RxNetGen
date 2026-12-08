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
    "derive_attempt_seed",
    "generate_initial_displacement",
]

AttemptKind = Literal["dimer", "adsorption", "bulk"]
AttemptOutcome = Literal[
    "new",
    "old",
    "old_pre_vib",
    "old_early",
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
    if t is not None and getattr(t, "energy", None) is not None:
        ea_sym = float(t.energy) - min(e_r_f, e_p_f)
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

    Excludes fixed atoms and their 1-hop graph neighbors so fixed bonds are not
    distorted by initial displacements or dimer translations.
    """
    mask: np.ndarray = np.ones(graph.natoms, dtype=bool)
    if len(graph.idx_fix) != 0:
        graph_dist = graph.get_hop_distance(graph.idx_fix)
        mask[graph_dist <= 1] = False
    return mask


def generate_initial_displacement(
    graph: SysGraph,
    spec: AttemptSpec,
    *,
    gauss_std: float = 0.1,
) -> np.ndarray | None:
    """Generate a deterministic initial displacement matrix for a dimer attempt.

    Returns ``None`` when ``spec.seed is None`` (falling back to ASE's default
    random displacement).
    """
    if spec.seed is None:
        return None
    if spec.strategy == "gauss_seeded":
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
    raise ValueError(f"Unsupported seed_strategy: {spec.strategy!r}")
