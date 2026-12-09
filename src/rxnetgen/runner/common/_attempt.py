"""Re-export deterministic attempt specifications from ``rxnetgen.network``."""

from rxnetgen.network._attempt import (
    AttemptAuditRecord,
    AttemptKind,
    AttemptOutcome,
    AttemptSpec,
    KnownEventFingerprint,
    KnownSaddleVector,
    compute_dimer_mask,
    compute_event_fingerprint,
    compute_vib_indices,
    derive_attempt_seed,
    extract_soft_modes,
    generate_initial_displacement,
)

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
