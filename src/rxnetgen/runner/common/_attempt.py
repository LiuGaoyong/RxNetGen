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
    derive_attempt_seed,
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
    "derive_attempt_seed",
    "generate_initial_displacement",
]
