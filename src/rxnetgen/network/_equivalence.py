"""Per-local-environment tolerance registry.

The registry stores the ITLEE tolerance ``delta`` for each local
environment (cluster key) together with simple reuse statistics.  It is a
small JSON sidecar next to the reaction-network metadata; the event and
metadata schemas are intentionally left unchanged.
"""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeInt,
    PositiveFloat,
    PrivateAttr,
)

from graphatoms.utils.bytestool import atomic_write_text

__all__ = ["EquivalenceEntry", "EquivalenceRegistry"]


class EquivalenceEntry(BaseModel):
    """Tolerance and counters for one catalogue entry."""

    model_config = ConfigDict(extra="ignore")

    delta: PositiveFloat
    attempts: NonNegativeInt = 0
    failures: NonNegativeInt = 0
    recent_failures: list[int] = Field(default_factory=list)


class EquivalenceRegistry(BaseModel):
    """Per-key tolerance registry persisted as ``equivalence.json``."""

    model_config = ConfigDict(extra="ignore")

    clusters: dict[str, EquivalenceEntry] = Field(default_factory=dict)
    events: dict[str, EquivalenceEntry] = Field(default_factory=dict)
    _dirty: bool = PrivateAttr(default=False)

    @classmethod
    def read_json(cls, path: Path | str) -> EquivalenceRegistry:
        """Load a registry, returning an empty one when the file is absent."""
        p = Path(path)
        if not p.exists():
            return cls()
        data = json.loads(p.read_text())
        inst = cls.model_validate(data)
        inst._dirty = False
        return inst

    def write_json(
        self,
        path: Path | str,
        *,
        only_if_dirty: bool = False,
    ) -> None:
        """Persist the registry atomically."""
        p = Path(path)
        if only_if_dirty and not self._dirty and p.exists():
            return
        atomic_write_text(p, self.model_dump_json(indent=2) + "\n")
        self._dirty = False

    def _get(self, key: str) -> EquivalenceEntry | None:
        return self.clusters.get(key) or self.events.get(key)

    def get_delta(self, key: str, default: float) -> float:
        """Return the stored tolerance for ``key`` or ``default``."""
        entry = self._get(key)
        return float(entry.delta) if entry is not None else float(default)

    def set_delta(self, key: str, delta: float) -> EquivalenceEntry:
        """Create or update the tolerance for ``key``."""
        entry = self.clusters.get(key)
        if entry is None:
            entry = EquivalenceEntry(delta=float(delta))
            self.clusters[key] = entry
        else:
            entry = EquivalenceEntry(
                delta=float(delta),
                attempts=entry.attempts,
                failures=entry.failures,
                recent_failures=list(entry.recent_failures),
            )
            self.clusters[key] = entry
        self._dirty = True
        return entry

    def halve(self, key: str, *, default: float = 0.1) -> float:
        """Halve the tolerance for ``key`` and return the new value."""
        entry = self.clusters.get(key)
        current = float(entry.delta) if entry is not None else float(default)
        new_delta = max(current / 2.0, 1e-6)
        updated = EquivalenceEntry(
            delta=new_delta,
            attempts=entry.attempts if entry is not None else 0,
            failures=entry.failures if entry is not None else 0,
            recent_failures=[],
        )
        self.clusters[key] = updated
        self._dirty = True
        return new_delta

    def record_attempt(
        self,
        key: str,
        *,
        default: float = 0.1,
        window: int = 16,
    ) -> None:
        """Record one reuse attempt into cumulative + sliding window."""
        entry = self.clusters.get(key)
        if entry is None:
            entry = self.set_delta(key, default)
        recent = (list(entry.recent_failures) + [0])[-max(1, int(window)) :]
        entry = EquivalenceEntry(
            delta=entry.delta,
            attempts=entry.attempts + 1,
            failures=entry.failures,
            recent_failures=recent,
        )
        self.clusters[key] = entry
        self._dirty = True

    def record_failure(
        self,
        key: str,
        *,
        default: float = 0.1,
        window: int = 16,
    ) -> None:
        """Record one failed reuse attempt into cumulative + sliding window."""
        entry = self.clusters.get(key)
        if entry is None:
            entry = self.set_delta(key, default)
        recent = (list(entry.recent_failures) + [1])[-max(1, int(window)) :]
        entry = EquivalenceEntry(
            delta=entry.delta,
            attempts=entry.attempts + 1,
            failures=entry.failures + 1,
            recent_failures=recent,
        )
        self.clusters[key] = entry
        self._dirty = True

    def recent_false_reuse_rate(
        self,
        key: str,
        *,
        min_samples: int = 4,
    ) -> float | None:
        """Return sliding-window failure rate once ``min_samples`` recorded."""
        entry = self._get(key)
        if entry is None or len(entry.recent_failures) < int(min_samples):
            return None
        return float(sum(entry.recent_failures)) / float(
            len(entry.recent_failures)
        )

    def false_reuse_rate(self, key: str) -> float:
        """Return ``failures / attempts`` for ``key`` (0 when unknown)."""
        entry = self._get(key)
        if entry is None or entry.attempts == 0:
            return 0.0
        return float(entry.failures) / float(entry.attempts)
