"""Coverage diagnostics and pluggable stopping rules for event exploration."""

from __future__ import annotations

import dataclasses as dc
import math
from collections.abc import Mapping
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from rxnetgen.config import ExplConfig
    from rxnetgen.network._recorder import OldNewRecorder4Confidence

__all__ = [
    "BatchPlateauRule",
    "CoverageStats",
    "FixedBudgetRule",
    "GoodTuringStoppingRule",
    "LegacyXuWilliamsRule",
    "RateWeightedCoverageRule",
    "StoppingRule",
    "build_stopping_rule",
    "compute_coverage_stats",
    "compute_rate_weighted_unseen_bound",
]


@dc.dataclass(frozen=True)
class CoverageStats:
    """Good-Turing and Chao1 coverage diagnostics for one cluster."""

    n_success: int
    n_fail: int
    n_total: int
    n_unique: int
    f1: int
    f2: int
    chao1_lower: float
    good_turing_unseen: float
    good_turing_coverage: float
    good_turing_upper: float

    def summary_str(self) -> str:
        """Format a compact diagnostic string for logs."""
        return (
            f"n={self.n_success}(fail={self.n_fail}), S={self.n_unique}, "
            f"f1={self.f1}, f2={self.f2}, Chao1>={self.chao1_lower:.1f}, "
            f"GT_cov={self.good_turing_coverage:.3f} "
            f"(unseen_ub={self.good_turing_upper:.3f})"
        )


def compute_coverage_stats(
    hits: Mapping[str, int],
    *,
    n_fail: int = 0,
) -> CoverageStats:
    """Compute Good-Turing and Chao1 statistics from a cluster hit spectrum."""
    counts = [int(c) for c in hits.values() if int(c) > 0]
    n_success = sum(counts)
    n_unique = len(counts)
    f1 = sum(1 for c in counts if c == 1)
    f2 = sum(1 for c in counts if c == 2)
    n_total = n_success + int(n_fail)
    if n_success <= 0:
        return CoverageStats(
            n_success=0,
            n_fail=int(n_fail),
            n_total=n_total,
            n_unique=0,
            f1=0,
            f2=0,
            chao1_lower=0.0,
            good_turing_unseen=1.0,
            good_turing_coverage=0.0,
            good_turing_upper=1.0,
        )
    gt_unseen = f1 / n_success
    gt_cov = max(0.0, 1.0 - gt_unseen)
    gt_upper = min(1.0, (f1 + 2.0 * math.sqrt(f1 + 1.0)) / n_success)
    chao1 = n_unique + (f1 * (f1 - 1)) / (2.0 * (f2 + 1))
    return CoverageStats(
        n_success=n_success,
        n_fail=int(n_fail),
        n_total=n_total,
        n_unique=n_unique,
        f1=f1,
        f2=f2,
        chao1_lower=float(chao1),
        good_turing_unseen=float(gt_unseen),
        good_turing_coverage=float(gt_cov),
        good_turing_upper=float(gt_upper),
    )


def compute_rate_weighted_unseen_bound(
    hits: Mapping[str, int],
    barriers_ev: Mapping[str, float] | None = None,
    *,
    temperature: float = 300.0,
) -> float:
    """Return Boltzmann rate-weighted unseen-flux bound ``eps_rate^dagger``.

    Weights each channel ``e`` by ``w_e = exp(-(Ea_e - Ea_min)/(kB T))``
    so low-barrier dominant pathways dominate the completeness requirement while
    rare high-barrier singletons do not stall convergence. Reduces to the
    unweighted Good-Turing upper bound when all barriers are equal.
    """
    from ase.units import kB

    active = {k: int(v) for k, v in hits.items() if int(v) > 0}
    if not active:
        return 1.0
    kbt = max(1e-6, float(kB) * float(temperature))
    b_map = barriers_ev or {}
    known_b = [
        float(b_map[k])
        for k in active
        if k in b_map and math.isfinite(float(b_map[k]))
    ]
    e_min = min(known_b) if known_b else 0.0

    w_tot = 0.0
    w_single = 0.0
    w_single_sq = 0.0
    w_max = 0.0
    for k, cnt in active.items():
        ea = b_map.get(k)
        if ea is not None and math.isfinite(float(ea)) and known_b:
            w = math.exp(max(-700.0, -(float(ea) - e_min) / kbt))
        else:
            w = 1.0
        w_max = max(w_max, w)
        w_tot += float(cnt) * w
        if cnt == 1:
            w_single += w
            w_single_sq += w * w
    if w_tot <= 0.0:
        return 1.0
    bound = (w_single + 2.0 * math.sqrt(w_single_sq + w_max * w_max)) / w_tot
    return float(min(1.0, max(0.0, bound)))


class StoppingRule(Protocol):
    """Protocol for cluster exploration stopping criteria."""

    name: str

    def should_stop(
        self,
        recorder: OldNewRecorder4Confidence,
        *,
        min_found: int | None = None,
    ) -> bool:
        """Return whether exploration of the cluster should stop."""
        ...

    def coverage(
        self,
        recorder: OldNewRecorder4Confidence,
    ) -> CoverageStats:
        """Return Good-Turing / Chao1 diagnostics for the cluster."""
        ...


class LegacyXuWilliamsRule:
    """Repaired Xu-Henkelman (confidence >= 1) and Williams (< 1) rule.

    Uses per-cluster ``recorder.hits`` (filtered by ``taw_ev`` when enabled)
    so shared events across different clusters and high-barrier noise do not
    distort ``min_found``.
    """

    name: str = "legacy"

    def __init__(
        self,
        confidence: float = 10.0,
        *,
        max_attempts: int | None = None,
        taw_ev: float | None = None,
    ) -> None:
        if confidence <= 0:
            raise ValueError("confidence must be positive.")
        self.confidence = float(confidence)
        self.max_attempts = max_attempts
        self.taw_ev = taw_ev

    def should_stop(
        self,
        recorder: OldNewRecorder4Confidence,
        *,
        min_found: int | None = None,
    ) -> bool:
        if (
            self.max_attempts is not None
            and recorder.total >= self.max_attempts
        ):
            return True
        if self.confidence < 1.0:
            if recorder.hits:
                eff_min = recorder.min_hit_count(taw_ev=self.taw_ev)
            elif min_found is not None:
                eff_min = int(min_found)
            else:
                eff_min = 0
            return recorder.exploration_can_be_finished(
                confidence=self.confidence,
                min_found=eff_min,
                taw_ev=self.taw_ev,
            )
        return recorder.exploration_can_be_finished(
            confidence=self.confidence,
            min_found=min_found,
            taw_ev=self.taw_ev,
        )

    def coverage(
        self,
        recorder: OldNewRecorder4Confidence,
    ) -> CoverageStats:
        return compute_coverage_stats(
            recorder.active_hits(self.taw_ev),
            n_fail=recorder.fail,
        )


class BatchPlateauRule:
    """Stop after ``plateau_batches`` consecutive complete zero-new batches."""

    name: str = "batch_plateau"

    def __init__(
        self,
        *,
        batch_size: int = 16,
        plateau_batches: int = 2,
        min_batches: int = 2,
        max_attempts: int = 1000,
        taw_ev: float | None = None,
    ) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")
        if plateau_batches <= 0:
            raise ValueError("plateau_batches must be positive.")
        self.batch_size = int(batch_size)
        self.plateau_batches = int(plateau_batches)
        self.min_batches = max(int(min_batches), int(plateau_batches))
        self.max_attempts = int(max_attempts)
        self.taw_ev = taw_ev

    def should_stop(
        self,
        recorder: OldNewRecorder4Confidence,
        *,
        min_found: int | None = None,
    ) -> bool:
        del min_found
        if recorder.total >= self.max_attempts:
            return True
        if len(recorder.batch_new_counts) < self.min_batches:
            return False
        if self.coverage(recorder).n_success <= 0:
            return False
        return recorder.continuous_zero_new_batches >= self.plateau_batches

    def coverage(
        self,
        recorder: OldNewRecorder4Confidence,
    ) -> CoverageStats:
        return compute_coverage_stats(
            recorder.active_hits(self.taw_ev),
            n_fail=recorder.fail,
        )


class FixedBudgetRule:
    """Stop only once the fixed per-cluster attempt budget is exhausted."""

    name: str = "fixed_budget"

    def __init__(
        self,
        *,
        max_attempts: int = 1000,
        taw_ev: float | None = None,
    ) -> None:
        if max_attempts <= 0:
            raise ValueError("max_attempts must be positive.")
        self.max_attempts = int(max_attempts)
        self.taw_ev = taw_ev

    def should_stop(
        self,
        recorder: OldNewRecorder4Confidence,
        *,
        min_found: int | None = None,
    ) -> bool:
        return (
            recorder.total >= self.max_attempts
            or recorder.next_dir_id >= self.max_attempts
        )

    def coverage(
        self,
        recorder: OldNewRecorder4Confidence,
    ) -> CoverageStats:
        return compute_coverage_stats(
            recorder.active_hits(self.taw_ev),
            n_fail=recorder.fail,
        )


class GoodTuringStoppingRule:
    """Stop once Good-Turing unseen-mass upper bound falls below ``delta``."""

    name: str = "good_turing"

    def __init__(
        self,
        *,
        delta: float = 0.05,
        min_samples: int = 12,
        min_dir_id: int = 0,
        max_attempts: int = 1000,
        taw_ev: float | None = None,
    ) -> None:
        if not (0.0 < float(delta) < 1.0):
            raise ValueError(f"delta must lie in (0, 1), got {delta!r}.")
        self.delta = float(delta)
        self.min_samples = max(1, int(min_samples))
        self.min_dir_id = max(0, int(min_dir_id))
        self.max_attempts = max(1, int(max_attempts))
        self.taw_ev = taw_ev

    def should_stop(
        self,
        recorder: OldNewRecorder4Confidence,
        *,
        min_found: int | None = None,
    ) -> bool:
        del min_found
        if recorder.total >= self.max_attempts:
            return True
        if self.min_dir_id > 0 and recorder.next_dir_id < self.min_dir_id:
            return False
        stats = self.coverage(recorder)
        if stats.n_success < self.min_samples:
            return False
        return stats.good_turing_upper <= self.delta

    def coverage(
        self,
        recorder: OldNewRecorder4Confidence,
    ) -> CoverageStats:
        return compute_coverage_stats(
            recorder.active_hits(self.taw_ev),
            n_fail=recorder.fail,
        )


class RateWeightedCoverageRule:
    """Stop once Boltzmann rate-weighted unseen flux bound <= ``delta``."""

    name: str = "rate_weighted"

    def __init__(
        self,
        *,
        delta: float = 0.05,
        temperature: float = 300.0,
        min_samples: int = 12,
        min_dir_id: int = 0,
        max_attempts: int = 1000,
        taw_ev: float | None = None,
    ) -> None:
        if not (0.0 < float(delta) < 1.0):
            raise ValueError(f"delta must lie in (0, 1), got {delta!r}.")
        if float(temperature) <= 0.0:
            raise ValueError("temperature must be positive.")
        self.delta = float(delta)
        self.temperature = float(temperature)
        self.min_samples = max(1, int(min_samples))
        self.min_dir_id = max(0, int(min_dir_id))
        self.max_attempts = max(1, int(max_attempts))
        self.taw_ev = taw_ev

    def unseen_flux_bound(
        self,
        recorder: OldNewRecorder4Confidence,
    ) -> float:
        return compute_rate_weighted_unseen_bound(
            recorder.active_hits(self.taw_ev),
            recorder.hit_barriers,
            temperature=self.temperature,
        )

    def should_stop(
        self,
        recorder: OldNewRecorder4Confidence,
        *,
        min_found: int | None = None,
    ) -> bool:
        del min_found
        if recorder.total >= self.max_attempts:
            return True
        if self.min_dir_id > 0 and recorder.next_dir_id < self.min_dir_id:
            return False
        stats = self.coverage(recorder)
        if stats.n_success < self.min_samples:
            return False
        return self.unseen_flux_bound(recorder) <= self.delta

    def coverage(
        self,
        recorder: OldNewRecorder4Confidence,
    ) -> CoverageStats:
        return compute_coverage_stats(
            recorder.active_hits(self.taw_ev),
            n_fail=recorder.fail,
        )


def build_stopping_rule(
    config: ExplConfig,
    *,
    confidence_override: float | None = None,
    temperature: float | None = None,
    min_dir_id: int = 0,
) -> StoppingRule:
    """Build the configured :class:`StoppingRule` from ``ExplConfig``."""
    from rxnetgen.config import effective_taw_ev

    rule_name = str(getattr(config, "stopping_rule", "legacy")).lower()
    max_attempts = int(getattr(config, "maxtry", 1000))
    taw_ev: float | None = None
    if temperature is not None:
        taw_ev, _ = effective_taw_ev(config, float(temperature))
    eff_min_dir = (
        int(min_dir_id)
        if bool(getattr(config, "min_l0_l1_complete", False))
        else 0
    )
    if rule_name == "legacy":
        conf = (
            float(confidence_override)
            if confidence_override is not None
            else float(config.maxconfidence)
        )
        return LegacyXuWilliamsRule(
            confidence=conf,
            max_attempts=max_attempts,
            taw_ev=taw_ev,
        )
    if rule_name == "batch_plateau":
        return BatchPlateauRule(
            batch_size=int(getattr(config, "batch_size", 16)),
            plateau_batches=int(getattr(config, "plateau_batches", 2)),
            max_attempts=max_attempts,
            taw_ev=taw_ev,
        )
    if rule_name == "fixed_budget":
        return FixedBudgetRule(max_attempts=max_attempts, taw_ev=taw_ev)
    if rule_name == "good_turing":
        return GoodTuringStoppingRule(
            delta=float(getattr(config, "good_turing_delta", 0.05)),
            min_dir_id=eff_min_dir,
            max_attempts=max_attempts,
            taw_ev=taw_ev,
        )
    if rule_name == "rate_weighted":
        return RateWeightedCoverageRule(
            delta=float(getattr(config, "good_turing_delta", 0.05)),
            temperature=float(temperature)
            if temperature is not None
            else 300.0,
            min_dir_id=eff_min_dir,
            max_attempts=max_attempts,
            taw_ev=taw_ev,
        )
    raise ValueError(
        f"Unknown stopping_rule {rule_name!r}. "
        "Choose from 'legacy', 'batch_plateau', 'fixed_budget', "
        "'good_turing', or 'rate_weighted'."
    )
