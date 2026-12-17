"""The Recorder for the completeness of event table.


C = 1 / (alpha * Nr)    # from reference paper 1
    Where Nr is the number of continuous new events.
Note: The `Nr` must be ensured by repeated exploration.

factor = fmin / ftotal  # from reference paper 2
    fmin: the minimum time found for all events.
    ftotal: the total time exploration for all events.
factor2 = 1 / (1 + factor)
C = 1/ (1 + factor2**m)
    m: consecutive failed searches (CFS). Where, in this
        context, a 'failed' search is one that fails to discover
        an unknown SP (e.g. finds a known SP or fails to converge).

Ref:
    1)  Xu, Lijun, and Graeme Henkelman. "Adaptive kinetic Monte Carlo for
    first-principles accelerated dynamics." The Journal of Chemical Physics
    129.11 (2008): 114104.
    2) Williams, C. J. Off-lattice kinetic Monte Carlo methods and the
    Fe-H system. PhD thesis, University of Cambridge, 2024.
"""

from abc import abstractmethod
from collections import defaultdict
from datetime import datetime
import math
from typing import Annotated, Any, Literal, Self, override

import pydantic

from graphatoms.base import OurBaseModel


class RecorderItemBase(pydantic.BaseModel):
    old: pydantic.NonNegativeInt = 0
    new: pydantic.NonNegativeInt = 0
    fail: pydantic.NonNegativeInt = 0
    skip: pydantic.NonNegativeInt = 0
    continuous_old: pydantic.NonNegativeInt = 0  # Nr
    continuous_nonnew: pydantic.NonNegativeInt = 0  # m

    @pydantic.computed_field
    @property
    def total(self) -> int:
        """The total number of events (old + new + fail).

        Note: The `skip` is not included in the total number of events.
        """
        return sum([self.old, self.new, self.fail])


class OldNewRecorder4Confidence(OurBaseModel, RecorderItemBase):
    # Per-cluster event hit spectrum and prefix/batch state. All new fields
    # have safe defaults so legacy `recorder.json` files reload seamlessly.
    hits: dict[str, pydantic.NonNegativeInt] = pydantic.Field(
        default_factory=dict
    )
    # Outward activation barriers (eV) per discovered event for TAW filtering
    hit_barriers: dict[str, float] = pydantic.Field(default_factory=dict)
    min_ea: float | None = None
    high_barrier: pydantic.NonNegativeInt = 0
    high_barrier_buffered: pydantic.NonNegativeInt = 0
    early_old: pydantic.NonNegativeInt = 0
    pre_vib_old: pydantic.NonNegativeInt = 0
    pre_ts_vib_old: pydantic.NonNegativeInt = 0
    batch_new_counts: list[pydantic.NonNegativeInt] = pydantic.Field(
        default_factory=list
    )
    last_batch_new_total: pydantic.NonNegativeInt = 0
    continuous_zero_new_batches: pydantic.NonNegativeInt = 0
    next_dir_id: pydantic.NonNegativeInt = 0
    ip_sps_disabled: bool = False
    ip_sps_audit_total: pydantic.NonNegativeInt = 0
    ip_sps_audit_false_pos: pydantic.NonNegativeInt = 0
    pre_ts_vib_disabled: bool = False
    pre_ts_vib_audit_total: pydantic.NonNegativeInt = 0
    pre_ts_vib_audit_false_pos: pydantic.NonNegativeInt = 0

    @pydantic.computed_field
    @property
    @override
    def total(self) -> int:
        """Total attempted searches (old + new + fail + high_barrier)."""
        return sum([self.old, self.new, self.fail, self.high_barrier])

    def active_hits(
        self,
        taw_ev: float | None = None,
    ) -> dict[str, int]:
        """Return hits within the thermally accessible window (or all)."""
        if taw_ev is None or self.min_ea is None:
            return {k: int(v) for k, v in self.hits.items() if int(v) > 0}
        cutoff = float(self.min_ea) + float(taw_ev)
        out: dict[str, int] = {}
        for k, v in self.hits.items():
            if int(v) <= 0:
                continue
            ea = self.hit_barriers.get(k)
            if ea is None or float(ea) <= cutoff + 1e-12:
                out[k] = int(v)
        return out

    def min_hit_count(self, taw_ev: float | None = None) -> int:
        """Return the minimum hit count among active events on this cluster."""
        active = self.active_hits(taw_ev)
        return min(active.values()) if active else 0

    @pydantic.validate_call
    def get_williams_confidence(
        self,
        min_found: pydantic.NonNegativeInt,
        *,
        taw_ev: float | None = None,
    ) -> Annotated[float, pydantic.Field(ge=0.5, le=1.0)]:
        """The Williams confidence formula.

        Uses successful searches in the active window as denominator so
        convergence failures and out-of-window barriers do not distort
        confidence.
        """
        m = self.continuous_nonnew
        if taw_ev is not None and self.hits:
            n_success = sum(self.active_hits(taw_ev).values())
        else:
            n_success = self.old + self.new
        # No successful search recorded yet: report the lower bound instead of
        # raising ZeroDivisionError.
        factor = min_found / n_success if n_success > 0 else 0.0
        factor2 = 1 / (1 + factor)
        value = 1 / (1 + factor2**m)
        return value

    @pydantic.validate_call
    def exploration_can_be_finished(
        self,
        confidence: pydantic.PositiveFloat = 5,
        min_found: pydantic.NonNegativeInt | None = None,
        *,
        taw_ev: float | None = None,
    ) -> pydantic.StrictBool:
        if confidence <= 0:
            raise KeyError("The confidence must be positive.")
        elif confidence < 1:
            # Use Williams formula; prefer per-cluster hit spectrum when present
            if self.hits:
                eff_min = self.min_hit_count(taw_ev=taw_ev)
            else:
                assert min_found is not None, (
                    "min_found must be provided for Williams"
                    + " formula (i.e. confidence < 1)."
                )
                eff_min = min_found
            value = self.get_williams_confidence(eff_min, taw_ev=taw_ev)
        else:
            # Use Xu-Henkelman formula
            value = self.continuous_old

        return value > confidence

    @override
    def _string(self) -> str:  # type: ignore
        return ",".join(
            [
                f"{self.old}o",
                f"{self.new}n",
                f"{self.fail}f",
                f"{self.skip}s",
                f"{self.continuous_old}Nr",
                f"{self.continuous_nonnew}M",
                f"{self.total}Tot",
            ]
        )

    def found_skip(self) -> None:
        self.skip += 1

    def found_new(self) -> None:
        self.continuous_nonnew = 0
        self.continuous_old = 0
        self.new += 1

    def found_old(self) -> None:
        self.continuous_nonnew += 1
        self.continuous_old += 1
        self.old += 1

    def found_fail(self) -> None:
        # Convergence failure is missing information, not evidence of
        # completeness: reset consecutive-old streak and do not inflate `m`.
        self.continuous_old = 0
        self.fail += 1

    def record_high_barrier(self, *, buffered: bool = False) -> None:
        """Record an out-of-TAW high-barrier search without resetting streaks.

        Counts toward ``total`` (so ``maxtry`` remains bounded) while neither
        resetting nor artificially inflating ``continuous_old`` /
        ``continuous_nonnew``.
        """
        self.high_barrier += 1
        if buffered:
            self.high_barrier_buffered += 1

    def record_hit(
        self,
        event_hash: str,
        *,
        early: bool = False,
        pre_vib: bool = False,
        pre_ts_vib: bool = False,
        ea_ev: float | None = None,
        taw_ev: float | None = None,
        buffer_ev: float = 0.0,
    ) -> Literal["new", "old", "high_barrier", "high_barrier_buffered"]:
        """Record one hit of ``event_hash`` in this cluster's hit spectrum."""
        eff_ea = ea_ev
        if eff_ea is None:
            eff_ea = self.hit_barriers.get(event_hash)
        elif math.isfinite(eff_ea):
            prev_b = self.hit_barriers.get(event_hash)
            if prev_b is None or float(eff_ea) < prev_b:
                self.hit_barriers[event_hash] = float(eff_ea)
            if self.min_ea is None or float(eff_ea) < self.min_ea:
                self.min_ea = float(eff_ea)

        if (
            taw_ev is not None
            and self.min_ea is not None
            and eff_ea is not None
            and math.isfinite(eff_ea)
        ):
            cutoff = float(self.min_ea) + float(taw_ev)
            if float(eff_ea) > cutoff + 1e-12:
                in_buf = float(eff_ea) <= cutoff + max(0.0, float(buffer_ev))
                self.record_high_barrier(buffered=in_buf)
                return "high_barrier_buffered" if in_buf else "high_barrier"

        prev = int(self.hits.get(event_hash, 0))
        self.hits[event_hash] = prev + 1
        if prev == 0:
            self.found_new()
            return "new"
        self.found_old()
        if early:
            self.early_old += 1
        if pre_vib:
            self.pre_vib_old += 1
        if pre_ts_vib:
            self.pre_ts_vib_old += 1
        return "old"

    def record_batch_summary(self, new_in_batch: int) -> None:
        """Record the number of cluster-new events found in one full batch."""
        count = max(0, int(new_in_batch))
        self.batch_new_counts.append(count)
        if count == 0:
            self.continuous_zero_new_batches += 1
        else:
            self.continuous_zero_new_batches = 0

    def close_batch(self) -> int:
        """Close the current batch using ``new`` delta since previous batch."""
        new_in_batch = max(0, int(self.new) - int(self.last_batch_new_total))
        self.last_batch_new_total = int(self.new)
        self.record_batch_summary(new_in_batch)
        return new_in_batch

    def record_ip_sps_audit(self, *, is_false_positive: bool) -> bool:
        """Record one IP-SPS audit check; disable IP-SPS if FP rate > 2%."""
        self.ip_sps_audit_total += 1
        if is_false_positive:
            self.ip_sps_audit_false_pos += 1
        if (
            self.ip_sps_audit_false_pos > 0
            and (self.ip_sps_audit_false_pos / self.ip_sps_audit_total) > 0.02
        ):
            self.ip_sps_disabled = True
        return self.ip_sps_disabled

    def record_pre_ts_vib_audit(self, *, is_false_positive: bool) -> bool:
        """Record one pre-TS-vib audit check; disable if FP rate > 2%."""
        self.pre_ts_vib_audit_total += 1
        if is_false_positive:
            self.pre_ts_vib_audit_false_pos += 1
        if (
            self.pre_ts_vib_audit_false_pos > 0
            and (self.pre_ts_vib_audit_false_pos / self.pre_ts_vib_audit_total)
            > 0.02
        ):
            self.pre_ts_vib_disabled = True
        return self.pre_ts_vib_disabled


class RecorderInfo(RecorderItemBase):
    create_at: datetime = pydantic.Field(default_factory=lambda: datetime.now())
    confidence: Annotated[float, pydantic.Field(ge=0.5, le=1.0)]
    for_cluster: str = pydantic.Field(default="")
    for_system: str = pydantic.Field(default="")
    for_gas: str = pydantic.Field(default="")

    @classmethod
    def from_oldnew(
        cls,
        oldnew: OldNewRecorder4Confidence,
        min_found: pydantic.NonNegativeInt,
        *,
        for_cluster: str = "",
        for_system: str = "",
        for_gas: str = "",
    ) -> Self:
        return cls(
            old=oldnew.old,
            new=oldnew.new,
            fail=oldnew.fail,
            skip=oldnew.skip,
            continuous_old=oldnew.continuous_old,
            continuous_nonnew=oldnew.continuous_nonnew,
            confidence=oldnew.get_williams_confidence(min_found),
            for_cluster=for_cluster,
            for_system=for_system,
            for_gas=for_gas,
        )

    @classmethod
    def get_csv_title(cls) -> str:
        msg = "old,new,fail,total,skip,continuous_old,continuous_nonnew"
        return f"{msg},confidence,for_cluster,for_system,for_gas,create_at"

    def to_csv_line(self) -> str:
        msg = f"{self.old},{self.new},{self.fail},{self.total},"
        msg += f"{self.skip},{self.continuous_old},{self.continuous_nonnew},"
        msg += f"{self.confidence},{self.for_cluster},{self.for_system}"
        create_at = self.create_at.strftime("%Y-%m-%d %H:%M:%S.%f")
        return f"{msg},{self.for_gas},{create_at}"


class RecorderBase(OurBaseModel):
    cluster: dict[str, OldNewRecorder4Confidence] = pydantic.Field(
        default_factory=lambda: defaultdict(OldNewRecorder4Confidence)
    )
    adsorption: Any
    bulk: Any

    @override
    def _string(self) -> str:  # type: ignore
        return (
            f"{len(self.cluster)} cluster(dimer) "
            + f"& {len(self.adsorption)} adsorption "
            + f"& {len(self.bulk)} bulk "
            + "have been explored"
        )

    @abstractmethod
    def clear(self) -> None:
        self.cluster.clear()


class Recorder(RecorderBase):
    adsorption: set[str] = pydantic.Field(default_factory=set)
    bulk: set[str] = pydantic.Field(default_factory=set)
    adsorption_stats: dict[str, OldNewRecorder4Confidence] = pydantic.Field(
        default_factory=lambda: defaultdict(OldNewRecorder4Confidence)
    )
    bulk_stats: dict[str, OldNewRecorder4Confidence] = pydantic.Field(
        default_factory=lambda: defaultdict(OldNewRecorder4Confidence)
    )

    @override
    def clear(self) -> None:
        self.adsorption.clear()
        self.bulk.clear()
        self.adsorption_stats.clear()
        self.bulk_stats.clear()
        super().clear()


class RecorderV2(RecorderBase):
    adsorption: dict[tuple[str, str], set[str]] = defaultdict(set)
    bulk: dict[str, set[str]] = defaultdict(set)

    @override
    def clear(self) -> None:
        self.adsorption.clear()
        self.bulk.clear()
        super().clear()

    def exploration_can_be_finished(
        self,
        cluster_key: str,
        *args,
        other_cluster_key: str | None = None,
        adsorption_gas_key: str | None = None,
        confidence: pydantic.PositiveFloat = 5.0,
        min_found: pydantic.NonNegativeInt | None = None,
        **kwargs,
    ) -> bool:
        if adsorption_gas_key is not None:
            assert other_cluster_key is not None, (
                "The `other_cluster_key` must be not None"  #
                " when `adsorption_gas_key` is provided."
            )
            return self.__explore_adsorption_can_be_finished(
                cluster_key=cluster_key,
                gas_key=adsorption_gas_key,
                initial_try_key=other_cluster_key,
            )
        elif other_cluster_key is not None:
            return self.__explore_bulk_can_be_finished(
                cluster_key=cluster_key,
                other_cluster_key=other_cluster_key,
            )
        else:
            return self.__explore_cluster_can_be_finished(
                cluster_key=cluster_key,
                confidence=confidence,
                min_found=min_found,
            )

    def __explore_adsorption_can_be_finished(
        self,
        gas_key: str,
        cluster_key: str,
        initial_try_key: str,
    ) -> bool:
        if (cluster_key, gas_key) not in self.adsorption:
            self.adsorption[(cluster_key, gas_key)] = set()
        return initial_try_key in self.adsorption[(cluster_key, gas_key)]

    def __explore_bulk_can_be_finished(
        self,
        cluster_key: str,
        other_cluster_key: str,
    ) -> bool:
        if cluster_key not in self.bulk:
            self.bulk[cluster_key] = set()
        return other_cluster_key in self.bulk[cluster_key]

    def __explore_cluster_can_be_finished(
        self,
        cluster_key: str,
        confidence: pydantic.PositiveFloat,
        min_found: pydantic.NonNegativeInt | None = None,
    ) -> bool:
        if cluster_key not in self.cluster:
            self.cluster[cluster_key] = OldNewRecorder4Confidence()
        return self.cluster[cluster_key].exploration_can_be_finished(
            confidence=confidence,
            min_found=min_found,
        )


if __name__ == "__main__":
    from io import StringIO
    from pathlib import Path

    import pandas as pd

    obj = Recorder()
    obj.adsorption.add("fdsafs")
    obj.cluster["fdsafs"].new += 1
    obj.cluster["fdsafs"].new += 1
    print(obj)
    print(repr(obj))
    obj.write_json(Path("a.json"))

    io = StringIO()
    io.write(RecorderInfo.get_csv_title() + "\n")
    a = RecorderInfo(confidence=0.6)
    io.write(RecorderInfo(confidence=0.5).to_csv_line() + "\n")
    io.write(RecorderInfo(confidence=0.5).to_csv_line() + "\n")
    io.write(a.to_csv_line() + "\n")

    s = io.getvalue()
    print(s)
    df = pd.read_csv(StringIO(s))
    print("df:")
    print(df)
    print(df.sort_values(by="create_at", ascending=True))
