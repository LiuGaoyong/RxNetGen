from collections import defaultdict
from collections.abc import Mapping
import dataclasses as dc
import types
from pathlib import Path
from typing import Any, Self, Union, get_args, get_origin, override

import numpy as np
import pandas as pd
from pydantic import BaseModel, NonNegativeFloat, PrivateAttr, model_validator

from graphatoms.base import OurBaseModel
from rxnetgen.config import Config, EventConfig
from rxnetgen.network._superbasin import ChannelRate
from rxnetgen.reaction import EventBase, EventInfo
from graphatoms.system.bonds import count_distinct_sites
from graphatoms.utils.bytestool import atomic_write

__all__ = ["MetaData"]


def _is_list_of_optional_str(annotation: Any) -> bool:
    """Whether the annotation is ``list[str | None]``."""
    if get_origin(annotation) is not list:
        return False
    element = get_args(annotation)[0]
    if get_origin(element) not in (Union, types.UnionType):
        return False
    return set(get_args(element)) == {str, type(None)}


def _missing_to_none(value: Any) -> Any:
    """Convert a missing value marker of pandas to ``None``."""
    if value is None or value is pd.NA:
        return None
    if isinstance(value, float) and np.isnan(value):
        return None
    return value


def _canonical_gas_key(name: str) -> str:
    """Resolve a gas identifier or legacy SMILES alias to its metadata key."""
    from graphatoms.system import Gas

    try:
        return Gas.from_name(name_or_smiles=name).get_key_for_metadata()
    except Exception:
        return name


class _MetaDataBasic(OurBaseModel, EventConfig):
    gas_sticking: dict[str, NonNegativeFloat] = {}

    @classmethod
    def from_config(cls, config: Config | EventConfig) -> Self:
        ev_cfg: Any = config.event if isinstance(config, Config) else config
        if isinstance(ev_cfg, dict):
            data = ev_cfg
        elif isinstance(ev_cfg, _MetaDataBasic):
            data = ev_cfg.to_dict()
        elif isinstance(ev_cfg, EventConfig):
            data = dc.asdict(ev_cfg)
        else:
            data = dict(ev_cfg)
        return cls(**data)

    def check_consistency(
        self,
        config: EventConfig | Self,
        exclude_keys: set[str] | None = None,
    ) -> None:
        if exclude_keys is None:
            exclude_keys = {"db_format"}
        msg = r"The keys of {} must be the same as input, "
        msg += r"but we got {}(from self) and {}(from input)"
        for k in type(self).model_fields:
            if k in exclude_keys:
                continue
            v1 = getattr(self, k)
            v2 = getattr(config, k)
            if not isinstance(v1, dict):
                if isinstance(v1, (str, bool)) or isinstance(v2, (str, bool)):
                    same = v1 == v2
                else:
                    same = v1 == v2 or bool(np.isclose(v1, v2))
                assert same, msg.format(k, v1, v2)
            else:
                v2_by_canon = (
                    {_canonical_gas_key(k2): v2[k2] for k2 in v2}
                    if k == "gas_sticking"
                    else {}
                )
                for kk, vv1 in v1.items():
                    if kk in v2:
                        vv2 = v2[kk]
                    elif k == "gas_sticking":
                        ck = _canonical_gas_key(kk)
                        assert ck in v2_by_canon, msg.format(
                            k + "." + kk, vv1, None
                        )
                        vv2 = v2_by_canon[ck]
                    else:
                        raise AssertionError(
                            msg.format(k + "." + kk, vv1, None)
                        )
                    assert vv1 == vv2 or np.isclose(vv1, vv2), msg.format(
                        k + "." + kk, vv1, vv2
                    )

    @override
    def _string(self) -> str:
        return ", ".join([f"{k}={v}" for k, v in self.model_dump().items()])


class _MetaDataTable(BaseModel):
    key_rxn: list[str] = []
    key_r: list[str] = []
    key_g: list[str | None] = []
    key_t: list[str | None] = []
    key_p: list[str] = []
    Ea_forword: list[float] = []
    rate_forword: list[float] = []
    rate_reversed: list[float] = []
    Ea_reversed: list[float] = []
    for_cluster: list[str] = []
    for_system: list[str] = []
    count: list[int] = []
    dE: list[float] = []
    _key_index: dict[str, int] | None = PrivateAttr(default=None)
    _cluster_rows: dict[str, list[int]] | None = PrivateAttr(default=None)
    _system_rows: dict[str, list[int]] | None = PrivateAttr(default=None)
    _indexed_len: int = PrivateAttr(default=0)

    @model_validator(mode="before")
    @classmethod
    def __check(cls, data: Any) -> Any:
        msg = "The fields of EventInfo must be in the metadata table."
        a = set(EventInfo.model_fields)
        b = set(cls.model_fields)
        assert a <= b, msg
        return data

    def __to_dict(self) -> dict[str, list[str | float | None]]:
        result: dict[str, list[str | float | None]] = self.model_dump()
        assert len(set(len(v) for v in result.values())) == 1
        return result

    def __len__(self) -> int:
        self._check_length_same()
        return len(self.key_rxn)

    def index_of(self, key: str) -> int:
        """Return the row of `key` (raises ValueError like `list.index`).

        Rows are only ever appended, so a cached key -> row dict is rebuilt
        only when its size no longer matches `key_rxn`.
        """
        idx = self.__key_index()
        if key not in idx:
            raise ValueError(f"{key!r} is not in the metadata table")
        return idx[key]

    def contains(self, key: str) -> bool:
        """Return whether `key` is a row of the table."""
        return key in self.__key_index()

    def __key_index(self) -> dict[str, int]:
        self._ensure_indexes()
        assert self._key_index is not None
        return self._key_index

    def _ensure_indexes(self) -> None:
        keys = self.key_rxn
        n = len(keys)
        cache = self._key_index
        c_rows = self._cluster_rows
        s_rows = self._system_rows
        if (
            cache is None
            or c_rows is None
            or s_rows is None
            or self._indexed_len > n
            or (
                self._indexed_len > 0
                and cache.get(keys[self._indexed_len - 1])
                != self._indexed_len - 1
            )
        ):
            cache = {}
            c_rows = defaultdict(list)
            s_rows = defaultdict(list)
            for i, k in enumerate(keys):
                cache.setdefault(k, i)
                c_rows[self.for_cluster[i]].append(i)
                s_rows[self.for_system[i]].append(i)
            self._key_index = cache
            self._cluster_rows = c_rows
            self._system_rows = s_rows
            self._indexed_len = n if len(cache) == n else 0
            return
        if self._indexed_len < n:
            for i in range(self._indexed_len, n):
                cache.setdefault(keys[i], i)
                c_rows[self.for_cluster[i]].append(i)
                s_rows[self.for_system[i]].append(i)
            self._indexed_len = n if len(cache) == n else 0

    def _check_length_same(self) -> None:
        msg = "The length of each field must be the same."
        assert len(self.key_r) == len(self.key_rxn), msg
        assert len(self.key_g) == len(self.key_rxn), msg
        assert len(self.key_t) == len(self.key_rxn), msg
        assert len(self.key_p) == len(self.key_rxn), msg
        assert len(self.Ea_forword) == len(self.key_rxn), msg
        assert len(self.rate_forword) == len(self.key_rxn), msg
        assert len(self.rate_reversed) == len(self.key_rxn), msg
        assert len(self.Ea_reversed) == len(self.key_rxn), msg
        assert len(self.for_cluster) == len(self.key_rxn), msg
        assert len(self.for_system) == len(self.key_rxn), msg
        assert len(self.count) == len(self.key_rxn), msg
        assert len(self.dE) == len(self.key_rxn), msg

    @property
    def dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(self.__to_dict())

    @classmethod
    def from_dataframe(cls, df: pd.DataFrame) -> Self:
        """Create the table from a DataFrame.

        Note:
            Since pandas 3.0, a string column containing missing values is
            read back as the new default string dtype (``str``), whose
            missing value marker is ``numpy.nan`` instead of ``None``.
            Such ``nan`` values are rejected by the ``str | None`` fields,
            so they are converted back to ``None`` here.
        """
        data: dict[str, list[Any]] = {}
        for k in df.columns:
            values: list[Any] = df[k].to_list()
            field = cls.model_fields.get(k)
            if field is not None and _is_list_of_optional_str(field.annotation):
                values = [_missing_to_none(v) for v in values]
            data[k] = values
        return cls(**data)

    def merge(self, other: Self, idxs: list[int] | None = None) -> None:
        if idxs is None:
            idxs = list(range(len(other)))
        for i in idxs:
            k = other.key_rxn[i]
            if not self.contains(k):
                self.key_rxn.append(k)
                self.key_r.append(other.key_r[i])
                self.key_g.append(other.key_g[i])
                self.key_t.append(other.key_t[i])
                self.key_p.append(other.key_p[i])
                self.Ea_forword.append(other.Ea_forword[i])
                self.rate_forword.append(other.rate_forword[i])
                self.rate_reversed.append(other.rate_reversed[i])
                self.Ea_reversed.append(other.Ea_reversed[i])
                self.for_cluster.append(other.for_cluster[i])
                self.for_system.append(other.for_system[i])
                self.count.append(other.count[i])
                self.dE.append(other.dE[i])
            else:
                idx = self.index_of(k)
                self.count[idx] += other.count[i]
                print(
                    f"Find duplicate key: {k}\n"
                    f"  dE:   (old={self.dE[idx]},new={other.dE[i]})\n"
                    f"  Ea:   (old={self.Ea_forword[idx]},"
                    f"new={other.Ea_forword[i]})\n"
                    f"  key_r:(old={self.key_r[idx]},new={other.key_r[i]})\n"
                    f"  key_g:(old={self.key_g[idx]},new={other.key_g[i]})\n"
                    f"  key_t:(old={self.key_t[idx]},new={other.key_t[i]})\n"
                    f"  key_p:(old={self.key_p[idx]},new={other.key_p[i]})\n",
                    flush=True,
                )

    def get_minconut_for(
        self,
        *,
        cluster_key: str | None = None,
        system_key: str | None = None,
        gas_key: str | None = None,
        include_gas: bool = False,
        **kwargs,
    ) -> int:
        def _gas_matches(stored_gas: str | None) -> bool:
            if gas_key is not None:
                return stored_gas == gas_key
            return True if include_gas else stored_gas is None

        self._ensure_indexes()
        if cluster_key is not None and self._cluster_rows is not None:
            row_idxs = self._cluster_rows.get(cluster_key, ())
            counts = [
                self.count[i] for i in row_idxs if _gas_matches(self.key_g[i])
            ]
        elif system_key is not None and self._system_rows is not None:
            row_idxs = self._system_rows.get(system_key, ())
            counts = [
                self.count[i] for i in row_idxs if _gas_matches(self.key_g[i])
            ]
        else:
            counts = [
                self.count[i]
                for i in range(len(self.count))
                if _gas_matches(self.key_g[i])
            ]
        return min(counts) if counts else 0


class MetaData(BaseModel):
    basic: _MetaDataBasic = _MetaDataBasic()
    table: _MetaDataTable = _MetaDataTable()
    _table_dirty: bool = PrivateAttr(default=True)
    _last_basic_json: str | None = PrivateAttr(default=None)

    def mark_dirty(self) -> None:
        self._table_dirty = True

    def persistence(
        self,
        path: Path | str,
        *,
        only_if_dirty: bool = False,
    ) -> None:
        p_dir = Path(path)
        basic_file = p_dir / "metadata-basic.json"
        table_file = p_dir / "metadata-table.feather"
        basic_json = self.basic.model_dump_json(indent=4)
        if (
            not only_if_dirty
            or not basic_file.exists()
            or basic_json != self._last_basic_json
        ):
            self.basic.write_json(basic_file)
            self._last_basic_json = basic_json
        if not only_if_dirty or self._table_dirty or not table_file.exists():
            atomic_write(
                table_file,
                writer=lambda p: self.table.dataframe.to_feather(p),
            )
            self._table_dirty = False

    @classmethod
    def from_storage(cls, path: Path | str) -> Self:
        Path(path).mkdir(parents=True, exist_ok=True)
        basic = _MetaDataBasic.read_json(Path(path) / "metadata-basic.json")
        df = pd.read_feather(Path(path) / "metadata-table.feather")
        table = _MetaDataTable.from_dataframe(df)
        inst = cls(basic=basic, table=table)
        inst._table_dirty = False
        inst._last_basic_json = basic.model_dump_json(indent=4)
        return inst

    def __len__(self) -> int:
        return self.table.__len__()

    def bkl_solver(
        self,
        matching_dct: Mapping[tuple[str, bool], np.ndarray | int],
        *args,
        env_pressure: dict[str, float] | None = None,
        nmatched_override: Mapping[tuple[str, bool], int] | None = None,
        nmatched_dct: Mapping[tuple[str, bool], int] | None = None,
        rate_overrides: Mapping[tuple[str, bool], float] | None = None,
        rng: np.random.Generator | None = None,
        **kwargs,
    ) -> tuple[pd.DataFrame, str, bool, float, float]:
        """Solve the BKL equation to select the reaction.

        Args:
            matching_dct: The dictionary of the matching results.
                (rxn_key, is_forward) -> the matched np.ndarray
            env_pressure: Optional gas pressure map (Pa) keyed by gas hash.
            nmatched_override: Optional per-``(rxn_key, is_forward)`` site
                multiplicity overrides (used by full-graph isomorphism reuse
                to count distinct reactive sites rather than automorphisms).
            rate_overrides: Optional per-``(rxn_key, is_forward)`` effective
                rate overrides (1/s, already including pressure if applicable),
                used by local recycling and superbasin scaling.
            rng: Optional numpy ``Generator`` for reproducible sampling.

        Returns:
            1. The dataframe of the matching results.
            2. The key of the selected reaction.
            3. Whether the reaction is forward.
            4. The time increment.
            5. The total rate of the selected reaction.
        """
        if env_pressure is None:
            env_pressure = {}
        eff_counts = (
            nmatched_dct if nmatched_dct is not None else nmatched_override
        )
        lst: list[tuple[str, bool, int, float]] = []
        names = ["rxn_key", "is_forward", "nmatched", "rate"]
        for (rxn_key, is_forward), single_match_res in matching_dct.items():
            i: int = self.table.index_of(rxn_key)
            # Eliminate the overestimation caused by permutation symmetry.
            if eff_counts is not None and (rxn_key, is_forward) in eff_counts:
                nmatched = int(eff_counts[(rxn_key, is_forward)])
            elif isinstance(single_match_res, int | np.integer):
                nmatched = int(single_match_res)
            else:
                nmatched = count_distinct_sites(single_match_res)
            if (
                rate_overrides is not None
                and (rxn_key, is_forward) in rate_overrides
            ):
                rate = float(rate_overrides[(rxn_key, is_forward)])
            elif is_forward:
                rate = float(self.table.rate_forword[i])
                key_g = self.table.key_g[i]
                if key_g is not None:
                    rate *= float(env_pressure.get(key_g, 0.0))
            else:
                rate = float(self.table.rate_reversed[i])
            lst.append((rxn_key, is_forward, nmatched, rate))
        df = pd.DataFrame(lst, columns=names)

        rates = df["rate"].to_numpy(dtype=float) * df["nmatched"].to_numpy(
            dtype=float
        )
        if not bool(np.all(np.isfinite(rates))):
            raise ValueError("All BKL channel rates must be finite.")
        if bool(np.any(rates < 0.0)):
            raise ValueError("All BKL channel rates must be non-negative.")
        pos_idx = np.flatnonzero(rates > 0.0)
        if pos_idx.size == 0:
            raise ValueError("The sum of rates must be positive.")
        pos_rates = rates[pos_idx]
        k_tot = float(np.sum(pos_rates))
        if not np.isfinite(k_tot) or k_tot <= 0.0:
            raise ValueError("The sum of rates must be positive.")

        # Two independent uniform random numbers in [0, 1).
        rho1, rho2 = np.random.random(2) if rng is None else rng.random(2)

        # Restrict selection strictly to positive-rate channels with
        # side="right" so rho1 == 0.0 never picks a zero-rate channel.
        pick_pos = int(
            min(
                np.searchsorted(
                    np.cumsum(pos_rates), float(rho1) * k_tot, side="right"
                ),
                len(pos_rates) - 1,
            )
        )
        index = int(pos_idx[pick_pos])

        # Time increment: -ln(u) / k_tot with u = 1 - rho2 in (0, 1].
        u_time = max(1.0 - float(rho2), float(np.finfo(float).tiny))
        dt = float(-np.log(u_time) / k_tot)

        rxn_key = str(df["rxn_key"].iloc[index])
        is_forward = bool(df["is_forward"].iloc[index])
        return df, rxn_key, is_forward, dt, k_tot

    def build_channels(
        self,
        matching_dct: Mapping[tuple[str, bool], np.ndarray | int],
        *,
        nmatched_override: Mapping[tuple[str, bool], int] | None = None,
        nmatched_dct: Mapping[tuple[str, bool], int] | None = None,
    ) -> list[ChannelRate]:
        """Build :class:`ChannelRate` entries matching :meth:`bkl_solver`."""
        eff_counts = (
            nmatched_dct if nmatched_dct is not None else nmatched_override
        )
        channels: list[ChannelRate] = []
        for (rxn_key, is_forward), single_match_res in matching_dct.items():
            i = self.table.index_of(rxn_key)
            if eff_counts is not None and (rxn_key, is_forward) in eff_counts:
                nmatched = int(eff_counts[(rxn_key, is_forward)])
            elif isinstance(single_match_res, int | np.integer):
                nmatched = int(single_match_res)
            else:
                nmatched = count_distinct_sites(single_match_res)
            key_g = self.table.key_g[i]
            base_rate = float(
                self.table.rate_forword[i]
                if is_forward
                else self.table.rate_reversed[i]
            )
            channels.append(
                ChannelRate(
                    rxn_key=rxn_key,
                    is_forward=bool(is_forward),
                    nmatched=int(nmatched),
                    base_rate=base_rate,
                    has_gas=key_g is not None,
                    gas_key=key_g,
                )
            )
        return channels

    def rxn_count_add_one(self, value: EventBase | str) -> None:
        """Add the count of the reaction with the hash value.

        Note:
            This typically means a previously discovered reaction
            (i.e. old event) was encountered during exploration.
        """
        if isinstance(value, EventBase):
            value = value.hash
        index = self.table.index_of(value)
        self.table.count[index] += 1
        self._table_dirty = True

    def read(self, value: str | int) -> EventInfo:
        """Read the event metadata from the Table.

        Returns:
            EventBase: The event metadata.
        """
        if isinstance(value, int):
            assert 0 <= value < len(self.table), (
                "The index must be between 0 and the "
                + "number of events in the metadata table."
            )
            index = int(value)
        elif isinstance(value, str):
            index = self.table.index_of(value)
        else:
            raise ValueError(f"Unknown event type: {type(value)}")
        return EventInfo(
            key_rxn=self.table.key_rxn[index],
            key_r=self.table.key_r[index],
            key_g=self.table.key_g[index],
            key_t=self.table.key_t[index],
            key_p=self.table.key_p[index],
            Ea_forword=self.table.Ea_forword[index],
            rate_forword=self.table.rate_forword[index],
            rate_reversed=self.table.rate_reversed[index],
            Ea_reversed=self.table.Ea_reversed[index],
            for_cluster=self.table.for_cluster[index],
            for_system=self.table.for_system[index],
            dE=self.table.dE[index],
        )

    def has(self, event: EventBase | str) -> bool:
        """Check if the event is in the Table.

        Returns:
            bool: True if the event is in the Table, False otherwise.
        """
        if isinstance(event, str):
            return self.table.contains(event)
        elif isinstance(event, EventBase):
            return self.table.contains(event.hash)
        else:
            raise ValueError(f"Unknown event type: {type(event)}")

    def write(
        self,
        event: EventBase,
        for_cluster: str,
        for_system: str,
        *,
        key_override: str | None = None,
    ) -> None:
        """Write the event metadata to the Table."""
        eff_key = str(key_override) if key_override is not None else event.hash
        if not self.table.contains(eff_key):
            reversed_event = event.reversed
            if reversed_event.hash != event.hash:
                raise ValueError(
                    "The hash of the reversed event must "
                    + "be the same as the original event."
                    + " Please contact the developer."
                )
            temperature = float(self.basic.temperature)
            fqmin = float(getattr(self.basic, "min_frequency", 30.0))
            info = EventInfo.from_event(
                event=event,
                for_system=for_system,
                for_cluster=for_cluster,
                temperature=temperature,
                fqmin=fqmin,
                prefactor_mode=str(
                    getattr(self.basic, "prefactor_mode", "harmonic_tst")
                ),
                default_prefactor=float(
                    getattr(self.basic, "default_prefactor", 1e13)
                ),
                tunneling_mode=str(
                    getattr(self.basic, "tunneling_mode", "none")
                ),
            )
            if key_override is not None:
                info = info.model_copy(update={"key_rxn": eff_key})
            self.table.count.append(1)
            for k, v in info.to_dict().items():
                lst: list = getattr(self.table, k)
                lst.append(v)
            self._table_dirty = True
            self.table._ensure_indexes()
            try:
                self.table._check_length_same()
            except AssertionError as e:
                raise ValueError(f"{e} Please contact the developer.") from e


if __name__ == "__main__":
    import dataclasses as dc
    from pprint import pprint

    df = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
    print(df)
    print({k: df[k].values for k in df.columns})

    meta = MetaData(basic=_MetaDataBasic(**dc.asdict(EventConfig())))
    pprint(meta)
    print(meta.basic)
    print("-----------------")
    print(meta.table.rate_reversed)

    Path("./zzz").mkdir(parents=True, exist_ok=True)
    meta.persistence(Path("./zzz"))
    meta2 = MetaData.from_storage(Path("./zzz"))
    pprint(meta2)
    print(meta2.basic)
    print("-----------------")
    print(meta2.table)
