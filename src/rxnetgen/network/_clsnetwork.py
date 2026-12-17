import json
import pickle
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Literal, Self, override

import numpy as np
from ase import Atoms

from rxnetgen.config import (
    Config,
    EventConfig,
    effective_simplified_threshold,
)
from rxnetgen.network._equivalence import (
    EquivalenceEntry,
    EquivalenceRegistry,
)
from rxnetgen.network._metadata import MetaData
from rxnetgen.network._metadata import (
    _MetaDataBasic as MetaDataBasic,
)
from rxnetgen.network._recorder import (
    OldNewRecorder4Confidence,
    Recorder,
    RecorderInfo,
)
from rxnetgen.network._scheduler import Scheduler
from rxnetgen.network._stopping import (
    CoverageStats,
    StoppingRule,
    compute_coverage_stats,
)
from rxnetgen.reaction import (
    Adsorption,
    ApplyPayload,
    Desorption,
    EventBase,
    EventInfo,
    Reaction,
)
from rxnetgen.network._attempt import (
    AttemptAuditRecord,
    AttemptKind,
    KnownEventFingerprint,
    compute_event_fingerprint,
)
from graphatoms.system import Cluster, Gas, SysGraph, System
from graphatoms.system.database import DatabaseABC, get_db
from graphatoms.utils.bytestool import atomic_write, atomic_write_text

__all__ = [
    "MetaData",
    "Recorder",
    "Scheduler",
    "ReactionNetwork",
]
NETWORK_PATH_PREFIX = "event"


class ReactionNetwork(Mapping[str, tuple[EventInfo, EventBase]]):
    DB_USE_POSITION_UUID_DICT: dict[str, bool] = {
        "ts": True,
        "minima": True,
        "cluster": False,
        "system": False,
        "gas": False,
    }

    def __init__(
        self,
        path: Path | str,
        *args,
        restart: bool = False,
        config: EventConfig | None = None,
        format: str | Literal["dir", "h5", "sqlite"] = "dir",
        remote_mode: bool = False,
        **kwargs,
    ) -> None:
        self.__path = path = Path(path)
        self.__remote_mode = remote_mode
        self.__path_exploration_recorder = path / "exploration.csv"
        self.__path_attempts = path / "attempts.jsonl"
        self.__path_journal = path / "journal.jsonl"
        self.__path_fingerprints = path / "fingerprints.json"
        self.__event_fingerprints: dict[str, KnownEventFingerprint] = {}
        self.__sysgraph_cache: dict[tuple[str, str, bool], SysGraph] = {}
        self.__sysgraph_cache_max: int = 8192
        self.__batch_io_depth: int = 0
        self.__buf_journal: list[str] = []
        self.__buf_attempts: list[str] = []
        self.__buf_exploration_csv: list[str] = []
        if restart:
            assert format in (
                "sqlite",
                "directory",
                "folder",
                "dir",
                "h5",
                "hdf5",
            ), f"The format of `{format}` is not supported for restart."
            assert self.__path.exists(), (
                f"The path `{self.__path}` does not exist."
                + " Please create it or use `restart=False`."
            )
            assert self.__path_exploration_recorder.exists(), (
                f"The path `{self.__path_exploration_recorder}` does not exist."
                + " Please create it or use `restart=False`."
            )
            self.__scheduler = Scheduler.read_npz(path / "scheduler.npz")
            self.__recorder = Recorder.read_json(path / "recorder.json")
            self.__metadata = MetaData.from_storage(path)
            # check equality between the basic metadata and the config
            if config is not None:
                self.__metadata.basic.check_consistency(config)
            self._load_fingerprints()
        else:
            assert not self.__path.exists(), (
                f"The path `{self.__path}` does exist."
                + " Please delete it or use `restart=True`."
            )
            self.__path.mkdir(parents=True, exist_ok=True)
            atomic_write_text(
                self.__path_exploration_recorder,
                RecorderInfo.get_csv_title() + "\n",
            )
            self.__recorder = Recorder()
            self.__scheduler = Scheduler()
            if config is not None:
                self.__metadata = MetaData(
                    basic=MetaDataBasic.from_config(config)
                )
            else:
                self.__metadata = MetaData()
        self.__format = format
        self.__equivalence = EquivalenceRegistry.read_json(
            path / "equivalence.json"
        )

        # initialize the databases
        (
            self.__db_ts,
            self.__db_minima,
            self.__db_cluster,
            self.__db_system,
            self.__db_gas,
        ) = [
            get_db(
                path=path,
                format=format,
                prefix=prefix,
                append=restart,
                use_positions_uuid=use_pos_uuid,
            )
            for prefix, use_pos_uuid in self.DB_USE_POSITION_UUID_DICT.items()
        ]
        assert isinstance(self.__db_ts, DatabaseABC)
        assert isinstance(self.__db_gas, DatabaseABC)
        assert isinstance(self.__db_minima, DatabaseABC)
        assert isinstance(self.__db_cluster, DatabaseABC)
        assert isinstance(self.__db_system, DatabaseABC)
        if restart and not remote_mode:
            self._replay_journal()

    @classmethod
    def from_config(
        cls,
        config: Config,
        *args,
        restart: bool | None = None,
        remote_retry_times: float = 2.0,
        remote_mode: bool = False,
        **kwargs,
    ) -> Self:  # type: ignore
        """Create a network from a config file."""
        if remote_mode is True:
            # When remote_mode is True, some files may not exist or in write.
            # We need to try to create the network again.
            err = None
            for _ in range(10):
                try:
                    return cls(
                        path=Path(config.outputs) / NETWORK_PATH_PREFIX,
                        restart=restart
                        if restart is not None
                        else config.restart,
                        format=config.event.db_format,
                        remote_mode=remote_mode,
                        config=config.event,
                        **kwargs,
                    )
                except Exception as e:
                    time.sleep(abs(remote_retry_times))
                    err = e
            if err is not None:
                raise RuntimeError(
                    f"Failed to create the network in remote mode. {err}"
                )
        else:
            return cls(
                path=Path(config.outputs) / NETWORK_PATH_PREFIX,
                restart=restart if restart is not None else config.restart,
                format=config.event.db_format,
                remote_mode=remote_mode,
                config=config.event,
                **kwargs,
            )

    @classmethod
    def merge(
        cls,
        *networks: Self,
        new_path: Path | str,
        new_format: str | Literal["dir", "h5", "sqlite"] = "dir",
        **kwargs,
    ) -> Self:
        """Merge the networks.

        Note: the recorder will be set empty.
        """
        if len(networks) <= 1:
            raise ValueError("At least two network is required.")
        result = cls(
            path=Path(new_path),
            restart=False,
            config=networks[0].metadata.basic,
            format=new_format,
        )
        result.metadata.basic.db_format = new_format
        # `result` only copies the basic metadata of networks[0]; its
        # databases and event table still have to be merged like the rest.
        for network in networks:
            try:
                network.metadata.basic.check_consistency(
                    result.metadata.basic,
                    exclude_keys={"db_format", "gas_sticking"},
                )
                for k, v in network.metadata.basic.gas_sticking.items():
                    if k not in result.metadata.basic.gas_sticking:
                        result.metadata.basic.gas_sticking[k] = v
                    else:
                        v0 = result.metadata.basic.gas_sticking[k]
                        assert v0 == v, (
                            f"Failed to merge the networks because the "
                            f"gas sticking of {k} is not the same as "
                            f"input. self={v0}, input={v}"
                        )
                    result.metadata.basic.gas_sticking[k] = v
            except Exception as e:
                raise ValueError(
                    f"Failed to merge the networks because "
                    f"of check consistency failed: {e}"
                )
            for k in cls.DB_USE_POSITION_UUID_DICT:
                db_res: DatabaseABC = getattr(result, f"db_{k}")
                db: DatabaseABC = getattr(network, f"db_{k}")
                # Keep the stored key: the event table refers to it, and a
                # key recomputed after an Atoms round trip can differ.
                for graph_key in db:
                    if graph_key not in db_res:
                        graph = SysGraph.from_ase(db[graph_key])
                        db_res._save(graph_key, graph)
            for i, rxn in enumerate(network.metadata.table.key_rxn):
                if rxn not in result.metadata.table.key_rxn:
                    key_r = network.metadata.table.key_r[i]
                    key_p = network.metadata.table.key_p[i]
                    key_g = network.metadata.table.key_g[i]
                    key_ts = network.metadata.table.key_t[i]
                    if key_r not in result.db_minima:
                        print(
                            f"Find invalid key: {rxn}\n"
                            f"  Missing key of reactant: {key_r}\n",
                            flush=True,
                        )
                        continue
                    elif key_g is not None and key_g not in result.db_gas:
                        print(
                            f"Find invalid key: {rxn}\n"
                            f"  Missing key of gas: {key_g}\n",
                            flush=True,
                        )
                        continue
                    elif key_ts is not None and key_ts not in result.db_ts:
                        print(
                            f"Find invalid key: {rxn}\n"
                            f"  Missing key of transition state: {key_ts}\n",
                            flush=True,
                        )
                        continue
                    elif key_p is not None and key_p not in result.db_minima:
                        print(
                            f"Find invalid key: {rxn}\n"
                            f"  Missing key of product: {key_p}\n",
                            flush=True,
                        )
                        continue
                result.metadata.table.merge(  # Output duplicate info
                    network.metadata.table, idxs=[i]
                )
            for k, entry in network.equivalence.clusters.items():
                existing = result.equivalence.clusters.get(k)
                if existing is None:
                    result.equivalence.clusters[k] = entry.model_copy()
                else:
                    result.equivalence.clusters[k] = EquivalenceEntry(
                        delta=min(existing.delta, entry.delta),
                        attempts=existing.attempts + entry.attempts,
                        failures=existing.failures + entry.failures,
                    )
            for k, entry in network.equivalence.events.items():
                existing = result.equivalence.events.get(k)
                if existing is None:
                    result.equivalence.events[k] = entry.model_copy()
                else:
                    result.equivalence.events[k] = EquivalenceEntry(
                        delta=min(existing.delta, entry.delta),
                        attempts=existing.attempts + entry.attempts,
                        failures=existing.failures + entry.failures,
                    )
        n = len(result.metadata.table.key_rxn)
        print(f"Merge networks({n} events) done.", flush=True)
        result.scheduler.clear()
        result.recorder.clear()
        result.persistence()
        return result

    @classmethod
    def reformat_message(cls, msg: str) -> str:
        return msg

    @override
    def __len__(self) -> int:
        return len(self.metadata.table.key_rxn)

    @override
    def __contains__(self, key: str) -> bool:  # type: ignore
        return key in self.metadata.table.key_rxn

    @override
    def __getitem__(self, key: str) -> tuple[EventInfo, EventBase]:
        return self.read_event(key)

    @override
    def __iter__(self) -> Iterator[str]:
        yield from self.metadata.table.key_rxn

    @property
    def path(self) -> Path:
        return self.__path

    @property
    def metadata(self) -> MetaData:
        if self.__remote_mode is True:
            raise RuntimeError(
                "the `metadata` property is not supported in remote mode."
            )
        return self.__metadata

    @property
    def scheduler(self) -> Scheduler:
        if self.__remote_mode is True:
            raise RuntimeError(
                "the `scheduler` property is not supported in remote mode."
            )
        return self.__scheduler

    @property
    def recorder(self) -> Recorder:
        if self.__remote_mode is True:
            raise RuntimeError(
                "the `recorder` property is not supported in remote mode."
            )
        return self.__recorder

    @property
    def db_system(self) -> DatabaseABC:
        if self.__remote_mode is True:
            raise RuntimeError(
                "the `db_system` property is not supported in remote mode."
            )
        return self.__db_system

    @property
    def db_cluster(self) -> DatabaseABC:
        if self.__remote_mode is True:
            raise RuntimeError(
                "the `db_cluster` property is not supported in remote mode."
            )
        return self.__db_cluster

    @property
    def db_minima(self) -> DatabaseABC:
        if self.__remote_mode is True:
            raise RuntimeError(
                "the `db_minima` property is not supported in remote mode."
            )
        return self.__db_minima

    @property
    def db_gas(self) -> DatabaseABC:
        if self.__remote_mode is True:
            raise RuntimeError(
                "the `db_gas` property is not supported in remote mode."
            )
        return self.__db_gas

    @property
    def db_ts(self) -> DatabaseABC:
        if self.__remote_mode is True:
            raise RuntimeError(
                "the `db_ts` property is not supported in remote mode."
            )
        return self.__db_ts

    def _load_fingerprints(self) -> None:
        """Load cached electronic energy fingerprints if present."""
        if not self.__path_fingerprints.exists():
            return
        try:
            raw = json.loads(self.__path_fingerprints.read_text())
        except Exception:
            return
        if not isinstance(raw, dict):
            return
        for key, item in raw.items():
            if not isinstance(item, dict):
                continue
            self.__event_fingerprints[str(key)] = KnownEventFingerprint(
                event_hash=str(key),
                dE_elec=item.get("dE_elec"),
                Ea_elec=item.get("Ea_elec"),
            )

    def _save_fingerprints(self) -> None:
        if not self.__event_fingerprints:
            return
        payload = {
            k: {"dE_elec": v.dE_elec, "Ea_elec": v.Ea_elec}
            for k, v in self.__event_fingerprints.items()
        }
        atomic_write_text(
            self.__path_fingerprints,
            json.dumps(payload),
        )

    def _get_recorder_bucket(
        self,
        kind: AttemptKind,
        key: str,
    ) -> OldNewRecorder4Confidence:
        if kind == "adsorption":
            return self.__recorder.adsorption_stats.setdefault(
                key,
                OldNewRecorder4Confidence(),
            )
        if kind == "bulk":
            return self.__recorder.bulk_stats.setdefault(
                key,
                OldNewRecorder4Confidence(),
            )
        return self.__recorder.cluster.setdefault(
            key,
            OldNewRecorder4Confidence(),
        )

    @contextmanager
    def batch_io(self) -> Iterator[None]:
        """Buffer append-only journal, audit & CSV writes and flush once.

        Re-entrant context manager used inside batched actor commits to turn
        dozens of per-item open/write/close syscalls into at most one write
        per append-only file per batch.
        """
        self.__batch_io_depth += 1
        try:
            yield
        finally:
            self.__batch_io_depth -= 1
            if self.__batch_io_depth == 0:
                self._flush_io_buffers()

    def _flush_io_buffers(self, *, discard_journal: bool = False) -> None:
        """Flush buffered append-only lines to disk in one open per file."""
        if discard_journal:
            self.__buf_journal.clear()
        if self.__remote_mode is True:
            self.__buf_journal.clear()
            self.__buf_attempts.clear()
            self.__buf_exploration_csv.clear()
            return
        if self.__buf_journal:
            with self.__path_journal.open("a", encoding="utf-8") as f:
                f.writelines(self.__buf_journal)
            self.__buf_journal.clear()
        if self.__buf_exploration_csv:
            with self.__path_exploration_recorder.open(
                "a", encoding="utf-8"
            ) as f:
                f.writelines(self.__buf_exploration_csv)
            self.__buf_exploration_csv.clear()
        if self.__buf_attempts:
            with self.__path_attempts.open("a", encoding="utf-8") as f:
                f.writelines(self.__buf_attempts)
            self.__buf_attempts.clear()

    def _append_journal(self, entry: dict[str, Any]) -> None:
        if self.__remote_mode is True:
            return
        line = json.dumps(entry, ensure_ascii=False) + "\n"
        if self.__batch_io_depth > 0:
            self.__buf_journal.append(line)
            return
        with self.__path_journal.open("a", encoding="utf-8") as f:
            f.write(line)

    def _replay_journal(self) -> None:
        """Replay uncompacted journal entries after an unclean shutdown."""
        if not self.__path_journal.exists():
            return
        replayed = 0
        with self.__path_journal.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError:
                    # Truncated trailing line from a crash mid-write.
                    break
                if not isinstance(entry, dict):
                    continue
                op = entry.get("op")
                if op == "write_event_info":
                    info_dct = entry.get("info")
                    if isinstance(info_dct, dict):
                        rxn_key = info_dct.get("key_rxn")
                        if rxn_key and not self.__metadata.has(str(rxn_key)):
                            info = EventInfo(**info_dct)
                            self.__metadata.table.count.append(
                                int(entry.get("count", 1))
                            )
                            for k, v in info.to_dict().items():
                                getattr(self.__metadata.table, k).append(v)
                            fp = entry.get("fingerprint")
                            if isinstance(fp, dict):
                                self.__event_fingerprints[str(rxn_key)] = (
                                    KnownEventFingerprint(
                                        event_hash=str(rxn_key),
                                        dE_elec=fp.get("dE_elec"),
                                        Ea_elec=fp.get("Ea_elec"),
                                    )
                                )
                            replayed += 1
                elif op == "rxn_count_add_one":
                    h = entry.get("event_hash")
                    if h and self.__metadata.has(str(h)):
                        self.__metadata.rxn_count_add_one(str(h))
                        replayed += 1
                elif op == "record_hit":
                    kind: AttemptKind = entry.get("kind", "dimer")
                    key = str(entry.get("key", ""))
                    h = str(entry.get("event_hash", ""))
                    if key and h:
                        rec = self._get_recorder_bucket(kind, key)
                        rec.record_hit(
                            h,
                            early=bool(entry.get("early", False)),
                            pre_vib=bool(entry.get("pre_vib", False)),
                            pre_ts_vib=bool(entry.get("pre_ts_vib", False)),
                            ea_ev=entry.get("ea_ev"),
                            taw_ev=entry.get("taw_ev"),
                            buffer_ev=float(entry.get("buffer_ev", 0.0)),
                        )
                        replayed += 1
                elif op == "record_high_barrier":
                    kind = entry.get("kind", "dimer")
                    key = str(entry.get("key", ""))
                    if key:
                        self._get_recorder_bucket(
                            kind, key
                        ).record_high_barrier(
                            buffered=bool(entry.get("buffered", False))
                        )
                        replayed += 1
                elif op == "record_fail":
                    kind = entry.get("kind", "dimer")
                    key = str(entry.get("key", ""))
                    if key:
                        self._get_recorder_bucket(kind, key).found_fail()
                        replayed += 1
                elif op == "record_skip":
                    ck = str(entry.get("cluster_key", ""))
                    if ck:
                        self._get_recorder_bucket("dimer", ck).found_skip()
                        replayed += 1
                elif op == "advance_dir_id":
                    ck = str(entry.get("cluster_key", ""))
                    nxt = int(entry.get("next_dir_id", 0))
                    if ck:
                        rec = self._get_recorder_bucket("dimer", ck)
                        rec.next_dir_id = max(rec.next_dir_id, nxt)
                        replayed += 1
                elif op == "batch_summary":
                    ck = str(entry.get("cluster_key", ""))
                    if ck:
                        rec = self._get_recorder_bucket("dimer", ck)
                        if "new_in_batch" in entry:
                            rec.record_batch_summary(int(entry["new_in_batch"]))
                            rec.last_batch_new_total = int(rec.new)
                        else:
                            rec.close_batch()
                        replayed += 1
                elif op == "ip_sps_audit":
                    ck = str(entry.get("cluster_key", ""))
                    if ck:
                        rec = self._get_recorder_bucket("dimer", ck)
                        rec.record_ip_sps_audit(
                            is_false_positive=bool(
                                entry.get("is_false_positive", False)
                            )
                        )
                        replayed += 1
                elif op == "pre_ts_vib_audit":
                    ck = str(entry.get("cluster_key", ""))
                    if ck:
                        rec = self._get_recorder_bucket("dimer", ck)
                        rec.record_pre_ts_vib_audit(
                            is_false_positive=bool(
                                entry.get("is_false_positive", False)
                            )
                        )
                        replayed += 1
                elif op == "add_adsorption":
                    lbl = str(entry.get("label", ""))
                    if lbl:
                        self.__recorder.adsorption.add(lbl)
                        replayed += 1
                elif op == "add_bulk":
                    lbl = str(entry.get("label", ""))
                    if lbl:
                        self.__recorder.bulk.add(lbl)
                        replayed += 1
        if replayed > 0:
            self.persistence()
        elif self.__path_journal.exists():
            self.__path_journal.unlink()

    def record_audit(self, audit: AttemptAuditRecord) -> None:
        """Append one structured audit line to ``attempts.jsonl``."""
        if self.__remote_mode is True:
            raise RuntimeError("this function is not supported in remote mode.")
        line = audit.to_json_line() + "\n"
        if self.__batch_io_depth > 0:
            self.__buf_attempts.append(line)
            return
        with self.__path_attempts.open("a", encoding="utf-8") as f:
            f.write(line)

    def get_event_fingerprint(
        self,
        key: str,
    ) -> KnownEventFingerprint | None:
        """Return the cached fingerprint for a single event key in O(1)."""
        fp = self.__event_fingerprints.get(key)
        if fp is not None:
            return fp
        if self.__metadata.has(key):
            return KnownEventFingerprint(event_hash=key)
        return None

    def get_known_event_fingerprints(
        self,
        *,
        exclude_keys: set[str] | None = None,
    ) -> dict[str, KnownEventFingerprint]:
        """Return a snapshot of known event hashes and cached electronic E."""
        out: dict[str, KnownEventFingerprint] = {}
        for key in self.__metadata.table.key_rxn:
            if exclude_keys and key in exclude_keys:
                continue
            fp = self.__event_fingerprints.get(key)
            if fp is None:
                fp = KnownEventFingerprint(event_hash=key)
            out[key] = fp
        return out

    def coverage_stats(
        self,
        cluster_key: str,
        *,
        taw_ev: float | None = None,
    ) -> CoverageStats:
        """Return Good-Turing / Chao1 diagnostics for one surface cluster."""
        rec = self.__recorder.cluster.get(cluster_key)
        if rec is None:
            return compute_coverage_stats({}, n_fail=0)
        return compute_coverage_stats(
            rec.active_hits(taw_ev),
            n_fail=rec.fail,
        )

    def get_cluster_min_ea(self, cluster_key: str) -> float | None:
        """Return lowest outward barrier (eV) recorded on ``cluster_key``."""
        rec = self.__recorder.cluster.get(cluster_key)
        return None if rec is None else rec.min_ea

    def advance_cluster_dir_id(
        self,
        cluster_key: str,
        next_dir_id: int,
        *,
        persist: bool = False,
    ) -> None:
        """Advance the committed contiguous ``dir_id`` cursor for a cluster."""
        if self.__remote_mode is True:
            raise RuntimeError("this function is not supported in remote mode.")
        rec = self._get_recorder_bucket("dimer", cluster_key)
        rec.next_dir_id = max(rec.next_dir_id, int(next_dir_id))
        if not persist:
            self._append_journal(
                {
                    "op": "advance_dir_id",
                    "cluster_key": cluster_key,
                    "next_dir_id": rec.next_dir_id,
                }
            )
        else:
            self.persistence()

    def close_cluster_batch(
        self,
        cluster_key: str,
        *,
        persist: bool = False,
    ) -> int:
        """Close one full batch on ``cluster_key`` and return new count."""
        if self.__remote_mode is True:
            raise RuntimeError("this function is not supported in remote mode.")
        rec = self._get_recorder_bucket("dimer", cluster_key)
        new_in_batch = rec.close_batch()
        if not persist:
            self._append_journal(
                {
                    "op": "batch_summary",
                    "cluster_key": cluster_key,
                    "new_in_batch": int(new_in_batch),
                }
            )
        else:
            self.persistence()
        return new_in_batch

    def record_cluster_batch_summary(
        self,
        cluster_key: str,
        new_in_batch: int,
        *,
        persist: bool = False,
    ) -> None:
        """Record one completed batch's cluster-new event count."""
        if self.__remote_mode is True:
            raise RuntimeError("this function is not supported in remote mode.")
        rec = self._get_recorder_bucket("dimer", cluster_key)
        rec.record_batch_summary(new_in_batch)
        if not persist:
            self._append_journal(
                {
                    "op": "batch_summary",
                    "cluster_key": cluster_key,
                    "new_in_batch": int(new_in_batch),
                }
            )
        else:
            self.persistence()

    def record_ip_sps_audit(
        self,
        cluster_key: str,
        *,
        is_false_positive: bool,
        persist: bool = False,
    ) -> bool:
        """Record one IP-SPS audit check; return whether IP-SPS is disabled."""
        if self.__remote_mode is True:
            raise RuntimeError("this function is not supported in remote mode.")
        rec = self._get_recorder_bucket("dimer", cluster_key)
        disabled = rec.record_ip_sps_audit(is_false_positive=is_false_positive)
        if not persist:
            self._append_journal(
                {
                    "op": "ip_sps_audit",
                    "cluster_key": cluster_key,
                    "is_false_positive": bool(is_false_positive),
                }
            )
        else:
            self.persistence()
        return disabled

    def record_pre_ts_vib_audit(
        self,
        cluster_key: str,
        *,
        is_false_positive: bool,
        persist: bool = False,
    ) -> bool:
        """Record one pre-TS-vib audit check; return whether disabled."""
        if self.__remote_mode is True:
            raise RuntimeError("this function is not supported in remote mode.")
        rec = self._get_recorder_bucket("dimer", cluster_key)
        disabled = rec.record_pre_ts_vib_audit(
            is_false_positive=is_false_positive
        )
        if not persist:
            self._append_journal(
                {
                    "op": "pre_ts_vib_audit",
                    "cluster_key": cluster_key,
                    "is_false_positive": bool(is_false_positive),
                }
            )
        else:
            self.persistence()
        return disabled

    def set_cluster_soft_modes(
        self,
        cluster_key: str,
        soft_modes: np.ndarray | None,
        *,
        persist: bool = False,
    ) -> bool:
        """Store L0 Hessian soft modes for ``cluster_key`` in the scheduler."""
        if self.__remote_mode is True:
            raise RuntimeError("this function is not supported in remote mode.")
        ok = self.__scheduler.set_soft_modes(cluster_key, soft_modes)
        if ok and persist:
            self.persistence()
        return ok

    def mark_adsorption_done(
        self,
        graph_label: str,
        *,
        persist: bool = False,
    ) -> None:
        """Record a ``(cluster, gas)`` adsorption pair as explored."""
        if self.__remote_mode is True:
            raise RuntimeError("this function is not supported in remote mode.")
        self.__recorder.adsorption.add(graph_label)
        if not persist:
            self._append_journal({"op": "add_adsorption", "label": graph_label})
        else:
            self.persistence()

    def mark_bulk_done(
        self,
        graph_label: str,
        *,
        persist: bool = False,
    ) -> None:
        """Record one bulk NEB candidate ``cluster@key`` as explored."""
        if self.__remote_mode is True:
            raise RuntimeError("this function is not supported in remote mode.")
        self.__recorder.bulk.add(graph_label)
        if not persist:
            self._append_journal({"op": "add_bulk", "label": graph_label})
        else:
            self.persistence()

    def exploration_can_be_finished(
        self,
        confidence: float,
        *args,
        cluster_key: str,
        gas_key: str | None = None,
        stopping_rule: StoppingRule | None = None,
        **kwargs,
    ) -> bool:
        """Check whether the exploration (dimer or adsorption) can finish."""
        if gas_key is not None:
            graph_label = f"{cluster_key}_{gas_key}"
            return graph_label in self.__recorder.adsorption
        oldnew = self.__recorder.cluster.setdefault(
            cluster_key,
            OldNewRecorder4Confidence(),
        )
        min_found = (
            oldnew.min_hit_count()
            if oldnew.hits
            else self.__metadata.table.get_minconut_for(
                cluster_key=cluster_key,
                gas_key=None,
                **kwargs,
            )
        )
        if stopping_rule is not None:
            return stopping_rule.should_stop(oldnew, min_found=min_found)
        return oldnew.exploration_can_be_finished(
            confidence=confidence,
            min_found=min_found,
        )

    def exploration_can_be_skipped(
        self,
        thetacutoff: float,
        diffpositions: np.ndarray,
        *args,
        cluster_key: str | None,
        **kwargs,
    ) -> tuple[bool, float]:
        """Check whether the exploration (dimer) can be skipped."""
        if cluster_key is not None:
            return self.__scheduler.can_be_skip(
                cluster_key,
                diffpositions=diffpositions,
                thetacutoff=thetacutoff,
            )
        else:
            raise NotImplementedError(
                "`cluster_key=None` is not supported now."
            )

    def summary(self) -> str:
        """Return the summary of the network."""
        msg = f"ReactionNetwork: {self.__path} (format={self.__format})\n"
        msg += f"    #System    :{len(self.__db_system)}\n"
        msg += f"    #Cluster   :{len(self.__db_cluster)}\n"
        msg += f"    #Minima    :{len(self.__db_minima)}\n"
        msg += f"    #Gas       :{len(self.__db_gas)}\n"
        msg += f"    #TS        :{len(self.__db_ts)}\n"
        msg += f"#Event         :{len(self.__metadata.table)}\n"
        msg += f"Configuration  :{self.__metadata.basic.to_str(indent=4)}\n"
        return msg

    @property
    def equivalence(self) -> EquivalenceRegistry:
        """Return the per-LE tolerance registry."""
        return self.__equivalence

    def persistence(self) -> None:
        """Persist the reaction network to local storage and compact journal."""
        if self.__remote_mode is True:
            raise RuntimeError("this function is not supported in remote mode.")
        # Flush buffered audit/CSV lines and discard pre-persistence journal
        # lines because full persistence supersedes the journal.
        self._flush_io_buffers(discard_journal=True)
        self.__recorder.write_json(self.__path / "recorder.json")
        self.__scheduler.write_npz(self.__path / "scheduler.npz")
        self.__metadata.persistence(self.__path)
        self.persistence_equivalence()
        self._save_fingerprints()
        if self.__path_journal.exists():
            self.__path_journal.unlink()

    def persistence_equivalence(self) -> None:
        """Persist only the per-LE tolerance registry."""
        if self.__remote_mode is True:
            raise RuntimeError("this function is not supported in remote mode.")
        self.__equivalence.write_json(self.__path / "equivalence.json")

    def get_use_position_uuid(self, k: str | System | Gas | Cluster) -> bool:
        """Return the `use_positions_uuid` of the database."""
        if not isinstance(k, str):
            k = k.__class__.__name__
        k = str(k).lower()
        if k in self.DB_USE_POSITION_UUID_DICT:
            return self.DB_USE_POSITION_UUID_DICT[k]
        else:
            raise ValueError(f"{k} is not in the database.")

    def object_has_been_optimized(self, graph: SysGraph) -> SysGraph | None:
        """Check if the object has been optimized.

        If the object has been optimized, return the optimized object.
        Otherwise, return None.
        """
        v = None
        for cls, kind, db in [
            (Gas, "gas", self.__db_gas),
            (Cluster, "cluster", self.__db_cluster),
            (System, "system", self.__db_system),
        ]:
            key = graph.get_key_for_metadata(db.use_positions_uuid)
            if isinstance(graph, cls) and graph in db:
                v = self.read_sysgraph(key, kind, False)
                break
        return v

    def read_event_info(self, key: str) -> EventInfo:
        """Read the event infomation from the database metadata.

        Raises:
            ValueError: If the event is not in the database.
        """
        if self.__metadata.has(key):
            return self.__metadata.read(key)
        else:
            raise ValueError(f"Event {key} is not in the database.")

    def read_event(self, key: str) -> tuple[EventInfo, EventBase]:
        """Read the event from the database.

        Args:
            key: The key of the event.
        Returns:
            The event information(EventInfo) and the event(EventBase) object.
            The event object is of type Adsorption, Desorption, or Reaction.
        Raises:
            ValueError: If the event is not in the database.
        """
        info = self.read_event_info(key)
        check_freq = bool(
            getattr(self.__metadata.basic, "check_frequency", True)
        )
        if info.key_g is not None:
            assert info.key_t is None
            g = self.read_sysgraph(info.key_g, "gas", True)
            assert isinstance(g, Gas)
            r = self.read_sysgraph(info.key_r, "minima", True)
            p = self.read_sysgraph(info.key_p, "minima", True)
            if r.natoms < p.natoms:
                return info, Adsorption(
                    G=g, R=r, P=p, check_frequency=check_freq
                )
            else:
                return info, Desorption(
                    G=g, R=r, P=p, check_frequency=check_freq
                )
        else:
            assert info.key_t is not None
            ts = self.read_sysgraph(info.key_t, "ts", True)
            r = self.read_sysgraph(info.key_r, "minima", True)
            p = self.read_sysgraph(info.key_p, "minima", True)
            return info, Reaction(T=ts, R=r, P=p, check_frequency=check_freq)

    def read_event_for_apply(self, key: str) -> tuple[EventInfo, ApplyPayload]:
        """Read only ``R``, ``P``, and optional ``G`` (skipping ``db_ts``)."""
        info = self.read_event_info(key)
        r = self.read_sysgraph(info.key_r, "minima", True)
        p = self.read_sysgraph(info.key_p, "minima", True)
        g: Gas | None = None
        if info.key_g is not None:
            g_obj = self.read_sysgraph(info.key_g, "gas", True)
            assert isinstance(g_obj, Gas)
            g = g_obj
        return info, ApplyPayload(R=r, P=p, G=g)

    def found(
        self,
        event: EventBase | str | None,
        for_gas: str | None,
        for_cluster: str,
        *,
        for_system: str | None = None,
        persist: bool = True,
        env_hop: int = 1,  # TODO: make this into whole configuration
        kind: AttemptKind | None = None,
        already_simplified: bool = False,
        matched_event_hash: str | None = None,
        is_early: bool = False,
        is_pre_vib: bool = False,
        is_pre_ts_vib: bool = False,
        is_high_barrier: bool = False,
        ea_ev: float | None = None,
        taw_ev: float | None = None,
        buffer_ev: float = 0.0,
        ts_disp_flat: np.ndarray | None = None,
        ts_mode_flat: np.ndarray | None = None,
        audit: AttemptAuditRecord | None = None,
        **kwargs,
    ) -> Literal["new", "old", "fail"] | str:
        """Record an exploration outcome into the network and isolated recorder.

        Surface dimer, adsorption, and bulk NEB outcomes are tracked in
        separate recorder buckets so concurrent tasks never cross-contaminate
        early-stopping statistics.
        """
        if self.__remote_mode is True:
            raise RuntimeError("this function is not supported in remote mode.")
        if for_system is None:
            for_system = ""
        if for_gas is None:
            for_gas = ""

        eff_kind: AttemptKind
        if kind is not None:
            eff_kind = kind
        elif for_gas:
            eff_kind = "adsorption"
        else:
            eff_kind = "dimer"

        rec_key = (
            f"{for_cluster}_{for_gas}"
            if eff_kind == "adsorption"
            else for_cluster
        )
        old_new = self._get_recorder_bucket(eff_kind, rec_key)
        event_hash = ""

        if is_high_barrier:
            old_new.record_high_barrier(buffered=False)
            if not persist:
                self._append_journal(
                    {
                        "op": "record_high_barrier",
                        "kind": eff_kind,
                        "key": rec_key,
                        "buffered": False,
                    }
                )
            else:
                self.persistence()
            result = "high_barrier"
        elif matched_event_hash is not None:
            event_hash = str(matched_event_hash)
            if self.__metadata.has(event_hash):
                self.__metadata.rxn_count_add_one(event_hash)
                if not persist:
                    self._append_journal(
                        {"op": "rxn_count_add_one", "event_hash": event_hash}
                    )
            eff_taw = taw_ev if eff_kind == "dimer" else None
            cluster_status = old_new.record_hit(
                event_hash,
                early=is_early,
                pre_vib=is_pre_vib,
                pre_ts_vib=is_pre_ts_vib,
                ea_ev=ea_ev,
                taw_ev=eff_taw,
                buffer_ev=buffer_ev,
            )
            if not persist:
                self._append_journal(
                    {
                        "op": "record_hit",
                        "kind": eff_kind,
                        "key": rec_key,
                        "event_hash": event_hash,
                        "early": is_early,
                        "pre_vib": is_pre_vib,
                        "pre_ts_vib": is_pre_ts_vib,
                        "ea_ev": ea_ev,
                        "taw_ev": eff_taw,
                        "buffer_ev": float(buffer_ev),
                    }
                )
            else:
                self.persistence()
            result = f"{cluster_status} {event_hash}"
        elif event is None or isinstance(event, str):
            old_new.found_fail()
            if not persist:
                self._append_journal(
                    {"op": "record_fail", "kind": eff_kind, "key": rec_key}
                )
            result = "fail"
        elif isinstance(event, EventBase):
            eff_ea = ea_ev
            if eff_ea is None and eff_kind == "dimer":
                try:
                    pmode = str(
                        getattr(
                            self.__metadata.basic,
                            "prefactor_mode",
                            "harmonic_tst",
                        )
                    )
                    ea_val = float(
                        event.get_Ea(
                            float(self.__metadata.basic.temperature),
                            prefactor_mode=pmode,
                        )
                    )
                    if np.isfinite(ea_val):
                        eff_ea = ea_val
                except Exception:
                    eff_ea = None

            eff_taw = taw_ev if eff_kind == "dimer" else None
            if (
                eff_taw is not None
                and old_new.min_ea is not None
                and eff_ea is not None
                and eff_ea
                > float(old_new.min_ea)
                + float(eff_taw)
                + max(0.0, buffer_ev)
                + 1e-12
            ):
                # Zone 3: beyond thermally accessible window + buffer -> drop.
                old_new.record_high_barrier(buffered=False)
                if not persist:
                    self._append_journal(
                        {
                            "op": "record_high_barrier",
                            "kind": eff_kind,
                            "key": rec_key,
                            "buffered": False,
                        }
                    )
                else:
                    self.persistence()
                result = "high_barrier"
            else:
                simplified_threshold = effective_simplified_threshold(
                    self.__metadata.basic
                )
                if not already_simplified and simplified_threshold > 0:
                    try:
                        event = event.simplify(
                            env_radius=simplified_threshold,
                            env_hop=env_hop,
                        )
                    except Exception as e:
                        msg = f"Event {event._string()} failed "
                        msg += f"to simplify. because of {e}"
                        fname = self.__path / "event-simplify-fail.pkl"
                        atomic_write_text(fname.with_suffix(".err"), msg)
                        atomic_write(
                            fname,
                            writer=lambda p: p.write_bytes(pickle.dumps(event)),
                        )
                        event.R.write_npz(fname.with_suffix(".R.npz"))
                        event.P.write_npz(fname.with_suffix(".P.npz"))
                        if event.G is not None:
                            event.G.write_npz(fname.with_suffix(".G.npz"))
                        if event.T is not None:
                            event.T.write_npz(fname.with_suffix(".T.npz"))
                        raise ValueError(msg)
                event_hash = event.hash
                written_global = self.write_event(
                    event,
                    for_cluster,
                    for_system,
                    persist=False,
                    **kwargs,
                )
                if (
                    eff_kind == "dimer"
                    and ts_disp_flat is not None
                    and isinstance(event, Reaction)
                ):
                    self.__scheduler.add_known_sp(
                        for_cluster,
                        event_hash,
                        ts_disp_flat,
                        ts_mode_flat,
                    )
                cluster_status = old_new.record_hit(
                    event_hash,
                    ea_ev=eff_ea,
                    taw_ev=eff_taw,
                    buffer_ev=buffer_ev,
                )
                if persist:
                    if written_global:
                        self.persistence()
                else:
                    if written_global:
                        fp = self.__event_fingerprints.get(event_hash)
                        self._append_journal(
                            {
                                "op": "write_event_info",
                                "info": self.__metadata.read(
                                    event_hash
                                ).to_dict(),
                                "count": 1,
                                "fingerprint": (
                                    {
                                        "dE_elec": fp.dE_elec,
                                        "Ea_elec": fp.Ea_elec,
                                    }
                                    if fp is not None
                                    else None
                                ),
                            }
                        )
                    else:
                        self._append_journal(
                            {
                                "op": "rxn_count_add_one",
                                "event_hash": event_hash,
                            }
                        )
                    self._append_journal(
                        {
                            "op": "record_hit",
                            "kind": eff_kind,
                            "key": rec_key,
                            "event_hash": event_hash,
                            "early": False,
                            "pre_vib": False,
                            "ea_ev": eff_ea,
                            "taw_ev": eff_taw,
                            "buffer_ev": float(buffer_ev),
                        }
                    )
                result = f"{cluster_status} {event}"
        else:
            raise ValueError(f"Unknown event type: {type(event)}")

        min_found = (
            old_new.min_hit_count()
            if old_new.hits
            else self.__metadata.table.get_minconut_for(
                cluster_key=for_cluster,
                system_key=for_system,
                gas_key=for_gas or None,
            )
        )

        info = RecorderInfo.from_oldnew(
            oldnew=old_new,
            min_found=min_found,
            for_cluster=for_cluster,
            for_system=for_system,
            for_gas=for_gas,
        )
        csv_line = info.to_csv_line() + "\n"
        if self.__batch_io_depth > 0:
            self.__buf_exploration_csv.append(csv_line)
        else:
            with self.__path_exploration_recorder.open("a") as f:
                f.write(csv_line)
        if audit is not None:
            if not audit.event_hash and event_hash:
                audit.event_hash = event_hash
            self.record_audit(audit)
        return result

    def write_event(
        self,
        event: EventBase,
        for_cluster: str,
        for_system: str,
        *,
        persist: bool = True,
        **kwargs,
    ) -> bool:
        if self.__remote_mode is True:
            raise RuntimeError("this function is not supported in remote mode.")
        if isinstance(event, Desorption):
            event = event.reversed
        assert isinstance(event, Adsorption | Reaction), (
            f"Unknown event type: {type(event)}. Only "  #
            "Adsorption and Reaction are supported, "  #
            "and the Desorption will be reversed."
        )
        if event.G is not None:
            assert event.R.natoms < event.P.natoms, (
                f"Event {event._string()} is not Adsorption. "
                "The R must have fewer atoms than P."
            )

        if self.__metadata.has(event):
            self.__metadata.rxn_count_add_one(event)
            return False
        else:
            self.__metadata.write(event, for_cluster, for_system)
            try:
                self.write_sysgraph(event.R, "minima")
                self.write_sysgraph(event.P, "minima")
                if event.G is not None:
                    self.write_sysgraph(event.G, "gas")
                if event.T is not None:
                    self.write_sysgraph(event.T, "ts")
                self.__event_fingerprints[event.hash] = (
                    compute_event_fingerprint(
                        event_hash=event.hash,
                        r=event.R,
                        p=event.P,
                        t=event.T,
                        g=event.G,
                    )
                )
                if persist:
                    self.persistence()
                return True
            except Exception as e:
                # ===========================================
                # the following code is for debug
                # ===========================================
                print(self.__metadata.table.dataframe)
                # pop metadata from the table
                for k in self.__metadata.table.__pydantic_fields__:
                    v = getattr(self.__metadata.table, k)
                    if isinstance(v, list):
                        v.pop(-1)
                # Save some files for debug.
                print(self.__metadata.table.dataframe)
                print(f"Save {event._string()} failed !!!!!!!!!!")
                k = event._string().replace(" ", "")
                k = k.replace(">", "").replace(":", "_")
                event.R.write_npz(f"{k}-R.npz")  # type: ignore
                event.P.write_npz(f"{k}-P.npz")  # type: ignore
                if event.G is not None:
                    event.G.write_npz(f"{k}-G.npz")  # type: ignore
                if event.T is not None:
                    event.T.write_npz(f"{k}-T.npz")  # type: ignore
                print(self.__metadata.table.dataframe)
                self.persistence()
                raise e

    def __get_database(self, type: str) -> DatabaseABC:
        if type.lower() == "minima":
            return self.__db_minima
        elif type.lower() == "ts":
            return self.__db_ts
        elif type.lower() == "gas":
            return self.__db_gas
        elif type.lower() == "system":
            return self.__db_system
        elif type.lower() == "cluster":
            return self.__db_cluster
        else:
            raise ValueError(f"Unknown type: {type}")

    def contain_sysgraph(
        self,
        key: str | SysGraph,
        type: Literal["minima", "ts", "gas", "cluster", "system"] | str,
    ) -> bool:
        """Return True if the sysgraph is in the database, False otherwise.

        Raises:
            ValueError: If the type is unknown (i.e. not
            "minima", "ts", "gas", "cluster", "system").
        """
        db = self.__get_database(type)
        return db.__contains__(key)

    def read_atoms(
        self,
        key: str,
        type: Literal["minima", "ts", "gas", "cluster", "system"] | str,
    ) -> Atoms:
        db = self.__get_database(type)
        return db.__getitem__(key)

    def read_sysgraph(
        self,
        key: str,
        type: Literal["minima", "ts", "gas", "cluster", "system"] | str,
        return_sysgraph_for_minima_or_ts: bool = True,
    ) -> SysGraph:
        """Read the sysgraph from the database.

        If the type is "gas", the result will be a Gas object.
        If the type is "system", the result will be a System object.
        If the type is "cluster", the result will be a Cluster object.
        If the type is "minima" or "ts", the result will be a SysGraph object
            if `return_sysgraph_for_minima_or_ts` is True,
            otherwise it will be a Cluster object.

        Raises:
            ValueError: If the sysgraph is not in the database.
        """
        if not self.contain_sysgraph(key, type):
            raise ValueError(f"Sysgraph {key} is not in the network.")
        t_low = type.lower()
        cache_key = (t_low, key, bool(return_sysgraph_for_minima_or_ts))
        cached = self.__sysgraph_cache.get(cache_key)
        if cached is not None:
            return cached
        graph: SysGraph
        if t_low == "minima":
            if return_sysgraph_for_minima_or_ts:
                graph = SysGraph.from_ase(self.__db_minima[key])
            else:
                graph = Cluster.from_ase(self.__db_minima[key])
        elif t_low == "ts":
            if return_sysgraph_for_minima_or_ts:
                graph = SysGraph.from_ase(self.__db_ts[key])
            else:
                graph = Cluster.from_ase(self.__db_ts[key])
        elif t_low == "gas":
            graph = Gas.from_ase(self.__db_gas[key])
        elif t_low == "system":
            graph = System.from_ase(self.__db_system[key])
        elif t_low == "cluster":
            graph = Cluster.from_ase(self.__db_cluster[key])
        else:
            raise ValueError(f"Unknown type: {type}")
        if len(self.__sysgraph_cache) >= self.__sysgraph_cache_max:
            # Drop the oldest ~12.5% entries to keep memory bounded.
            n_evict = max(1, self.__sysgraph_cache_max // 8)
            for old_k in list(self.__sysgraph_cache)[:n_evict]:
                self.__sysgraph_cache.pop(old_k, None)
        self.__sysgraph_cache[cache_key] = graph
        return graph

    def write_sysgraph(
        self,
        sysgraph: SysGraph,
        type: Literal["minima", "ts", "gas", "cluster", "system"] | str,
    ) -> bool:
        """Return True if the value is new, False otherwise."""
        if self.__remote_mode is True:
            raise RuntimeError("this function is not supported in remote mode.")
        t_low = type.lower()
        if t_low == "minima":
            added = self.__db_minima.add(sysgraph, check_positions=True)
            key = sysgraph.get_key_for_metadata(
                self.__db_minima.use_positions_uuid
            )
        elif t_low == "ts":
            added = self.__db_ts.add(sysgraph, check_positions=True)
            key = sysgraph.get_key_for_metadata(self.__db_ts.use_positions_uuid)
        elif t_low == "gas":
            added = self.__db_gas.add(sysgraph, check_positions=False)
            key = sysgraph.get_key_for_metadata(
                self.__db_gas.use_positions_uuid
            )
        elif t_low == "system":
            added = self.__db_system.add(sysgraph, check_positions=False)
            key = sysgraph.get_key_for_metadata(
                self.__db_system.use_positions_uuid
            )
        elif t_low == "cluster":
            added = self.__db_cluster.add(sysgraph, check_positions=False)
            key = sysgraph.get_key_for_metadata(
                self.__db_cluster.use_positions_uuid
            )
        else:
            raise ValueError(f"Unknown type: {type}")
        if added:
            self.__sysgraph_cache.pop((t_low, key, True), None)
            self.__sysgraph_cache.pop((t_low, key, False), None)
        return added


def wrap_line(
    text: str,
    width_min: int = 80,
    width_max: int = 100,
) -> list[str]:
    """Make a line of text fit in a given width.

    Args:
        text: The text to wrap.
        width_min: The minimum width of the line.
        width_max: The maximum width of the line.

    Returns:
        The wrapped lines.
    """
    words = text.split()
    if not words:
        return [""]

    lines = []
    cur = ""
    for w in words:
        if not cur:
            cur = w
        elif len(cur) + 1 + len(w) <= width_max:
            cur += " " + w
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)

    if len(lines) >= 2 and len(lines[-1]) < width_min:
        merged = lines[-2] + " " + lines[-1]
        if len(merged) <= width_max:
            lines[-2] = merged
            lines.pop()

    return lines


if __name__ == "__main__":
    import json
    import shutil
    from pathlib import Path

    this_dir = Path(__file__).parent
    root_path = this_dir.parent.parent.parent.parent
    print(root_path)

    new_path = root_path / "zzzz-merged" / "event"
    shutil.rmtree(new_path.parent, ignore_errors=True)

    network_lst: list[ReactionNetwork] = []
    for zzzz_path in root_path.glob("zzzz-*"):
        if "merge" not in zzzz_path.name:
            p = zzzz_path / "event"
            (p / "recorder.json").unlink(missing_ok=True)
            atomic_write_text(
                p / "recorder.json",
                json.dumps({}, indent=4),
            )
            network_lst.append(
                ReactionNetwork(
                    zzzz_path / "event",
                    restart=True,
                )
            )
    new_network = ReactionNetwork.merge(*network_lst, new_path=new_path)
