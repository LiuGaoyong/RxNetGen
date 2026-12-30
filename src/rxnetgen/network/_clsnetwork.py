from __future__ import annotations

import json
import pickle
import time
from collections import OrderedDict
from collections.abc import Iterator, Mapping
from contextlib import ExitStack, contextmanager, suppress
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
    ActivatedAdsorption,
    Adsorption,
    ApplyPayload,
    Desorption,
    EventBase,
    EventInfo,
    Reaction,
    ReactionER,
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
        self.__fingerprints_dirty: bool = not restart
        self.__sysgraph_cache: OrderedDict[tuple[str, str, bool], SysGraph] = (
            OrderedDict()
        )
        self.__sysgraph_cache_bytes: int = 0
        self.__sysgraph_cache_max_bytes: int = 256 * 1024 * 1024
        self.__sysgraph_cache_max: int = 8192
        self.__batch_io_depth: int = 0
        self.__session_stack: ExitStack | None = None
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
        if not restart:
            self.__metadata.basic.db_format = str(format)
        self.__equivalence = EquivalenceRegistry.read_json(
            path / "equivalence.json"
        )
        if not restart:
            self.__equivalence._dirty = True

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
    def _merge_single_network_into(cls, result: Self, network: Self) -> None:
        """Merge one source ``network`` into ``result`` in place."""
        try:
            network.metadata.basic.check_consistency(
                result.metadata.basic,
                exclude_keys={"db_format", "gas_sticking"},
            )
            for k, v in network.metadata.basic.gas_sticking.items():
                if k in result.metadata.basic.gas_sticking:
                    v0 = result.metadata.basic.gas_sticking[k]
                    if v0 != v:
                        raise ValueError(
                            f"Failed to merge the networks because the "
                            f"gas sticking of {k} is not the same as "
                            f"input. self={v0}, input={v}"
                        )
                result.metadata.basic.gas_sticking[k] = v
        except Exception as exc:
            raise ValueError(
                "Failed to merge the networks because "
                f"of check consistency failed: {exc}"
            ) from exc

        for k in cls.DB_USE_POSITION_UUID_DICT:
            db_res: DatabaseABC = getattr(result, f"db_{k}")
            db: DatabaseABC = getattr(network, f"db_{k}")
            for graph_key in db:
                if graph_key not in db_res:
                    graph = db.get_graph(graph_key, cls=SysGraph)
                    db_res.put(graph_key, graph)

        cls._merge_network_table_and_equiv(result, network)

    @classmethod
    def _merge_network_table_and_equiv(
        cls, result: Self, network: Self
    ) -> None:
        """Merge valid event rows and equivalence entries into ``result``."""
        table = network.metadata.table
        for i, rxn in enumerate(table.key_rxn):
            if not result.metadata.table.contains(rxn):
                missing_msg = cls._check_missing_merged_graphs(
                    result,
                    rxn=rxn,
                    key_r=table.key_r[i],
                    key_p=table.key_p[i],
                    key_g=table.key_g[i],
                    key_ts=table.key_t[i],
                )
                if missing_msg is not None:
                    print(missing_msg, flush=True)
                    continue
            result.metadata.table.merge(table, idxs=[i])

        for dst_map, src_map in (
            (result.equivalence.clusters, network.equivalence.clusters),
            (result.equivalence.events, network.equivalence.events),
        ):
            for k, entry in src_map.items():
                existing = dst_map.get(k)
                if existing is None:
                    dst_map[k] = entry.model_copy()
                else:
                    dst_map[k] = EquivalenceEntry(
                        delta=min(existing.delta, entry.delta),
                        attempts=existing.attempts + entry.attempts,
                        failures=existing.failures + entry.failures,
                    )

    @staticmethod
    def _check_missing_merged_graphs(
        result: ReactionNetwork,
        *,
        rxn: str,
        key_r: str,
        key_p: str | None,
        key_g: str | None,
        key_ts: str | None,
    ) -> str | None:
        """Return diagnostic text if any graph for ``rxn`` is absent."""
        if key_r not in result.db_minima:
            return (
                f"Find invalid key: {rxn}\n  Missing key of reactant: {key_r}\n"
            )
        if key_g is not None and key_g not in result.db_gas:
            return f"Find invalid key: {rxn}\n  Missing key of gas: {key_g}\n"
        if key_ts is not None and key_ts not in result.db_ts:
            return (
                f"Find invalid key: {rxn}\n"
                f"  Missing key of transition state: {key_ts}\n"
            )
        if key_p is not None and key_p not in result.db_minima:
            return (
                f"Find invalid key: {rxn}\n  Missing key of product: {key_p}\n"
            )
        return None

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
        for network in networks:
            cls._merge_single_network_into(result, network)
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
    def __contains__(self, key: object) -> bool:
        if isinstance(key, str | EventBase):
            return self.__metadata.has(key)
        return False

    def __len__(self) -> int:
        return len(self.metadata.table.key_rxn)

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
        """Buffer journal, audit & CSV writes and hold DB sessions."""
        self.__batch_io_depth += 1
        if self.__batch_io_depth == 1 and not self.__remote_mode:
            stack = ExitStack()
            for db in (
                self.__db_ts,
                self.__db_minima,
                self.__db_cluster,
                self.__db_system,
                self.__db_gas,
            ):
                if hasattr(db, "session"):
                    with suppress(Exception):
                        stack.enter_context(db.session())  # type: ignore[attr-defined]
            self.__session_stack = stack
        try:
            yield
        finally:
            self.__batch_io_depth = max(0, self.__batch_io_depth - 1)
            if self.__batch_io_depth == 0:
                try:
                    self._flush_io_buffers()
                finally:
                    if self.__session_stack is not None:
                        try:
                            self.__session_stack.close()
                        finally:
                            self.__session_stack = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        del exc_type, exc, tb
        self.close()

    def __del__(self) -> None:
        with suppress(Exception):
            self.close()

    def close(self) -> None:
        """Flush buffered I/O and close any open database handles."""
        if not self.__remote_mode:
            self._flush_io_buffers()
        if self.__session_stack is not None:
            try:
                self.__session_stack.close()
            finally:
                self.__session_stack = None
        for db in (
            self.__db_ts,
            self.__db_minima,
            self.__db_cluster,
            self.__db_system,
            self.__db_gas,
        ):
            if hasattr(db, "close"):
                with suppress(Exception):
                    db.close()  # type: ignore[attr-defined]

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

    def _replay_journal_write_event(self, entry: dict[str, Any]) -> bool:
        """Replay a ``write_event_info`` journal record."""
        info_dct = entry.get("info")
        if not isinstance(info_dct, dict):
            return False
        rxn_key = info_dct.get("key_rxn")
        if not rxn_key or self.__metadata.has(str(rxn_key)):
            return False
        info = EventInfo(**info_dct)
        self.__metadata.table.count.append(int(entry.get("count", 1)))
        for k, v in info.to_dict().items():
            getattr(self.__metadata.table, k).append(v)
        self.__metadata.mark_dirty()
        fp = entry.get("fingerprint")
        if isinstance(fp, dict):
            self.__event_fingerprints[str(rxn_key)] = KnownEventFingerprint(
                event_hash=str(rxn_key),
                dE_elec=fp.get("dE_elec"),
                Ea_elec=fp.get("Ea_elec"),
            )
            self.__fingerprints_dirty = True
        return True

    def _replay_journal_recorder_op(
        self, op: str, entry: dict[str, Any]
    ) -> bool:
        """Replay a recorder/counter journal entry; return True if applied."""
        kind: AttemptKind = entry.get("kind", "dimer")
        key = str(entry.get("key", ""))
        ck = str(entry.get("cluster_key", ""))
        if op == "rxn_count_add_one":
            h = entry.get("event_hash")
            if h and self.__metadata.has(str(h)):
                self.__metadata.rxn_count_add_one(str(h))
                return True
            return False
        if op == "record_hit":
            h_str = str(entry.get("event_hash", ""))
            if not (key and h_str):
                return False
            self._get_recorder_bucket(kind, key).record_hit(
                h_str,
                early=bool(entry.get("early", False)),
                pre_vib=bool(entry.get("pre_vib", False)),
                pre_ts_vib=bool(entry.get("pre_ts_vib", False)),
                ea_ev=entry.get("ea_ev"),
                taw_ev=entry.get("taw_ev"),
                buffer_ev=float(entry.get("buffer_ev", 0.0)),
            )
            return True
        if op == "record_high_barrier" and key:
            self._get_recorder_bucket(kind, key).record_high_barrier(
                buffered=bool(entry.get("buffered", False))
            )
            return True
        if op == "record_fail" and key:
            self._get_recorder_bucket(kind, key).found_fail()
            return True
        if op == "record_skip" and ck:
            self._get_recorder_bucket("dimer", ck).found_skip()
            return True
        return self._replay_journal_batch_or_label_op(op, entry, ck)

    def _replay_journal_batch_or_label_op(
        self, op: str, entry: dict[str, Any], ck: str
    ) -> bool:
        """Replay batch/audit/label journal entries."""
        if op == "advance_dir_id" and ck:
            rec = self._get_recorder_bucket("dimer", ck)
            rec.next_dir_id = max(
                rec.next_dir_id, int(entry.get("next_dir_id", 0))
            )
            return True
        if op == "batch_summary" and ck:
            rec = self._get_recorder_bucket("dimer", ck)
            if "new_in_batch" in entry:
                rec.record_batch_summary(int(entry["new_in_batch"]))
                rec.last_batch_new_total = int(rec.new)
            else:
                rec.close_batch()
            return True
        if op == "ip_sps_audit" and ck:
            self._get_recorder_bucket("dimer", ck).record_ip_sps_audit(
                is_false_positive=bool(entry.get("is_false_positive", False))
            )
            return True
        if op == "pre_ts_vib_audit" and ck:
            self._get_recorder_bucket("dimer", ck).record_pre_ts_vib_audit(
                is_false_positive=bool(entry.get("is_false_positive", False))
            )
            return True
        if op == "add_adsorption":
            lbl = str(entry.get("label", ""))
            if lbl:
                self.__recorder.adsorption.add(lbl)
                return True
        elif op == "add_bulk":
            lbl = str(entry.get("label", ""))
            if lbl:
                self.__recorder.bulk.add(lbl)
                return True
        elif op == "add_known_sp" and ck:
            ev_h = str(entry.get("event_hash", ""))
            disp = entry.get("disp_flat")
            mode = entry.get("mode_flat")
            if ev_h and disp is not None:
                self.__scheduler.add_known_sp(
                    ck,
                    ev_h,
                    np.asarray(disp, dtype=float),
                    np.asarray(mode, dtype=float) if mode is not None else None,
                )
                return True
        elif op == "set_soft_modes" and ck:
            modes = entry.get("soft_modes")
            if modes is not None:
                self.__scheduler.set_soft_modes(
                    ck, np.asarray(modes, dtype=float)
                )
                return True
        return False

    def _replay_journal(self) -> None:
        """Replay uncompacted journal entries after an unclean shutdown."""
        if not self.__path_journal.exists():
            return
        replayed = 0
        with self.__path_journal.open("r", encoding="utf-8") as f:
            for raw_line in f:
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError:
                    break
                if not isinstance(entry, dict):
                    continue
                op = entry.get("op")
                if not isinstance(op, str):
                    continue
                applied = (
                    self._replay_journal_write_event(entry)
                    if op == "write_event_info"
                    else self._replay_journal_recorder_op(op, entry)
                )
                if applied:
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
        if ok:
            if persist:
                self.persistence()
            elif soft_modes is not None:
                self._append_journal(
                    {
                        "op": "set_soft_modes",
                        "cluster_key": cluster_key,
                        "soft_modes": np.asarray(
                            soft_modes, dtype=float
                        ).tolist(),
                    }
                )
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
        sched_path = self.__path / "scheduler.npz"
        if getattr(self.__scheduler, "_dirty", True) or not sched_path.exists():
            self.__scheduler.write_npz(sched_path)
        self.__metadata.persistence(self.__path, only_if_dirty=True)
        self.__equivalence.write_json(
            self.__path / "equivalence.json", only_if_dirty=True
        )
        if self.__fingerprints_dirty or not self.__path_fingerprints.exists():
            self._save_fingerprints()
            self.__fingerprints_dirty = False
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
            g = self.read_sysgraph(info.key_g, "gas", True)
            assert isinstance(g, Gas)
            r = self.read_sysgraph(info.key_r, "minima", True)
            p = self.read_sysgraph(info.key_p, "minima", True)
            if info.key_t is not None:
                ts = self.read_sysgraph(info.key_t, "ts", True)
                if r.natoms < p.natoms:
                    return info, ActivatedAdsorption(
                        G=g, T=ts, R=r, P=p, check_frequency=check_freq
                    )
                return info, ReactionER(
                    G=g, T=ts, R=r, P=p, check_frequency=check_freq
                )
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

    def _resolve_found_ea(
        self, event: EventBase, eff_kind: AttemptKind, ea_ev: float | None
    ) -> float | None:
        """Compute fallback outward activation energy for a dimer event."""
        if ea_ev is not None or eff_kind != "dimer":
            return ea_ev
        try:
            pmode = str(
                getattr(self.__metadata.basic, "prefactor_mode", "harmonic_tst")
            )
            ea_val = float(
                event.get_Ea(
                    float(self.__metadata.basic.temperature),
                    fqmin=float(
                        getattr(self.__metadata.basic, "min_frequency", 30.0)
                    ),
                    prefactor_mode=pmode,
                )
            )
            return ea_val if np.isfinite(ea_val) else None
        except Exception:
            return None

    def _simplify_found_event(
        self,
        event: EventBase,
        *,
        already_simplified: bool,
        env_hop: int,
    ) -> EventBase:
        """Simplify ``event`` if configured, dumping debug files on failure."""
        simplified_threshold = effective_simplified_threshold(
            self.__metadata.basic
        )
        if already_simplified or simplified_threshold <= 0:
            return event
        try:
            return event.simplify(
                env_radius=simplified_threshold,
                env_hop=env_hop,
            )
        except Exception as exc:
            msg = (
                f"Event {event._string()} failed to simplify. because of {exc}"
            )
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
            raise ValueError(msg) from exc

    def _commit_found_event_object(
        self,
        event: EventBase,
        old_new: OldNewRecorder4Confidence,
        *,
        eff_kind: AttemptKind,
        rec_key: str,
        for_cluster: str,
        for_system: str,
        persist: bool,
        env_hop: int,
        already_simplified: bool,
        ea_ev: float | None,
        taw_ev: float | None,
        buffer_ev: float,
        ts_disp_flat: np.ndarray | None,
        ts_mode_flat: np.ndarray | None,
        extra_kwargs: dict[str, Any],
    ) -> tuple[str, str]:
        """Validate TAW, simplify, persist ``event``; return ``(res, h)``."""
        eff_ea = self._resolve_found_ea(event, eff_kind, ea_ev)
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
            old_new.record_high_barrier(buffered=False)
            if persist:
                self.persistence()
            else:
                self._append_journal(
                    {
                        "op": "record_high_barrier",
                        "kind": eff_kind,
                        "key": rec_key,
                        "buffered": False,
                    }
                )
            return "high_barrier", ""

        event = self._simplify_found_event(
            event, already_simplified=already_simplified, env_hop=env_hop
        )
        event_hash, written_global = self._write_event_with_key(
            event,
            for_cluster,
            for_system,
            persist=False,
            **extra_kwargs,
        )
        if (
            eff_kind == "dimer"
            and ts_disp_flat is not None
            and isinstance(event, Reaction | ReactionER | ActivatedAdsorption)
        ):
            self.__scheduler.add_known_sp(
                for_cluster, event_hash, ts_disp_flat, ts_mode_flat
            )
            if not persist:
                self._append_journal(
                    {
                        "op": "add_known_sp",
                        "cluster_key": for_cluster,
                        "event_hash": event_hash,
                        "disp_flat": np.asarray(
                            ts_disp_flat, dtype=float
                        ).tolist(),
                        "mode_flat": (
                            np.asarray(ts_mode_flat, dtype=float).tolist()
                            if ts_mode_flat is not None
                            else None
                        ),
                    }
                )
        cluster_status = old_new.record_hit(
            event_hash,
            ea_ev=eff_ea,
            taw_ev=eff_taw,
            buffer_ev=buffer_ev,
        )
        if persist:
            self.persistence()
        else:
            self._journal_written_event_hit(
                event_hash=event_hash,
                written_global=written_global,
                eff_kind=eff_kind,
                rec_key=rec_key,
                eff_ea=eff_ea,
                eff_taw=eff_taw,
                buffer_ev=buffer_ev,
            )
        return f"{cluster_status} {event}", event_hash

    def _journal_written_event_hit(
        self,
        *,
        event_hash: str,
        written_global: bool,
        eff_kind: AttemptKind,
        rec_key: str,
        eff_ea: float | None,
        eff_taw: float | None,
        buffer_ev: float,
    ) -> None:
        """Append journal records for an uncompacted event write + hit."""
        if written_global:
            fp = self.__event_fingerprints.get(event_hash)
            self._append_journal(
                {
                    "op": "write_event_info",
                    "info": self.__metadata.read(event_hash).to_dict(),
                    "count": 1,
                    "fingerprint": (
                        {"dE_elec": fp.dE_elec, "Ea_elec": fp.Ea_elec}
                        if fp is not None
                        else None
                    ),
                }
            )
        else:
            self._append_journal(
                {"op": "rxn_count_add_one", "event_hash": event_hash}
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

    def _record_pre_matched_hit(
        self,
        old_new: OldNewRecorder4Confidence,
        *,
        event_hash: str,
        eff_kind: AttemptKind,
        rec_key: str,
        persist: bool,
        is_early: bool,
        is_pre_vib: bool,
        is_pre_ts_vib: bool,
        ea_ev: float | None,
        taw_ev: float | None,
        buffer_ev: float,
    ) -> str:
        """Record a pre-matched (IP-SPS or pre-vib) known event hit."""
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
        if persist:
            self.persistence()
        else:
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
        return f"{cluster_status} {event_hash}"

    def found(
        self,
        event: EventBase | str | None,
        for_gas: str | None,
        for_cluster: str,
        *,
        for_system: str | None = None,
        persist: bool = True,
        env_hop: int = 1,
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
        """Record an exploration outcome into network and recorder."""
        if self.__remote_mode is True:
            raise RuntimeError("this function is not supported in remote mode.")
        for_system = "" if for_system is None else for_system
        for_gas = "" if for_gas is None else for_gas
        eff_kind: AttemptKind = (
            kind if kind is not None else ("adsorption" if for_gas else "dimer")
        )
        rec_key = (
            f"{for_cluster}_{for_gas}"
            if eff_kind == "adsorption"
            else for_cluster
        )
        old_new = self._get_recorder_bucket(eff_kind, rec_key)
        event_hash = ""

        if is_high_barrier:
            old_new.record_high_barrier(buffered=False)
            if persist:
                self.persistence()
            else:
                self._append_journal(
                    {
                        "op": "record_high_barrier",
                        "kind": eff_kind,
                        "key": rec_key,
                        "buffered": False,
                    }
                )
            result = "high_barrier"
        elif matched_event_hash is not None:
            event_hash = str(matched_event_hash)
            result = self._record_pre_matched_hit(
                old_new,
                event_hash=event_hash,
                eff_kind=eff_kind,
                rec_key=rec_key,
                persist=persist,
                is_early=is_early,
                is_pre_vib=is_pre_vib,
                is_pre_ts_vib=is_pre_ts_vib,
                ea_ev=ea_ev,
                taw_ev=taw_ev,
                buffer_ev=buffer_ev,
            )
        elif event is None or isinstance(event, str):
            old_new.found_fail()
            if persist:
                self.persistence()
            else:
                self._append_journal(
                    {"op": "record_fail", "kind": eff_kind, "key": rec_key}
                )
            result = "fail"
        elif isinstance(event, EventBase):
            result, event_hash = self._commit_found_event_object(
                event,
                old_new,
                eff_kind=eff_kind,
                rec_key=rec_key,
                for_cluster=for_cluster,
                for_system=for_system,
                persist=persist,
                env_hop=env_hop,
                already_simplified=already_simplified,
                ea_ev=ea_ev,
                taw_ev=taw_ev,
                buffer_ev=buffer_ev,
                ts_disp_flat=ts_disp_flat,
                ts_mode_flat=ts_mode_flat,
                extra_kwargs=kwargs,
            )
        else:
            raise ValueError(f"Unknown event type: {type(event)}")

        self._append_found_csv_and_audit(
            old_new=old_new,
            for_cluster=for_cluster,
            for_system=for_system,
            for_gas=for_gas,
            result=result,
            event_hash=event_hash,
            matched_event_hash=matched_event_hash,
            taw_ev=taw_ev if eff_kind == "dimer" else None,
            audit=audit,
        )
        return result

    def _append_found_csv_and_audit(
        self,
        *,
        old_new: OldNewRecorder4Confidence,
        for_cluster: str,
        for_system: str,
        for_gas: str,
        result: str,
        event_hash: str,
        matched_event_hash: str | None,
        taw_ev: float | None = None,
        audit: AttemptAuditRecord | None,
    ) -> None:
        """Append ``exploration.csv`` row and optional audit line."""
        min_found = (
            old_new.min_hit_count(taw_ev=taw_ev)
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
            taw_ev=taw_ev,
        )
        csv_line = info.to_csv_line() + "\n"
        if self.__batch_io_depth > 0:
            self.__buf_exploration_csv.append(csv_line)
        else:
            with self.__path_exploration_recorder.open("a") as f:
                f.write(csv_line)
        if audit is not None:
            if event_hash:
                audit.event_hash = event_hash
            if result == "high_barrier":
                audit.outcome = "high_barrier"
            elif result == "fail":
                audit.outcome = "fail"
            elif matched_event_hash is None:
                audit.outcome = (
                    "new" if str(result).startswith("new") else "old"
                )
            self.record_audit(audit)

    def _resolve_conformer_event_key(
        self,
        event: EventBase,
    ) -> tuple[str, bool]:
        """Resolve stored ``key_rxn`` supporting conformer multi-pathways.

        If ``event.hash`` already exists with a distinct electronic barrier or
        reaction energy (``> conformer_energy_tol``), allocates a suffixed key
        ``<hash>#p1``, ``<hash>#p2``, ... so lower-barrier conformer/isomer
        transition states are never silently discarded.
        """
        base_hash = event.hash
        if not self.__metadata.has(base_hash):
            return base_hash, True
        tol = float(
            getattr(self.__metadata.basic, "conformer_energy_tol", 0.05)
        )
        cand_fp = compute_event_fingerprint(
            event_hash=base_hash, r=event.R, p=event.P, t=event.T, g=event.G
        )
        if tol <= 0.0 or (cand_fp.Ea_elec is None and cand_fp.dE_elec is None):
            return base_hash, False

        def _matches_existing(existing_key: str) -> bool:
            fp = self.__event_fingerprints.get(existing_key)
            if fp is None:
                info = self.__metadata.read(existing_key)
                if cand_fp.Ea_elec is not None and np.isfinite(info.Ea_forword):
                    ea_min = min(
                        float(info.Ea_forword), float(info.Ea_reversed)
                    )
                    if abs(float(cand_fp.Ea_elec) - ea_min) > tol:
                        return False
                return not (
                    cand_fp.dE_elec is not None
                    and np.isfinite(info.dE)
                    and abs(float(cand_fp.dE_elec) - abs(float(info.dE))) > tol
                )
            if (
                fp.Ea_elec is not None
                and cand_fp.Ea_elec is not None
                and abs(float(cand_fp.Ea_elec) - float(fp.Ea_elec)) > tol
            ):
                return False
            return not (
                fp.dE_elec is not None
                and cand_fp.dE_elec is not None
                and abs(float(cand_fp.dE_elec) - float(fp.dE_elec)) > tol
            )

        if _matches_existing(base_hash):
            return base_hash, False
        idx = 1
        while True:
            cand_key = f"{base_hash}#p{idx}"
            if not self.__metadata.has(cand_key):
                return cand_key, True
            if _matches_existing(cand_key):
                return cand_key, False
            idx += 1

    def _write_event_with_key(
        self,
        event: EventBase,
        for_cluster: str,
        for_system: str,
        *,
        persist: bool = True,
        **kwargs: Any,
    ) -> tuple[str, bool]:
        """Write ``event`` (allocating ``#pN`` if distinct conformer)."""
        del kwargs
        if self.__remote_mode is True:
            raise RuntimeError("this function is not supported in remote mode.")
        if isinstance(event, Desorption):
            event = event.reversed
        elif isinstance(event, ReactionER) and not event.is_gas_uptake:
            event = ActivatedAdsorption(
                R=event.P,
                T=event.T,
                G=event.G,
                P=event.R,
                check_frequency=event.check_frequency,
            )
        if not isinstance(
            event, Adsorption | Reaction | ActivatedAdsorption | ReactionER
        ):
            raise TypeError(
                f"Unknown event type: {type(event)}. Supported: Adsorption, "
                "Desorption, ActivatedAdsorption, Reaction, ReactionER."
            )
        if event.G is not None and event.R.natoms >= event.P.natoms:
            raise ValueError(
                f"Event {event._string()} with gas must be stored in "
                "gas-uptake orientation (len(R) < len(P))."
            )

        stored_key, is_new = self._resolve_conformer_event_key(event)
        if not is_new:
            self.__metadata.rxn_count_add_one(stored_key)
            return stored_key, False

        self.__metadata.write(
            event,
            for_cluster,
            for_system,
            key_override=None if stored_key == event.hash else stored_key,
        )
        try:
            self.write_sysgraph(event.R, "minima")
            self.write_sysgraph(event.P, "minima")
            if event.G is not None:
                self.write_sysgraph(event.G, "gas")
            if event.T is not None:
                self.write_sysgraph(event.T, "ts")
            self.__event_fingerprints[stored_key] = compute_event_fingerprint(
                event_hash=stored_key,
                r=event.R,
                p=event.P,
                t=event.T,
                g=event.G,
            )
            self.__fingerprints_dirty = True
            if persist:
                self.persistence()
            return stored_key, True
        except Exception as e:
            for k in type(self.__metadata.table).model_fields:
                v = getattr(self.__metadata.table, k)
                if isinstance(v, list):
                    v.pop(-1)
            k = (
                event._string()
                .replace(" ", "")
                .replace(">", "")
                .replace(":", "_")
            )
            event.R.write_npz(f"{k}-R.npz")  # type: ignore
            event.P.write_npz(f"{k}-P.npz")  # type: ignore
            if event.G is not None:
                event.G.write_npz(f"{k}-G.npz")  # type: ignore
            if event.T is not None:
                event.T.write_npz(f"{k}-T.npz")  # type: ignore
            self.persistence()
            raise e

    def write_event(
        self,
        event: EventBase,
        for_cluster: str,
        for_system: str,
        *,
        persist: bool = True,
        **kwargs: Any,
    ) -> bool:
        _, is_new = self._write_event_with_key(
            event,
            for_cluster,
            for_system,
            persist=persist,
            **kwargs,
        )
        return is_new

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
            self.__sysgraph_cache.move_to_end(cache_key)
            return cached
        graph: SysGraph
        if t_low == "minima":
            target_cls = (
                SysGraph if return_sysgraph_for_minima_or_ts else Cluster
            )
            graph = self.__db_minima.get_graph(key, cls=target_cls)
        elif t_low == "ts":
            target_cls = (
                SysGraph if return_sysgraph_for_minima_or_ts else Cluster
            )
            graph = self.__db_ts.get_graph(key, cls=target_cls)
        elif t_low == "gas":
            graph = self.__db_gas.get_graph(key, cls=Gas)
        elif t_low == "system":
            graph = self.__db_system.get_graph(key, cls=System)
        elif t_low == "cluster":
            graph = self.__db_cluster.get_graph(key, cls=Cluster)
        else:
            raise ValueError(f"Unknown type: {type}")
        est_bytes = max(256, graph.natoms * 96 + graph.nbonds * 24)
        while self.__sysgraph_cache and (
            len(self.__sysgraph_cache) >= self.__sysgraph_cache_max
            or (
                self.__sysgraph_cache_bytes + est_bytes
                > self.__sysgraph_cache_max_bytes
            )
        ):
            _, evicted = self.__sysgraph_cache.popitem(last=False)
            self.__sysgraph_cache_bytes = max(
                0,
                self.__sysgraph_cache_bytes
                - max(256, evicted.natoms * 96 + evicted.nbonds * 24),
            )
        self.__sysgraph_cache[cache_key] = graph
        self.__sysgraph_cache_bytes += est_bytes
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
            for ck_ev in ((t_low, key, True), (t_low, key, False)):
                ev = self.__sysgraph_cache.pop(ck_ev, None)
                if ev is not None:
                    self.__sysgraph_cache_bytes = max(
                        0,
                        self.__sysgraph_cache_bytes
                        - max(256, ev.natoms * 96 + ev.nbonds * 24),
                    )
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
