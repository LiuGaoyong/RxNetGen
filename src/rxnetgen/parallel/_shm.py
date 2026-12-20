"""Host-managed POSIX SharedMemory transport for large ``System`` objects.

Eliminates repeated multi-megabyte pickle copies of large ``System`` graphs
across ``MultiprocessingExecutor`` chunks while preventing ``resource_tracker``
orphan segments or premature unlinks on worker exit.
"""

from __future__ import annotations

from collections import OrderedDict
import dataclasses as dc
from multiprocessing import resource_tracker
from multiprocessing.shared_memory import SharedMemory
from typing import Any

import numpy as np
from graphatoms.system import System

from ._base import MultiprocessingExecutor
import contextlib

__all__ = ["SharedSystemHandle", "resolve_shared_system"]

_SHM_MIN_NATOMS = 256
_WORKER_SYS_CACHE_MAX = 4
_WORKER_SYS_CACHE: OrderedDict[str, System] = OrderedDict()


@dc.dataclass(frozen=True, slots=True)
class _ArraySliceSpec:
    offset: int
    shape: tuple[int, ...]
    dtype_str: str


@dc.dataclass(frozen=True, slots=True)
class _SharedSystemRef:
    """Compact pickleable descriptor pointing to a host ``SharedMemory``."""

    shm_name: str
    arrays: dict[str, _ArraySliceSpec]
    meta: dict[str, Any]

    def resolve(self) -> System:
        """Reconstruct or fetch cached ``System`` in a worker process."""
        cached = _WORKER_SYS_CACHE.get(self.shm_name)
        if cached is not None:
            _WORKER_SYS_CACHE.move_to_end(self.shm_name)
            return cached

        shm = SharedMemory(name=self.shm_name, create=False)
        try:
            # Unregister immediately in worker so worker shutdown never unlinks
            # a segment owned by the Driver process.
            shm_internal_name = getattr(shm, "_name", None)
            if shm_internal_name is not None:
                with contextlib.suppress(Exception):
                    resource_tracker.unregister(
                        shm_internal_name, "shared_memory"
                    )
            buf = shm.buf
            assert buf is not None
            decoded: dict[str, np.ndarray] = {}
            for key, spec in self.arrays.items():
                dt = np.dtype(spec.dtype_str)
                nbytes = int(np.prod(spec.shape)) * dt.itemsize
                view = np.ndarray(
                    spec.shape,
                    dtype=dt,
                    buffer=buf[spec.offset : spec.offset + nbytes],
                )
                decoded[key] = view.copy()
        finally:
            shm.close()

        kwargs: dict[str, Any] = dict(self.meta)
        kwargs.update(decoded)
        sys_obj = System(**kwargs)
        _WORKER_SYS_CACHE[self.shm_name] = sys_obj
        while len(_WORKER_SYS_CACHE) > _WORKER_SYS_CACHE_MAX:
            _WORKER_SYS_CACHE.popitem(last=False)
        return sys_obj


def resolve_shared_system(system: Any) -> Any:
    """Resolve a :class:`_SharedSystemRef` to :class:`System` if needed."""
    if isinstance(system, _SharedSystemRef):
        return system.resolve()
    return system


class SharedSystemHandle:
    """Driver-owned context manager exposing ``System`` via SharedMemory."""

    def __init__(
        self,
        system: System,
        *,
        enabled: bool = True,
        min_natoms: int = _SHM_MIN_NATOMS,
    ) -> None:
        self._system = system
        self._shm: SharedMemory | None = None
        self._payload: System | _SharedSystemRef = system
        if enabled and len(system) >= int(min_natoms):
            try:
                self._init_shm(system)
            except Exception:
                self._cleanup()
                self._payload = system

    @classmethod
    def for_executor(
        cls,
        system: System,
        executor: Any,
        *,
        min_natoms: int = _SHM_MIN_NATOMS,
    ) -> SharedSystemHandle:
        """Enable SharedMemory only when ``executor`` is multiprocessing."""
        return cls(
            system,
            enabled=isinstance(executor, MultiprocessingExecutor),
            min_natoms=min_natoms,
        )

    def _init_shm(self, system: System) -> None:
        raw_arrays: dict[str, np.ndarray] = {
            "numbers": np.ascontiguousarray(system.numbers),
            "positions": np.ascontiguousarray(system.positions),
        }
        for attr in (
            "pair",
            "distance",
            "is_outer",
            "is_fix",
            "is_adsorbate",
            "sticking",
            "cell",
            "pbc",
            "frequencies",
        ):
            val = getattr(system, attr, None)
            if isinstance(val, np.ndarray):
                raw_arrays[attr] = np.ascontiguousarray(val)

        specs: dict[str, _ArraySliceSpec] = {}
        offset = 0
        for key, arr in raw_arrays.items():
            # 8-byte alignment for SIMD/float64 reads
            if offset % 8 != 0:
                offset += 8 - (offset % 8)
            specs[key] = _ArraySliceSpec(
                offset=offset,
                shape=tuple(int(s) for s in arr.shape),
                dtype_str=arr.dtype.str,
            )
            offset += arr.nbytes

        shm = SharedMemory(create=True, size=max(64, offset))
        self._shm = shm
        buf = shm.buf
        assert buf is not None
        for key, arr in raw_arrays.items():
            sp = specs[key]
            dst = np.ndarray(
                sp.shape,
                dtype=arr.dtype,
                buffer=buf[sp.offset : sp.offset + arr.nbytes],
            )
            dst[...] = arr

        meta: dict[str, Any] = {
            "energy": system.energy,
            "fmax": system.fmax,
        }
        for attr in ("pbc", "cell"):
            if attr not in raw_arrays:
                val = getattr(system, attr, None)
                if val is not None:
                    meta[attr] = val

        self._payload = _SharedSystemRef(
            shm_name=shm.name,
            arrays=specs,
            meta=meta,
        )

    @property
    def payload(self) -> Any:
        """Return ``_SharedSystemRef`` or fallback ``System`` for workers."""
        return self._payload

    def _cleanup(self) -> None:
        shm = self._shm
        self._shm = None
        if shm is not None:
            with contextlib.suppress(Exception):
                shm.close()
            try:
                shm.unlink()
            except FileNotFoundError:
                pass
            except Exception:
                pass

    def __enter__(self) -> Any:
        return self._payload

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self._cleanup()
