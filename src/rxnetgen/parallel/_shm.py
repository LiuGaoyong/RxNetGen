"""Host-managed POSIX SharedMemory transport for large ``System`` objects.

Delegates SharedMemory segment packing, alignment and ``resource_tracker``
lifecycle to :mod:`arrayff.parallel.shm` and field serialization to
:meth:`graphatoms.system.SysGraph.to_array_bundle` / ``from_array_bundle``.
"""

from __future__ import annotations

from collections import OrderedDict
import dataclasses as dc
from typing import Any

from arrayff.parallel.shm import (
    SharedArrayBundle,
    SharedArrayRef,
    resolve_shared_arrays,
)
from graphatoms.system import System

from ._base import MultiprocessingExecutor

__all__ = ["SharedSystemHandle", "resolve_shared_system"]

_SHM_MIN_NATOMS = 256
_WORKER_SYS_CACHE_MAX = 4
_WORKER_SYS_CACHE: OrderedDict[str, System] = OrderedDict()


@dc.dataclass(frozen=True, slots=True)
class _SharedSystemRef:
    """Compact pickleable descriptor for a host ``SharedArrayBundle``."""

    array_ref: SharedArrayRef

    @property
    def shm_name(self) -> str:
        return self.array_ref.shm_name

    def resolve(self) -> System:
        """Reconstruct or fetch cached ``System`` in a worker process."""
        cached = _WORKER_SYS_CACHE.get(self.shm_name)
        if cached is not None:
            _WORKER_SYS_CACHE.move_to_end(self.shm_name)
            return cached
        arrays, meta = resolve_shared_arrays(
            self.array_ref, cache=False, readonly=True
        )
        sys_obj = System.from_array_bundle(arrays, meta)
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
        self._bundle: SharedArrayBundle | None = None
        self._payload: System | _SharedSystemRef = system
        if enabled and len(system) >= int(min_natoms):
            try:
                arrays, meta = system.to_array_bundle()
                self._bundle = SharedArrayBundle(arrays, meta=meta)
                self._payload = _SharedSystemRef(array_ref=self._bundle.ref)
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

    @property
    def payload(self) -> Any:
        """Return ``_SharedSystemRef`` or fallback ``System`` for workers."""
        return self._payload

    def _cleanup(self) -> None:
        bundle = self._bundle
        self._bundle = None
        if bundle is not None:
            bundle.close()

    def __enter__(self) -> Any:
        return self._payload

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self._cleanup()
