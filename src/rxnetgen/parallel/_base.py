"""RxNetGen executor facade delegating to :mod:`arrayff.parallel`."""

from __future__ import annotations

import concurrent.futures as cf
import os
from abc import ABC, abstractmethod
from typing import Any, override

from arrayff.parallel.executors import (
    ProcessExecutor as _ArrayFFProcessExecutor,
    SerialExecutor as _ArrayFFSerialExecutor,
    _SerialFuture,
)
from arrayff.parallel.threads import limit_threads


def pin_worker_threads(ncpus: int) -> None:
    """Pin OpenMP, BLAS, and PyTorch threads via ``arrayff.parallel``."""
    limit_threads(max(1, int(ncpus)), overwrite=True)


def _mp_init_worker(
    worker_ncpus: int | None = None,
    worker_config: Any = None,
) -> None:
    """Initialize a multiprocessing worker: pin threads & warm calculator."""
    if worker_ncpus is not None and int(worker_ncpus) > 0:
        pin_worker_threads(int(worker_ncpus))
    if worker_config is not None:
        try:
            from rxnetgen.runner.common._helper import (
                get_calculator,
                set_worker_config,
            )

            set_worker_config(worker_config)
            if getattr(worker_config, "calculator", None) is not None:
                get_calculator(worker_config)
        except Exception:
            pass


class ParallelExecutorABC(ABC):
    @property
    def nworkers(self) -> int:
        """Number of concurrent worker slots exposed by this executor."""
        return 1

    @property
    def has_worker_config(self) -> bool:
        """Whether workers already cached the run's ``Config`` in-process."""
        return False

    @abstractmethod
    def __init__(self, *, nworkers: int | None = None, **kwargs: Any) -> None:
        """Initialize the parallel executor."""

    @abstractmethod
    def submit(
        self,
        func: Any,
        *args: Any,
        **kwargs: Any,
    ) -> object:
        """Schedule ``func(*args, **kwargs)`` and return a future handle."""

    @abstractmethod
    def get(self, future: object) -> Any:
        """Return the result of the remote execution."""

    @abstractmethod
    def cancel(self, future: object) -> None:
        """Cancel the execution of the remote task."""

    @abstractmethod
    def wait(
        self,
        futures: list[object],
        *,
        timeout: float | None = None,
        **kwargs: Any,
    ) -> tuple[Any, list[object]]:
        """Wait for one finished task; return ``(result, remaining)``."""

    @abstractmethod
    def map(
        self,
        fn: Any,
        *iterables: Any,
        timeout: float | None = None,
        chunksize: int = 1,
    ) -> list[Any]:
        """Map ``fn`` across ``iterables`` preserving order."""

    def wait_batch(
        self,
        futures: list[object],
        *,
        max_returns: int = 16,
        timeout: float | None = None,
        **kwargs: Any,
    ) -> tuple[list[Any], list[object]]:
        """Wait for one or more completed tasks without artificial sleep."""
        if not futures:
            return [], []
        res, remaining = self.wait(futures, timeout=timeout, **kwargs)
        return [res], remaining

    def shutdown(self, wait: bool = True) -> None:
        """Release resources held by the executor (no-op by default)."""
        del wait

    def __enter__(self) -> ParallelExecutorABC:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.shutdown(wait=True)


class MultiprocessingExecutor(ParallelExecutorABC):
    """Process executor backed by ``arrayff.parallel.ProcessExecutor``."""

    @override
    def __init__(
        self,
        *,
        nworkers: int | None = None,
        worker_ncpus: int | None = None,
        worker_config: Any = None,
        **kwargs: Any,
    ) -> None:
        eff_workers = (
            max(1, int(nworkers))
            if nworkers is not None and int(nworkers) > 0
            else max(1, os.cpu_count() or 1)
        )
        self._nworkers = eff_workers
        self._has_worker_config = False
        user_init = kwargs.pop("initializer", None)
        user_initargs = tuple(kwargs.pop("initargs", ()))
        mp_ctx = kwargs.pop("mp_context", None)
        if mp_ctx is not None and not isinstance(mp_ctx, str):
            mp_ctx = getattr(mp_ctx, "_name", None)
        eff_threads = (
            max(1, int(worker_ncpus))
            if worker_ncpus is not None and int(worker_ncpus) > 0
            else 1
        )
        if user_init is None and (
            (worker_ncpus is not None and int(worker_ncpus) > 0)
            or worker_config is not None
        ):
            user_init = _mp_init_worker
            user_initargs = (
                int(worker_ncpus)
                if worker_ncpus is not None and int(worker_ncpus) > 0
                else None,
                worker_config,
            )
            self._has_worker_config = worker_config is not None
        self._inner = _ArrayFFProcessExecutor(
            nworkers=eff_workers,
            worker_threads=eff_threads,
            initializer=user_init,
            initargs=user_initargs,
            mp_context=mp_ctx,
        )

    @property
    @override
    def nworkers(self) -> int:
        return self._nworkers

    @property
    @override
    def has_worker_config(self) -> bool:
        return self._has_worker_config

    @override
    def submit(self, func: Any, *args: Any, **kwargs: Any) -> cf.Future[Any]:
        return self._inner.submit(func, *args, **kwargs)

    @override
    def get(self, future: cf.Future[Any]) -> Any:  # type: ignore[override]
        return self._inner.get(future)

    @override
    def cancel(self, future: cf.Future[Any]) -> None:  # type: ignore[override]
        self._inner.cancel(future)

    @override
    def wait(  # type: ignore[override]
        self,
        futures: list[cf.Future[Any]],
        *,
        timeout: float | None = None,
        **kwargs: Any,
    ) -> tuple[Any, list[cf.Future[Any]]]:
        del kwargs
        done, undone = self._inner.wait(
            futures, return_when="FIRST_COMPLETED", timeout=timeout
        )
        if not done:
            raise TimeoutError(
                "concurrent.futures.wait() returned no finished task "
                f"within timeout={timeout!r}."
            )
        return self.get(done[0]), undone + done[1:]

    @override
    def wait_batch(  # type: ignore[override]
        self,
        futures: list[cf.Future[Any]],
        *,
        max_returns: int = 16,
        timeout: float | None = None,
        **kwargs: Any,
    ) -> tuple[list[Any], list[cf.Future[Any]]]:
        del kwargs
        if not futures:
            return [], []
        done, remaining = self._inner.wait_batch(
            futures, max_returns=max_returns, timeout=timeout
        )
        if not done:
            raise TimeoutError(
                "concurrent.futures.wait() returned no finished task "
                f"within timeout={timeout!r}."
            )
        return [self.get(f) for f in done], remaining

    @override
    def map(
        self,
        fn: Any,
        *iterables: Any,
        timeout: float | None = None,
        chunksize: int = 1,
    ) -> list[Any]:
        return list(
            self._inner._pool.map(
                fn,
                *iterables,
                timeout=timeout,
                chunksize=chunksize,
            )
        )

    @override
    def shutdown(self, wait: bool = True) -> None:
        self._inner.shutdown(wait=wait)


class SerialExecutor(ParallelExecutorABC):
    """In-process serial executor backed by ``arrayff.parallel``."""

    @override
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        del args, kwargs
        self._inner = _ArrayFFSerialExecutor()

    @property
    @override
    def nworkers(self) -> int:
        return 1

    @override
    def submit(self, func: Any, *args: Any, **kwargs: Any) -> _SerialFuture:
        return self._inner.submit(func, *args, **kwargs)

    @override
    def get(self, future: _SerialFuture) -> Any:  # type: ignore[override]
        return self._inner.get(future)

    @override
    def cancel(self, future: _SerialFuture) -> None:  # type: ignore[override]
        self._inner.cancel(future)

    @override
    def wait(  # type: ignore[override]
        self,
        futures: list[_SerialFuture],
        *,
        timeout: float | None = None,
        **kwargs: Any,
    ) -> tuple[Any, list[_SerialFuture]]:
        del timeout, kwargs
        if not futures:
            raise ValueError("futures list is empty.")
        done, pending = self._inner.wait(futures, return_when="FIRST_COMPLETED")
        return self.get(done[0]), pending

    @override
    def wait_batch(  # type: ignore[override]
        self,
        futures: list[_SerialFuture],
        *,
        max_returns: int = 16,
        timeout: float | None = None,
        **kwargs: Any,
    ) -> tuple[list[Any], list[_SerialFuture]]:
        del max_returns, timeout, kwargs
        if not futures:
            return [], []
        done, pending = self._inner.wait_batch(futures)
        return [self.get(f) for f in done], pending

    @override
    def map(
        self,
        fn: Any,
        *iterables: Any,
        timeout: float | None = None,
        chunksize: int = 1,
    ) -> list[Any]:
        del timeout, chunksize
        return [fn(*args) for args in zip(*iterables, strict=False)]

    @override
    def shutdown(self, wait: bool = True) -> None:
        self._inner.shutdown(wait=wait)
