import concurrent.futures as cf
import multiprocessing as mp
import os
import sys
from abc import ABC, abstractmethod
from typing import Any, override
import contextlib


def pin_worker_threads(ncpus: int) -> None:
    """Pin OpenMP, BLAS, and PyTorch intra-op threads to ``ncpus``."""
    n = max(1, int(ncpus))
    n_str = str(n)
    for var in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ[var] = n_str
    try:
        import threadpoolctl  # type: ignore[import-not-found]

        threadpoolctl.threadpool_limits(limits=n)
    except Exception:
        pass
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        with contextlib.suppress(Exception):
            torch_mod.set_num_threads(n)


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
    def __init__(self, *, nworkers: int | None = None, **kwargs) -> None:
        """Initialize the parallel executor.

        Args:
            nworkers: The number of workers to use. If None, then
                the number of workers is determined automatically.
        """

    @abstractmethod
    def submit(
        self,
        func,
        *args,
        **kwargs,
    ) -> object:
        """Schedules the callable, fn, to be executed as fn(*args, **kwargs).

        returns a Future object representing the execution of the callable.
        """

    @abstractmethod
    def get(self, future: object) -> Any:
        """Returns the result of the remote execution."""

    @abstractmethod
    def cancel(self, future: object) -> None:
        """Cancel the execution of the remote task."""

    @abstractmethod
    def wait(
        self,
        futures: list[object],
        *,
        timeout: float | None = None,
        **kwargs,
    ) -> tuple[Any, list[object]]:
        """Wait for the completion of the remote tasks.

        Returns: A tuple of result and remaining futures.
            First element is the result of the first completed task.
            Second element is the remaining futures.
        """

    @abstractmethod
    def map(self, fn, *iterables, timeout=None, chunksize=1) -> list[Any]:
        """Returns an iterator equivalent to map(fn, iter).

        Args:
            fn: A callable that will take as many arguments as there are
                passed iterables.
            timeout: The maximum number of seconds to wait. If None, then there
                is no limit on the wait time.
            chunksize: The size of the chunks the iterable will be broken into
                before being passed to a child process. This argument is only
                used by ProcessPoolExecutor; it is ignored by
                ThreadPoolExecutor.

        Returns:
            An iterator equivalent to: map(func, *iterables) but the calls may
            be evaluated out-of-order.

        Raises:
            TimeoutError: If the entire result iterator could not be generated
                before the given timeout.
            Exception: If fn(*args) raises for any values.
        """

    def wait_batch(
        self,
        futures: list[object],
        *,
        max_returns: int = 16,
        timeout: float | None = None,
        **kwargs,
    ) -> tuple[list[Any], list[object]]:
        """Wait for one or more completed tasks without artificial sleep."""
        if not futures:
            return [], []
        res, remaining = self.wait(futures, timeout=timeout, **kwargs)
        return [res], remaining

    def shutdown(self, wait: bool = True) -> None:
        """Release resources held by the executor (no-op by default)."""
        del wait

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.shutdown(wait=True)


class MultiprocessingExecutor(ParallelExecutorABC):
    @override
    def __init__(
        self,
        *,
        nworkers: int | None = None,
        worker_ncpus: int | None = None,
        worker_config: Any = None,
        **kwargs,
    ) -> None:
        eff_workers = (
            max(1, int(nworkers))
            if nworkers is not None and int(nworkers) > 0
            else max(1, os.cpu_count() or 1)
        )
        self._nworkers = eff_workers
        self._has_worker_config = False
        if "initializer" not in kwargs and (
            (worker_ncpus is not None and int(worker_ncpus) > 0)
            or worker_config is not None
        ):
            kwargs["initializer"] = _mp_init_worker
            kwargs["initargs"] = (
                int(worker_ncpus)
                if worker_ncpus is not None and int(worker_ncpus) > 0
                else None,
                worker_config,
            )
            self._has_worker_config = worker_config is not None
        if "mp_context" not in kwargs and sys.platform.startswith("linux"):
            with contextlib.suppress(ValueError):
                kwargs["mp_context"] = mp.get_context("forkserver")
        self.__executor = cf.ProcessPoolExecutor(
            max_workers=eff_workers,
            **kwargs,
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
    def submit(self, func, *args, **kwargs) -> cf.Future:
        return self.__executor.submit(func, *args, **kwargs)

    @override
    def get(self, future: cf.Future) -> Any:  # type: ignore[override]
        return future.result()

    @override
    def cancel(self, future: cf.Future) -> None:  # type: ignore[override]
        future.cancel()

    @override
    def wait(  # type: ignore[override]
        self,
        futures: list[cf.Future],
        *,
        timeout: float | None = None,
        **kwargs,
    ) -> tuple[Any, list[cf.Future]]:
        done, undone = cf.wait(
            futures,
            return_when=cf.FIRST_COMPLETED,
            timeout=timeout,
        )
        if len(done) == 0:
            raise TimeoutError(
                "concurrent.futures.wait() returned no finished task "
                f"within timeout={timeout!r}."
            )
        # `FIRST_COMPLETED` may return *several* futures at once.  Only one
        # result can be returned by this API, so the other already-finished
        # futures must be pushed back into the remaining list; otherwise their
        # results are silently dropped by callers that loop until the list is
        # empty.
        done = list(done)
        return self.get(done[0]), list(undone) + done[1:]  # type: ignore[override]

    @override
    def wait_batch(  # type: ignore[override]
        self,
        futures: list[cf.Future],
        *,
        max_returns: int = 16,
        timeout: float | None = None,
        **kwargs,
    ) -> tuple[list[Any], list[cf.Future]]:
        """Drain all already-completed futures in one batch without sleeping."""
        if not futures:
            return [], []
        done, undone = cf.wait(
            futures,
            return_when=cf.FIRST_COMPLETED,
            timeout=timeout,
        )
        if len(done) == 0:
            raise TimeoutError(
                "concurrent.futures.wait() returned no finished task "
                f"within timeout={timeout!r}."
            )
        done_list = list(done)
        limit = max(1, int(max_returns))
        ready = done_list[:limit]
        overflow = done_list[limit:]
        return [self.get(f) for f in ready], list(undone) + overflow

    @override
    def map(self, fn, *iterables, timeout=None, chunksize=1) -> list[Any]:
        return list(
            self.__executor.map(
                fn,
                *iterables,
                timeout=timeout,
                chunksize=chunksize,
            )
        )

    @override
    def shutdown(self, wait: bool = True) -> None:
        self.__executor.shutdown(wait=wait)


class _SerialFuture:
    """Lightweight lazy in-process Future for :class:`SerialExecutor`."""

    __slots__ = (
        "_fn",
        "_args",
        "_kwargs",
        "_executed",
        "_cancelled",
        "_result",
        "_exception",
    )

    def __init__(self, fn, args: tuple[Any, ...], kwargs: dict[str, Any]):
        self._fn = fn
        self._args = args
        self._kwargs = kwargs
        self._executed = False
        self._cancelled = False
        self._result: Any = None
        self._exception: BaseException | None = None

    def _run(self) -> None:
        if self._executed or self._cancelled:
            return
        self._executed = True
        fn = self._fn
        args = self._args
        kwargs = self._kwargs
        # Release input references once executed so memory is freed promptly.
        self._fn = None
        self._args = ()
        self._kwargs = {}
        try:
            self._result = fn(*args, **kwargs)
        except BaseException as exc:
            self._exception = exc

    def cancel(self) -> bool:
        if self._executed:
            return False
        self._cancelled = True
        self._fn = None
        self._args = ()
        self._kwargs = {}
        return True

    def cancelled(self) -> bool:
        return self._cancelled

    def done(self) -> bool:
        return self._executed or self._cancelled

    def result(self, timeout: float | None = None) -> Any:
        del timeout
        if self._cancelled:
            raise cf.CancelledError()
        self._run()
        if self._exception is not None:
            raise self._exception
        return self._result

    def exception(self, timeout: float | None = None) -> BaseException | None:
        del timeout
        if self._cancelled:
            raise cf.CancelledError()
        self._run()
        return self._exception


class SerialExecutor(ParallelExecutorABC):
    """True zero-overhead in-process serial executor.

    Executes submitted tasks directly in the current Python process without
    spawning a child process or pickling arguments/results, sharing the warm
    in-process calculator cache and allowing unexecuted futures to be canceled.
    """

    @override
    def __init__(self, *args, **kwargs) -> None:
        del args, kwargs

    @property
    @override
    def nworkers(self) -> int:
        return 1

    @override
    def submit(self, func, *args, **kwargs) -> _SerialFuture:
        return _SerialFuture(func, args, kwargs)

    @override
    def get(self, future: _SerialFuture) -> Any:  # type: ignore[override]
        return future.result()

    @override
    def cancel(self, future: _SerialFuture) -> None:  # type: ignore[override]
        future.cancel()

    @override
    def wait(  # type: ignore[override]
        self,
        futures: list[_SerialFuture],
        *,
        timeout: float | None = None,
        **kwargs,
    ) -> tuple[Any, list[_SerialFuture]]:
        del timeout, kwargs
        if not futures:
            raise ValueError("futures list is empty.")
        head = futures[0]
        return head.result(), list(futures[1:])

    @override
    def wait_batch(  # type: ignore[override]
        self,
        futures: list[_SerialFuture],
        *,
        max_returns: int = 16,
        timeout: float | None = None,
        **kwargs,
    ) -> tuple[list[Any], list[_SerialFuture]]:
        del max_returns, timeout, kwargs
        if not futures:
            return [], []
        # Execute one task per call so callers can check early-stopping
        # criteria immediately without running superfluous queued tasks.
        head = futures[0]
        return [head.result()], list(futures[1:])

    @override
    def map(self, fn, *iterables, timeout=None, chunksize=1) -> list[Any]:
        del timeout, chunksize
        return [fn(*args) for args in zip(*iterables, strict=False)]

    @override
    def shutdown(self, wait: bool = True) -> None:
        del wait
