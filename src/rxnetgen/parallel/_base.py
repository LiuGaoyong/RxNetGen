import concurrent.futures as cf
import os
import sys
from abc import ABC, abstractmethod
from typing import Any, override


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
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        try:
            torch_mod.set_num_threads(n)
        except Exception:
            pass


class ParallelExecutorABC(ABC):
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

    def shutdown(self, wait: bool = True) -> None:
        """Release resources held by the executor."""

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
        **kwargs,
    ) -> None:
        if (
            worker_ncpus is not None
            and int(worker_ncpus) > 0
            and "initializer" not in kwargs
        ):
            kwargs["initializer"] = pin_worker_threads
            kwargs["initargs"] = (int(worker_ncpus),)
        self.__executor = cf.ProcessPoolExecutor(
            max_workers=nworkers,
            **kwargs,
        )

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


class SerialExecutor(MultiprocessingExecutor):
    """Run tasks one at a time.

    .. warning::
        This is *not* an in-process executor: it delegates to a
        single-worker :class:`~concurrent.futures.ProcessPoolExecutor`, so
        every task and its arguments must be picklable and each call runs in a
        forked child process.  See the project bug report for the implications
        under Slurm.
    """

    @override
    def __init__(self, *a, **kw) -> None:
        super().__init__(nworkers=1)
