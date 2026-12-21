from __future__ import annotations

import os
import weakref
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, override

from rxnetgen.parallel._base import ParallelExecutorABC

try:
    os.environ["RAY_DEDUP_LOGS"] = "0"

    import ray

    _RAY_AVAILABLE = True
except ImportError:  # pragma: no cover - exercised when ray absent
    ray = None  # type: ignore[assignment]
    _RAY_AVAILABLE = False
if TYPE_CHECKING:
    import ray  # type: ignore


###############################################################################
# NOTE: `from __future__ import annotations` above is required, *not* optional.
# `ray` is an optional dependency (the `rxnetgen[ray]` extra), so when it
# is absent this module sets `ray = None`.  Without
# postponed evaluation the `-> ray.ObjectRef` annotations below would be
# evaluated eagerly at class-definition time and raise
# `AttributeError: 'NoneType' object has no attribute 'ObjectRef'`, which makes
# `import rxnetgen.parallel` (and therefore `rxnetgen-run`)
# fail on any installation that does not happen to have ray installed.


def ray_wait_ready(
    refs: list[Any],
    *,
    max_returns: int = 16,
    timeout: float | None = 0.0,
    **kwargs: Any,
) -> tuple[list[Any], list[Any]]:
    """Block until >=1 Ray ref completes, then drain any extra ready refs."""
    if not refs:
        return [], []
    n_req = min(max(1, int(max_returns)), len(refs))
    if timeout is None:
        done, remaining = ray.wait(  # type: ignore
            refs, num_returns=n_req, **kwargs
        )
        return list(done), list(remaining)
    done, remaining = ray.wait(  # type: ignore
        refs, num_returns=1, **kwargs
    )
    if n_req > 1 and remaining:
        extra, remaining = ray.wait(  # type: ignore
            remaining,
            num_returns=min(n_req - 1, len(remaining)),
            timeout=0.0,
            **kwargs,
        )
        if extra:
            done = list(done) + list(extra)
    return list(done), list(remaining)


class RayExecutor(ParallelExecutorABC):
    """An executor backed by :mod:`ray`."""

    @override
    def __init__(
        self,
        *,
        nworkers: int | None = None,
        ncpus_for_tasks: int = 1,
        **kwargs,
    ) -> None:
        self.ncpus_for_tasks = ncpus_for_tasks
        self._remote_fn_cache: dict[int, tuple[weakref.ref, Any]] = {}
        if not _RAY_AVAILABLE:
            raise ImportError(
                "ray is not installed. Install it with: "
                "pip install 'rxnetgen[ray]'"
            )
        if not ray.is_initialized():  # type: ignore
            init_kw = dict(kwargs)
            if "RAY_ADDRESS" not in os.environ and "address" not in init_kw:
                if "RAY_ENABLE_UV_RUN_RUNTIME_ENV" not in os.environ:
                    os.environ["RAY_ENABLE_UV_RUN_RUNTIME_ENV"] = "0"
                    try:
                        from ray._private import ray_constants

                        ray_constants.RAY_ENABLE_UV_RUN_RUNTIME_ENV = False
                    except Exception:
                        pass
                init_kw.setdefault("num_cpus", nworkers)
                if (
                    "RXNETGEN_RAY_DASHBOARD" not in os.environ
                    and "include_dashboard" not in init_kw
                ):
                    init_kw["include_dashboard"] = False
            ray.init(  # type: ignore
                ignore_reinit_error=True,
                **init_kw,
            )

    @override
    def submit(
        self,
        func: Callable[..., Any],
        *args: Any,
        **kwargs: Any,
    ) -> ray.ObjectRef:  # type: ignore
        key = id(func)
        entry = self._remote_fn_cache.get(key)
        if entry is not None:
            func_ref, remote_fn = entry  # type: ignore
            if func_ref() is func:  # func alive and cache hit
                return remote_fn.remote(*args, **kwargs)
            # id reused or func recycled, clean up cache
            del self._remote_fn_cache[key]

        remote_fn = ray.remote(func).options(  # type: ignore
            num_cpus=self.ncpus_for_tasks,
        )
        try:
            func_ref = weakref.ref(func)  # type: ignore
        except TypeError:

            def func_ref() -> Callable[..., Any]:  # type: ignore
                return func

        self._remote_fn_cache[key] = (func_ref, remote_fn)  # type: ignore
        return remote_fn.remote(*args, **kwargs)

    @override
    def get(self, future: ray.ObjectRef) -> Any:  # type: ignore
        return ray.get(future)  # type: ignore

    @override
    def cancel(self, future: ray.ObjectRef) -> None:  # type: ignore
        ray.cancel(future, force=True, recursive=True)  # type: ignore

    @override
    def wait(
        self,
        futures: list[ray.ObjectRef],  # type: ignore
        *,
        timeout: float | None = None,
        **kwargs,
    ) -> tuple[Any, list[ray.ObjectRef]]:  # type: ignore
        num_returns = kwargs.pop("num_returns", 1)
        done, unfinished = ray.wait(  # type: ignore
            futures,
            timeout=timeout,
            num_returns=num_returns,
            **kwargs,
        )
        if len(done) == 0:
            raise TimeoutError(
                "ray.wait() returned no finished task "
                f"within timeout={timeout!r}."
            )
        # `ray.wait` defaults to `num_returns=1`, but a caller may ask for
        # more.  Keep every finished ref accounted for so that no completed
        # result is silently dropped from the caller's work queue.
        return ray.get(done[0]), list(unfinished) + list(done[1:])  # type: ignore

    @override
    def wait_batch(
        self,
        futures: list[ray.ObjectRef],  # type: ignore
        *,
        max_returns: int = 16,
        timeout: float | None = 0.0,
        **kwargs,
    ) -> tuple[list[Any], list[ray.ObjectRef]]:  # type: ignore
        """Wake immediately on first completion and drain ready refs."""
        done, remaining = ray_wait_ready(
            futures, max_returns=max_returns, timeout=timeout, **kwargs
        )
        if not done:
            return [], remaining
        return list(ray.get(done)), remaining  # type: ignore

    @override
    def map(self, fn, *iterables, timeout=None, chunksize=1) -> list[Any]:
        return ray.get(
            [self.submit(fn, *args) for args in zip(*iterables, strict=False)]
        )  # type: ignore
