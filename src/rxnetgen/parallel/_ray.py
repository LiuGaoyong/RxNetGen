"""Ray executor facade backed by :mod:`arrayff.parallel`."""

from __future__ import annotations

import os
import weakref
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, override

from arrayff.parallel.runtime import (
    ensure_ray_initialized,
    ray_available,
    ray_wait_ready as _arrayff_ray_wait_ready,
)

from rxnetgen.parallel._base import ParallelExecutorABC

_RAY_AVAILABLE = ray_available()
if _RAY_AVAILABLE:
    os.environ["RAY_DEDUP_LOGS"] = "0"
    import ray
else:  # pragma: no cover - exercised when ray absent
    ray = None  # type: ignore[assignment]
if TYPE_CHECKING:
    import ray  # type: ignore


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
    if timeout is None:
        n_req = min(max(1, int(max_returns)), len(refs))
        done, remaining = ray.wait(  # type: ignore[union-attr]
            refs, num_returns=n_req, **kwargs
        )
        return list(done), list(remaining)
    return _arrayff_ray_wait_ready(
        refs,
        max_returns=max_returns,
        timeout=None,
        **kwargs,
    )


class RayExecutor(ParallelExecutorABC):
    """An executor backed by :mod:`ray` via :mod:`arrayff.parallel`."""

    @override
    def __init__(
        self,
        *,
        nworkers: int | None = None,
        ncpus_for_tasks: int = 1,
        **kwargs: Any,
    ) -> None:
        self.ncpus_for_tasks = ncpus_for_tasks
        self._remote_fn_cache: dict[int, tuple[weakref.ref, Any]] = {}
        if not _RAY_AVAILABLE:
            raise ImportError(
                "ray is not installed. Install it with: "
                "pip install 'rxnetgen[ray]'"
            )
        if not ray.is_initialized():  # type: ignore[union-attr]
            init_kw = dict(kwargs)
            addr = init_kw.pop("address", None)
            if addr is None and "RAY_ADDRESS" in os.environ:
                addr = os.environ["RAY_ADDRESS"]
            include_dash = init_kw.pop(
                "include_dashboard",
                False if "RXNETGEN_RAY_DASHBOARD" not in os.environ else None,
            )
            num_cpus = init_kw.pop("num_cpus", nworkers)
            ensure_ray_initialized(
                address=addr,
                num_cpus=num_cpus if addr is None else None,
                include_dashboard=include_dash,
                disable_uv_runtime_env=(
                    "RAY_ENABLE_UV_RUN_RUNTIME_ENV" not in os.environ
                ),
                ignore_reinit_error=True,
                install_hint="pip install 'rxnetgen[ray]'",
                **init_kw,
            )

    @override
    def submit(
        self,
        func: Callable[..., Any],
        *args: Any,
        **kwargs: Any,
    ) -> ray.ObjectRef:  # type: ignore[name-defined]
        key = id(func)
        entry = self._remote_fn_cache.get(key)
        if entry is not None:
            func_ref, remote_fn = entry
            if func_ref() is func:
                return remote_fn.remote(*args, **kwargs)
            del self._remote_fn_cache[key]

        remote_fn = ray.remote(func).options(  # type: ignore[union-attr]
            num_cpus=self.ncpus_for_tasks,
        )
        try:
            func_ref = weakref.ref(func)
        except TypeError:

            def func_ref() -> Callable[..., Any]:  # type: ignore[misc]
                return func

        self._remote_fn_cache[key] = (func_ref, remote_fn)
        return remote_fn.remote(*args, **kwargs)

    @override
    def get(self, future: ray.ObjectRef) -> Any:  # type: ignore[name-defined,override]
        return ray.get(future)  # type: ignore[union-attr]

    @override
    def cancel(self, future: ray.ObjectRef) -> None:  # type: ignore[name-defined,override]
        ray.cancel(future, force=True, recursive=True)  # type: ignore[union-attr]

    @override
    def wait(
        self,
        futures: list[ray.ObjectRef],  # type: ignore[name-defined,override]
        *,
        timeout: float | None = None,
        **kwargs: Any,
    ) -> tuple[Any, list[ray.ObjectRef]]:  # type: ignore[name-defined]
        num_returns = kwargs.pop("num_returns", 1)
        done, unfinished = ray.wait(  # type: ignore[union-attr]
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
        return ray.get(done[0]), list(unfinished) + list(done[1:])  # type: ignore[union-attr]

    @override
    def wait_batch(
        self,
        futures: list[ray.ObjectRef],  # type: ignore[name-defined,override]
        *,
        max_returns: int = 16,
        timeout: float | None = 0.0,
        **kwargs: Any,
    ) -> tuple[list[Any], list[ray.ObjectRef]]:  # type: ignore[name-defined]
        done, remaining = ray_wait_ready(
            futures, max_returns=max_returns, timeout=timeout, **kwargs
        )
        if not done:
            return [], remaining
        return list(ray.get(done)), remaining  # type: ignore[union-attr]

    @override
    def map(
        self,
        fn: Any,
        *iterables: Any,
        timeout: float | None = None,
        chunksize: int = 1,
    ) -> list[Any]:
        del timeout, chunksize
        return list(
            ray.get(  # type: ignore[union-attr]
                [
                    self.submit(fn, *args)
                    for args in zip(*iterables, strict=False)
                ]
            )
        )
