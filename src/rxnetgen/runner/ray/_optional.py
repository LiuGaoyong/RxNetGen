"""Optional-Ray import handling backed by :mod:`arrayff.parallel.runtime`."""

from __future__ import annotations

from arrayff.parallel.runtime import ray_available

_RAY_AVAILABLE = ray_available()
if _RAY_AVAILABLE:
    import ray
else:  # pragma: no cover - exercised when ray absent
    ray = None  # type: ignore[assignment]

RAY_INSTALL_HINT = (
    "ray is not installed. Install the optional Ray dependency with: "
    "pip install 'rxnetgen[ray]'"
)


class RayNotInstalledError(ImportError):
    """Raised when a Ray-only runner is requested without Ray installed."""


def require_ray() -> None:
    """Raise a descriptive error if Ray is not importable."""
    if not _RAY_AVAILABLE:
        raise RayNotInstalledError(RAY_INSTALL_HINT)


__all__ = [
    "RAY_INSTALL_HINT",
    "RayNotInstalledError",
    "require_ray",
]
