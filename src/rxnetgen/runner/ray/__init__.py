"""The Ray-native runners.

Importing this package does not require :mod:`ray`: the Ray modules are only
imported when Ray is installed, and a descriptive
:class:`~._optional.RayNotInstalledError` is raised when a Ray runner is
requested without it.  The public runner package keeps these imports lazy so a
Ray-free installation can still import ``rxnetgen.runner``.
"""

from __future__ import annotations

from typing import Any

from ._optional import (
    RAY_INSTALL_HINT,
    RayNotInstalledError,
    require_ray,
)

__all__ = [
    "RAY_INSTALL_HINT",
    "RayComputeWorkerPool",
    "RayNetworkActor",
    "RayNotInstalledError",
    "RayOTFKMC",
    "RayReactionNetworkGenerator",
    "create_compute_pool",
    "create_network_actor",
]

_RAY_EXPORTS = (
    "RayComputeWorkerPool",
    "RayNetworkActor",
    "RayOTFKMC",
    "RayReactionNetworkGenerator",
    "create_compute_pool",
    "create_network_actor",
)


def __getattr__(name: str) -> Any:
    """Import the Ray runner only when Ray is installed and requested."""
    if name not in _RAY_EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    require_ray()
    if name in ("RayNetworkActor", "create_network_actor"):
        from ._actor import RayNetworkActor, create_network_actor

        return {
            "RayNetworkActor": RayNetworkActor,
            "create_network_actor": create_network_actor,
        }[name]
    if name in ("RayComputeWorkerPool", "create_compute_pool"):
        from ._worker_pool import RayComputeWorkerPool, create_compute_pool

        return {
            "RayComputeWorkerPool": RayComputeWorkerPool,
            "create_compute_pool": create_compute_pool,
        }[name]
    if name == "RayOTFKMC":
        from .otfkmc import RayOTFKMC

        return RayOTFKMC
    from .rxngen import RayReactionNetworkGenerator

    return RayReactionNetworkGenerator
