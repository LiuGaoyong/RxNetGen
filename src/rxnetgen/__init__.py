"""RxNetGen: reaction network generation and off-lattice KMC simulation."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("rxnetgen")
except PackageNotFoundError:  # pragma: no cover - editable fallback
    __version__ = "0.1.1"

__all__ = ["__version__"]
