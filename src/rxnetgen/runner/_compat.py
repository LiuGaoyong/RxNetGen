"""Import aliases that keep the pre-flattening runner paths working."""

from __future__ import annotations

import importlib
import importlib.abc
import importlib.util
import sys
import types


class _AliasLoader(importlib.abc.Loader):
    def __init__(self, target: str | None) -> None:
        self._target = target

    def create_module(self, spec):  # type: ignore[override]
        if self._target is None:
            module = types.ModuleType(spec.name)
            module.__path__ = []  # type: ignore[attr-defined]
            return module
        return importlib.import_module(self._target)

    def exec_module(self, module) -> None:  # type: ignore[override]
        # The target is already executed; aliasing must not re-run it.
        return None


class _AliasFinder(importlib.abc.MetaPathFinder):
    def __init__(
        self,
        base: str,
        names: dict[str, str | None],
        prefixes: dict[str, str],
    ) -> None:
        self._base = base
        self._names = names
        self._prefixes = prefixes

    def _resolve(self, fullname: str) -> tuple[bool, str | None]:
        if not fullname.startswith(self._base + "."):
            return False, None
        rel = fullname[len(self._base) + 1 :]
        if rel in self._names:
            return True, self._names[rel]
        for old, new in self._prefixes.items():
            if rel.startswith(old):
                return True, new + rel[len(old) :]
        return False, None

    def find_spec(self, fullname, path=None, target=None):  # type: ignore[override]
        found, new = self._resolve(fullname)
        if not found:
            return None
        is_pkg = new is None or _is_package(new)
        return importlib.util.spec_from_loader(
            fullname, _AliasLoader(new), is_package=is_pkg
        )


def _is_package(name: str) -> bool:
    spec = importlib.util.find_spec(name)
    return spec is not None and spec.submodule_search_locations is not None


def install_alias(
    base: str,
    names: dict[str, str | None],
    prefixes: dict[str, str] | None = None,
) -> None:
    """Make `base.<old>` import the module named by `names[old]`.

    A value of None creates an empty namespace package. `prefixes` maps an
    old sub-package prefix to a new one for every module below it.
    """
    finder = _AliasFinder(base, names, prefixes or {})
    if not any(
        isinstance(f, _AliasFinder) and f._base == base for f in sys.meta_path
    ):
        sys.meta_path.insert(0, finder)
