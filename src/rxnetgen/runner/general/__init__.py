"""Deprecated alias of :mod:`rxnetgen.runner.base`.

The base runner classes moved to ``rxnetgen.runner.base``; this package only
keeps the old import paths working. ``rxnetgen.runner.general.<mod>`` is the
same module object as ``rxnetgen.runner.base.<mod>``.
"""

import warnings

from rxnetgen.runner._compat import install_alias

warnings.warn(
    "`rxnetgen.runner.general` is deprecated; use `rxnetgen.runner.base`.",
    DeprecationWarning,
    stacklevel=2,
)

install_alias(__name__, {}, prefixes={"": "rxnetgen.runner.base."})
