"""Deprecated aliases of the flattened runner modules.

| old path                          | new path                             |
|-----------------------------------|--------------------------------------|
| rxnetgen.runner.v2._helperv2      | rxnetgen.runner.common._helper_tasks |
| rxnetgen.runner.v2.general._expl  | rxnetgen.runner.exploration          |
| rxnetgen.runner.v2.general.otfkmc | rxnetgen.runner.otfkmc               |
| rxnetgen.runner.v2.general.rxngen | rxnetgen.runner.rxngen               |
| rxnetgen.runner.v2.ray[.*]        | rxnetgen.runner.ray[.*]              |
| rxnetgen.runner.general[.*]       | rxnetgen.runner.base[.*]             |

Old names resolve to the *same* module objects as the new ones, so
monkeypatching through an old path still affects the running code.
"""

import warnings

from rxnetgen.runner._compat import install_alias

warnings.warn(
    "`rxnetgen.runner.v2` is deprecated; see its docstring for new paths.",
    DeprecationWarning,
    stacklevel=2,
)

install_alias(
    __name__,
    {
        "_helperv2": "rxnetgen.runner.common._helper_tasks",
        "general": None,  # namespace only
        "general._expl": "rxnetgen.runner.exploration",
        "general.otfkmc": "rxnetgen.runner.otfkmc",
        "general.rxngen": "rxnetgen.runner.rxngen",
        "ray": "rxnetgen.runner.ray",
    },
    prefixes={"ray.": "rxnetgen.runner.ray."},
)
