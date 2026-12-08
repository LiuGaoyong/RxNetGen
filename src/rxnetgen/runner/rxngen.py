from typing import override

from ase import Atoms

from rxnetgen.runner.base.rxngen import (
    ReactionNetworkGenerator as _Rxngen,
)
from rxnetgen.runner.exploration import ExplorationBase
from graphatoms.system.system import System


class ReactionNetworkGenerator(ExplorationBase, _Rxngen):
    @override
    def explore(
        self,
        system: System | Atoms | None = None,
    ) -> tuple[bool, float]:
        return ExplorationBase.explore(self, system)
