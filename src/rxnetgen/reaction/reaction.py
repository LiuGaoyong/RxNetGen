from typing import Self

from pydantic import model_validator

from rxnetgen.reaction._event import EventBase


class ReactionBase(EventBase):
    @model_validator(mode="after")
    def __check_something(self) -> Self:
        n = int(max(len(self.R), len(self.P)))
        assert self.T is not None, "The transition state must be not None."
        assert n == len(self.T), (
            "The number of atoms must be equal. But got "  #
            f"T={len(self.T)}, R={len(self.R)} "  #
            f"and P={len(self.P)}."
        )
        return self


class Reaction(ReactionBase):
    """The reaction by Langmuir-Hinshelwood mechanism."""

    @model_validator(mode="after")
    def __check_something(self) -> Self:
        if self.G is not None:
            raise ValueError("The gas must be None for a surface reaction.")
        if len(self.R) != len(self.P):
            raise ValueError(
                "The number of atoms must be equal. But got "
                f"R={len(self.R)} and P={len(self.P)}."
            )
        return self


ReactionLH = Reaction
