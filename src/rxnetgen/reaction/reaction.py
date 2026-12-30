"""Langmuir-Hinshelwood and Eley-Rideal elementary surface reaction classes."""

from __future__ import annotations

import math
from typing import Any, Self, override

import numpy as np
from ase import Atoms
from pydantic import PositiveFloat, model_validator

from rxnetgen.reaction._event import (
    EventBase,
    apply_adsorption_once,
    apply_desorption_once,
    free_energy_clamped,
    kB,
)
from rxnetgen.reaction.xxsorption import (
    STANDARD_PRESSURE_PA,
    ActivatedAdsorption,
    _gas_ideal_free_energy,
)

__all__ = ["Reaction", "ReactionBase", "ReactionER", "ReactionLH"]


class ReactionBase(EventBase):
    """Abstract base for activated reactions possessing a transition state."""

    @model_validator(mode="after")
    def __check_something(self) -> Self:
        n = int(max(len(self.R), len(self.P)))
        if self.T is None:
            raise ValueError("The transition state must be not None.")
        if n != len(self.T):
            raise ValueError(
                "The number of atoms must be equal. But got "
                f"T={len(self.T)}, R={len(self.R)} and P={len(self.P)}."
            )
        return self


class Reaction(ReactionBase):
    """Elementary surface reaction via Langmuir-Hinshelwood mechanism."""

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


class ReactionER(ReactionBase):
    """Activated Eley-Rideal gas-surface reaction or associative desorption.

    Supports both gas-uptake (``len(P) == len(R) + len(G)``, returning rate
    per Pascal) and gas-release / activated desorption
    (``len(R) == len(P) + len(G)``, returning unimolecular rate in ``1/s``),
    satisfying strict thermodynamic detailed balance with its reverse.
    """

    @model_validator(mode="after")
    def __check_something(self) -> Self:
        if self.G is None:
            raise ValueError("ReactionER requires a gas species G.")
        n_r, n_p, n_g = len(self.R), len(self.P), len(self.G)
        if not (n_p == n_r + n_g or n_r == n_p + n_g):
            raise ValueError(
                "ReactionER requires |len(P) - len(R)| == len(G), got "
                f"R={n_r}, P={n_p}, G={n_g}."
            )
        return self

    @property
    def is_gas_uptake(self) -> bool:
        """Return True if gas is consumed (``len(P) > len(R)``)."""
        return len(self.P) > len(self.R)

    @property
    @override
    def reversed(self) -> Self:
        return self.__class__(
            R=self.P,
            G=self.G,
            T=self.T,
            P=self.R,
            check_frequency=self.check_frequency,
        )

    @override
    def apply_once(
        self,
        atoms: Atoms,
        matched_indxs: list[int] | np.ndarray,
        info: dict[str, Any] | None = None,
    ) -> tuple[Atoms, float]:
        """Apply gas-uptake or gas-release geometry update once."""
        if self.G is None:
            raise ValueError("ReactionER requires gas G.")
        if self.is_gas_uptake:
            return apply_adsorption_once(
                self.R, self.P, atoms, matched_indxs, info=info
            )
        return apply_desorption_once(
            self.R, self.P, self.G, atoms, matched_indxs, info=info
        )

    @override
    def get_Ea(
        self,
        temperature: PositiveFloat = 300.0,
        *args: Any,
        pressure: PositiveFloat = STANDARD_PRESSURE_PA,
        fqmin: PositiveFloat = 30.0,
        prefactor_mode: str = "harmonic_tst",
        **kwargs: Any,
    ) -> float:
        """Return activation free energy in eV."""
        if self.is_gas_uptake:
            return ActivatedAdsorption(
                R=self.R,
                T=self.T,
                G=self.G,
                P=self.P,
                check_frequency=self.check_frequency,
            ).get_Ea(
                temperature,
                *args,
                pressure=pressure,
                fqmin=fqmin,
                prefactor_mode=prefactor_mode,
                **kwargs,
            )
        del args, kwargs
        if self.T is None:
            raise ValueError("ReactionER requires transition state T.")
        pmode = str(prefactor_mode).lower()
        if pmode == "fixed" or (
            pmode == "lazy_harmonic" and self._lazy_vib_missing()
        ):
            return self.get_electronic_Ea()
        # Both 'harmonic_tst' and 'vineyard' use consistent harmonic Eyring
        # free energies for gas-surface reactions to preserve detailed balance
        # with ActivatedAdsorption (where gas translational/rotational entropy
        # enters via G_gas(T, P)).
        e_t = free_energy_clamped(self.T, fqmin=fqmin, temp=temperature)
        e_r = free_energy_clamped(self.R, fqmin=fqmin, temp=temperature)
        return float(e_t - e_r)

    @override
    def get_dE(
        self,
        temperature: PositiveFloat = 300.0,
        *args: Any,
        pressure: PositiveFloat = STANDARD_PRESSURE_PA,
        fqmin: PositiveFloat = 30.0,
        prefactor_mode: str = "harmonic_tst",
        **kwargs: Any,
    ) -> float:
        """Return Gibbs free-energy change ``dG(T, P)`` in eV."""
        del args, kwargs
        if self.G is None:
            raise ValueError("ReactionER requires gas G.")
        pmode = str(prefactor_mode).lower()
        use_fixed = pmode == "fixed" or (
            pmode == "lazy_harmonic" and self._lazy_vib_missing()
        )
        g_gas = _gas_ideal_free_energy(
            self.G,
            temperature=float(temperature),
            pressure=float(pressure),
            fqmin=float(fqmin),
            include_vibrations=not use_fixed,
        )
        if use_fixed:
            if self.P.energy is None or self.R.energy is None:
                raise ValueError("Electronic energies must be populated.")
            e_p, e_r = float(self.P.energy), float(self.R.energy)
        else:
            e_p = free_energy_clamped(self.P, fqmin=fqmin, temp=temperature)
            e_r = free_energy_clamped(self.R, fqmin=fqmin, temp=temperature)
        return float(
            e_p - e_r - g_gas if self.is_gas_uptake else e_p + g_gas - e_r
        )

    @override
    def get_rate(
        self,
        temperature: PositiveFloat = 300.0,
        *args: Any,
        pressure: PositiveFloat = STANDARD_PRESSURE_PA,
        fqmin: PositiveFloat = 30.0,
        prefactor_mode: str = "harmonic_tst",
        default_prefactor: PositiveFloat = 1e13,
        tunneling_mode: str = "none",
        **kwargs: Any,
    ) -> float:
        """Return rate constant (``1/(s*Pa)`` uptake, ``1/s`` release)."""
        if self.is_gas_uptake:
            return ActivatedAdsorption(
                R=self.R,
                T=self.T,
                G=self.G,
                P=self.P,
                check_frequency=self.check_frequency,
            ).get_rate(
                temperature,
                *args,
                pressure=pressure,
                fqmin=fqmin,
                prefactor_mode=prefactor_mode,
                default_prefactor=default_prefactor,
                tunneling_mode=tunneling_mode,
                **kwargs,
            )
        temp = float(temperature)
        ea = self.get_Ea(
            temp,
            *args,
            fqmin=fqmin,
            prefactor_mode=prefactor_mode,
            **kwargs,
        )
        if abs(ea) > 80.0:
            raise ValueError(
                f"The activation energy is too large. Ea={ea:.2f}eV"
            )
        pmode = str(prefactor_mode).lower()
        if pmode == "fixed" or (
            pmode == "lazy_harmonic" and self._lazy_vib_missing()
        ):
            prefactor = float(default_prefactor)
        else:
            # Consistent harmonic Eyring k_B*T/h matches ActivatedAdsorption
            # across both 'harmonic_tst' and 'vineyard' modes.
            prefactor = self._get_kBT_h(temp)
        kappa = self.get_tunneling_kappa(temp, tunneling_mode=tunneling_mode)
        exponent = float(np.clip(-ea / (float(kB) * temp), -700.0, 80.0))
        return float(kappa * prefactor * math.exp(exponent))


ReactionLH = Reaction
