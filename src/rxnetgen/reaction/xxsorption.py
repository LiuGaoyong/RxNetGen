from typing import Any, Self, override

import numpy as np
from ase import Atoms
from ase.data import atomic_masses as MASS
from ase.units import _amu as atomic_mass_unit
from ase.units import _e as electron_charge
from pydantic import PositiveFloat, model_validator

from rxnetgen.reaction._event import EventBase, kB


class Adsorption(EventBase):
    @model_validator(mode="after")
    def __check_something(self) -> Self:
        assert self.G is not None, "The gas must be not None."
        assert self.T is None, "The transition state must be None."
        assert len(self.P) == len(self.R) + len(self.G), (
            "The product state must be the sum of the "  #
            "reactant state and the gas molecule."
        )
        return self

    @property
    @override
    def reversed(self) -> "Desorption":
        return Desorption(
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
        """Apply the event once to the system."""
        if info is None:
            info = {}
        _, rot, centroid_r, centroid_sys, _ = self._align_to_atoms(
            atoms, matched_indxs
        )
        result, rmsd = super().apply_once(atoms, matched_indxs, info=info)
        patoms: Atoms = self.P.to_ase(exclude_energetics=True)
        mask = np.arange(len(self.P)) >= len(self.R)
        ads_atoms = patoms[mask]
        # Map the newly adsorbed atoms from the event frame into the system's
        # coordinate frame using the same Kabsch alignment as the reactant.
        ads_atoms.set_positions(
            rot.inv().apply(ads_atoms.positions - centroid_r) + centroid_sys
        )
        if "is_fix" in result.info:
            result.info["is_fix"] = np.append(
                result.info["is_fix"],
                np.zeros(np.sum(mask), dtype=bool),
            )
        result.info["is_adsorbate"] = np.append(
            result.info.get("is_adsorbate", np.zeros(len(atoms), dtype=bool)),
            np.ones(np.sum(mask), dtype=bool),
        )
        result.info.pop("is_outer", None)
        result.info.pop("is_core", None)
        result.extend(ads_atoms)
        return result, rmsd

    @override
    def get_Ea(self, *args, **kwargs) -> float:  # type: ignore
        """The adsorption reaction does not have an activation energy.

        Returns:
            np.inf
        """
        return np.inf

    @override
    def get_dE(
        self,
        temperature: PositiveFloat = 300.0,
        *args,
        pressure: PositiveFloat = 101325.0,
        fqmin: PositiveFloat = 30.0,
        prefactor_mode: str = "harmonic_tst",
        **kwargs: Any,
    ) -> float:
        """Get the change in energy (in eV) of the adsorption reaction."""
        assert self.G is not None, "The gas must be not None."
        pmode = str(prefactor_mode).lower()
        if pmode == "fixed" or (
            pmode == "lazy_harmonic"
            and (self.P.frequencies is None or self.R.frequencies is None)
        ):
            assert (
                self.P.energy is not None
                and self.R.energy is not None
                and self.G.energy is not None
            )
            return (
                float(self.P.energy)
                - float(self.R.energy)
                - float(self.G.energy)
            )
        e_P = self.P.get_free_energy(fqmin=fqmin, temp=temperature)
        e_R = self.R.get_free_energy(fqmin=fqmin, temp=temperature)
        e_G = self.G.get_free_energy(
            fqmin=fqmin,
            temp=temperature,
            pressure=pressure,
        )
        return e_P - e_R - e_G

    @override
    def get_rate(self, temperature: PositiveFloat = 300.0, *a, **kw) -> float:
        """Get the rate (in 1/s) of the adsorption event by collision theory.

        Args:
            temperature (float, optional):
                a temperature given in Kelvin. Defaults to 300.0.

        Returns:
            float: the rate in 1/s.

        Ref: Dominic R. Alfonso; Kinetic Monte Carlo Simul-
            ation of CO Adsorption on Sulfur-Covered Pd(100).
            J. Phys. Chem. A  2014, 118, 7306-7313.
        Eq:
                          S*A
            rate = -------------------
                    sqrt(2*pi*m*kB*T)
        """
        # for Oxygen gas
        # A=4,P=1atm,T=300K --> rate=1.09e8
        assert self.G is not None, "The gas must be not None."
        kBT = kB * temperature  # energy in eV
        kBT *= electron_charge  # Convert to J
        m = np.sum(MASS[self.G.numbers])
        m *= atomic_mass_unit  # Convert amu to kg
        A = abs(self.G.area + self.R.area - self.P.area) / 2.0
        A *= 1e-20  # Convert Å^2 to m^2

        sticking = self.G.sticking
        assert sticking is not None, (
            "The sticking coefficient must be not None."
        )
        return (sticking * A) / np.sqrt(2 * np.pi * m * kBT)


class Desorption(EventBase):
    @model_validator(mode="after")
    def __check_something(self) -> Self:
        assert self.G is not None, "The gas must be not None."
        assert self.T is None, "The transition state must be None."
        assert len(self.R) == len(self.P) + len(self.G), (
            "The reactant state must be the sum of the "  #
            "product state and the gas molecule."
        )
        return self

    @property
    @override
    def reversed(self) -> "Adsorption":
        return Adsorption(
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
        """Apply the event once to the system."""
        assert self.G is not None, "The gas must be not None."
        if info is None:
            info = {}
        result, rmsd = super().apply_once(atoms, matched_indxs, info=info)
        # R = P + G, so the gas is R[len(P):]. Delete the system atoms that
        # are matched to those R positions, wherever they sit in `atoms`.
        # (`matched_indxs[j]` is the R index of system atom j.)
        matched = np.asarray(matched_indxs, dtype=int).flatten()
        mask_4_delete = (matched >= len(self.P)) & (matched < len(self.R))
        assert int(mask_4_delete.sum()) == len(self.G), (
            "The matched gas atoms do not agree with the gas molecule."
        )
        del result[mask_4_delete]
        for k, v in result.info.items():
            if k.startswith("is_") and isinstance(v, np.ndarray):
                result.info[k] = v[~mask_4_delete]
        return result, rmsd

    @override
    def get_Ea(self, *args, **kwargs) -> float:  # type: ignore
        """Get the activation energy (in eV) of the desorption event.

        For barrierless adsorption, the desorption barrier equals the
        desorption free-energy change ``E(P) + E(G) - E(R)``.
        """
        return self.get_dE(*args, **kwargs)

    @override
    def get_dE(
        self,
        temperature: PositiveFloat = 300.0,
        *args,
        pressure: PositiveFloat = 101325.0,
        fqmin: PositiveFloat = 30.0,
        prefactor_mode: str = "harmonic_tst",
        **kwargs,
    ) -> float:
        assert self.G is not None, "The gas must be not None."
        pmode = str(prefactor_mode).lower()
        if pmode == "fixed" or (
            pmode == "lazy_harmonic"
            and (self.P.frequencies is None or self.R.frequencies is None)
        ):
            assert (
                self.P.energy is not None
                and self.R.energy is not None
                and self.G.energy is not None
            )
            return (
                float(self.P.energy)
                + float(self.G.energy)
                - float(self.R.energy)
            )
        e_P = self.P.get_free_energy(fqmin=fqmin, temp=temperature)
        e_R = self.R.get_free_energy(fqmin=fqmin, temp=temperature)
        e_G = self.G.get_free_energy(
            fqmin=fqmin,
            temp=temperature,
            pressure=pressure,
        )
        return e_P + e_G - e_R

    @override
    def get_rate(
        self,
        temperature: PositiveFloat = 300.0,
        *args,
        pressure: PositiveFloat = 101325.0,
        fqmin: PositiveFloat = 30.0,
        prefactor_mode: str = "harmonic_tst",
        default_prefactor: PositiveFloat = 1e13,
        **kwargs,
    ) -> float:
        """Get the rate of the desorption event."""
        assert self.G is not None, "The gas must be not None."
        pmode = str(prefactor_mode).lower()
        eff_mode = "harmonic_tst" if pmode == "vineyard" else pmode
        return super().get_rate(
            temperature,
            *args,
            fqmin=fqmin,
            pressure=pressure,
            prefactor_mode=eff_mode,
            default_prefactor=default_prefactor,
            **kwargs,
        )
