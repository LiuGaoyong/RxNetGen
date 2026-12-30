"""Barrierless and activated gas-surface adsorption/desorption events."""

from __future__ import annotations

import math
from typing import Any, Self, override

import numpy as np
from ase import Atoms
from ase.data import atomic_masses as MASS
from ase.units import _amu as atomic_mass_unit
from ase.units import _e as electron_charge
from graphatoms.geometry import adsorption_contact_area
from graphatoms.system import Gas
from pydantic import PositiveFloat, model_validator

from rxnetgen.reaction._event import (
    EventBase,
    apply_adsorption_once,
    apply_desorption_once,
    free_energy_clamped,
    kB,
)

__all__ = [
    "STANDARD_PRESSURE_PA",
    "ActivatedAdsorption",
    "Adsorption",
    "Desorption",
    "_gas_ideal_free_energy",
]

STANDARD_PRESSURE_PA = 101325.0


def _infer_gas_geometry(atoms: Atoms) -> str:
    """Infer ASE ``IdealGasThermo`` geometry label for a gas species."""
    if len(atoms) == 1:
        return "monatomic"
    if len(atoms) == 2:
        return "linear"
    inertias = np.sort(np.asarray(atoms.get_moments_of_inertia(), dtype=float))
    if inertias[2] <= 1e-12:
        return "monatomic"
    if inertias[0] / inertias[2] < 1e-4:
        return "linear"
    return "nonlinear"


def _unwrapped_gas_atoms(gas: Gas) -> Atoms:
    """Return non-periodic ``Atoms`` with MIC-unwrapped coordinates for gas."""
    atoms = gas.to_ase(exclude_bond_attributes=True, exclude_energetics=True)
    if len(atoms) <= 1 or not bool(getattr(gas, "is_periodic", False)):
        return atoms
    unwrapped = getattr(gas, "_unwrapped_positions", None)
    if unwrapped is not None and len(unwrapped) == len(atoms):
        pos = np.asarray(unwrapped, dtype=float)
    else:
        from ase.geometry import find_mic

        raw = np.asarray(atoms.get_positions(), dtype=float)
        cell = atoms.get_cell()
        pbc = np.asarray(atoms.get_pbc(), dtype=bool)
        # Prim MST MIC unwrapping so polyatomic periodic gases never tear.
        n = len(raw)
        visited = np.zeros(n, dtype=bool)
        visited[0] = True
        pos = raw.copy()
        for _ in range(n - 1):
            vis_idx = np.flatnonzero(visited)
            rem_idx = np.flatnonzero(~visited)
            best_d = float("inf")
            best_u = int(vis_idx[0])
            best_v = int(rem_idx[0])
            best_vec = np.zeros(3, dtype=float)
            for u in vis_idx.tolist():
                vecs, dists = find_mic(
                    raw[rem_idx] - raw[u],
                    cell,
                    pbc=pbc,  # type: ignore[arg-type]
                )
                j = int(np.argmin(dists))
                if float(dists[j]) < best_d:
                    best_d = float(dists[j])
                    best_u = u
                    best_v = int(rem_idx[j])
                    best_vec = np.asarray(vecs[j], dtype=float)
            pos[best_v] = pos[best_u] + best_vec
            visited[best_v] = True
    return Atoms(numbers=atoms.numbers.copy(), positions=pos, pbc=False)


def _gas_ideal_free_energy(
    gas: Gas,
    *,
    temperature: float,
    pressure: float,
    fqmin: float = 30.0,
    include_vibrations: bool = True,
) -> float:
    """Return gas-phase Gibbs free energy ``G_gas(T, P)`` in eV.

    When ``include_vibrations=True`` and ``gas.frequencies`` is populated,
    delegates to ``gas.get_free_energy(..., low_freq_treatment='clamp')``.
    Otherwise computes the exact closed-form ideal-gas electronic +
    translational + rotational + spin Gibbs free energy (matching ASE
    ``IdealGasThermo`` without requiring vibrational modes) so gas-phase
    entropy is always preserved even under ``prefactor_mode='fixed'`` or
    ``check_frequency=False``.
    """
    if include_vibrations and gas.frequencies is not None:
        return free_energy_clamped(
            gas,
            fqmin=fqmin,
            temp=temperature,
            pressure=pressure,
        )
    if gas.energy is None:
        raise ValueError("Gas electronic energy must be populated.")
    from ase.units import _hplanck

    temp = float(temperature)
    pres = float(pressure)
    if pres <= 0.0:
        raise ValueError(f"Gas pressure must be positive, got {pres}.")
    kbt_ev = float(kB) * temp
    kbt_j = kbt_ev * float(electron_charge)
    atoms = _unwrapped_gas_atoms(gas)
    geom = _infer_gas_geometry(atoms)
    sym_raw = getattr(gas, "rotational_symmetry_number", None)
    if sym_raw is None:
        sym_raw = getattr(gas, "symmetry_number", None)
    sym = max(1, int(sym_raw or 1))
    spin_raw = getattr(gas, "total_spin", None)
    if spin_raw is None:
        spin_raw = getattr(gas, "spin", 0.0)
    spin = max(0.0, float(0.0 if spin_raw is None else spin_raw))

    # Translational enthalpy (5/2 kBT incl. PV) & Sackur-Tetrode entropy
    mass_kg = float(np.sum(MASS[gas.numbers])) * float(atomic_mass_unit)
    q_trans = (kbt_j / pres) * (
        (2.0 * math.pi * mass_kg * kbt_j) / (float(_hplanck) ** 2)
    ) ** 1.5
    h_trans = 2.5 * kbt_ev
    ts_trans = kbt_ev * (2.5 + math.log(max(q_trans, 1e-300)))

    # Rotational enthalpy & entropy (rigid rotor)
    h_rot = 0.0
    ts_rot = 0.0
    if geom != "monatomic":
        # Convert ASE moments of inertia (amu * A^2) -> kg * m^2
        inertias_si = (
            np.sort(np.asarray(atoms.get_moments_of_inertia(), dtype=float))
            * float(atomic_mass_unit)
            * 1e-20
        )
        pref = (8.0 * (math.pi**2) * kbt_j) / (float(_hplanck) ** 2)
        if geom == "linear":
            i_lin = float(inertias_si[-1])
            q_rot = (pref * i_lin) / float(sym)
            h_rot = kbt_ev
            ts_rot = kbt_ev * (1.0 + math.log(max(q_rot, 1e-300)))
        else:
            prod_i = float(inertias_si[0] * inertias_si[1] * inertias_si[2])
            q_rot = (
                math.sqrt(math.pi * max(prod_i, 1e-300))
                * (pref**1.5)
                / float(sym)
            )
            h_rot = 1.5 * kbt_ev
            ts_rot = kbt_ev * (1.5 + math.log(max(q_rot, 1e-300)))

    # Electronic spin degeneracy
    ts_elec = kbt_ev * math.log(2.0 * spin + 1.0)
    return float(
        float(gas.energy) + h_trans + h_rot - (ts_trans + ts_rot + ts_elec)
    )


def _hertz_knudsen_rate_per_pa(
    r_clean: Any,
    p_ads: Any,
    gas: Gas,
    temperature: float,
) -> float:
    """Return Hertz-Knudsen collision rate per Pascal in ``1 / (s * Pa)``."""
    kbt_j = float(kB) * float(temperature) * float(electron_charge)
    mass_kg = float(np.sum(MASS[gas.numbers])) * float(atomic_mass_unit)
    area_m2 = abs(float(adsorption_contact_area(r_clean, p_ads, gas))) * 1e-20
    sticking = gas.sticking
    if sticking is None:
        raise ValueError("The sticking coefficient must be not None.")
    return (
        float(sticking) * area_m2 / math.sqrt(2.0 * math.pi * mass_kg * kbt_j)
    )


class Adsorption(EventBase):
    """Barrierless gas adsorption onto a surface via collision theory."""

    @model_validator(mode="after")
    def __check_something(self) -> Self:
        if self.G is None:
            raise ValueError("The gas must be not None.")
        if self.T is not None:
            raise ValueError("The transition state must be None.")
        if len(self.P) != len(self.R) + len(self.G):
            raise ValueError(
                "The product state must be the sum of the "
                "reactant state and the gas molecule."
            )
        return self

    @property
    @override
    def reversed(self) -> Desorption:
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
        return apply_adsorption_once(
            self.R, self.P, atoms, matched_indxs, info=info
        )

    @override
    def get_Ea(self, *args: Any, **kwargs: Any) -> float:  # type: ignore[override]
        """Barrierless adsorption has no harmonic activation barrier."""
        del args, kwargs
        return float(np.inf)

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
        """Return adsorption Gibbs free-energy change ``dG_ads(T, P)`` in eV."""
        del args, kwargs
        if self.G is None:
            raise ValueError("The gas must be not None.")
        pmode = str(prefactor_mode).lower()
        use_fixed = pmode == "fixed" or (
            pmode == "lazy_harmonic" and self._lazy_vib_missing()
        )
        if use_fixed:
            if (
                self.P.energy is None
                or self.R.energy is None
                or self.G.energy is None
            ):
                raise ValueError("Electronic energies must be populated.")
            g_gas = _gas_ideal_free_energy(
                self.G,
                temperature=float(temperature),
                pressure=float(pressure),
                fqmin=float(fqmin),
                include_vibrations=False,
            )
            return float(self.P.energy) - float(self.R.energy) - g_gas
        e_p = free_energy_clamped(self.P, fqmin=fqmin, temp=temperature)
        e_r = free_energy_clamped(self.R, fqmin=fqmin, temp=temperature)
        e_g = _gas_ideal_free_energy(
            self.G,
            temperature=float(temperature),
            pressure=float(pressure),
            fqmin=float(fqmin),
            include_vibrations=True,
        )
        return float(e_p - e_r - e_g)

    @override
    def get_rate(
        self, temperature: PositiveFloat = 300.0, *a: Any, **kw: Any
    ) -> float:
        """Return collision-theory adsorption rate per Pascal (1 / (s * Pa))."""
        del a, kw
        if self.G is None:
            raise ValueError("The gas must be not None.")
        return _hertz_knudsen_rate_per_pa(
            self.R, self.P, self.G, float(temperature)
        )


class Desorption(EventBase):
    """Barrierless desorption obeying strict microscopic reversibility."""

    @model_validator(mode="after")
    def __check_something(self) -> Self:
        if self.G is None:
            raise ValueError("The gas must be not None.")
        if self.T is not None:
            raise ValueError("The transition state must be None.")
        if len(self.R) != len(self.P) + len(self.G):
            raise ValueError(
                "The reactant state must be the sum of the "
                "product state and the gas molecule."
            )
        return self

    @property
    @override
    def reversed(self) -> Adsorption:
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
        if self.G is None:
            raise ValueError("The gas must be not None.")
        return apply_desorption_once(
            self.R, self.P, self.G, atoms, matched_indxs, info=info
        )

    @override
    def get_Ea(self, *args: Any, **kwargs: Any) -> float:  # type: ignore[override]
        """Desorption barrier equals desorption free-energy change."""
        return self.get_dE(*args, **kwargs)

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
        """Return desorption Gibbs free-energy change ``dG_des(T, P)`` in eV."""
        del args, kwargs
        if self.G is None:
            raise ValueError("The gas must be not None.")
        pmode = str(prefactor_mode).lower()
        use_fixed = pmode == "fixed" or (
            pmode == "lazy_harmonic" and self._lazy_vib_missing()
        )
        if use_fixed:
            if (
                self.P.energy is None
                or self.R.energy is None
                or self.G.energy is None
            ):
                raise ValueError("Electronic energies must be populated.")
            g_gas = _gas_ideal_free_energy(
                self.G,
                temperature=float(temperature),
                pressure=float(pressure),
                fqmin=float(fqmin),
                include_vibrations=False,
            )
            return float(self.P.energy) + g_gas - float(self.R.energy)
        e_p = free_energy_clamped(self.P, fqmin=fqmin, temp=temperature)
        e_r = free_energy_clamped(self.R, fqmin=fqmin, temp=temperature)
        e_g = _gas_ideal_free_energy(
            self.G,
            temperature=float(temperature),
            pressure=float(pressure),
            fqmin=float(fqmin),
            include_vibrations=True,
        )
        return float(e_p + e_g - e_r)

    @override
    def get_rate(
        self,
        temperature: PositiveFloat = 300.0,
        *args: Any,
        pressure: PositiveFloat = STANDARD_PRESSURE_PA,
        fqmin: PositiveFloat = 30.0,
        prefactor_mode: str = "harmonic_tst",
        default_prefactor: PositiveFloat = 1e13,
        **kwargs: Any,
    ) -> float:
        """Return detailed-balance desorption rate constant in ``1/s``.

        Computes the exact statistical-mechanics rate
        ``k_des(T) = (S A P^0 / sqrt(2 pi m k_B T)) * exp(-dG^0_des / (k_B T))``
        which is strictly invariant to ``P^0`` and satisfies
        ``k_ads(T, P) / k_des(T) == K_eq(T, P)`` for all ``T, P, S``.
        """
        del args, default_prefactor, kwargs
        if self.G is None:
            raise ValueError("The gas must be not None.")
        temp = float(temperature)
        p_ref = float(pressure)
        k_ads_per_pa = _hertz_knudsen_rate_per_pa(self.P, self.R, self.G, temp)
        dg_des_std = self.get_dE(
            temp,
            pressure=p_ref,
            fqmin=fqmin,
            prefactor_mode=prefactor_mode,
        )
        if abs(dg_des_std) > 80.0:
            raise ValueError(
                f"Desorption free energy is too large: dG={dg_des_std:.2f}eV"
            )
        exponent = float(
            np.clip(-dg_des_std / (float(kB) * temp), -700.0, 80.0)
        )
        return float(k_ads_per_pa * p_ref * math.exp(exponent))


class ActivatedAdsorption(EventBase):
    """Activated (e.g. dissociative) gas adsorption over a transition state."""

    @model_validator(mode="after")
    def __check_something(self) -> Self:
        if self.G is None:
            raise ValueError("ActivatedAdsorption requires gas G.")
        if self.T is None:
            raise ValueError("ActivatedAdsorption requires transition state T.")
        if len(self.P) != len(self.R) + len(self.G):
            raise ValueError(
                "ActivatedAdsorption requires len(P) == len(R) + len(G)."
            )
        if len(self.T) != len(self.P):
            raise ValueError("ActivatedAdsorption requires len(T) == len(P).")
        return self

    @property
    @override
    def reversed(self) -> Any:
        from rxnetgen.reaction.reaction import ReactionER

        return ReactionER(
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
        """Apply activated adsorption geometry change once."""
        return apply_adsorption_once(
            self.R, self.P, atoms, matched_indxs, info=info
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
        """Return standard activation free energy ``G(T)-G(R)-G(G)``."""
        del args, kwargs
        if self.T is None or self.G is None:
            raise ValueError("ActivatedAdsorption requires T and G.")
        pmode = str(prefactor_mode).lower()
        use_fixed = pmode == "fixed" or (
            pmode == "lazy_harmonic" and self._lazy_vib_missing()
        )
        if use_fixed:
            if (
                self.T.energy is None
                or self.R.energy is None
                or self.G.energy is None
            ):
                raise ValueError("Electronic energies must be populated.")
            g_gas = _gas_ideal_free_energy(
                self.G,
                temperature=float(temperature),
                pressure=float(pressure),
                fqmin=float(fqmin),
                include_vibrations=False,
            )
            return float(self.T.energy) - float(self.R.energy) - g_gas
        e_t = free_energy_clamped(self.T, fqmin=fqmin, temp=temperature)
        e_r = free_energy_clamped(self.R, fqmin=fqmin, temp=temperature)
        e_g = _gas_ideal_free_energy(
            self.G,
            temperature=float(temperature),
            pressure=float(pressure),
            fqmin=float(fqmin),
            include_vibrations=True,
        )
        return float(e_t - e_r - e_g)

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
        """Return Gibbs free-energy change ``G(P) - G(R) - G(G)``."""
        del args, kwargs
        if self.G is None:
            raise ValueError("ActivatedAdsorption requires G.")
        pmode = str(prefactor_mode).lower()
        use_fixed = pmode == "fixed" or (
            pmode == "lazy_harmonic" and self._lazy_vib_missing()
        )
        if use_fixed:
            if (
                self.P.energy is None
                or self.R.energy is None
                or self.G.energy is None
            ):
                raise ValueError("Electronic energies must be populated.")
            g_gas = _gas_ideal_free_energy(
                self.G,
                temperature=float(temperature),
                pressure=float(pressure),
                fqmin=float(fqmin),
                include_vibrations=False,
            )
            return float(self.P.energy) - float(self.R.energy) - g_gas
        e_p = free_energy_clamped(self.P, fqmin=fqmin, temp=temperature)
        e_r = free_energy_clamped(self.R, fqmin=fqmin, temp=temperature)
        e_g = _gas_ideal_free_energy(
            self.G,
            temperature=float(temperature),
            pressure=float(pressure),
            fqmin=float(fqmin),
            include_vibrations=True,
        )
        return float(e_p - e_r - e_g)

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
        """Return activated adsorption rate per Pascal in ``1 / (s * Pa)``."""
        del args, kwargs
        temp = float(temperature)
        p_ref = float(pressure)
        dg_ts = self.get_Ea(
            temp,
            pressure=p_ref,
            fqmin=fqmin,
            prefactor_mode=prefactor_mode,
        )
        if abs(dg_ts) > 80.0:
            raise ValueError(
                f"The activation energy is too large. Ea={dg_ts:.2f}eV"
            )
        pmode = str(prefactor_mode).lower()
        if pmode == "fixed" or (
            pmode == "lazy_harmonic" and self._lazy_vib_missing()
        ):
            prefactor = float(default_prefactor)
        else:
            prefactor = self._get_kBT_h(temp)
        kappa = self.get_tunneling_kappa(temp, tunneling_mode=tunneling_mode)
        exponent = float(np.clip(-dg_ts / (float(kB) * temp), -700.0, 80.0))
        return float((kappa * prefactor / p_ref) * math.exp(exponent))
