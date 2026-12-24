"""Build an ordered Pd2Cu(110) 4-layer slab for CO2-to-ethanol."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.build import add_adsorbate, molecule
from ase.constraints import FixAtoms


def build_pd2cu110_slab(
    *,
    repeat: tuple[int, int] = (2, 2),
    layers: int = 4,
    vacuum: float = 12.0,
    fix_mode: str = "all",
    adsorbate: str | None = None,
) -> Atoms:
    """Build an orthorhombic ordered Pd2Cu(110) slab with fixed-substrate tags.

    Uses an ordered 2:1 Pd:Cu fcc(110) supercell (``a_eff = 3.81 A`` average
    lattice parameter matching Pd2Cu alloy, Guo et al., ACS Catal. 14, 5720,
    2024; Jiang et al., J. Phys. Chem. C 129, 8096, 2025).
    """
    a_lat = 3.81
    dx = a_lat / np.sqrt(2.0)  # [1-10] close-packed row spacing
    dy = a_lat  # [001] spacing
    dz = a_lat / (2.0 * np.sqrt(2.0))  # (110) interlayer spacing

    nx = 3 * int(repeat[0])  # multiple of 3 for exact 2:1 Pd:Cu ordering
    ny = int(repeat[1])
    positions: list[list[float]] = []
    symbols: list[str] = []

    for iz in range(int(layers)):
        shift_x = 0.5 * dx if (iz % 2 == 1) else 0.0
        shift_y = 0.5 * dy if (iz % 2 == 1) else 0.0
        for ix in range(nx):
            for iy in range(ny):
                x = (ix * dx + shift_x) % (nx * dx)
                y = (iy * dy + shift_y) % (ny * dy)
                z = iz * dz
                # Ordered Pd-Pd-Cu stripe stoichiometry along [1-10]
                sym = "Cu" if ((ix + iz) % 3 == 2) else "Pd"
                positions.append([float(x), float(y), float(z)])
                symbols.append(sym)

    slab = Atoms(
        symbols=symbols,
        positions=positions,
        cell=[nx * dx, ny * dy, (int(layers) - 1) * dz + 2.0 * float(vacuum)],
        pbc=[True, True, False],
    )
    slab.center(vacuum=float(vacuum), axis=2)
    n_sub = len(slab)

    z_arr = slab.positions[:, 2]
    z_unique = np.sort(np.unique(np.round(z_arr, 2)))
    z_mid = (
        float(0.5 * (z_unique[1] + z_unique[2]))
        if len(z_unique) >= 4
        else float(np.median(z_arr))
    )

    if adsorbate is not None and adsorbate.lower() != "none":
        mol = molecule(adsorbate)
        pd_idx = [
            i for i, s in enumerate(slab.get_chemical_symbols()) if s == "Pd"
        ]
        top_pd = max(pd_idx, key=lambda i: float(slab.positions[i, 2]))
        p_pd = slab.positions[top_pd]
        add_adsorbate(
            slab, mol, height=2.2, position=(float(p_pd[0]), float(p_pd[1]))
        )

    n_tot = len(slab)
    is_ads = np.zeros(n_tot, dtype=bool)
    is_ads[n_sub:] = True

    mode = str(fix_mode).lower()
    if mode == "all":
        fixed_mask = ~is_ads
    elif mode == "bottom2":
        fixed_mask = (~is_ads) & (slab.positions[:, 2] <= z_mid)
    elif mode == "none":
        fixed_mask = np.zeros(n_tot, dtype=bool)
    else:
        raise ValueError(
            f"Invalid fix_mode={fix_mode!r}; use 'all', 'bottom2', 'none'."
        )

    if bool(np.any(fixed_mask)):
        slab.set_constraint(FixAtoms(mask=fixed_mask.tolist()))
    slab.info["is_fix"] = fixed_mask
    slab.info["is_adsorbate"] = is_ads
    slab.info["n_clean_substrate"] = int(n_sub)
    return slab


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeat", type=int, nargs=2, default=[1, 2])
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--vacuum", type=float, default=12.0)
    parser.add_argument(
        "--fix-mode",
        choices=["all", "bottom2", "none"],
        default="all",
    )
    parser.add_argument("--with-adsorbate", default=None)
    parser.add_argument("--out", default="slab.traj")
    args = parser.parse_args()

    slab = build_pd2cu110_slab(
        repeat=(args.repeat[0], args.repeat[1]),
        layers=args.layers,
        vacuum=args.vacuum,
        fix_mode=args.fix_mode,
        adsorbate=args.with_adsorbate,
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    slab.write(out_path.as_posix())
    print(
        f"Wrote {out_path} ({len(slab)} atoms, "
        f"fixed={int(np.count_nonzero(slab.info['is_fix']))}, "
        f"ads={int(np.count_nonzero(slab.info['is_adsorbate']))})."
    )


if __name__ == "__main__":
    main()
