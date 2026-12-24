"""Build an ordered L10 PdZn(111) 4-layer slab for MSR catalysis."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.build import add_adsorbate, molecule, surface
from ase.constraints import FixAtoms


def build_pdzn111_slab(
    *,
    repeat: tuple[int, int] = (2, 2),
    layers: int = 4,
    vacuum: float = 12.0,
    fix_mode: str = "all",
    adsorbate: str | None = None,
) -> Atoms:
    """Build ordered L10 PdZn(111) slab with explicit fixed-substrate tags.

    Uses the experimental/DFT L10 tetragonal PdZn cell (``a = 4.10 A``,
    ``c = 3.35 A``; alternating Pd and Zn columns along the (111) terrace,
    consistent with Jiang et al., J. Chem. Phys. 161, 024701 (2024)).
    """
    a_lat = 4.10
    c_lat = 3.35
    bulk = Atoms(
        symbols=["Pd", "Pd", "Zn", "Zn"],
        scaled_positions=[
            (0.0, 0.0, 0.0),
            (0.5, 0.5, 0.0),
            (0.5, 0.0, 0.5),
            (0.0, 0.5, 0.5),
        ],
        cell=[a_lat, a_lat, c_lat],
        pbc=True,
    )
    slab = surface(bulk, (1, 1, 1), layers=int(layers), vacuum=float(vacuum))
    slab = slab.repeat((int(repeat[0]), int(repeat[1]), 1))
    slab.center(vacuum=float(vacuum), axis=2)
    n_sub = len(slab)

    # Layer-sorted z coordinates for deterministic bottom-2 fixing
    z = slab.positions[:, 2]
    z_unique = np.sort(np.unique(np.round(z, 1)))
    z_mid = (
        float(0.5 * (z_unique[1] + z_unique[2]))
        if len(z_unique) >= 4
        else float(np.median(z))
    )

    if adsorbate is not None and adsorbate.lower() != "none":
        mol = molecule(adsorbate)
        # Place over the highest exposed Pd atom
        pd_idx = [
            i for i, s in enumerate(slab.get_chemical_symbols()) if s == "Pd"
        ]
        top_pd = max(pd_idx, key=lambda i: float(slab.positions[i, 2]))
        pos_pd = slab.positions[top_pd]
        add_adsorbate(
            slab, mol, height=2.2, position=(float(pos_pd[0]), float(pos_pd[1]))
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
    parser.add_argument("--repeat", type=int, nargs=2, default=[2, 2])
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

    slab = build_pdzn111_slab(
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
