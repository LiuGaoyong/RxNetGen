from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from copy import deepcopy
import dataclasses as dc
import inspect
from pathlib import Path
from typing import IO, Any

import ase.optimize
import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator, all_properties
from ase.calculators.singlepoint import SinglePointCalculator as SPC
from ase.constraints import FixAtoms
from ase.geometry import find_mic
from ase.io.trajectory import TrajectoryWriter
from ase.mep import DimerControl, MinModeAtoms, idpp_interpolate
from ase.mep import interpolate as interpolate_images
from ase.mep.dimer import DimerTranslate, MinModeTranslate

import ase.mep.neb as _ase_neb
from ase.mep.neb import NEB, DyNEB
from ase.optimize.optimize import Dynamics, Optimizer
from ase.units import invcm
from ase.vibrations import VibrationsData

_BASE_NEB: Any = getattr(_ase_neb, "BaseNEB", None)
_NEB_TYPES: tuple[type[Any], ...] = (
    (NEB, DyNEB, _BASE_NEB) if isinstance(_BASE_NEB, type) else (NEB, DyNEB)
)
_SPC_ALLOWED_PROPS: frozenset[str] = frozenset(all_properties)


def _is_neb_like(obj: Any) -> bool:
    """Return True for ASE NEB objects and duck-typed ``BatchedNEB``."""
    return isinstance(obj, _NEB_TYPES) or (
        not isinstance(obj, Atoms)
        and hasattr(obj, "images")
        and callable(getattr(obj, "get_forces", None))
    )


def _attach_spc_preserving_uq(
    target: Atoms,
    results: Mapping[str, Any],
) -> None:
    """Attach valid ASE ``SPC`` properties while storing committee UQ."""
    spc_kw = {k: v for k, v in results.items() if k in _SPC_ALLOWED_PROPS}
    target.calc = SPC(target, **spc_kw)
    if "energy_std" in results and results["energy_std"] is not None:
        target.info["energy_std"] = float(results["energy_std"])
    if "forces_std" in results and results["forces_std"] is not None:
        target.info["forces_std"] = np.array(
            results["forces_std"], dtype=float, copy=True
        )


_ERR_MSG = "Optimization failed because of infinite position."
OPTIMIZE_METHODS: dict[str, type[Optimizer]] = {}
for k in ase.optimize.__all__:
    v = getattr(ase.optimize, k)
    if isinstance(v, type) and issubclass(v, Optimizer):
        OPTIMIZE_METHODS[k] = v


def _resolve_vib_indices(
    atoms: Atoms,
    indices: Sequence[int] | np.ndarray | None = None,
) -> np.ndarray:
    """Resolve atom indices to vibrate, matching ASE ``Vibrations``."""
    if indices is None:
        fixed_indices: list[int] = []
        for constr in atoms.constraints:
            if isinstance(constr, FixAtoms):
                fixed_indices.extend(int(i) for i in constr.get_indices())
        fixed_set = set(fixed_indices)
        return np.asarray(
            [i for i in range(len(atoms)) if i not in fixed_set],
            dtype=int,
        )
    idx = np.asarray(indices, dtype=int).reshape(-1)
    if len(idx) != len(set(idx.tolist())):
        raise ValueError("one (or more) indices included more than once")
    return idx


def _fill_vib_hessian_batched(
    atoms: Atoms,
    eff_calc: Calculator,
    idx: np.ndarray,
    pos0: np.ndarray,
    hessian: np.ndarray,
    *,
    step: float,
    nfree: int,
    batch_fn: Any,
    map_fn: Any,
) -> None:
    """Populate raw FD rows of ``hessian`` via ``batch_fn`` or ``map_fn``."""
    disp_specs: list[tuple[int, int, float]] = []
    for row_i in range(len(idx)):
        for coord in range(3):
            r_idx = 3 * row_i + coord
            if nfree == 2:
                disp_specs.extend(((r_idx, -1, -step), (r_idx, 1, step)))
            else:
                disp_specs.extend(
                    (
                        (r_idx, -2, -2.0 * step),
                        (r_idx, -1, -step),
                        (r_idx, 1, step),
                        (r_idx, 2, 2.0 * step),
                    )
                )

    per_row_forces: dict[int, dict[int, np.ndarray]] = {}
    chunk_sz = 32
    for start_k in range(0, len(disp_specs), chunk_sz):
        sub_specs = disp_specs[start_k : start_k + chunk_sz]
        frames: list[Atoms] = []
        for r_idx, _, d_val in sub_specs:
            frame = atoms.copy()
            a = int(idx[r_idx // 3])
            coord = r_idx % 3
            frame.positions[a, coord] = pos0[a, coord] + d_val
            frames.append(frame)
        forces_raw: Any = (
            batch_fn(frames)
            if callable(batch_fn)
            else map_fn(eff_calc.get_forces, frames)
        )
        forces_list: list[Any] = list(forces_raw)
        for (r_idx, sign_tag, _), f_arr in zip(
            sub_specs, forces_list, strict=True
        ):
            per_row_forces.setdefault(r_idx, {})[sign_tag] = np.asarray(
                f_arr, dtype=float
            )

    for r_idx in range(3 * len(idx)):
        row_f = per_row_forces[r_idx]
        if nfree == 2:
            hessian[r_idx] = (
                0.5 * (row_f[-1] - row_f[1])[idx].ravel() / (2.0 * step)
            )
        else:
            hessian[r_idx] = (
                -row_f[-2] + 8.0 * row_f[-1] - 8.0 * row_f[1] + row_f[2]
            )[idx].ravel() / (12.0 * 2.0 * step)


def _fill_vib_hessian_serial(
    atoms: Atoms,
    eff_calc: Calculator,
    idx: np.ndarray,
    pos0: np.ndarray,
    hessian: np.ndarray,
    *,
    step: float,
    nfree: int,
) -> None:
    """Populate raw FD rows of ``hessian`` sequentially on one working copy."""
    work = atoms.copy()
    work.calc = eff_calc
    row = 0
    for atom_i in idx:
        a = int(atom_i)
        for coord in range(3):
            work.positions[a, coord] = pos0[a, coord] - step
            f_minus = np.asarray(eff_calc.get_forces(work), dtype=float)
            work.positions[a, coord] = pos0[a, coord] + step
            f_plus = np.asarray(eff_calc.get_forces(work), dtype=float)
            if nfree == 2:
                hessian[row] = (
                    0.5 * (f_minus - f_plus)[idx].ravel() / (2.0 * step)
                )
            else:
                work.positions[a, coord] = pos0[a, coord] - 2.0 * step
                f_mm = np.asarray(eff_calc.get_forces(work), dtype=float)
                work.positions[a, coord] = pos0[a, coord] + 2.0 * step
                f_pp = np.asarray(eff_calc.get_forces(work), dtype=float)
                hessian[row] = (-f_mm + 8.0 * f_minus - 8.0 * f_plus + f_pp)[
                    idx
                ].ravel() / (12.0 * 2.0 * step)
            work.positions[a, coord] = pos0[a, coord]
            row += 1


def call_vib(
    atoms: Atoms,
    calc: Calculator | None,
    *,
    ignore_fqmin: float = 10.0,
    indices: Sequence[int] | np.ndarray | None = None,
    delta: float = 0.01,
    nfree: int = 2,
    **kwargs,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute harmonic frequencies (cm^-1) & modes via in-memory central FD."""
    if nfree not in (2, 4):
        raise ValueError(f"nfree must be 2 or 4, got {nfree}")
    eff_calc = calc if calc is not None else atoms.calc
    if eff_calc is None:
        raise ValueError("Please set calculator.")
    eff_calc.reset()

    idx = _resolve_vib_indices(atoms, indices=indices)
    masses = atoms.get_masses()
    if np.any(masses[idx] == 0):
        raise RuntimeError(
            "Zero mass encountered in one or more of the vibrated atoms."
        )

    pos0 = atoms.get_positions().copy()
    n_dof = 3 * len(idx)
    hessian = np.empty((n_dof, n_dof), dtype=float)
    step = float(delta)
    map_fn = kwargs.get("map_fn")
    batch_fn = getattr(eff_calc, "get_forces_batch", None)

    if (callable(batch_fn) or callable(map_fn)) and len(idx) > 0:
        _fill_vib_hessian_batched(
            atoms,
            eff_calc,
            idx,
            pos0,
            hessian,
            step=step,
            nfree=nfree,
            batch_fn=batch_fn,
            map_fn=map_fn,
        )
    else:
        _fill_vib_hessian_serial(
            atoms, eff_calc, idx, pos0, hessian, step=step, nfree=nfree
        )

    for i in range(n_dof):
        hessian[i, i] *= 2.0
        for j in range(i + 1, n_dof):
            s_ij = hessian[i, j] + hessian[j, i]
            hessian[i, j] = s_ij
            hessian[j, i] = s_ij
    vibdata = VibrationsData.from_2d(atoms, hessian, indices=idx.tolist())
    eng, modes = vibdata.get_energies_and_modes(all_atoms=True)
    freq = np.asarray(eng / invcm, dtype=complex)
    # Preserve raw unmutated real/imaginary frequencies (cm^-1); downstream
    # thermochemistry applies Truhlar clamping (low_freq_treatment='clamp').
    del ignore_fqmin
    freq = np.real(freq) - np.imag(freq)
    return freq, modes


def call_optimization(
    atoms: Atoms,
    calc: Calculator,
    *,
    method: str = "LBFGS",
    logfile: IO | Path | str | None = None,
    trajectory: str | Path | None = None,
    append_trajectory: bool = False,
    max_steps: int = 100,
    fmax: float = 0.01,
    record_trajectory: bool = True,
) -> tuple[list[Atoms], bool]:
    """Optimize the `ase.Atoms`.

    Parameters
    ----------
    atoms : Atoms
        The atoms to optimize.
    calc : Calculator
        The calculator to use.
    method : str, optional
        The method to use. Defaults to "LBFGS".
    max_steps : int, optional
        The maximum number of steps. Defaults to 100.
    fmax : float, optional
        The maximum force. Defaults to 1e-4.
    record_trajectory : bool, optional
        When False, skip per-step ``Atoms.copy()`` snapshots and return only
        the final frame (or final NEB band). Defaults to True.

    Returns:
    -------
    tuple[list[Atoms], bool]
        The optimized atoms trajectory and whether the optimization converged.
    """
    assert method in OPTIMIZE_METHODS, (
        f"Method {method} not found in `ase.optimize`."
    )
    from arrayff.optimize import call_optimization as _arrayff_call_optimization

    res = _arrayff_call_optimization(
        atoms,
        None if _is_neb_like(atoms) else calc,
        method=method,
        max_steps=int(max_steps),
        fmax=float(fmax),
        logfile=logfile,
        trajectory=trajectory,
        append_trajectory=append_trajectory,
        record_trajectory=record_trajectory,
    )
    return res.lst, res.converged


@dc.dataclass
class DimerRunResult:
    """Detailed outcome returned by :func:`call_dimer_extended`."""

    trajectory: list[Atoms]
    final_atoms: Atoms
    converged: bool
    eigenmode: np.ndarray | None = None
    curvature: float = float("inf")
    n_steps: int = 0
    n_force_calls: int = 0
    early_matched_hash: str | None = None
    early_angle_deg: float | None = None
    audit_candidate_hash: str | None = None


@contextmanager
def _count_calculator_calls(calc: Calculator | None) -> Iterator[list[int]]:
    """Count ``calc.calculate`` calls without altering calculator state."""
    counter = [0]
    if calc is None or not hasattr(calc, "calculate"):
        yield counter
        return
    had_instance_attr = "calculate" in getattr(calc, "__dict__", {})
    orig = calc.calculate

    def _wrapped(*args: Any, **kwargs: Any) -> Any:
        counter[0] += 1
        return orig(*args, **kwargs)

    wrapped = False
    try:
        calc.calculate = _wrapped
        wrapped = True
    except Exception:
        wrapped = False
    try:
        yield counter
    finally:
        if wrapped:
            if had_instance_attr:
                calc.calculate = orig
            else:
                try:
                    delattr(calc, "calculate")
                except Exception:
                    calc.calculate = orig


def _resolve_dimer_mask(
    atoms: Atoms,
    *,
    parse_mask_from_atoms: bool = True,
    mask: list[bool] | np.ndarray | None = None,
) -> list[bool]:
    if mask is None and parse_mask_from_atoms:
        fixed_indices: list[int] = []
        for constr in atoms.constraints:
            if isinstance(constr, FixAtoms):
                fixed_indices.extend(constr.get_indices())
        fixed_set = set(fixed_indices)
        return [i not in fixed_set for i in range(len(atoms))]
    if mask is None:
        return [True] * len(atoms)
    return np.asarray(mask, dtype=bool).tolist()


def _init_dimer_trajectory_frame(
    atoms: Atoms,
    *,
    record_trajectory: bool,
    trajectory: str | Path | None,
    append_trajectory: bool,
) -> tuple[list[Atoms], Any]:
    """Initialize trajectory list and optional ``TrajectoryWriter``."""
    atoms.calc.reset()  # type: ignore[union-attr]
    if record_trajectory or trajectory is not None:
        atoms.get_potential_energy()
        target = atoms.copy()
        _attach_spc_preserving_uq(target, atoms.calc.results)  # type: ignore[union-attr]
        target.info["dimer_curvature"] = np.inf
        data: list[Atoms] = [target]
        if trajectory is not None:
            mode = "a" if append_trajectory else "w"
            traj = TrajectoryWriter(trajectory, mode)
            traj.write(atoms=data[-1])
        else:
            traj = None
        return data, traj
    target = atoms.copy()
    target.info["dimer_curvature"] = np.inf
    return [target], None


def _check_ase_dimer_ip_sps(
    cur_pos: np.ndarray,
    init_pos: np.ndarray,
    mask_arr: np.ndarray,
    d_atoms: MinModeAtoms,
    known_sps: tuple[list[str], np.ndarray, np.ndarray | None],
    *,
    cos_thresh: float,
    ip_sps_min_disp: float,
    ip_sps_mode_cos_min: float,
) -> tuple[str | None, float | None]:
    """Return ``(matched_hash, angle_deg)`` if ``cur_pos`` aligns with an SP."""
    raw_atoms = d_atoms.get_atoms()
    diff = cur_pos - init_pos
    pbc = np.asarray(raw_atoms.get_pbc(), dtype=bool)
    if bool(np.any(pbc)):
        diff, _ = find_mic(
            diff,
            raw_atoms.get_cell(),
            pbc=pbc,  # type: ignore[arg-type]
        )
    dR_free = diff[mask_arr].reshape(-1)
    norm_dR = float(np.linalg.norm(dR_free))
    if norm_dR < ip_sps_min_disp:
        return None, None
    sp_hashes, sp_dR_unit, sp_modes_unit = known_sps
    if (
        sp_dR_unit.ndim != 2
        or sp_dR_unit.shape[0] == 0
        or sp_dR_unit.shape[1] != dR_free.size
    ):
        return None, None
    cos_vals = sp_dR_unit @ (dR_free / norm_dR)
    best_idx = int(np.argmax(cos_vals))
    best_cos = float(np.clip(cos_vals[best_idx], -1.0, 1.0))
    if best_cos < cos_thresh:
        return None, None

    if sp_modes_unit is not None and sp_modes_unit.shape == sp_dR_unit.shape:
        ref_m = sp_modes_unit[best_idx]
        if float(np.linalg.norm(ref_m)) > 0.5:
            cur_m = d_atoms.get_eigenmode()
            if cur_m is not None:
                cm = np.asarray(cur_m, dtype=float)[mask_arr].reshape(-1)
                cm_n = float(np.linalg.norm(cm))
                if (
                    cm_n <= 1e-12
                    or abs(float(np.dot(ref_m, cm / cm_n)))
                    < ip_sps_mode_cos_min
                ):
                    return None, None
    return sp_hashes[best_idx], float(np.rad2deg(np.arccos(best_cos)))


def _record_dimer_frame(
    data: list[Atoms],
    dim_rlx: Any,
    traj: Any,
) -> Atoms:
    """Append a dimer frame to ``data`` and optional ``traj`` writer."""
    _trajectory_record(container=data, object=dim_rlx)
    if traj is not None:
        traj.write(atoms=data[-1])
    return data[-1]


def _run_ase_dimer_loop(
    dim_rlx: Any,
    d_atoms: MinModeAtoms,
    data: list[Atoms],
    traj: Any,
    *,
    init_pos: np.ndarray,
    mask_arr: np.ndarray,
    fmax: float,
    max_steps: int,
    record_trajectory: bool,
    known_sps: tuple[list[str], np.ndarray, np.ndarray | None] | None,
    ip_sps_enabled: bool,
    ip_sps_interval: int,
    cos_thresh: float,
    ip_sps_min_disp: float,
    ip_sps_min_neg_steps: int,
    ip_sps_mode_cos_min: float,
    audit_no_ip_sps: bool,
) -> tuple[bool, int, Atoms, str | None, float | None, str | None]:
    """Iterate ``dim_rlx.irun`` with trajectory capture and IP-SPS checks."""
    converged = False
    n_steps = 0
    neg_curv_streak = 0
    final_atoms = data[0]
    early_matched_hash: str | None = None
    early_angle_deg: float | None = None
    audit_candidate_hash: str | None = None
    want_frames = bool(record_trajectory or traj is not None)

    for step_idx, converged in enumerate(
        dim_rlx.irun(fmax=fmax, steps=max_steps)
    ):
        if step_idx == 0:
            if want_frames:
                final_atoms = _record_dimer_frame(data, dim_rlx, traj)
            if not converged:
                continue
            n_steps = 1
        else:
            n_steps = step_idx
        cur_pos = d_atoms.get_atoms().get_positions()
        if not np.all(np.isfinite(cur_pos)):
            raise RuntimeError(_ERR_MSG)
        neg_curv_streak = (
            neg_curv_streak + 1 if float(d_atoms.get_curvature()) < 0.0 else 0
        )
        if converged or want_frames:
            final_atoms = _record_dimer_frame(data, dim_rlx, traj)
        if converged:
            break
        if (
            ip_sps_enabled
            and (n_steps % ip_sps_interval == 0)
            and neg_curv_streak >= ip_sps_min_neg_steps
        ):
            assert known_sps is not None
            m_hash, m_deg = _check_ase_dimer_ip_sps(
                cur_pos,
                init_pos,
                mask_arr,
                d_atoms,
                known_sps,
                cos_thresh=cos_thresh,
                ip_sps_min_disp=ip_sps_min_disp,
                ip_sps_mode_cos_min=ip_sps_mode_cos_min,
            )
            if m_hash is not None:
                if audit_no_ip_sps:
                    if audit_candidate_hash is None:
                        audit_candidate_hash = m_hash
                        early_angle_deg = m_deg
                else:
                    early_matched_hash = m_hash
                    early_angle_deg = m_deg
                    break

    if not converged and not record_trajectory:
        _trajectory_record(container=data, object=dim_rlx)
        final_atoms = data[-1]
    return (
        converged,
        n_steps,
        final_atoms,
        early_matched_hash,
        early_angle_deg,
        audit_candidate_hash,
    )


def call_dimer_extended(
    atoms: Atoms,
    calc: Calculator,
    *,
    displacement: np.ndarray | None = None,
    logfile: IO | Path | str | None = None,
    trajectory: str | Path | None = None,
    append_trajectory: bool = False,
    parse_mask_from_atoms: bool = True,
    mask: list[bool] | np.ndarray | None = None,
    max_steps: int = 1000,
    fmax: float = 0.02,
    random_seed: int | None = None,
    record_trajectory: bool = True,
    known_sps: tuple[list[str], np.ndarray, np.ndarray | None] | None = None,
    thetacutoff: float = -1.0,
    ip_sps_interval: int = 10,
    ip_sps_min_disp: float = 0.2,
    ip_sps_min_neg_steps: int = 2,
    ip_sps_mode_cos_min: float = 0.85,
    audit_no_ip_sps: bool = False,
    **kwargs,
) -> DimerRunResult:
    """Run a dimer search with optional batch-frozen Known-SP IP-SPS pruning."""
    mask_list = _resolve_dimer_mask(
        atoms,
        parse_mask_from_atoms=parse_mask_from_atoms,
        mask=mask,
    )
    mask_arr = np.asarray(mask_list, dtype=bool)
    if calc is not None:
        atoms.calc = calc
    if atoms.calc is None:
        raise ValueError("Please set calculator.")

    param: dict[str, Any] = kwargs.copy()
    param.update({"logfile": logfile, "mask": mask_list})
    if displacement is not None:
        param["initial_eigenmode_method"] = "displacement"
        param["displacement_method"] = "vector"
        displacement = np.asarray(displacement, dtype=float, copy=True)

    init_pos = atoms.get_positions().copy()
    cos_thresh = (
        float(np.cos(np.deg2rad(thetacutoff)))
        if thetacutoff > 0 and known_sps is not None
        else 2.0
    )

    with _count_calculator_calls(atoms.calc) as force_calls:
        data, traj = _init_dimer_trajectory_frame(
            atoms,
            record_trajectory=record_trajectory,
            trajectory=trajectory,
            append_trajectory=append_trajectory,
        )
        converged = False
        n_steps = 0
        early_matched_hash: str | None = None
        early_angle_deg: float | None = None
        audit_candidate_hash: str | None = None
        final_eigenmode: np.ndarray | None = None
        final_curvature: float = float("inf")
        final_atoms: Atoms = data[0]

        try:
            with DimerControl(**(kwargs | param)) as d_control:
                d_atoms = MinModeAtoms(
                    atoms, d_control, random_seed=random_seed
                )
                if logfile is None:
                    d_atoms.mlogfile = None
                d_atoms.displace(displacement_vector=displacement)
                with MinModeTranslate(
                    d_atoms, logfile=param["logfile"]
                ) as dim_rlx:
                    (
                        converged,
                        n_steps,
                        final_atoms,
                        early_matched_hash,
                        early_angle_deg,
                        audit_candidate_hash,
                    ) = _run_ase_dimer_loop(
                        dim_rlx,
                        d_atoms,
                        data,
                        traj,
                        init_pos=init_pos,
                        mask_arr=mask_arr,
                        fmax=fmax,
                        max_steps=max_steps,
                        record_trajectory=record_trajectory,
                        known_sps=known_sps,
                        ip_sps_enabled=bool(
                            thetacutoff > 0
                            and known_sps is not None
                            and ip_sps_interval > 0
                        ),
                        ip_sps_interval=ip_sps_interval,
                        cos_thresh=cos_thresh,
                        ip_sps_min_disp=ip_sps_min_disp,
                        ip_sps_min_neg_steps=ip_sps_min_neg_steps,
                        ip_sps_mode_cos_min=ip_sps_mode_cos_min,
                        audit_no_ip_sps=audit_no_ip_sps,
                    )
                    em = d_atoms.get_eigenmode()
                    if em is not None:
                        final_eigenmode = np.asarray(em, dtype=float).copy()
                    final_curvature = float(d_atoms.get_curvature())
        finally:
            if traj is not None:
                traj.close()

    return DimerRunResult(
        trajectory=data if record_trajectory else [data[0], final_atoms],
        final_atoms=final_atoms,
        converged=bool(converged),
        eigenmode=final_eigenmode,
        curvature=final_curvature,
        n_steps=n_steps,
        n_force_calls=force_calls[0],
        early_matched_hash=early_matched_hash,
        early_angle_deg=early_angle_deg,
        audit_candidate_hash=audit_candidate_hash,
    )


def call_dimer(
    atoms: Atoms,
    calc: Calculator,
    *,
    displacement: np.ndarray | None = None,
    logfile: IO | Path | str | None = None,
    trajectory: str | Path | None = None,
    append_trajectory: bool = False,
    parse_mask_from_atoms: bool = True,
    mask: list[bool] | np.ndarray | None = None,
    max_steps: int = 1000,
    fmax: float = 0.02,
    random_seed: int | None = None,
    **kwargs,
) -> tuple[list[Atoms], bool]:
    """Call dimer method to search transition state."""
    res = call_dimer_extended(
        atoms=atoms,
        calc=calc,
        displacement=displacement,
        logfile=logfile,
        trajectory=trajectory,
        append_trajectory=append_trajectory,
        parse_mask_from_atoms=parse_mask_from_atoms,
        mask=mask,
        max_steps=max_steps,
        fmax=fmax,
        random_seed=random_seed,
        record_trajectory=True,
        **kwargs,
    )
    return res.trajectory, res.converged


def build_neb_images(
    atoms: Atoms,
    calc: Calculator,
    final_atoms: Atoms,
    intermediate_atoms: Atoms | None = None,
    *,
    nimages: int = 5,
    method4interpolate: str = "linear",
    method4opt: str = "FIRE",
    max_steps: int = 100,
    fmax: float = 0.05,
    initial_optimized: bool = False,
) -> list[Atoms]:
    """Build the images of the NEB band.

    The `atoms` (i.e. the initial state) and the `final_atoms` (i.e. the
    final state) are optimized first.  If `intermediate_atoms` is given, it
    is used as an (unrelaxed) waypoint in the middle of the band, so that
    the band goes `initial -> intermediate -> final`; otherwise the interior
    images are interpolated directly between the two optimized states.

    Parameters
    ----------
    atoms : Atoms
        The initial state.
    calc : Calculator
        The calculator to use for relaxing the endpoints.
    final_atoms : Atoms
        The final state.
    intermediate_atoms : Atoms | None, optional
        The intermediate state, i.e. the waypoint of the band.
        Defaults to None.
    nimages : int, optional
        The number of images of the band (must be >= 3). Defaults to 5.
    method4interpolate : str, optional
        The method to interpolate the interior images, "linear" or "idpp".
        Only "linear" is supported when `intermediate_atoms` is given,
        because the band then crosses the waypoint.
    method4opt : str, optional
        The optimizer for relaxing the endpoints. Defaults to "FIRE".
    max_steps : int, optional
        The maximum number of steps for relaxing the endpoints.
    fmax : float, optional
        The maximum force for relaxing the endpoints.

    Returns
    -------
    list[Atoms]
        The images of the NEB band, from the initial to the final state.
    """
    assert nimages >= 3, "nimages must be at least 3."
    images: list[Atoms] = []
    if initial_optimized:
        images.append(atoms.copy())
        endpoints = [("final", final_atoms)]
    else:
        endpoints = [("initial", atoms), ("final", final_atoms)]
    for k, at in endpoints:
        lst, converged = call_optimization(
            at.copy(),
            calc,
            method=method4opt,
            max_steps=max_steps,
            trajectory=None,
            logfile=None,
            fmax=fmax,
            record_trajectory=False,
        )
        if not converged:
            raise RuntimeError(f"Optimization did not converge for {k} image.")
        images.append(lst[-1])
    assert len(images) == 2
    first, last = images[0], images[-1]

    # the first image is the optimized initial state, the last image is the
    # optimized final state, and the interior images are interpolated with MIC.
    use_mic = bool(np.any(np.asarray(first.get_pbc(), dtype=bool)))
    result: list[Atoms] = [first.copy() for _ in range(nimages - 1)]
    result.append(last)
    if intermediate_atoms is None:
        interpolate_images(result, mic=use_mic)
        if method4interpolate == "idpp":
            idpp_interpolate(result, traj=None, log=None, mic=use_mic)  # type: ignore[arg-type]
        elif method4interpolate != "linear":
            raise NotImplementedError(
                f"Unknown method4interpolate: {method4interpolate}"
            )
    else:
        if method4interpolate != "linear":
            raise NotImplementedError(
                "Only `method4interpolate='linear'` is supported "
                + "when `intermediate_atoms` is given."
            )
        # Piecewise linear MIC interpolation through the intermediate waypoint.
        pos_init = np.asarray(first.positions, dtype=float)
        pos_middle_raw = np.asarray(intermediate_atoms.positions, dtype=float)
        pos_final_raw = np.asarray(last.positions, dtype=float)
        if use_mic:
            d_im, _ = find_mic(
                pos_middle_raw - pos_init,
                first.cell,
                pbc=first.pbc,  # type: ignore[arg-type]
            )
            pos_middle = pos_init + np.asarray(d_im, dtype=float)
            d_mf, _ = find_mic(
                pos_final_raw - pos_middle,
                first.cell,
                pbc=first.pbc,  # type: ignore[arg-type]
            )
            pos_final = pos_middle + np.asarray(d_mf, dtype=float)
        else:
            pos_middle = pos_middle_raw
            pos_final = pos_final_raw
        imiddle: int = nimages // 2
        for k in range(1, nimages - 1):
            if k < imiddle:
                t = k / imiddle
                pos = pos_init * (1.0 - t) + pos_middle * t
            elif k == imiddle:
                pos = pos_middle
            else:
                t = (k - imiddle) / (nimages - 1 - imiddle)
                pos = pos_middle * (1.0 - t) + pos_final * t
            result[k].set_positions(pos)
    return result


class _SharedCalculatorProxy(Calculator):
    """Lightweight per-image Calculator proxy sharing one underlying Calculator.

    Preserves independent per-image ``self.atoms`` and ``self.results`` caches
    for ``DyNEB(dynamic_relaxation=True)`` and trajectory recording without
    deep-copying model weights across every NEB image.
    """

    def __init__(self, shared_calc: Calculator) -> None:
        super().__init__()
        self._shared_calc = shared_calc
        impl = getattr(shared_calc, "implemented_properties", None)
        if impl:
            self.implemented_properties = list(impl)
        else:
            self.implemented_properties = ["energy", "forces", "stress"]

    def calculate(
        self,
        atoms: Atoms | None = None,
        properties: Sequence[str] | None = None,
        system_changes: list[str] | None = None,
    ) -> None:
        from ase.calculators.calculator import all_changes

        props = ["energy"] if properties is None else list(properties)
        eff_changes = all_changes if system_changes is None else system_changes
        super().calculate(atoms, props, eff_changes)
        if self.atoms is None:
            raise RuntimeError("No atoms attached to _SharedCalculatorProxy.")
        self._shared_calc.reset()
        results: dict[str, Any] = {}
        if "forces" in props:
            results["forces"] = np.array(
                self._shared_calc.get_forces(self.atoms), copy=True
            )
            e_val = self._shared_calc.get_potential_energy(self.atoms)
            results["energy"] = float(0.0 if e_val is None else e_val)
        elif "energy" in props:
            e_val = self._shared_calc.get_potential_energy(self.atoms)
            results["energy"] = float(0.0 if e_val is None else e_val)
            if "forces" in getattr(self._shared_calc, "results", {}):
                results["forces"] = np.array(
                    self._shared_calc.results["forces"], copy=True
                )
        if "stress" in props:
            results["stress"] = np.array(
                self._shared_calc.get_stress(self.atoms), copy=True
            )
        for k, v in getattr(self._shared_calc, "results", {}).items():
            if k not in results:
                results[k] = v.copy() if isinstance(v, np.ndarray) else v
        self.results = results


def _clone_calculator(
    calc: Calculator,
    calc_factory: Callable[[], Calculator] | None = None,
) -> Calculator:
    """Build an independent calculator for one NEB image.

    `deepcopy` is fast for lightweight calculators (e.g. EMT) but can fail on
    compiled PyTorch models (e.g. NequIP); fall back to `calc_factory` when
    provided.
    """
    try:
        return deepcopy(calc)
    except Exception:
        if calc_factory is not None:
            return calc_factory()
        raise


def run_neb(
    images: list[Atoms],
    calc: Calculator,
    *,
    climb: bool = True,
    k4spring: float = 0.1,
    dynamic_relaxation: bool = True,
    method4spring: str = "improvedtangent",
    logfile: IO | Path | str | None = None,
    trajectory: str | Path | None = None,
    append_trajectory: bool = False,
    method4opt: str = "FIRE",
    max_steps: int = 100,
    fmax: float = 0.05,
    calc_factory: Callable[[], Calculator] | None = None,
    calculators: Sequence[Calculator] | None = None,
    record_trajectory: bool = True,
) -> tuple[list[Atoms], bool]:
    """Run the NEB optimization on the given images.

    Parameters
    ----------
    images : list[Atoms]
        The images of the NEB band (see `build_neb_images`).
    calc : Calculator
        The calculator to use.
    climb : bool, optional
        Whether to climb. Defaults to True.
    k4spring : float, optional
        The spring constant. Defaults to 0.1.
    dynamic_relaxation : bool, optional
        Whether to use dynamic relaxation. Defaults to True.
        True skips images with forces below the convergence criterion.
        This is updated after each force call; if a previously converged
        image goes out of tolerance (due to spring adjustments between
        the image and its neighbors), it will be optimized again.
        False reverts to the default NEB implementation.
    method4spring : str, optional
        The method of the spring forces. Defaults to "improvedtangent".
    method4opt : str, optional
        The optimizer. Defaults to "FIRE".
    max_steps : int, optional
        The maximum number of steps. Defaults to 100.
    fmax : float, optional
        The maximum force. Defaults to 0.05.

    Returns
    -------
    tuple[list[Atoms], bool]
        The optimized atoms trajectory and whether the optimization converged.
    """
    assert len(images) >= 3, "The NEB band must have at least 3 images."
    # Fast single-model batched path for ArrayFF calculators (zero GPU memory
    # duplication across interior images).
    arrayff_pot = getattr(calc, "potential", None)
    if arrayff_pot is not None and callable(
        getattr(arrayff_pot, "total_energy", None)
    ):
        try:
            import arrayff.optimize as _aff_opt

            batched_neb_cls: Any = getattr(_aff_opt, "BatchedNEB", None)
            if batched_neb_cls is not None:
                for at in (images[0], images[-1]):
                    at.calc = _SharedCalculatorProxy(calc)
                    at.calc.reset()
                    at.get_potential_energy()
                neb_batched = batched_neb_cls(
                    images,
                    arrayff_pot,
                    k=k4spring,
                    climb=climb,
                    method=method4spring,
                )
                return call_optimization(
                    neb_batched,  # type: ignore
                    calc,
                    method=method4opt,
                    max_steps=max_steps,
                    trajectory=trajectory,
                    append_trajectory=append_trajectory,
                    logfile=logfile,
                    fmax=fmax,
                    record_trajectory=record_trajectory,
                )
        except Exception:
            pass

    use_pool = calculators is not None and len(calculators) == len(images)
    for idx_img, at in enumerate(images):
        if use_pool and calculators is not None:
            at.calc = calculators[idx_img]
        elif calc_factory is not None:
            at.calc = _clone_calculator(calc, calc_factory=calc_factory)
        else:
            at.calc = _SharedCalculatorProxy(calc)
        at.calc.reset()
        at.get_potential_energy()
    if dynamic_relaxation:
        neb_sig = inspect.signature(DyNEB.__init__).parameters
        neb_kwargs: dict[str, Any] = {
            "method": method4spring,
            "climb": climb,
            "k": k4spring,
            # Note: the `fmax` of `DyNEB` must be identical to the one of the
            # optimizer, otherwise the dynamic relaxation skips wrong images.
            "fmax": fmax,
        }
        if "dynamic_relaxation" in neb_sig:
            neb_kwargs["dynamic_relaxation"] = True
        neb: Any = DyNEB(images, **neb_kwargs)
    else:
        neb = NEB(
            images,
            method=method4spring,
            climb=climb,
            k=k4spring,
        )
    return call_optimization(
        neb,  # type: ignore
        calc,
        method=method4opt,
        max_steps=max_steps,
        trajectory=trajectory,
        append_trajectory=append_trajectory,
        logfile=logfile,
        fmax=fmax,
        record_trajectory=record_trajectory,
    )


def call_neb(
    atoms: Atoms,
    calc: Calculator,
    final_atoms: Atoms,
    intermediate_atoms: Atoms | None = None,
    *,
    nimages: int = 5,
    climb: bool = True,
    k4spring: float = 0.1,
    dynamic_relaxation: bool = True,
    method4spring: str = "improvedtangent",
    method4interpolate: str = "linear",
    logfile: IO | Path | str | None = None,
    trajectory: str | Path | None = None,
    append_trajectory: bool = False,
    method4opt: str = "FIRE",
    max_steps: int = 100,
    fmax: float = 0.05,
    calc_factory: Callable[[], Calculator] | None = None,
    calculators: Sequence[Calculator] | None = None,
    initial_optimized: bool = False,
    record_trajectory: bool = True,
) -> tuple[list[Atoms], bool]:
    """Call NEB method to search transition state.

    The band is built by `build_neb_images` (the given `intermediate_atoms`
    is used as the waypoint of the band if it is not None) and optimized by
    `run_neb`.

    Parameters
    ----------
    atoms : Atoms
        The initial state.
    calc : Calculator
        The calculator to use.
    final_atoms : Atoms
        The final state.
    intermediate_atoms : Atoms | None, optional
        The intermediate state (the waypoint of the band). Defaults to None.
    nimages : int, optional
        The number of images. Defaults to 5. Must be >= 3.
    climb : bool, optional
        Whether to climb. Defaults to True.
    k4spring : float, optional
        The spring constant. Defaults to 0.1.
    dynamic_relaxation : bool, optional
        Whether to use dynamic relaxation. Defaults to True.
        True skips images with forces below the convergence criterion.
        This is updated after each force call; if a previously converged
        image goes out of tolerance (due to spring adjustments between
        the image and its neighbors), it will be optimized again.
        False reverts to the default NEB implementation.
    method4spring : str | None, optional
        The method to use for spring optimization. Defaults to None.
        Choice betweeen five methods:

            * aseneb: legacy ase NEB implementation
            * improvedtangent: Paper I NEB implementation (default)
            * eb: Paper III full spring force implementation
            * spline: Paper IV spline interpolation (supports precon)
            * string: Paper IV string method (supports precon)

    method4interpolate : str, optional
        The method to interpolate the interior images. Defaults to "linear".
        'linear' provides a standard straight-line interpolation, while
        'idpp' uses an image-dependent pair potential.  Only 'linear' is
        supported when `intermediate_atoms` is given.

    Paper I:
        G. Henkelman and H. Jonsson, Chem. Phys, 113, 9978 (2000).
        :doi:`10.1063/1.1323224`

    Paper II:
        G. Henkelman, B. P. Uberuaga, and H. Jonsson, Chem. Phys,
        113, 9901 (2000).
        :doi:`10.1063/1.1329672`

    Paper III:
        E. L. Kolsbjerg, M. N. Groves, and B. Hammer, J. Chem. Phys,
        145, 094107 (2016)
        :doi:`10.1063/1.4961868`

    Paper IV:
        S. Makri, C. Ortner and J. R. Kermode, J. Chem. Phys.
        150, 094109 (2019)
        https://dx.doi.org/10.1063/1.5064465


    Returns:
    -------
    tuple[list[Atoms], bool]
        The optimized atoms trajectory and whether the optimization converged.
    """
    images: list[Atoms] = build_neb_images(
        atoms=atoms,
        calc=calc,
        final_atoms=final_atoms,
        intermediate_atoms=intermediate_atoms,
        nimages=nimages,
        method4interpolate=method4interpolate,
        method4opt=method4opt,
        max_steps=max_steps,
        fmax=fmax,
        initial_optimized=initial_optimized,
    )
    return run_neb(
        images=images,
        calc=calc,
        climb=climb,
        k4spring=k4spring,
        dynamic_relaxation=dynamic_relaxation,
        method4spring=method4spring,
        logfile=logfile,
        trajectory=trajectory,
        append_trajectory=append_trajectory,
        method4opt=method4opt,
        max_steps=max_steps,
        fmax=fmax,
        calc_factory=calc_factory,
        calculators=calculators,
        record_trajectory=record_trajectory,
    )


def _trajectory_record(container: list[Atoms], object: Dynamics) -> None:
    """Record the trajectory of the dynamics object.

    Parameters
    ----------
    container : list[Atoms]
        The container to store the trajectory.
    object : Dynamics
        The dynamics object to record.

    Returns: None
    -------------
    """
    if isinstance(object, (DimerTranslate, MinModeTranslate)):
        d_atoms = object.atoms
        assert isinstance(d_atoms, MinModeAtoms)
        atoms0: Atoms = d_atoms.get_atoms()
        assert isinstance(atoms0.calc, Calculator)
        d_atoms.get_potential_energy()
        target = atoms0.copy()
        _attach_spc_preserving_uq(target, atoms0.calc.results)
        target.info["dimer_curvature"] = d_atoms.get_curvature()
        container.append(target)
    elif isinstance(object, Dynamics):
        if _is_neb_like(object.atoms):
            neb_obj: Any = object.atoms
            for atoms in neb_obj.images:
                target = atoms.copy()
                assert isinstance(atoms.calc, Calculator)
                _attach_spc_preserving_uq(target, atoms.calc.results)
                container.append(target)
        else:
            target = object.atoms.copy()
            assert isinstance(object.atoms.calc, Calculator)
            _attach_spc_preserving_uq(target, object.atoms.calc.results)
            container.append(target)
    else:
        raise ValueError(f"Unknown type {type(object)}.")
