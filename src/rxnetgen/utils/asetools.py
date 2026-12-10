from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from copy import deepcopy
import dataclasses as dc
from pathlib import Path
from typing import IO, Any
import warnings

import ase.optimize
import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator
from ase.calculators.singlepoint import SinglePointCalculator as SPC
from ase.constraints import FixAtoms
from ase.io.trajectory import TrajectoryWriter
from ase.mep import DimerControl, MinModeAtoms, idpp_interpolate
from ase.mep import interpolate as interpolate_images
from ase.mep.dimer import DimerTranslate, MinModeTranslate
from ase.mep.neb import NEB, BaseNEB, DyNEB
from ase.optimize.optimize import Dynamics, Optimizer
from ase.units import invcm
from ase.vibrations import VibrationsData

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
    """Compute harmonic frequencies (cm^-1) & modes via in-memory central FD.

    Reproduces ``ase.vibrations.Vibrations(atoms, delta=delta, nfree=nfree)``
    bit-for-bit without creating ``1 + 6 * N_free`` temporary JSON cache files
    on disk, and without destroying any cached ``SinglePointCalculator`` results
    attached to ``atoms``.

    Parameters
    ----------
    atoms : Atoms
        The atoms to analyze.
    calc : Calculator | None
        The calculator to use (defaults to ``atoms.calc`` if ``None``).
    ignore_fqmin : float, optional
        The minimum frequency to ignore. Defaults to 10.0.
        Effect: the element frequency will be set to 1e-5 if the
          absolute value of element frequency is smaller than this value.
    indices : Sequence[int] | np.ndarray | None, optional
        Subset of atom indices to displace. ``None`` uses all non-fixed atoms.
    delta : float, optional
        Finite-difference step in Angstrom. Defaults to 0.01.
    nfree : int, optional
        Number of displacements per coordinate (2 or 4). Defaults to 2.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        The frequencies in cm^-1 and the harmonic modes.
    """
    assert nfree in (2, 4), f"nfree must be 2 or 4, got {nfree}"
    eff_calc = calc if calc is not None else atoms.calc
    assert eff_calc is not None, "Please set calculator."
    eff_calc.reset()

    idx = _resolve_vib_indices(atoms, indices=indices)
    masses = atoms.get_masses()
    if np.any(masses[idx] == 0):
        raise RuntimeError(
            "Zero mass encountered in one or more of the vibrated atoms."
        )

    work = atoms.copy()
    work.calc = eff_calc
    pos0 = atoms.get_positions().copy()
    n_dof = 3 * len(idx)
    hessian = np.empty((n_dof, n_dof), dtype=float)
    step = float(delta)

    row = 0
    for atom_i in idx:
        a = int(atom_i)
        for coord in range(3):
            work.positions[a, coord] = pos0[a, coord] - step
            f_minus = eff_calc.get_forces(work)
            work.positions[a, coord] = pos0[a, coord] + step
            f_plus = eff_calc.get_forces(work)
            if nfree == 2:
                hessian[row] = (
                    0.5 * (f_minus - f_plus)[idx].ravel() / (2.0 * step)
                )
            else:
                work.positions[a, coord] = pos0[a, coord] - 2.0 * step
                f_mm = eff_calc.get_forces(work)
                work.positions[a, coord] = pos0[a, coord] + 2.0 * step
                f_pp = eff_calc.get_forces(work)
                hessian[row] = (-f_mm + 8.0 * f_minus - 8.0 * f_plus + f_pp)[
                    idx
                ].ravel() / (12.0 * 2.0 * step)
            work.positions[a, coord] = pos0[a, coord]
            row += 1

    hessian += hessian.copy().T
    vibdata = VibrationsData.from_2d(atoms, hessian, indices=idx)
    eng, modes = vibdata.get_energies_and_modes(all_atoms=True)
    freq = np.asarray(eng / invcm, dtype=complex)
    freq = np.real(freq) - np.imag(freq)  # complex to real
    freq[np.abs(freq) < abs(ignore_fqmin)] = 1e-5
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
    OPT_CLS: type[Optimizer] = OPTIMIZE_METHODS[method]
    result_lst: list[Atoms] = []
    converged = False

    # NOTE: `atoms` can also be an `ase.mep.neb.BaseNEB` (see `call_neb`).
    # It is optimized like an `Atoms`, but it only provides the
    # `get_positions()` method instead of the `positions` attribute, and each
    # image already owns its own calculator.
    if not isinstance(atoms, BaseNEB):
        atoms.calc = calc
        atoms.calc.reset()
    optimizer: Optimizer = OPT_CLS(
        atoms,
        trajectory=trajectory,
        append_trajectory=append_trajectory,
        logfile=logfile,
    )
    if record_trajectory:
        optimizer.attach(
            _trajectory_record,
            container=result_lst,
            object=optimizer,
            interval=1,
        )
    try:
        for converged in optimizer.irun(fmax=fmax, steps=max_steps):
            positions: np.ndarray = atoms.get_positions()  # type: ignore
            if np.any(np.isinf(positions)) or np.any(np.isnan(positions)):
                raise RuntimeError(_ERR_MSG)
            if converged:
                break
    except RuntimeError as e:
        converged = False
        raise e
    if not record_trajectory or len(result_lst) == 0:
        _trajectory_record(container=result_lst, object=optimizer)
    return result_lst, bool(converged)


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
        setattr(calc, "calculate", _wrapped)
        wrapped = True
    except Exception:
        wrapped = False
    try:
        yield counter
    finally:
        if wrapped:
            if had_instance_attr:
                setattr(calc, "calculate", orig)
            else:
                try:
                    delattr(calc, "calculate")
                except Exception:
                    setattr(calc, "calculate", orig)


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


def call_dimer_displace(
    atoms: Atoms,
    calc: Calculator | None = None,
    *,
    parse_mask_from_atoms: bool = True,
    mask: list[bool] | np.ndarray | None = None,
    gauss_std: float = 0.1,
    random_seed: int | None = None,
    **kwargs,
) -> np.ndarray:
    """Return a masked Gaussian displacement without running wasted dimer steps.

    .. deprecated::
        Use :func:`rxnetgen.network._attempt.generate_initial_displacement`
        instead.  The previous implementation ran two dimer steps and returned
        ``lst[1] - lst[0]``, which was already just the initial Gaussian kick.
    """
    warnings.warn(
        "call_dimer_displace is deprecated and no longer runs 2 dimer steps; "
        "use generate_initial_displacement instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    resolved = np.asarray(
        _resolve_dimer_mask(
            atoms,
            parse_mask_from_atoms=parse_mask_from_atoms,
            mask=mask,
        ),
        dtype=bool,
    )
    rng = np.random.default_rng(random_seed)
    disp = np.zeros((len(atoms), 3), dtype=float)
    n_free = int(np.count_nonzero(resolved))
    if n_free > 0:
        disp[resolved] = rng.normal(
            loc=0.0,
            scale=float(gauss_std),
            size=(n_free, 3),
        )
    return disp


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
    """Run a dimer search with optional batch-frozen Known-SP IP-SPS pruning.

    When ``thetacutoff > 0`` and ``known_sps`` is provided, every
    ``ip_sps_interval`` dimer steps (after at least ``ip_sps_min_neg_steps``
    consecutive negative-curvature steps and ``||dR|| >= ip_sps_min_disp``),
    the signed angle between the evolving free-atom displacement
    ``R(t) - R(0)`` and known saddle-point vectors is checked following
    Hayakawa et al. (Comput. Mater. Sci. 194, 2021, 110390, Sec. 3.1).
    """
    mask_list = _resolve_dimer_mask(
        atoms,
        parse_mask_from_atoms=parse_mask_from_atoms,
        mask=mask,
    )
    mask_arr = np.asarray(mask_list, dtype=bool)
    if calc is not None:
        atoms.calc = calc
    assert atoms.calc is not None, "Please set calculator."

    param: dict[str, Any] = kwargs.copy()
    param.update({"logfile": logfile, "mask": mask_list})
    if displacement is not None:
        param["initial_eigenmode_method"] = "displacement"
        param["displacement_method"] = "vector"
        displacement = np.asarray(displacement, dtype=float, copy=True)

    init_pos = atoms.get_positions().copy()

    # Record initial frame (skip redundant initial energy call when not
    # recording a trajectory, since displace() moves atoms immediately).
    with _count_calculator_calls(atoms.calc) as force_calls:
        atoms.calc.reset()
        if record_trajectory or trajectory is not None:
            atoms.get_potential_energy()
            target = atoms.copy()
            target.calc = SPC(target, **atoms.calc.results)
            target.info["dimer_curvature"] = np.inf
            data: list[Atoms] = [target]
            if trajectory is not None:
                mode = "a" if append_trajectory else "w"
                traj = TrajectoryWriter(trajectory, mode)
                traj.write(atoms=data[-1])
            else:
                traj = None
        else:
            target = atoms.copy()
            target.info["dimer_curvature"] = np.inf
            data = [target]
            traj = None

        converged = False
        n_steps = 0
        neg_curv_streak = 0
        early_matched_hash: str | None = None
        early_angle_deg: float | None = None
        audit_candidate_hash: str | None = None
        final_eigenmode: np.ndarray | None = None
        final_curvature: float = float("inf")
        final_atoms: Atoms = target

        cos_thresh = (
            float(np.cos(np.deg2rad(thetacutoff)))
            if thetacutoff > 0 and known_sps is not None
            else 2.0
        )

        try:
            with DimerControl(**(param | kwargs)) as d_control:
                d_atoms = MinModeAtoms(
                    atoms,
                    d_control,
                    random_seed=random_seed,
                )
                # DimerControl opens /dev/null when logfile=None, so
                # MinModeAtoms.mlogfile would otherwise format & flush full
                # eigenmode tables on every rotation step.
                if logfile is None:
                    d_atoms.mlogfile = None
                d_atoms.displace(displacement_vector=displacement)
                with MinModeTranslate(
                    d_atoms, logfile=param["logfile"]
                ) as dim_rlx:
                    for step_idx, converged in enumerate(
                        dim_rlx.irun(fmax=fmax, steps=max_steps)
                    ):
                        if step_idx == 0:
                            if record_trajectory or traj is not None:
                                _trajectory_record(
                                    container=data, object=dim_rlx
                                )
                                final_atoms = data[-1]
                                if traj is not None:
                                    traj.write(atoms=data[-1])
                            if not converged:
                                continue
                            n_steps = 1
                        else:
                            n_steps = step_idx
                        cur_atoms = d_atoms.get_atoms()
                        cur_pos = cur_atoms.get_positions()
                        if np.any(np.isinf(cur_pos)) or np.any(
                            np.isnan(cur_pos)
                        ):
                            raise RuntimeError(_ERR_MSG)
                        curv = float(d_atoms.get_curvature())
                        final_curvature = curv
                        if curv < 0.0:
                            neg_curv_streak += 1
                        else:
                            neg_curv_streak = 0

                        if converged:
                            _trajectory_record(container=data, object=dim_rlx)
                            final_atoms = data[-1]
                            if traj is not None:
                                traj.write(atoms=data[-1])
                            break

                        if record_trajectory or traj is not None:
                            _trajectory_record(container=data, object=dim_rlx)
                            final_atoms = data[-1]
                            if traj is not None:
                                traj.write(atoms=data[-1])

                        # Batch-frozen Known-SP in-flight IP-SPS angle check
                        if (
                            thetacutoff > 0
                            and known_sps is not None
                            and ip_sps_interval > 0
                            and (n_steps % ip_sps_interval == 0)
                            and neg_curv_streak >= ip_sps_min_neg_steps
                        ):
                            dR_free = (cur_pos - init_pos)[mask_arr].reshape(-1)
                            norm_dR = float(np.linalg.norm(dR_free))
                            if norm_dR >= ip_sps_min_disp:
                                sp_hashes, sp_dR_unit, sp_modes_unit = known_sps
                                if (
                                    sp_dR_unit.ndim == 2
                                    and sp_dR_unit.shape[0] > 0
                                    and sp_dR_unit.shape[1] == dR_free.size
                                ):
                                    cos_vals = sp_dR_unit @ (dR_free / norm_dR)
                                    best_idx = int(np.argmax(cos_vals))
                                    best_cos = float(
                                        np.clip(cos_vals[best_idx], -1.0, 1.0)
                                    )
                                    if best_cos >= cos_thresh:
                                        mode_ok = True
                                        if (
                                            sp_modes_unit is not None
                                            and sp_modes_unit.shape
                                            == sp_dR_unit.shape
                                        ):
                                            ref_m = sp_modes_unit[best_idx]
                                            if (
                                                float(np.linalg.norm(ref_m))
                                                > 0.5
                                            ):
                                                cur_m = d_atoms.get_eigenmode()
                                                if cur_m is not None:
                                                    cm = np.asarray(
                                                        cur_m, dtype=float
                                                    )[mask_arr].reshape(-1)
                                                    cm_n = float(
                                                        np.linalg.norm(cm)
                                                    )
                                                    mode_ok = (
                                                        cm_n > 1e-12
                                                        and abs(
                                                            float(
                                                                np.dot(
                                                                    ref_m,
                                                                    cm / cm_n,
                                                                )
                                                            )
                                                        )
                                                        >= ip_sps_mode_cos_min
                                                    )
                                        if mode_ok:
                                            angle_deg = float(
                                                np.rad2deg(np.arccos(best_cos))
                                            )
                                            if audit_no_ip_sps:
                                                if audit_candidate_hash is None:
                                                    audit_candidate_hash = (
                                                        sp_hashes[best_idx]
                                                    )
                                                    early_angle_deg = angle_deg
                                            else:
                                                early_matched_hash = sp_hashes[
                                                    best_idx
                                                ]
                                                early_angle_deg = angle_deg
                                                break

                    if not converged and not record_trajectory:
                        _trajectory_record(container=data, object=dim_rlx)
                        final_atoms = data[-1]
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
    # optimized final state, and the interior images are interpolated.
    result: list[Atoms] = [first.copy() for _ in range(nimages - 1)]
    result.append(last)
    if intermediate_atoms is None:
        interpolate_images(result)
        if method4interpolate == "idpp":
            idpp_interpolate(result, traj=None, log=None)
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
        # piecewise linear interpolation through the intermediate state
        pos_init, pos_final = first.positions, last.positions
        pos_middle = np.asarray(intermediate_atoms.positions, dtype=float)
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
    use_pool = calculators is not None and len(calculators) == len(images)
    for idx_img, at in enumerate(images):
        at.calc = (
            calculators[idx_img]
            if use_pool and calculators is not None
            else _clone_calculator(calc, calc_factory=calc_factory)
        )
        at.calc.reset()
        at.get_potential_energy()
    neb = DyNEB(
        images,
        method=method4spring,
        dynamic_relaxation=dynamic_relaxation,
        climb=climb,
        k=k4spring,
        # Note: the `fmax` of `DyNEB` must be identical to the one of the
        # optimizer, otherwise the dynamic relaxation skips the wrong images.
        fmax=fmax,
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
        target.calc = SPC(target, **atoms0.calc.results)
        target.info["dimer_curvature"] = d_atoms.get_curvature()
        container.append(target)
    elif isinstance(object, Dynamics):
        if isinstance(object.atoms, (NEB, DyNEB, BaseNEB)):
            for atoms in object.atoms.images:
                target = atoms.copy()
                assert isinstance(atoms.calc, Calculator)
                target.calc = SPC(target, **atoms.calc.results)
                container.append(target)
        else:
            target = object.atoms.copy()
            assert isinstance(object.atoms.calc, Calculator)
            target.calc = SPC(target, **object.atoms.calc.results)
            container.append(target)
    else:
        raise ValueError(f"Unknown type {type(object)}.")
