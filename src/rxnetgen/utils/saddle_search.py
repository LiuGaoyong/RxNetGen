"""Native minimum-mode saddle-point search backends (Lanczos & GPR-Dimer).

Provides a unified entry point :func:`call_saddle_search` returning
:class:`rxnetgen.utils.asetools.DimerRunResult` for:

* ``"ase_dimer"``: existing ASE ``MinModeAtoms`` / ``MinModeTranslate``.
* ``"lanczos"``: matrix-free Lanczos minimum-eigenmode solver coupled with
  L-BFGS or FIRE translation and optional IP-SPS early pruning.
* ``"gpr_dimer"``: derivative-observation Gaussian Process surrogate guiding
  inner Lanczos steps under trust-radius and force-uncertainty guardrails,
  falling back seamlessly to exact Lanczos when needed.
"""

from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator
from ase.calculators.singlepoint import SinglePointCalculator as SPC
from scipy.linalg import cho_factor, cho_solve, eigh_tridiagonal

from rxnetgen.config import SaddleConfig
from rxnetgen.utils import asetools
from rxnetgen.utils.asetools import (
    DimerRunResult,
    _count_calculator_calls,
    _resolve_dimer_mask,
)

__all__ = [
    "DerivativeGP",
    "call_gpr_dimer_saddle",
    "call_lanczos_saddle",
    "call_saddle_search",
    "lanczos_min_mode",
]


def _check_ip_sps_match(
    cur_pos: np.ndarray,
    init_pos: np.ndarray,
    mask_arr: np.ndarray,
    cur_eigenmode: np.ndarray | None,
    known_sps: tuple[list[str], np.ndarray, np.ndarray | None],
    *,
    cos_thresh: float,
    ip_sps_min_disp: float,
    ip_sps_mode_cos_min: float,
) -> tuple[str | None, float | None]:
    """Return ``(matched_hash, angle_deg)`` if path matches a known SP."""
    dR_free = (cur_pos - init_pos)[mask_arr].reshape(-1)
    norm_dR = float(np.linalg.norm(dR_free))
    if norm_dR < float(ip_sps_min_disp):
        return None, None
    sp_hashes, sp_dR_unit, sp_modes_unit = known_sps
    if (
        sp_dR_unit.ndim != 2
        or sp_dR_unit.shape[0] == 0
        or sp_dR_unit.shape[1] != dR_free.size
    ):
        return None, None
    cos_vals = sp_dR_unit @ (dR_free / norm_dR)
    cand_idxs = np.flatnonzero(cos_vals >= cos_thresh)
    if cand_idxs.size == 0:
        return None, None
    cand_idxs = cand_idxs[np.argsort(cos_vals[cand_idxs])[::-1]]

    cm_unit: np.ndarray | None = None
    has_modes = (
        sp_modes_unit is not None
        and sp_modes_unit.shape == sp_dR_unit.shape
        and cur_eigenmode is not None
    )
    if has_modes and cur_eigenmode is not None:
        cm = np.asarray(cur_eigenmode, dtype=float)[mask_arr].reshape(-1)
        cm_n = float(np.linalg.norm(cm))
        if cm_n > 1e-12:
            cm_unit = cm / cm_n

    for idx_i in cand_idxs.tolist():
        best_cos = float(np.clip(cos_vals[idx_i], -1.0, 1.0))
        if has_modes and sp_modes_unit is not None:
            ref_m = sp_modes_unit[idx_i]
            if float(np.linalg.norm(ref_m)) > 0.5 and (
                cm_unit is None
                or abs(float(np.dot(ref_m, cm_unit))) < ip_sps_mode_cos_min
            ):
                continue
        angle_deg = float(np.rad2deg(np.arccos(best_cos)))
        return str(sp_hashes[idx_i]), angle_deg
    return None, None


def _resolve_saddle_masks(
    atoms: Atoms,
    *,
    parse_mask_from_atoms: bool = True,
    mask: list[bool] | np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, list[Any]]:
    """Return ``(disp_mask, opt_mask, snapshot_constraints)``.

    Matches ASE ``DimerControl`` + ``MinModeAtoms`` semantics:
    * ``disp_mask`` restricts initial random displacement and IP-SPS vectors.
    * ``opt_mask`` defines all degrees of freedom relaxed during saddle
      search: all non-``FixAtoms`` atoms when ``parse_mask_from_atoms`` is
      True and ``atoms`` carries ``FixAtoms`` constraints, otherwise
      ``disp_mask``.
    * ``snapshot_constraints`` restores constraints on returned snapshots.
    """
    from ase.constraints import FixAtoms

    disp_mask = np.asarray(
        _resolve_dimer_mask(
            atoms,
            parse_mask_from_atoms=parse_mask_from_atoms,
            mask=mask,
        ),
        dtype=bool,
    )
    orig_constraints = [c.copy() for c in atoms.constraints]
    fixed_indices: list[int] = []
    for constr in atoms.constraints:
        if isinstance(constr, FixAtoms):
            fixed_indices.extend(int(i) for i in constr.get_indices())
    if parse_mask_from_atoms and fixed_indices:
        fixed_set = set(fixed_indices)
        opt_mask = np.asarray(
            [i not in fixed_set for i in range(len(atoms))], dtype=bool
        )
    else:
        opt_mask = disp_mask.copy()

    if orig_constraints:
        snap_constraints = orig_constraints
    elif not bool(np.all(opt_mask)):
        snap_constraints = [
            FixAtoms(indices=np.flatnonzero(~opt_mask).tolist())
        ]
    else:
        snap_constraints = []
    return disp_mask, opt_mask, snap_constraints


def _snapshot_atoms(
    atoms: Atoms,
    energy: float,
    forces: np.ndarray,
    curvature: float,
    *,
    constraints: list[Any] | None = None,
) -> Atoms:
    """Attach a ``SinglePointCalculator`` and curvature metadata to a copy."""
    snap = atoms.copy()
    if constraints:
        snap.set_constraint([c.copy() for c in constraints])
    snap.calc = SPC(
        snap, energy=float(energy), forces=np.array(forces, copy=True)
    )
    snap.info["dimer_curvature"] = float(curvature)
    return snap


def _eval_energy_forces(
    atoms: Atoms,
    calc: Calculator,
) -> tuple[float, np.ndarray]:
    """Evaluate potential energy and raw (unconstrained) forces."""
    atoms.calc = calc
    energy = float(atoms.get_potential_energy())
    forces = np.asarray(atoms.get_forces(apply_constraint=False), dtype=float)
    return energy, forces


def _free_fmax(forces: np.ndarray, mask_arr: np.ndarray) -> float:
    """Return max force norm over free atoms in ``mask_arr``."""
    free_f = np.asarray(forces, dtype=float)[mask_arr]
    if free_f.size == 0:
        return 0.0
    return float(np.max(np.linalg.norm(free_f, axis=1)))


def _project_lanczos_translations(
    vec: np.ndarray,
    *,
    n_free: int,
    natoms: int,
) -> np.ndarray:
    """Remove net Cartesian translation when all atoms in ``atoms`` are free."""
    if n_free != natoms or natoms <= 1:
        return vec
    v3 = vec.reshape(-1, 3)
    return (v3 - v3.mean(axis=0, keepdims=True)).reshape(-1)


def _init_lanczos_unit_vector(
    init_vec: np.ndarray | None,
    free_idx: np.ndarray,
    natoms: int,
) -> np.ndarray:
    """Construct normalized starting Krylov vector on ``free_idx``."""
    d = 3 * len(free_idx)
    n_free = len(free_idx)
    rng_init = np.random.default_rng(0)
    if init_vec is None:
        q = rng_init.standard_normal(d)
    else:
        arr = np.asarray(init_vec, dtype=float)
        q = (
            arr[free_idx].reshape(-1).copy()
            if arr.shape == (natoms, 3)
            else arr.reshape(-1).copy()
        )
        if q.size != d or float(np.linalg.norm(q)) <= 1e-12:
            q = rng_init.standard_normal(d)
    q = _project_lanczos_translations(q, n_free=n_free, natoms=natoms)
    q_norm = float(np.linalg.norm(q))
    if q_norm <= 1e-12:
        q = _project_lanczos_translations(
            rng_init.standard_normal(d), n_free=n_free, natoms=natoms
        )
        q_norm = float(np.linalg.norm(q))
    return q / max(q_norm, 1e-12)


def lanczos_min_mode(
    atoms: Atoms,
    calc: Calculator,
    mask_arr: np.ndarray,
    init_vec: np.ndarray | None = None,
    *,
    f0: np.ndarray | None = None,
    fd_step: float = 1e-2,
    max_iter: int = 15,
    tol: float = 1e-2,
    central_fd: bool = False,
) -> tuple[float, np.ndarray, int]:
    """Estimate lowest Hessian eigenpair via Lanczos."""
    mask = np.asarray(mask_arr, dtype=bool)
    free_idx = np.flatnonzero(mask)
    natoms = len(atoms)
    n_free = len(free_idx)
    d = 3 * n_free
    if d == 0:
        return 0.0, np.zeros((natoms, 3), dtype=float), 0

    work = atoms.copy()
    work.constraints = []
    work.calc = calc
    pos0 = work.get_positions().copy()
    x0 = pos0[free_idx].reshape(-1).copy()

    n_calls = 0
    if f0 is None:
        f0_full = np.asarray(calc.get_forces(work), dtype=float)
        n_calls += 1
    else:
        f0_full = np.asarray(f0, dtype=float)
    f0_free = f0_full[free_idx].reshape(-1)

    q = _init_lanczos_unit_vector(init_vec, free_idx, natoms)
    step = float(fd_step)
    k_max = max(1, min(int(max_iter), d))
    basis: list[np.ndarray] = [q]
    alphas: list[float] = []
    betas: list[float] = []
    curv = 0.0
    v_min = q.copy()

    for k in range(k_max):
        qk = basis[k]
        work.positions[free_idx] = (x0 + step * qk).reshape(-1, 3)
        f_plus = np.asarray(calc.get_forces(work), dtype=float)[
            free_idx
        ].reshape(-1)
        n_calls += 1
        if central_fd:
            work.positions[free_idx] = (x0 - step * qk).reshape(-1, 3)
            f_minus = np.asarray(calc.get_forces(work), dtype=float)[
                free_idx
            ].reshape(-1)
            n_calls += 1
            w = -(f_plus - f_minus) / (2.0 * step)
        else:
            w = -(f_plus - f0_free) / step

        alpha_k = float(np.dot(qk, w))
        alphas.append(alpha_k)
        r = w - alpha_k * qk
        if k > 0:
            r = r - betas[k - 1] * basis[k - 1]
        r = _project_lanczos_translations(r, n_free=n_free, natoms=natoms)
        for _ in range(2):
            for qj in basis:
                r = r - float(np.dot(qj, r)) * qj
            r = _project_lanczos_translations(r, n_free=n_free, natoms=natoms)
        beta_k = float(np.linalg.norm(r))

        if k == 0:
            curv, v_min, resid = alpha_k, qk.copy(), beta_k
        else:
            evals, evecs = eigh_tridiagonal(
                np.asarray(alphas, dtype=float),
                np.asarray(betas, dtype=float),
            )
            curv = float(evals[0])
            coeffs = evecs[:, 0]
            v_min = sum(
                (float(c) * basis[j] for j, c in enumerate(coeffs)),
                start=np.zeros(d, dtype=float),
            )
            v_norm = float(np.linalg.norm(v_min))
            if v_norm > 1e-12:
                v_min /= v_norm
            resid = abs(beta_k * float(coeffs[-1]))

        if beta_k <= 1e-12 or (
            k >= 1 and resid <= float(tol) * max(1.0, abs(curv))
        ):
            break
        if k + 1 < k_max:
            betas.append(beta_k)
            basis.append(r / beta_k)

    work.positions[:] = pos0
    mode_full = np.zeros((natoms, 3), dtype=float)
    mode_full[free_idx] = v_min.reshape(-1, 3)
    return float(curv), mode_full, n_calls


class _LBFGSTranslator:
    """Lightweight L-BFGS step generator on the free-atom subspace."""

    def __init__(
        self,
        *,
        memory: int = 10,
        max_step: float = 0.2,
        initial_curvature: float = 70.0,
    ) -> None:
        self._memory = max(1, int(memory))
        self._max_step = float(max_step)
        self._base_h0 = 1.0 / max(1e-3, float(initial_curvature))
        self._h0 = self._base_h0
        self._s: deque[np.ndarray] = deque(maxlen=self._memory)
        self._y: deque[np.ndarray] = deque(maxlen=self._memory)
        self._rho: deque[float] = deque(maxlen=self._memory)
        self._prev_x: np.ndarray | None = None
        self._prev_g: np.ndarray | None = None

    def reset(self) -> None:
        self._s.clear()
        self._y.clear()
        self._rho.clear()
        self._prev_x = None
        self._prev_g = None

    def step(self, x: np.ndarray, f_eff: np.ndarray) -> np.ndarray:
        """Return displacement ``dx`` along ``f_eff`` (``g = -f_eff``)."""
        g = -np.asarray(f_eff, dtype=float)
        if self._prev_x is not None and self._prev_g is not None:
            sk = x - self._prev_x
            yk = g - self._prev_g
            sy = float(np.dot(sk, yk))
            yy = float(np.dot(yk, yk))
            if sy > 1e-12 and yy > 1e-16:
                self._s.append(sk)
                self._y.append(yk)
                self._rho.append(1.0 / sy)
                self._h0 = self._base_h0
            elif sy <= 0.0:
                self._s.clear()
                self._y.clear()
                self._rho.clear()
                # Bound adaptive secant scaling tightly around base_h0 so mode
                # sign flips near a saddle crest never overshoot into a basin.
                if yy > 1e-6:
                    ss = float(np.dot(sk, sk))
                    self._h0 = float(
                        np.clip(
                            np.sqrt(ss / yy),
                            self._base_h0,
                            min(0.05, 2.5 * self._base_h0),
                        )
                    )
                else:
                    self._h0 = self._base_h0

        q = g.copy()
        a_list: list[float] = []
        for sk, yk, rhok in zip(
            reversed(self._s),
            reversed(self._y),
            reversed(self._rho),
            strict=True,
        ):
            ak = rhok * float(np.dot(sk, q))
            a_list.append(ak)
            q = q - ak * yk

        if self._s:
            sk_last = self._s[-1]
            yk_last = self._y[-1]
            gamma = float(np.dot(sk_last, yk_last)) / max(
                1e-16, float(np.dot(yk_last, yk_last))
            )
            gamma = float(np.clip(gamma, 1e-4, 10.0))
        else:
            gamma = self._h0

        r = gamma * q
        for sk, yk, rhok, ak in zip(
            self._s, self._y, self._rho, reversed(a_list), strict=True
        ):
            bk = rhok * float(np.dot(yk, r))
            r = r + sk * (ak - bk)

        dx = -r
        # Ensure descent along effective force; reset if anti-aligned.
        if float(np.dot(dx, f_eff)) <= 0.0:
            self.reset()
            dx = self._h0 * f_eff

        # Clamp per-atom displacement to max_step.
        dx_3d = dx.reshape(-1, 3)
        max_atom = float(np.max(np.linalg.norm(dx_3d, axis=1)))
        if max_atom > self._max_step and max_atom > 1e-12:
            dx = dx * (self._max_step / max_atom)

        self._prev_x = x.copy()
        self._prev_g = g.copy()
        return dx


class _FIRETranslator:
    """FIRE translator operating on effective saddle forces."""

    def __init__(
        self,
        *,
        dt: float = 0.1,
        dt_max: float = 1.0,
        max_step: float = 0.2,
    ) -> None:
        self._dt = float(dt)
        self._dt_init = float(dt)
        self._dt_max = float(dt_max)
        self._max_step = float(max_step)
        self._alpha = 0.1
        self._n_pos = 0
        self._v: np.ndarray | None = None

    def reset(self) -> None:
        self._dt = self._dt_init
        self._alpha = 0.1
        self._n_pos = 0
        self._v = None

    def step(self, x: np.ndarray, f_eff: np.ndarray) -> np.ndarray:
        f = np.asarray(f_eff, dtype=float)
        if self._v is None or self._v.shape != f.shape:
            self._v = np.zeros_like(f)
        p = float(np.dot(self._v, f))
        if p > 0.0:
            v_norm = float(np.linalg.norm(self._v))
            f_norm = float(np.linalg.norm(f))
            if f_norm > 1e-12:
                self._v = (1.0 - self._alpha) * self._v + (
                    self._alpha * (v_norm / f_norm) * f
                )
            self._n_pos += 1
            if self._n_pos > 5:
                self._dt = min(self._dt * 1.1, self._dt_max)
                self._alpha *= 0.99
        else:
            self._v = np.zeros_like(f)
            self._dt *= 0.5
            self._alpha = 0.1
            self._n_pos = 0

        self._v = self._v + self._dt * f
        dx = self._dt * self._v
        dx_3d = dx.reshape(-1, 3)
        max_atom = float(np.max(np.linalg.norm(dx_3d, axis=1)))
        if max_atom > self._max_step and max_atom > 1e-12:
            dx = dx * (self._max_step / max_atom)
        return dx


def _effective_saddle_force(
    f_free: np.ndarray,
    v_free: np.ndarray,
    curvature: float,
    x_disp: np.ndarray,
    *,
    convex_step_scale: float = 0.2,
) -> np.ndarray:
    """Compute min-mode effective force (inverted parallel mode)."""
    f_par_scalar = float(np.dot(f_free, v_free))
    f_par = f_par_scalar * v_free
    if curvature < 0.0:
        return f_free - 2.0 * f_par
    # Convex basin: climb purely uphill along the softest eigenmode.
    if abs(f_par_scalar) > 1e-6:
        return -f_par
    # Near a flat symmetric point, push gently away from the initial minimum.
    sign = 1.0 if float(np.dot(x_disp, v_free)) >= 0.0 else -1.0
    return sign * float(convex_step_scale) * v_free


def _prepare_initial_displacement(
    atoms: Atoms,
    mask_arr: np.ndarray,
    displacement: np.ndarray | None,
    random_seed: int | None,
    gauss_std: float = 0.1,
) -> np.ndarray:
    """Resolve initial masked displacement matrix of shape ``(natoms, 3)``."""
    natoms = len(atoms)
    if displacement is not None:
        disp = np.asarray(displacement, dtype=float).copy()
        disp[~mask_arr] = 0.0
        return disp
    rng = np.random.default_rng(random_seed)
    disp = np.zeros((natoms, 3), dtype=float)
    n_free = int(np.count_nonzero(mask_arr))
    if n_free > 0:
        disp[mask_arr] = rng.normal(
            loc=0.0, scale=float(gauss_std), size=(n_free, 3)
        )
    return disp


def _prepare_lanczos_initial_state(
    work: Atoms,
    calc: Calculator,
    disp_mask: np.ndarray,
    free_idx: np.ndarray,
    snap_constraints: list[Any],
    *,
    displacement: np.ndarray | None,
    init_mode: np.ndarray | None,
    apply_displacement: bool,
    random_seed: int | None,
    record_trajectory: bool,
) -> tuple[list[Atoms], np.ndarray | None]:
    """Initialize starting snapshot and displaced coordinates for Lanczos."""
    calc.reset()
    if record_trajectory:
        e0, f0 = _eval_energy_forces(work, calc)
        data = [
            _snapshot_atoms(work, e0, f0, np.inf, constraints=snap_constraints)
        ]
    else:
        target = work.copy()
        if snap_constraints:
            target.set_constraint([c.copy() for c in snap_constraints])
        target.info["dimer_curvature"] = np.inf
        data = [target]

    if apply_displacement:
        disp = _prepare_initial_displacement(
            work, disp_mask, displacement, random_seed
        )
        work.positions[free_idx] += disp[free_idx]
        cur_mode: np.ndarray | None = (
            init_mode.copy() if init_mode is not None else disp.copy()
        )
    else:
        cur_mode = (
            init_mode.copy()
            if init_mode is not None
            else (displacement.copy() if displacement is not None else None)
        )
    return data, cur_mode


def call_lanczos_saddle(
    atoms: Atoms,
    calc: Calculator,
    *,
    displacement: np.ndarray | None = None,
    parse_mask_from_atoms: bool = True,
    mask: list[bool] | np.ndarray | None = None,
    max_steps: int = 300,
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
    lanczos_max_iter: int = 15,
    lanczos_tol: float = 1e-2,
    lanczos_fd_step: float = 1e-2,
    lanczos_translator: str = "lbfgs",
    lanczos_max_step: float = 0.2,
    init_mode: np.ndarray | None = None,
    apply_displacement: bool = True,
    ref_init_pos: np.ndarray | None = None,
    **kwargs,
) -> DimerRunResult:
    """Run a native matrix-free Lanczos minimum-mode saddle search."""
    disp_mask, mask_arr, snap_constraints = _resolve_saddle_masks(
        atoms,
        parse_mask_from_atoms=parse_mask_from_atoms,
        mask=mask,
    )
    free_idx = np.flatnonzero(mask_arr)
    if free_idx.size == 0 or np.count_nonzero(disp_mask) == 0:
        raise ValueError("No free atoms available in saddle search mask.")
    work = atoms.copy()
    work.constraints = []
    work.calc = calc

    init_pos = (
        np.asarray(ref_init_pos, dtype=float).copy()
        if ref_init_pos is not None
        else work.get_positions().copy()
    )
    cos_thresh = (
        float(np.cos(np.deg2rad(thetacutoff)))
        if thetacutoff > 0 and known_sps is not None
        else 2.0
    )
    translator: _LBFGSTranslator | _FIRETranslator = (
        _FIRETranslator(max_step=lanczos_max_step)
        if str(lanczos_translator).lower() == "fire"
        else _LBFGSTranslator(max_step=lanczos_max_step)
    )

    with _count_calculator_calls(calc) as force_calls:
        data, cur_mode = _prepare_lanczos_initial_state(
            work,
            calc,
            disp_mask,
            free_idx,
            snap_constraints,
            displacement=displacement,
            init_mode=init_mode,
            apply_displacement=apply_displacement,
            random_seed=random_seed,
            record_trajectory=record_trajectory,
        )
        converged = False
        n_steps = 0
        neg_curv_streak = 0
        was_neg = False
        early_matched_hash: str | None = None
        early_angle_deg: float | None = None
        audit_candidate_hash: str | None = None
        final_curvature = float("inf")
        final_eigenmode: np.ndarray | None = cur_mode
        final_atoms = data[0]

        for step_idx in range(1, max(1, int(max_steps)) + 1):
            n_steps = step_idx
            cur_pos = work.get_positions()
            if np.any(np.isinf(cur_pos)) or np.any(np.isnan(cur_pos)):
                raise RuntimeError(asetools._ERR_MSG)

            energy, forces = _eval_energy_forces(work, calc)
            curv, mode_full, _ = lanczos_min_mode(
                work,
                calc,
                mask_arr,
                cur_mode,
                f0=forces,
                fd_step=lanczos_fd_step,
                max_iter=lanczos_max_iter,
                tol=lanczos_tol,
            )
            if cur_mode is not None and (
                float(
                    np.dot(
                        np.asarray(cur_mode, dtype=float)[free_idx].reshape(-1),
                        mode_full[free_idx].reshape(-1),
                    )
                )
                < 0.0
            ):
                mode_full = -mode_full
            cur_mode = mode_full
            final_eigenmode = mode_full.copy()
            final_curvature = float(curv)

            is_neg = curv < 0.0
            neg_curv_streak = neg_curv_streak + 1 if is_neg else 0
            if is_neg != was_neg:
                translator.reset()
                was_neg = is_neg

            if _free_fmax(forces, mask_arr) <= float(fmax) and is_neg:
                converged = True
                final_atoms = _snapshot_atoms(
                    work, energy, forces, curv, constraints=snap_constraints
                )
                data.append(final_atoms)
                break
            if record_trajectory:
                final_atoms = _snapshot_atoms(
                    work, energy, forces, curv, constraints=snap_constraints
                )
                data.append(final_atoms)

            if (
                thetacutoff > 0
                and known_sps is not None
                and ip_sps_interval > 0
                and (n_steps % ip_sps_interval == 0)
                and neg_curv_streak >= ip_sps_min_neg_steps
            ):
                m_hash, m_ang = _check_ip_sps_match(
                    cur_pos,
                    init_pos,
                    disp_mask,
                    cur_mode,
                    known_sps,
                    cos_thresh=cos_thresh,
                    ip_sps_min_disp=ip_sps_min_disp,
                    ip_sps_mode_cos_min=ip_sps_mode_cos_min,
                )
                if m_hash is not None:
                    if audit_no_ip_sps:
                        if audit_candidate_hash is None:
                            audit_candidate_hash = m_hash
                            early_angle_deg = m_ang
                    else:
                        early_matched_hash = m_hash
                        early_angle_deg = m_ang
                        break

            x_free = cur_pos[free_idx].reshape(-1)
            f_eff = _effective_saddle_force(
                forces[free_idx].reshape(-1),
                mode_full[free_idx].reshape(-1),
                curv,
                (cur_pos - init_pos)[free_idx].reshape(-1),
            )
            work.positions[free_idx] = (
                x_free + translator.step(x_free, f_eff)
            ).reshape(-1, 3)

        if not converged and not record_trajectory:
            energy, forces = _eval_energy_forces(work, calc)
            final_atoms = _snapshot_atoms(
                work,
                energy,
                forces,
                final_curvature,
                constraints=snap_constraints,
            )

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


class DerivativeGP:
    """Gradient-enhanced Gaussian Process surrogate for PES energy & forces.

    Uses a squared-exponential (RBF) covariance kernel over ``d = 3 * n_free``
    Cartesian coordinates with joint observations ``[E(x), F(x)]`` where
    ``F(x) = -grad E(x)``.
    """

    def __init__(
        self,
        *,
        length_scale: float = 1.0,
        noise: float = 1e-5,
    ) -> None:
        self.length_scale = max(1e-3, float(length_scale))
        self.noise = max(1e-10, float(noise))
        self._xs: list[np.ndarray] = []
        self._es: list[float] = []
        self._fs: list[np.ndarray] = []
        self._e_mean: float = 0.0
        self._sigma2: float = 1.0
        self._cho: tuple[np.ndarray, bool] | None = None
        self._alpha: np.ndarray | None = None

    @property
    def n_train(self) -> int:
        return len(self._xs)

    def add(self, x: np.ndarray, energy: float, force: np.ndarray) -> None:
        x_arr = np.asarray(x, dtype=float).reshape(-1).copy()
        f_arr = np.asarray(force, dtype=float).reshape(-1).copy()
        # Avoid duplicate points that would make the covariance singular.
        for prev in self._xs:
            if float(np.linalg.norm(x_arr - prev)) < 1e-7:
                return
        self._xs.append(x_arr)
        self._es.append(float(energy))
        self._fs.append(f_arr)
        self._cho = None
        self._alpha = None

    def _kernel_block(self, x1: np.ndarray, x2: np.ndarray) -> np.ndarray:
        """Build the ``(1+d) x (1+d)`` joint ``(E, F)`` covariance block."""
        d = x1.size
        inv_l2 = 1.0 / (self.length_scale**2)
        diff = x1 - x2
        r2 = float(np.dot(diff, diff))
        k0 = self._sigma2 * float(np.exp(-0.5 * r2 * inv_l2))
        block = np.empty((1 + d, 1 + d), dtype=float)
        block[0, 0] = k0
        # Cov(E(x1), F(x2)) = -dk/dx2 = -(x1 - x2)/l^2 * k0
        e_f = -(diff * inv_l2) * k0
        block[0, 1:] = e_f
        # Cov(F(x1), E(x2)) = -dk/dx1 = +(x1 - x2)/l^2 * k0
        block[1:, 0] = -e_f
        # Cov(F(x1), F(x2)) = (I/l^2 - (x1-x2)(x1-x2)^T/l^4) * k0
        block[1:, 1:] = (
            np.eye(d, dtype=float) * inv_l2 - np.outer(diff, diff) * (inv_l2**2)
        ) * k0
        return block

    def fit(self) -> bool:
        """Factorize the joint covariance matrix; return False if singular."""
        n = len(self._xs)
        if n == 0:
            return False
        d = self._xs[0].size
        self._e_mean = float(np.mean(self._es))
        e_centered = np.asarray(self._es, dtype=float) - self._e_mean
        f_scale = float(np.mean([np.mean(f * f) for f in self._fs]))
        e_scale = float(np.mean(e_centered * e_centered)) if n > 1 else 0.0
        est_sigma2 = max(e_scale, f_scale * (self.length_scale**2), 1.0)
        self._sigma2 = float(np.clip(est_sigma2, 1.0, 1e4))

        m = 1 + d
        K = np.empty((n * m, n * m), dtype=float)
        y = np.empty(n * m, dtype=float)
        for i in range(n):
            y[i * m] = e_centered[i]
            y[i * m + 1 : (i + 1) * m] = self._fs[i]
            for j in range(i, n):
                blk = self._kernel_block(self._xs[i], self._xs[j])
                K[i * m : (i + 1) * m, j * m : (j + 1) * m] = blk
                if j != i:
                    K[j * m : (j + 1) * m, i * m : (i + 1) * m] = blk.T

        jitter = self.noise
        for _ in range(6):
            K_reg = K + np.eye(n * m, dtype=float) * jitter
            try:
                cho = cho_factor(K_reg, lower=True, check_finite=False)
                self._cho = cho
                self._alpha = cho_solve(cho, y, check_finite=False)
                return True
            except np.linalg.LinAlgError:
                jitter *= 10.0
        return False

    def predict(
        self,
        x: np.ndarray,
        *,
        with_std: bool = True,
    ) -> tuple[float, np.ndarray, float]:
        """Predict ``(energy, force, max_force_std)`` at ``x``."""
        assert self._cho is not None and self._alpha is not None
        x_arr = np.asarray(x, dtype=float).reshape(-1)
        d = x_arr.size
        n = len(self._xs)
        m = 1 + d
        K_star = np.empty((m, n * m), dtype=float)
        for j in range(n):
            K_star[:, j * m : (j + 1) * m] = self._kernel_block(
                x_arr, self._xs[j]
            )
        mean = K_star @ self._alpha
        energy = float(mean[0]) + self._e_mean
        force = mean[1:].copy()
        if not with_std:
            return energy, force, 0.0
        # Predictive variance of forces: diag(K_FF(x,x) - K_F* K^-1 K_*F)
        K_f = K_star[1:, :]  # (d, n*m)
        L = self._cho[0]
        # Solve L @ V = K_f.T  => V has shape (n*m, d)
        from scipy.linalg import solve_triangular

        V = solve_triangular(L, K_f.T, lower=True, check_finite=False)
        prior_var = self._sigma2 / (self.length_scale**2)
        pred_var = np.maximum(0.0, prior_var - np.sum(V * V, axis=0))
        max_std = float(np.sqrt(np.max(pred_var))) if pred_var.size else 0.0
        return energy, force, max_std


class _GPSurrogateCalculator(Calculator):
    """In-memory ASE calculator backed by a fitted :class:`DerivativeGP`."""

    implemented_properties = ["energy", "forces"]

    def __init__(
        self,
        gp: DerivativeGP,
        mask_arr: np.ndarray,
    ) -> None:
        super().__init__()
        self._gp = gp
        self._free_idx = np.flatnonzero(mask_arr)

    def calculate(
        self,
        atoms: Atoms | None = None,
        properties: list[str] | None = None,
        system_changes: list[str] | None = None,
    ) -> None:
        assert atoms is not None
        x = atoms.get_positions()[self._free_idx].reshape(-1)
        e, f_free, _ = self._gp.predict(x, with_std=False)
        forces = np.zeros((len(atoms), 3), dtype=float)
        forces[self._free_idx] = f_free.reshape(-1, 3)
        self.results = {"energy": e, "forces": forces}


def _seed_gpr_initial_points(
    gp: DerivativeGP,
    work: Atoms,
    calc: Calculator,
    disp_mask: np.ndarray,
    free_idx: np.ndarray,
    snap_constraints: list[Any],
    *,
    displacement: np.ndarray | None,
    init_mode: np.ndarray | None,
    apply_displacement: bool,
    random_seed: int | None,
) -> tuple[list[Atoms], np.ndarray | None, float, np.ndarray]:
    """Evaluate initial GP observations and return ``(data, mode, e, f)``."""
    calc.reset()
    e0, f0 = _eval_energy_forces(work, calc)
    data = [_snapshot_atoms(work, e0, f0, np.inf, constraints=snap_constraints)]
    gp.add(work.positions[free_idx].reshape(-1), e0, f0[free_idx].reshape(-1))

    if apply_displacement:
        disp = _prepare_initial_displacement(
            work, disp_mask, displacement, random_seed
        )
        work.positions[free_idx] += disp[free_idx]
        cur_mode: np.ndarray | None = (
            init_mode.copy() if init_mode is not None else disp.copy()
        )
        e_cur, f_cur = _eval_energy_forces(work, calc)
        gp.add(
            work.positions[free_idx].reshape(-1),
            e_cur,
            f_cur[free_idx].reshape(-1),
        )
        return data, cur_mode, e_cur, f_cur

    cur_mode = (
        init_mode.copy()
        if init_mode is not None
        else (displacement.copy() if displacement is not None else None)
    )
    if cur_mode is not None:
        cn = float(np.linalg.norm(cur_mode[free_idx]))
        if cn > 1e-12:
            probe = work.copy()
            probe.positions[free_idx] += (0.05 / cn) * cur_mode[free_idx]
            ep, fp = _eval_energy_forces(probe, calc)
            gp.add(
                probe.positions[free_idx].reshape(-1),
                ep,
                fp[free_idx].reshape(-1),
            )
    return data, cur_mode, e0, f0


def _run_gpr_inner_surrogate_walk(
    gp: DerivativeGP,
    work: Atoms,
    mask_arr: np.ndarray,
    free_idx: np.ndarray,
    init_pos: np.ndarray,
    cur_mode: np.ndarray | None,
    *,
    prev_curv: float,
    fmax: float,
    lanczos_max_step: float,
    lanczos_fd_step: float,
    lanczos_max_iter: int,
    gpr_inner_steps: int,
    gpr_trust_radius: float,
    gpr_sigma_tol: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, float]:
    """Walk the fitted GP surrogate surface within ``gpr_trust_radius``."""
    d = 3 * len(free_idx)
    gp_calc = _GPSurrogateCalculator(gp, mask_arr)
    inner = work.copy()
    inner.constraints = []
    inner.calc = gp_calc
    x_anchor = inner.positions[free_idx].reshape(-1).copy()
    inner_trans = _LBFGSTranslator(max_step=min(lanczos_max_step, 0.1))
    inner_mode = cur_mode
    gp_curv = prev_curv
    was_neg = False

    for _ in range(max(1, int(gpr_inner_steps))):
        x_in = inner.positions[free_idx].reshape(-1)
        _, f_gp_free, f_std = gp.predict(x_in, with_std=True)
        if f_std > float(gpr_sigma_tol) and (
            float(np.linalg.norm(x_in - x_anchor)) > 1e-3
        ):
            break
        f_gp_full = np.zeros((len(inner), 3), dtype=float)
        f_gp_full[free_idx] = f_gp_free.reshape(-1, 3)
        gp_curv, gp_mode, _ = lanczos_min_mode(
            inner,
            gp_calc,
            mask_arr,
            inner_mode,
            f0=f_gp_full,
            fd_step=min(lanczos_fd_step, 1e-3),
            max_iter=min(lanczos_max_iter, d),
            tol=1e-3,
        )
        if inner_mode is not None and (
            float(
                np.dot(
                    inner_mode[free_idx].reshape(-1),
                    gp_mode[free_idx].reshape(-1),
                )
            )
            < 0.0
        ):
            gp_mode = -gp_mode
        inner_mode = gp_mode
        is_neg = gp_curv < 0.0
        if is_neg != was_neg:
            inner_trans.reset()
            was_neg = is_neg
        if _free_fmax(f_gp_full, mask_arr) <= 0.5 * float(fmax) and is_neg:
            break

        f_eff = _effective_saddle_force(
            f_gp_free,
            gp_mode[free_idx].reshape(-1),
            gp_curv,
            (inner.positions - init_pos)[free_idx].reshape(-1),
        )
        x_next = x_in + inner_trans.step(x_in, f_eff)
        step_from_anchor = x_next - x_anchor
        dist_anchor = float(np.linalg.norm(step_from_anchor))
        if dist_anchor >= float(gpr_trust_radius):
            x_next = x_anchor + step_from_anchor * (
                float(gpr_trust_radius) / dist_anchor
            )
            inner.positions[free_idx] = x_next.reshape(-1, 3)
            break
        inner.positions[free_idx] = x_next.reshape(-1, 3)

    return (
        inner.positions[free_idx].reshape(-1).copy(),
        x_anchor,
        inner_mode,
        gp_curv,
    )


def _polish_gpr_with_lanczos(
    work: Atoms,
    calc: Calculator,
    data: list[Atoms],
    *,
    init_pos: np.ndarray,
    cur_mode: np.ndarray | None,
    rem_steps: int,
    record_trajectory: bool,
    snap_constraints: list[Any],
    lanczos_kw: dict[str, Any],
    early_matched_hash: str | None,
    early_angle_deg: float | None,
    audit_candidate_hash: str | None,
) -> tuple[
    bool,
    Atoms,
    np.ndarray | None,
    float,
    int,
    str | None,
    float | None,
    str | None,
]:
    """Run exact Lanczos polish for remaining steps after GP surrogate walk."""
    polish_atoms = work.copy()
    if snap_constraints:
        polish_atoms.set_constraint([c.copy() for c in snap_constraints])
    polish = call_lanczos_saddle(
        atoms=polish_atoms,
        calc=calc,
        displacement=None,
        max_steps=rem_steps,
        init_mode=cur_mode,
        apply_displacement=False,
        ref_init_pos=init_pos,
        **lanczos_kw,
    )
    if record_trajectory and len(polish.trajectory) > 1:
        data.extend(polish.trajectory[1:])
    if polish.early_matched_hash is not None:
        early_matched_hash = polish.early_matched_hash
        early_angle_deg = polish.early_angle_deg
    if audit_candidate_hash is None and polish.audit_candidate_hash is not None:
        audit_candidate_hash = polish.audit_candidate_hash
        early_angle_deg = polish.early_angle_deg
    return (
        polish.converged,
        polish.final_atoms,
        polish.eigenmode,
        polish.curvature,
        polish.n_steps,
        early_matched_hash,
        early_angle_deg,
        audit_candidate_hash,
    )


def call_gpr_dimer_saddle(
    atoms: Atoms,
    calc: Calculator,
    *,
    displacement: np.ndarray | None = None,
    parse_mask_from_atoms: bool = True,
    mask: list[bool] | np.ndarray | None = None,
    max_steps: int = 300,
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
    lanczos_max_iter: int = 15,
    lanczos_tol: float = 1e-2,
    lanczos_fd_step: float = 1e-2,
    lanczos_translator: str = "lbfgs",
    lanczos_max_step: float = 0.2,
    gpr_inner_steps: int = 60,
    gpr_trust_radius: float = 0.25,
    gpr_sigma_tol: float = 0.05,
    gpr_max_train: int = 60,
    gpr_max_dof: int = 45,
    gpr_length_scale: float = 1.0,
    gpr_noise: float = 1e-5,
    init_mode: np.ndarray | None = None,
    apply_displacement: bool = True,
    **kwargs,
) -> DimerRunResult:
    """Run a GP-accelerated minimum-mode saddle search with exact fallback."""
    disp_mask, mask_arr, snap_constraints = _resolve_saddle_masks(
        atoms,
        parse_mask_from_atoms=parse_mask_from_atoms,
        mask=mask,
    )
    free_idx = np.flatnonzero(mask_arr)
    d = 3 * len(free_idx)
    lanczos_kw: dict[str, Any] = {
        "parse_mask_from_atoms": parse_mask_from_atoms,
        "mask": mask,
        "fmax": fmax,
        "record_trajectory": record_trajectory,
        "known_sps": known_sps,
        "thetacutoff": thetacutoff,
        "ip_sps_interval": ip_sps_interval,
        "ip_sps_min_disp": ip_sps_min_disp,
        "ip_sps_min_neg_steps": ip_sps_min_neg_steps,
        "ip_sps_mode_cos_min": ip_sps_mode_cos_min,
        "audit_no_ip_sps": audit_no_ip_sps,
        "lanczos_max_iter": lanczos_max_iter,
        "lanczos_tol": lanczos_tol,
        "lanczos_fd_step": lanczos_fd_step,
        "lanczos_translator": lanczos_translator,
        "lanczos_max_step": lanczos_max_step,
    }
    if d == 0 or np.count_nonzero(disp_mask) == 0 or d > int(gpr_max_dof):
        return call_lanczos_saddle(
            atoms=atoms,
            calc=calc,
            displacement=displacement,
            max_steps=max_steps,
            random_seed=random_seed,
            init_mode=init_mode,
            apply_displacement=apply_displacement,
            **lanczos_kw,
        )

    work = atoms.copy()
    work.constraints = []
    work.calc = calc
    init_pos = work.get_positions().copy()
    cos_thresh = (
        float(np.cos(np.deg2rad(thetacutoff)))
        if thetacutoff > 0 and known_sps is not None
        else 2.0
    )
    gp = DerivativeGP(length_scale=gpr_length_scale, noise=gpr_noise)
    outer_budget = max(2, min(int(gpr_max_train), int(max_steps)))

    with _count_calculator_calls(calc) as force_calls:
        data, cur_mode, e_cur, f_cur = _seed_gpr_initial_points(
            gp,
            work,
            calc,
            disp_mask,
            free_idx,
            snap_constraints,
            displacement=displacement,
            init_mode=init_mode,
            apply_displacement=apply_displacement,
            random_seed=random_seed,
        )
        converged = False
        n_steps = 0
        neg_curv_streak = 0
        early_matched_hash: str | None = None
        early_angle_deg: float | None = None
        audit_candidate_hash: str | None = None
        final_curvature = float("inf")
        final_eigenmode: np.ndarray | None = cur_mode
        final_atoms = _snapshot_atoms(
            work, e_cur, f_cur, np.inf, constraints=snap_constraints
        )
        last_eval_e, last_eval_f = e_cur, f_cur

        for outer_idx in range(1, outer_budget + 1):
            n_steps = outer_idx
            if not gp.fit():
                break
            x_cand, x_anchor, inner_mode, gp_curv = (
                _run_gpr_inner_surrogate_walk(
                    gp,
                    work,
                    mask_arr,
                    free_idx,
                    init_pos,
                    cur_mode,
                    prev_curv=final_curvature,
                    fmax=fmax,
                    lanczos_max_step=lanczos_max_step,
                    lanczos_fd_step=lanczos_fd_step,
                    lanczos_max_iter=lanczos_max_iter,
                    gpr_inner_steps=gpr_inner_steps,
                    gpr_trust_radius=gpr_trust_radius,
                    gpr_sigma_tol=gpr_sigma_tol,
                )
            )
            if float(np.linalg.norm(x_cand - x_anchor)) < 1e-6:
                break

            work.positions[free_idx] = x_cand.reshape(-1, 3)
            cur_mode = inner_mode
            final_eigenmode = (
                inner_mode.copy() if inner_mode is not None else None
            )
            final_curvature = float(gp_curv)
            if not np.all(np.isfinite(work.positions)):
                raise RuntimeError(asetools._ERR_MSG)

            e_true, f_true = _eval_energy_forces(work, calc)
            last_eval_e, last_eval_f = e_true, f_true
            gp.add(x_cand, e_true, f_true[free_idx].reshape(-1))
            neg_curv_streak = neg_curv_streak + 1 if gp_curv < 0.0 else 0

            if record_trajectory:
                final_atoms = _snapshot_atoms(
                    work, e_true, f_true, gp_curv, constraints=snap_constraints
                )
                data.append(final_atoms)

            if _free_fmax(f_true, mask_arr) <= float(fmax):
                true_curv, true_mode, _ = lanczos_min_mode(
                    work,
                    calc,
                    mask_arr,
                    cur_mode,
                    f0=f_true,
                    fd_step=lanczos_fd_step,
                    max_iter=lanczos_max_iter,
                    tol=lanczos_tol,
                )
                final_curvature = float(true_curv)
                final_eigenmode = true_mode.copy()
                cur_mode = true_mode
                if true_curv < 0.0:
                    converged = True
                    final_atoms = _snapshot_atoms(
                        work,
                        e_true,
                        f_true,
                        true_curv,
                        constraints=snap_constraints,
                    )
                    data.append(final_atoms)
                    break

            if (
                thetacutoff > 0
                and known_sps is not None
                and ip_sps_interval > 0
                and (n_steps % ip_sps_interval == 0)
                and neg_curv_streak >= ip_sps_min_neg_steps
            ):
                m_hash, m_ang = _check_ip_sps_match(
                    work.positions,
                    init_pos,
                    disp_mask,
                    cur_mode,
                    known_sps,
                    cos_thresh=cos_thresh,
                    ip_sps_min_disp=ip_sps_min_disp,
                    ip_sps_mode_cos_min=ip_sps_mode_cos_min,
                )
                if m_hash is not None:
                    if audit_no_ip_sps:
                        if audit_candidate_hash is None:
                            audit_candidate_hash = m_hash
                            early_angle_deg = m_ang
                    else:
                        early_matched_hash = m_hash
                        early_angle_deg = m_ang
                        break

        rem_steps = int(max_steps) - n_steps
        if not converged and early_matched_hash is None and rem_steps > 0:
            (
                converged,
                final_atoms,
                final_eigenmode,
                final_curvature,
                add_steps,
                early_matched_hash,
                early_angle_deg,
                audit_candidate_hash,
            ) = _polish_gpr_with_lanczos(
                work,
                calc,
                data,
                init_pos=init_pos,
                cur_mode=cur_mode,
                rem_steps=rem_steps,
                record_trajectory=record_trajectory,
                snap_constraints=snap_constraints,
                lanczos_kw=lanczos_kw,
                early_matched_hash=early_matched_hash,
                early_angle_deg=early_angle_deg,
                audit_candidate_hash=audit_candidate_hash,
            )
            n_steps += add_steps
        elif not converged and not record_trajectory:
            final_atoms = _snapshot_atoms(
                work,
                last_eval_e,
                last_eval_f,
                final_curvature,
                constraints=snap_constraints,
            )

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


def call_saddle_search(
    atoms: Atoms,
    calc: Calculator,
    saddle_cfg: SaddleConfig | Any | None = None,
    **kwargs: Any,
) -> DimerRunResult:
    """Dispatch saddle search to ase_dimer, lanczos, or gpr_dimer."""
    cfg = saddle_cfg if saddle_cfg is not None else SaddleConfig()
    method = str(getattr(cfg, "method", "ase_dimer")).lower()
    if method == "ase_dimer":
        ase_kw = dict(kwargs)
        apply_disp = ase_kw.pop("apply_displacement", True)
        init_mode = ase_kw.pop("init_mode", None)
        if not apply_disp:
            # ASE MinModeAtoms always calls displace(); use zero displacement
            # and pass eigenmode via initial_eigenmode_method='gauss' fallback
            # or tiny vector if provided.
            ase_kw["displacement"] = np.zeros((len(atoms), 3), dtype=float)
            if init_mode is not None:
                ase_kw["eigenmode_vector"] = np.asarray(init_mode, dtype=float)
        return asetools.call_dimer_extended(atoms=atoms, calc=calc, **ase_kw)
    if method == "lanczos":
        return call_lanczos_saddle(
            atoms=atoms,
            calc=calc,
            lanczos_max_iter=int(getattr(cfg, "lanczos_max_iter", 15)),
            lanczos_tol=float(getattr(cfg, "lanczos_tol", 1e-2)),
            lanczos_fd_step=float(getattr(cfg, "lanczos_fd_step", 1e-2)),
            lanczos_translator=str(getattr(cfg, "lanczos_translator", "lbfgs")),
            lanczos_max_step=float(getattr(cfg, "lanczos_max_step", 0.2)),
            **kwargs,
        )
    if method == "gpr_dimer":
        return call_gpr_dimer_saddle(
            atoms=atoms,
            calc=calc,
            lanczos_max_iter=int(getattr(cfg, "lanczos_max_iter", 15)),
            lanczos_tol=float(getattr(cfg, "lanczos_tol", 1e-2)),
            lanczos_fd_step=float(getattr(cfg, "lanczos_fd_step", 1e-2)),
            lanczos_translator=str(getattr(cfg, "lanczos_translator", "lbfgs")),
            lanczos_max_step=float(getattr(cfg, "lanczos_max_step", 0.2)),
            gpr_inner_steps=int(getattr(cfg, "gpr_inner_steps", 60)),
            gpr_trust_radius=float(getattr(cfg, "gpr_trust_radius", 0.25)),
            gpr_sigma_tol=float(getattr(cfg, "gpr_sigma_tol", 0.05)),
            gpr_max_train=int(getattr(cfg, "gpr_max_train", 60)),
            gpr_max_dof=int(getattr(cfg, "gpr_max_dof", 45)),
            gpr_length_scale=float(getattr(cfg, "gpr_length_scale", 1.0)),
            gpr_noise=float(getattr(cfg, "gpr_noise", 1e-5)),
            **kwargs,
        )
    raise ValueError(
        f"Unknown saddle.method={method!r}. "
        "Choose 'ase_dimer', 'lanczos', or 'gpr_dimer'."
    )
