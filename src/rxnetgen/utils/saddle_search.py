"""Native minimum-mode saddle-point search backends (Lanczos, GPR-Dimer, ARTn).

Provides a unified entry point :func:`call_saddle_search` returning
:class:`rxnetgen.utils.asetools.DimerRunResult` for:

* ``"ase_dimer"``: existing ASE ``MinModeAtoms`` / ``MinModeTranslate``.
* ``"lanczos"``: matrix-free Lanczos minimum-eigenmode solver coupled with
  L-BFGS or FIRE translation and optional IP-SPS early pruning.
* ``"gpr_dimer"``: derivative-observation Gaussian Process surrogate guiding
  inner Lanczos steps under trust-radius and force-uncertainty guardrails,
  falling back seamlessly to exact Lanczos when needed.
* ``"artn"``: Activation-Relaxation Technique nouveau (Jay et al., JCTC 2020;
  Jay et al., CMS 2022; Poberznik et al., CPC 2024 pARTn) with smooth
  reorientation, warm-started Lanczos, adaptive eigenvector climbing, and
  perpendicular FIRE relaxation.
"""

from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator
from ase.calculators.singlepoint import SinglePointCalculator as SPC
from ase.geometry import find_mic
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
    "call_artn_saddle",
    "call_gpr_dimer_saddle",
    "call_lanczos_saddle",
    "call_saddle_search",
    "lanczos_min_mode",
]


def _mic_diff(
    cur_pos: np.ndarray,
    init_pos: np.ndarray,
    atoms: Atoms | None = None,
) -> np.ndarray:
    """Return ``cur_pos - init_pos`` respecting periodic minimum image."""
    diff = np.asarray(cur_pos, dtype=float) - np.asarray(init_pos, dtype=float)
    if atoms is not None:
        pbc = np.asarray(atoms.get_pbc(), dtype=bool)
        if bool(np.any(pbc)):
            diff_mic, _ = find_mic(
                diff,
                atoms.get_cell(),
                pbc=pbc,  # type: ignore[arg-type]
            )
            return np.asarray(diff_mic, dtype=float)
    return diff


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
    atoms: Atoms | None = None,
) -> tuple[str | None, float | None]:
    """Return ``(matched_hash, angle_deg)`` if path matches a known SP."""
    dR_free = _mic_diff(cur_pos, init_pos, atoms)[mask_arr].reshape(-1)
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
    """Evaluate potential energy, raw forces, and record committee UQ."""
    atoms.calc = calc
    energy = float(atoms.get_potential_energy())
    forces = np.asarray(atoms.get_forces(apply_constraint=False), dtype=float)
    results = getattr(calc, "results", None)
    if isinstance(results, dict):
        if "energy_std" in results and results["energy_std"] is not None:
            atoms.info["energy_std"] = float(results["energy_std"])
        else:
            atoms.info.pop("energy_std", None)
        if "forces_std" in results and results["forces_std"] is not None:
            atoms.info["forces_std"] = np.array(
                results["forces_std"], dtype=float, copy=True
            )
        else:
            atoms.info.pop("forces_std", None)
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


class _RFOTranslator:
    """Trust-radius Rational Function Optimization (RFO) with Bofill Hessian.

    Performs mode-following uphill maximization along the lowest-curvature
    eigenmode and downhill minimization along all orthogonal directions.
    Automatically delegates to :class:`_LBFGSTranslator` for large active
    subspaces (``d > 240``) to keep per-step linear algebra O(d).
    """

    def __init__(
        self,
        *,
        max_step: float = 0.2,
        initial_curvature: float = 20.0,
        max_dense_dim: int = 240,
    ) -> None:
        self._max_step = float(max_step)
        self._init_curv = max(1.0, float(initial_curvature))
        self._max_dense_dim = int(max_dense_dim)
        self._fallback = _LBFGSTranslator(max_step=max_step)
        self._hess: np.ndarray | None = None
        self._prev_x: np.ndarray | None = None
        self._prev_g: np.ndarray | None = None

    def reset(self) -> None:
        self._hess = None
        self._prev_x = None
        self._prev_g = None
        self._fallback.reset()

    def step(
        self,
        x: np.ndarray,
        f_eff: np.ndarray,
        *,
        f_raw: np.ndarray | None = None,
        v_free: np.ndarray | None = None,
        curvature: float | None = None,
    ) -> np.ndarray:
        """Compute a trust-radius RFO saddle-point step."""
        d = x.size
        if (
            d > self._max_dense_dim
            or f_raw is None
            or v_free is None
            or curvature is None
        ):
            return self._fallback.step(x, f_eff)

        g = -np.asarray(f_raw, dtype=float)
        v_norm = float(np.linalg.norm(v_free))
        v = v_free / v_norm if v_norm > 1e-12 else np.zeros_like(x)

        if self._hess is None or self._hess.shape != (d, d):
            h_mat = np.eye(d, dtype=float) * self._init_curv
            if v_norm > 1e-12:
                h_mat += (float(curvature) - self._init_curv) * np.outer(v, v)
            self._hess = 0.5 * (h_mat + h_mat.T)
        elif self._prev_x is not None and self._prev_g is not None:
            s = x - self._prev_x
            y = g - self._prev_g
            ss = float(np.dot(s, s))
            if ss > 1e-12:
                r_vec = y - self._hess @ s
                sr = float(np.dot(s, r_vec))
                rr = float(np.dot(r_vec, r_vec))
                d_psb = (np.outer(r_vec, s) + np.outer(s, r_vec)) / ss - (
                    sr / (ss * ss)
                ) * np.outer(s, s)
                if abs(sr) > 1e-10 and rr > 1e-14:
                    phi = min(1.0, (sr * sr) / (ss * rr))
                    d_sr1 = np.outer(r_vec, r_vec) / sr
                    self._hess = self._hess + phi * d_sr1 + (1.0 - phi) * d_psb
                else:
                    self._hess = self._hess + d_psb
                self._hess = 0.5 * (self._hess + self._hess.T)

        evals, evecs = np.linalg.eigh(self._hess)
        g_proj = evecs.T @ g

        # Pick mode most aligned with the Lanczos minimum mode.
        if v_norm > 1e-12:
            overlaps = np.abs(evecs.T @ v)
            k_up = int(np.argmax(overlaps))
        else:
            k_up = 0

        dx_proj = np.zeros(d, dtype=float)
        # 1D RFO uphill maximization along k_up:
        lam_up = float(evals[k_up])
        g_up = float(g_proj[k_up])
        shift_p = 0.5 * (lam_up + float(np.hypot(lam_up, 2.0 * g_up)))
        denom_p = lam_up - shift_p
        if abs(denom_p) > 1e-12:
            dx_proj[k_up] = -g_up / denom_p
        elif abs(g_up) > 1e-12:
            dx_proj[k_up] = np.sign(g_up) * self._max_step

        # Orthogonal subspace RFO minimization:
        orth = np.arange(d) != k_up
        if np.any(orth):
            lam_o = evals[orth]
            g_o = g_proj[orth]
            m_o = int(lam_o.size)
            aug = np.zeros((m_o + 1, m_o + 1), dtype=float)
            aug[:m_o, :m_o] = np.diag(lam_o)
            aug[:m_o, m_o] = g_o
            aug[m_o, :m_o] = g_o
            aug_evals = np.linalg.eigvalsh(aug)
            shift_n = min(float(aug_evals[0]), float(np.min(lam_o)) - 1e-6)
            denom_o = np.maximum(lam_o - shift_n, 1e-6)
            dx_proj[orth] = -g_o / denom_o

        dx = evecs @ dx_proj
        # Ensure descent along the effective saddle force.
        if float(np.dot(dx, f_eff)) <= 0.0:
            dx = self._fallback.step(x, f_eff)
        else:
            dx_3d = dx.reshape(-1, 3)
            max_atom = float(np.max(np.linalg.norm(dx_3d, axis=1)))
            if max_atom > self._max_step and max_atom > 1e-12:
                dx = dx * (self._max_step / max_atom)

        self._prev_x = x.copy()
        self._prev_g = g.copy()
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


def _select_lanczos_translator(
    name: str,
    max_step: float,
) -> _LBFGSTranslator | _FIRETranslator | _RFOTranslator:
    trans_name = str(name).lower()
    if trans_name == "fire":
        return _FIRETranslator(max_step=max_step)
    if trans_name == "rfo":
        return _RFOTranslator(max_step=max_step)
    return _LBFGSTranslator(max_step=max_step)


def _compute_translator_step(
    translator: _LBFGSTranslator | _FIRETranslator | _RFOTranslator,
    x_free: np.ndarray,
    f_eff: np.ndarray,
    *,
    f_raw: np.ndarray,
    v_free: np.ndarray,
    curvature: float,
) -> np.ndarray:
    if isinstance(translator, _RFOTranslator):
        return translator.step(
            x_free, f_eff, f_raw=f_raw, v_free=v_free, curvature=curvature
        )
    return translator.step(x_free, f_eff)


def _probe_real_directional_curvature(
    work: Atoms,
    calc: Calculator,
    free_idx: np.ndarray,
    cur_mode: np.ndarray | None,
    f_true: np.ndarray,
    fd_step: float,
) -> bool:
    """Return True if a 1-call directional FD probe confirms curvature < 0."""
    if cur_mode is None:
        return True
    mv = cur_mode[free_idx].reshape(-1)
    mn = float(np.linalg.norm(mv))
    if mn <= 1e-12:
        return True
    m_hat = mv / mn
    probe_atoms = work.copy()
    probe_atoms.positions[free_idx] += float(fd_step) * m_hat.reshape(-1, 3)
    _, f_probe = _eval_energy_forces(probe_atoms, calc)
    real_curv = -float(
        np.dot((f_probe[free_idx] - f_true[free_idx]).reshape(-1), m_hat)
    ) / float(fd_step)
    return real_curv < 0.0


def _evaluate_ip_sps_gate(
    cur_pos: np.ndarray,
    init_pos: np.ndarray,
    disp_mask: np.ndarray,
    cur_mode: np.ndarray | None,
    known_sps: tuple[list[str], np.ndarray, np.ndarray | None] | None,
    *,
    thetacutoff: float,
    ip_sps_interval: int,
    n_steps: int,
    neg_curv_streak: int,
    ip_sps_min_neg_steps: int,
    cos_thresh: float,
    ip_sps_min_disp: float,
    ip_sps_mode_cos_min: float,
    audit_no_ip_sps: bool,
    audit_candidate_hash: str | None,
    early_angle_deg: float | None,
    atoms: Atoms,
) -> tuple[str | None, float | None, str | None, bool]:
    """Check IP-SPS early-prune condition and return updated tracking tuple."""
    if not (
        thetacutoff > 0
        and known_sps is not None
        and ip_sps_interval > 0
        and (n_steps % ip_sps_interval == 0)
        and neg_curv_streak >= ip_sps_min_neg_steps
    ):
        return None, early_angle_deg, audit_candidate_hash, False
    m_hash, m_ang = _check_ip_sps_match(
        cur_pos,
        init_pos,
        disp_mask,
        cur_mode,
        known_sps,
        cos_thresh=cos_thresh,
        ip_sps_min_disp=ip_sps_min_disp,
        ip_sps_mode_cos_min=ip_sps_mode_cos_min,
        atoms=atoms,
    )
    if m_hash is None:
        return None, early_angle_deg, audit_candidate_hash, False
    if audit_no_ip_sps:
        if audit_candidate_hash is None:
            return None, m_ang, m_hash, False
        return None, early_angle_deg, audit_candidate_hash, False
    return m_hash, m_ang, audit_candidate_hash, True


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
    translator = _select_lanczos_translator(
        lanczos_translator, lanczos_max_step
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
            if not np.all(np.isfinite(cur_pos)):
                raise RuntimeError(asetools._ERR_MSG)

            energy, forces = _eval_energy_forces(work, calc)
            cur_fmax = _free_fmax(forces, mask_arr)
            # Switch to central-difference Lanczos in the convergence end-phase
            # for higher-accuracy eigenmode & curvature near the saddle point.
            use_central = bool(cur_fmax <= 5.0 * float(fmax))
            curv, mode_full, _ = lanczos_min_mode(
                work,
                calc,
                mask_arr,
                cur_mode,
                f0=forces,
                fd_step=lanczos_fd_step,
                max_iter=lanczos_max_iter,
                tol=lanczos_tol,
                central_fd=use_central,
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

            if cur_fmax <= float(fmax) and is_neg:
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

            (
                early_matched_hash,
                early_angle_deg,
                audit_candidate_hash,
                should_break,
            ) = _evaluate_ip_sps_gate(
                cur_pos,
                init_pos,
                disp_mask,
                cur_mode,
                known_sps,
                thetacutoff=thetacutoff,
                ip_sps_interval=ip_sps_interval,
                n_steps=n_steps,
                neg_curv_streak=neg_curv_streak,
                ip_sps_min_neg_steps=ip_sps_min_neg_steps,
                cos_thresh=cos_thresh,
                ip_sps_min_disp=ip_sps_min_disp,
                ip_sps_mode_cos_min=ip_sps_mode_cos_min,
                audit_no_ip_sps=audit_no_ip_sps,
                audit_candidate_hash=audit_candidate_hash,
                early_angle_deg=early_angle_deg,
                atoms=work,
            )
            if should_break:
                break

            x_free = cur_pos[free_idx].reshape(-1)
            f_free = forces[free_idx].reshape(-1)
            v_free = mode_full[free_idx].reshape(-1)
            f_eff = _effective_saddle_force(
                f_free,
                v_free,
                curv,
                _mic_diff(cur_pos, init_pos, work)[free_idx].reshape(-1),
            )
            step_dx = _compute_translator_step(
                translator,
                x_free,
                f_eff,
                f_raw=f_free,
                v_free=v_free,
                curvature=curv,
            )
            work.positions[free_idx] = (x_free + step_dx).reshape(-1, 3)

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
        self._x_mat: np.ndarray | None = None
        self._e_mean: float = 0.0
        self._sigma2: float = 1.0
        self._cho: tuple[Any, bool] | None = None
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
        self._x_mat = None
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
        e_f = -(diff * inv_l2) * k0
        block[0, 1:] = e_f
        block[1:, 0] = -e_f
        block[1:, 1:] = (
            np.eye(d, dtype=float) * inv_l2 - np.outer(diff, diff) * (inv_l2**2)
        ) * k0
        return block

    def _build_kernel_matrix_vectorized(self, X: np.ndarray) -> np.ndarray:
        """Vectorized ``(n*(1+d), n*(1+d))`` joint ``(E, F)`` RBF kernel."""
        n, d = X.shape
        m = 1 + d
        inv_l2 = 1.0 / (self.length_scale**2)
        # diff[i, j, :] = X[i] - X[j]
        diff = X[:, None, :] - X[None, :, :]  # (n, n, d)
        r2 = np.einsum("ijk,ijk->ij", diff, diff)  # (n, n)
        k0 = self._sigma2 * np.exp(-0.5 * r2 * inv_l2)  # (n, n)
        u = diff * inv_l2  # (n, n, d)
        eye_d = np.eye(d, dtype=float)

        # Build 4D block array (n, m, n, m) then reshape to (n*m, n*m).
        K4 = np.empty((n, m, n, m), dtype=float)
        K4[:, 0, :, 0] = k0
        ef = -u * k0[:, :, None]  # (n, n, d)
        K4[:, 0, :, 1:] = ef
        K4[:, 1:, :, 0] = -np.transpose(ef, (0, 2, 1))
        # Cov(F(x_i), F(x_j)) = (I * inv_l2 - u u^T) * k0
        ff = (
            eye_d[None, None, :, :] * inv_l2
            - u[:, :, :, None] * u[:, :, None, :]
        ) * k0[:, :, None, None]  # (n, n, d, d)
        K4[:, 1:, :, 1:] = np.transpose(ff, (0, 2, 1, 3))
        return K4.reshape(n * m, n * m)

    def fit(self) -> bool:
        """Factorize the vectorized joint covariance matrix."""
        n = len(self._xs)
        if n == 0:
            return False
        X = np.vstack(self._xs)
        d = X.shape[1]
        self._x_mat = X
        self._e_mean = float(np.mean(self._es))
        e_centered = np.asarray(self._es, dtype=float) - self._e_mean
        f_mat = np.vstack(self._fs)
        f_scale = float(np.mean(f_mat * f_mat))
        e_scale = float(np.mean(e_centered * e_centered)) if n > 1 else 0.0
        est_sigma2 = max(e_scale, f_scale * (self.length_scale**2), 1.0)
        self._sigma2 = float(np.clip(est_sigma2, 1.0, 1e4))

        m = 1 + d
        K = self._build_kernel_matrix_vectorized(X)
        y = np.empty((n, m), dtype=float)
        y[:, 0] = e_centered
        y[:, 1:] = f_mat
        y_flat = y.reshape(-1)

        jitter = self.noise
        eye_nm = np.eye(n * m, dtype=float)
        for _ in range(6):
            K_reg = K + eye_nm * jitter
            try:
                cho = cho_factor(K_reg, lower=True, check_finite=False)
                self._cho = (cho[0], bool(cho[1]))
                self._alpha = cho_solve(cho, y_flat, check_finite=False)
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
        """Vectorized prediction of ``(energy, force, max_force_std)``."""
        assert (
            self._cho is not None
            and self._alpha is not None
            and self._x_mat is not None
        )
        x_arr = np.asarray(x, dtype=float).reshape(-1)
        X = self._x_mat
        n, d = X.shape
        m = 1 + d
        inv_l2 = 1.0 / (self.length_scale**2)
        diff = x_arr[None, :] - X  # (n, d)
        r2 = np.einsum("ij,ij->i", diff, diff)
        k0 = self._sigma2 * np.exp(-0.5 * r2 * inv_l2)  # (n,)
        u = diff * inv_l2  # (n, d)

        K_star3 = np.empty((m, n, m), dtype=float)
        K_star3[0, :, 0] = k0
        ef = -u * k0[:, None]  # (n, d)
        K_star3[0, :, 1:] = ef
        K_star3[1:, :, 0] = -ef.T
        eye_d = np.eye(d, dtype=float)
        ff = (eye_d[None, :, :] * inv_l2 - u[:, :, None] * u[:, None, :]) * k0[
            :, None, None
        ]  # (n, d, d)
        K_star3[1:, :, 1:] = np.transpose(ff, (1, 0, 2))
        K_star = K_star3.reshape(m, n * m)

        mean = K_star @ self._alpha
        energy = float(mean[0]) + self._e_mean
        force = mean[1:].copy()
        if not with_std:
            return energy, force, 0.0
        K_f = K_star[1:, :]
        L = self._cho[0]
        from scipy.linalg import solve_triangular

        V = solve_triangular(L, K_f.T, lower=True, check_finite=False)
        prior_var = self._sigma2 / (self.length_scale**2)
        pred_var = np.maximum(0.0, prior_var - np.sum(V * V, axis=0))
        max_std = float(np.sqrt(np.max(pred_var))) if pred_var.size else 0.0
        return energy, force, max_std

    def hessian(self, x: np.ndarray) -> np.ndarray:
        """Return exact analytical GP PES Hessian ``H(x) = -dF_GP(x)/dx``."""
        assert self._alpha is not None and self._x_mat is not None
        x_arr = np.asarray(x, dtype=float).reshape(-1)
        X = self._x_mat
        n, d = X.shape
        m = 1 + d
        inv_l2 = 1.0 / (self.length_scale**2)
        diff = x_arr[None, :] - X  # (n, d)
        r2 = np.einsum("ij,ij->i", diff, diff)
        k0 = self._sigma2 * np.exp(-0.5 * r2 * inv_l2)  # (n,)
        u = diff * inv_l2  # (n, d)

        alpha_mat = self._alpha.reshape(n, m)
        a_e = alpha_mat[:, 0]  # (n,)
        a_f = alpha_mat[:, 1:]  # (n, d)
        s = np.einsum("ij,ij->i", u, a_f)  # (n,)

        # H = sum_j k_j [ (a_e_j - s_j) u_j u_j^T
        #                 + inv_l2 (a_f_j u_j^T + u_j a_f_j^T)
        #                 + inv_l2 (s_j - a_e_j) I ]
        w_uu = k0 * (a_e - s)  # (n,)
        H = np.einsum("i,ij,ik->jk", w_uu, u, u)
        ku = k0[:, None] * u  # (n, d)
        af_ut = a_f.T @ ku  # (d, d)
        H += inv_l2 * (af_ut + af_ut.T)
        diag_coeff = float(inv_l2 * np.sum(k0 * (s - a_e)))
        H[np.diag_indices(d)] += diag_coeff
        return 0.5 * (H + H.T)

    def min_eigenpair(
        self,
        x: np.ndarray,
        *,
        natoms: int,
        free_idx: np.ndarray,
    ) -> tuple[float, np.ndarray]:
        """Compute lowest GP Hessian eigenpair analytically via ``eigh``."""
        H = self.hessian(x)
        n_free = len(free_idx)
        # Project out rigid translations when all atoms are free so the
        # minimum mode matches ``lanczos_min_mode`` semantics.
        if n_free == natoms and natoms > 1:
            d = 3 * n_free
            proj = np.eye(d, dtype=float)
            for c in range(3):
                t_vec = np.zeros(d, dtype=float)
                t_vec[c::3] = 1.0 / np.sqrt(float(n_free))
                proj -= np.outer(t_vec, t_vec)
            H_eff = proj @ H @ proj
            # Shift pure translational nullspace eigenvalues upward so they do
            # not masquerade as zero/negative reaction modes.
            H_eff += 1e6 * (np.eye(d, dtype=float) - proj)
            evals, evecs = np.linalg.eigh(H_eff)
        else:
            evals, evecs = np.linalg.eigh(H)
        curv = float(evals[0])
        v = evecs[:, 0]
        v = _project_lanczos_translations(v, n_free=n_free, natoms=natoms)
        v_norm = float(np.linalg.norm(v))
        if v_norm > 1e-12:
            v = v / v_norm
        mode_full = np.zeros((natoms, 3), dtype=float)
        mode_full[free_idx] = v.reshape(-1, 3)
        return curv, mode_full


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
    """Walk the fitted GP surrogate using its exact analytical Hessian."""
    del lanczos_fd_step, lanczos_max_iter
    inner = work.copy()
    inner.constraints = []
    x_anchor = inner.positions[free_idx].reshape(-1).copy()
    inner_trans = _LBFGSTranslator(max_step=min(lanczos_max_step, 0.1))
    inner_mode = cur_mode
    gp_curv = prev_curv
    was_neg = False
    natoms = len(inner)

    for _ in range(max(1, int(gpr_inner_steps))):
        x_in = inner.positions[free_idx].reshape(-1)
        _, f_gp_free, f_std = gp.predict(x_in, with_std=True)
        if f_std > float(gpr_sigma_tol) and (
            float(np.linalg.norm(x_in - x_anchor)) > 1e-3
        ):
            break
        f_gp_full = np.zeros((natoms, 3), dtype=float)
        f_gp_full[free_idx] = f_gp_free.reshape(-1, 3)
        gp_curv, gp_mode = gp.min_eigenpair(
            x_in, natoms=natoms, free_idx=free_idx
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
            _mic_diff(inner.positions, init_pos, inner)[free_idx].reshape(-1),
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
                and _probe_real_directional_curvature(
                    work, calc, free_idx, cur_mode, f_true, lanczos_fd_step
                )
            ):
                (
                    early_matched_hash,
                    early_angle_deg,
                    audit_candidate_hash,
                    should_break,
                ) = _evaluate_ip_sps_gate(
                    work.positions,
                    init_pos,
                    disp_mask,
                    cur_mode,
                    known_sps,
                    thetacutoff=thetacutoff,
                    ip_sps_interval=ip_sps_interval,
                    n_steps=n_steps,
                    neg_curv_streak=neg_curv_streak,
                    ip_sps_min_neg_steps=ip_sps_min_neg_steps,
                    cos_thresh=cos_thresh,
                    ip_sps_min_disp=ip_sps_min_disp,
                    ip_sps_mode_cos_min=ip_sps_mode_cos_min,
                    audit_no_ip_sps=audit_no_ip_sps,
                    audit_candidate_hash=audit_candidate_hash,
                    early_angle_deg=early_angle_deg,
                    atoms=work,
                )
                if should_break:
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


def _artn_build_initial_push(
    disp_mask: np.ndarray,
    opt_mask: np.ndarray,
    free_idx: np.ndarray,
    natoms: int,
    *,
    displacement: np.ndarray | None,
    push_cone: tuple[np.ndarray, float] | None,
    rng: np.random.Generator,
) -> np.ndarray:
    """Construct unit initial push vector on ``free_idx`` (global L2 norm)."""
    d = 3 * len(free_idx)
    if displacement is not None:
        arr = np.asarray(displacement, dtype=float)
        if arr.shape == (natoms, 3):
            vec = arr[free_idx].reshape(-1).copy()
        else:
            vec = arr.reshape(-1).copy()
        nrm = float(np.linalg.norm(vec))
        if vec.size == d and nrm > 1e-12:
            return vec / nrm

    active_push = disp_mask & opt_mask
    if not bool(np.any(active_push)):
        active_push = opt_mask.copy()
    push_rel = np.flatnonzero(active_push[free_idx])
    full_free = np.zeros((len(free_idx), 3), dtype=float)
    if push_cone is not None:
        axis_raw, half_deg = push_cone
        axis = np.asarray(axis_raw, dtype=float).reshape(3)
        axis_n = float(np.linalg.norm(axis))
        if axis_n <= 1e-12:
            raise ValueError("push_cone axis must be non-zero")
        axis = axis / axis_n
        cos_min = float(np.cos(np.deg2rad(float(half_deg))))
        for idx_r in push_rel.tolist():
            for _ in range(1000):
                cand = rng.standard_normal(3)
                cn = float(np.linalg.norm(cand))
                if cn > 1e-12 and float(np.dot(cand / cn, axis)) >= cos_min:
                    full_free[idx_r] = cand / cn
                    break
            else:
                full_free[idx_r] = axis
    else:
        full_free[push_rel] = rng.standard_normal((len(push_rel), 3))

    vec = _project_lanczos_translations(
        full_free.reshape(-1), n_free=len(free_idx), natoms=natoms
    )
    nrm = float(np.linalg.norm(vec))
    if nrm <= 1e-12:
        vec = rng.standard_normal(d)
        nrm = float(np.linalg.norm(vec))
    return vec / max(nrm, 1e-12)


def _artn_perp_relax(
    work: Atoms,
    calc: Calculator,
    free_idx: np.ndarray,
    opt_mask: np.ndarray,
    d_hat: np.ndarray,
    *,
    e_cur: float,
    f_cur: np.ndarray,
    cur_curv: float,
    in_eigen_phase: bool,
    fmax: float,
    max_perp: int,
    max_step: float,
    record_trajectory: bool,
    snap_constraints: list[Any],
    data: list[Atoms],
) -> tuple[float, np.ndarray, int, bool]:
    """Perpendicular FIRE relaxation (pARTn Eq. 14 & Sec 9.2.5)."""
    perp_fire = _FIRETranslator(dt=0.1, dt_max=1.0, max_step=max_step)
    steps_used = 0
    converged = False
    for _ in range(max_perp):
        f_free = f_cur[free_idx].reshape(-1)
        f_par_s = float(np.dot(f_free, d_hat))
        f_perp = f_free - f_par_s * d_hat
        norm_perp = float(np.linalg.norm(f_perp))
        norm_par = abs(f_par_s)
        if in_eigen_phase and cur_curv < 0.0:
            if _free_fmax(f_cur, opt_mask) <= fmax:
                converged = True
                break
            # Jay 2022 Sec 2.4 & pARTn Sec 9.2.5: stop once F_perp < F_par
            if norm_perp < norm_par:
                break
        elif norm_perp <= 1e-10:
            break

        if perp_fire._v is not None:
            perp_fire._v = (
                perp_fire._v - float(np.dot(perp_fire._v, d_hat)) * d_hat
            )
        x_free = work.positions[free_idx].reshape(-1)
        dx_perp = perp_fire.step(x_free, f_perp)
        dx_perp = dx_perp - float(np.dot(dx_perp, d_hat)) * d_hat
        work.positions[free_idx] = (x_free + dx_perp).reshape(-1, 3)
        e_cur, f_cur = _eval_energy_forces(work, calc)
        steps_used += 1
        if record_trajectory:
            data.append(
                _snapshot_atoms(
                    work,
                    e_cur,
                    f_cur,
                    cur_curv,
                    constraints=snap_constraints,
                )
            )
    if (
        not converged
        and in_eigen_phase
        and cur_curv < 0.0
        and _free_fmax(f_cur, opt_mask) <= fmax
    ):
        converged = True
    return e_cur, f_cur, steps_used, converged


def _artn_choose_push(
    f_free: np.ndarray,
    r_init: np.ndarray,
    cur_mode: np.ndarray | None,
    free_idx: np.ndarray,
    *,
    in_eigen_phase: bool,
    cur_curv: float,
    push_step: float,
    eigen_step: float,
    nsmooth: int,
    ismooth: int,
    neigen: int,
    ieigen_macro: int,
    nperp_seq: list[int],
) -> tuple[np.ndarray | None, float, int, int, int, int]:
    """Compute push direction, step length, count, and perp-relax limit."""
    if not in_eigen_phase:
        return r_init, push_step, 1, nperp_seq[0], ismooth, ieigen_macro

    assert cur_mode is not None
    e_m = cur_mode[free_idx].reshape(-1).copy()
    em_n = float(np.linalg.norm(e_m))
    if em_n <= 1e-12:
        return None, 0.0, 0, 0, ismooth, ieigen_macro
    e_m /= em_n

    if nsmooth > 0 and ismooth < nsmooth:
        ismooth += 1
        if float(np.dot(e_m, r_init)) < 0.0:
            e_m = -e_m
        eta = float(ismooth) / float(nsmooth)
        d_vec = (1.0 - eta) * r_init + eta * e_m
        dn = float(np.linalg.norm(d_vec))
        d_hat = (d_vec / dn) if dn > 1e-12 else e_m
        f_par = float(np.dot(f_free, d_hat))
        if f_par > 0.0:
            d_hat = -d_hat
            f_par = -f_par
        dr = min(eigen_step, abs(f_par) / max(abs(cur_curv), 0.5))
        if dr < 1e-8:
            dr = min(eigen_step, push_step)
    else:
        f_par = float(np.dot(f_free, e_m))
        if f_par > 0.0:
            e_m = -e_m
            f_par = -f_par
        d_hat = e_m
        dr = min(eigen_step, abs(f_par) / max(abs(cur_curv), 0.5))

    lim_idx = min(1 + ieigen_macro, len(nperp_seq) - 1)
    perp_lim = nperp_seq[lim_idx]
    return d_hat, dr, neigen, perp_lim, ismooth, ieigen_macro + 1


def _artn_apply_pushes(
    work: Atoms,
    calc: Calculator,
    free_idx: np.ndarray,
    opt_mask: np.ndarray,
    d_hat: np.ndarray,
    dr: float,
    *,
    n_pushes: int,
    max_remaining: int,
    in_eigen_phase: bool,
    cur_curv: float,
    eigen_step: float,
    fmax: float,
    e_cur: float,
    f_cur: np.ndarray,
    record_trajectory: bool,
    snap_constraints: list[Any],
    data: list[Atoms],
) -> tuple[np.ndarray, float, np.ndarray, int, bool]:
    """Apply ``n_pushes`` uphill displacements along ``d_hat``."""
    steps_used = 0
    converged = False
    for push_i in range(n_pushes):
        if steps_used >= max_remaining:
            break
        if push_i > 0 and in_eigen_phase:
            f_free = f_cur[free_idx].reshape(-1)
            f_par = float(np.dot(f_free, d_hat))
            if f_par > 0.0:
                d_hat = -d_hat
                f_par = -f_par
            dr = min(eigen_step, abs(f_par) / max(abs(cur_curv), 0.5))
        if dr > 0.0:
            work.positions[free_idx] = (
                work.positions[free_idx].reshape(-1) + dr * d_hat
            ).reshape(-1, 3)
            e_cur, f_cur = _eval_energy_forces(work, calc)
            steps_used += 1
            if record_trajectory:
                data.append(
                    _snapshot_atoms(
                        work,
                        e_cur,
                        f_cur,
                        cur_curv,
                        constraints=snap_constraints,
                    )
                )
            if (
                in_eigen_phase
                and cur_curv < 0.0
                and _free_fmax(f_cur, opt_mask) <= fmax
            ):
                converged = True
                break
    return d_hat, e_cur, f_cur, steps_used, converged


def _artn_eval_lanczos_stage(
    work: Atoms,
    calc: Calculator,
    opt_mask: np.ndarray,
    free_idx: np.ndarray,
    cur_mode: np.ndarray | None,
    f_cur: np.ndarray,
    *,
    in_eigen_phase: bool,
    nnewchance: int,
    inewchance: int,
    lanczos_fd_step: float,
    lanczos_max_iter: int,
    lanczos_tol: float,
    rng: np.random.Generator,
) -> tuple[float, np.ndarray, int, bool]:
    """Run warm-started Lanczos with optional ``nnewchance`` recovery."""
    lanc_init = (
        cur_mode
        if cur_mode is not None
        else rng.standard_normal(3 * len(free_idx))
    )
    cur_curv, cur_mode_new, _ = lanczos_min_mode(
        work,
        calc,
        opt_mask,
        init_vec=lanc_init,
        f0=f_cur,
        fd_step=lanczos_fd_step,
        max_iter=lanczos_max_iter,
        tol=lanczos_tol,
    )
    lost_neg_curv = False
    if in_eigen_phase and cur_curv >= 0.0:
        while inewchance < nnewchance and cur_curv >= 0.0:
            inewchance += 1
            cur_curv, cur_mode_new, _ = lanczos_min_mode(
                work,
                calc,
                opt_mask,
                init_vec=rng.standard_normal(3 * len(free_idx)),
                f0=f_cur,
                fd_step=lanczos_fd_step,
                max_iter=lanczos_max_iter,
                tol=lanczos_tol,
            )
        if cur_curv >= 0.0:
            lost_neg_curv = True
    return cur_curv, cur_mode_new, inewchance, lost_neg_curv


def _artn_normalize_init_mode(
    init_mode: np.ndarray | None,
    free_idx: np.ndarray,
    natoms: int,
) -> np.ndarray | None:
    if init_mode is None:
        return None
    m_arr = np.asarray(init_mode, dtype=float)
    if m_arr.shape != (natoms, 3):
        return None
    m_free = m_arr[free_idx].reshape(-1)
    mn = float(np.linalg.norm(m_free))
    if mn <= 1e-12:
        return None
    out = np.zeros((natoms, 3), dtype=float)
    out[free_idx] = (m_free / mn).reshape(-1, 3)
    return out


def _artn_check_ip_sps(
    work_pos: np.ndarray,
    init_pos: np.ndarray,
    disp_mask: np.ndarray,
    cur_mode: np.ndarray | None,
    known_sps: tuple[list[str], np.ndarray, np.ndarray | None] | None,
    *,
    macro_iter: int,
    ip_sps_interval: int,
    ip_sps_enabled: bool,
    neg_curv_streak: int,
    ip_sps_min_neg_steps: int,
    cos_thresh: float,
    ip_sps_min_disp: float,
    ip_sps_mode_cos_min: float,
    audit_no_ip_sps: bool,
    audit_candidate_hash: str | None,
    early_angle_deg: float | None,
    atoms: Atoms | None = None,
) -> tuple[str | None, float | None, str | None, bool]:
    if (
        not ip_sps_enabled
        or known_sps is None
        or ip_sps_interval <= 0
        or ((macro_iter + 1) % ip_sps_interval != 0)
        or neg_curv_streak < ip_sps_min_neg_steps
    ):
        return None, early_angle_deg, audit_candidate_hash, False
    m_hash, m_ang = _check_ip_sps_match(
        work_pos,
        init_pos,
        disp_mask,
        cur_mode,
        known_sps,
        cos_thresh=cos_thresh,
        ip_sps_min_disp=ip_sps_min_disp,
        ip_sps_mode_cos_min=ip_sps_mode_cos_min,
        atoms=atoms,
    )
    if m_hash is None:
        return None, early_angle_deg, audit_candidate_hash, False
    if audit_no_ip_sps:
        if audit_candidate_hash is None:
            return None, m_ang, m_hash, False
        return None, early_angle_deg, audit_candidate_hash, False
    return m_hash, m_ang, audit_candidate_hash, True


def _finalize_artn_saddle(
    work: Atoms,
    calc: Calculator,
    opt_mask: np.ndarray,
    free_idx: np.ndarray,
    *,
    e_cur: float,
    f_cur: np.ndarray,
    cur_curv: float,
    cur_mode: np.ndarray | None,
    converged: bool,
    fmax: float,
    lanczos_fd_step: float,
    lanczos_max_iter: int,
    lanczos_tol: float,
    snap_constraints: list[Any],
    data: list[Atoms],
    record_trajectory: bool,
) -> tuple[bool, float, np.ndarray | None, Atoms, list[Atoms]]:
    """Refresh saddle curvature at final geometry and assemble trajectory."""
    if converged and free_idx.size > 0:
        cur_curv, cur_mode, _ = lanczos_min_mode(
            work,
            calc,
            opt_mask,
            init_vec=cur_mode,
            f0=f_cur,
            fd_step=float(lanczos_fd_step),
            max_iter=int(lanczos_max_iter),
            tol=float(lanczos_tol),
        )
        converged = bool(
            cur_curv < 0.0 and _free_fmax(f_cur, opt_mask) <= float(fmax)
        )
    final_atoms = _snapshot_atoms(
        work, e_cur, f_cur, cur_curv, constraints=snap_constraints
    )
    if record_trajectory and data:
        data[-1] = final_atoms
    traj = [data[0], final_atoms] if not record_trajectory else data
    return converged, float(cur_curv), cur_mode, final_atoms, traj


def _resolve_artn_ip_sps_gate(
    thetacutoff: float,
    ip_sps_angle_deg: float | None,
    known_sps: tuple[list[str], np.ndarray, np.ndarray | None] | None,
    ip_sps_interval: int,
) -> tuple[bool, float]:
    """Return ``(ip_sps_enabled, cos_thresh)`` for ARTn."""
    if float(thetacutoff) > 0.0:
        eff_angle = float(thetacutoff)
        enabled = known_sps is not None and int(ip_sps_interval) > 0
    elif ip_sps_angle_deg is not None and float(ip_sps_angle_deg) > 0.0:
        eff_angle = float(ip_sps_angle_deg)
        enabled = known_sps is not None and int(ip_sps_interval) > 0
    else:
        eff_angle = 5.0
        enabled = False
    return enabled, float(np.cos(np.deg2rad(eff_angle)))


def call_artn_saddle(
    atoms: Atoms,
    calc: Calculator,
    *,
    fmax: float = 0.05,
    max_steps: int = 200,
    step_distance: float = 0.2,
    parse_mask_from_atoms: bool = True,
    mask: list[bool] | np.ndarray | None = None,
    displacement: np.ndarray | None = None,
    apply_displacement: bool = True,
    init_mode: np.ndarray | None = None,
    push_cone: tuple[np.ndarray, float] | None = None,
    seed: int | None = None,
    random_seed: int | None = None,
    lanczos_max_iter: int = 16,
    lanczos_tol: float = 1e-2,
    lanczos_fd_step: float = 1e-2,
    artn_ninit: int = 3,
    artn_push_step_size: float | None = None,
    artn_eigen_step_size: float = 0.2,
    artn_eigval_thr: float = -0.05,
    artn_nsmooth: int = 3,
    artn_neigen: int = 1,
    artn_nperp_limitation: tuple[int, ...] | list[int] = (4, 8, 12, 16, -1),
    artn_nnewchance: int = 0,
    artn_etot_diff_limit: float = 0.0,
    record_trajectory: bool = True,
    known_sps: tuple[list[str], np.ndarray, np.ndarray | None] | None = None,
    thetacutoff: float = -1.0,
    ip_sps_interval: int = 0,
    ip_sps_min_disp: float = 0.2,
    ip_sps_angle_deg: float | None = None,
    ip_sps_min_neg_steps: int = 2,
    ip_sps_mode_cos_min: float = 0.9,
    audit_no_ip_sps: bool = False,
    **_: Any,
) -> DimerRunResult:
    """Activation-Relaxation Technique nouveau (ARTn / r-ARTn) saddle search.

    Implements the authoritative algorithm of Jay et al. (JCTC 2020, CMS 2022)
    and Poberznik et al. (CPC 2024, pARTn).
    """
    disp_mask, opt_mask, snap_constraints = _resolve_saddle_masks(
        atoms, parse_mask_from_atoms=parse_mask_from_atoms, mask=mask
    )
    free_idx = np.flatnonzero(opt_mask)
    natoms = len(atoms)
    if free_idx.size == 0:
        raise ValueError("ARTn saddle search requires at least one free atom.")

    rng = np.random.default_rng(seed if seed is not None else random_seed)
    push_step = (
        float(step_distance)
        if artn_push_step_size is None
        else float(artn_push_step_size)
    )
    eigen_step = float(artn_eigen_step_size)
    eigval_thr = float(artn_eigval_thr)
    nsmooth = max(0, int(artn_nsmooth))
    neigen = max(1, int(artn_neigen))
    nperp_seq = [int(v) for v in (artn_nperp_limitation or (4, 8, 12, 16, -1))]
    nnewchance = max(0, int(artn_nnewchance))
    etot_limit = float(artn_etot_diff_limit)
    effective_ninit = 0 if not apply_displacement else max(0, int(artn_ninit))

    r_init = _artn_build_initial_push(
        disp_mask,
        opt_mask,
        free_idx,
        natoms,
        displacement=displacement,
        push_cone=push_cone,
        rng=rng,
    )

    work = atoms.copy()
    work.constraints = []
    init_pos = work.get_positions().copy()
    cur_mode = _artn_normalize_init_mode(init_mode, free_idx, natoms)
    ip_sps_enabled, cos_thresh = _resolve_artn_ip_sps_gate(
        thetacutoff, ip_sps_angle_deg, known_sps, ip_sps_interval
    )
    n_steps = 0
    converged = False
    cur_curv = 0.0
    in_eigen_phase = False
    ismooth = 0
    ieigen_macro = 0
    inewchance = 0
    neg_curv_streak = 0
    early_matched_hash: str | None = None
    early_angle_deg: float | None = None
    audit_candidate_hash: str | None = None
    data: list[Atoms] = []

    with _count_calculator_calls(calc) as force_calls:
        e_cur, f_cur = _eval_energy_forces(work, calc)
        e_init = e_cur
        data.append(
            _snapshot_atoms(
                work, e_cur, f_cur, cur_curv, constraints=snap_constraints
            )
        )

        macro_iter = 0
        while n_steps < int(max_steps) and not converged:
            if etot_limit > 0.0 and (e_cur - e_init) > etot_limit:
                break

            if macro_iter >= effective_ninit:
                (
                    cur_curv,
                    cur_mode,
                    inewchance,
                    lost_neg_curv,
                ) = _artn_eval_lanczos_stage(
                    work,
                    calc,
                    opt_mask,
                    free_idx,
                    cur_mode,
                    f_cur,
                    in_eigen_phase=in_eigen_phase,
                    nnewchance=nnewchance,
                    inewchance=inewchance,
                    lanczos_fd_step=lanczos_fd_step,
                    lanczos_max_iter=lanczos_max_iter,
                    lanczos_tol=lanczos_tol,
                    rng=rng,
                )
                neg_curv_streak = neg_curv_streak + 1 if cur_curv < 0.0 else 0
                if lost_neg_curv:
                    break
                if cur_curv < eigval_thr:
                    if not in_eigen_phase:
                        in_eigen_phase = True
                        ismooth = 0
                        ieigen_macro = 0
                    if _free_fmax(f_cur, opt_mask) <= fmax:
                        converged = True
                        break

            (
                d_hat,
                dr,
                n_pushes,
                perp_lim,
                ismooth,
                ieigen_macro,
            ) = _artn_choose_push(
                f_cur[free_idx].reshape(-1),
                r_init,
                cur_mode,
                free_idx,
                in_eigen_phase=in_eigen_phase,
                cur_curv=cur_curv,
                push_step=push_step,
                eigen_step=eigen_step,
                nsmooth=nsmooth,
                ismooth=ismooth,
                neigen=neigen,
                ieigen_macro=ieigen_macro,
                nperp_seq=nperp_seq,
            )
            if d_hat is None:
                break
            # Preserve pure Lanczos eigenmode ``cur_mode`` separately during
            # smooth reorientation (ismooth <= nsmooth) so Lanczos stays warm-
            # started on ``e_m`` rather than the mixed push direction ``d_hat``.
            if in_eigen_phase and ismooth > nsmooth:
                cur_mode = np.zeros((natoms, 3), dtype=float)
                cur_mode[free_idx] = d_hat.reshape(-1, 3)

            d_hat, e_cur, f_cur, used_p, converged = _artn_apply_pushes(
                work,
                calc,
                free_idx,
                opt_mask,
                d_hat,
                dr,
                n_pushes=n_pushes,
                max_remaining=int(max_steps) - n_steps,
                in_eigen_phase=in_eigen_phase,
                cur_curv=cur_curv,
                eigen_step=eigen_step,
                fmax=fmax,
                e_cur=e_cur,
                f_cur=f_cur,
                record_trajectory=record_trajectory,
                snap_constraints=snap_constraints,
                data=data,
            )
            n_steps += used_p

            if not converged and n_steps < int(max_steps):
                rem = int(max_steps) - n_steps
                max_perp = rem if perp_lim < 0 else min(perp_lim, rem)
                e_cur, f_cur, used_r, converged = _artn_perp_relax(
                    work,
                    calc,
                    free_idx,
                    opt_mask,
                    d_hat,
                    e_cur=e_cur,
                    f_cur=f_cur,
                    cur_curv=cur_curv,
                    in_eigen_phase=in_eigen_phase,
                    fmax=fmax,
                    max_perp=max_perp,
                    max_step=max(push_step, eigen_step),
                    record_trajectory=record_trajectory,
                    snap_constraints=snap_constraints,
                    data=data,
                )
                n_steps += used_r

            if not converged:
                (
                    early_matched_hash,
                    early_angle_deg,
                    audit_candidate_hash,
                    should_stop,
                ) = _artn_check_ip_sps(
                    work.positions,
                    init_pos,
                    disp_mask,
                    cur_mode,
                    known_sps,
                    macro_iter=macro_iter,
                    ip_sps_interval=ip_sps_interval,
                    ip_sps_enabled=ip_sps_enabled,
                    neg_curv_streak=neg_curv_streak,
                    ip_sps_min_neg_steps=ip_sps_min_neg_steps,
                    cos_thresh=cos_thresh,
                    ip_sps_min_disp=ip_sps_min_disp,
                    ip_sps_mode_cos_min=ip_sps_mode_cos_min,
                    audit_no_ip_sps=audit_no_ip_sps,
                    audit_candidate_hash=audit_candidate_hash,
                    early_angle_deg=early_angle_deg,
                    atoms=work,
                )
                if should_stop:
                    break

            macro_iter += 1

        converged, cur_curv, cur_mode, final_atoms, traj = (
            _finalize_artn_saddle(
                work,
                calc,
                opt_mask,
                free_idx,
                e_cur=e_cur,
                f_cur=f_cur,
                cur_curv=cur_curv,
                cur_mode=cur_mode,
                converged=converged,
                fmax=float(fmax),
                lanczos_fd_step=float(lanczos_fd_step),
                lanczos_max_iter=int(lanczos_max_iter),
                lanczos_tol=float(lanczos_tol),
                snap_constraints=snap_constraints,
                data=data,
                record_trajectory=record_trajectory,
            )
        )

    return DimerRunResult(
        trajectory=traj,
        final_atoms=final_atoms,
        converged=bool(converged),
        eigenmode=cur_mode,
        curvature=float(cur_curv),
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
    """Dispatch saddle search to ase_dimer, lanczos, gpr_dimer, or artn."""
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
    if method == "artn":
        return call_artn_saddle(
            atoms=atoms,
            calc=calc,
            lanczos_max_iter=int(getattr(cfg, "lanczos_max_iter", 15)),
            lanczos_tol=float(getattr(cfg, "lanczos_tol", 1e-2)),
            lanczos_fd_step=float(getattr(cfg, "lanczos_fd_step", 1e-2)),
            artn_ninit=int(getattr(cfg, "artn_ninit", 3)),
            artn_push_step_size=float(getattr(cfg, "artn_push_step_size", 0.2)),
            artn_eigen_step_size=float(
                getattr(cfg, "artn_eigen_step_size", 0.2)
            ),
            artn_eigval_thr=float(getattr(cfg, "artn_eigval_thr", -0.05)),
            artn_nsmooth=int(getattr(cfg, "artn_nsmooth", 3)),
            artn_neigen=int(getattr(cfg, "artn_neigen", 1)),
            artn_nperp_limitation=list(
                getattr(cfg, "artn_nperp_limitation", [4, 8, 12, 16, -1])
            ),
            artn_nnewchance=int(getattr(cfg, "artn_nnewchance", 0)),
            artn_etot_diff_limit=float(
                getattr(cfg, "artn_etot_diff_limit", 0.0)
            ),
            **kwargs,
        )
    raise ValueError(
        f"Unknown saddle.method={method!r}. "
        "Choose 'ase_dimer', 'lanczos', 'gpr_dimer', or 'artn'."
    )
