"""Steady-state MKM solver, Campbell DRC/DSC, and hierarchical Bayesian UQ."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
import dataclasses as dc
import math
from typing import Any

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import qr as scipy_qr

__all__ = [
    "ElementaryStep",
    "MKMResult",
    "SensitivityResult",
    "VarianceDecompositionResult",
    "compute_campbell_drc_dsc",
    "hierarchical_bayesian_variance_decomposition",
    "solve_steady_state_mkm",
]


@dc.dataclass(frozen=True, slots=True)
class ElementaryStep:
    """One reversible elementary reaction step for mean-field MKM / DRC / UQ."""

    name: str
    reactants: dict[str, int]  # surface species stoichiometry (incl. "*")
    products: dict[str, int]
    k_fwd: float  # effective forward rate constant (1/s, incl. P_gas)
    k_rev: float  # effective reverse rate constant (1/s, incl. P_gas)
    gas_products: dict[str, int] = dc.field(default_factory=dict)
    reaction_class: str = "default"


@dc.dataclass(frozen=True, slots=True)
class MKMResult:
    """Steady-state solution of a mean-field microkinetic model."""

    coverages: dict[str, float]
    net_rates: dict[str, float]
    product_tofs: dict[str, float]
    selectivities: dict[str, float]
    max_residual: float
    converged: bool


@dc.dataclass(frozen=True, slots=True)
class SensitivityResult:
    """Campbell Degree of Rate Control (DRC) & Selectivity Control (DSC)."""

    target_product: str
    drc: dict[str, float]
    dsc: dict[str, float]
    base_tof: float
    base_selectivity: float


@dc.dataclass(frozen=True, slots=True)
class VarianceDecompositionResult:
    """Hierarchical Bayesian class- vs event-level variance UQ."""

    mean_log_tof: float
    var_log_tof_total: float
    var_log_tof_class: float
    var_log_tof_event: float
    mean_log_selectivity: float
    var_log_sel_total: float
    var_log_sel_class: float
    var_log_sel_event: float
    cancellation_ratio: (
        float  # Var(ln(TOF_A/TOF_B)) / (Var_A + Var_B); < 1 = cancels!
    )


def _eval_step_rates(
    theta: np.ndarray,
    steps: Sequence[ElementaryStep],
    sp_to_idx: dict[str, int],
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(net_step_rates, dtheta_dt)`` at coverage vector ``theta``."""
    t_pos = np.maximum(theta, 0.0)
    n_sp = len(theta)
    net = np.empty(len(steps), dtype=float)
    dtheta = np.zeros(n_sp, dtype=float)
    for k, st in enumerate(steps):
        rf = float(st.k_fwd)
        for sp, stoich in st.reactants.items():
            rf *= float(t_pos[sp_to_idx[sp]]) ** int(stoich)
        rr = float(st.k_rev)
        for sp, stoich in st.products.items():
            rr *= float(t_pos[sp_to_idx[sp]]) ** int(stoich)
        r_net = rf - rr
        net[k] = r_net
        for sp, stoich in st.reactants.items():
            dtheta[sp_to_idx[sp]] -= int(stoich) * r_net
        for sp, stoich in st.products.items():
            dtheta[sp_to_idx[sp]] += int(stoich) * r_net
    return net, dtheta


def _compile_mkm_stoichiometry(
    n_sp: int,
    steps: Sequence[ElementaryStep],
    sp_to_idx: dict[str, int],
) -> tuple[
    list[tuple[int, list[tuple[int, int]]]],
    list[tuple[int, list[tuple[int, int]]]],
    np.ndarray,
]:
    """Precompile reactant/product stoichiometry index tables and matrix."""
    n_st = len(steps)
    s_mat = np.zeros((n_st, n_sp), dtype=float)
    r_terms: list[tuple[int, list[tuple[int, int]]]] = []
    p_terms: list[tuple[int, list[tuple[int, int]]]] = []
    for k, st in enumerate(steps):
        rt: list[tuple[int, int]] = []
        for sp, stoich in st.reactants.items():
            idx = sp_to_idx[sp]
            c = int(stoich)
            if c > 0:
                rt.append((idx, c))
                s_mat[k, idx] -= float(c)
        pt: list[tuple[int, int]] = []
        for sp, stoich in st.products.items():
            idx = sp_to_idx[sp]
            c = int(stoich)
            if c > 0:
                pt.append((idx, c))
                s_mat[k, idx] += float(c)
        r_terms.append((k, rt))
        p_terms.append((k, pt))
    return r_terms, p_terms, s_mat


def _eval_rates_flux_and_jacobian(
    y: np.ndarray,
    kf: np.ndarray,
    kr: np.ndarray,
    r_terms: list[tuple[int, list[tuple[int, int]]]],
    p_terms: list[tuple[int, list[tuple[int, int]]]],
    s_mat: np.ndarray,
    *,
    need_jac: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Evaluate net rates, ``dtheta/dt``, Jacobian, and max elementary flux."""
    n_st = len(r_terms)
    n_sp = len(y)
    net = np.empty(n_st, dtype=float)
    jac = np.zeros((n_sp, n_sp), dtype=float) if need_jac else np.empty((0, 0))
    max_flux = 0.0
    for k, rt in r_terms:
        kfk = float(kf[k])
        rf = kfk
        for j, c in rt:
            rf *= float(y[j]) if c == 1 else float(y[j]) ** c
        krk = float(kr[k])
        pt = p_terms[k][1]
        rr = krk
        for j, c in pt:
            rr *= float(y[j]) if c == 1 else float(y[j]) ** c
        a_rf = abs(rf)
        a_rr = abs(rr)
        if a_rf > max_flux:
            max_flux = a_rf
        if a_rr > max_flux:
            max_flux = a_rr
        net[k] = rf - rr
        if need_jac:
            sk = s_mat[k]
            for idx_a, (j, c) in enumerate(rt):
                term = kfk * c * (1.0 if c == 1 else float(y[j]) ** (c - 1))
                for idx_b, (m, cm) in enumerate(rt):
                    if idx_b != idx_a:
                        term *= float(y[m]) if cm == 1 else float(y[m]) ** cm
                jac[:, j] += sk * term
            for idx_a, (j, c) in enumerate(pt):
                term = krk * c * (1.0 if c == 1 else float(y[j]) ** (c - 1))
                for idx_b, (m, cm) in enumerate(pt):
                    if idx_b != idx_a:
                        term *= float(y[m]) if cm == 1 else float(y[m]) ** cm
                jac[:, j] -= sk * term
    return net, net @ s_mat, jac, max_flux


def _eval_rates_and_jacobian(
    y: np.ndarray,
    kf: np.ndarray,
    kr: np.ndarray,
    r_terms: list[tuple[int, list[tuple[int, int]]]],
    p_terms: list[tuple[int, list[tuple[int, int]]]],
    s_mat: np.ndarray,
    *,
    need_jac: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate step net rates, ``dtheta/dt``, and exact analytic Jacobian."""
    net, dtheta, jac, _ = _eval_rates_flux_and_jacobian(
        y, kf, kr, r_terms, p_terms, s_mat, need_jac=need_jac
    )
    return net, dtheta, jac


def _extract_conservation_invariants(
    s_mat: np.ndarray,
    y0: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract orthonormal linear conservation basis ``W``, pivots, totals."""
    n_sp = len(y0)
    if s_mat.size == 0 or float(np.max(np.abs(s_mat))) == 0.0:
        return (
            np.eye(n_sp, dtype=float),
            np.arange(n_sp, dtype=int),
            y0.copy(),
        )
    _, sv, vt = np.linalg.svd(s_mat, full_matrices=True)
    tol_sv = 1e-12 * max(1.0, float(sv[0])) if sv.size > 0 else 1e-12
    rank = int(np.sum(sv > tol_sv))
    n_inv = n_sp - rank
    if n_inv <= 0:
        return (
            np.empty((0, n_sp), dtype=float),
            np.empty(0, dtype=int),
            np.empty(0, dtype=float),
        )
    w_mat = np.ascontiguousarray(vt[rank:], dtype=float)
    qr_res: Any = scipy_qr(w_mat, pivoting=True)
    piv = np.asarray(qr_res[-1][:n_inv], dtype=int)
    c_inv = w_mat @ y0
    return w_mat, piv, c_inv


def _solve_augmented_linear_step(
    inv_dt: float,
    y: np.ndarray,
    f_s: np.ndarray,
    j_s: np.ndarray,
    w_mat: np.ndarray,
    piv: np.ndarray,
    c_inv: np.ndarray,
) -> np.ndarray:
    """Solve conservation-augmented PTC/Newton step ``((I/dt) - J) dy = f``."""
    a_mat = -j_s.copy()
    if inv_dt > 0.0:
        a_mat[np.diag_indices_from(a_mat)] += inv_dt
    rhs = f_s.copy()
    if w_mat.shape[0] > 0:
        a_mat[piv, :] = w_mat
        rhs[piv] = c_inv - (w_mat @ y)
    return np.linalg.solve(a_mat, rhs)


def _mkm_is_converged(
    f_s: np.ndarray,
    max_flux_s: float,
    rate_scale: float,
    res_tol: float,
    y: np.ndarray,
    w_mat: np.ndarray,
    c_inv: np.ndarray,
    *,
    step_norm: float | None = None,
) -> bool:
    """Evaluate strict steady-state residual, invariant, and step criteria."""
    max_res = float(np.max(np.abs(f_s))) * rate_scale if f_s.size > 0 else 0.0
    max_flux = max_flux_s * rate_scale
    inv_err = (
        float(np.max(np.abs((w_mat @ y) - c_inv)))
        if w_mat.shape[0] > 0
        else 0.0
    )
    if inv_err > 1e-11:
        return False
    tol_eff = max(res_tol, 1e-12 * max_flux)
    if max_res > tol_eff:
        return False
    return not (step_norm is not None and step_norm > 1e-12)


def _run_newton_polish(
    y_init: np.ndarray,
    kfs: np.ndarray,
    krs: np.ndarray,
    rate_scale: float,
    res_tol: float,
    r_terms: list[tuple[int, list[tuple[int, int]]]],
    p_terms: list[tuple[int, list[tuple[int, int]]]],
    s_mat: np.ndarray,
    w_mat: np.ndarray,
    piv: np.ndarray,
    c_inv: np.ndarray,
    *,
    max_iter: int = 40,
) -> tuple[np.ndarray, bool]:
    """Damped pure Newton polish with exact linear invariant augmentation."""
    y = y_init.copy()
    for _ in range(max_iter):
        _, f_s, j_s, max_flux_s = _eval_rates_flux_and_jacobian(
            y, kfs, krs, r_terms, p_terms, s_mat, need_jac=True
        )
        inv_err = (
            float(np.max(np.abs((w_mat @ y) - c_inv)))
            if w_mat.shape[0] > 0
            else 0.0
        )
        merit_cur = float(np.max(np.abs(f_s))) + inv_err
        try:
            dy = _solve_augmented_linear_step(
                0.0, y, f_s, j_s, w_mat, piv, c_inv
            )
        except np.linalg.LinAlgError:
            return y, False
        if not np.all(np.isfinite(dy)):
            return y, False
        step_norm = float(np.max(np.abs(dy)))
        if _mkm_is_converged(
            f_s,
            max_flux_s,
            rate_scale,
            res_tol,
            y,
            w_mat,
            c_inv,
            step_norm=step_norm,
        ):
            y_fin = np.maximum(y + dy, 0.0)
            _, f_fin, _, mf_fin = _eval_rates_flux_and_jacobian(
                y_fin, kfs, krs, r_terms, p_terms, s_mat, need_jac=False
            )
            if _mkm_is_converged(
                f_fin, mf_fin, rate_scale, res_tol, y_fin, w_mat, c_inv
            ):
                return y_fin, True
            return y, True

        alpha = 1.0
        accepted = False
        for _ in range(24):
            y_cand = y + alpha * dy
            if bool(np.any(y_cand < -1e-13)):
                alpha *= 0.5
                continue
            y_cand = np.maximum(y_cand, 0.0)
            _, f_cand, _, _ = _eval_rates_flux_and_jacobian(
                y_cand, kfs, krs, r_terms, p_terms, s_mat, need_jac=False
            )
            inv_cand = (
                float(np.max(np.abs((w_mat @ y_cand) - c_inv)))
                if w_mat.shape[0] > 0
                else 0.0
            )
            merit_cand = float(np.max(np.abs(f_cand))) + inv_cand
            if merit_cand <= merit_cur * (1.0 - 1e-4 * alpha) + 1e-15:
                y = y_cand
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            return y, False

    _, f_end, _, mf_end = _eval_rates_flux_and_jacobian(
        y, kfs, krs, r_terms, p_terms, s_mat, need_jac=False
    )
    return y, _mkm_is_converged(
        f_end, mf_end, rate_scale, res_tol, y, w_mat, c_inv
    )


def _run_ptc_phase(
    y0: np.ndarray,
    kfs: np.ndarray,
    krs: np.ndarray,
    rate_scale: float,
    res_tol: float,
    r_terms: list[tuple[int, list[tuple[int, int]]]],
    p_terms: list[tuple[int, list[tuple[int, int]]]],
    s_mat: np.ndarray,
    w_mat: np.ndarray,
    piv: np.ndarray,
    c_inv: np.ndarray,
) -> tuple[np.ndarray, bool]:
    """Run dimensionless conservation-augmented analytic-Jacobian PTC."""
    y = y0.copy()
    dt = 1e-2
    for it in range(800):
        _, f_s, j_s, max_flux_s = _eval_rates_flux_and_jacobian(
            y, kfs, krs, r_terms, p_terms, s_mat, need_jac=True
        )
        res_dim = float(np.max(np.abs(f_s)))
        if (
            it >= 8
            and dt >= 1e5
            and res_dim < 1e-4
            and (it % 15 == 0 or res_dim < 1e-8)
        ):
            y_pol, pol_ok = _run_newton_polish(
                y,
                kfs,
                krs,
                rate_scale,
                res_tol,
                r_terms,
                p_terms,
                s_mat,
                w_mat,
                piv,
                c_inv,
            )
            if pol_ok:
                return y_pol, True
        try:
            dy = _solve_augmented_linear_step(
                1.0 / dt, y, f_s, j_s, w_mat, piv, c_inv
            )
        except np.linalg.LinAlgError:
            dt *= 0.25
            if dt < 1e-18:
                break
            continue
        if not np.all(np.isfinite(dy)):
            dt *= 0.5
            if dt < 1e-18:
                break
            continue
        step_norm = float(np.max(np.abs(dy)))
        if it > 3 and _mkm_is_converged(
            f_s,
            max_flux_s,
            rate_scale,
            res_tol,
            y,
            w_mat,
            c_inv,
            step_norm=step_norm,
        ):
            y_pol, pol_ok = _run_newton_polish(
                y,
                kfs,
                krs,
                rate_scale,
                res_tol,
                r_terms,
                p_terms,
                s_mat,
                w_mat,
                piv,
                c_inv,
                max_iter=10,
            )
            return (y_pol, True) if pol_ok else (y, True)
        y_cand = y + dy
        if bool(np.any(y_cand < -1e-13)) or step_norm > 0.25:
            dt *= 0.5
            if dt < 1e-18:
                break
            continue
        y = np.maximum(y_cand, 0.0)
        dt = min(dt * 1.8, 1e24)

    y_pol, pol_ok = _run_newton_polish(
        y,
        kfs,
        krs,
        rate_scale,
        res_tol,
        r_terms,
        p_terms,
        s_mat,
        w_mat,
        piv,
        c_inv,
    )
    return (y_pol, True) if pol_ok else (y, False)


def _run_bdf_fallback(
    y_init: np.ndarray,
    kfs: np.ndarray,
    krs: np.ndarray,
    rate_scale: float,
    res_tol: float,
    r_terms: list[tuple[int, list[tuple[int, int]]]],
    p_terms: list[tuple[int, list[tuple[int, int]]]],
    s_mat: np.ndarray,
    w_mat: np.ndarray,
    piv: np.ndarray,
    c_inv: np.ndarray,
    *,
    t_max: float,
    rtol: float,
    atol: float,
) -> tuple[np.ndarray, bool]:
    """Bounded dimensionless analytic-Jacobian stiff BDF fallback."""
    max_nfev = 6000
    nfev_counter = [0]

    def _rhs(_t: float, vec: np.ndarray) -> np.ndarray:
        nfev_counter[0] += 1
        if nfev_counter[0] > max_nfev:
            raise StopIteration
        _, d_vec, _ = _eval_rates_and_jacobian(
            vec, kfs, krs, r_terms, p_terms, s_mat, need_jac=False
        )
        return d_vec

    def _jac(_t: float, vec: np.ndarray) -> np.ndarray:
        _, _, j_mat = _eval_rates_and_jacobian(
            vec, kfs, krs, r_terms, p_terms, s_mat, need_jac=True
        )
        return j_mat

    y_cur = y_init.copy()
    tau_limit = max(1e-12, float(t_max) * rate_scale)
    tau_cur = 0.0
    horizons: list[float] = []
    h_val = 1e2
    while h_val < tau_limit:
        horizons.append(h_val)
        h_val *= 1e3
    horizons.append(tau_limit)
    sol_ok = True
    for tau_end in horizons:
        _, r_now, _, mf_now = _eval_rates_flux_and_jacobian(
            y_cur, kfs, krs, r_terms, p_terms, s_mat, need_jac=False
        )
        if _mkm_is_converged(
            r_now, mf_now, rate_scale, res_tol, y_cur, w_mat, c_inv
        ):
            return y_cur, True
        try:
            sol = solve_ivp(
                _rhs,
                (tau_cur, tau_end),
                y_cur,
                method="BDF",
                jac=_jac,
                rtol=max(1e-9, float(rtol)),
                atol=max(1e-13, float(atol)),
            )
            sol_ok = bool(sol.success)
            if sol.y.shape[1] > 0:
                y_cur = np.maximum(sol.y[:, -1], 0.0)
        except StopIteration:
            sol_ok = False
            break
        tau_cur = tau_end
        y_pol, pol_ok = _run_newton_polish(
            y_cur,
            kfs,
            krs,
            rate_scale,
            res_tol,
            r_terms,
            p_terms,
            s_mat,
            w_mat,
            piv,
            c_inv,
            max_iter=20,
        )
        if pol_ok:
            return y_pol, True

    y_pol, pol_ok = _run_newton_polish(
        y_cur,
        kfs,
        krs,
        rate_scale,
        res_tol,
        r_terms,
        p_terms,
        s_mat,
        w_mat,
        piv,
        c_inv,
    )
    if pol_ok:
        return y_pol, True
    return y_cur, sol_ok


def _solve_mkm_ptc_and_bdf(
    y0: np.ndarray,
    kf: np.ndarray,
    kr: np.ndarray,
    r_terms: list[tuple[int, list[tuple[int, int]]]],
    p_terms: list[tuple[int, list[tuple[int, int]]]],
    s_mat: np.ndarray,
    w_mat: np.ndarray,
    piv: np.ndarray,
    c_inv: np.ndarray,
    *,
    t_max: float,
    rtol: float,
    atol: float,
) -> tuple[np.ndarray, bool]:
    """Solve steady-state coverages via dimensionless PTC with BDF fallback."""
    if w_mat.shape[0] >= len(y0):
        return y0.copy(), True
    max_rate = float(np.max(np.maximum(kf, kr))) if len(kf) > 0 else 0.0
    if max_rate <= 0.0:
        return y0.copy(), True
    rate_scale = max(1e-300, max_rate)
    kfs = kf / rate_scale
    krs = kr / rate_scale
    res_tol = max(1e-11, float(atol) * 100.0)

    y, ptc_ok = _run_ptc_phase(
        y0,
        kfs,
        krs,
        rate_scale,
        res_tol,
        r_terms,
        p_terms,
        s_mat,
        w_mat,
        piv,
        c_inv,
    )
    if ptc_ok:
        return y, True
    return _run_bdf_fallback(
        y,
        kfs,
        krs,
        rate_scale,
        res_tol,
        r_terms,
        p_terms,
        s_mat,
        w_mat,
        piv,
        c_inv,
        t_max=t_max,
        rtol=rtol,
        atol=atol,
    )


def solve_steady_state_mkm(
    species: Sequence[str],
    steps: Sequence[ElementaryStep],
    *,
    initial_coverages: dict[str, float] | None = None,
    t_max: float = 1e8,
    rtol: float = 1e-10,
    atol: float = 1e-13,
) -> MKMResult:
    """Solve mean-field steady-state coverages via analytic-Jacobian PTC/BDF."""
    sp_list = list(species)
    n_sp = len(sp_list)
    if n_sp == 0:
        raise ValueError("species list must not be empty.")
    sp_to_idx = {s: i for i, s in enumerate(sp_list)}

    y0 = np.zeros(n_sp, dtype=float)
    if initial_coverages:
        for s, val in initial_coverages.items():
            if s in sp_to_idx:
                y0[sp_to_idx[s]] = max(0.0, float(val))
    if float(np.sum(y0)) <= 0.0:
        if "*" in sp_to_idx:
            y0[sp_to_idx["*"]] = 1.0
        else:
            y0[:] = 1.0 / float(n_sp)

    r_terms, p_terms, s_mat = _compile_mkm_stoichiometry(n_sp, steps, sp_to_idx)
    w_mat, piv, c_inv = _extract_conservation_invariants(s_mat, y0)
    kf = np.array([float(st.k_fwd) for st in steps], dtype=float)
    kr = np.array([float(st.k_rev) for st in steps], dtype=float)
    y_ss, sol_ok = _solve_mkm_ptc_and_bdf(
        y0,
        kf,
        kr,
        r_terms,
        p_terms,
        s_mat,
        w_mat,
        piv,
        c_inv,
        t_max=float(t_max),
        rtol=float(rtol),
        atol=float(atol),
    )

    net_arr, resid, _, max_active_flux = _eval_rates_flux_and_jacobian(
        y_ss, kf, kr, r_terms, p_terms, s_mat, need_jac=False
    )
    cov_map = {s: float(y_ss[i]) for i, s in enumerate(sp_list)}
    rate_map = {st.name: float(net_arr[i]) for i, st in enumerate(steps)}

    prod_tofs: dict[str, float] = {}
    for i, st in enumerate(steps):
        for gp, stoich in st.gas_products.items():
            prod_tofs[gp] = prod_tofs.get(gp, 0.0) + int(stoich) * float(
                net_arr[i]
            )
    pos_sum = sum(max(0.0, v) for v in prod_tofs.values())
    selectivities = {
        gp: (max(0.0, v) / pos_sum if pos_sum > 0.0 else 0.0)
        for gp, v in prod_tofs.items()
    }
    max_res = float(np.max(np.abs(resid))) if resid.size > 0 else 0.0
    inv_err = (
        float(np.max(np.abs((w_mat @ y_ss) - c_inv)))
        if w_mat.shape[0] > 0
        else 0.0
    )
    conv_tol = max(1e-6, 1e-10 * max_active_flux)
    return MKMResult(
        coverages=cov_map,
        net_rates=rate_map,
        product_tofs=prod_tofs,
        selectivities=selectivities,
        max_residual=max_res,
        converged=bool(sol_ok and inv_err < 1e-6 and max_res <= conv_tol),
    )


def compute_campbell_drc_dsc(
    species: Sequence[str],
    steps: Sequence[ElementaryStep],
    target_product: str,
    *,
    rel_step: float = 1e-3,
    t_max: float = 1e8,
) -> SensitivityResult:
    """Compute Campbell DRC (``X_RC``) and Stegelmann DSC (``X_SC``).

    Perturbs each step's transition-state energy uniformly (scaling BOTH
    ``k_fwd`` and ``k_rev`` by ``exp(+-delta)`` at fixed ``K_eq``) using
    exact central finite differences seeded from the converged base state
    (Common-Random-Number / warm-start equivalent for zero solver noise).
    """
    base = solve_steady_state_mkm(species, steps, t_max=t_max)
    tof0 = float(base.product_tofs.get(target_product, 0.0))
    sel0 = float(base.selectivities.get(target_product, 0.0))
    eps = max(1e-6, float(rel_step))
    scale_p = math.exp(eps)
    scale_m = math.exp(-eps)

    drc: dict[str, float] = {}
    dsc: dict[str, float] = {}
    for idx, st in enumerate(steps):
        steps_p = list(steps)
        steps_m = list(steps)
        steps_p[idx] = dc.replace(
            st, k_fwd=st.k_fwd * scale_p, k_rev=st.k_rev * scale_p
        )
        steps_m[idx] = dc.replace(
            st, k_fwd=st.k_fwd * scale_m, k_rev=st.k_rev * scale_m
        )
        res_p = solve_steady_state_mkm(
            species, steps_p, initial_coverages=base.coverages, t_max=t_max
        )
        res_m = solve_steady_state_mkm(
            species, steps_m, initial_coverages=base.coverages, t_max=t_max
        )
        tp = float(res_p.product_tofs.get(target_product, 0.0))
        tm = float(res_m.product_tofs.get(target_product, 0.0))
        if tp > 0.0 and tm > 0.0:
            drc[st.name] = float((math.log(tp) - math.log(tm)) / (2.0 * eps))
        else:
            drc[st.name] = 0.0

        sp = float(res_p.selectivities.get(target_product, 0.0))
        sm = float(res_m.selectivities.get(target_product, 0.0))
        if sp > 0.0 and sm > 0.0:
            dsc[st.name] = float((math.log(sp) - math.log(sm)) / (2.0 * eps))
        else:
            dsc[st.name] = 0.0

    return SensitivityResult(
        target_product=target_product,
        drc=drc,
        dsc=dsc,
        base_tof=tof0,
        base_selectivity=sel0,
    )


def _safe_eval_mkm_pair(
    sp_list: Sequence[str],
    cur_steps: Sequence[ElementaryStep],
    prod_a: str,
    prod_b: str,
    t_max: float,
) -> tuple[float, float, bool]:
    """Evaluate one perturbed MKM draw safely without aborting batch workers."""
    try:
        res = solve_steady_state_mkm(sp_list, cur_steps, t_max=t_max)
    except Exception:
        return 0.0, 0.0, False
    ta = float(res.product_tofs.get(prod_a, 0.0))
    tb = float(res.product_tofs.get(prod_b, 0.0))
    ok = bool(
        res.converged
        and math.isfinite(ta)
        and math.isfinite(tb)
        and ta > 0.0
        and tb > 0.0
    )
    return ta, tb, ok


def _eval_mkm_pair_batch(
    task: tuple[
        list[str],
        list[ElementaryStep],
        str,
        str,
        list[list[float]],
        float,
    ],
) -> list[tuple[float, float, bool]]:
    """Worker batch helper for parallel hierarchical Bayesian UQ."""
    sp_list, base_steps, prod_a, prod_b, factor_rows, t_max = task
    out: list[tuple[float, float, bool]] = []
    for factors in factor_rows:
        perturbed = [
            dc.replace(
                st,
                k_fwd=st.k_fwd * fac,
                k_rev=st.k_rev * fac,
            )
            for st, fac in zip(base_steps, factors, strict=True)
        ]
        out.append(
            _safe_eval_mkm_pair(sp_list, perturbed, prod_a, prod_b, t_max)
        )
    return out


def _decompose_anova(mat: np.ndarray) -> tuple[float, float, float, float]:
    """Unbiased random-effects one-way ANOVA variance decomposition."""
    valid_flat = mat[np.isfinite(mat)]
    if valid_flat.size == 0:
        return math.log(1e-300), 0.0, 0.0, 0.0
    grand_mean = float(np.mean(valid_flat))
    var_tot = float(np.var(valid_flat, ddof=1)) if valid_flat.size >= 2 else 0.0

    row_counts: list[int] = []
    row_means: list[float] = []
    row_vars: list[float] = []
    for row in mat:
        vals = row[np.isfinite(row)]
        if vals.size >= 2:
            row_counts.append(int(vals.size))
            row_means.append(float(np.mean(vals)))
            row_vars.append(float(np.var(vals, ddof=1)))
    if not row_vars:
        return grand_mean, var_tot, 0.0, 0.0

    n_arr = np.asarray(row_counts, dtype=float)
    m_arr = np.asarray(row_means, dtype=float)
    v_arr = np.asarray(row_vars, dtype=float)
    # Pooled unbiased within-class variance MS_within
    dof_w = float(np.sum(n_arr - 1.0))
    var_event = (
        float(np.sum((n_arr - 1.0) * v_arr) / dof_w)
        if dof_w > 0.0
        else float(np.mean(v_arr))
    )
    k_grp = len(row_counts)
    if k_grp < 2:
        return grand_mean, var_tot, 0.0, var_event
    n_tot = float(np.sum(n_arr))
    m_bar = float(np.sum(n_arr * m_arr) / n_tot)
    ss_between = float(np.sum(n_arr * ((m_arr - m_bar) ** 2)))
    ms_between = ss_between / float(k_grp - 1)
    n0 = (n_tot - float(np.sum(n_arr * n_arr)) / n_tot) / float(k_grp - 1)
    var_class = max(0.0, (ms_between - var_event) / max(n0, 1e-12))
    return grand_mean, var_tot, float(var_class), float(var_event)


def hierarchical_bayesian_variance_decomposition(
    species: Sequence[str],
    steps: Sequence[ElementaryStep],
    *,
    product_a: str,
    product_b: str,
    temperature: float,
    sigma_class_ev: float = 0.15,
    sigma_event_ev: float = 0.05,
    n_class_draws: int = 16,
    n_event_draws: int = 8,
    seed: int = 42,
    evaluator: Callable[[Sequence[ElementaryStep]], tuple[float, float]]
    | None = None,
    workers: int = 1,
    t_max: float = 1e8,
) -> VarianceDecompositionResult:
    """Hierarchical Bayesian class- vs event-level UQ & cancellation.

    Decomposes ``Var(Y) = Var_c(E[Y|d_c]) + E_c[Var_e(Y|d_c)]`` via unbiased
    random-effects ANOVA for both ``ln(TOF_A)`` and ``ln(TOF_A / TOF_B)``,
    excluding non-converged or zero-TOF draws from distorting log-variance.
    """
    from ase.units import kB

    rng = np.random.default_rng(seed)
    kbt = max(1e-6, float(kB) * float(temperature))
    classes = sorted({st.reaction_class for st in steps})
    sp_list = list(species)
    step_list = list(steps)
    eff_tmax = float(t_max)

    def _default_eval(
        cur_steps: Sequence[ElementaryStep],
    ) -> tuple[float, float, bool]:
        return _safe_eval_mkm_pair(
            sp_list, cur_steps, product_a, product_b, eff_tmax
        )

    nc = max(2, int(n_class_draws))
    ne = max(2, int(n_event_draws))

    # Pre-generate all deterministic draws in canonical (i_c, i_e) order so
    # serial and multi-worker runs produce bit-for-bit identical statistics.
    all_factors: list[list[float]] = []
    for _ in range(nc):
        c_shift = {
            c: float(rng.normal(0.0, float(sigma_class_ev))) for c in classes
        }
        for _ in range(ne):
            row: list[float] = []
            for st in step_list:
                d_ea = c_shift[st.reaction_class] + float(
                    rng.normal(0.0, float(sigma_event_ev))
                )
                row.append(math.exp(max(-50.0, min(50.0, -d_ea / kbt))))
            all_factors.append(row)

    n_workers = max(1, int(workers))
    triples: list[tuple[float, float, bool]] = []
    if evaluator is None and n_workers > 1 and len(all_factors) >= 2:
        n_procs = min(n_workers, len(all_factors))
        chunk = max(1, math.ceil(len(all_factors) / n_procs))
        batches = [
            (
                sp_list,
                step_list,
                product_a,
                product_b,
                all_factors[i : i + chunk],
                eff_tmax,
            )
            for i in range(0, len(all_factors), chunk)
        ]
        with ProcessPoolExecutor(max_workers=n_procs) as pool:
            for batch_res in pool.map(_eval_mkm_pair_batch, batches):
                triples.extend(batch_res)
    else:
        for factors in all_factors:
            perturbed = [
                dc.replace(
                    st,
                    k_fwd=st.k_fwd * fac,
                    k_rev=st.k_rev * fac,
                )
                for st, fac in zip(step_list, factors, strict=True)
            ]
            if evaluator is None:
                triples.append(_default_eval(perturbed))
            else:
                ta, tb = evaluator(perturbed)
                ta_f, tb_f = float(ta), float(tb)
                ok = bool(
                    math.isfinite(ta_f)
                    and math.isfinite(tb_f)
                    and ta_f > 0.0
                    and tb_f > 0.0
                )
                triples.append((ta_f, tb_f, ok))

    log_a = np.full((nc, ne), np.nan, dtype=float)
    log_b = np.full((nc, ne), np.nan, dtype=float)
    log_sel = np.full((nc, ne), np.nan, dtype=float)
    for idx, (ta, tb, ok) in enumerate(triples):
        if not ok:
            continue
        i_c, i_e = divmod(idx, ne)
        la = math.log(ta)
        lb = math.log(tb)
        log_a[i_c, i_e] = la
        log_b[i_c, i_e] = lb
        log_sel[i_c, i_e] = la - lb

    m_a, v_a_tot, v_a_cls, v_a_ev = _decompose_anova(log_a)
    _, v_b_tot, _, _ = _decompose_anova(log_b)
    m_s, v_s_tot, v_s_cls, v_s_ev = _decompose_anova(log_sel)
    denom = v_a_tot + v_b_tot
    cancel_ratio = float(v_s_tot / denom) if denom > 1e-30 else 1.0

    return VarianceDecompositionResult(
        mean_log_tof=m_a,
        var_log_tof_total=v_a_tot,
        var_log_tof_class=v_a_cls,
        var_log_tof_event=v_a_ev,
        mean_log_selectivity=m_s,
        var_log_sel_total=v_s_tot,
        var_log_sel_class=v_s_cls,
        var_log_sel_event=v_s_ev,
        cancellation_ratio=cancel_ratio,
    )
