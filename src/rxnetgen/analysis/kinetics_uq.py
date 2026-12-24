"""Steady-state MKM solver, Campbell DRC/DSC, and hierarchical Bayesian UQ."""

from __future__ import annotations

from collections.abc import Callable, Sequence
import dataclasses as dc
import math

import numpy as np
from scipy.integrate import solve_ivp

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


def solve_steady_state_mkm(
    species: Sequence[str],
    steps: Sequence[ElementaryStep],
    *,
    initial_coverages: dict[str, float] | None = None,
    t_max: float = 1e8,
    rtol: float = 1e-10,
    atol: float = 1e-13,
) -> MKMResult:
    """Solve mean-field steady-state coverages via stiff BDF/Radau."""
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
    else:
        y0 /= float(np.sum(y0))

    def _rhs(_t: float, y: np.ndarray) -> np.ndarray:
        _, dt = _eval_step_rates(y, steps, sp_to_idx)
        return dt

    # Progressive stiff integration with early steady-state termination so
    # extreme rate ratios (e.g. Monte Carlo UQ draws) converge in < 1 ms.
    y_cur = y0.copy()
    t_cur = 0.0
    t_limit = float(t_max)
    horizons = [h for h in (1e-4, 1e-2, 1.0, 1e2, 1e5) if h < t_limit]
    horizons.append(t_limit)
    sol_ok = True
    for t_end in horizons:
        _, r_now = _eval_step_rates(y_cur, steps, sp_to_idx)
        if float(np.max(np.abs(r_now))) < 1e-11:
            break
        sol = solve_ivp(
            _rhs,
            (t_cur, t_end),
            y_cur,
            method="BDF",
            rtol=float(rtol),
            atol=float(atol),
        )
        sol_ok = bool(sol.success)
        if sol.y.shape[1] > 0:
            y_cur = np.maximum(sol.y[:, -1], 0.0)
            s_c = float(np.sum(y_cur))
            if s_c > 0.0:
                y_cur /= s_c
        t_cur = t_end

    y_ss = y_cur
    net_arr, resid = _eval_step_rates(y_ss, steps, sp_to_idx)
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
    return MKMResult(
        coverages=cov_map,
        net_rates=rate_map,
        product_tofs=prod_tofs,
        selectivities=selectivities,
        max_residual=max_res,
        converged=bool(sol_ok and max_res < 1e-4),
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
) -> VarianceDecompositionResult:
    """Hierarchical Bayesian class- vs event-level UQ & cancellation.

    Decomposes ``Var(Y) = Var_c(E[Y|d_c]) + E_c[Var_e(Y|d_c)]``
    via the Law of Total Variance for both ``ln(TOF_A)`` and
    ``ln(TOF_A / TOF_B)``, and reports the selectivity-ratio cancellation
    metric ``Var(ln(TOF_A/TOF_B)) / (Var(ln TOF_A) + Var(ln TOF_B))``.
    """
    from ase.units import kB

    rng = np.random.default_rng(seed)
    kbt = max(1e-6, float(kB) * float(temperature))
    classes = sorted({st.reaction_class for st in steps})

    def _default_eval(
        cur_steps: Sequence[ElementaryStep],
    ) -> tuple[float, float]:
        res = solve_steady_state_mkm(species, cur_steps)
        return (
            max(1e-300, float(res.product_tofs.get(product_a, 1e-300))),
            max(1e-300, float(res.product_tofs.get(product_b, 1e-300))),
        )

    eval_fn = _default_eval if evaluator is None else evaluator
    nc = max(2, int(n_class_draws))
    ne = max(2, int(n_event_draws))

    log_a = np.empty((nc, ne), dtype=float)
    log_b = np.empty((nc, ne), dtype=float)
    log_sel = np.empty((nc, ne), dtype=float)

    for i_c in range(nc):
        c_shift = {
            c: float(rng.normal(0.0, float(sigma_class_ev))) for c in classes
        }
        for i_e in range(ne):
            perturbed: list[ElementaryStep] = []
            for st in steps:
                d_ea = c_shift[st.reaction_class] + float(
                    rng.normal(0.0, float(sigma_event_ev))
                )
                fac = math.exp(max(-50.0, min(50.0, -d_ea / kbt)))
                perturbed.append(
                    dc.replace(
                        st,
                        k_fwd=st.k_fwd * fac,
                        k_rev=st.k_rev * fac,
                    )
                )
            ta, tb = eval_fn(perturbed)
            la = math.log(max(ta, 1e-300))
            lb = math.log(max(tb, 1e-300))
            log_a[i_c, i_e] = la
            log_b[i_c, i_e] = lb
            log_sel[i_c, i_e] = la - lb

    def _decompose(mat: np.ndarray) -> tuple[float, float, float, float]:
        cond_means = np.mean(mat, axis=1)
        cond_vars = np.var(mat, axis=1, ddof=1)
        var_class = float(np.var(cond_means, ddof=1))
        var_event = float(np.mean(cond_vars))
        var_tot = float(np.var(mat, ddof=1))
        return float(np.mean(mat)), var_tot, var_class, var_event

    m_a, v_a_tot, v_a_cls, v_a_ev = _decompose(log_a)
    _, v_b_tot, _, _ = _decompose(log_b)
    m_s, v_s_tot, v_s_cls, v_s_ev = _decompose(log_sel)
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
