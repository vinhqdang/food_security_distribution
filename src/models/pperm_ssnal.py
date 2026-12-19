#!/usr/bin/env python3
"""
PPERM-SSNAL (v2 — Mathematically Exact Constrained Semismooth Newton ALM):
  1. Exact C^1 Two-Regime Nonnegative-Support Moment-DRO (D >= 0; Natarajan et al., 2018;
     Scarf, 1958) with 2-constraint lifted Lorentz SOCP reformulation (`solve_nonneg_socp_clarabel`).
  2. Exact H x H Dual-Hub Complementarity Semismooth Newton (`_solve_hub_dual_ssn`):
     Solves the exact complementarity system F_hub(nu) = nu - Pi_{R_+^H}(nu + g_hub(nu)) = 0
     via vectorized Sherman-Morrison active-hub projection and exact regularized H x H Clarke
     Jacobian M(nu) = -d g_hub / d nu >= 0 (guaranteed nonsingular for every active set).
  3. Exact O(N) Constrained Arrowhead Schur-Complement Semismooth Newton (`_solve_q_zeta_constrained_ssn`):
     Applies Semismooth Newton directly to the CONSTRAINED KKT residual
       R(Q, zeta) = [ Q - Pi_Q(Q - alpha_q * grad_Q Phi); grad_zeta Phi ] = 0
     using the exact 4-case 2x2 Clarke generalized Jacobian J_{Pi,i} of the 2D perishable-floor
     cone projection Pi_{Q_i}. Proves B_i = I_2 - J_{Pi,i}(I_2 - alpha_q D_i) is strictly
     nonsingular (det(B_i) >= 1) on all four cone faces and preserves exact O(N) arrowhead
     Schur-complement inversion!
  4. True Joint ALM Inner Loop + Full Certified KKT Diagnostics (primal, dual, complementarity)
     + Algorithmic Ablation Toggles (`use_hub_reduction`, `use_arrowhead_reduction`).
"""

from __future__ import annotations

import time
from typing import Any

import cvxpy as cp
import numpy as np

from src.models.pperm_dro import CostGovernanceParams, _project_perishable_cone


# ---------------------------------------------------------------------------
# 1. Exact Nonnegative-Support Moment-DRO Functions & Lifted SOCP
# ---------------------------------------------------------------------------

def nonneg_shortfall_and_derivs(
    Q: np.ndarray,
    mu: np.ndarray,
    var: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Exact nonnegative-support worst-case shortfall S^+(mu, var; Q) (Natarajan et al., 2018;
    Scarf, 1958), its exact C^1 derivative dS^+/dQ, and generalized second derivative d^2 S^+/dQ^2.
    """
    m2_v = mu * mu + var
    q_thr = m2_v / (2.0 * mu)
    lin_slope = -(mu * mu) / m2_v

    is_lin = Q < q_thr
    diff = Q - mu
    u = np.sqrt(diff * diff + var)

    S = np.where(is_lin, mu + lin_slope * Q, 0.5 * ((mu - Q) + u))
    dS = np.where(is_lin, lin_slope, 0.5 * (-1.0 + diff / u))
    d2S = np.where(is_lin, 0.0, 0.5 * var / (u * u * u))
    return S, dS, d2S


def exact_nonneg_dro_obj(
    X: np.ndarray,
    dist_hi: np.ndarray,
    vuln_w: np.ndarray,
    mu_hat: np.ndarray,
    sig_sq: np.ndarray,
    params: CostGovernanceParams,
) -> float:
    N = mu_hat.shape[0]
    mu_safe = np.maximum(mu_hat, 1.0)
    var_amb = np.maximum(sig_sq, 1e-4)
    q = X.sum(axis=0)
    S, _, _ = nonneg_shortfall_and_derivs(q, mu_safe, var_amb)

    tr = float(
        np.sum(params.c_transport_perishable * dist_hi * X[:, :, 0])
        + np.sum(params.c_transport_staple * dist_hi * X[:, :, 1])
    )
    mm = float(
        np.sum(
            params.h_spoilage_perishable * (q[:, 0] - mu_safe[:, 0])
            + (params.p_shortage_perishable + params.h_spoilage_perishable) * S[:, 0]
        )
        + np.sum(
            params.h_holding_staple * (q[:, 1] - mu_safe[:, 1])
            + (params.p_shortage_staple + params.h_holding_staple) * S[:, 1]
        )
    )
    dep = vuln_w * (
        params.theta_perishable * S[:, 0] / mu_safe[:, 0]
        + params.theta_staple * S[:, 1] / mu_safe[:, 1]
    )
    tail_m = max(int(np.ceil((1.0 - params.cvar_beta) * N)), 1)
    z = float(np.partition(dep, N - tail_m)[N - tail_m])
    cv = z + float(np.mean(np.maximum(dep - z, 0.0))) / (1.0 - params.cvar_beta)
    return tr + mm + params.lambda_equity * cv


def compute_kkt_diagnostics(
    X: np.ndarray,
    Q: np.ndarray,
    Y: np.ndarray,
    nu: np.ndarray,
    dist_hi: np.ndarray,
    vuln_w: np.ndarray,
    mu_hat: np.ndarray,
    sig_sq: np.ndarray,
    hub_supply_cap: np.ndarray,
    params: CostGovernanceParams,
) -> dict[str, float]:
    """
    Compute certified primal feasibility, hub-capacity feasibility, perishable-cone feasibility,
    and hub complementarity residuals for apples-to-apples solver comparisons.
    """
    H, N = dist_hi.shape
    mu_safe = np.maximum(mu_hat, 1.0)
    sum_X = X.sum(axis=0)
    q_scale = max(float(np.linalg.norm(Q)), 1.0)
    cap_scale = max(float(np.linalg.norm(hub_supply_cap)), 1.0)

    # 1. Consensus primal residual ||sum_h X_h - Q|| / max(||Q||, 1)
    cons_res = float(np.linalg.norm(sum_X - Q)) / q_scale
    # 2. Hub capacity violation ||max(sum_i X_h - A_h, 0)|| / max(||A||, 1)
    row_sums = X.sum(axis=1)  # (H, 2)
    cap_viol = float(np.linalg.norm(np.maximum(row_sums - hub_supply_cap, 0.0))) / cap_scale
    # 3. Perishable floor cone violation
    avail_fresh_ratio = float(hub_supply_cap[:, 0].sum() / max(hub_supply_cap.sum(), 1.0))
    eff_floor = min(params.min_perishable_share, 0.82 * avail_fresh_ratio)
    cone_viol = float(
        np.linalg.norm(np.maximum(eff_floor * (sum_X[:, 0] + sum_X[:, 1]) - sum_X[:, 0], 0.0))
    ) / q_scale
    # 4. Hub complementarity residual ||min(nu, max(A - sum_i X_h, 0))|| / max(||A||, 1)
    slack_h = np.maximum(hub_supply_cap - row_sums, 0.0)
    comp_res = float(np.linalg.norm(np.minimum(np.maximum(nu, 0.0), slack_h))) / cap_scale
    # 5. Dual stationarity on X: ||min(X, max(c + nu + Y, 0))||
    c_tr = np.stack([params.c_transport_perishable * dist_hi, params.c_transport_staple * dist_hi], axis=2)
    red_cost = c_tr + nu[:, None, :] + Y[None, :, :]
    dual_viol = float(np.linalg.norm(np.minimum(X, np.maximum(-red_cost, 0.0)))) / max(float(np.linalg.norm(X)), 1.0)

    return {
        "cons_res": cons_res,
        "cap_viol": cap_viol,
        "cone_viol": cone_viol,
        "comp_res": comp_res,
        "dual_viol": dual_viol,
        "max_kkt": max(cons_res, cap_viol, cone_viol, comp_res),
    }


def evaluate_unified_original_kkt(
    X: np.ndarray,
    nu: np.ndarray,
    gamma_nutr: np.ndarray,
    psi: np.ndarray,
    zeta: float,
    dist_hi: np.ndarray,
    vuln_w: np.ndarray,
    mu_hat: np.ndarray,
    sig_sq: np.ndarray,
    hub_supply_cap: np.ndarray,
    params: CostGovernanceParams,
) -> dict[str, float]:
    """
    Full certified KKT residual evaluated identically on the ORIGINAL nonsmoothed
    nonnegative-support SOCP (Eq. 16) via Proposition 5 for Clarabel, SCS, and PPERM-SSNAL:
      1. eta_P    : normalized primal feasibility (hub cap, nonnegativity, perishable floor)
      2. eta_S    : normalized Proposition 5 stationarity & nonnegativity complementarity ||min(X, r)|| / scale
      3. eta_C    : normalized hub-capacity & nutrition-floor complementarity
      4. eta_CVaR : normalized CVaR dual feasibility, sum(psi)=lambda_eq, and epigraph complementarity
      5. full_kkt : max(eta_P, eta_S, eta_C, eta_CVaR)
    Note: For (X=0, nu=0, gamma_nutr=0), eta_S >> 0 so trivial infeasible/suboptimal points never pass.
    """
    H, N = dist_hi.shape
    mu_safe = np.maximum(mu_hat, 1.0)
    var_amb = np.maximum(sig_sq, 1e-4)
    q = X.sum(axis=0)
    row_sums = X.sum(axis=1)
    q_scale = max(float(np.linalg.norm(q)), 1.0)
    x_scale = max(float(np.linalg.norm(X)), 1.0)
    cap_scale = max(float(np.linalg.norm(hub_supply_cap)), 1.0)

    avail_fresh_ratio = float(hub_supply_cap[:, 0].sum() / max(hub_supply_cap.sum(), 1.0))
    eff_floor = min(params.min_perishable_share, 0.82 * avail_fresh_ratio)

    # 1. Primal feasibility (eta_P)
    cap_viol = float(np.linalg.norm(np.maximum(row_sums - hub_supply_cap, 0.0))) / cap_scale
    neg_viol = float(np.linalg.norm(np.maximum(-X, 0.0))) / x_scale
    cone_viol = float(
        np.linalg.norm(np.maximum(eff_floor * (q[:, 0] + q[:, 1]) - q[:, 0], 0.0))
    ) / q_scale
    eta_P = max(cap_viol, neg_viol, cone_viol)

    # 2. Dual feasibility & Proposition 5 stationarity + nonnegativity complementarity (eta_S)
    S, dS, _ = nonneg_shortfall_and_derivs(q, mu_safe, var_amb)
    dep = vuln_w * (
        params.theta_perishable * S[:, 0] / mu_safe[:, 0]
        + params.theta_staple * S[:, 1] / mu_safe[:, 1]
    )
    psi_ub = params.lambda_equity / ((1.0 - params.cvar_beta) * N)
    df_nu = float(np.linalg.norm(np.maximum(-nu, 0.0))) / max(float(np.linalg.norm(nu)), 1.0)
    df_gn = float(np.linalg.norm(np.maximum(-gamma_nutr, 0.0))) / max(float(np.linalg.norm(gamma_nutr)), 1.0)
    df_psi = (
        float(np.linalg.norm(np.maximum(-psi, 0.0)))
        + float(np.linalg.norm(np.maximum(psi - psi_ub, 0.0)))
    ) / max(float(np.linalg.norm(psi)), 1.0)

    nu_pos = np.maximum(nu, 0.0)
    gn_pos = np.maximum(gamma_nutr, 0.0)
    psi_pos = np.clip(psi, 0.0, psi_ub)

    g_q = np.empty((N, 2), dtype=np.float64)
    g_q[:, 0] = (
        params.h_spoilage_perishable
        + (params.p_shortage_perishable + params.h_spoilage_perishable + psi_pos * vuln_w * params.theta_perishable / mu_safe[:, 0]) * dS[:, 0]
        - (1.0 - eff_floor) * gn_pos
    )
    g_q[:, 1] = (
        params.h_holding_staple
        + (params.p_shortage_staple + params.h_holding_staple + psi_pos * vuln_w * params.theta_staple / mu_safe[:, 1]) * dS[:, 1]
        + eff_floor * gn_pos
    )
    c_tr = np.stack([params.c_transport_perishable * dist_hi, params.c_transport_staple * dist_hi], axis=2)
    red_cost = c_tr + nu_pos[:, None, :] + g_q[None, :, :]
    stat_scale = max(x_scale, float(np.linalg.norm(c_tr)), float(np.linalg.norm(g_q)), 1.0)
    eta_S = float(np.linalg.norm(np.minimum(X, red_cost))) / stat_scale

    # 3. Hub capacity & nutrition-floor complementarity (eta_C)
    c_hub = float(np.linalg.norm(np.minimum(nu_pos, np.maximum(hub_supply_cap - row_sums, 0.0)))) / cap_scale
    c_nutr = float(np.linalg.norm(np.minimum(gn_pos, np.maximum(q[:, 0] - eff_floor * (q[:, 0] + q[:, 1]), 0.0)))) / q_scale
    eta_C = max(c_hub, c_nutr)

    # 4. CVaR subgradient & dual feasibility (eta_CVaR)
    psi_scale = max(float(np.linalg.norm(psi_pos)), 1.0)
    cvar_sum = abs(float(np.sum(psi)) - params.lambda_equity) / params.lambda_equity
    cvar_c1 = float(np.linalg.norm(np.minimum(psi_pos, np.maximum(zeta - dep, 0.0)))) / psi_scale
    cvar_c2 = float(np.linalg.norm(np.minimum(psi_ub - psi_pos, np.maximum(dep - zeta, 0.0)))) / psi_scale
    eta_CVaR = max(cvar_sum, cvar_c1, cvar_c2, df_nu, df_gn, df_psi)

    return {
        "eta_P": eta_P,
        "cap_viol": cap_viol,
        "cone_viol": cone_viol,
        "eta_S": eta_S,
        "eta_C": eta_C,
        "comp_res": c_hub,
        "eta_CVaR": eta_CVaR,
        "full_kkt": max(eta_P, eta_S, eta_C, eta_CVaR),
    }


def solve_nonneg_socp_cvxpy(
    dist_hi: np.ndarray,
    vuln_w: np.ndarray,
    params: CostGovernanceParams,
    mu_hat: np.ndarray,
    sigma_sq_amb: np.ndarray,
    hub_supply_cap: np.ndarray,
    solver: str = "CLARABEL",
    tol: float = 1e-7,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]:
    """
    Exact lifted SOCP for Nonnegative-Support PPERM-DRO via CVXPY (Clarabel or SCS).
    Returns (X_sol, nu_sol, gamma_nutr_sol, psi_sol, zeta_sol, elapsed_sec).
    """
    t0 = time.perf_counter()
    H, N = dist_hi.shape
    mu_safe = np.maximum(mu_hat, 1.0)
    var_amb = np.maximum(sigma_sq_amb, 1e-4)
    std_amb = np.sqrt(var_amb)
    m2_v = mu_safe * mu_safe + var_amb
    q_thr = m2_v / (2.0 * mu_safe)
    slope_pos = (mu_safe * mu_safe) / m2_v

    x_P = cp.Variable((H, N), nonneg=True)
    x_S = cp.Variable((H, N), nonneg=True)
    q_P = cp.sum(x_P, axis=0)
    q_S = cp.sum(x_S, axis=0)

    z_P = cp.Variable(N)
    z_S = cp.Variable(N)
    u_P = cp.Variable(N, nonneg=True)
    u_S = cp.Variable(N, nonneg=True)

    s_P = cp.multiply(slope_pos[:, 0], z_P - q_P) + 0.5 * ((mu_safe[:, 0] - z_P) + u_P)
    s_S = cp.multiply(slope_pos[:, 1], z_S - q_S) + 0.5 * ((mu_safe[:, 1] - z_S) + u_S)

    c_cap_P = cp.sum(x_P, axis=1) <= np.maximum(hub_supply_cap[:, 0], 0.0)
    c_cap_S = cp.sum(x_S, axis=1) <= np.maximum(hub_supply_cap[:, 1], 0.0)
    avail_fresh_ratio = float(hub_supply_cap[:, 0].sum() / max(hub_supply_cap.sum(), 1.0))
    eff_floor = min(params.min_perishable_share, 0.82 * avail_fresh_ratio)
    c_nutr = q_P >= eff_floor * (q_P + q_S)

    dep_rate = cp.multiply(
        vuln_w,
        params.theta_perishable * cp.multiply(1.0 / mu_safe[:, 0], s_P)
        + params.theta_staple * cp.multiply(1.0 / mu_safe[:, 1], s_S),
    )
    zeta = cp.Variable()
    xi = cp.Variable(N, nonneg=True)
    c_cvar = xi >= dep_rate - zeta
    cvar_term = zeta + (1.0 / ((1.0 - params.cvar_beta) * N)) * cp.sum(xi)

    constraints = [
        c_cap_P,
        c_cap_S,
        z_P >= q_P,
        z_P >= q_thr[:, 0],
        z_S >= q_S,
        z_S >= q_thr[:, 1],
        cp.SOC(u_P, cp.vstack([z_P - mu_safe[:, 0], std_amb[:, 0]]), axis=0),
        cp.SOC(u_S, cp.vstack([z_S - mu_safe[:, 1], std_amb[:, 1]]), axis=0),
        c_nutr,
        c_cvar,
    ]

    tr_cost = (
        params.c_transport_perishable * cp.sum(cp.multiply(dist_hi, x_P))
        + params.c_transport_staple * cp.sum(cp.multiply(dist_hi, x_S))
    )
    mm_cost = (
        cp.sum(
            params.h_spoilage_perishable * (q_P - mu_safe[:, 0])
            + (params.p_shortage_perishable + params.h_spoilage_perishable) * s_P
        )
        + cp.sum(
            params.h_holding_staple * (q_S - mu_safe[:, 1])
            + (params.p_shortage_staple + params.h_holding_staple) * s_S
        )
    )

    prob = cp.Problem(cp.Minimize(tr_cost + mm_cost + params.lambda_equity * cvar_term), constraints)
    if solver.upper() == "CLARABEL":
        prob.solve(solver=cp.CLARABEL, tol_gap_abs=tol, tol_gap_rel=tol)
    elif solver.upper() == "SCS":
        prob.solve(solver=cp.SCS, eps=tol, max_iters=5000)
    else:
        prob.solve(solver=solver)

    x_sol = np.zeros((H, N, 2), dtype=np.float64)
    if x_P.value is not None:
        x_sol[:, :, 0] = np.maximum(x_P.value, 0.0)
        x_sol[:, :, 1] = np.maximum(x_S.value, 0.0)
    nu_sol = np.zeros((H, 2), dtype=np.float64)
    if c_cap_P.dual_value is not None:
        nu_sol[:, 0] = np.maximum(np.asarray(c_cap_P.dual_value, dtype=np.float64), 0.0)
    if c_cap_S.dual_value is not None:
        nu_sol[:, 1] = np.maximum(np.asarray(c_cap_S.dual_value, dtype=np.float64), 0.0)
    gn_sol = np.zeros(N, dtype=np.float64)
    if c_nutr.dual_value is not None:
        gn_sol = np.maximum(np.asarray(c_nutr.dual_value, dtype=np.float64), 0.0)
    psi_sol = np.zeros(N, dtype=np.float64)
    if c_cvar.dual_value is not None:
        psi_sol = np.maximum(np.asarray(c_cvar.dual_value, dtype=np.float64), 0.0)
    zeta_sol = float(zeta.value) if zeta.value is not None else 0.0
    return x_sol, nu_sol, gn_sol, psi_sol, zeta_sol, time.perf_counter() - t0


def solve_nonneg_socp_clarabel(
    dist_hi: np.ndarray,
    vuln_w: np.ndarray,
    params: CostGovernanceParams,
    mu_hat: np.ndarray,
    sigma_sq_amb: np.ndarray,
    hub_supply_cap: np.ndarray,
    tol: float = 1e-7,
) -> tuple[np.ndarray, float]:
    """Exact Clarabel lifted SOCP for Nonnegative-Support PPERM-DRO (backwards-compatible wrapper)."""
    x_sol, _, _, _, _, elapsed = solve_nonneg_socp_cvxpy(
        dist_hi, vuln_w, params, mu_hat, sigma_sq_amb, hub_supply_cap, solver="CLARABEL", tol=tol
    )
    return x_sol, elapsed


# ---------------------------------------------------------------------------
# 2. Exact H x H Dual-Hub Complementarity Semismooth Newton (Proposition 6)
# ---------------------------------------------------------------------------

def _solve_tract_sherman_morrison(
    A: np.ndarray,
    t_vec: np.ndarray,
    gamma: float,
    sigma: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact vectorized O(H log H) Sherman-Morrison active-hub projection across all N tracts."""
    H, N = A.shape
    A_sorted = np.sort(A, axis=0)[::-1, :]
    csum = np.cumsum(A_sorted, axis=0)
    k_idx = np.arange(1, H + 1, dtype=np.float64)[:, None]
    lam_cand = (sigma / (gamma + sigma * k_idx)) * (csum - t_vec[None, :])
    k_active = (A_sorted > lam_cand).sum(axis=0)
    lam = np.zeros(N, dtype=np.float64)
    has_act = k_active > 0
    if np.any(has_act):
        idx_n = np.where(has_act)[0]
        lam[idx_n] = lam_cand[k_active[idx_n] - 1, idx_n]
    X_opt = np.maximum(A - lam[None, :], 0.0)
    active_mask = A > lam[None, :]
    return X_opt, active_mask


def _solve_hub_dual_ssn(
    X_prev: np.ndarray,
    costs_hi: np.ndarray,
    t_vec: np.ndarray,
    caps: np.ndarray,
    gamma: float,
    sigma: float,
    nu_init: np.ndarray,
    max_ssn: int = 10,
    dual_tol: float = 1e-6,
    use_hub_reduction: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Exact H x H Dual-Hub Complementarity Semismooth Newton solving:
      F_hub(nu) := nu - Pi_{R_+^H}(nu + g_hub(nu)) = 0,
    where g_hub(nu) = sum_i X_i*(nu) - caps, and M(nu) := -d g_hub / d nu >= 0
    is symmetric positive semidefinite. When `use_hub_reduction=False`, falls back
    to a generic first-order projected dual gradient ascent baseline (for ablation).
    """
    H, N = X_prev.shape
    nu = np.maximum(nu_init.copy(), 0.0)
    inv_gamma = 1.0 / gamma
    base_A = X_prev - inv_gamma * costs_hi
    cap_scale = max(float(np.linalg.norm(caps)), 1.0)

    if not use_hub_reduction:
        # Fair generic first-order baseline: Barzilai-Borwein projected dual gradient ascent
        # stopping at the exact same complementarity tolerance dual_tol * cap_scale.
        step_bb = float(H) / max(float(N) * inv_gamma, 1.0)
        nu_prev = None
        g_prev = None
        for _ in range(150):
            A = base_A - inv_gamma * nu[:, None]
            X_opt, _ = _solve_tract_sherman_morrison(A, t_vec, gamma, sigma)
            g = X_opt.sum(axis=1) - caps
            F = nu - np.maximum(nu + g, 0.0)
            if float(np.linalg.norm(F)) <= dual_tol * cap_scale:
                return X_opt, nu
            if nu_prev is not None and g_prev is not None:
                s_vec = nu - nu_prev
                y_vec = g_prev - g  # M(nu) * s_vec >= 0 since g is decreasing in nu
                sy = float(np.dot(s_vec, y_vec))
                ss = float(np.dot(s_vec, s_vec))
                if sy > 1e-12 and ss > 1e-14:
                    step_bb = float(np.clip(ss / sy, 1e-6, 10.0 * float(H) / max(float(N) * inv_gamma, 1.0)))
            nu_prev = nu.copy()
            g_prev = g.copy()
            nu = np.maximum(nu + step_bb * g, 0.0)
        A = base_A - inv_gamma * nu[:, None]
        X_opt, _ = _solve_tract_sherman_morrison(A, t_vec, gamma, sigma)
        return X_opt, nu

    for _ in range(max_ssn):
        A = base_A - inv_gamma * nu[:, None]
        X_opt, act = _solve_tract_sherman_morrison(A, t_vec, gamma, sigma)
        g = X_opt.sum(axis=1) - caps
        # Exact complementarity residual F_hub(nu) = nu - max(nu + g, 0)
        F = nu - np.maximum(nu + g, 0.0)
        res_norm = float(np.linalg.norm(F))
        if res_norm <= dual_tol * cap_scale:
            return X_opt, nu

        # Exact PSD negative Jacobian M(nu) = -d g_hub / d nu
        E = act.astype(np.float64)
        cnt = E.sum(axis=0)
        scale = sigma / (gamma + sigma * cnt)
        M = inv_gamma * (np.diag(E.sum(axis=1)) - (E * scale[None, :]) @ E.T)

        # Active complementarity set F_set = {h : nu_h + g_h > 0}
        in_F = (nu + g) > 0.0
        idx_f = np.where(in_F)[0]
        idx_c = np.where(~in_F)[0]

        d = np.zeros(H, dtype=np.float64)
        if len(idx_c) > 0:
            d[idx_c] = -nu[idx_c]
        if len(idx_f) > 0:
            mu_reg = min(1e-5, 1e-3 * res_norm) + 1e-8
            M_ff = M[np.ix_(idx_f, idx_f)] + mu_reg * np.eye(len(idx_f))
            rhs_f = g[idx_f].copy()
            if len(idx_c) > 0:
                rhs_f = rhs_f + M[np.ix_(idx_f, idx_c)] @ nu[idx_c]
            d[idx_f] = np.linalg.solve(M_ff, rhs_f)

        # Armijo backtracking on ||F_hub(nu)||_2
        step = 1.0
        for _ls in range(8):
            nu_try = np.maximum(nu + step * d, 0.0)
            A_try = base_A - inv_gamma * nu_try[:, None]
            X_try, _ = _solve_tract_sherman_morrison(A_try, t_vec, gamma, sigma)
            g_try = X_try.sum(axis=1) - caps
            F_try = nu_try - np.maximum(nu_try + g_try, 0.0)
            if float(np.linalg.norm(F_try)) <= (1.0 - 1e-4 * step) * res_norm + 1e-10:
                nu = nu_try
                X_opt = X_try
                break
            step *= 0.5
        else:
            nu = np.maximum(nu + step * d, 0.0)

    A = base_A - inv_gamma * nu[:, None]
    X_opt, _ = _solve_tract_sherman_morrison(A, t_vec, gamma, sigma)
    return X_opt, nu


# ---------------------------------------------------------------------------
# 3. Exact O(N) Constrained Arrowhead Schur-Complement SSN (Theorem 2)
# ---------------------------------------------------------------------------

def _cone_proj_and_clarke_jacobian(
    Y_p: np.ndarray,
    Y_s: np.ndarray,
    a1: float,
    a2: float,
    r_p: float,
    r_s: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute exact 2D perishable-floor cone projection Pi_{Q_i}(Y_p, Y_s) AND its exact
    symmetric 2x2 Clarke generalized Jacobian J_{Pi,i} = [[j00, j01], [j01, j11]]
    across all four faces of Q_i = {(q_P, q_S) >= 0 : a1*q_P + a2*q_S >= 0}:
      1. Interior (y_P > 0, y_S >= 0, a1*y_P + a2*y_S >= 0): J = I_2
      2. Positive q_P-axis (y_S < 0, y_P > 0):               J = [[1, 0], [0, 0]]
      3. Boundary ray r (y_S >= 0, a1*y_P + a2*y_S < 0, r^T y > 0): J = r r^T
      4. Origin (otherwise):                                  J = 0_2
    """
    Q_p, Q_s = _project_perishable_cone(Y_p, Y_s, a1, a2, r_p, r_s)
    j00 = np.zeros_like(Y_p)
    j11 = np.zeros_like(Y_p)
    j01 = np.zeros_like(Y_p)

    case_neg_s = Y_s < 0.0
    case_viol = (~case_neg_s) & ((a1 * Y_p + a2 * Y_s) < 0.0)
    case_int = (~case_neg_s) & (~case_viol) & (Y_p > 0.0)
    case_axis = case_neg_s & (Y_p > 0.0)
    case_ray = case_viol & ((r_p * Y_p + r_s * Y_s) > 0.0)

    j00[case_int] = 1.0
    j11[case_int] = 1.0

    j00[case_axis] = 1.0

    j00[case_ray] = r_p * r_p
    j11[case_ray] = r_s * r_s
    j01[case_ray] = r_p * r_s

    return Q_p, Q_s, j00, j11, j01


def _solve_q_zeta_constrained_ssn(
    Q_init: np.ndarray,
    zeta_init: float,
    target_Q: np.ndarray,
    mu_safe: np.ndarray,
    var_amb: np.ndarray,
    vuln_w: np.ndarray,
    params: CostGovernanceParams,
    sigma: float,
    a1: float, a2: float, r_p: float, r_s: float,
    max_ssn: int = 8,
    kkt_tol: float = 1e-6,
    tau_init: float = 2e-3,
    use_arrowhead_reduction: bool = True,
) -> tuple[np.ndarray, float, int, float]:
    """
    Exact O(N) Constrained Arrowhead Semismooth Newton solving the projected KKT residual:
      R(Q, zeta) = [ Q - Pi_Q(Q - alpha_q * grad_Q Phi);  grad_zeta Phi ] = 0,
    with alpha_q = 1 / sigma.
    The (2N+1) x (2N+1) regularized generalized Newton matrix W(Q, zeta) = [[B, u], [v^T, alpha_z]]
    has 2x2 block-diagonal B_i = I_2 - J_{Pi,i}(I_2 - alpha_q * D_i) with det(B_i) > 0 for ALL
    symmetric 0 <= J_{Pi,i} <= I_2 and Schur complement >= mu_0 > 0, inverted in O(N) flops.
    """
    N = mu_safe.shape[0]
    Q = Q_init.copy()
    p0, p1 = params.p_shortage_perishable, params.p_shortage_staple
    h0, h1 = params.h_spoilage_perishable, params.h_holding_staple
    ph0, ph1 = p0 + h0, p1 + h1
    cvar_cap = params.lambda_equity / ((1.0 - params.cvar_beta) * N)
    wt0 = vuln_w * params.theta_perishable / mu_safe[:, 0]
    wt1 = vuln_w * params.theta_staple / mu_safe[:, 1]
    tail_m = max(int(np.ceil((1.0 - params.cvar_beta) * N)), 1)

    S, _, _ = nonneg_shortfall_and_derivs(Q, mu_safe, var_amb)
    dep = wt0 * S[:, 0] + wt1 * S[:, 1]
    zeta = float(np.partition(dep, N - tail_m)[N - tail_m])
    alpha_q = 1.0 / sigma

    def eval_alm_q(Q_c: np.ndarray, z_c: float, tau_c: float) -> float:
        Sc, _, _ = nonneg_shortfall_and_derivs(Q_c, mu_safe, var_amb)
        mm = float(
            np.sum(h0 * (Q_c[:, 0] - mu_safe[:, 0]) + ph0 * Sc[:, 0])
            + np.sum(h1 * (Q_c[:, 1] - mu_safe[:, 1]) + ph1 * Sc[:, 1])
        )
        dc = wt0 * Sc[:, 0] + wt1 * Sc[:, 1]
        v = dc - z_c
        hm = np.where(v <= 0.0, 0.0, np.where(v < tau_c, 0.5 * v * v / tau_c, v - 0.5 * tau_c))
        cv = params.lambda_equity * z_c + cvar_cap * float(np.sum(hm))
        quad = 0.5 * sigma * float(np.sum((Q_c - target_Q) ** 2))
        return mm + cv + quad

    n_sweeps = 0
    tau = float(tau_init)
    for _ in range(max_ssn):
        n_sweeps += 1
        S, dS, d2S = nonneg_shortfall_and_derivs(Q, mu_safe, var_amb)
        dep = wt0 * S[:, 0] + wt1 * S[:, 1]
        v = dep - zeta

        phi_p = np.clip(v / tau, 0.0, 1.0)
        in_band = (v > 0.0) & (v < tau)
        phi_pp = np.where(in_band, 1.0 / tau, 0.0)

        psi_i = cvar_cap * phi_p
        dd0 = wt0 * dS[:, 0]
        dd1 = wt1 * dS[:, 1]

        g0 = h0 + ph0 * dS[:, 0] + psi_i * dd0 + sigma * (Q[:, 0] - target_Q[:, 0])
        g1 = h1 + ph1 * dS[:, 1] + psi_i * dd1 + sigma * (Q[:, 1] - target_Q[:, 1])
        g_z = params.lambda_equity - float(np.sum(psi_i))

        # Exact projected KKT residual R_Q = Q - Pi_Q(Q - alpha_q * g_Q)
        Yp = Q[:, 0] - alpha_q * g0
        Ys = Q[:, 1] - alpha_q * g1
        Pp, Ps, j00, j11, j01 = _cone_proj_and_clarke_jacobian(Yp, Ys, a1, a2, r_p, r_s)
        r0 = Q[:, 0] - Pp
        r1 = Q[:, 1] - Ps

        q_scale = max(float(np.linalg.norm(Q)), 1.0)
        res_q = float(np.hypot(np.linalg.norm(r0), np.linalg.norm(r1))) / q_scale
        if res_q <= kkt_tol and abs(g_z) <= kkt_tol * params.lambda_equity:
            break

        if not use_arrowhead_reduction:
            # Generic baseline without O(N) arrowhead Schur-complement Newton: damped projected gradient + quantile update
            Q = np.column_stack((Pp, Ps))
            S2, _, _ = nonneg_shortfall_and_derivs(Q, mu_safe, var_amb)
            dep2 = wt0 * S2[:, 0] + wt1 * S2[:, 1]
            zeta = float(np.partition(dep2, N - tail_m)[N - tail_m])
            tau = max(tau * 0.65, 1e-4)
            continue

        # Exact 2x2 block Hessian D_i of Phi_{sigma,tau}
        w_band = cvar_cap * phi_pp
        D00 = ph0 * d2S[:, 0] + psi_i * wt0 * d2S[:, 0] + w_band * (dd0 * dd0) + sigma
        D11 = ph1 * d2S[:, 1] + psi_i * wt1 * d2S[:, 1] + w_band * (dd1 * dd1) + sigma
        D01 = w_band * (dd0 * dd1)

        # Build exact 2x2 constrained block B_i = I_2 - J_{Pi,i} (I_2 - alpha_q * D_i)
        # Let C_i = I_2 - alpha_q * D_i:
        C00 = 1.0 - alpha_q * D00
        C11 = 1.0 - alpha_q * D11
        C01 = -alpha_q * D01
        B00 = 1.0 - (j00 * C00 + j01 * C01)
        B01 = -(j00 * C01 + j01 * C11)
        B10 = -(j01 * C00 + j11 * C01)
        B11 = 1.0 - (j01 * C01 + j11 * C11)

        # Exact coupling columns u_i = alpha_q * J_{Pi,i} v_i and v_i = -w_band * (dd0, dd1)
        v0 = -w_band * dd0
        v1 = -w_band * dd1
        u0 = alpha_q * (j00 * v0 + j01 * v1)
        u1 = alpha_q * (j01 * v0 + j11 * v1)
        alpha_z = float(np.sum(w_band)) + 1e-6

        # Exact O(N) 2x2 block inverse B_i^{-1} (guaranteed det(B_i) >= 1 > 0 on all 4 cone faces!)
        det = np.maximum(B00 * B11 - B01 * B10, 1e-12)
        iB00 = B11 / det
        iB01 = -B01 / det
        iB10 = -B10 / det
        iB11 = B00 / det

        Br0 = iB00 * r0 + iB01 * r1
        Br1 = iB10 * r0 + iB11 * r1
        Bu0 = iB00 * u0 + iB01 * u1
        Bu1 = iB10 * u0 + iB11 * u1

        # Exact O(N) nonsymmetric arrowhead Schur complement for Delta_zeta
        schur = max(alpha_z - float(np.sum(v0 * Bu0 + v1 * Bu1)), 1e-6)
        d_zeta = -(g_z - float(np.sum(v0 * Br0 + v1 * Br1))) / schur
        dQ0 = -(Br0 + Bu0 * d_zeta)
        dQ1 = -(Br1 + Bu1 * d_zeta)

        # Monotone backtracking on exact ALM objective (projecting trial Q onto Q_i for strict feasibility)
        cur_f = eval_alm_q(Q, zeta, tau)
        step = 1.0
        for _ls in range(8):
            Qp_try, Qs_try = _project_perishable_cone(Q[:, 0] + step * dQ0, Q[:, 1] + step * dQ1, a1, a2, r_p, r_s)
            Q_try = np.column_stack((Qp_try, Qs_try))
            z_try = zeta + step * d_zeta
            if eval_alm_q(Q_try, z_try, tau) <= cur_f + 1e-9:
                Q = Q_try
                zeta = z_try
                break
            step *= 0.5
        else:
            Q = np.column_stack((Pp, Ps))
            S2, _, _ = nonneg_shortfall_and_derivs(Q, mu_safe, var_amb)
            dep2 = wt0 * S2[:, 0] + wt1 * S2[:, 1]
            zeta = float(np.partition(dep2, N - tail_m)[N - tail_m])

        tau = max(tau * 0.65, 1e-5)

    return Q, zeta, n_sweeps, tau


# ---------------------------------------------------------------------------
# 4. Full Joint ALM PPERM-SSNAL Solver
# ---------------------------------------------------------------------------

def solve_pperm_ssnal(
    dist_hi: np.ndarray,
    vuln_w: np.ndarray,
    params: CostGovernanceParams,
    mu_hat: np.ndarray,
    sigma_sq_amb: np.ndarray,
    hub_supply_cap: np.ndarray,
    max_outer: int = 25,
    sigma_init: float = 2.0,
    sigma_max: float = 200.0,
    tol: float = 5e-4,
    warm_start: dict[str, Any] | None = None,
    record_trace: bool = False,
    use_hub_reduction: bool = True,
    use_arrowhead_reduction: bool = True,
) -> dict[str, Any]:
    """
    PPERM-SSNAL: Joint Proximal Augmented Lagrangian with:
      (1) Exact H x H Dual-Hub Complementarity Semismooth Newton (`use_hub_reduction`), and
      (2) Exact O(N) Constrained Arrowhead Schur-Complement Semismooth Newton (`use_arrowhead_reduction`).
    """
    t0 = time.perf_counter()
    H, N = dist_hi.shape
    mu_safe = np.maximum(mu_hat, 1.0)
    var_amb = np.maximum(sigma_sq_amb, 1e-4)

    avail_fresh_ratio = float(hub_supply_cap[:, 0].sum() / max(hub_supply_cap.sum(), 1.0))
    eff_floor = min(params.min_perishable_share, 0.82 * avail_fresh_ratio)
    a1 = 1.0 - eff_floor
    a2 = -eff_floor
    r_norm = float(np.hypot(eff_floor, 1.0 - eff_floor))
    r_p = eff_floor / r_norm
    r_s = (1.0 - eff_floor) / r_norm

    costs_hi = (
        params.c_transport_perishable * dist_hi,
        params.c_transport_staple * dist_hi,
    )

    if warm_start is not None and warm_start["X"].shape == (H, N, 2):
        X = np.array(warm_start["X"], dtype=np.float64, copy=True)
        Q = np.array(warm_start["Q"], dtype=np.float64, copy=True)
        Y = np.array(warm_start["Y"], dtype=np.float64, copy=True)
        nu = np.array(warm_start["nu"], dtype=np.float64, copy=True)
        zeta = float(warm_start["zeta"])
        sigma = min(float(warm_start.get("sigma", sigma_init)), 10.0)
    else:
        nearest_h = np.argmin(dist_hi, axis=0)
        X = np.zeros((H, N, 2), dtype=np.float64)
        idx_n = np.arange(N)
        for k in range(2):
            X[nearest_h, idx_n, k] = 0.78 * mu_safe[:, k]
            rs = X[:, :, k].sum(axis=1)
            scale = np.minimum(1.0, hub_supply_cap[:, k] / np.maximum(rs, 1e-9))
            X[:, :, k] *= scale[:, None]
        Q = X.sum(axis=0)
        Y = np.zeros((N, 2), dtype=np.float64)
        nu = np.zeros((H, 2), dtype=np.float64)
        zeta = 0.3
        sigma = sigma_init

    trace: list[dict[str, float]] = []
    total_ssn_steps = 0

    tau_final = 2e-3
    for r in range(max_outer):
        Q_prev = Q.copy()
        gamma_x = max(0.06 / (r + 1.0), 2e-3)
        inner_tol = max(5e-3 / ((r + 1.0) ** 2.0), 1e-6)
        tau_r = max(2e-3 * (0.90 ** r), 1e-4)

        # Joint inner ALM minimization (up to 3 alternating SSN passes until joint change <= inner_tol)
        for _j in range(3):
            Q_inner_prev = Q.copy()
            for k in range(2):
                t_vec = Q[:, k] - Y[:, k] / sigma
                X[:, :, k], nu[:, k] = _solve_hub_dual_ssn(
                    X[:, :, k], costs_hi[k], t_vec, hub_supply_cap[:, k],
                    gamma=gamma_x, sigma=sigma, nu_init=nu[:, k],
                    max_ssn=8, dual_tol=1e-6, use_hub_reduction=use_hub_reduction,
                )
            sum_X = X.sum(axis=0)
            target_Q = sum_X + Y / sigma
            Q, zeta, n_sw, tau_final = _solve_q_zeta_constrained_ssn(
                Q, zeta, target_Q, mu_safe, var_amb, vuln_w, params,
                sigma=sigma, a1=a1, a2=a2, r_p=r_p, r_s=r_s,
                max_ssn=8, kkt_tol=inner_tol, tau_init=tau_r,
                use_arrowhead_reduction=use_arrowhead_reduction,
            )
            total_ssn_steps += n_sw
            if float(np.linalg.norm(Q - Q_inner_prev)) / max(float(np.linalg.norm(Q)), 1.0) <= inner_tol:
                break

        # Exact ALM Dual Multiplier Update
        r_prim = sum_X - Q
        Y = Y + sigma * r_prim

        q_scale = max(float(np.linalg.norm(Q)), 1.0)
        prim_rel = float(np.linalg.norm(r_prim)) / q_scale
        dual_rel = float(np.linalg.norm(Q - Q_prev)) / q_scale

        if record_trace:
            trace.append({
                "iter": r + 1,
                "time_sec": time.perf_counter() - t0,
                "prim_rel": prim_rel,
                "dual_rel": dual_rel,
                "obj": exact_nonneg_dro_obj(X, dist_hi, vuln_w, mu_safe, var_amb, params),
            })

        if prim_rel < tol and dual_rel < tol:
            break

        if prim_rel > 0.20 * dual_rel and sigma < sigma_max:
            sigma = min(sigma * 1.8, sigma_max)

    # Recover CVaR dual multiplier psi and perishable-floor dual gamma_nutr for full KKT certification
    S_fin, dS_fin, _ = nonneg_shortfall_and_derivs(Q, mu_safe, var_amb)
    dep_fin = vuln_w * (
        params.theta_perishable * S_fin[:, 0] / mu_safe[:, 0]
        + params.theta_staple * S_fin[:, 1] / mu_safe[:, 1]
    )
    psi_ub = params.lambda_equity / ((1.0 - params.cvar_beta) * N)
    # Exact Huber-Moreau dual derivative at final tau_final; refine zeta via 1D bisection if needed so sum(psi) == lambda_eq
    psi_fin = psi_ub * np.clip((dep_fin - zeta) / max(tau_final, 1e-6), 0.0, 1.0)
    if abs(float(np.sum(psi_fin)) - params.lambda_equity) > 1e-6 * params.lambda_equity:
        lo_z, hi_z = float(np.min(dep_fin)) - tau_final, float(np.max(dep_fin)) + tau_final
        for _ in range(40):
            mid_z = 0.5 * (lo_z + hi_z)
            s_mid = float(np.sum(psi_ub * np.clip((dep_fin - mid_z) / max(tau_final, 1e-6), 0.0, 1.0)))
            if s_mid > params.lambda_equity:
                lo_z = mid_z
            else:
                hi_z = mid_z
        zeta = 0.5 * (lo_z + hi_z)
        psi_fin = psi_ub * np.clip((dep_fin - zeta) / max(tau_final, 1e-6), 0.0, 1.0)

    gq0 = params.h_spoilage_perishable + (
        params.p_shortage_perishable + params.h_spoilage_perishable
        + psi_fin * vuln_w * params.theta_perishable / mu_safe[:, 0]
    ) * dS_fin[:, 0]
    gq1 = params.h_holding_staple + (
        params.p_shortage_staple + params.h_holding_staple
        + psi_fin * vuln_w * params.theta_staple / mu_safe[:, 1]
    ) * dS_fin[:, 1]
    on_bnd = (a1 * Q[:, 0] + a2 * Q[:, 1]) <= 1e-4 * np.maximum(Q[:, 0] + Q[:, 1], 1.0)
    gamma_nutr = np.where(
        on_bnd,
        np.maximum(0.0, (a1 * (gq0 - Y[:, 0]) + a2 * (gq1 - Y[:, 1])) / (a1 * a1 + a2 * a2)),
        0.0,
    )

    elapsed = time.perf_counter() - t0
    kkt = compute_kkt_diagnostics(X, Q, Y, nu, dist_hi, vuln_w, mu_safe, var_amb, hub_supply_cap, params)
    out: dict[str, Any] = {
        "x": X,
        "iters": r + 1,
        "total_ssn_steps": total_ssn_steps,
        "runtime_sec": elapsed,
        "prim_rel": prim_rel,
        "dual_rel": dual_rel,
        "kkt": kkt,
        "state": {
            "X": X, "Q": Q, "Y": Y, "nu": nu,
            "gamma_nutr": gamma_nutr, "psi": psi_fin,
            "zeta": zeta, "sigma": sigma,
        },
    }
    if record_trace:
        out["trace"] = trace
    return out
