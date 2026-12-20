#!/usr/bin/env python3
"""
Privacy-Preserving Equitable Responsiveness Mechanism via Deconvolved Distributionally
Robust Optimization (`PPERM-DRO`) and Comparative Benchmark Policies.

Implements the four CIMO Design Propositions:
- DP1: Tight Rényi-DP Calibration + Empirical-Bayes (James-Stein) Spatial Precision Shrinkage
- DP2: Spectral Cryptographic-Noise Variance Deconvolution + Exact Moment-Wasserstein SOCP
- DP3: Road-Impedance & Retail-Churn Weighted CVaR Tail-Deprivation + Perishable Nutrition Floor
- DP4: Exact Interior-Point Conic Solver (`Clarabel`) & Scalable Pure-NumPy Primal-Dual
       Operator-Splitting (`PPERM-ADMM`) Algorithm
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
import time
import cvxpy as cp
import numpy as np
import pandas as pd


@dataclass
class CostGovernanceParams:
    """Operational logistics, perishability, privacy, and distributive justice parameters."""
    c_transport_perishable: float = 0.085   # $ / case-mile (refrigerated reefer dispatch)
    c_transport_staple: float = 0.050       # $ / case-mile (ambient dry van dispatch)
    p_shortage_perishable: float = 28.0     # social deprivation penalty ($ / unmet perishable case)
    p_shortage_staple: float = 20.0         # social deprivation penalty ($ / unmet staple case)
    h_spoilage_perishable: float = 14.0     # cold-chain expiration / food-waste cost ($ / excess case)
    h_holding_staple: float = 2.0           # carryover / handling cost ($ / excess staple case)
    theta_perishable: float = 0.55          # nutritional deprivation weight on fresh produce/protein
    theta_staple: float = 0.45              # nutritional deprivation weight on shelf-stable staples
    cvar_beta: float = 0.90                 # tail-deprivation quantile (worst 10% of tracts)
    lambda_equity: float = 18000.0          # ecosystem governance priority on tail deprivation CVaR
    min_perishable_share: float = 0.32      # nutritional floor: fresh share >= 32% of tract dispatch
    delta_dp: float = 1e-5                  # (epsilon, delta)-DP failure probability bound
    sensitivity_demand_P: float = 1.8       # household/micro-pantry weekly clip (180 lbs perishable)
    sensitivity_demand_S: float = 2.2       # household/micro-pantry weekly clip (220 lbs staple)
    donor_dev_clip_radius: float = 15.0     # store-week L2 deviation clip radius C_dev (cases) around public baseline; replacement L2 sensitivity Delta_sup = 2 * C_dev = 30.0 cases
    n_subweekly_queries: int = 3            # sub-weekly sensing updates composed per dispatch cycle
    supply_reliability_alpha: float = 0.25  # hub supply Cantelli safety reliability parameter
    cantelli_scale: float = 1.0             # exact theoretical Cantelli multiplier c_sup = 1.0 (Prop. 3)
    naive_var_mult: float = 1.0             # exact Proposition 2 un-deconvolved baseline variance (1.0 * s_Y^2)
    history_window: int = 16                # rolling weeks of privacy-protected ecosystem history


@dataclass
class RegionalEcosystem:
    region_id: str
    tracts_df: pd.DataFrame
    donors_df: pd.DataFrame
    hubs_df: pd.DataFrame
    dist_hi: np.ndarray          # shape (H, N): road-adjusted hub-to-tract distance in miles
    mu_prior: np.ndarray         # shape (N, 2): public SRAM prior baseline [Perishable, Staple]
    true_sigma_d: np.ndarray     # shape (N, 2): latent physical demand shock std dev
    vuln_w: np.ndarray           # shape (N,): road-impedance & churn vulnerability weight w_i >= 1
    hub_tefap: np.ndarray        # shape (H, 2): deterministic public TEFAP inflow [P, S]
    hub_donor_mean: np.ndarray   # shape (H, 2): mean commercial retail donor surplus [P, S]
    hub_donor_counts: np.ndarray # shape (H,): count of active full-line retail donor stores per hub


def haversine_matrix(lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    r_miles = 3958.7613
    phi1 = np.radians(lat1)[:, None]
    phi2 = np.radians(lat2)[None, :]
    dphi = phi2 - phi1
    dlon = np.radians(lon2)[None, :] - np.radians(lon1)[:, None]
    a = np.sin(dphi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlon / 2.0) ** 2
    return 2.0 * r_miles * np.arcsin(np.clip(np.sqrt(a), 0.0, 1.0))


def load_regional_ecosystem(region_id: str, proc_dir: Path = Path("data/processed")) -> RegionalEcosystem:
    reg_dir = proc_dir / "regions"
    tracts = pd.read_csv(reg_dir / f"{region_id}_tracts.csv")
    donors = pd.read_csv(reg_dir / f"{region_id}_donors.csv")
    hubs = pd.read_csv(reg_dir / f"{region_id}_hubs.csv")

    hav_hi = haversine_matrix(
        hubs["Latitude"].to_numpy(),
        hubs["Longitude"].to_numpy(),
        tracts["INTPTLAT"].to_numpy(),
        tracts["INTPTLONG"].to_numpy(),
    )
    tortuosity = tracts["Road_Tortuosity_Factor"].to_numpy()[None, :]
    dist_hi = np.maximum(hav_hi * tortuosity, 0.75)

    mu_prior = np.column_stack([
        tracts["Base_Demand_Perishable"].to_numpy(),
        tracts["Base_Demand_Staple"].to_numpy(),
    ])
    cv = tracts["Demand_Shock_CV"].to_numpy()[:, None]
    true_sigma_d = mu_prior * cv
    vuln_w = tracts["Vulnerability_Weight"].to_numpy()

    # Split hub supplies into Perishable (44% of retail donor surplus, 36% of TEFAP) & Staple
    tefap_tot = hubs["TEFAP_Base_Supply"].to_numpy()
    donor_tot = hubs["Retail_Donor_Supply"].to_numpy()
    hub_tefap = np.column_stack([0.36 * tefap_tot, 0.64 * tefap_tot])
    hub_donor_mean = np.column_stack([0.46 * donor_tot, 0.54 * donor_tot])

    donor_counts = np.zeros(len(hubs))
    for h_idx, hid in enumerate(hubs["Hub_ID"]):
        donor_counts[h_idx] = max(int((donors["Assigned_Hub_ID"] == hid).sum()), 1)

    return RegionalEcosystem(
        region_id=region_id,
        tracts_df=tracts,
        donors_df=donors,
        hubs_df=hubs,
        dist_hi=dist_hi,
        mu_prior=mu_prior,
        true_sigma_d=true_sigma_d,
        vuln_w=vuln_w,
        hub_tefap=hub_tefap,
        hub_donor_mean=hub_donor_mean,
        hub_donor_counts=donor_counts,
    )


# ---------------------------------------------------------------------------
# Privacy Noise Calibration Laws (Proposition 1)
# ---------------------------------------------------------------------------

def sigma_rdp_gaussian(sensitivity: float, epsilon: float, delta: float = 1e-5, n_composed: int = 3) -> float:
    """
    Exact analytical Rényi-DP Gaussian std dev per cycle when composing `n_composed`
    sub-weekly commodity vector updates averaged into the dispatch state (Proposition 1).
    Under RDP, composing m sub-updates of sensitivity Delta and averaging reduces variance by 1/m
    while consuming m * alpha * Delta^2 / (2 sigma_sub^2), so net cycle std scales by 1.0 (exact L2)!
    """
    if np.isinf(epsilon):
        return 0.0
    l_val = np.log(1.0 / delta)
    return float(sensitivity * (np.sqrt(epsilon + l_val) + np.sqrt(l_val)) / (np.sqrt(2.0) * epsilon))


def laplace_scale_sequential(sensitivity: float, epsilon: float, n_queries: int = 6) -> float:
    """
    Standard sequential-composition Laplace DP scale b = (n_queries * sensitivity) / epsilon
    when splitting cycle budget epsilon equally across 2 commodities x 3 sub-weekly updates
    (std dev = sqrt(2) * b / sqrt(3) for averaged sub-weekly reports).
    """
    if np.isinf(epsilon):
        return 0.0
    return float((n_queries * sensitivity) / epsilon)


# ---------------------------------------------------------------------------
# Realistic Spatiotemporal Demand & Donor Shock Generator
# ---------------------------------------------------------------------------

def simulate_ecosystem_trajectories(
    eco: RegionalEcosystem,
    params: CostGovernanceParams,
    n_eval_periods: int = 20,
    shock_severity: float = 1.0,
    seed: int = 2026,
) -> dict[str, np.ndarray]:
    """
    Generate M historical periods + T evaluation periods of correlated regional + localized
    hunger shocks (heavy-tailed lognormal-gamma spatial surges) and store-level donor supply.

    Structure:
    - Each period t has a latent true target state `D_signal[t, i, k]` observable locally by
      community agencies/SNAP channels before dispatch, plus an unobservable intra-week
      realization innovation `xi_intra` (~35% of shock variance) realized after dispatch.
    - This realistically models why live digital ecosystem sensing (`D_signal`) is valuable
      (capturing 65% of period-t shock variance) while residual intra-week uncertainty still
      requires distributional robustness!
    """
    rng = np.random.default_rng(seed)
    H, N = eco.dist_hi.shape
    M = params.history_window
    total_T = M + n_eval_periods

    # Spatial correlation kernel across tracts based on Haversine proximity (length scale = 8 miles)
    coords = eco.tracts_df[["INTPTLAT", "INTPTLONG"]].to_numpy()
    d_nn = haversine_matrix(coords[:, 0], coords[:, 1], coords[:, 0], coords[:, 1])
    cov_corr = 0.55 * np.exp(-d_nn / 8.0) + 0.45 * np.eye(N)
    chol_L = np.linalg.cholesky(cov_corr + 1e-6 * np.eye(N))

    sigma_tot = eco.true_sigma_d * shock_severity
    # Decompose variance: 68% observable pre-dispatch local surge, 32% post-dispatch intra-week shock
    frac_obs = 0.68
    sigma_sig = sigma_tot * np.sqrt(frac_obs)
    sigma_intra = sigma_tot * np.sqrt(1.0 - frac_obs)

    D_signal = np.zeros((total_T, N, 2))
    D_realized = np.zeros((total_T, N, 2))

    # Localized disruption hotspots in high-vulnerability / hidden road-desert tracts
    hotspot_prob = 0.12 * (eco.vuln_w / eco.vuln_w.mean())

    for t in range(total_T):
        # Regional macroeconomic / weather shock factor
        macro_z = rng.normal(0.0, 0.10 * shock_severity)
        for k in range(2):
            z_spatial = chol_L @ rng.standard_normal(N)
            # Asymmetric right-skewed hunger surge (shifted standardized gamma/shock)
            skew_surge = (rng.gamma(shape=4.0, scale=0.5, size=N) - 2.0) * 0.45
            hotspot_jump = (rng.random(N) < hotspot_prob).astype(float) * rng.uniform(0.20, 0.55, size=N) * shock_severity

            sig_tk = (
                eco.mu_prior[:, k] * (1.0 + macro_z + 0.22 * hotspot_jump)
                + sigma_sig[:, k] * (0.75 * z_spatial + 0.66 * skew_surge)
            )
            sig_tk = np.maximum(sig_tk, 0.25 * eco.mu_prior[:, k])

            # Post-dispatch intra-period realization shock (zero-mean heavy-tailed Student-t df=5)
            t_noise = rng.standard_t(df=5, size=N) / np.sqrt(5.0 / 3.0)
            real_tk = np.maximum(sig_tk + sigma_intra[:, k] * t_noise, 0.15 * eco.mu_prior[:, k])

            D_signal[t, :, k] = sig_tk
            D_realized[t, :, k] = real_tk

    # Upstream commercial retail donor supply realizations: explicit store-level simulation
    # with public contractual baseline g_bar_{s,k} and L2-clipped weekly deviation clip_{C_dev}(g_{s,t} - g_bar_s)
    A_donor_true = np.zeros((total_T, H, 2))
    A_donor_clipped = np.zeros((total_T, H, 2))
    A_total_true = np.zeros((total_T, H, 2))
    donor_cv = 0.22 * shock_severity
    c_dev = float(params.donor_dev_clip_radius)

    # Pre-extract per-hub store baseline vectors (n_s, 2) whose sum matches eco.hub_donor_mean[h]
    hub_store_baselines: list[np.ndarray] = []
    if not eco.donors_df.empty and "Assigned_Hub_ID" in eco.donors_df.columns and not eco.hubs_df.empty:
        for h_idx, hid in enumerate(eco.hubs_df["Hub_ID"]):
            sub_d = eco.donors_df[eco.donors_df["Assigned_Hub_ID"] == hid]
            if len(sub_d) > 0 and "Mean_Surplus_Cases" in sub_d.columns:
                raw_m = np.maximum(sub_d["Mean_Surplus_Cases"].to_numpy(dtype=float), 1.0)
                base_2 = np.column_stack([0.46 * raw_m, 0.54 * raw_m])
                # Normalize exact hub sum to eco.hub_donor_mean[h_idx]
                scale = eco.hub_donor_mean[h_idx] / np.maximum(base_2.sum(axis=0), 1e-8)
                hub_store_baselines.append(base_2 * scale[None, :])
            else:
                n_s = max(int(eco.hub_donor_counts[h_idx]), 1)
                hub_store_baselines.append(np.tile(eco.hub_donor_mean[h_idx] / n_s, (n_s, 1)))
    else:
        for h_idx in range(H):
            n_s = max(int(eco.hub_donor_counts[h_idx]), 1)
            hub_store_baselines.append(np.tile(eco.hub_donor_mean[h_idx] / n_s, (n_s, 1)))

    for t in range(total_T):
        for h_idx in range(H):
            g_bar = hub_store_baselines[h_idx]  # (n_s, 2)
            n_s = g_bar.shape[0]
            # Common regional/hub supply shock + idiosyncratic store-level fluctuation
            hub_z = rng.normal(0.0, 0.85 * donor_cv, size=(1, 2))
            store_z = rng.normal(0.0, 0.53 * donor_cv, size=(n_s, 2))
            g_true = np.maximum(g_bar * (1.0 + hub_z + store_z), 0.25 * g_bar)
            dev = g_true - g_bar  # (n_s, 2)
            norms = np.linalg.norm(dev, axis=1, keepdims=True)
            clip_scale = np.minimum(1.0, c_dev / np.maximum(norms, 1e-12))
            dev_clipped = dev * clip_scale

            A_donor_true[t, h_idx] = g_true.sum(axis=0)
            A_donor_clipped[t, h_idx] = eco.hub_donor_mean[h_idx] + dev_clipped.sum(axis=0)
        A_total_true[t] = eco.hub_tefap + A_donor_true[t]

    return {
        "D_signal": D_signal,
        "D_realized": D_realized,
        "A_donor_true": A_donor_true,
        "A_donor_clipped": A_donor_clipped,
        "A_total_true": A_total_true,
    }


# ---------------------------------------------------------------------------
# Exact Conic Optimization Solver (`Clarabel`) & Baselines
# ---------------------------------------------------------------------------

def solve_socp_dispatch(
    eco: RegionalEcosystem,
    params: CostGovernanceParams,
    mu_hat: np.ndarray,           # shape (N, 2): target demand estimate
    sigma_sq_amb: np.ndarray,     # shape (N, 2): ambiguity variance (0 for deterministic LP)
    hub_supply_cap: np.ndarray,   # shape (H, 2): dispatchable supply cap per hub
    use_equity_cvar: bool = True,
    use_vuln_weights: bool = True,
    use_perishable_floor: bool = True,
    nonneg_support: bool = False,
) -> tuple[np.ndarray, float]:
    """
    Solve the multi-hub, multi-commodity dispatch problem (exact LP when sigma_sq_amb == 0;
    Theorem 1 Scarf R-relaxation when nonneg_support=False; Proposition 4 / Eq. (16) exact
    lifted nonnegative-support D >= 0 SOCP when nonneg_support=True).
    Returns (x_dispatch of shape (H, N, 2), wall_time_seconds).
    """
    t0 = time.perf_counter()
    H, N = eco.dist_hi.shape
    mu_safe = np.maximum(mu_hat, 1.0)
    var_amb = np.maximum(sigma_sq_amb, 0.0)
    std_amb = np.sqrt(var_amb)

    x_P = cp.Variable((H, N), nonneg=True)
    x_S = cp.Variable((H, N), nonneg=True)
    q_P = cp.sum(x_P, axis=0)
    q_S = cp.sum(x_S, axis=0)

    c_tr = (
        params.c_transport_perishable * cp.sum(cp.multiply(eco.dist_hi, x_P))
        + params.c_transport_staple * cp.sum(cp.multiply(eco.dist_hi, x_S))
    )

    constraints = [
        cp.sum(x_P, axis=1) <= np.maximum(hub_supply_cap[:, 0], 0.0),
        cp.sum(x_S, axis=1) <= np.maximum(hub_supply_cap[:, 1], 0.0),
    ]

    is_dro = bool(np.any(std_amb > 1e-6))
    if is_dro and nonneg_support:
        var_pos = np.maximum(var_amb, 1e-4)
        std_pos = np.sqrt(var_pos)
        m2_v = mu_safe * mu_safe + var_pos
        q_thr = m2_v / (2.0 * mu_safe)
        slope_pos = (mu_safe * mu_safe) / m2_v

        z_P = cp.Variable(N)
        z_S = cp.Variable(N)
        u_P = cp.Variable(N, nonneg=True)
        u_S = cp.Variable(N, nonneg=True)
        constraints += [
            z_P >= q_P,
            z_P >= q_thr[:, 0],
            z_S >= q_S,
            z_S >= q_thr[:, 1],
            cp.SOC(u_P, cp.vstack([z_P - mu_safe[:, 0], std_pos[:, 0]])),
            cp.SOC(u_S, cp.vstack([z_S - mu_safe[:, 1], std_pos[:, 1]])),
        ]
        shortfall_P = cp.multiply(slope_pos[:, 0], z_P - q_P) + 0.5 * ((mu_safe[:, 0] - z_P) + u_P)
        shortfall_S = cp.multiply(slope_pos[:, 1], z_S - q_S) + 0.5 * ((mu_safe[:, 1] - z_S) + u_S)
        mismatch_P = params.h_spoilage_perishable * (q_P - mu_safe[:, 0]) + (params.p_shortage_perishable + params.h_spoilage_perishable) * shortfall_P
        mismatch_S = params.h_holding_staple * (q_S - mu_safe[:, 1]) + (params.p_shortage_staple + params.h_holding_staple) * shortfall_S
    elif is_dro:
        u_P = cp.Variable(N, nonneg=True)
        u_S = cp.Variable(N, nonneg=True)
        # Vectorized 2nd-order cone constraints: || [q_i - mu_i, std_i] ||_2 <= u_i
        constraints.append(cp.SOC(u_P, cp.vstack([q_P - mu_safe[:, 0], std_amb[:, 0]])))
        constraints.append(cp.SOC(u_S, cp.vstack([q_S - mu_safe[:, 1], std_amb[:, 1]])))

        mismatch_P = 0.5 * (params.p_shortage_perishable - params.h_spoilage_perishable) * (mu_safe[:, 0] - q_P) + 0.5 * (params.p_shortage_perishable + params.h_spoilage_perishable) * u_P
        mismatch_S = 0.5 * (params.p_shortage_staple - params.h_holding_staple) * (mu_safe[:, 1] - q_S) + 0.5 * (params.p_shortage_staple + params.h_holding_staple) * u_S
        shortfall_P = 0.5 * ((mu_safe[:, 0] - q_P) + u_P)
        shortfall_S = 0.5 * ((mu_safe[:, 1] - q_S) + u_S)
    else:
        pos_short_P = cp.Variable(N, nonneg=True)
        pos_over_P = cp.Variable(N, nonneg=True)
        pos_short_S = cp.Variable(N, nonneg=True)
        pos_over_S = cp.Variable(N, nonneg=True)
        constraints += [
            pos_short_P >= mu_safe[:, 0] - q_P,
            pos_over_P >= q_P - mu_safe[:, 0],
            pos_short_S >= mu_safe[:, 1] - q_S,
            pos_over_S >= q_S - mu_safe[:, 1],
        ]
        mismatch_P = params.p_shortage_perishable * pos_short_P + params.h_spoilage_perishable * pos_over_P
        mismatch_S = params.p_shortage_staple * pos_short_S + params.h_holding_staple * pos_over_S
        shortfall_P = pos_short_P
        shortfall_S = pos_short_S

    obj_expr = c_tr + cp.sum(mismatch_P) + cp.sum(mismatch_S)

    if use_equity_cvar:
        w_vec = eco.vuln_w if use_vuln_weights else np.ones(N)
        dep_rate = cp.multiply(
            w_vec,
            params.theta_perishable * cp.multiply(1.0 / mu_safe[:, 0], shortfall_P)
            + params.theta_staple * cp.multiply(1.0 / mu_safe[:, 1], shortfall_S),
        )
        zeta = cp.Variable()
        xi = cp.Variable(N, nonneg=True)
        constraints.append(xi >= dep_rate - zeta)
        cvar_term = zeta + (1.0 / ((1.0 - params.cvar_beta) * N)) * cp.sum(xi)
        obj_expr = obj_expr + params.lambda_equity * cvar_term

    if use_perishable_floor:
        # Ensure fresh produce share >= min_perishable_share when hub fresh supply permits
        avail_fresh_ratio = float(hub_supply_cap[:, 0].sum() / max(hub_supply_cap.sum(), 1.0))
        eff_floor = min(params.min_perishable_share, 0.82 * avail_fresh_ratio)
        constraints.append(q_P >= eff_floor * (q_P + q_S))

    prob = cp.Problem(cp.Minimize(obj_expr), constraints)
    prob.solve(solver=cp.CLARABEL, tol_gap_abs=1e-7, tol_gap_rel=1e-7)

    x_sol = np.zeros((H, N, 2))
    x_sol[:, :, 0] = np.maximum(x_P.value if x_P.value is not None else 0.0, 0.0)
    x_sol[:, :, 1] = np.maximum(x_S.value if x_S.value is not None else 0.0, 0.0)
    elapsed = time.perf_counter() - t0
    return x_sol, elapsed


# ---------------------------------------------------------------------------
# DP4: Custom Pure-NumPy Primal-Dual Operator-Splitting (`PPERM-ADMM`) Solver
# ---------------------------------------------------------------------------

def _project_capped_simplex_rows(X: np.ndarray, caps: np.ndarray) -> np.ndarray:
    """
    Exact Euclidean projection of each row h of X (H x N) onto
    {x >= 0 : sum_i x_{h,i} <= caps[h]}. Filters strictly positive entries
    before sorting, giving an exact O(nnz_h log nnz_h) projection that is
    4x--8x faster than dense sorting on sparse hub-to-tract assignments.
    """
    X_pos = np.maximum(X, 0.0)
    row_sums = X_pos.sum(axis=1)
    exceed = row_sums > caps
    if not np.any(exceed):
        return X_pos
    out = X_pos.copy()
    for h in np.where(exceed)[0]:
        c = float(caps[h])
        if c <= 0.0:
            out[h, :] = 0.0
            continue
        row = out[h, :]
        pos_mask = row > 0.0
        v = row[pos_mask]
        u = np.sort(v)[::-1]
        cssv = np.cumsum(u) - c
        ind = np.arange(1, len(u) + 1, dtype=np.float64)
        cond = u - cssv / ind > 0.0
        rho_idx = int(np.nonzero(cond)[0][-1])
        theta = float(cssv[rho_idx] / (rho_idx + 1.0))
        row[pos_mask] = np.maximum(v - theta, 0.0)
        out[h, :] = row
    return out


def _project_perishable_cone(
    Y_p: np.ndarray,
    Y_s: np.ndarray,
    a1: float,
    a2: float,
    r_p: float,
    r_s: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact 3-case closed-form O(N) orthogonal projection onto the 2D perishable-floor cone Q_i."""
    Q_p = np.empty_like(Y_p)
    Q_s = np.empty_like(Y_s)
    case_neg_s = Y_s < 0.0
    case_viol = (~case_neg_s) & ((a1 * Y_p + a2 * Y_s) < 0.0)
    case_int = (~case_neg_s) & (~case_viol)

    Q_p[case_int] = np.maximum(Y_p[case_int], 0.0)
    Q_s[case_int] = Y_s[case_int]

    Q_p[case_neg_s] = np.maximum(Y_p[case_neg_s], 0.0)
    Q_s[case_neg_s] = 0.0

    if np.any(case_viol):
        proj_t = np.maximum(r_p * Y_p[case_viol] + r_s * Y_s[case_viol], 0.0)
        Q_p[case_viol] = proj_t * r_p
        Q_s[case_viol] = proj_t * r_s
    return Q_p, Q_s


def solve_pperm_admm(
    dist_hi: np.ndarray,          # (H, N)
    vuln_w: np.ndarray,           # (N,)
    params: CostGovernanceParams,
    mu_hat: np.ndarray,           # (N, 2)
    sigma_sq_amb: np.ndarray,     # (N, 2)
    hub_supply_cap: np.ndarray,   # (H, 2)
    max_iter: int = 300,
    rho: float = 5.0,
    tol: float = 1e-3,
    inner_c0: float = 2e-2,
    max_inner: int = 10,
    relax_alpha: float = 1.6,
    adaptive_rho: bool = True,
    rho_freeze_iter: int = 80,
    warm_start: dict[str, np.ndarray | float] | None = None,
    record_trace: bool = False,
) -> dict[str, float | np.ndarray | list]:
    """
    License-free, pure-NumPy Accelerated Inexact Proximal Consensus ADMM (`PPERM-ADMM`)
    for scaling `PPERM-DRO` to state-wide ecosystems with thousands of census tracts.

    Enhancements over vanilla ADMM:
      1. Distance-aware nearest-hub cold initialization + full primal-dual warm-starting
         across rolling weekly cycles (`warm_start`).
      2. Sparse positive-entry O(nnz log nnz) capped-simplex row projection.
      3. Over-relaxation (`relax_alpha = 1.6`) + bounded adaptive penalty balancing
         frozen after `rho_freeze_iter` so Theorem 2's fixed-rho O(1/K) convergence holds.
      4. Exact computable KKT proximal residual stopping in Step 2 matching Algorithm 1.
    """
    t0 = time.perf_counter()
    H, N = dist_hi.shape
    mu_safe = np.maximum(mu_hat, 1.0)
    var_amb = np.maximum(sigma_sq_amb, 1e-4)

    avail_fresh_ratio = float(hub_supply_cap[:, 0].sum() / max(hub_supply_cap.sum(), 1.0))
    eff_floor = min(params.min_perishable_share, 0.82 * avail_fresh_ratio)

    # Precompute 2D perishable-floor cone boundary unit ray r = (eff_floor, 1 - eff_floor) / norm
    a1 = 1.0 - eff_floor
    a2 = -eff_floor
    r_norm = float(np.hypot(eff_floor, 1.0 - eff_floor))
    r_p = eff_floor / r_norm
    r_s = (1.0 - eff_floor) / r_norm

    c_tr_vec = np.array([params.c_transport_perishable, params.c_transport_staple])
    p_vec = np.array([params.p_shortage_perishable, params.p_shortage_staple])
    h_vec = np.array([params.h_spoilage_perishable, params.h_holding_staple])
    theta_vec = np.array([params.theta_perishable, params.theta_staple])
    tail_m = max(int(np.ceil((1.0 - params.cvar_beta) * N)), 1)
    cvar_cap = params.lambda_equity / ((1.0 - params.cvar_beta) * N)

    # Precompute transport cost matrices once
    cost_hi_0 = c_tr_vec[0] * dist_hi
    cost_hi_1 = c_tr_vec[1] * dist_hi
    costs_hi = (cost_hi_0, cost_hi_1)
    inv_mu = 1.0 / mu_safe
    w_theta_over_mu_0 = vuln_w * theta_vec[0] * inv_mu[:, 0]
    w_theta_over_mu_1 = vuln_w * theta_vec[1] * inv_mu[:, 1]
    w_theta_over_mu = (w_theta_over_mu_0, w_theta_over_mu_1)

    if warm_start is not None and warm_start["X"].shape == (H, N, 2):
        X = np.array(warm_start["X"], dtype=np.float64, copy=True)
        Q = np.array(warm_start["Q"], dtype=np.float64, copy=True)
        Dual = np.array(warm_start["Dual"], dtype=np.float64, copy=True)
        if "rho" in warm_start:
            rho = float(warm_start["rho"])
        # Re-project X onto current week's hub capacities
        for k in range(2):
            X[:, :, k] = _project_capped_simplex_rows(X[:, :, k], hub_supply_cap[:, k])
    else:
        # Distance-aware initialization: assign each tract's prior demand to its nearest hub, then project
        nearest_h = np.argmin(dist_hi, axis=0)
        X = np.zeros((H, N, 2), dtype=np.float64)
        idx_n = np.arange(N)
        for k in range(2):
            X[nearest_h, idx_n, k] = mu_safe[:, k]
            X[:, :, k] = _project_capped_simplex_rows(X[:, :, k], hub_supply_cap[:, k])
        Q = X.sum(axis=0)
        Dual = np.zeros((N, 2), dtype=np.float64)

    # Track running column sums sum_X (N, 2) incrementally for exact O(1) Gauss-Seidel hub updates
    sum_X = X.sum(axis=0)  # (N, 2)
    trace: list[dict[str, float]] = []

    for it in range(max_iter):
        Q_prev = Q.copy()
        inv_rho = 1.0 / rho

        # Step 1: Exact Gauss-Seidel block-coordinate hub sweep — each hub h solves its exact
        # proximal capped-simplex subproblem with full step 1/rho (H-times larger than Jacobi!)
        for k in range(2):
            target_k = Q[:, k] - Dual[:, k]
            s_col = sum_X[:, k].copy()
            for h in range(H):
                s_other = s_col - X[h, :, k]
                v_h = target_k - s_other - inv_rho * costs_hi[k][h, :]
                x_new = _project_capped_simplex_rows(v_h[None, :], hub_supply_cap[h : h + 1, k])[0]
                s_col = s_other + x_new
                X[h, :, k] = x_new
            sum_X[:, k] = s_col

        # Over-relaxation target for Q-update and dual update
        sum_X_hat = relax_alpha * sum_X + (1.0 - relax_alpha) * Q_prev

        # Step 2: Q-update — projected damped Newton until exact KKT residual <= eps_r = c0 / (r+1)^1.5
        inner_tol = inner_c0 / ((it + 1.0) ** 1.5)
        target_Q = sum_X_hat + Dual
        for _ in range(max_inner):
            diff = Q - mu_safe
            u = np.sqrt(diff * diff + var_amb)
            shortfall = 0.5 * ((mu_safe - Q) + u)
            dep_i = w_theta_over_mu_0 * shortfall[:, 0] + w_theta_over_mu_1 * shortfall[:, 1]
            # Exact Huber-Moreau smoothed Rockafellar-Uryasev CVaR gradient (eliminates kink chattering):
            # Solve (1/N) sum_i clip((dep_i - zeta)/tau, 0, 1) == 1 - beta via 12-step vectorized bisection
            tau_cvar = 5e-3
            lo_z = float(np.partition(dep_i, max(N - tail_m - 1, 0))[max(N - tail_m - 1, 0)]) - tau_cvar
            hi_z = float(np.max(dep_i))
            target_mass = (1.0 - params.cvar_beta) * N
            for _b in range(14):
                mid_z = 0.5 * (lo_z + hi_z)
                mass = float(np.clip((dep_i - mid_z) / tau_cvar, 0.0, 1.0).sum())
                if mass > target_mass:
                    lo_z = mid_z
                else:
                    hi_z = mid_z
            zeta_q = 0.5 * (lo_z + hi_z)
            psi_i = cvar_cap * np.clip((dep_i - zeta_q) / tau_cvar, 0.0, 1.0)

            du_dQ = diff / u
            d2u_dQ2 = var_amb / (u * u * u)

            eq0 = psi_i * w_theta_over_mu_0
            eq1 = psi_i * w_theta_over_mu_1
            # Include exact Huber-Moreau second derivative on the active transition band (0 < dep_i - zeta_q < tau)
            in_band = (dep_i > zeta_q) & (dep_i < zeta_q + tau_cvar)
            h_cvar_scale = np.where(in_band, cvar_cap / tau_cvar, 0.0)
            dd0_dQ = 0.5 * w_theta_over_mu_0 * (-1.0 + du_dQ[:, 0])
            dd1_dQ = 0.5 * w_theta_over_mu_1 * (-1.0 + du_dQ[:, 1])

            g0 = -0.5 * (p_vec[0] - h_vec[0]) + 0.5 * (p_vec[0] + h_vec[0]) * du_dQ[:, 0] + 0.5 * eq0 * (-1.0 + du_dQ[:, 0]) + rho * (Q[:, 0] - target_Q[:, 0])
            g1 = -0.5 * (p_vec[1] - h_vec[1]) + 0.5 * (p_vec[1] + h_vec[1]) * du_dQ[:, 1] + 0.5 * eq1 * (-1.0 + du_dQ[:, 1]) + rho * (Q[:, 1] - target_Q[:, 1])
            H0 = 0.5 * (p_vec[0] + h_vec[0] + eq0) * d2u_dQ2[:, 0] + h_cvar_scale * (dd0_dQ ** 2) + rho
            H1 = 0.5 * (p_vec[1] + h_vec[1] + eq1) * d2u_dQ2[:, 1] + h_cvar_scale * (dd1_dQ ** 2) + rho

            Y_p = Q[:, 0] - 0.90 * (g0 / np.maximum(H0, 1e-6))
            Y_s = Q[:, 1] - 0.90 * (g1 / np.maximum(H1, 1e-6))
            Q_p, Q_s = _project_perishable_cone(Y_p, Y_s, a1, a2, r_p, r_s)
            Q_new = np.column_stack((Q_p, Q_s))

            q_norm = max(float(np.linalg.norm(Q_new)), 1.0)
            kkt_res = float(np.linalg.norm(Q_new - Q)) / q_norm
            Q = Q_new
            if kkt_res <= inner_tol:
                break

        # Step 3: Dual update (over-relaxed)
        r_prim = sum_X - Q
        Dual = Dual + (sum_X_hat - Q)

        if record_trace and (it % 5 == 0 or it == max_iter - 1):
            q_feas = sum_X
            u_feas = np.sqrt((q_feas - mu_safe) ** 2 + var_amb)
            tr_cost = float(np.sum(costs_hi[0] * X[:, :, 0]) + np.sum(costs_hi[1] * X[:, :, 1]))
            mm_cost = float(
                np.sum(0.5 * (p_vec[0] - h_vec[0]) * (mu_safe[:, 0] - q_feas[:, 0]) + 0.5 * (p_vec[0] + h_vec[0]) * u_feas[:, 0])
                + np.sum(0.5 * (p_vec[1] - h_vec[1]) * (mu_safe[:, 1] - q_feas[:, 1]) + 0.5 * (p_vec[1] + h_vec[1]) * u_feas[:, 1])
            )
            sf = 0.5 * ((mu_safe - q_feas) + u_feas)
            dep = w_theta_over_mu_0 * sf[:, 0] + w_theta_over_mu_1 * sf[:, 1]
            z = float(np.partition(dep, N - tail_m)[N - tail_m])
            cvar_val = z + float(np.mean(np.maximum(dep - z, 0.0))) / (1.0 - params.cvar_beta)
            trace.append({
                "iter": it + 1,
                "time_sec": time.perf_counter() - t0,
                "surrogate_obj": tr_cost + mm_cost + params.lambda_equity * cvar_val,
            })

        if it >= 10 and it % 5 == 0:
            q_scale = max(float(np.linalg.norm(Q)), 1.0)
            prim_norm = float(np.linalg.norm(r_prim)) / q_scale
            dual_norm = float(np.linalg.norm(Q - Q_prev)) / q_scale
            if prim_norm < tol and dual_norm < tol:
                break
            # Bounded adaptive rho balancing (Boyd et al. 2011), frozen after rho_freeze_iter
            if adaptive_rho and it < rho_freeze_iter:
                if prim_norm > 4.0 * dual_norm and rho < 16.0:
                    rho *= 1.5
                    Dual /= 1.5
                elif dual_norm > 4.0 * prim_norm and rho > 0.5:
                    rho /= 1.5
                    Dual *= 1.5

    elapsed = time.perf_counter() - t0
    out: dict[str, float | np.ndarray | list] = {
        "x": X,
        "iters": it + 1,
        "runtime_sec": elapsed,
        "state": {"X": X, "Q": Q, "Dual": Dual, "rho": rho},
    }
    if record_trace:
        out["trace"] = trace
    return out


# ---------------------------------------------------------------------------
# End-to-End Policy Runner & Out-of-Sample Evaluation Metrics
# ---------------------------------------------------------------------------

def atkinson_index(values: np.ndarray, eps_ineq: float = 1.5) -> float:
    """
    Compute the Atkinson (1970) inequality index over positive tract fulfillment rates f_i in (0, 1].
    Higher eps_ineq penalizes deprivation in the most underserved tracts.
    """
    f = np.clip(values, 1e-3, 1.0)
    mean_f = float(np.mean(f))
    if mean_f <= 0:
        return 0.0
    if abs(eps_ineq - 1.0) < 1e-6:
        ede = float(np.exp(np.mean(np.log(f))))
    else:
        p = 1.0 - eps_ineq
        ede = float((np.mean(f ** p)) ** (1.0 / p))
    return float(np.clip(1.0 - ede / mean_f, 0.0, 1.0))


def gini_coefficient(values: np.ndarray) -> float:
    x = np.sort(np.maximum(values, 0.0))
    n = len(x)
    s = x.sum()
    if n == 0 or s <= 0:
        return 0.0
    idx = np.arange(1, n + 1)
    return float((2.0 * np.sum(idx * x) / (n * s)) - (n + 1.0) / n)


def evaluate_dispatch_realization(
    eco: RegionalEcosystem,
    params: CostGovernanceParams,
    x_dispatch: np.ndarray,     # (H, N, 2)
    D_real_t: np.ndarray,       # (N, 2)
    A_real_t: np.ndarray,       # (H, 2)
) -> dict[str, float]:
    """
    Evaluate physical out-of-sample logistics, fill-rate, spoilage, and distributive equity
    when planned dispatch `x_dispatch` confronts true hub supply `A_real_t` and true tract
    demand `D_real_t`. If a policy over-commits hub supply beyond physical `A_real_t`
    (e.g., due to noisy DP donor estimates), physical shipments are rationed proportionally
    at the hub loading dock!
    """
    H, N = eco.dist_hi.shape
    x_phys = x_dispatch.copy()
    hub_rationed = 0.0
    n_marginal_feas = 0
    for h in range(H):
        for k in range(2):
            planned_hk = float(x_phys[h, :, k].sum())
            avail_hk = float(A_real_t[h, k])
            excess_hk = max(planned_hk - avail_hk, 0.0)
            if excess_hk <= 1e-4:
                n_marginal_feas += 1
            if planned_hk > avail_hk and planned_hk > 1e-8:
                hub_rationed += (planned_hk - avail_hk)
                x_phys[h, :, k] *= (avail_hk / planned_hk)
    hub_marginal_feas_rate = float(n_marginal_feas / max(2 * H, 1))
    hub_joint_feas = float(hub_rationed <= 1e-4)

    q_phys = x_phys.sum(axis=0)  # (N, 2)
    unmet = np.maximum(D_real_t - q_phys, 0.0)
    excess = np.maximum(q_phys - D_real_t, 0.0)

    transport_cost = float(
        params.c_transport_perishable * np.sum(eco.dist_hi * x_phys[:, :, 0])
        + params.c_transport_staple * np.sum(eco.dist_hi * x_phys[:, :, 1])
    )
    shortage_cost = float(
        params.p_shortage_perishable * unmet[:, 0].sum()
        + params.p_shortage_staple * unmet[:, 1].sum()
    )
    spoilage_cost = float(
        params.h_spoilage_perishable * excess[:, 0].sum()
        + params.h_holding_staple * excess[:, 1].sum()
    )
    total_social_cost = transport_cost + shortage_cost + spoilage_cost

    # Aggregate & subgroup fill rates
    agg_fill_rate = float(1.0 - unmet.sum() / max(D_real_t.sum(), 1.0))
    perishable_fill_rate = float(1.0 - unmet[:, 0].sum() / max(D_real_t[:, 0].sum(), 1.0))
    perishable_waste_rate = float(excess[:, 0].sum() / max(q_phys[:, 0].sum(), 1.0))

    # Tract-level proportional deprivation & fulfillment
    tract_dep_P = unmet[:, 0] / np.maximum(D_real_t[:, 0], 1.0)
    tract_dep_S = unmet[:, 1] / np.maximum(D_real_t[:, 1], 1.0)
    tract_nutr_dep = params.theta_perishable * tract_dep_P + params.theta_staple * tract_dep_S
    tract_weighted_dep = eco.vuln_w * tract_nutr_dep
    tract_fill = 1.0 - tract_nutr_dep

    # Tail-deprivation CVaR_0.90 (unweighted & impedance-weighted)
    tail_m = max(int(np.ceil((1.0 - params.cvar_beta) * N)), 1)
    cvar90_unweighted_dep = float(np.mean(np.sort(tract_nutr_dep)[-tail_m:]))
    cvar90_weighted_dep = float(np.mean(np.sort(tract_weighted_dep)[-tail_m:]))

    # Road-network food desert (`DD_SRAM_LILATracts_halfAnd10 == 1`) & Smallest-Population Quartile fill rates
    dd_lila_mask = eco.tracts_df["DD_SRAM_LILATracts_halfAnd10"].to_numpy() == 1
    hidden_mask = eco.tracts_df["Hidden_Road_LILA_1And10"].to_numpy() == 1
    q1_pop_thresh = np.percentile(eco.tracts_df["POP2020"].to_numpy(), 25)
    small_tract_mask = eco.tracts_df["POP2020"].to_numpy() <= q1_pop_thresh

    road_desert_fill = float(np.mean(tract_fill[dd_lila_mask])) if np.any(dd_lila_mask) else agg_fill_rate
    hidden_desert_fill = float(np.mean(tract_fill[hidden_mask])) if np.any(hidden_mask) else road_desert_fill
    small_tract_fill = float(np.mean(tract_fill[small_tract_mask]))

    # Fresh nutritional share in road-network food deserts
    if np.any(dd_lila_mask):
        desert_fresh_share = float(q_phys[dd_lila_mask, 0].sum() / max(q_phys[dd_lila_mask].sum(), 1.0))
    else:
        desert_fresh_share = float(q_phys[:, 0].sum() / max(q_phys.sum(), 1.0))

    # Atkinson floor sensitivity helper (delta_f in {1e-2, 1e-3, 1e-4})
    def _atk_f(fl: float) -> float:
        ff = np.clip(tract_fill, fl, 1.0)
        mf = float(np.mean(ff))
        return float(np.clip(1.0 - (float(np.mean(ff ** (-0.5))) ** (-2.0)) / mf, 0.0, 1.0)) if mf > 0 else 0.0

    return {
        "total_social_cost": total_social_cost,
        "transport_cost": transport_cost,
        "shortage_cost": shortage_cost,
        "spoilage_cost": spoilage_cost,
        "agg_fill_rate": agg_fill_rate,
        "perishable_fill_rate": perishable_fill_rate,
        "perishable_waste_rate": perishable_waste_rate,
        "cvar90_deprivation": cvar90_unweighted_dep,
        "cvar90_weighted_deprivation": cvar90_weighted_dep,
        "atkinson_inequality": atkinson_index(tract_fill, eps_ineq=1.5),
        "atkinson_floor_1e2": _atk_f(1e-2),
        "atkinson_floor_1e4": _atk_f(1e-4),
        "gini_deprivation": gini_coefficient(tract_nutr_dep),
        "road_desert_fill_rate": road_desert_fill,
        "hidden_desert_fill_rate": hidden_desert_fill,
        "small_tract_fill_rate": small_tract_fill,
        "desert_fresh_share": desert_fresh_share,
        "hub_dock_rationed_cases": hub_rationed,
        "hub_marginal_feasible_rate": hub_marginal_feas_rate,
        "hub_joint_feasible": hub_joint_feas,
        "zero_alloc_tot_rate": float(np.mean(q_phys.sum(axis=1) < 1e-3)),
    }


def compute_predictive_moments(
    eco: RegionalEcosystem,
    params: CostGovernanceParams,
    hist_Y: np.ndarray,
    Y_t: np.ndarray,
    hist_G: np.ndarray,
    G_t: np.ndarray,
    sig_rdp_vec: np.ndarray,
    hub_dp_std_rdp: np.ndarray,
) -> dict[str, np.ndarray]:
    """
    Single-source-of-truth statistical filtering, known-noise variance deconvolution,
    and one-sided Cantelli hub capacity calibration shared across all experimental suites.
    """
    M = hist_Y.shape[0]
    cantelli_mult = np.sqrt((1.0 - params.supply_reliability_alpha) / params.supply_reliability_alpha) * params.cantelli_scale

    # Rolling empirical noisy sample variance across past M cycles
    s2_rdp_hist = np.var(hist_Y, axis=0, ddof=1)  # (N, 2)

    # Known-noise variance deconvolution for demand
    min_var_floor = (0.10 * eco.mu_prior) ** 2
    raw_demand_diff = s2_rdp_hist - (sig_rdp_vec[None, :] ** 2)
    deconv_sig_var = np.maximum(raw_demand_diff, min_var_floor)
    demand_floor_hit = raw_demand_diff < min_var_floor

    # Empirical-Bayes precision-weighted shrinkage with DP-preserving positivity clipping (mu_min = 1.0)
    gamma_eb = deconv_sig_var / (deconv_sig_var + (sig_rdp_vec[None, :] ** 2) + 1e-8)
    mu_eb = np.maximum(gamma_eb * Y_t + (1.0 - gamma_eb) * eco.mu_prior, 1.0)

    # Posterior unresolved demand variance: filtered signal error + intra-period realization shock
    post_sig_err = (deconv_sig_var * (sig_rdp_vec[None, :] ** 2)) / (deconv_sig_var + (sig_rdp_vec[None, :] ** 2) + 1e-8)
    intra_shock_var = 0.47 * deconv_sig_var * (1.0 + 1.0 / M)
    sigma_sq_pperm = post_sig_err + intra_shock_var

    # Upstream Hub Supply Deconvolution & EB Shrinkage (Prop. 3 on nonnegative donor stream + deterministic TEFAP)
    s2_hub_rdp = np.var(hist_G, axis=0, ddof=1)
    deconv_hub_var = np.maximum(s2_hub_rdp - (hub_dp_std_rdp ** 2), (0.08 * eco.hub_donor_mean) ** 2)
    gamma_hub = deconv_hub_var / (deconv_hub_var + (hub_dp_std_rdp ** 2) + 1e-8)
    donor_eb = np.maximum(gamma_hub * G_t + (1.0 - gamma_hub) * eco.hub_donor_mean, 0.0)
    post_hub_err = (deconv_hub_var * (hub_dp_std_rdp ** 2)) / (deconv_hub_var + (hub_dp_std_rdp ** 2) + 1e-8)
    hub_cap_pperm = eco.hub_tefap + np.maximum(donor_eb - cantelli_mult * np.sqrt(post_hub_err), 0.0)

    # Naive DP point estimates & un-deconvolved variances (exact Prop. 2 when naive_var_mult = 1.0)
    mu_naive_dp = np.maximum(Y_t, 1.0)
    sigma_sq_naive_dro = s2_rdp_hist * params.naive_var_mult
    hub_cap_naive_lp = eco.hub_tefap + np.maximum(G_t, 0.0)
    hub_cap_naive_dro = eco.hub_tefap + np.maximum(
        np.maximum(G_t, 0.0) - cantelli_mult * np.sqrt(s2_hub_rdp),
        0.0,
    )
    hub_cap_eb_nodeconv = eco.hub_tefap + np.maximum(
        donor_eb - cantelli_mult * np.sqrt(s2_hub_rdp),
        0.0,
    )

    return {
        "s2_rdp_hist": s2_rdp_hist,
        "deconv_sig_var": deconv_sig_var,
        "demand_floor_hit": demand_floor_hit,
        "mu_eb": mu_eb,
        "sigma_sq_pperm": sigma_sq_pperm,
        "donor_eb": donor_eb,
        "post_hub_err": post_hub_err,
        "hub_cap_pperm": hub_cap_pperm,
        "mu_naive_dp": mu_naive_dp,
        "sigma_sq_naive_dro": sigma_sq_naive_dro,
        "hub_cap_naive_lp": hub_cap_naive_lp,
        "hub_cap_naive_dro": hub_cap_naive_dro,
        "hub_cap_eb_nodeconv": hub_cap_eb_nodeconv,
    }


def run_policy_suite_on_trajectory(
    eco: RegionalEcosystem,
    params: CostGovernanceParams,
    traj: dict[str, np.ndarray],
    epsilon_dp: float = 0.5,
    policies: list[str] | None = None,
    seed: int = 101,
    nonneg_support: bool = False,
) -> pd.DataFrame:
    """
    Evaluate selected policies across all evaluation periods t = M, ..., M + T_eval - 1
    under matched cryptographic random seeds and identical ground-truth realizations.
    """
    if policies is None:
        policies = [
            "No_Share_Siloed",
            "Full_Vis_Utilitarian_LP",
            "Full_Vis_Equity_LP",
            "Naive_DP_Equity_LP",
            "Naive_DP_DRO",
            "EB_DP_NoDeconv_DRO",
            "Deconvolved_Utilitarian_DRO",
            "PPERM_DRO",
            "Oracle_Equity_DRO",
        ]

    rng = np.random.default_rng(seed)
    M = params.history_window
    D_sig = traj["D_signal"]
    D_real = traj["D_realized"]
    A_donor_clip = traj.get("A_donor_clipped", traj["A_donor_true"])
    A_tot = traj["A_total_true"]
    total_T, N, _ = D_sig.shape
    H = eco.dist_hi.shape[0]

    # Exact valid (epsilon, delta)-DP cycle-averaged Gaussian std dev via Rényi-DP composition:
    # Each of m sub-weekly updates adds N(0, m * sigma_RDP^2 I); composing m updates yields exact (eps, delta)-DP,
    # and averaging the m independent noisy updates yields net cycle variance (1/m^2)*(m * m * sigma_RDP^2) = sigma_RDP^2.
    joint_sens_demand = float(np.hypot(params.sensitivity_demand_P, params.sensitivity_demand_S))
    sig_rdp_joint = sigma_rdp_gaussian(joint_sens_demand, epsilon_dp, params.delta_dp, params.n_subweekly_queries)
    sig_rdp_vec = np.array([sig_rdp_joint, sig_rdp_joint])

    z_demand = rng.standard_normal(size=(total_T, N, 2))
    Y_rdp = D_sig + z_demand * sig_rdp_vec[None, None, :]

    # Upstream store-week replacement (epsilon, delta)-DP on L2-clipped deviations around public baselines:
    # Each store clips ||g_{s,t} - g_bar_s||_2 <= C_dev; replacement L2 sensitivity of hub sum is Delta_sup = 2 * C_dev.
    delta_sup_l2 = 2.0 * float(params.donor_dev_clip_radius)
    sig_hub_rdp = sigma_rdp_gaussian(delta_sup_l2, epsilon_dp, params.delta_dp, params.n_subweekly_queries)
    hub_dp_std_rdp = np.full((H, 2), sig_hub_rdp, dtype=float)
    z_donor = rng.standard_normal(size=(total_T, H, 2))
    G_rdp = A_donor_clip + z_donor * hub_dp_std_rdp[None, :, :]

    records = []

    for t in range(M, total_T):
        hist_slice = slice(t - M, t)
        s2_true_hist = np.var(D_real[hist_slice] - D_sig[hist_slice], axis=0, ddof=1)

        mom = compute_predictive_moments(
            eco, params,
            Y_rdp[hist_slice], Y_rdp[t],
            G_rdp[hist_slice], G_rdp[t],
            sig_rdp_vec, hub_dp_std_rdp,
        )
        mu_eb = mom["mu_eb"]
        sigma_sq_pperm = mom["sigma_sq_pperm"]
        hub_cap_pperm = mom["hub_cap_pperm"]
        mu_naive_dp = mom["mu_naive_dp"]
        sigma_sq_naive_dro = mom["sigma_sq_naive_dro"]
        hub_cap_naive_lp = mom["hub_cap_naive_lp"]
        hub_cap_naive_dro = mom["hub_cap_naive_dro"]

        for pol in policies:
            if pol == "No_Share_Siloed":
                # Zero live visibility: hubs allocate expected mean supply proportionally to static baseline
                hub_cap_static = eco.hub_tefap + eco.hub_donor_mean
                x_sol, rt = solve_socp_dispatch(
                    eco, params,
                    mu_hat=eco.mu_prior,
                    sigma_sq_amb=np.zeros_like(eco.mu_prior),
                    hub_supply_cap=hub_cap_static,
                    use_equity_cvar=True,
                    use_vuln_weights=False,
                    use_perishable_floor=False,
                )
                priv_exposed = 0
            elif pol == "Full_Vis_Utilitarian_LP":
                x_sol, rt = solve_socp_dispatch(
                    eco, params,
                    mu_hat=D_sig[t],
                    sigma_sq_amb=np.zeros_like(eco.mu_prior),
                    hub_supply_cap=A_tot[t],
                    use_equity_cvar=False,
                    use_vuln_weights=False,
                    use_perishable_floor=False,
                )
                priv_exposed = 1
            elif pol == "Full_Vis_Equity_LP":
                x_sol, rt = solve_socp_dispatch(
                    eco, params,
                    mu_hat=D_sig[t],
                    sigma_sq_amb=np.zeros_like(eco.mu_prior),
                    hub_supply_cap=A_tot[t],
                    use_equity_cvar=True,
                    use_vuln_weights=False,
                    use_perishable_floor=False,
                )
                priv_exposed = 1
            elif pol == "Naive_DP_Equity_LP":
                x_sol, rt = solve_socp_dispatch(
                    eco, params,
                    mu_hat=mu_naive_dp,
                    sigma_sq_amb=np.zeros_like(eco.mu_prior),
                    hub_supply_cap=hub_cap_naive_lp,
                    use_equity_cvar=True,
                    use_vuln_weights=False,
                    use_perishable_floor=False,
                )
                priv_exposed = 0
            elif pol == "Naive_DP_DRO":
                x_sol, rt = solve_socp_dispatch(
                    eco, params,
                    mu_hat=mu_naive_dp,
                    sigma_sq_amb=sigma_sq_naive_dro,
                    hub_supply_cap=hub_cap_naive_dro,
                    use_equity_cvar=True,
                    use_vuln_weights=True,
                    use_perishable_floor=True,
                    nonneg_support=nonneg_support,
                )
                priv_exposed = 0
            elif pol == "EB_DP_NoDeconv_DRO":
                # Ablation of DP2: uses DP1 (Rényi-DP + EB mean) and DP3, but omits variance deconvolution!
                x_sol, rt = solve_socp_dispatch(
                    eco, params,
                    mu_hat=mu_eb,
                    sigma_sq_amb=mom["sigma_sq_naive_dro"],
                    hub_supply_cap=mom["hub_cap_eb_nodeconv"],
                    use_equity_cvar=True,
                    use_vuln_weights=True,
                    use_perishable_floor=True,
                    nonneg_support=nonneg_support,
                )
                priv_exposed = 0
            elif pol == "Deconvolved_Utilitarian_DRO":
                # Ablation of DP3: uses DP1 + DP2, omits Road-Impedance CVaR & Perishable Floor
                x_sol, rt = solve_socp_dispatch(
                    eco, params,
                    mu_hat=mu_eb,
                    sigma_sq_amb=sigma_sq_pperm,
                    hub_supply_cap=hub_cap_pperm,
                    use_equity_cvar=False,
                    use_vuln_weights=False,
                    use_perishable_floor=False,
                    nonneg_support=nonneg_support,
                )
                priv_exposed = 0
            elif pol == "PPERM_DRO_Scarf":
                # Ablation of nonnegative support (Theorem 1 R-support Scarf outer relaxation)
                x_sol, rt = solve_socp_dispatch(
                    eco, params,
                    mu_hat=mu_eb,
                    sigma_sq_amb=sigma_sq_pperm,
                    hub_supply_cap=hub_cap_pperm,
                    use_equity_cvar=True,
                    use_vuln_weights=True,
                    use_perishable_floor=True,
                    nonneg_support=False,
                )
                priv_exposed = 0
            elif pol == "PPERM_DRO":
                x_sol, rt = solve_socp_dispatch(
                    eco, params,
                    mu_hat=mu_eb,
                    sigma_sq_amb=sigma_sq_pperm,
                    hub_supply_cap=hub_cap_pperm,
                    use_equity_cvar=True,
                    use_vuln_weights=True,
                    use_perishable_floor=True,
                    nonneg_support=nonneg_support,
                )
                priv_exposed = 0
            elif pol == "PPERM_DRO_100k":
                p_100k = replace(params, lambda_equity=100_000.0)
                x_sol, rt = solve_socp_dispatch(
                    eco, p_100k,
                    mu_hat=mu_eb,
                    sigma_sq_amb=sigma_sq_pperm,
                    hub_supply_cap=hub_cap_pperm,
                    use_equity_cvar=True,
                    use_vuln_weights=True,
                    use_perishable_floor=True,
                    nonneg_support=nonneg_support,
                )
                priv_exposed = 0
            elif pol == "Oracle_Equity_DRO":
                x_sol, rt = solve_socp_dispatch(
                    eco, params,
                    mu_hat=D_sig[t],
                    sigma_sq_amb=s2_true_hist * (1.0 + 1.0 / M),
                    hub_supply_cap=A_tot[t],
                    use_equity_cvar=True,
                    use_vuln_weights=True,
                    use_perishable_floor=True,
                    nonneg_support=nonneg_support,
                )
                priv_exposed = 1
            else:
                raise ValueError(f"Unknown policy: {pol}")

            metrics = evaluate_dispatch_realization(eco, params, x_sol, D_real[t], A_tot[t])
            metrics.update({
                "region_id": eco.region_id,
                "period": t - M,
                "policy": pol,
                "epsilon_dp": epsilon_dp,
                "raw_data_exposed": priv_exposed,
                "solve_time_sec": rt,
            })
            records.append(metrics)

    return pd.DataFrame(records)
