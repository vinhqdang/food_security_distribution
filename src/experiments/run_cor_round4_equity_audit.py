#!/usr/bin/env python3
"""
COR Round-4 Equity & Regime-Transition Audit:
  Part A (P0): Exact Nonnegative-Support (D >= 0) Fairness Pareto Frontier (Table 8 Panel B)
    Sweeps lambda_equity in {0, 3000, 8000, 18000, 35000, 60000, 100000} under exact D >= 0 SOCP
    across Baltimore_Urban_MD, Mississippi_Delta_MS, Appalachia_Coalfield_KY (12 eval weeks, eps=0.5),
    matching run_exp3_pareto_frontier() bit-for-bit, and recording Social Cost, Transport,
    Perishable Waste, Tail CVaR, Desert Fill, Q1 Fill, Atkinson A_1.5, and Zero-Allocation / Lower-Tail Fill rates.
    Saves `results/exp3_pareto_nonneg_exact.csv`.

  Part B (P1): Regime-Stratified Zero-Allocation & Lower-Tail Fill Diagnostic (Proposition 2 Validation)
    Across all 4 US regional ecosystems (16 eval weeks each, eps=0.5), stratifies tract-weeks by
    Moderate Uncertainty (Regime I: Sigma_P < (p_P/h_P)*mu_P^2) vs. Extreme Uncertainty
    (Regime II: Sigma_P >= (p_P/h_P)*mu_P^2) for Naive_DP_DRO, EB_DP_NoDeconv_DRO,
    PPERM_DRO (exact D >= 0), and PPERM_DRO_Scarf (R-relaxation).
    Reports # tract-weeks, zero-allocation rate (q_P+q_S < 1e-3 and q_P < 1e-3),
    fill < 10% / < 25% / < 50%, mean fill rate, and regime-specific perishable waste rate.
    Saves `results/exp1_regime_zero_alloc_audit.csv`.
"""

from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from dataclasses import replace
from pathlib import Path
import time

import numpy as np
import pandas as pd

from src.models.pperm_dro import (
    CostGovernanceParams,
    load_regional_ecosystem,
    simulate_ecosystem_trajectories,
    sigma_rdp_gaussian,
    solve_socp_dispatch,
    evaluate_dispatch_realization,
)
from src.experiments.run_all_experiments import REGIONS

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)


def _compute_tract_diagnostics(
    eco,
    params: CostGovernanceParams,
    x_dispatch: np.ndarray,
    D_real_t: np.ndarray,
    A_real_t: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return physical (q_phys, tract_fill, excess_P, q_phys_P) after dock rationing."""
    H, N = eco.dist_hi.shape
    x_phys = x_dispatch.copy()
    for h in range(H):
        for k in range(2):
            planned_hk = float(x_phys[h, :, k].sum())
            avail_hk = float(A_real_t[h, k])
            if planned_hk > avail_hk and planned_hk > 1e-8:
                x_phys[h, :, k] *= (avail_hk / planned_hk)
    q_phys = x_phys.sum(axis=0)  # (N, 2)
    unmet = np.maximum(D_real_t - q_phys, 0.0)
    excess = np.maximum(q_phys - D_real_t, 0.0)
    tract_dep_P = unmet[:, 0] / np.maximum(D_real_t[:, 0], 1.0)
    tract_dep_S = unmet[:, 1] / np.maximum(D_real_t[:, 1], 1.0)
    tract_nutr_dep = params.theta_perishable * tract_dep_P + params.theta_staple * tract_dep_S
    tract_fill = 1.0 - tract_nutr_dep
    return q_phys, tract_fill, excess[:, 0], q_phys[:, 0]


def _generate_dp_streams(eco, params: CostGovernanceParams, traj: dict[str, np.ndarray], epsilon_dp: float, seed: int):
    rng = np.random.default_rng(seed)
    D_sig = traj["D_signal"]
    A_donor_clip = traj.get("A_donor_clipped", traj["A_donor_true"])
    total_T, N, _ = D_sig.shape
    H = eco.dist_hi.shape[0]

    joint_sens_demand = float(np.hypot(params.sensitivity_demand_P, params.sensitivity_demand_S))
    sig_rdp_joint = sigma_rdp_gaussian(joint_sens_demand, epsilon_dp, params.delta_dp, params.n_subweekly_queries)
    sig_rdp_vec = np.array([sig_rdp_joint, sig_rdp_joint])

    z_demand = rng.standard_normal(size=(total_T, N, 2))
    Y_rdp = D_sig + z_demand * sig_rdp_vec[None, None, :]

    delta_sup_l2 = 2.0 * float(params.donor_dev_clip_radius)
    sig_hub_rdp = sigma_rdp_gaussian(delta_sup_l2, epsilon_dp, params.delta_dp, params.n_subweekly_queries)
    hub_dp_std_rdp = np.full((H, 2), sig_hub_rdp, dtype=float)
    z_donor = rng.standard_normal(size=(total_T, H, 2))
    G_rdp = A_donor_clip + z_donor * hub_dp_std_rdp[None, :, :]
    return Y_rdp, G_rdp, sig_rdp_vec, hub_dp_std_rdp


def _compute_period_moments(eco, params: CostGovernanceParams, Y_rdp, G_rdp, sig_rdp_vec, hub_dp_std_rdp, t: int):
    M = params.history_window
    hist_slice = slice(t - M, t)
    cantelli_mult = np.sqrt((1.0 - params.supply_reliability_alpha) / params.supply_reliability_alpha) * params.cantelli_scale

    s2_rdp_hist = np.var(Y_rdp[hist_slice], axis=0, ddof=1)
    min_var_floor = (0.10 * eco.mu_prior) ** 2
    deconv_sig_var = np.maximum(s2_rdp_hist - (sig_rdp_vec[None, :] ** 2), min_var_floor)
    gamma_eb = deconv_sig_var / (deconv_sig_var + (sig_rdp_vec[None, :] ** 2) + 1e-8)
    mu_eb = np.maximum(gamma_eb * Y_rdp[t] + (1.0 - gamma_eb) * eco.mu_prior, 1.0)
    post_sig_err = (deconv_sig_var * (sig_rdp_vec[None, :] ** 2)) / (deconv_sig_var + (sig_rdp_vec[None, :] ** 2) + 1e-8)
    intra_shock_var = 0.47 * deconv_sig_var * (1.0 + 1.0 / M)
    sigma_sq_pperm = post_sig_err + intra_shock_var

    s2_hub_rdp = np.var(G_rdp[hist_slice], axis=0, ddof=1)
    deconv_hub_var = np.maximum(s2_hub_rdp - (hub_dp_std_rdp ** 2), (0.08 * eco.hub_donor_mean) ** 2)
    gamma_hub = deconv_hub_var / (deconv_hub_var + (hub_dp_std_rdp ** 2) + 1e-8)
    donor_eb = np.maximum(gamma_hub * G_rdp[t] + (1.0 - gamma_hub) * eco.hub_donor_mean, 0.0)
    post_hub_err = (deconv_hub_var * (hub_dp_std_rdp ** 2)) / (deconv_hub_var + (hub_dp_std_rdp ** 2) + 1e-8)
    hub_cap_pperm = eco.hub_tefap + np.maximum(donor_eb - cantelli_mult * np.sqrt(post_hub_err), 0.0)

    mu_naive_dp = np.maximum(Y_rdp[t], 1.0)
    sigma_sq_naive_dro = s2_rdp_hist * params.naive_var_mult
    hub_cap_naive_dro = eco.hub_tefap + np.maximum(
        np.maximum(G_rdp[t], 0.0) - cantelli_mult * np.sqrt(s2_hub_rdp),
        0.0,
    )
    return mu_eb, sigma_sq_pperm, hub_cap_pperm, mu_naive_dp, sigma_sq_naive_dro, hub_cap_naive_dro


def run_part_a_exact_pareto() -> pd.DataFrame:
    print("\n=== Part A: Exact D >= 0 Fairness Pareto Frontier (Table 8 Panel B) ===", flush=True)
    t0 = time.perf_counter()
    lambdas = [0.0, 3000.0, 8000.0, 18000.0, 35000.0, 60000.0, 100000.0]
    pareto_regions = ["Baltimore_Urban_MD", "Mississippi_Delta_MS", "Appalachia_Coalfield_KY"]
    eps_dp = 0.5
    rows = []

    for reg_id in pareto_regions:
        eco = load_regional_ecosystem(reg_id)
        base_params = CostGovernanceParams()
        traj = simulate_ecosystem_trajectories(eco, base_params, n_eval_periods=12, seed=2026)
        D_real = traj["D_realized"]
        A_tot = traj["A_total_true"]
        M = base_params.history_window
        total_T = D_real.shape[0]
        Y_rdp, G_rdp, sig_rdp_vec, hub_dp_std_rdp = _generate_dp_streams(eco, base_params, traj, eps_dp, seed=303)

        for lam in lambdas:
            p_lam = replace(base_params, lambda_equity=lam)
            for t in range(M, total_T):
                mu_eb, sig_sq_pperm, hub_cap_pperm, _, _, _ = _compute_period_moments(
                    eco, p_lam, Y_rdp, G_rdp, sig_rdp_vec, hub_dp_std_rdp, t
                )
                x_disp, _ = solve_socp_dispatch(
                    eco, p_lam, mu_eb, sig_sq_pperm, hub_cap_pperm,
                    use_equity_cvar=(lam > 0.0), nonneg_support=True
                )
                m = evaluate_dispatch_realization(eco, p_lam, x_disp, D_real[t], A_tot[t])
                q_phys, tract_fill, _, _ = _compute_tract_diagnostics(
                    eco, p_lam, x_disp, D_real[t], A_tot[t]
                )
                m.update({
                    "region_id": reg_id,
                    "period": t - M,
                    "lambda_equity": lam,
                    "zero_alloc_tot_rate": float(np.mean(q_phys.sum(axis=1) < 1e-3)),
                    "zero_alloc_P_rate": float(np.mean(q_phys[:, 0] < 1e-3)),
                    "fill_lt_10_rate": float(np.mean(tract_fill < 0.10)),
                    "fill_lt_25_rate": float(np.mean(tract_fill < 0.25)),
                    "fill_lt_50_rate": float(np.mean(tract_fill < 0.50)),
                })
                rows.append(m)

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "exp3_pareto_nonneg_exact.csv", index=False)

    print(f"Completed Part A in {time.perf_counter() - t0:.1f}s. Summary by lambda_equity:", flush=True)
    cols = [
        "total_social_cost", "transport_cost", "perishable_waste_rate",
        "cvar90_weighted_deprivation", "road_desert_fill_rate",
        "small_tract_fill_rate", "atkinson_inequality",
        "zero_alloc_tot_rate", "fill_lt_10_rate", "fill_lt_25_rate",
    ]
    g = df.groupby("lambda_equity")[cols].mean()
    for lam, r in g.iterrows():
        print(
            f"  lam={lam:8,.0f} | Cost=${r['total_social_cost']:9,.0f} | Trans=${r['transport_cost']:6,.0f} | "
            f"Waste={100*r['perishable_waste_rate']:4.2f}% | CVaR={r['cvar90_weighted_deprivation']:.3f} | "
            f"Desert={100*r['road_desert_fill_rate']:5.2f}% | Q1={100*r['small_tract_fill_rate']:5.2f}% | "
            f"Atk={r['atkinson_inequality']:.4f} | ZeroTot={100*r['zero_alloc_tot_rate']:4.2f}% | "
            f"<10%={100*r['fill_lt_10_rate']:4.2f}% | <25%={100*r['fill_lt_25_rate']:4.2f}%",
            flush=True,
        )
    return df


def run_part_b_regime_audit() -> pd.DataFrame:
    print("\n=== Part B: Regime-Stratified Zero-Allocation & Lower-Tail Fill Diagnostic (4 Regions) ===", flush=True)
    t0 = time.perf_counter()
    eps_dp = 0.5
    policies = ["Naive_DP_DRO", "EB_DP_NoDeconv_DRO", "PPERM_DRO", "PPERM_DRO_Scarf"]
    tract_rows = []

    for reg_id in REGIONS:
        eco = load_regional_ecosystem(reg_id)
        params = CostGovernanceParams()
        traj = simulate_ecosystem_trajectories(eco, params, n_eval_periods=16, shock_severity=1.0, seed=2026)
        D_real = traj["D_realized"]
        A_tot = traj["A_total_true"]
        M = params.history_window
        total_T = D_real.shape[0]
        Y_rdp, G_rdp, sig_rdp_vec, hub_dp_std_rdp = _generate_dp_streams(eco, params, traj, eps_dp, seed=2026 + 77)

        p_over_h = params.p_shortage_perishable / params.h_spoilage_perishable  # 2.0
        q1_pop_thresh = np.percentile(eco.tracts_df["POP2020"].to_numpy(), 25)
        is_q1 = eco.tracts_df["POP2020"].to_numpy() <= q1_pop_thresh

        for t in range(M, total_T):
            mu_eb, sig_sq_pperm, hub_cap_pperm, mu_naive_dp, sig_sq_naive_dro, hub_cap_naive_dro = _compute_period_moments(
                eco, params, Y_rdp, G_rdp, sig_rdp_vec, hub_dp_std_rdp, t
            )

            configs = {
                "Naive_DP_DRO": (mu_naive_dp, sig_sq_naive_dro, hub_cap_naive_dro, True),
                "EB_DP_NoDeconv_DRO": (mu_eb, sig_sq_naive_dro, hub_cap_naive_dro, True),
                "PPERM_DRO": (mu_eb, sig_sq_pperm, hub_cap_pperm, True),
                "PPERM_DRO_Scarf": (mu_eb, sig_sq_pperm, hub_cap_pperm, False),
            }

            for pol in policies:
                mu_in, sig_in, cap_in, use_nonneg = configs[pol]
                x_disp, _ = solve_socp_dispatch(eco, params, mu_in, sig_in, cap_in, use_equity_cvar=True, nonneg_support=use_nonneg)
                q_phys, tract_fill, excess_P, q_phys_P = _compute_tract_diagnostics(
                    eco, params, x_disp, D_real[t], A_tot[t]
                )
                mu_P_safe = np.maximum(mu_in[:, 0], 1.0)
                crit_P = p_over_h * (mu_P_safe ** 2)
                is_regime2 = sig_in[:, 0] >= crit_P

                N = len(tract_fill)
                for i in range(N):
                    tract_rows.append({
                        "region_id": reg_id,
                        "period": t - M,
                        "policy": pol,
                        "is_regime2": int(is_regime2[i]),
                        "is_q1": int(is_q1[i]),
                        "zero_tot": int((q_phys[i, 0] + q_phys[i, 1]) < 1e-3),
                        "zero_P": int(q_phys_P[i] < 1e-3),
                        "fill_lt_10": int(tract_fill[i] < 0.10),
                        "fill_lt_25": int(tract_fill[i] < 0.25),
                        "fill_lt_50": int(tract_fill[i] < 0.50),
                        "tract_fill": float(tract_fill[i]),
                        "excess_P": float(excess_P[i]),
                        "q_phys_P": float(q_phys_P[i]),
                    })

    df_t = pd.DataFrame(tract_rows)

    sum_rows = []
    for pol in policies:
        sub_p = df_t[df_t["policy"] == pol]
        for reg_label, mask in [
            ("Regime_I_Moderate", sub_p["is_regime2"] == 0),
            ("Regime_II_Extreme", sub_p["is_regime2"] == 1),
            ("All_Tract_Weeks", np.ones(len(sub_p), dtype=bool)),
        ]:
            s = sub_p[mask]
            n_tw = len(s)
            pct_tw = 100.0 * n_tw / max(len(sub_p), 1)
            waste_rate = float(s["excess_P"].sum() / max(s["q_phys_P"].sum(), 1e-9)) if n_tw > 0 else 0.0
            sum_rows.append({
                "policy": pol,
                "regime": reg_label,
                "n_tract_weeks": n_tw,
                "pct_tract_weeks": round(pct_tw, 2),
                "zero_tot_pct": round(100.0 * s["zero_tot"].mean(), 2) if n_tw > 0 else 0.0,
                "zero_P_pct": round(100.0 * s["zero_P"].mean(), 2) if n_tw > 0 else 0.0,
                "fill_lt_10_pct": round(100.0 * s["fill_lt_10"].mean(), 2) if n_tw > 0 else 0.0,
                "fill_lt_25_pct": round(100.0 * s["fill_lt_25"].mean(), 2) if n_tw > 0 else 0.0,
                "fill_lt_50_pct": round(100.0 * s["fill_lt_50"].mean(), 2) if n_tw > 0 else 0.0,
                "mean_fill_pct": round(100.0 * s["tract_fill"].mean(), 2) if n_tw > 0 else 0.0,
                "perishable_waste_pct": round(100.0 * waste_rate, 2),
            })

    df_sum = pd.DataFrame(sum_rows)
    df_sum.to_csv(RESULTS_DIR / "exp1_regime_zero_alloc_audit.csv", index=False)

    print(f"Completed Part B in {time.perf_counter() - t0:.1f}s. Regime-Stratified Summary:", flush=True)
    for _, r in df_sum.iterrows():
        print(
            f"  {r['policy']:20s} | {r['regime']:18s} | n={r['n_tract_weeks']:5d} ({r['pct_tract_weeks']:5.1f}%) | "
            f"ZeroTot={r['zero_tot_pct']:5.2f}% | ZeroP={r['zero_P_pct']:5.2f}% | "
            f"<10%={r['fill_lt_10_pct']:5.2f}% | <25%={r['fill_lt_25_pct']:5.2f}% | <50%={r['fill_lt_50_pct']:5.2f}% | "
            f"Fill={r['mean_fill_pct']:5.2f}% | Waste={r['perishable_waste_pct']:5.2f}%",
            flush=True,
        )

    print("\n--- Southeast Texas Breakdown (PPERM_DRO vs PPERM_DRO_Scarf) ---", flush=True)
    for pol in ["PPERM_DRO", "PPERM_DRO_Scarf"]:
        s = df_t[(df_t["region_id"] == "Southeast_Texas_TX") & (df_t["policy"] == pol)]
        print(
            f"  SE_TX {pol:18s} | Reg2={100*s['is_regime2'].mean():5.2f}% | "
            f"ZeroTot={100*s['zero_tot'].mean():5.2f}% | ZeroP={100*s['zero_P'].mean():5.2f}% | "
            f"<10%={100*s['fill_lt_10'].mean():5.2f}% | <25%={100*s['fill_lt_25'].mean():5.2f}% | "
            f"MeanFill={100*s['tract_fill'].mean():5.2f}%",
            flush=True,
        )

    return df_sum


if __name__ == "__main__":
    run_part_a_exact_pareto()
    run_part_b_regime_audit()
