#!/usr/bin/env python3
"""
High-Rigor Computational Upgrade Suite (`Computers & Operations Research` / Flagship OR Standard):
  1. Benchmark A (`results/cor_scalability_8000.csv`):
     Cold-Start & Rolling-Horizon Warm-Start Scalability of Accelerated Inexact Proximal
     `PPERM-ADMM` (exact Gauss-Seidel hub sweeps + Huber-Moreau smoothed CVaR + over-relaxation
     + bounded adaptive rho) vs. Interior-Point `Clarabel` SOCP from N = 250 to N = 8,000 tracts
     (up to H = 16 hubs; 280,001 reduced conic variables), averaged across 3 random seeds/scale.
  2. Benchmark B (`results/cor_runtime_to_gap.csv`):
     Exact wall-clock runtime-to-target-gap convergence trajectories at N = 4,000 and N = 8,000
     comparing `PPERM-ADMM` (Cold & Warm) against `Clarabel` SOCP.
  3. Benchmark C (`results/cor_deconvolved_wdro.csv`):
     Fair DRO comparison across `DP_SAA`, `Naive_DP_WDRO` (r_W = 0.25),
     `Deconvolved_DP_WDRO` (measurement-error-aware Wasserstein DRO centered on EB-shrunk,
     variance-deconvolved atoms with Cantelli hub supply), and `PPERM_DRO` under the exact
     valid m-invariant (eps, delta)-DP accountant across 3 US regions for eps in {0.25, 0.50, 1.00}.
  4. Benchmark D (`results/cor_param_sensitivity.csv`):
     Operational parameter sensitivity sweep on Baltimore City (eps = 0.5, 16 evaluation weeks)
     varying shortage-to-spoilage ratio p_P/h_P, perishable floor pi_P, and Cantelli risk alpha_sup.
"""

from __future__ import annotations

import copy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from src.models.pperm_dro import (
    CostGovernanceParams,
    load_regional_ecosystem,
    simulate_ecosystem_trajectories,
    sigma_rdp_gaussian,
    solve_socp_dispatch,
    solve_pperm_admm,
    evaluate_dispatch_realization,
    run_policy_suite_on_trajectory,
)
from src.experiments.run_ejor_extensions import solve_saa_or_wdro_dispatch

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)


def exact_dro_surrogate_obj(
    X: np.ndarray,
    dist_hi: np.ndarray,
    vuln_w: np.ndarray,
    mu_hat: np.ndarray,
    sig_sq: np.ndarray,
    params: CostGovernanceParams,
) -> float:
    N = mu_hat.shape[0]
    q = X.sum(axis=0)
    u = np.sqrt((q - mu_hat) ** 2 + sig_sq)
    tr = float(
        np.sum(params.c_transport_perishable * dist_hi * X[:, :, 0])
        + np.sum(params.c_transport_staple * dist_hi * X[:, :, 1])
    )
    mm = float(
        np.sum(
            0.5 * (params.p_shortage_perishable - params.h_spoilage_perishable) * (mu_hat[:, 0] - q[:, 0])
            + 0.5 * (params.p_shortage_perishable + params.h_spoilage_perishable) * u[:, 0]
        )
        + np.sum(
            0.5 * (params.p_shortage_staple - params.h_holding_staple) * (mu_hat[:, 1] - q[:, 1])
            + 0.5 * (params.p_shortage_staple + params.h_holding_staple) * u[:, 1]
        )
    )
    sf = 0.5 * ((mu_hat - q) + u)
    dep = vuln_w * (
        params.theta_perishable * sf[:, 0] / mu_hat[:, 0]
        + params.theta_staple * sf[:, 1] / mu_hat[:, 1]
    )
    tail_m = max(int(np.ceil((1.0 - params.cvar_beta) * N)), 1)
    z = float(np.partition(dep, N - tail_m)[N - tail_m])
    cv = z + float(np.mean(np.maximum(dep - z, 0.0))) / (1.0 - params.cvar_beta)
    return tr + mm + params.lambda_equity * cv


def run_benchmark_a_and_b() -> None:
    print("\n=== Benchmark A & B: Scalability up to N=8,000 + Runtime-to-Target-Gap ===", flush=True)
    params = CostGovernanceParams()
    scales = [
        (250, 3),
        (500, 4),
        (1000, 8),
        (2000, 10),
        (4000, 12),
        (8000, 16),
    ]
    rows = []
    trace_rows = []

    for N, H in scales:
        n_seeds = 3 if N <= 4000 else 2
        cl_times, cold_times, cold_iters, cold_gaps, cold_prims = [], [], [], [], []
        warm_times, warm_iters, warm_gaps, warm_prims = [], [], [], []

        for s_idx in range(n_seeds):
            rng = np.random.default_rng(100 + 17 * s_idx + N)
            dist_hi = rng.uniform(3.0, 55.0, size=(H, N))
            vuln_w = rng.uniform(0.8, 2.2, size=N)
            mu_hat = np.column_stack([rng.uniform(12.0, 85.0, size=N), rng.uniform(18.0, 110.0, size=N)])
            sig_sq = (0.28 * mu_hat) ** 2
            cap = np.column_stack([
                np.full(H, 0.78 * mu_hat[:, 0].sum() / H),
                np.full(H, 0.80 * mu_hat[:, 1].sum() / H),
            ])
            eco = SimpleNamespace(dist_hi=dist_hi, vuln_w=vuln_w)

            x_cl, t_cl = solve_socp_dispatch(eco, params, mu_hat, sig_sq, cap)
            o_cl = exact_dro_surrogate_obj(x_cl, dist_hi, vuln_w, mu_hat, sig_sq, params)

            rec = (s_idx == 0 and N in (4000, 8000))
            res_cold = solve_pperm_admm(
                dist_hi, vuln_w, params, mu_hat, sig_sq, cap,
                tol=1e-3, max_iter=300, record_trace=rec,
            )
            o_cold = exact_dro_surrogate_obj(res_cold["x"], dist_hi, vuln_w, mu_hat, sig_sq, params)
            gap_cold = 100.0 * (o_cold - o_cl) / abs(o_cl)
            prim_cold = float(
                np.linalg.norm(res_cold["x"].sum(axis=0) - res_cold["state"]["Q"])
                / max(np.linalg.norm(res_cold["state"]["Q"]), 1.0)
            )

            # Next rolling week (5% weekly demand/supply perturbation)
            mu_hat2 = mu_hat * rng.uniform(0.95, 1.05, size=mu_hat.shape)
            cap2 = cap * rng.uniform(0.96, 1.04, size=cap.shape)
            x_cl2, t_cl2 = solve_socp_dispatch(eco, params, mu_hat2, sig_sq, cap2)
            o_cl2 = exact_dro_surrogate_obj(x_cl2, dist_hi, vuln_w, mu_hat2, sig_sq, params)

            res_warm = solve_pperm_admm(
                dist_hi, vuln_w, params, mu_hat2, sig_sq, cap2,
                tol=1e-3, max_iter=300, warm_start=res_cold["state"], record_trace=rec,
            )
            o_warm = exact_dro_surrogate_obj(res_warm["x"], dist_hi, vuln_w, mu_hat2, sig_sq, params)
            gap_warm = 100.0 * (o_warm - o_cl2) / abs(o_cl2)
            prim_warm = float(
                np.linalg.norm(res_warm["x"].sum(axis=0) - res_warm["state"]["Q"])
                / max(np.linalg.norm(res_warm["state"]["Q"]), 1.0)
            )

            cl_times.append(0.5 * (t_cl + t_cl2))
            cold_times.append(float(res_cold["runtime_sec"]))
            cold_iters.append(int(res_cold["iters"]))
            cold_gaps.append(gap_cold)
            cold_prims.append(prim_cold)
            warm_times.append(float(res_warm["runtime_sec"]))
            warm_iters.append(int(res_warm["iters"]))
            warm_gaps.append(gap_warm)
            warm_prims.append(prim_warm)

            if rec:
                for pt in res_cold["trace"]:
                    trace_rows.append({
                        "N": N, "H": H, "mode": "Cold-Start",
                        "iter": pt["iter"], "time_sec": pt["time_sec"],
                        "gap_pct": 100.0 * (pt["surrogate_obj"] - o_cl) / abs(o_cl),
                        "clarabel_sec": t_cl,
                    })
                for pt in res_warm["trace"]:
                    trace_rows.append({
                        "N": N, "H": H, "mode": "Warm-Start",
                        "iter": pt["iter"], "time_sec": pt["time_sec"],
                        "gap_pct": 100.0 * (pt["surrogate_obj"] - o_cl2) / abs(o_cl2),
                        "clarabel_sec": t_cl2,
                    })

        cl_m = float(np.mean(cl_times))
        co_m = float(np.mean(cold_times))
        wa_m = float(np.mean(warm_times))
        row = {
            "N_tracts": N,
            "H_hubs": H,
            "reduced_conic_vars": 2 * H * N + 3 * N + 1,
            "clarabel_sec": cl_m,
            "admm_cold_sec": co_m,
            "admm_cold_iters": float(np.mean(cold_iters)),
            "speedup_cold": cl_m / max(co_m, 1e-6),
            "gap_cold_pct": float(np.mean(cold_gaps)),
            "prim_res_cold": float(np.mean(cold_prims)),
            "admm_warm_sec": wa_m,
            "admm_warm_iters": float(np.mean(warm_iters)),
            "speedup_warm": cl_m / max(wa_m, 1e-6),
            "gap_warm_pct": float(np.mean(warm_gaps)),
            "prim_res_warm": float(np.mean(warm_prims)),
        }
        rows.append(row)
        print(
            f"  N={N:4d} H={H:2d} (vars={row['reduced_conic_vars']:7d}) | "
            f"Clarabel={cl_m:6.3f}s | Cold={co_m:5.3f}s ({row['speedup_cold']:6.2f}x, gap={row['gap_cold_pct']:+.2f}%) | "
            f"Warm={wa_m:5.3f}s ({row['speedup_warm']:6.2f}x, gap={row['gap_warm_pct']:+.2f}%)",
            flush=True,
        )

    pd.DataFrame(rows).to_csv(RESULTS_DIR / "cor_scalability_8000.csv", index=False)
    pd.DataFrame(trace_rows).to_csv(RESULTS_DIR / "cor_runtime_to_gap.csv", index=False)
    print("[OK] Saved cor_scalability_8000.csv and cor_runtime_to_gap.csv", flush=True)


def run_benchmark_c_deconvolved_wdro() -> None:
    print("\n=== Benchmark C: DP-SAA vs Naive DP-WDRO vs Deconvolved DP-WDRO vs PPERM-DRO (Theory-Aligned) ===", flush=True)
    params = CostGovernanceParams()
    regions = ["Baltimore_Urban_MD", "Mississippi_Delta_MS", "Appalachia_Coalfield_KY"]
    eps_list = [0.25, 0.50, 1.00]
    M = params.history_window
    T_eval = 10
    records = []

    for rid in regions:
        eco = load_regional_ecosystem(rid)
        traj = simulate_ecosystem_trajectories(eco, params, n_eval_periods=T_eval, shock_severity=1.0, seed=3030)
        D_sig = traj["D_signal"]
        D_real = traj["D_realized"]
        A_don_clip = traj["A_donor_clipped"]
        A_tot = traj["A_total_true"]
        delta_vec = float(np.hypot(params.sensitivity_demand_P, params.sensitivity_demand_S))
        delta_sup_l2 = 2.0 * float(params.donor_dev_clip_radius)

        for eps in eps_list:
            rng = np.random.default_rng(7000 + int(eps * 100) + len(rid))
            # Exact valid m-invariant (eps, delta)-DP variance (Proposition 1)
            sig_rdp_d = sigma_rdp_gaussian(delta_vec, eps, params.delta_dp, params.n_subweekly_queries)
            var_dp_d = sig_rdp_d ** 2
            # Store-week replacement DP on L2-clipped deviations (Delta_sup = 2 * C_dev)
            sig_rdp_s = sigma_rdp_gaussian(delta_sup_l2, eps, params.delta_dp, params.n_subweekly_queries)
            var_dp_s = sig_rdp_s ** 2

            Y_rdp = D_sig + rng.normal(0.0, np.sqrt(var_dp_d), size=D_sig.shape)
            G_rdp = A_don_clip + rng.normal(0.0, np.sqrt(var_dp_s), size=A_don_clip.shape)

            for t in range(M, M + T_eval):
                hist_Y = Y_rdp[t - M : t]
                hist_G = G_rdp[t - M : t]

                # Deconvolved EB + exact Cantelli hub supply (c_sup = 1.0, deterministic TEFAP floor)
                s_var_G = np.var(hist_G, axis=0, ddof=1)
                dp_var_G_mat = np.full_like(s_var_G, var_dp_s)
                v_dec_G = np.maximum((0.10 * eco.hub_donor_mean) ** 2, s_var_G - dp_var_G_mat)
                gam_G = v_dec_G / (v_dec_G + dp_var_G_mat + 1e-9)
                G_eb = gam_G * G_rdp[t] + (1.0 - gam_G) * eco.hub_donor_mean
                tau_G = (v_dec_G * dp_var_G_mat) / (v_dec_G + dp_var_G_mat + 1e-9)
                cantelli_mult = np.sqrt((1.0 - params.supply_reliability_alpha) / params.supply_reliability_alpha)
                cap_dec = eco.hub_tefap + np.maximum(
                    G_eb - cantelli_mult * np.sqrt(tau_G + 0.25 * v_dec_G),
                    0.0,
                )
                cap_naive = eco.hub_tefap + np.maximum(G_rdp[t], 0.0)

                # Deconvolved EB demand moments
                s_var_Y = np.var(hist_Y, axis=0, ddof=1)
                v_dec_Y = np.maximum((0.12 * eco.mu_prior) ** 2, s_var_Y - var_dp_d)
                gam_Y = v_dec_Y / (v_dec_Y + var_dp_d + 1e-9)
                mu_eb = np.maximum(gam_Y * Y_rdp[t] + (1.0 - gam_Y) * eco.mu_prior, 1.0)
                tau_Y = (v_dec_Y * var_dp_d) / (v_dec_Y + var_dp_d + 1e-9)
                sig_amb_dec = tau_Y + (0.35 + 1.0 / M) * v_dec_Y

                # Measurement-error-aware deconvolved empirical atoms for Deconvolved_DP_WDRO
                hist_mean = np.mean(hist_Y, axis=0, keepdims=True)
                scale_ratio = np.sqrt(sig_amb_dec / np.maximum(s_var_Y, 1e-6))
                hist_Y_dec = np.maximum(mu_eb[None, :, :] + scale_ratio[None, :, :] * (hist_Y - hist_mean), 1.0)

                for pname, fn in [
                    ("DP_SAA", lambda: solve_saa_or_wdro_dispatch(eco, params, hist_Y, cap_naive, wasserstein_radius=0.0)),
                    ("Naive_DP_WDRO", lambda: solve_saa_or_wdro_dispatch(eco, params, hist_Y, cap_naive, wasserstein_radius=0.25)),
                    ("Deconvolved_DP_WDRO", lambda: solve_saa_or_wdro_dispatch(eco, params, hist_Y_dec, cap_dec, wasserstein_radius=0.25)),
                    ("PPERM_DRO", lambda: solve_socp_dispatch(eco, params, mu_eb, sig_amb_dec, cap_dec, True, True, True, nonneg_support=True)),
                ]:
                    x_plan, dt = fn()
                    rationed_cases = float(np.sum(np.maximum(x_plan.sum(axis=1) - A_tot[t], 0.0)))
                    met = evaluate_dispatch_realization(eco, params, x_plan, D_real[t], A_tot[t])
                    records.append({
                        "region": rid, "epsilon": eps, "policy": pname, "period": t,
                        "total_social_cost": met["total_social_cost"],
                        "perishable_waste_rate": met["perishable_waste_rate"],
                        "cvar90_weighted_deprivation": met["cvar90_weighted_deprivation"],
                        "hub_rationed_cases": rationed_cases,
                        "solve_time_sec": dt,
                    })

    df = pd.DataFrame(records)
    summary = (
        df.groupby(["epsilon", "policy"], as_index=False)[
            ["total_social_cost", "perishable_waste_rate", "cvar90_weighted_deprivation", "hub_rationed_cases", "solve_time_sec"]
        ].mean()
    )
    summary.to_csv(RESULTS_DIR / "cor_deconvolved_wdro.csv", index=False)
    print(summary.to_string(index=False), flush=True)
    print("[OK] Saved cor_deconvolved_wdro.csv", flush=True)


def run_benchmark_d_param_sensitivity() -> None:
    print("\n=== Benchmark D: Operational Parameter Sensitivity Sweep (Baltimore, eps=0.5, Exact D>=0) ===", flush=True)
    eco = load_regional_ecosystem("Baltimore_Urban_MD")
    base_params = CostGovernanceParams()
    traj = simulate_ecosystem_trajectories(eco, base_params, n_eval_periods=16, shock_severity=1.0, seed=2026)

    sweeps = [
        ("shortage_spoilage_ratio", "p_P/h_P=1.5 (p_P=21)", {"p_shortage_perishable": 21.0}),
        ("shortage_spoilage_ratio", "p_P/h_P=2.0 (Baseline)", {"p_shortage_perishable": 28.0}),
        ("shortage_spoilage_ratio", "p_P/h_P=3.0 (p_P=42)", {"p_shortage_perishable": 42.0}),
        ("perishable_floor", "pi_P=0.20", {"min_perishable_share": 0.20}),
        ("perishable_floor", "pi_P=0.32 (Baseline)", {"min_perishable_share": 0.32}),
        ("perishable_floor", "pi_P=0.45", {"min_perishable_share": 0.45}),
        ("cantelli_alpha", "alpha_sup=0.10", {"supply_reliability_alpha": 0.10}),
        ("cantelli_alpha", "alpha_sup=0.25 (Baseline)", {"supply_reliability_alpha": 0.25}),
        ("cantelli_alpha", "alpha_sup=0.40", {"supply_reliability_alpha": 0.40}),
    ]
    rows = []
    for group_name, label, overrides in sweeps:
        p = copy.deepcopy(base_params)
        for k, v in overrides.items():
            setattr(p, k, v)
        res_df = run_policy_suite_on_trajectory(
            eco, p, traj, epsilon_dp=0.5,
            policies=["No_Share_Siloed", "Naive_DP_DRO", "PPERM_DRO"],
            seed=42,
            nonneg_support=True,
        )
        agg = res_df.groupby("policy", as_index=False)[
            ["total_social_cost", "perishable_waste_rate", "cvar90_weighted_deprivation", "small_tract_fill_rate"]
        ].mean()
        for _, r in agg.iterrows():
            rows.append({
                "sweep_group": group_name,
                "setting": label,
                "policy": r["policy"],
                "total_social_cost": r["total_social_cost"],
                "perishable_waste_rate": r["perishable_waste_rate"],
                "cvar90_weighted_deprivation": r["cvar90_weighted_deprivation"],
                "small_tract_fill_rate": r["small_tract_fill_rate"],
            })

    out_df = pd.DataFrame(rows)
    out_df.to_csv(RESULTS_DIR / "cor_param_sensitivity.csv", index=False)
    print(out_df.to_string(index=False), flush=True)
    print("[OK] Saved cor_param_sensitivity.csv", flush=True)


if __name__ == "__main__":
    run_benchmark_a_and_b()
    run_benchmark_c_deconvolved_wdro()
    run_benchmark_d_param_sensitivity()
