#!/usr/bin/env python3
"""
COR Round-8 Final Pre-Submission Computational Sync & Clipping Calibration:
  1. Donor Clipping Sensitivity & Physical Supply Calibration (C_dev in {10, 15, 25, 40}, Delta_sup = 2*C_dev)
     - 2,000-week Monte Carlo across all 405 stores (clipping frequency, Var(G^clip)/Var(G^true) ratio)
     - 4-region x 16-week exact D>=0 optimization (marginal coverage, dockside rationing, social cost, waste)
  2. Synchronized Auxiliary Benchmarks (100% aligned with store-clipped donor DP, c_sup=1.0, exact D>=0):
     - Table 11A: DP-SAA vs Naive DP-WDRO vs Deconvolved DP-WDRO vs PPERM-DRO
     - Table 11B: Finite-Sample (M=16) Calibration Diagnostics
     - Table 11C: +-25% Prior Misspecification Robustness
     - Table 11D: 9-Regime Operational Parameter Sensitivity (Baltimore)
     - Table 9A:  Compound Shock Stress Test (sigma_shock in {0.75, 1.00, 1.35, 1.75}, 4 regions)
  3. Regional Privacy Crossover Breakdown (from exp2_privacy_theory_aligned.csv)
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.models.pperm_dro import (
    CostGovernanceParams,
    load_regional_ecosystem,
    simulate_ecosystem_trajectories,
    run_policy_suite_on_trajectory,
    sigma_rdp_gaussian,
)
from src.experiments.run_cor_computational_suite import (
    run_benchmark_c_deconvolved_wdro,
    run_benchmark_d_param_sensitivity,
)

RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
REGIONS = [
    "Baltimore_Urban_MD",
    "SE_Texas_Gulf_TX",
    "Mississippi_Delta_MS",
    "Appalachia_Coalfield_KY",
]


def run_clipping_calibration() -> None:
    print("\n=== [1] Donor Clipping Sensitivity & Physical Supply Calibration (C_dev in {10, 15, 25, 40}) ===", flush=True)
    c_devs = [10.0, 15.0, 25.0, 40.0]
    ecos = {r: load_regional_ecosystem(r) for r in REGIONS}
    rows = []

    for c_dev in c_devs:
        params = CostGovernanceParams(donor_dev_clip_radius=c_dev)
        delta_sup = 2.0 * c_dev
        sig_dp = sigma_rdp_gaussian(delta_sup, 0.50, params.delta_dp, params.n_subweekly_queries)

        # (a) 2,000-week Monte Carlo across all 405 stores for clipping freq & variance ratio
        rng = np.random.default_rng(8800 + int(c_dev))
        n_mc = 2000
        donor_cv = 0.22
        total_store_wks = 0
        clipped_store_wks = 0
        var_ratios = []

        for rid, eco in ecos.items():
            H = eco.dist_hi.shape[0]
            hub_store_baselines = []
            for h_idx, hid in enumerate(eco.hubs_df["Hub_ID"]):
                sub_d = eco.donors_df[eco.donors_df["Assigned_Hub_ID"] == hid]
                raw_m = np.maximum(sub_d["Mean_Surplus_Cases"].to_numpy(dtype=float), 1.0)
                base_2 = np.column_stack([0.46 * raw_m, 0.54 * raw_m])
                scale = eco.hub_donor_mean[h_idx] / np.maximum(base_2.sum(axis=0), 1e-8)
                hub_store_baselines.append(base_2 * scale[None, :])

            for h_idx in range(H):
                g_bar = hub_store_baselines[h_idx]  # (n_s, 2)
                n_s = g_bar.shape[0]
                hub_z = rng.normal(0.0, 0.85 * donor_cv, size=(n_mc, 1, 2))
                store_z = rng.normal(0.0, 0.53 * donor_cv, size=(n_mc, n_s, 2))
                g_true = np.maximum(g_bar[None, :, :] * (1.0 + hub_z + store_z), 0.25 * g_bar[None, :, :])
                dev = g_true - g_bar[None, :, :]
                norms = np.linalg.norm(dev, axis=2, keepdims=True)
                clipped_mask = (norms[:, :, 0] > c_dev)
                total_store_wks += n_mc * n_s
                clipped_store_wks += int(clipped_mask.sum())
                clip_scale = np.minimum(1.0, c_dev / np.maximum(norms, 1e-12))
                dev_clip = dev * clip_scale
                g_hub_true = g_true.sum(axis=1)  # (n_mc, 2)
                g_hub_clip = eco.hub_donor_mean[h_idx][None, :] + dev_clip.sum(axis=1)
                for k in range(2):
                    vt = float(np.var(g_hub_true[:, k], ddof=1))
                    vc = float(np.var(g_hub_clip[:, k], ddof=1))
                    var_ratios.append(vc / max(vt, 1e-9))

        clip_freq_pct = 100.0 * clipped_store_wks / total_store_wks
        vr_mean = 100.0 * float(np.mean(var_ratios))
        vr_min = 100.0 * float(np.min(var_ratios))
        vr_max = 100.0 * float(np.max(var_ratios))

        # (b) 4-region x 16-week exact D>=0 optimization under PPERM_DRO at eps=0.5
        opt_dfs = []
        for r_idx, rid in enumerate(REGIONS):
            eco = ecos[rid]
            traj = simulate_ecosystem_trajectories(eco, params, n_eval_periods=16, shock_severity=1.0, seed=2026 + 100 * r_idx)
            df_r = run_policy_suite_on_trajectory(
                eco, params, traj, epsilon_dp=0.50,
                policies=["PPERM_DRO"], seed=101 + 100 * r_idx, nonneg_support=True,
            )
            opt_dfs.append(df_r)
        opt_all = pd.concat(opt_dfs, ignore_index=True)

        rows.append({
            "C_dev": c_dev,
            "Delta_sup": delta_sup,
            "sigma_RDP_sup": sig_dp,
            "clip_freq_pct": clip_freq_pct,
            "var_ratio_mean_pct": vr_mean,
            "var_ratio_min_pct": vr_min,
            "var_ratio_max_pct": vr_max,
            "emp_marg_feas_pct": 100.0 * float(opt_all["hub_marginal_feasible_rate"].mean()),
            "emp_joint_feas_pct": 100.0 * float(opt_all["hub_joint_feasible"].mean()),
            "mean_rationed_cases": float(opt_all["hub_dock_rationed_cases"].mean()),
            "mean_social_cost": float(opt_all["total_social_cost"].mean()),
            "perish_waste_pct": 100.0 * float(opt_all["perishable_waste_rate"].mean()),
            "q1_fill_pct": 100.0 * float(opt_all["small_tract_fill_rate"].mean()),
        })

    df_clip = pd.DataFrame(rows)
    df_clip.to_csv(RESULTS_DIR / "cor_round8_clipping_calibration.csv", index=False)
    print(df_clip.to_string(index=False), flush=True)
    print("[OK] Saved cor_round8_clipping_calibration.csv", flush=True)


def run_table11b_finite_sample_calibration() -> None:
    print("\n=== [2] Table 11B: Finite-Sample (M=16) Calibration Diagnostics (Aligned Donor DP) ===", flush=True)
    params = CostGovernanceParams()
    M = params.history_window
    T_eval = 16
    delta_vec = float(np.hypot(params.sensitivity_demand_P, params.sensitivity_demand_S))
    delta_sup = 2.0 * float(params.donor_dev_clip_radius)
    cantelli_mult = np.sqrt((1.0 - params.supply_reliability_alpha) / params.supply_reliability_alpha)

    rows = []
    for eps in [0.25, 0.50, 1.00]:
        sig_d = sigma_rdp_gaussian(delta_vec, eps, params.delta_dp, params.n_subweekly_queries)
        var_d = sig_d ** 2
        sig_s = sigma_rdp_gaussian(delta_sup, eps, params.delta_dp, params.n_subweekly_queries)
        var_s = sig_s ** 2

        floor_hits, cov1_list, cov2_list = [], [], []
        feas_cant, feas_naive = [], []

        for r_idx, rid in enumerate(REGIONS):
            eco = load_regional_ecosystem(rid)
            traj = simulate_ecosystem_trajectories(eco, params, n_eval_periods=T_eval, shock_severity=1.0, seed=5000 + r_idx)
            rng = np.random.default_rng(6000 + int(eps * 100) + r_idx)
            Y_rdp = traj["D_signal"] + rng.normal(0.0, sig_d, size=traj["D_signal"].shape)
            G_rdp = traj["A_donor_clipped"] + rng.normal(0.0, sig_s, size=traj["A_donor_clipped"].shape)

            for t in range(M, M + T_eval):
                hist_Y = Y_rdp[t - M : t]
                s_var_Y = np.var(hist_Y, axis=0, ddof=1)
                floor_Y = (0.12 * eco.mu_prior) ** 2
                raw_diff = s_var_Y - var_d
                floor_hits.append(float(np.mean(raw_diff < floor_Y)))
                v_dec = np.maximum(floor_Y, raw_diff)
                gam = v_dec / (v_dec + var_d + 1e-9)
                mu_eb = np.maximum(gam * Y_rdp[t] + (1.0 - gam) * eco.mu_prior, 1.0)
                tau_Y = (v_dec * var_d) / (v_dec + var_d + 1e-9)
                sig_pred = np.sqrt(tau_Y + (0.35 + 1.0 / M) * v_dec)
                err = np.abs(traj["D_realized"][t] - mu_eb)
                cov1_list.append(float(np.mean(err <= 1.0 * sig_pred)))
                cov2_list.append(float(np.mean(err <= 2.0 * sig_pred)))

                hist_G = G_rdp[t - M : t]
                s_var_G = np.var(hist_G, axis=0, ddof=1)
                v_dec_G = np.maximum((0.10 * eco.hub_donor_mean) ** 2, s_var_G - var_s)
                gam_G = v_dec_G / (v_dec_G + var_s + 1e-9)
                G_eb = gam_G * G_rdp[t] + (1.0 - gam_G) * eco.hub_donor_mean
                tau_G = (v_dec_G * var_s) / (v_dec_G + var_s + 1e-9)
                cap_cant = eco.hub_tefap + np.maximum(G_eb - cantelli_mult * np.sqrt(tau_G + 0.25 * v_dec_G), 0.0)
                cap_naive = eco.hub_tefap + np.maximum(G_rdp[t], 0.0)
                feas_cant.append(float(np.mean(cap_cant <= traj["A_total_true"][t] + 1e-4)))
                feas_naive.append(float(np.mean(cap_naive <= traj["A_total_true"][t] + 1e-4)))

        rows.append({
            "epsilon": eps,
            "floor_hit_pct": 100.0 * float(np.mean(floor_hits)),
            "cov_1sigma_pct": 100.0 * float(np.mean(cov1_list)),
            "cov_2sigma_pct": 100.0 * float(np.mean(cov2_list)),
            "cantelli_marg_feas_pct": 100.0 * float(np.mean(feas_cant)),
            "naive_marg_feas_pct": 100.0 * float(np.mean(feas_naive)),
        })

    df_cal = pd.DataFrame(rows)
    df_cal.to_csv(RESULTS_DIR / "cor_round8_finite_sample_cal.csv", index=False)
    print(df_cal.to_string(index=False), flush=True)


def run_table11c_prior_bias() -> None:
    print("\n=== [3] Table 11C: +-25% Prior Misspecification Robustness (Baltimore, Exact D>=0) ===", flush=True)
    eco_base = load_regional_ecosystem("Baltimore_Urban_MD")
    params = CostGovernanceParams()
    traj = simulate_ecosystem_trajectories(eco_base, params, n_eval_periods=16, shock_severity=1.0, seed=2026)

    rows = []
    for bias in [-0.25, 0.0, 0.25]:
        eco_b = copy.deepcopy(eco_base)
        eco_b.mu_prior = np.maximum(eco_base.mu_prior * (1.0 + bias), 1.0)
        df_b = run_policy_suite_on_trajectory(
            eco_b, params, traj, epsilon_dp=0.50,
            policies=["No_Share_Siloed", "PPERM_DRO"], seed=101, nonneg_support=True,
        )
        agg = df_b.groupby("policy", as_index=False)[
            ["total_social_cost", "perishable_waste_rate", "cvar90_weighted_deprivation"]
        ].mean()
        s_row = agg[agg["policy"] == "No_Share_Siloed"].iloc[0]
        p_row = agg[agg["policy"] == "PPERM_DRO"].iloc[0]
        rows.append({
            "prior_bias_pct": int(bias * 100),
            "silo_cost": float(s_row["total_social_cost"]),
            "pperm_cost": float(p_row["total_social_cost"]),
            "pperm_waste_pct": 100.0 * float(p_row["perishable_waste_rate"]),
            "pperm_cvar": float(p_row["cvar90_weighted_deprivation"]),
        })
    df_pb = pd.DataFrame(rows)
    df_pb.to_csv(RESULTS_DIR / "cor_round8_prior_bias.csv", index=False)
    print(df_pb.to_string(index=False), flush=True)


def run_table9a_shock_stress() -> None:
    print("\n=== [4] Table 9A: Compound Shock Stress Test (Exact D>=0, Clipped Donor DP, 4 Regions) ===", flush=True)
    params = CostGovernanceParams()
    rows = []
    for shock in [0.75, 1.00, 1.35, 1.75]:
        dfs = []
        for r_idx, rid in enumerate(REGIONS):
            eco = load_regional_ecosystem(rid)
            traj = simulate_ecosystem_trajectories(eco, params, n_eval_periods=14, shock_severity=shock, seed=2026 + 100 * r_idx)
            df_r = run_policy_suite_on_trajectory(
                eco, params, traj, epsilon_dp=0.50,
                policies=["No_Share_Siloed", "Naive_DP_DRO", "PPERM_DRO"],
                seed=101 + 100 * r_idx, nonneg_support=True,
            )
            dfs.append(df_r)
        all_df = pd.concat(dfs, ignore_index=True)
        agg = all_df.groupby("policy", as_index=False)[
            ["total_social_cost", "agg_fill_rate", "perishable_waste_rate", "cvar90_weighted_deprivation", "road_desert_fill_rate"]
        ].mean()
        for _, r in agg.iterrows():
            rows.append({
                "shock_severity": shock,
                "policy": r["policy"],
                "total_social_cost": r["total_social_cost"],
                "agg_fill_pct": 100.0 * r["agg_fill_rate"],
                "perish_waste_pct": 100.0 * r["perishable_waste_rate"],
                "cvar90": r["cvar90_weighted_deprivation"],
                "road_desert_fill_pct": 100.0 * r["road_desert_fill_rate"],
            })
    df_sh = pd.DataFrame(rows)
    df_sh.to_csv(RESULTS_DIR / "cor_round8_shock_stress.csv", index=False)
    print(df_sh.to_string(index=False), flush=True)


def print_regional_privacy_crossover() -> None:
    print("\n=== [5] Regional Privacy Crossover Breakdown (from exp2_privacy_theory_aligned.csv) ===", flush=True)
    df2 = pd.read_csv(RESULTS_DIR / "exp2_privacy_theory_aligned.csv")
    rows = []
    for rid in REGIONS:
        sub = df2[df2["region_id"] == rid]
        silo = float(sub[sub["policy"] == "No_Share_Siloed"]["total_social_cost"].mean())
        row = {"region": rid, "silo_cost": silo}
        for eps in [0.50, 1.00, 2.00]:
            pp = float(sub[(sub["policy"] == "PPERM_DRO") & (np.isclose(sub["epsilon_dp"], eps))]["total_social_cost"].mean())
            row[f"diff_eps_{eps}"] = pp - silo
        rows.append(row)
    print(pd.DataFrame(rows).to_string(index=False), flush=True)


if __name__ == "__main__":
    run_clipping_calibration()
    run_benchmark_c_deconvolved_wdro()
    run_table11b_finite_sample_calibration()
    run_table11c_prior_bias()
    run_benchmark_d_param_sensitivity()
    run_table9a_shock_stress()
    print_regional_privacy_crossover()
    print("\n[DONE] Round-8 computational sync complete!", flush=True)
