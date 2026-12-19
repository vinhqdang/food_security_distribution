#!/usr/bin/env python3
"""
COR Round-7 Final Reproducibility & Store-Level Clipped-Deviation Donor DP Suite:
  - Explicit store-level simulation of all 405 commercial donors around public contractual baselines g_bar_s
  - Explicit L2 clipping ||g_{s,t} - g_bar_s||_2 <= C_dev = 15.0 cases -> exact replacement L2 sensitivity Delta_sup = 30.0 cases
  - Exact central-DP Gaussian release via m-invariant Rényi-DP composition
  - Exact theoretical Cantelli bound (c_sup = 1.0, deterministic TEFAP lower bound)
  - Exact Proposition 2 naive baseline variance (naive_var_mult = 1.0)
  - Truly independent RNG streams per (region_idx, seed) cluster
  - Synced EB_DP_NoDeconv_DRO supply estimator between Table 5 and Table 7
  - Exact 1e-4 feasibility tolerance + marginal hub-commodity coverage + mean dockside rationed cases/wk
  - Exact Atkinson floor sensitivity (delta_f in {1e-2, 1e-3, 1e-4}) logged directly in CSV
  - Exact D >= 0 Privacy Sweep (Table 8) under the identical theory-aligned model!
"""

from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path
import time

import numpy as np
import pandas as pd

from src.models.pperm_dro import (
    CostGovernanceParams,
    load_regional_ecosystem,
    simulate_ecosystem_trajectories,
    run_policy_suite_on_trajectory,
    solve_socp_dispatch,
    evaluate_dispatch_realization,
)
from src.experiments.run_all_experiments import compute_statistical_tests, REGIONS
from src.experiments.run_cor_round4_equity_audit import (
    _generate_dp_streams,
    _compute_period_moments,
    _compute_tract_diagnostics,
)

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)

POLICIES_11 = [
    "No_Share_Siloed",
    "Full_Vis_Utilitarian_LP",
    "Full_Vis_Equity_LP",
    "Naive_DP_Equity_LP",
    "Naive_DP_DRO",
    "EB_DP_NoDeconv_DRO",
    "Deconvolved_Utilitarian_DRO",
    "PPERM_DRO_Scarf",
    "PPERM_DRO",
    "PPERM_DRO_100k",
    "Oracle_Equity_DRO",
]


def _run_cluster(args: tuple[int, str, int]) -> pd.DataFrame:
    reg_idx, reg_id, seed = args
    traj_seed = 10000 * (reg_idx + 1) + seed
    dp_seed = 50000 + 10000 * (reg_idx + 1) + seed
    params = CostGovernanceParams(cantelli_scale=1.0, naive_var_mult=1.0, donor_dev_clip_radius=15.0)
    eco = load_regional_ecosystem(reg_id)
    traj = simulate_ecosystem_trajectories(eco, params, n_eval_periods=16, shock_severity=1.0, seed=traj_seed)
    df = run_policy_suite_on_trajectory(
        eco, params, traj,
        epsilon_dp=0.5,
        policies=POLICIES_11,
        seed=dp_seed,
        nonneg_support=True,
    )
    df["seed"] = seed
    df["traj_seed"] = traj_seed
    df["dp_seed"] = dp_seed
    return df


def run_suite_a_40clusters() -> None:
    print("\n=== Suite A: 40 Independent Clusters (Exact Store-Clipped Donor DP, c_sup=1.0, mult=1.0) ===", flush=True)
    t0 = time.perf_counter()
    seeds = list(range(2020, 2030))
    tasks = [(r_idx, reg, sd) for r_idx, reg in enumerate(REGIONS) for sd in seeds]
    dfs = []
    with ProcessPoolExecutor(max_workers=min(2, os.cpu_count() or 2)) as ex:
        futs = [ex.submit(_run_cluster, t) for t in tasks]
        for i, fut in enumerate(as_completed(futs), 1):
            dfs.append(fut.result())
            if i % 10 == 0 or i == len(tasks):
                print(f"  Completed {i}/{len(tasks)} clusters ({time.perf_counter() - t0:.1f}s)", flush=True)

    df_all = pd.concat(dfs, ignore_index=True)
    df_all.to_csv(RESULTS_DIR / "exp1_theory_aligned_640.csv", index=False)

    df_stats = compute_statistical_tests(df_all)
    df_stats.to_csv(RESULTS_DIR / "exp1_theory_aligned_stats.csv", index=False)

    cols = [
        "total_social_cost", "agg_fill_rate", "perishable_waste_rate",
        "cvar90_weighted_deprivation", "road_desert_fill_rate",
        "small_tract_fill_rate", "atkinson_inequality",
        "atkinson_floor_1e2", "atkinson_floor_1e4",
        "hub_joint_feasible", "hub_marginal_feasible_rate", "hub_dock_rationed_cases",
        "zero_alloc_tot_rate",
    ]
    print("\n--- Table 5 (Round-7 Fully Aligned, 40 Independent Clusters) ---", flush=True)
    summary = df_all.groupby("policy")[cols].mean().reindex(POLICIES_11)
    for pol, r in summary.iterrows():
        print(
            f"  {pol:28s} | Cost={r['total_social_cost']:9,.0f} | Fill={100*r['agg_fill_rate']:5.2f}% | "
            f"Waste={100*r['perishable_waste_rate']:5.2f}% | CVaR={r['cvar90_weighted_deprivation']:.3f} | "
            f"Desert={100*r['road_desert_fill_rate']:5.2f}% | Q1={100*r['small_tract_fill_rate']:5.2f}% | "
            f"Atk={r['atkinson_inequality']:.4f} [{r['atkinson_floor_1e2']:.4f}/{r['atkinson_floor_1e4']:.4f}] | "
            f"JointF={100*r['hub_joint_feasible']:5.1f}% | MargF={100*r['hub_marginal_feasible_rate']:5.1f}% | "
            f"Rat={r['hub_dock_rationed_cases']:6.1f} | Zero={100*r['zero_alloc_tot_rate']:5.3f}%",
            flush=True,
        )

    print("\n--- Key Cluster-Level Stats vs. PPERM_DRO (total_social_cost) ---", flush=True)
    sub_s = df_stats[df_stats["metric"] == "total_social_cost"]
    for _, r in sub_s.iterrows():
        print(
            f"  vs {r['comparator_policy']:28s} | diff={r['mean_diff_pperm_minus_comp']:+8.0f} ({r['rel_change_pct']:+6.2f}%) | "
            f"95%CI=[{r['ci95_low']:+.0f}, {r['ci95_high']:+.0f}] | d={r['cohens_d']:+.3f} | p_holm={r['holm_bonferroni_pval']:.2e}",
            flush=True,
        )

    print("\n--- Table 6 (Regional Disaggregation) ---", flush=True)
    key_pols = ["No_Share_Siloed", "Naive_DP_Equity_LP", "Naive_DP_DRO", "PPERM_DRO", "PPERM_DRO_100k", "Oracle_Equity_DRO"]
    reg_sum = df_all[df_all["policy"].isin(key_pols)].groupby(["region_id", "policy"])[cols].mean()
    for reg in REGIONS:
        print(f"  [{reg}]", flush=True)
        for pol in key_pols:
            r = reg_sum.loc[(reg, pol)]
            print(
                f"    {pol:20s} | Cost={r['total_social_cost']:9,.0f} | Fill={100*r['agg_fill_rate']:5.2f}% | "
                f"Waste={100*r['perishable_waste_rate']:5.2f}% | CVaR={r['cvar90_weighted_deprivation']:.3f} | "
                f"Desert={100*r['road_desert_fill_rate']:5.2f}% | Atk={r['atkinson_inequality']:.4f}",
                flush=True,
            )


def run_suite_b_table7_synced() -> None:
    print("\n=== Suite B: Table 7A/7B (Synced EB_DP_NoDeconv_DRO using donor_eb) ===", flush=True)
    tract_rows = []
    policies = ["Naive_DP_DRO", "EB_DP_NoDeconv_DRO", "PPERM_DRO", "PPERM_DRO_100k", "PPERM_DRO_Scarf"]

    for r_idx, reg_id in enumerate(REGIONS):
        eco = load_regional_ecosystem(reg_id)
        params = CostGovernanceParams(cantelli_scale=1.0, naive_var_mult=1.0, donor_dev_clip_radius=15.0)
        params_100k = replace(params, lambda_equity=100_000.0)
        traj = simulate_ecosystem_trajectories(eco, params, n_eval_periods=16, shock_severity=1.0, seed=10000 * (r_idx + 1) + 2026)
        D_real = traj["D_realized"]
        A_tot = traj["A_total_true"]
        M = params.history_window
        total_T = D_real.shape[0]
        Y_rdp, G_rdp, sig_rdp_vec, hub_dp_std_rdp = _generate_dp_streams(
            eco, params, traj, epsilon_dp=0.5, seed=50000 + 10000 * (r_idx + 1) + 2026
        )
        p_over_h = params.p_shortage_perishable / params.h_spoilage_perishable
        cantelli_mult = np.sqrt((1.0 - params.supply_reliability_alpha) / params.supply_reliability_alpha) * params.cantelli_scale

        for t in range(M, total_T):
            mu_eb, sig_sq_pperm, hub_cap_pperm, mu_naive_dp, sig_sq_naive_dro, hub_cap_naive_dro = _compute_period_moments(
                eco, params, Y_rdp, G_rdp, sig_rdp_vec, hub_dp_std_rdp, t
            )
            # Synced EB_DP_NoDeconv_DRO hub capacity: uses donor_eb (matching pperm_dro.py line 918 bit-for-bit!)
            s2_hub_rdp = np.var(G_rdp[t - M : t], axis=0, ddof=1)
            deconv_hub_var = np.maximum(s2_hub_rdp - (hub_dp_std_rdp ** 2), (0.08 * eco.hub_donor_mean) ** 2)
            gamma_hub = deconv_hub_var / (deconv_hub_var + (hub_dp_std_rdp ** 2) + 1e-8)
            donor_eb = np.maximum(gamma_hub * G_rdp[t] + (1.0 - gamma_hub) * eco.hub_donor_mean, 0.0)
            hub_cap_eb_nodeconv = eco.hub_tefap + np.maximum(donor_eb - cantelli_mult * np.sqrt(s2_hub_rdp), 0.0)

            crit_naive = p_over_h * (np.maximum(mu_naive_dp[:, 0], 1.0) ** 2)
            in_naive_reg2 = sig_sq_naive_dro[:, 0] >= crit_naive

            configs = {
                "Naive_DP_DRO": (params, mu_naive_dp, sig_sq_naive_dro, hub_cap_naive_dro, True),
                "EB_DP_NoDeconv_DRO": (params, mu_eb, sig_sq_naive_dro, hub_cap_eb_nodeconv, True),
                "PPERM_DRO": (params, mu_eb, sig_sq_pperm, hub_cap_pperm, True),
                "PPERM_DRO_100k": (params_100k, mu_eb, sig_sq_pperm, hub_cap_pperm, True),
                "PPERM_DRO_Scarf": (params, mu_eb, sig_sq_pperm, hub_cap_pperm, False),
            }

            for pol in policies:
                p_obj, mu_in, sig_in, cap_in, use_nonneg = configs[pol]
                x_disp, _ = solve_socp_dispatch(eco, p_obj, mu_in, sig_in, cap_in, use_equity_cvar=True, nonneg_support=use_nonneg)
                q_phys, tract_fill, excess_P, q_phys_P = _compute_tract_diagnostics(eco, p_obj, x_disp, D_real[t], A_tot[t])
                crit_P = p_over_h * (np.maximum(mu_in[:, 0], 1.0) ** 2)
                is_reg2 = sig_in[:, 0] >= crit_P
                for i in range(len(tract_fill)):
                    tract_rows.append({
                        "policy": pol, "is_regime2": int(is_reg2[i]), "in_naive_reg2": int(in_naive_reg2[i]),
                        "zero_tot": int((q_phys[i, 0] + q_phys[i, 1]) < 1e-3),
                        "fill_lt_10": int(tract_fill[i] < 0.10), "fill_lt_25": int(tract_fill[i] < 0.25),
                        "fill_lt_50": int(tract_fill[i] < 0.50), "tract_fill": float(tract_fill[i]),
                        "excess_P": float(excess_P[i]), "q_phys_P": float(q_phys_P[i]),
                    })

    df_t = pd.DataFrame(tract_rows)
    sum_a = []
    for pol in ["Naive_DP_DRO", "EB_DP_NoDeconv_DRO", "PPERM_DRO", "PPERM_DRO_Scarf"]:
        sub = df_t[df_t["policy"] == pol]
        for reg_lbl, mask in [("Regime_I_Moderate", sub["is_regime2"] == 0), ("Regime_II_Extreme", sub["is_regime2"] == 1)]:
            s = sub[mask]
            n = len(s)
            waste = float(s["excess_P"].sum() / max(s["q_phys_P"].sum(), 1e-9)) if n > 0 else 0.0
            sum_a.append({
                "policy": pol, "regime": reg_lbl, "n_tw": n, "pct_tw": round(100 * n / len(sub), 1),
                "zero_pct": round(100 * s["zero_tot"].mean(), 2) if n > 0 else 0.0,
                "lt10_pct": round(100 * s["fill_lt_10"].mean(), 2) if n > 0 else 0.0,
                "lt25_pct": round(100 * s["fill_lt_25"].mean(), 2) if n > 0 else 0.0,
                "lt50_pct": round(100 * s["fill_lt_50"].mean(), 2) if n > 0 else 0.0,
                "mean_fill_pct": round(100 * s["tract_fill"].mean(), 2) if n > 0 else 0.0,
                "waste_pct": round(100 * waste, 2),
            })
    pd.DataFrame(sum_a).to_csv(RESULTS_DIR / "exp1_regime_theory_aligned.csv", index=False)

    sum_b = []
    for pol in ["Naive_DP_DRO", "PPERM_DRO", "PPERM_DRO_100k"]:
        s = df_t[(df_t["policy"] == pol) & (df_t["in_naive_reg2"] == 1)]
        waste = float(s["excess_P"].sum() / max(s["q_phys_P"].sum(), 1e-9))
        sum_b.append({
            "policy": pol, "n_cohort": len(s),
            "zero_pct": round(100 * s["zero_tot"].mean(), 2), "lt10_pct": round(100 * s["fill_lt_10"].mean(), 2),
            "lt25_pct": round(100 * s["fill_lt_25"].mean(), 2), "lt50_pct": round(100 * s["fill_lt_50"].mean(), 2),
            "mean_fill_pct": round(100 * s["tract_fill"].mean(), 2), "waste_pct": round(100 * waste, 2),
        })
    pd.DataFrame(sum_b).to_csv(RESULTS_DIR / "exp1_cohort_theory_aligned.csv", index=False)

    print("--- Table 7 Panel A ---", flush=True)
    for r in sum_a:
        print(f"  {r['policy']:20s} | {r['regime']:18s} | n={r['n_tw']:5d} ({r['pct_tw']:4.1f}%) | Zero={r['zero_pct']:5.2f}% | <10%={r['lt10_pct']:5.2f}% | <25%={r['lt25_pct']:5.2f}% | <50%={r['lt50_pct']:5.2f}% | Fill={r['mean_fill_pct']:5.2f}% | Waste={r['waste_pct']:5.2f}%", flush=True)
    print("--- Table 7 Panel B (Fixed Cohort) ---", flush=True)
    for r in sum_b:
        print(f"  {r['policy']:16s} | n={r['n_cohort']:4d} | Zero={r['zero_pct']:5.2f}% | <10%={r['lt10_pct']:5.2f}% | <25%={r['lt25_pct']:5.2f}% | <50%={r['lt50_pct']:5.2f}% | Fill={r['mean_fill_pct']:5.2f}% | Waste={r['waste_pct']:5.2f}%", flush=True)


def run_suite_c_exact_privacy_sweep() -> None:
    print("\n=== Suite C: Exact D>=0 Privacy Sweep (Table 8, c_sup=1.0, mult=1.0, Exact Donor DP) ===", flush=True)
    epsilons = [0.15, 0.25, 0.50, 1.0, 2.0, 5.0]
    dfs = []
    for r_idx, reg_id in enumerate(REGIONS):
        eco = load_regional_ecosystem(reg_id)
        params = CostGovernanceParams(cantelli_scale=1.0, naive_var_mult=1.0, donor_dev_clip_radius=15.0)
        traj = simulate_ecosystem_trajectories(eco, params, n_eval_periods=14, shock_severity=1.0, seed=10000 * (r_idx + 1) + 2026)
        # Bounds (Siloed & Oracle)
        df_b = run_policy_suite_on_trajectory(
            eco, params, traj, epsilon_dp=0.5,
            policies=["No_Share_Siloed", "Oracle_Equity_DRO"],
            seed=50000 + 10000 * (r_idx + 1) + 2026, nonneg_support=True,
        )
        df_b["epsilon_dp"] = -1.0
        dfs.append(df_b)
        for eps in epsilons:
            df_e = run_policy_suite_on_trajectory(
                eco, params, traj, epsilon_dp=eps,
                policies=["Naive_DP_DRO", "Naive_DP_Equity_LP", "PPERM_DRO"],
                seed=50000 + 10000 * (r_idx + 1) + 2026, nonneg_support=True,
            )
            df_e["epsilon_dp"] = eps
            dfs.append(df_e)
    df_all = pd.concat(dfs, ignore_index=True)
    df_all.to_csv(RESULTS_DIR / "exp2_privacy_theory_aligned.csv", index=False)

    print("--- Bounds (No_Share_Siloed & Oracle_Equity_DRO) ---", flush=True)
    for pol in ["No_Share_Siloed", "Oracle_Equity_DRO"]:
        s = df_all[df_all["policy"] == pol]
        print(f"  {pol:20s} | Cost=${s['total_social_cost'].mean():9,.0f} | Fill={100*s['agg_fill_rate'].mean():5.2f}% | Waste={100*s['perishable_waste_rate'].mean():4.2f}% | CVaR={s['cvar90_weighted_deprivation'].mean():.3f} | Q1={100*s['small_tract_fill_rate'].mean():5.2f}% | Atk={s['atkinson_inequality'].mean():.4f} | JointF={100*s['hub_joint_feasible'].mean():5.1f}%", flush=True)
    print("--- Table 8 Privacy Sweep ---", flush=True)
    for eps in epsilons:
        for pol in ["Naive_DP_DRO", "Naive_DP_Equity_LP", "PPERM_DRO"]:
            s = df_all[(df_all["epsilon_dp"] == eps) & (df_all["policy"] == pol)]
            print(f"  eps={eps:4.2f} | {pol:18s} | Cost=${s['total_social_cost'].mean():9,.0f} | Fill={100*s['agg_fill_rate'].mean():5.2f}% | Waste={100*s['perishable_waste_rate'].mean():5.2f}% | CVaR={s['cvar90_weighted_deprivation'].mean():.3f} | Q1={100*s['small_tract_fill_rate'].mean():5.2f}% | Atk={s['atkinson_inequality'].mean():.4f} | JointF={100*s['hub_joint_feasible'].mean():5.1f}%", flush=True)


def run_suite_d_pareto_4regions() -> None:
    print("\n=== Suite D: 4-Region Exact D>=0 Pareto (Table 9B, Exact Store-Clipped Donor DP) ===", flush=True)
    lambdas = [0.0, 3000.0, 8000.0, 18000.0, 35000.0, 60000.0, 100000.0]
    p_rows = []
    for r_idx, reg_id in enumerate(REGIONS):
        eco = load_regional_ecosystem(reg_id)
        base_params = CostGovernanceParams(cantelli_scale=1.0, naive_var_mult=1.0, donor_dev_clip_radius=15.0)
        traj = simulate_ecosystem_trajectories(eco, base_params, n_eval_periods=12, seed=10000 * (r_idx + 1) + 2026)
        D_real = traj["D_realized"]
        A_tot = traj["A_total_true"]
        M = base_params.history_window
        total_T = D_real.shape[0]
        Y_rdp, G_rdp, sig_rdp_vec, hub_dp_std_rdp = _generate_dp_streams(
            eco, base_params, traj, epsilon_dp=0.5, seed=50000 + 10000 * (r_idx + 1) + 2026
        )
        for lam in lambdas:
            p_lam = replace(base_params, lambda_equity=lam)
            for t in range(M, total_T):
                mu_eb, sig_sq_pperm, hub_cap_pperm, _, _, _ = _compute_period_moments(
                    eco, p_lam, Y_rdp, G_rdp, sig_rdp_vec, hub_dp_std_rdp, t
                )
                x_disp, _ = solve_socp_dispatch(
                    eco, p_lam, mu_eb, sig_sq_pperm, hub_cap_pperm,
                    use_equity_cvar=(lam > 0.0), nonneg_support=True,
                )
                m = evaluate_dispatch_realization(eco, p_lam, x_disp, D_real[t], A_tot[t])
                m.update({"region_id": reg_id, "period": t - M, "lambda_equity": lam})
                p_rows.append(m)
    df_p = pd.DataFrame(p_rows)
    df_p.to_csv(RESULTS_DIR / "exp3_pareto_theory_aligned.csv", index=False)
    for lam, g in df_p.groupby("lambda_equity"):
        print(
            f"  lam={lam:8,.0f} | Cost=${g['total_social_cost'].mean():9,.0f} | Trans=${g['transport_cost'].mean():6,.0f} | "
            f"Waste={100*g['perishable_waste_rate'].mean():4.2f}% | CVaR={g['cvar90_weighted_deprivation'].mean():.3f} | "
            f"Desert={100*g['road_desert_fill_rate'].mean():5.2f}% | Q1={100*g['small_tract_fill_rate'].mean():5.2f}% | "
            f"Atk={g['atkinson_inequality'].mean():.4f} | Zero={100*g['zero_alloc_tot_rate'].mean():4.2f}%",
            flush=True,
        )


if __name__ == "__main__":
    run_suite_b_table7_synced()
    run_suite_c_exact_privacy_sweep()
    run_suite_d_pareto_4regions()
    run_suite_a_40clusters()
