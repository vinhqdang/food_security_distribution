#!/usr/bin/env python3
"""
COR Round-6 Theory-Aligned Master Verification Suite:
  Suite A (P0): Main 40-cluster benchmark (4 US regions x 10 seeds x 16 eval weeks = 640 weeks)
    with:
      - Exact theoretical Cantelli bound (c_sup = 1.0, deterministic TEFAP lower bound, Prop. 3)
      - Exact Proposition 2 naive baseline variance (naive_var_mult = 1.0, Sigma^naive = s_Y^2)
      - Truly independent RNG streams per (region_idx, seed) cluster (exact CRN across policies within cluster)
      - All 11 policies including PPERM_DRO (18k), PPERM_DRO_100k, and PPERM_DRO_Scarf.
    Saves `results/exp1_theory_aligned_640.csv` & `results/exp1_theory_aligned_stats.csv`.

  Suite B (P0): Controlled Sensitivity to Cantelli scaling (c_sup in {1.0, 0.45}) and
    Naive baseline variance multiplier (naive_var_mult in {1.0, 1.47}).
    Saves `results/exp_sensitivity_cantelli_naive_mult.csv`.

  Suite C (P0/P1): Theory-aligned Table 7 Panel A (Regime I/II), Table 7 Panel B (Fixed Cohort
    of Naive_DP_DRO Regime-II tract-weeks), and Table 9 Panel B (Exact D>=0 Pareto up to 100k).
    Saves `results/exp1_regime_theory_aligned.csv`, `results/exp1_cohort_theory_aligned.csv`,
    and `results/exp3_pareto_theory_aligned.csv`.

  Suite D (P1): Matched-KKT Time-to-Tolerance Ablation at N = 4,000 comparing
    Hub-SSN-only (diagonal Q) vs. Full PPERM-SSNAL (Hub SSN + Arrowhead SSN).
    Saves `results/ssnal_matched_tol_ablation_4000.csv`.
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
from src.models.pperm_ssnal import (
    solve_pperm_ssnal,
    solve_nonneg_socp_cvxpy,
    evaluate_unified_original_kkt,
    exact_nonneg_dro_obj,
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


def _run_independent_cluster(args: tuple[int, str, int]) -> pd.DataFrame:
    reg_idx, reg_id, seed = args
    # Truly independent RNG streams per (region_idx, seed) cluster; exact CRN across policies within cluster
    traj_seed = 10000 * (reg_idx + 1) + seed
    dp_seed = 50000 + 10000 * (reg_idx + 1) + seed
    params = CostGovernanceParams(cantelli_scale=1.0, naive_var_mult=1.0)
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
    print("\n=== Suite A: Theory-Aligned 40 Independent Clusters (c_sup=1.0, naive_mult=1.0, Exact D>=0) ===", flush=True)
    t0 = time.perf_counter()
    seeds = list(range(2020, 2030))
    tasks = [(r_idx, reg, sd) for r_idx, reg in enumerate(REGIONS) for sd in seeds]
    dfs = []
    with ProcessPoolExecutor(max_workers=min(2, os.cpu_count() or 2)) as ex:
        futs = [ex.submit(_run_independent_cluster, t) for t in tasks]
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
    ]
    print("\n--- Table 5 (Theory-Aligned Exact D>=0, 40 Independent Clusters) ---", flush=True)
    summary = df_all.groupby("policy")[cols].mean().reindex(POLICIES_11)
    for pol, r in summary.iterrows():
        feas = 100.0 * (df_all[df_all["policy"] == pol]["hub_dock_rationed_cases"] <= 1e-6).mean()
        print(
            f"  {pol:28s} | Cost={r['total_social_cost']:9,.0f} | Fill={100*r['agg_fill_rate']:5.2f}% | "
            f"Waste={100*r['perishable_waste_rate']:5.2f}% | CVaR={r['cvar90_weighted_deprivation']:.3f} | "
            f"Desert={100*r['road_desert_fill_rate']:5.2f}% | Q1={100*r['small_tract_fill_rate']:5.2f}% | "
            f"Atk={r['atkinson_inequality']:.4f} | HubFeas={feas:5.1f}%",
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

    print("\n--- Table 6 (Regional Disaggregation, Theory-Aligned Exact D>=0) ---", flush=True)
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


def run_suite_b_sensitivity() -> None:
    print("\n=== Suite B: Sensitivity to c_sup (1.0 vs 0.45) and naive_var_mult (1.0 vs 1.47) ===", flush=True)
    t0 = time.perf_counter()
    configs = [
        ("Theory_Exact (c_sup=1.0, mult=1.0)", 1.0, 1.0),
        ("Relaxed_Cantelli (c_sup=0.45, mult=1.0)", 0.45, 1.0),
        ("Inflated_Naive (c_sup=1.0, mult=1.47)", 1.0, 1.47),
    ]
    rows = []
    for label, c_sup, n_mult in configs:
        dfs = []
        for r_idx, reg_id in enumerate(REGIONS):
            params = CostGovernanceParams(cantelli_scale=c_sup, naive_var_mult=n_mult)
            eco = load_regional_ecosystem(reg_id)
            traj = simulate_ecosystem_trajectories(eco, params, n_eval_periods=16, shock_severity=1.0, seed=10000 * (r_idx + 1) + 2026)
            df = run_policy_suite_on_trajectory(
                eco, params, traj, epsilon_dp=0.5,
                policies=["No_Share_Siloed", "Naive_DP_DRO", "EB_DP_NoDeconv_DRO", "PPERM_DRO"],
                seed=50000 + 10000 * (r_idx + 1) + 2026,
                nonneg_support=True,
            )
            dfs.append(df)
        d = pd.concat(dfs, ignore_index=True)
        for pol in ["No_Share_Siloed", "Naive_DP_DRO", "EB_DP_NoDeconv_DRO", "PPERM_DRO"]:
            s = d[d["policy"] == pol]
            rows.append({
                "config": label,
                "c_sup": c_sup,
                "naive_var_mult": n_mult,
                "policy": pol,
                "cost": round(s["total_social_cost"].mean(), 0),
                "waste_pct": round(100 * s["perishable_waste_rate"].mean(), 2),
                "q1_fill_pct": round(100 * s["small_tract_fill_rate"].mean(), 2),
                "atkinson": round(s["atkinson_inequality"].mean(), 4),
                "hub_feas_pct": round(100 * (s["hub_dock_rationed_cases"] <= 1e-6).mean(), 1),
            })
    df_sens = pd.DataFrame(rows)
    df_sens.to_csv(RESULTS_DIR / "exp_sensitivity_cantelli_naive_mult.csv", index=False)
    print(f"Completed Suite B in {time.perf_counter() - t0:.1f}s:", flush=True)
    for _, r in df_sens.iterrows():
        print(
            f"  {r['config']:40s} | {r['policy']:18s} | Cost=${r['cost']:7,.0f} | "
            f"Waste={r['waste_pct']:5.2f}% | Q1={r['q1_fill_pct']:5.2f}% | Atk={r['atkinson']:.4f} | Feas={r['hub_feas_pct']:5.1f}%",
            flush=True,
        )


def run_suite_c_regime_and_pareto() -> None:
    print("\n=== Suite C: Theory-Aligned Regime Audit (Table 7A/B) & Exact D>=0 Pareto (Table 9B) ===", flush=True)
    t0 = time.perf_counter()
    # 1. Table 7A & 7B (c_sup=1.0, naive_var_mult=1.0, independent seeds per region)
    tract_rows = []
    cohort_rows = []
    policies = ["Naive_DP_DRO", "EB_DP_NoDeconv_DRO", "PPERM_DRO", "PPERM_DRO_100k", "PPERM_DRO_Scarf"]

    for r_idx, reg_id in enumerate(REGIONS):
        eco = load_regional_ecosystem(reg_id)
        params = CostGovernanceParams(cantelli_scale=1.0, naive_var_mult=1.0)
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

        for t in range(M, total_T):
            mu_eb, sig_sq_pperm, hub_cap_pperm, mu_naive_dp, sig_sq_naive_dro, hub_cap_naive_dro = _compute_period_moments(
                eco, params, Y_rdp, G_rdp, sig_rdp_vec, hub_dp_std_rdp, t
            )
            # Naive_DP_DRO Regime II cohort mask
            crit_naive = p_over_h * (np.maximum(mu_naive_dp[:, 0], 1.0) ** 2)
            in_naive_reg2 = sig_sq_naive_dro[:, 0] >= crit_naive

            configs = {
                "Naive_DP_DRO": (params, mu_naive_dp, sig_sq_naive_dro, hub_cap_naive_dro, True),
                "EB_DP_NoDeconv_DRO": (params, mu_eb, sig_sq_naive_dro, hub_cap_naive_dro, True),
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
                    rec = {
                        "region_id": reg_id,
                        "policy": pol,
                        "is_regime2": int(is_reg2[i]),
                        "in_naive_reg2": int(in_naive_reg2[i]),
                        "zero_tot": int((q_phys[i, 0] + q_phys[i, 1]) < 1e-3),
                        "fill_lt_10": int(tract_fill[i] < 0.10),
                        "fill_lt_25": int(tract_fill[i] < 0.25),
                        "fill_lt_50": int(tract_fill[i] < 0.50),
                        "tract_fill": float(tract_fill[i]),
                        "excess_P": float(excess_P[i]),
                        "q_phys_P": float(q_phys_P[i]),
                    }
                    tract_rows.append(rec)

    df_t = pd.DataFrame(tract_rows)

    # Panel A summary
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
    df_a = pd.DataFrame(sum_a)
    df_a.to_csv(RESULTS_DIR / "exp1_regime_theory_aligned.csv", index=False)

    # Panel B fixed cohort summary
    sum_b = []
    for pol in ["Naive_DP_DRO", "PPERM_DRO", "PPERM_DRO_100k"]:
        s = df_t[(df_t["policy"] == pol) & (df_t["in_naive_reg2"] == 1)]
        waste = float(s["excess_P"].sum() / max(s["q_phys_P"].sum(), 1e-9))
        sum_b.append({
            "policy": pol, "n_cohort": len(s),
            "zero_pct": round(100 * s["zero_tot"].mean(), 2),
            "lt10_pct": round(100 * s["fill_lt_10"].mean(), 2),
            "lt25_pct": round(100 * s["fill_lt_25"].mean(), 2),
            "lt50_pct": round(100 * s["fill_lt_50"].mean(), 2),
            "mean_fill_pct": round(100 * s["tract_fill"].mean(), 2),
            "waste_pct": round(100 * waste, 2),
        })
    df_b = pd.DataFrame(sum_b)
    df_b.to_csv(RESULTS_DIR / "exp1_cohort_theory_aligned.csv", index=False)

    print("\n--- Table 7 Panel A (Theory-Aligned) ---", flush=True)
    for _, r in df_a.iterrows():
        print(
            f"  {r['policy']:20s} | {r['regime']:18s} | n={r['n_tw']:5d} ({r['pct_tw']:4.1f}%) | "
            f"Zero={r['zero_pct']:5.2f}% | <10%={r['lt10_pct']:5.2f}% | <25%={r['lt25_pct']:5.2f}% | "
            f"<50%={r['lt50_pct']:5.2f}% | Fill={r['mean_fill_pct']:5.2f}% | Waste={r['waste_pct']:5.2f}%",
            flush=True,
        )
    print("\n--- Table 7 Panel B (Fixed Naive_DP_DRO Regime-II Cohort, Theory-Aligned) ---", flush=True)
    for _, r in df_b.iterrows():
        print(
            f"  {r['policy']:16s} | n={r['n_cohort']:4d} | Zero={r['zero_pct']:5.2f}% | "
            f"<10%={r['lt10_pct']:5.2f}% | <25%={r['lt25_pct']:5.2f}% | <50%={r['lt50_pct']:5.2f}% | "
            f"Fill={r['mean_fill_pct']:5.2f}% | Waste={r['waste_pct']:5.2f}%",
            flush=True,
        )

    # 2. Table 9 Panel B (Exact D>=0 Pareto across ALL 4 US regions with c_sup=1.0!)
    lambdas = [0.0, 3000.0, 8000.0, 18000.0, 35000.0, 60000.0, 100000.0]
    p_rows = []
    for r_idx, reg_id in enumerate(REGIONS):
        eco = load_regional_ecosystem(reg_id)
        base_params = CostGovernanceParams(cantelli_scale=1.0, naive_var_mult=1.0)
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
                q_phys, tract_fill, _, _ = _compute_tract_diagnostics(eco, p_lam, x_disp, D_real[t], A_tot[t])
                m.update({
                    "region_id": reg_id, "period": t - M, "lambda_equity": lam,
                    "zero_alloc_tot_rate": float(np.mean(q_phys.sum(axis=1) < 1e-3)),
                })
                p_rows.append(m)
    df_p = pd.DataFrame(p_rows)
    df_p.to_csv(RESULTS_DIR / "exp3_pareto_theory_aligned.csv", index=False)
    print(f"\n--- Table 9 Panel B (Exact D>=0 Pareto, ALL 4 US Regions incl. SE Texas, c_sup=1.0) ({time.perf_counter()-t0:.1f}s) ---", flush=True)
    for lam, g in df_p.groupby("lambda_equity"):
        print(
            f"  lam={lam:8,.0f} | Cost=${g['total_social_cost'].mean():9,.0f} | Trans=${g['transport_cost'].mean():6,.0f} | "
            f"Waste={100*g['perishable_waste_rate'].mean():4.2f}% | CVaR={g['cvar90_weighted_deprivation'].mean():.3f} | "
            f"Desert={100*g['road_desert_fill_rate'].mean():5.2f}% | Q1={100*g['small_tract_fill_rate'].mean():5.2f}% | "
            f"Atk={g['atkinson_inequality'].mean():.4f} | Zero={100*g['zero_alloc_tot_rate'].mean():4.2f}%",
            flush=True,
        )


def run_suite_d_matched_tol_ablation() -> None:
    print("\n=== Suite D: Matched-Accuracy Time-to-Tolerance Ablation (Hub-SSN-only vs Full SSNAL, N=4,000) ===", flush=True)
    rng = np.random.default_rng(42)
    N, H = 4000, 12
    params = CostGovernanceParams()
    dist_hi = rng.uniform(2.0, 55.0, size=(H, N))
    mu_hat = np.column_stack([rng.uniform(8.0, 45.0, size=N), rng.uniform(12.0, 60.0, size=N)])
    sig_sq = (rng.uniform(0.18, 0.55, size=(N, 2)) * mu_hat) ** 2
    vuln_w = rng.uniform(1.0, 2.2, size=N)
    tot_sup = 0.86 * mu_hat.sum(axis=0)
    hub_cap = np.tile(tot_sup / H, (H, 1))

    # Reference Clarabel solution
    X_ref, _, _, _, _, _ = solve_nonneg_socp_cvxpy(dist_hi, vuln_w, params, mu_hat, sig_sq, hub_cap, solver="CLARABEL", tol=1e-7)
    ref_obj = float(exact_nonneg_dro_obj(X_ref, dist_hi, vuln_w, mu_hat, sig_sq, params))

    rows = []
    for variant, use_arrow in [("Hub_SSN_Only", False), ("Full_PPERM_SSNAL", True)]:
        for max_outer in [5, 10, 15, 20, 30, 45, 60]:
            out = solve_pperm_ssnal(
                dist_hi, vuln_w, params, mu_hat, sig_sq, hub_cap,
                max_outer=max_outer,
                tol=1e-9,  # force exact outer-iteration budget to trace time-to-tolerance
                use_hub_reduction=True,
                use_arrowhead_reduction=use_arrow,
            )
            st = out["state"]
            obj_val = float(exact_nonneg_dro_obj(out["x"], dist_hi, vuln_w, mu_hat, sig_sq, params))
            kkt = evaluate_unified_original_kkt(
                out["x"], st["nu"], st["gamma_nutr"], st["psi"], st["zeta"],
                dist_hi, vuln_w, mu_hat, sig_sq, hub_cap, params,
            )
            rel_diff = 100.0 * (obj_val - ref_obj) / abs(ref_obj)
            rows.append({
                "variant": variant,
                "max_outer": max_outer,
                "runtime_sec": round(float(out["runtime_sec"]), 3),
                "rel_obj_diff_pct": round(rel_diff, 5),
                "eta_kkt": float(kkt["full_kkt"]),
                "eta_p": float(kkt["eta_P"]),
                "eta_s": float(kkt["eta_S"]),
            })
            print(
                f"  {variant:18s} | outer={max_outer:2d} | t={out['runtime_sec']:6.3f}s | "
                f"rel_diff={rel_diff:+.5f}% | eta_kkt={kkt['full_kkt']:.2e} (P={kkt['eta_P']:.1e}, S={kkt['eta_S']:.1e})",
                flush=True,
            )
    pd.DataFrame(rows).to_csv(RESULTS_DIR / "ssnal_matched_tol_ablation_4000.csv", index=False)


if __name__ == "__main__":
    run_suite_d_matched_tol_ablation()
    run_suite_b_sensitivity()
    run_suite_c_regime_and_pareto()
    run_suite_a_40clusters()
