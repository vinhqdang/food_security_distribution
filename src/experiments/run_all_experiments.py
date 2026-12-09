#!/usr/bin/env python3
"""
Master Empirical Experiment Runner for IJPDLM Manuscript:
- Experiment 1: Multi-Region Head-to-Head Evaluation & CIMO Component Ablations
                (4 complete-territory USDA ecosystems x 3 seeds x 16 eval weeks = 192 paired ecosystem-weeks)
                with Wilcoxon signed-rank, paired t-tests, Holm-Bonferroni correction, and 95% bootstrap CIs.
- Experiment 2: Privacy-Utility-Equity Frontier across epsilon in {0.15, 0.25, 0.50, 1.0, 2.0, 5.0}.
- Experiment 3: Compound Disruption Stress Test (shock severity in {0.75, 1.0, 1.35, 1.75})
                & Distributive Equity Pareto Frontier (lambda_equity sweep).
- Experiment 4: State-Wide Algorithmic Scalability Benchmark (`Clarabel` SOCP vs `PPERM-ADMM`, N up to 2,000 real tracts).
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
from scipy import stats

from src.models.pperm_dro import (
    CostGovernanceParams,
    load_regional_ecosystem,
    simulate_ecosystem_trajectories,
    run_policy_suite_on_trajectory,
    solve_socp_dispatch,
    solve_pperm_admm,
    evaluate_dispatch_realization,
    haversine_matrix,
    RegionalEcosystem,
)

RESULTS_DIR = Path("results")
REGIONS = [
    "Baltimore_Urban_MD",
    "SE_Texas_Gulf_TX",
    "Mississippi_Delta_MS",
    "Appalachia_Coalfield_KY",
]


def _run_region_seed_task(args: tuple[str, int, int, float, float, list[str] | None]) -> pd.DataFrame:
    reg_id, seed, n_eval, eps_dp, shock_sev, pols = args
    params = CostGovernanceParams()
    eco = load_regional_ecosystem(reg_id)
    traj = simulate_ecosystem_trajectories(eco, params, n_eval_periods=n_eval, shock_severity=shock_sev, seed=seed)
    df = run_policy_suite_on_trajectory(eco, params, traj, epsilon_dp=eps_dp, policies=pols, seed=seed + 77)
    df["seed"] = seed
    df["shock_severity"] = shock_sev
    return df


def compute_statistical_tests(df_exp1: pd.DataFrame) -> pd.DataFrame:
    """
    Cluster-level paired statistical inference comparing `PPERM_DRO` against every benchmark.
    To avoid temporal pseudoreplication across weeks within the same trajectory, observations are
    first aggregated to independent (region_id, seed) trajectory clusters (K = 40 clusters across
    4 regions x 10 seeds), reporting cluster mean differences, 2,000-draw cluster-bootstrap 95% CIs,
    paired Cohen's d effect sizes, and Holm-Bonferroni adjusted cluster Wilcoxon p-values.
    """
    cluster_keys = ["region_id", "seed"]
    metrics = [
        ("total_social_cost", "lower"),
        ("agg_fill_rate", "higher"),
        ("perishable_waste_rate", "lower"),
        ("cvar90_weighted_deprivation", "lower"),
        ("road_desert_fill_rate", "higher"),
        ("small_tract_fill_rate", "higher"),
        ("atkinson_inequality", "lower"),
    ]
    metric_cols = [m[0] for m in metrics]
    df_clust = df_exp1.groupby(["region_id", "seed", "policy"], as_index=False)[metric_cols].mean()

    pperm = df_clust[df_clust["policy"] == "PPERM_DRO"].set_index(cluster_keys)
    other_pols = [p for p in df_clust["policy"].unique() if p != "PPERM_DRO"]

    rows = []
    rng = np.random.default_rng(2026)
    for m_col, better_dir in metrics:
        p_vals_raw = []
        temp_rows = []
        x_ref = pperm[m_col]
        for pol in other_pols:
            other = df_clust[df_clust["policy"] == pol].set_index(cluster_keys)[m_col]
            aligned = pd.concat([x_ref.rename("pperm"), other.rename("base")], axis=1).dropna()
            diff = aligned["pperm"].to_numpy() - aligned["base"].to_numpy()
            mean_diff = float(np.mean(diff))
            sd_diff = float(np.std(diff, ddof=1))
            cohens_d = mean_diff / max(sd_diff, 1e-12)
            rel_pct = 100.0 * mean_diff / max(abs(float(aligned["base"].mean())), 1e-8)

            t_stat, p_t = stats.ttest_rel(aligned["pperm"], aligned["base"])
            try:
                _, p_w = stats.wilcoxon(diff)
            except ValueError:
                p_w = 1.0

            # 2,000-draw cluster-bootstrap 95% CI on mean_diff
            boot_idx = rng.integers(0, len(diff), size=(2000, len(diff)))
            boot_means = diff[boot_idx].mean(axis=1)
            ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])

            p_vals_raw.append(float(p_w))
            temp_rows.append({
                "metric": m_col,
                "better_direction": better_dir,
                "comparator_policy": pol,
                "n_clusters": len(diff),
                "pperm_mean": round(float(aligned["pperm"].mean()), 5),
                "comparator_mean": round(float(aligned["base"].mean()), 5),
                "mean_diff_pperm_minus_comp": round(mean_diff, 5),
                "rel_change_pct": round(rel_pct, 2),
                "ci95_low": round(float(ci_low), 5),
                "ci95_high": round(float(ci_high), 5),
                "cohens_d": round(float(cohens_d), 3),
                "paired_t_stat": round(float(t_stat), 3),
                "paired_t_pval": float(p_t),
                "wilcoxon_pval": float(p_w),
            })

        # Holm-Bonferroni adjustment within each metric family
        order = np.argsort(p_vals_raw)
        m_tests = len(p_vals_raw)
        adj_p = np.empty(m_tests)
        running_max = 0.0
        for rank, idx in enumerate(order):
            val = min(1.0, p_vals_raw[idx] * (m_tests - rank))
            running_max = max(running_max, val)
            adj_p[idx] = running_max
        for idx, r in enumerate(temp_rows):
            r["holm_bonferroni_pval"] = float(adj_p[idx])
            rows.append(r)

    return pd.DataFrame(rows)


def run_exp3_pareto_frontier() -> pd.DataFrame:
    """Sweep equity governance priority lambda_equity to map the Efficiency-Equity Pareto Frontier."""
    lambdas = [0.0, 3000.0, 8000.0, 18000.0, 35000.0, 60000.0]
    rows = []
    for reg_id in ["Baltimore_Urban_MD", "Mississippi_Delta_MS", "Appalachia_Coalfield_KY"]:
        eco = load_regional_ecosystem(reg_id)
        base_params = CostGovernanceParams()
        traj = simulate_ecosystem_trajectories(eco, base_params, n_eval_periods=12, seed=2026)
        for lam in lambdas:
            p_lam = replace(base_params, lambda_equity=lam)
            df_lam = run_policy_suite_on_trajectory(
                eco, p_lam, traj, epsilon_dp=0.5,
                policies=["PPERM_DRO", "Oracle_Equity_DRO"],
                seed=303,
            )
            df_lam["lambda_equity"] = lam
            rows.append(df_lam)
    return pd.concat(rows, ignore_index=True)


def run_exp4_scalability_benchmark() -> pd.DataFrame:
    """
    Scale real USDA 2025 SRAM + Census Gazetteer tracts from N=100 up to N=2,000 tracts
    (drawn from TX + MS + KY + MD real census tracts) comparing interior-point `Clarabel`
    against our license-free pure-NumPy `PPERM-ADMM` operator-splitting solver (CIMO DP4).
    """
    gen = pd.read_csv("data/raw/sram_2025/SRAM General Tract Characteristics Data.csv", encoding="latin1")
    dd = pd.read_csv("data/raw/sram_2025/SRAM Driving Distance Data.csv", encoding="latin1", usecols=[
        "CensusTract20", "DD_SRAM_LILATracts_halfAnd10", "DD_SRAM_LAPOP05_10"
    ])
    gaz = pd.read_csv("data/raw/gaz_tracts_2020/2020_Gaz_tracts_national.txt", sep="\t", dtype={"GEOID": "int64"})
    gaz.columns = [c.strip() for c in gaz.columns]
    merged = (
        gen[gen["State"].isin(["Texas", "Mississippi", "Kentucky", "Maryland"]) & (gen["POP2020"] > 200)]
        .merge(dd, on="CensusTract20")
        .merge(gaz[["GEOID", "INTPTLAT", "INTPTLONG"]], left_on="CensusTract20", right_on="GEOID")
        .dropna(subset=["INTPTLAT", "INTPTLONG"])
        .sort_values("CensusTract20")
        .reset_index(drop=True)
    )

    params = CostGovernanceParams()
    sizes = [100, 250, 500, 1000, 2000]
    rows = []
    rng = np.random.default_rng(2026)

    for N_target in sizes:
        sub = merged.iloc[:N_target].copy().reset_index(drop=True)
        H_hubs = max(3, min(10, N_target // 120))
        hub_idx = np.linspace(0, N_target - 1, H_hubs, dtype=int)
        h_lat = sub.loc[hub_idx, "INTPTLAT"].to_numpy()
        h_lon = sub.loc[hub_idx, "INTPTLONG"].to_numpy()
        dist_hi = np.maximum(
            haversine_matrix(h_lat, h_lon, sub["INTPTLAT"].to_numpy(), sub["INTPTLONG"].to_numpy()) * 1.38,
            0.75,
        )

        snap_hh = np.maximum(pd.to_numeric(sub["TractSNAP"], errors="coerce").fillna(50.0).to_numpy(), 10.0)
        base_tot = 0.25 * snap_hh + 12.0
        mu_hat = np.column_stack([0.42 * base_tot, 0.58 * base_tot])
        sigma_sq = (0.24 * mu_hat) ** 2
        vuln_w = 1.0 + 0.5 * pd.to_numeric(sub["DD_SRAM_LILATracts_halfAnd10"], errors="coerce").fillna(0.0).to_numpy()

        tot_supply = 0.86 * mu_hat.sum(axis=0)
        hub_cap = np.tile(tot_supply / H_hubs, (H_hubs, 1))

        sub_df_mock = pd.DataFrame({
            "DD_SRAM_LILATracts_halfAnd10": pd.to_numeric(sub["DD_SRAM_LILATracts_halfAnd10"], errors="coerce").fillna(0).astype(int),
            "Hidden_Road_LILA_1And10": np.zeros(N_target, dtype=int),
            "POP2020": sub["POP2020"].to_numpy(),
        })
        eco_mock = RegionalEcosystem(
            region_id=f"Scale_N{N_target}",
            tracts_df=sub_df_mock,
            donors_df=pd.DataFrame(),
            hubs_df=pd.DataFrame(),
            dist_hi=dist_hi,
            mu_prior=mu_hat,
            true_sigma_d=np.sqrt(sigma_sq),
            vuln_w=vuln_w,
            hub_tefap=0.5 * hub_cap,
            hub_donor_mean=0.5 * hub_cap,
            hub_donor_counts=np.full(H_hubs, 20.0),
        )

        x_socp, rt_socp = solve_socp_dispatch(eco_mock, params, mu_hat, sigma_sq, hub_cap)
        admm_out = solve_pperm_admm(dist_hi, vuln_w, params, mu_hat, sigma_sq, hub_cap, max_iter=400, rho=0.35, tol=1e-4)

        D_test = np.maximum(mu_hat + rng.normal(0.0, np.sqrt(sigma_sq)), 1.0)
        m_socp = evaluate_dispatch_realization(eco_mock, params, x_socp, D_test, hub_cap)
        m_admm = evaluate_dispatch_realization(eco_mock, params, admm_out["x"], D_test, hub_cap)
        gap_pct = 100.0 * abs(m_admm["total_social_cost"] - m_socp["total_social_cost"]) / m_socp["total_social_cost"]

        rows.append({
            "n_tracts": N_target,
            "n_hubs": H_hubs,
            "n_decision_vars": 2 * H_hubs * N_target + 3 * N_target + 1,
            "clarabel_socp_sec": round(rt_socp, 4),
            "pperm_admm_sec": round(float(admm_out["runtime_sec"]), 4),
            "admm_iters": int(admm_out["iters"]),
            "socp_social_cost": round(m_socp["total_social_cost"], 2),
            "admm_social_cost": round(m_admm["total_social_cost"], 2),
            "realized_cost_gap_pct": round(gap_pct, 3),
            "socp_fill_rate": round(m_socp["agg_fill_rate"], 4),
            "admm_fill_rate": round(m_admm["agg_fill_rate"], 4),
        })
        print(f"  [Scale N={N_target:4d}, H={H_hubs:2d}] Clarabel={rt_socp:.3f}s | ADMM={admm_out['runtime_sec']:.3f}s ({admm_out['iters']} iters) | Cost diff={gap_pct:.2f}%")

    return pd.DataFrame(rows)


def main() -> None:
    t_start = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    max_workers = min(8, os.cpu_count() or 4)

    print(f"[Exp 1] Running Multi-Region Head-to-Head & Ablations across {len(REGIONS)} ecosystems x 10 seeds (workers={max_workers})...")
    seeds = list(range(2020, 2030))
    exp1_tasks = [(reg, sd, 16, 0.5, 1.0, None) for reg in REGIONS for sd in seeds]
    exp1_dfs = []
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(_run_region_seed_task, t) for t in exp1_tasks]
        for f in as_completed(futs):
            exp1_dfs.append(f.result())
    df_exp1 = pd.concat(exp1_dfs, ignore_index=True)
    df_exp1.to_csv(RESULTS_DIR / "exp1_regional_ablation_raw.csv", index=False)

    exp1_summary = (
        df_exp1.groupby(["region_id", "policy"], as_index=False)[
            [
                "total_social_cost", "transport_cost", "shortage_cost", "spoilage_cost",
                "agg_fill_rate", "perishable_fill_rate", "perishable_waste_rate",
                "cvar90_deprivation", "cvar90_weighted_deprivation", "atkinson_inequality",
                "road_desert_fill_rate", "hidden_desert_fill_rate", "small_tract_fill_rate",
                "desert_fresh_share", "solve_time_sec",
            ]
        ]
        .mean()
    )
    exp1_summary.to_csv(RESULTS_DIR / "exp1_regional_summary.csv", index=False)

    exp1_pooled = (
        df_exp1.groupby("policy", as_index=False)[
            [
                "total_social_cost", "transport_cost", "shortage_cost", "spoilage_cost",
                "agg_fill_rate", "perishable_fill_rate", "perishable_waste_rate",
                "cvar90_deprivation", "cvar90_weighted_deprivation", "atkinson_inequality",
                "road_desert_fill_rate", "hidden_desert_fill_rate", "small_tract_fill_rate",
                "desert_fresh_share", "solve_time_sec",
            ]
        ]
        .mean()
    )
    exp1_pooled.to_csv(RESULTS_DIR / "exp1_pooled_summary.csv", index=False)

    df_stats = compute_statistical_tests(df_exp1)
    df_stats.to_csv(RESULTS_DIR / "exp1_statistical_tests.csv", index=False)
    print("  -> Exp 1 complete. Pooled summary:")
    print(exp1_pooled[["policy", "total_social_cost", "agg_fill_rate", "perishable_waste_rate", "cvar90_weighted_deprivation", "road_desert_fill_rate", "small_tract_fill_rate"]].to_string(index=False))

    print("\n[Exp 2] Running Privacy-Utility-Equity Frontier across epsilon in {0.15, 0.25, 0.50, 1.0, 2.0, 5.0}...")
    eps_grid = [0.15, 0.25, 0.50, 1.0, 2.0, 5.0]
    dp_pols = ["Naive_DP_Equity_LP", "Naive_DP_DRO", "EB_DP_NoDeconv_DRO", "Deconvolved_Utilitarian_DRO", "PPERM_DRO", "No_Share_Siloed", "Oracle_Equity_DRO"]
    exp2_tasks = [(reg, 2026, 14, eps, 1.0, dp_pols) for reg in REGIONS for eps in eps_grid]
    exp2_dfs = []
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(_run_region_seed_task, t) for t in exp2_tasks]
        for f in as_completed(futs):
            exp2_dfs.append(f.result())
    df_exp2 = pd.concat(exp2_dfs, ignore_index=True)
    df_exp2_sum = (
        df_exp2.groupby(["epsilon_dp", "policy"], as_index=False)[
            [
                "total_social_cost", "agg_fill_rate", "perishable_waste_rate",
                "cvar90_weighted_deprivation", "road_desert_fill_rate", "small_tract_fill_rate", "atkinson_inequality",
            ]
        ]
        .mean()
    )
    df_exp2_sum.to_csv(RESULTS_DIR / "exp2_privacy_frontier.csv", index=False)
    print("  -> Exp 2 complete.")

    print("\n[Exp 3A] Running Compound Disruption Severity Sweep ({0.75, 1.0, 1.35, 1.75})...")
    sev_grid = [0.75, 1.00, 1.35, 1.75]
    sev_pols = ["No_Share_Siloed", "Full_Vis_Equity_LP", "Naive_DP_Equity_LP", "Naive_DP_DRO", "PPERM_DRO", "Oracle_Equity_DRO"]
    exp3a_tasks = [(reg, 2026, 14, 0.5, sev, sev_pols) for reg in REGIONS for sev in sev_grid]
    exp3a_dfs = []
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(_run_region_seed_task, t) for t in exp3a_tasks]
        for f in as_completed(futs):
            exp3a_dfs.append(f.result())
    df_exp3a = pd.concat(exp3a_dfs, ignore_index=True)
    df_exp3a_sum = (
        df_exp3a.groupby(["shock_severity", "policy"], as_index=False)[
            [
                "total_social_cost", "agg_fill_rate", "perishable_waste_rate",
                "cvar90_weighted_deprivation", "road_desert_fill_rate", "small_tract_fill_rate",
            ]
        ]
        .mean()
    )
    df_exp3a_sum.to_csv(RESULTS_DIR / "exp3a_shock_severity.csv", index=False)

    print("[Exp 3B] Running Distributive Equity Pareto Frontier (lambda_equity sweep)...")
    df_exp3b = run_exp3_pareto_frontier()
    df_exp3b_sum = (
        df_exp3b.groupby(["lambda_equity", "policy"], as_index=False)[
            [
                "total_social_cost", "transport_cost", "agg_fill_rate",
                "cvar90_weighted_deprivation", "road_desert_fill_rate", "atkinson_inequality",
            ]
        ]
        .mean()
    )
    df_exp3b_sum.to_csv(RESULTS_DIR / "exp3b_equity_pareto.csv", index=False)

    print("\n[Exp 4] Running State-Wide Algorithmic Scalability Benchmark (N=100..2,000 real tracts)...")
    df_exp4 = run_exp4_scalability_benchmark()
    df_exp4.to_csv(RESULTS_DIR / "exp4_scalability.csv", index=False)

    print(f"\nAll 4 experimental suites completed cleanly in {time.perf_counter() - t_start:.1f}s!")


if __name__ == "__main__":
    main()
