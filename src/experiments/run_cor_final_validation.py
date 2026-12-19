#!/usr/bin/env python3
"""
Final COR Pre-Submission Validation Suite:
  Part A (P0 #2): Full 40-cluster (4 US regions x 10 seeds x 16 eval weeks = 640 ecosystem-weeks)
    Experiment 1 benchmark rerun using the EXACT lifted nonnegative-support (D >= 0) SOCP (Eq. 16)
    for all DRO policies, plus `PPERM_DRO_Scarf` (Theorem 1 R-relaxation) as an explicit ablation row.
    Saves `results/exp1_nonneg_exact_640.csv` and `results/exp1_nonneg_stats.csv`.
  Part B (P1 #4 & #5): Matched-KKT Accuracy Sweep & Timing Decomposition (CVXPY canonicalization vs.
    pure solver time; mean +/- SD over 3 runs) at N = 8,000, H = 16 (296,001 lifted SOCP variables)
    comparing Clarabel, SCS, and PPERM-SSNAL across tighter KKT targets.
    Saves `results/ssnal_matched_kkt_8000.csv`.
"""

from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import time

import cvxpy as cp
import numpy as np
import pandas as pd

from src.models.pperm_dro import (
    CostGovernanceParams,
    load_regional_ecosystem,
    simulate_ecosystem_trajectories,
    run_policy_suite_on_trajectory,
)
from src.models.pperm_ssnal import (
    exact_nonneg_dro_obj,
    solve_pperm_ssnal,
    evaluate_unified_original_kkt,
)
from src.experiments.run_all_experiments import compute_statistical_tests, REGIONS

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)

POLICIES_EXACT = [
    "No_Share_Siloed",
    "Full_Vis_Utilitarian_LP",
    "Full_Vis_Equity_LP",
    "Naive_DP_Equity_LP",
    "Naive_DP_DRO",
    "EB_DP_NoDeconv_DRO",
    "Deconvolved_Utilitarian_DRO",
    "PPERM_DRO_Scarf",
    "PPERM_DRO",
    "Oracle_Equity_DRO",
]


def _run_exact_cluster(args: tuple[str, int]) -> pd.DataFrame:
    reg_id, seed = args
    params = CostGovernanceParams()
    eco = load_regional_ecosystem(reg_id)
    traj = simulate_ecosystem_trajectories(eco, params, n_eval_periods=16, shock_severity=1.0, seed=seed)
    df = run_policy_suite_on_trajectory(
        eco, params, traj,
        epsilon_dp=0.5,
        policies=POLICIES_EXACT,
        seed=seed + 77,
        nonneg_support=True,
    )
    df["seed"] = seed
    return df


def run_part_a_exact_exp1() -> None:
    print("\n=== Part A: Exact Nonnegative-Support (D >= 0) 40-Cluster Benchmark (640 Ecosystem-Weeks) ===", flush=True)
    t0 = time.perf_counter()
    seeds = list(range(2020, 2030))
    tasks = [(reg, sd) for reg in REGIONS for sd in seeds]
    dfs = []
    with ProcessPoolExecutor(max_workers=min(2, os.cpu_count() or 2)) as ex:
        futs = [ex.submit(_run_exact_cluster, t) for t in tasks]
        for i, fut in enumerate(as_completed(futs), 1):
            dfs.append(fut.result())
            if i % 10 == 0 or i == len(tasks):
                print(f"  Completed {i}/{len(tasks)} clusters ({time.perf_counter() - t0:.1f}s)", flush=True)

    df_all = pd.concat(dfs, ignore_index=True)
    df_all.to_csv(RESULTS_DIR / "exp1_nonneg_exact_640.csv", index=False)

    df_stats = compute_statistical_tests(df_all)
    df_stats.to_csv(RESULTS_DIR / "exp1_nonneg_stats.csv", index=False)

    print("\n--- Table 5 (Exact D >= 0 SOCP, K=40 clusters, 640 ecosystem-weeks) ---", flush=True)
    cols = [
        "total_social_cost", "agg_fill_rate", "perishable_waste_rate",
        "cvar90_weighted_deprivation", "road_desert_fill_rate",
        "small_tract_fill_rate", "atkinson_inequality",
    ]
    summary = df_all.groupby("policy")[cols].mean().reindex(POLICIES_EXACT)
    for pol, row in summary.iterrows():
        print(
            f"  {pol:28s} | Cost={row['total_social_cost']:9,.0f} | Fill={100*row['agg_fill_rate']:5.2f}% | "
            f"Waste={100*row['perishable_waste_rate']:5.2f}% | CVaR={row['cvar90_weighted_deprivation']:.3f} | "
            f"Desert={100*row['road_desert_fill_rate']:5.2f}% | Q1={100*row['small_tract_fill_rate']:5.2f}% | "
            f"Atk={row['atkinson_inequality']:.4f}",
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

    print("\n--- Table 6 (Regional Disaggregation, Exact D >= 0 SOCP) ---", flush=True)
    key_pols = ["No_Share_Siloed", "Naive_DP_DRO", "PPERM_DRO", "Oracle_Equity_DRO"]
    reg_sum = df_all[df_all["policy"].isin(key_pols)].groupby(["region_id", "policy"])[cols].mean()
    for reg in REGIONS:
        print(f"  [{reg}]", flush=True)
        for pol in key_pols:
            r = reg_sum.loc[(reg, pol)]
            print(
                f"    {pol:20s} | Cost={r['total_social_cost']:9,.0f} | Fill={100*r['agg_fill_rate']:5.2f}% | "
                f"Waste={100*r['perishable_waste_rate']:5.2f}% | CVaR={r['cvar90_weighted_deprivation']:.3f} | "
                f"Desert={100*r['road_desert_fill_rate']:5.2f}%",
                flush=True,
            )


def _solve_cvxpy_decomposed(dist_hi, vuln_w, params, mu_hat, sig_sq, cap, solver="CLARABEL", tol=1e-7):
    """Returns (X, nu, gn, psi, zeta, total_sec, pure_solve_sec, canon_sec)."""
    t0 = time.perf_counter()
    H, N = dist_hi.shape
    mu_safe = np.maximum(mu_hat, 1.0)
    var_amb = np.maximum(sig_sq, 1e-4)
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

    c_cap_P = cp.sum(x_P, axis=1) <= np.maximum(cap[:, 0], 0.0)
    c_cap_S = cp.sum(x_S, axis=1) <= np.maximum(cap[:, 1], 0.0)
    avail = float(cap[:, 0].sum() / max(cap.sum(), 1.0))
    eff_floor = min(params.min_perishable_share, 0.82 * avail)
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
        c_cap_P, c_cap_S,
        z_P >= q_P, z_P >= q_thr[:, 0],
        z_S >= q_S, z_S >= q_thr[:, 1],
        cp.SOC(u_P, cp.vstack([z_P - mu_safe[:, 0], std_amb[:, 0]]), axis=0),
        cp.SOC(u_S, cp.vstack([z_S - mu_safe[:, 1], std_amb[:, 1]]), axis=0),
        c_nutr, c_cvar,
    ]
    tr_cost = (
        params.c_transport_perishable * cp.sum(cp.multiply(dist_hi, x_P))
        + params.c_transport_staple * cp.sum(cp.multiply(dist_hi, x_S))
    )
    mm_cost = (
        cp.sum(params.h_spoilage_perishable * (q_P - mu_safe[:, 0]) + (params.p_shortage_perishable + params.h_spoilage_perishable) * s_P)
        + cp.sum(params.h_holding_staple * (q_S - mu_safe[:, 1]) + (params.p_shortage_staple + params.h_holding_staple) * s_S)
    )
    prob = cp.Problem(cp.Minimize(tr_cost + mm_cost + params.lambda_equity * cvar_term), constraints)
    if solver == "CLARABEL":
        prob.solve(solver=cp.CLARABEL, tol_gap_abs=tol, tol_gap_rel=tol)
    else:
        prob.solve(solver=cp.SCS, eps=tol, max_iters=5000)

    total_sec = time.perf_counter() - t0
    pure_sec = float(prob.solver_stats.solve_time) if prob.solver_stats and prob.solver_stats.solve_time is not None else total_sec
    canon_sec = max(total_sec - pure_sec, 0.0)
    x_sol = np.stack([np.maximum(x_P.value, 0.0), np.maximum(x_S.value, 0.0)], axis=2)
    nu_sol = np.column_stack([np.maximum(c_cap_P.dual_value, 0.0), np.maximum(c_cap_S.dual_value, 0.0)])
    gn_sol = np.maximum(np.asarray(c_nutr.dual_value, dtype=np.float64), 0.0)
    psi_sol = np.maximum(np.asarray(c_cvar.dual_value, dtype=np.float64), 0.0)
    z_sol = float(zeta.value)
    return x_sol, nu_sol, gn_sol, psi_sol, z_sol, total_sec, pure_sec, canon_sec


def run_part_b_matched_kkt_8000() -> None:
    print("\n=== Part B: Timing Decomposition & Matched-KKT Accuracy Sweep at N = 8,000, H = 16 ===", flush=True)
    params = CostGovernanceParams()
    N, H = 8000, 16
    rng = np.random.default_rng(2026 + N)
    dist_hi = rng.uniform(3.0, 55.0, size=(H, N))
    vuln_w = rng.uniform(0.8, 2.2, size=N)
    mu_hat = np.column_stack([rng.uniform(12.0, 85.0, size=N), rng.uniform(18.0, 110.0, size=N)])
    sig_sq = (0.28 * mu_hat) ** 2
    cap = np.column_stack([
        np.full(H, 0.78 * mu_hat[:, 0].sum() / H),
        np.full(H, 0.80 * mu_hat[:, 1].sum() / H),
    ])

    rows = []
    # Clarabel (3 reps)
    cl_tot, cl_pure, cl_can = [], [], []
    for _ in range(3):
        x7, nu7, gn7, psi7, z7, tt, tp, tc = _solve_cvxpy_decomposed(dist_hi, vuln_w, params, mu_hat, sig_sq, cap, "CLARABEL", 1e-7)
        cl_tot.append(tt); cl_pure.append(tp); cl_can.append(tc)
    o_ref = exact_nonneg_dro_obj(x7, dist_hi, vuln_w, mu_hat, sig_sq, params)
    k7 = evaluate_unified_original_kkt(x7, nu7, gn7, psi7, z7, dist_hi, vuln_w, mu_hat, sig_sq, cap, params)
    rows.append({
        "solver": "Clarabel (1e-7)", "total_mean_s": np.mean(cl_tot), "total_sd_s": np.std(cl_tot, ddof=1),
        "pure_solve_s": np.mean(cl_pure), "canon_s": np.mean(cl_can),
        "gap_pct": 0.0, "full_kkt": k7["full_kkt"], "eta_P": k7["eta_P"], "eta_S": k7["eta_S"], "eta_C": k7["eta_C"], "eta_CVaR": k7["eta_CVaR"],
    })
    print(f"  Clarabel(1e-7): total={np.mean(cl_tot):.2f}+/-{np.std(cl_tot,ddof=1):.2f}s (pure={np.mean(cl_pure):.2f}s, canon={np.mean(cl_can):.2f}s) | KKT={k7['full_kkt']:.2e}", flush=True)

    # SCS (3 reps)
    sc_tot, sc_pure, sc_can = [], [], []
    for _ in range(3):
        xs, nus, gns, psis, zs, tt, tp, tc = _solve_cvxpy_decomposed(dist_hi, vuln_w, params, mu_hat, sig_sq, cap, "SCS", 1e-4)
        sc_tot.append(tt); sc_pure.append(tp); sc_can.append(tc)
    os_ = exact_nonneg_dro_obj(xs, dist_hi, vuln_w, mu_hat, sig_sq, params)
    ks = evaluate_unified_original_kkt(xs, nus, gns, psis, zs, dist_hi, vuln_w, mu_hat, sig_sq, cap, params)
    rows.append({
        "solver": "SCS (1e-4)", "total_mean_s": np.mean(sc_tot), "total_sd_s": np.std(sc_tot, ddof=1),
        "pure_solve_s": np.mean(sc_pure), "canon_s": np.mean(sc_can),
        "gap_pct": 100.0 * (os_ - o_ref) / abs(o_ref), "full_kkt": ks["full_kkt"], "eta_P": ks["eta_P"], "eta_S": ks["eta_S"], "eta_C": ks["eta_C"], "eta_CVaR": ks["eta_CVaR"],
    })
    print(f"  SCS(1e-4)     : total={np.mean(sc_tot):.2f}+/-{np.std(sc_tot,ddof=1):.2f}s (pure={np.mean(sc_pure):.2f}s, canon={np.mean(sc_can):.2f}s) | gap={100*(os_-o_ref)/abs(o_ref):+.3f}% | KKT={ks['full_kkt']:.2e}", flush=True)

    # PPERM-SSNAL across tighter KKT settings (3 reps each)
    for label, mo, tl in [
        ("PPERM-SSNAL (Standard, tol=5e-4)", 25, 5e-4),
        ("PPERM-SSNAL (Tight, tol=1e-4)", 45, 1e-4),
        ("PPERM-SSNAL (Ultra-Tight, tol=2e-5)", 70, 2e-5),
    ]:
        ts = []
        for _ in range(3):
            res = solve_pperm_ssnal(dist_hi, vuln_w, params, mu_hat, sig_sq, cap, max_outer=mo, tol=tl)
            ts.append(res["runtime_sec"])
        st = res["state"]
        oss = exact_nonneg_dro_obj(res["x"], dist_hi, vuln_w, mu_hat, sig_sq, params)
        kss = evaluate_unified_original_kkt(
            res["x"], st["nu"], st["gamma_nutr"], st["psi"], st["zeta"],
            dist_hi, vuln_w, mu_hat, sig_sq, cap, params,
        )
        rows.append({
            "solver": label, "total_mean_s": np.mean(ts), "total_sd_s": np.std(ts, ddof=1),
            "pure_solve_s": np.mean(ts), "canon_s": 0.0,
            "gap_pct": 100.0 * (oss - o_ref) / abs(o_ref), "full_kkt": kss["full_kkt"],
            "eta_P": kss["eta_P"], "eta_S": kss["eta_S"], "eta_C": kss["eta_C"], "eta_CVaR": kss["eta_CVaR"],
        })
        print(
            f"  {label:36s}: total={np.mean(ts):.2f}+/-{np.std(ts,ddof=1):.2f}s (iters={res['iters']}) | "
            f"gap={100*(oss-o_ref)/abs(o_ref):+.4f}% | KKT={kss['full_kkt']:.2e} (P={kss['eta_P']:.1e}, S={kss['eta_S']:.1e})",
            flush=True,
        )

    pd.DataFrame(rows).to_csv(RESULTS_DIR / "ssnal_matched_kkt_8000.csv", index=False)
    print("[OK] Saved ssnal_matched_kkt_8000.csv", flush=True)


if __name__ == "__main__":
    run_part_a_exact_exp1()
    run_part_b_matched_kkt_8000()
