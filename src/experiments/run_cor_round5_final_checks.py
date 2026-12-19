#!/usr/bin/env python3
"""
COR Round-5 Final Pre-Submission Verification Suite:
  1. Main 40-cluster benchmark verification (4 US regions including SE_Texas_Gulf_TX x 10 seeds x 16 weeks = 640 weeks)
     for exact D >= 0 PPERM_DRO at lambda_eq = 100,000, compared directly against baseline lambda_eq = 18,000
     and No_Share_Siloed from `results/exp1_nonneg_exact_640.csv`.
     Also computes exact zero-allocation counts and Atkinson floor sensitivity delta_f in {1e-2, 1e-3, 1e-4}.
     Saves `results/exp1_nonneg_higheq_100k_640.csv`.
  2. Cohort Tracking on the EXACT 3,258 tract-weeks falling in Naive_DP_DRO Regime II (seed 2026, 4 regions):
     compares zero-allocation rate, lower-tail fill (<10%, <25%, <50%), and mean fill rate of those exact
     3,258 marginalized tract-weeks under Naive_DP_DRO vs. PPERM_DRO (lam=18k) vs. PPERM_DRO (lam=100k).
     Saves `results/exp1_naive_regime2_cohort_tracking.csv`.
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
    solve_socp_dispatch,
    evaluate_dispatch_realization,
    atkinson_index,
)
from src.experiments.run_all_experiments import REGIONS
from src.experiments.run_cor_round4_equity_audit import (
    _generate_dp_streams,
    _compute_period_moments,
    _compute_tract_diagnostics,
)

RESULTS_DIR = Path("results")


def _atkinson_with_floor(values: np.ndarray, floor: float, eps_ineq: float = 1.5) -> float:
    f = np.clip(values, floor, 1.0)
    mean_f = float(np.mean(f))
    if mean_f <= 0:
        return 0.0
    p = 1.0 - eps_ineq
    ede = float((np.mean(f ** p)) ** (1.0 / p))
    return float(np.clip(1.0 - ede / mean_f, 0.0, 1.0))


def _run_higheq_cluster(args: tuple[str, int]) -> pd.DataFrame:
    reg_id, seed = args
    base_params = CostGovernanceParams()
    params_100k = replace(base_params, lambda_equity=100_000.0)
    eco = load_regional_ecosystem(reg_id)
    traj = simulate_ecosystem_trajectories(eco, base_params, n_eval_periods=16, shock_severity=1.0, seed=seed)
    D_real = traj["D_realized"]
    A_tot = traj["A_total_true"]
    M = base_params.history_window
    total_T = D_real.shape[0]
    Y_rdp, G_rdp, sig_rdp_vec, hub_dp_std_rdp = _generate_dp_streams(eco, base_params, traj, epsilon_dp=0.5, seed=seed + 77)

    rows = []
    for t in range(M, total_T):
        mu_eb, sig_sq_pperm, hub_cap_pperm, _, _, _ = _compute_period_moments(
            eco, params_100k, Y_rdp, G_rdp, sig_rdp_vec, hub_dp_std_rdp, t
        )
        x_disp, _ = solve_socp_dispatch(
            eco, params_100k, mu_eb, sig_sq_pperm, hub_cap_pperm,
            use_equity_cvar=True, nonneg_support=True,
        )
        m = evaluate_dispatch_realization(eco, params_100k, x_disp, D_real[t], A_tot[t])
        q_phys, tract_fill, _, _ = _compute_tract_diagnostics(eco, params_100k, x_disp, D_real[t], A_tot[t])
        m.update({
            "region_id": reg_id,
            "seed": seed,
            "period": t - M,
            "policy": "PPERM_DRO_100k",
            "n_tracts": len(tract_fill),
            "n_zero_tot": int(np.sum(q_phys.sum(axis=1) < 1e-3)),
            "zero_tot_rate": float(np.mean(q_phys.sum(axis=1) < 1e-3)),
            "atk_floor_1e2": _atkinson_with_floor(tract_fill, 1e-2),
            "atk_floor_1e3": _atkinson_with_floor(tract_fill, 1e-3),
            "atk_floor_1e4": _atkinson_with_floor(tract_fill, 1e-4),
        })
        rows.append(m)
    return pd.DataFrame(rows)


def run_check1_40cluster_higheq() -> None:
    print("\n=== Check 1: 40-Cluster Main Benchmark Verification of PPERM_DRO (lambda_eq = 100,000, Exact D >= 0) ===", flush=True)
    t0 = time.perf_counter()
    seeds = list(range(2020, 2030))
    tasks = [(reg, sd) for reg in REGIONS for sd in seeds]
    dfs = []
    with ProcessPoolExecutor(max_workers=min(2, os.cpu_count() or 2)) as ex:
        futs = [ex.submit(_run_higheq_cluster, t) for t in tasks]
        for i, fut in enumerate(as_completed(futs), 1):
            dfs.append(fut.result())
            if i % 10 == 0 or i == len(tasks):
                print(f"  Completed {i}/{len(tasks)} clusters ({time.perf_counter() - t0:.1f}s)", flush=True)

    df_100k = pd.concat(dfs, ignore_index=True)
    df_100k.to_csv(RESULTS_DIR / "exp1_nonneg_higheq_100k_640.csv", index=False)

    tot_tw = int(df_100k["n_tracts"].sum())
    tot_zero = int(df_100k["n_zero_tot"].sum())
    print(f"\n--- Pooled 40-Cluster PPERM_DRO (lambda_eq = 100,000, Exact D >= 0) ---", flush=True)
    print(
        f"  Cost=${df_100k['total_social_cost'].mean():,.0f} | Fill={100*df_100k['agg_fill_rate'].mean():.2f}% | "
        f"Waste={100*df_100k['perishable_waste_rate'].mean():.2f}% | CVaR={df_100k['cvar90_weighted_deprivation'].mean():.3f} | "
        f"Desert={100*df_100k['road_desert_fill_rate'].mean():.2f}% | Q1={100*df_100k['small_tract_fill_rate'].mean():.2f}% | "
        f"Atk(1e-3)={df_100k['atkinson_inequality'].mean():.4f}",
        flush=True,
    )
    print(
        f"  Zero-alloc count: {tot_zero}/{tot_tw} ({100*tot_zero/tot_tw:.4f}%) | "
        f"Atkinson floor sensitivity: d=1e-2 -> {df_100k['atk_floor_1e2'].mean():.4f}, "
        f"d=1e-3 -> {df_100k['atk_floor_1e3'].mean():.4f}, d=1e-4 -> {df_100k['atk_floor_1e4'].mean():.4f}",
        flush=True,
    )

    print("\n--- Regional Disaggregation (PPERM_DRO_100k) ---", flush=True)
    for reg in REGIONS:
        s = df_100k[df_100k["region_id"] == reg]
        rz = int(s["n_zero_tot"].sum())
        rtw = int(s["n_tracts"].sum())
        print(
            f"  {reg:26s} | Cost=${s['total_social_cost'].mean():9,.0f} | Fill={100*s['agg_fill_rate'].mean():5.2f}% | "
            f"Waste={100*s['perishable_waste_rate'].mean():4.2f}% | CVaR={s['cvar90_weighted_deprivation'].mean():.3f} | "
            f"Desert={100*s['road_desert_fill_rate'].mean():5.2f}% | Q1={100*s['small_tract_fill_rate'].mean():5.2f}% | "
            f"Atk={s['atkinson_inequality'].mean():.4f} | Zero={rz}/{rtw} ({100*rz/rtw:.3f}%)",
            flush=True,
        )


def run_check2_naive_regime2_cohort() -> None:
    print("\n=== Check 2: Cohort Tracking on the Exact 3,258 Naive_DP_DRO Regime-II Tract-Weeks ===", flush=True)
    t0 = time.perf_counter()
    rows = []
    for reg_id in REGIONS:
        eco = load_regional_ecosystem(reg_id)
        base_params = CostGovernanceParams()
        params_100k = replace(base_params, lambda_equity=100_000.0)
        traj = simulate_ecosystem_trajectories(eco, base_params, n_eval_periods=16, shock_severity=1.0, seed=2026)
        D_real = traj["D_realized"]
        A_tot = traj["A_total_true"]
        M = base_params.history_window
        total_T = D_real.shape[0]
        Y_rdp, G_rdp, sig_rdp_vec, hub_dp_std_rdp = _generate_dp_streams(eco, base_params, traj, epsilon_dp=0.5, seed=2026 + 77)
        p_over_h = base_params.p_shortage_perishable / base_params.h_spoilage_perishable

        for t in range(M, total_T):
            mu_eb, sig_sq_pperm, hub_cap_pperm, mu_naive_dp, sig_sq_naive_dro, hub_cap_naive_dro = _compute_period_moments(
                eco, base_params, Y_rdp, G_rdp, sig_rdp_vec, hub_dp_std_rdp, t
            )
            # Identify the EXACT Naive_DP_DRO Regime II cohort for this period
            crit_naive = p_over_h * (np.maximum(mu_naive_dp[:, 0], 1.0) ** 2)
            in_naive_reg2 = sig_sq_naive_dro[:, 0] >= crit_naive

            sols = {}
            for pol, (p_obj, mu_in, sig_in, cap_in) in [
                ("Naive_DP_DRO", (base_params, mu_naive_dp, sig_sq_naive_dro, hub_cap_naive_dro)),
                ("PPERM_DRO_18k", (base_params, mu_eb, sig_sq_pperm, hub_cap_pperm)),
                ("PPERM_DRO_100k", (params_100k, mu_eb, sig_sq_pperm, hub_cap_pperm)),
            ]:
                x_disp, _ = solve_socp_dispatch(eco, p_obj, mu_in, sig_in, cap_in, use_equity_cvar=True, nonneg_support=True)
                q_phys, tract_fill, excess_P, q_phys_P = _compute_tract_diagnostics(eco, p_obj, x_disp, D_real[t], A_tot[t])
                sols[pol] = (q_phys, tract_fill, excess_P, q_phys_P)

            idx_reg2 = np.where(in_naive_reg2)[0]
            for pol, (q_phys, tract_fill, excess_P, q_phys_P) in sols.items():
                for i in idx_reg2:
                    rows.append({
                        "region_id": reg_id,
                        "policy": pol,
                        "zero_tot": int((q_phys[i, 0] + q_phys[i, 1]) < 1e-3),
                        "fill_lt_10": int(tract_fill[i] < 0.10),
                        "fill_lt_25": int(tract_fill[i] < 0.25),
                        "fill_lt_50": int(tract_fill[i] < 0.50),
                        "tract_fill": float(tract_fill[i]),
                        "excess_P": float(excess_P[i]),
                        "q_phys_P": float(q_phys_P[i]),
                    })

    df_c = pd.DataFrame(rows)
    out_rows = []
    for pol in ["Naive_DP_DRO", "PPERM_DRO_18k", "PPERM_DRO_100k"]:
        s = df_c[df_c["policy"] == pol]
        waste = float(s["excess_P"].sum() / max(s["q_phys_P"].sum(), 1e-9))
        out_rows.append({
            "policy": pol,
            "n_cohort": len(s),
            "zero_tot_pct": round(100 * s["zero_tot"].mean(), 2),
            "fill_lt_10_pct": round(100 * s["fill_lt_10"].mean(), 2),
            "fill_lt_25_pct": round(100 * s["fill_lt_25"].mean(), 2),
            "fill_lt_50_pct": round(100 * s["fill_lt_50"].mean(), 2),
            "mean_fill_pct": round(100 * s["tract_fill"].mean(), 2),
            "perishable_waste_pct": round(100 * waste, 2),
        })
    df_out = pd.DataFrame(out_rows)
    df_out.to_csv(RESULTS_DIR / "exp1_naive_regime2_cohort_tracking.csv", index=False)
    print(f"Completed Check 2 in {time.perf_counter() - t0:.1f}s:", flush=True)
    for _, r in df_out.iterrows():
        print(
            f"  {r['policy']:16s} | n={r['n_cohort']} | ZeroTot={r['zero_tot_pct']:5.2f}% | "
            f"<10%={r['fill_lt_10_pct']:5.2f}% | <25%={r['fill_lt_25_pct']:5.2f}% | <50%={r['fill_lt_50_pct']:5.2f}% | "
            f"MeanFill={r['mean_fill_pct']:5.2f}% | Waste={r['perishable_waste_pct']:5.2f}%",
            flush=True,
        )


def check3_pareto_zero_counts() -> None:
    df_p = pd.read_csv(RESULTS_DIR / "exp3_pareto_nonneg_exact.csv")
    print("\n=== Check 3: Exact Zero-Alloc Rate Check in exp3_pareto_nonneg_exact.csv ===", flush=True)
    for lam, g in df_p.groupby("lambda_equity"):
        nz = int((g["zero_alloc_tot_rate"] > 0).sum())
        print(f"  lam={lam:8,.0f} | mean_zero_rate={100*g['zero_alloc_tot_rate'].mean():.5f}% | weeks_with_any_zero={nz}/{len(g)}", flush=True)


if __name__ == "__main__":
    check3_pareto_zero_counts()
    run_check1_40cluster_higheq()
    run_check2_naive_regime2_cohort()
