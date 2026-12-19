#!/usr/bin/env python3
"""
3-Way Solver & Nonnegative-Support Moment-DRO Benchmark:
  1. `results/ssnal_3way_benchmark.csv`:
     Head-to-head comparison of:
       - `Clarabel` (Exact Nonnegative-Support D >= 0 SOCP, interior-point)
       - `PPERM-ADMM` (First-order Gauss-Seidel + Huber-CVaR operator splitting)
       - `PPERM-SSNAL` (NEW Second-Order Dual-Hub HxH SSN + O(N) Arrowhead-CVaR SSN ALM)
     across N in {250, 500, 1000, 2000, 4000, 8000} tracts (Cold-Start & Rolling Warm-Start).
  2. `results/ssnal_convergence_trace.csv`:
     Exact wall-clock time vs. optimality gap (%) trajectories for `PPERM-SSNAL` vs. `PPERM-ADMM`
     vs. `Clarabel` at N = 4,000 and N = 8,000 tracts.
  3. `results/ssnal_nonneg_vs_scarf.csv`:
     Empirical comparison on all 4 real US regional ecosystems (730 tracts) comparing
     Scarf R-relaxation vs. Exact Nonnegative-Support Moment-DRO (D >= 0, Theorem 1) at eps = 0.5.
"""

from __future__ import annotations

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
)
from src.models.pperm_ssnal import (
    exact_nonneg_dro_obj,
    solve_nonneg_socp_clarabel,
    solve_pperm_ssnal,
)

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)


def run_3way_scalability() -> None:
    print("\n=== 3-Way Solver Benchmark: Clarabel vs. PPERM-ADMM vs. PPERM-SSNAL (N=250..8,000) ===", flush=True)
    params = CostGovernanceParams()
    scales = [(250, 3), (500, 4), (1000, 8), (2000, 10), (4000, 12), (8000, 16)]
    rows = []
    traces = []

    for N, H in scales:
        n_seeds = 3 if N <= 4000 else 2
        m = {k: [] for k in [
            "cl_t", "admm_cold_t", "admm_cold_gap", "admm_warm_t", "admm_warm_gap",
            "ssnal_cold_t", "ssnal_cold_it", "ssnal_cold_gap",
            "ssnal_warm_t", "ssnal_warm_it", "ssnal_warm_gap",
        ]}

        for s_idx in range(n_seeds):
            rng = np.random.default_rng(2026 + 31 * s_idx + N)
            dist_hi = rng.uniform(3.0, 55.0, size=(H, N))
            vuln_w = rng.uniform(0.8, 2.2, size=N)
            mu_hat = np.column_stack([rng.uniform(12.0, 85.0, size=N), rng.uniform(18.0, 110.0, size=N)])
            sig_sq = (0.28 * mu_hat) ** 2
            cap = np.column_stack([
                np.full(H, 0.78 * mu_hat[:, 0].sum() / H),
                np.full(H, 0.80 * mu_hat[:, 1].sum() / H),
            ])

            # Week t (Cold-Start)
            x_cl, t_cl = solve_nonneg_socp_clarabel(dist_hi, vuln_w, params, mu_hat, sig_sq, cap)
            o_cl = exact_nonneg_dro_obj(x_cl, dist_hi, vuln_w, mu_hat, sig_sq, params)

            rec = (s_idx == 0 and N in (4000, 8000))
            res_ad_c = solve_pperm_admm(dist_hi, vuln_w, params, mu_hat, sig_sq, cap, tol=1e-3, max_iter=300)
            o_ad_c = exact_nonneg_dro_obj(res_ad_c["x"], dist_hi, vuln_w, mu_hat, sig_sq, params)

            res_ss_c = solve_pperm_ssnal(
                dist_hi, vuln_w, params, mu_hat, sig_sq, cap,
                max_outer=25, sigma_init=2.0, sigma_max=200.0, tol=5e-4, record_trace=rec,
            )
            o_ss_c = exact_nonneg_dro_obj(res_ss_c["x"], dist_hi, vuln_w, mu_hat, sig_sq, params)

            # Week t+1 (Rolling Warm-Start, 5% perturbation)
            mu_hat2 = mu_hat * rng.uniform(0.95, 1.05, size=mu_hat.shape)
            cap2 = cap * rng.uniform(0.96, 1.04, size=cap.shape)
            x_cl2, t_cl2 = solve_nonneg_socp_clarabel(dist_hi, vuln_w, params, mu_hat2, sig_sq, cap2)
            o_cl2 = exact_nonneg_dro_obj(x_cl2, dist_hi, vuln_w, mu_hat2, sig_sq, params)

            res_ad_w = solve_pperm_admm(dist_hi, vuln_w, params, mu_hat2, sig_sq, cap2, tol=1e-3, max_iter=300, warm_start=res_ad_c["state"])
            o_ad_w = exact_nonneg_dro_obj(res_ad_w["x"], dist_hi, vuln_w, mu_hat2, sig_sq, params)

            res_ss_w = solve_pperm_ssnal(
                dist_hi, vuln_w, params, mu_hat2, sig_sq, cap2,
                max_outer=25, sigma_init=2.0, sigma_max=200.0, tol=5e-4, warm_start=res_ss_c["state"], record_trace=rec,
            )
            o_ss_w = exact_nonneg_dro_obj(res_ss_w["x"], dist_hi, vuln_w, mu_hat2, sig_sq, params)

            m["cl_t"].append(0.5 * (t_cl + t_cl2))
            m["admm_cold_t"].append(float(res_ad_c["runtime_sec"]))
            m["admm_cold_gap"].append(100.0 * (o_ad_c - o_cl) / abs(o_cl))
            m["admm_warm_t"].append(float(res_ad_w["runtime_sec"]))
            m["admm_warm_gap"].append(100.0 * (o_ad_w - o_cl2) / abs(o_cl2))
            m["ssnal_cold_t"].append(float(res_ss_c["runtime_sec"]))
            m["ssnal_cold_it"].append(int(res_ss_c["iters"]))
            m["ssnal_cold_gap"].append(100.0 * (o_ss_c - o_cl) / abs(o_cl))
            m["ssnal_warm_t"].append(float(res_ss_w["runtime_sec"]))
            m["ssnal_warm_it"].append(int(res_ss_w["iters"]))
            m["ssnal_warm_gap"].append(100.0 * (o_ss_w - o_cl2) / abs(o_cl2))

            if rec:
                for pt in res_ss_c["trace"]:
                    traces.append({
                        "N": N, "H": H, "solver": "PPERM-SSNAL (Cold)",
                        "iter": pt["iter"], "time_sec": pt["time_sec"],
                        "gap_pct": 100.0 * (pt["obj"] - o_cl) / abs(o_cl),
                        "prim_rel": pt["prim_rel"], "clarabel_sec": t_cl,
                    })
                for pt in res_ss_w["trace"]:
                    traces.append({
                        "N": N, "H": H, "solver": "PPERM-SSNAL (Warm)",
                        "iter": pt["iter"], "time_sec": pt["time_sec"],
                        "gap_pct": 100.0 * (pt["obj"] - o_cl2) / abs(o_cl2),
                        "prim_rel": pt["prim_rel"], "clarabel_sec": t_cl2,
                    })

        cl_m = float(np.mean(m["cl_t"]))
        row = {
            "N_tracts": N,
            "H_hubs": H,
            "socp_vars": 2 * H * N + 5 * N + 1,
            "clarabel_sec": cl_m,
            "admm_cold_sec": float(np.mean(m["admm_cold_t"])),
            "admm_cold_speedup": cl_m / max(float(np.mean(m["admm_cold_t"])), 1e-6),
            "admm_cold_gap_pct": float(np.mean(m["admm_cold_gap"])),
            "admm_warm_sec": float(np.mean(m["admm_warm_t"])),
            "admm_warm_speedup": cl_m / max(float(np.mean(m["admm_warm_t"])), 1e-6),
            "admm_warm_gap_pct": float(np.mean(m["admm_warm_gap"])),
            "ssnal_cold_sec": float(np.mean(m["ssnal_cold_t"])),
            "ssnal_cold_iters": float(np.mean(m["ssnal_cold_it"])),
            "ssnal_cold_speedup": cl_m / max(float(np.mean(m["ssnal_cold_t"])), 1e-6),
            "ssnal_cold_gap_pct": float(np.mean(m["ssnal_cold_gap"])),
            "ssnal_warm_sec": float(np.mean(m["ssnal_warm_t"])),
            "ssnal_warm_iters": float(np.mean(m["ssnal_warm_it"])),
            "ssnal_warm_speedup": cl_m / max(float(np.mean(m["ssnal_warm_t"])), 1e-6),
            "ssnal_warm_gap_pct": float(np.mean(m["ssnal_warm_gap"])),
        }
        rows.append(row)
        print(
            f"  N={N:4d} H={H:2d} | Clarabel={cl_m:6.3f}s | "
            f"ADMM-W={row['admm_warm_sec']:5.3f}s ({row['admm_warm_speedup']:6.1f}x, gap={row['admm_warm_gap_pct']:+.2f}%) | "
            f"SSNAL-C={row['ssnal_cold_sec']:5.3f}s ({row['ssnal_cold_speedup']:5.2f}x, gap={row['ssnal_cold_gap_pct']:+.3f}%) | "
            f"SSNAL-W={row['ssnal_warm_sec']:5.3f}s ({row['ssnal_warm_speedup']:5.2f}x, gap={row['ssnal_warm_gap_pct']:+.3f}%)",
            flush=True,
        )

    pd.DataFrame(rows).to_csv(RESULTS_DIR / "ssnal_3way_benchmark.csv", index=False)
    pd.DataFrame(traces).to_csv(RESULTS_DIR / "ssnal_convergence_trace.csv", index=False)
    print("[OK] Saved ssnal_3way_benchmark.csv and ssnal_convergence_trace.csv", flush=True)


def run_nonneg_vs_scarf_empirical() -> None:
    print("\n=== Empirical Check: Scarf R-Relaxation vs. Exact Nonnegative-Support (D>=0) Across 4 US Regions ===", flush=True)
    params = CostGovernanceParams()
    regions = ["Baltimore_Urban_MD", "Appalachia_Coalfield_KY", "Mississippi_Delta_MS", "SE_Texas_Gulf_TX"]
    M = params.history_window
    T_eval = 16
    eps = 0.5
    rows = []

    for rid in regions:
        eco = load_regional_ecosystem(rid)
        traj = simulate_ecosystem_trajectories(eco, params, n_eval_periods=T_eval, shock_severity=1.0, seed=2026)
        D_sig, D_real, A_don, A_tot = traj["D_signal"], traj["D_realized"], traj["A_donor_true"], traj["A_total_true"]
        delta_vec = float(np.hypot(params.sensitivity_demand_P, params.sensitivity_demand_S))
        sig_rdp_d = sigma_rdp_gaussian(delta_vec, eps, params.delta_dp, params.n_subweekly_queries)
        var_dp_d = sig_rdp_d ** 2
        sig_rdp_s = sigma_rdp_gaussian(params.sensitivity_donor_store, eps, params.delta_dp, params.n_subweekly_queries)
        var_dp_s = sig_rdp_s ** 2

        rng = np.random.default_rng(4242 + len(rid))
        Y_rdp = D_sig + rng.normal(0.0, np.sqrt(var_dp_d), size=D_sig.shape)
        G_rdp = A_don + rng.normal(0.0, np.sqrt(var_dp_s * eco.hub_donor_counts[None, :, None]), size=A_don.shape)

        for t in range(M, M + T_eval):
            hist_Y = Y_rdp[t - M : t]
            hist_G = G_rdp[t - M : t]

            s_var_G = np.var(hist_G, axis=0, ddof=1)
            dp_var_G = var_dp_s * eco.hub_donor_counts[:, None]
            v_dec_G = np.maximum((0.10 * eco.hub_donor_mean) ** 2, s_var_G - dp_var_G)
            gam_G = v_dec_G / (v_dec_G + dp_var_G + 1e-9)
            G_eb = gam_G * G_rdp[t] + (1.0 - gam_G) * eco.hub_donor_mean
            tau_G = (v_dec_G * dp_var_G) / (v_dec_G + dp_var_G + 1e-9)
            cant = np.sqrt((1.0 - params.supply_reliability_alpha) / params.supply_reliability_alpha)
            cap = np.maximum(eco.hub_tefap + G_eb - 0.55 * cant * np.sqrt(tau_G + 0.25 * v_dec_G), 0.35 * eco.hub_tefap)

            s_var_Y = np.var(hist_Y, axis=0, ddof=1)
            v_dec_Y = np.maximum((0.12 * eco.mu_prior) ** 2, s_var_Y - var_dp_d)
            gam_Y = v_dec_Y / (v_dec_Y + var_dp_d + 1e-9)
            mu_eb = np.maximum(gam_Y * Y_rdp[t] + (1.0 - gam_Y) * eco.mu_prior, 1.0)
            tau_Y = (v_dec_Y * var_dp_d) / (v_dec_Y + var_dp_d + 1e-9)
            sig_amb = tau_Y + (0.35 + 1.0 / M) * v_dec_Y

            # 1. Scarf R-relaxation
            x_scarf, _ = solve_socp_dispatch(eco, params, mu_eb, sig_amb, cap, True, True, True)
            q_scarf = x_scarf.sum(axis=0)
            q_thr = (mu_eb ** 2 + sig_amb) / (2.0 * mu_eb)
            neg_atom_frac = float(np.mean(q_scarf < q_thr))
            m_scarf = evaluate_dispatch_realization(eco, params, x_scarf, D_real[t], A_tot[t])

            # 2. Exact Nonnegative-Support (D >= 0) solved via Clarabel SOCP & via PPERM-SSNAL
            x_nn, _ = solve_nonneg_socp_clarabel(eco.dist_hi, eco.vuln_w, params, mu_eb, sig_amb, cap)
            m_nn = evaluate_dispatch_realization(eco, params, x_nn, D_real[t], A_tot[t])

            rows.append({
                "region": rid, "period": t,
                "neg_atom_frac_scarf": neg_atom_frac,
                "cost_scarf": m_scarf["total_social_cost"],
                "cost_nonneg": m_nn["total_social_cost"],
                "waste_scarf": m_scarf["perishable_waste_rate"],
                "waste_nonneg": m_nn["perishable_waste_rate"],
                "cvar_scarf": m_scarf["cvar90_weighted_deprivation"],
                "cvar_nonneg": m_nn["cvar90_weighted_deprivation"],
                "q1_fill_scarf": m_scarf["small_tract_fill_rate"],
                "q1_fill_nonneg": m_nn["small_tract_fill_rate"],
            })

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "ssnal_nonneg_vs_scarf.csv", index=False)
    print(df.groupby("region")[["neg_atom_frac_scarf", "cost_scarf", "cost_nonneg", "waste_scarf", "waste_nonneg", "q1_fill_scarf", "q1_fill_nonneg"]].mean().to_string(), flush=True)
    print("[OK] Saved ssnal_nonneg_vs_scarf.csv", flush=True)


if __name__ == "__main__":
    run_3way_scalability()
    run_nonneg_vs_scarf_empirical()
