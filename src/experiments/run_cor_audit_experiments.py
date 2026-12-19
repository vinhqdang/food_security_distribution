#!/usr/bin/env python3
"""
Three Referee-Requested Computational Validation Suites for COR Revision:
  1. `results/ssnal_v2_kkt_benchmark.csv`:
     Apples-to-apples comparison of Clarabel (tol=1e-7 & tol=1e-4) vs. PPERM-ADMM vs.
     Constrained PPERM-SSNAL v2 (Cold & Warm) across N in {500, 1000, 2000, 4000, 8000}
     with certified KKT residuals (consensus, hub cap, cone, complementarity, gap %).
  2. `results/ssnal_algorithmic_ablation.csv`:
     4-Way Algorithmic Ablation at N in {1000, 2000, 4000} isolating the exact speed and
     accuracy contribution of Proposition 6 (H x H Dual-Hub SSN) and Theorem 2 (O(N)
     Constrained Arrowhead-CVaR SSN).
  3. `results/finite_sample_coverage.csv`:
     Finite-sample (M=16) empirical calibration & coverage study across all 4 US regions
     for eps in {0.25, 0.50, 1.00}: variance-floor activation rate, empirical hub-supply
     feasibility vs. 75% Cantelli target, and predictive moment coverage of realized demand.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

from src.models.pperm_dro import (
    CostGovernanceParams,
    load_regional_ecosystem,
    simulate_ecosystem_trajectories,
    sigma_rdp_gaussian,
    solve_pperm_admm,
)
from src.models.pperm_ssnal import (
    exact_nonneg_dro_obj,
    solve_nonneg_socp_cvxpy,
    solve_pperm_ssnal,
    evaluate_unified_original_kkt,
)

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)


def run_exp_a_kkt_benchmark() -> None:
    print("\n=== Exp A: Unified KKT & Runtime Benchmark (Clarabel, SCS, PPERM-SSNAL; N=500..8,000) ===", flush=True)
    params = CostGovernanceParams()
    scales = [(500, 4), (1000, 8), (2000, 10), (4000, 12), (8000, 16)]
    rows = []

    for N, H in scales:
        rng = np.random.default_rng(2026 + N)
        dist_hi = rng.uniform(3.0, 55.0, size=(H, N))
        vuln_w = rng.uniform(0.8, 2.2, size=N)
        mu_hat = np.column_stack([rng.uniform(12.0, 85.0, size=N), rng.uniform(18.0, 110.0, size=N)])
        sig_sq = (0.28 * mu_hat) ** 2
        cap = np.column_stack([
            np.full(H, 0.78 * mu_hat[:, 0].sum() / H),
            np.full(H, 0.80 * mu_hat[:, 1].sum() / H),
        ])

        x_cl7, nu_cl7, gn_cl7, psi_cl7, z_cl7, t_cl7 = solve_nonneg_socp_cvxpy(
            dist_hi, vuln_w, params, mu_hat, sig_sq, cap, solver="CLARABEL", tol=1e-7
        )
        o_cl = exact_nonneg_dro_obj(x_cl7, dist_hi, vuln_w, mu_hat, sig_sq, params)
        kkt_cl7 = evaluate_unified_original_kkt(
            x_cl7, nu_cl7, gn_cl7, psi_cl7, z_cl7, dist_hi, vuln_w, mu_hat, sig_sq, cap, params
        )

        x_cl4, nu_cl4, gn_cl4, psi_cl4, z_cl4, t_cl4 = solve_nonneg_socp_cvxpy(
            dist_hi, vuln_w, params, mu_hat, sig_sq, cap, solver="CLARABEL", tol=1e-4
        )
        o_cl4 = exact_nonneg_dro_obj(x_cl4, dist_hi, vuln_w, mu_hat, sig_sq, params)
        kkt_cl4 = evaluate_unified_original_kkt(
            x_cl4, nu_cl4, gn_cl4, psi_cl4, z_cl4, dist_hi, vuln_w, mu_hat, sig_sq, cap, params
        )

        x_scs, nu_scs, gn_scs, psi_scs, z_scs, t_scs = solve_nonneg_socp_cvxpy(
            dist_hi, vuln_w, params, mu_hat, sig_sq, cap, solver="SCS", tol=1e-4
        )
        o_scs = exact_nonneg_dro_obj(x_scs, dist_hi, vuln_w, mu_hat, sig_sq, params)
        kkt_scs = evaluate_unified_original_kkt(
            x_scs, nu_scs, gn_scs, psi_scs, z_scs, dist_hi, vuln_w, mu_hat, sig_sq, cap, params
        )

        res_c = solve_pperm_ssnal(dist_hi, vuln_w, params, mu_hat, sig_sq, cap, max_outer=25, tol=5e-4)
        o_c = exact_nonneg_dro_obj(res_c["x"], dist_hi, vuln_w, mu_hat, sig_sq, params)
        stc = res_c["state"]
        kkt_c = evaluate_unified_original_kkt(
            res_c["x"], stc["nu"], stc["gamma_nutr"], stc["psi"], stc["zeta"],
            dist_hi, vuln_w, mu_hat, sig_sq, cap, params,
        )

        # Rolling week t+1
        mu_hat2 = mu_hat * rng.uniform(0.95, 1.05, size=mu_hat.shape)
        cap2 = cap * rng.uniform(0.96, 1.04, size=cap.shape)
        x_cl2, _, _, _, _, t_cl2 = solve_nonneg_socp_cvxpy(
            dist_hi, vuln_w, params, mu_hat2, sig_sq, cap2, solver="CLARABEL", tol=1e-7
        )
        o_cl2 = exact_nonneg_dro_obj(x_cl2, dist_hi, vuln_w, mu_hat2, sig_sq, params)
        _, _, _, _, _, t_cl2_4 = solve_nonneg_socp_cvxpy(
            dist_hi, vuln_w, params, mu_hat2, sig_sq, cap2, solver="CLARABEL", tol=1e-4
        )

        res_w = solve_pperm_ssnal(
            dist_hi, vuln_w, params, mu_hat2, sig_sq, cap2, max_outer=25, tol=5e-4, warm_start=res_c["state"]
        )
        o_w = exact_nonneg_dro_obj(res_w["x"], dist_hi, vuln_w, mu_hat2, sig_sq, params)
        stw = res_w["state"]
        kkt_w = evaluate_unified_original_kkt(
            res_w["x"], stw["nu"], stw["gamma_nutr"], stw["psi"], stw["zeta"],
            dist_hi, vuln_w, mu_hat2, sig_sq, cap2, params,
        )

        row = {
            "N_tracts": N, "H_hubs": H, "lifted_vars": 2 * H * N + 5 * N + 1,
            "clarabel_1e7_sec": 0.5 * (t_cl7 + t_cl2),
            "clarabel_1e7_full_kkt": kkt_cl7["full_kkt"],
            "clarabel_1e7_eta_P": kkt_cl7["eta_P"],
            "clarabel_1e4_sec": 0.5 * (t_cl4 + t_cl2_4),
            "clarabel_1e4_gap_pct": 100.0 * (o_cl4 - o_cl) / abs(o_cl),
            "clarabel_1e4_full_kkt": kkt_cl4["full_kkt"],
            "scs_1e4_sec": t_scs,
            "scs_1e4_gap_pct": 100.0 * (o_scs - o_cl) / abs(o_cl),
            "scs_1e4_full_kkt": kkt_scs["full_kkt"],
            "scs_1e4_eta_P": kkt_scs["eta_P"],
            "ssnal_cold_sec": res_c["runtime_sec"],
            "ssnal_cold_gap_pct": 100.0 * (o_c - o_cl) / abs(o_cl),
            "ssnal_cold_full_kkt": kkt_c["full_kkt"],
            "ssnal_cold_eta_P": kkt_c["eta_P"],
            "ssnal_cold_eta_S": kkt_c["eta_S"],
            "ssnal_cold_eta_C": kkt_c["eta_C"],
            "ssnal_cold_eta_CVaR": kkt_c["eta_CVaR"],
            "ssnal_warm_sec": res_w["runtime_sec"],
            "ssnal_warm_gap_pct": 100.0 * (o_w - o_cl2) / abs(o_cl2),
            "ssnal_warm_full_kkt": kkt_w["full_kkt"],
            "ssnal_warm_eta_P": kkt_w["eta_P"],
            "ssnal_warm_eta_S": kkt_w["eta_S"],
            "ssnal_warm_eta_C": kkt_w["eta_C"],
            "ssnal_warm_eta_CVaR": kkt_w["eta_CVaR"],
            "speedup_vs_cl1e7_warm": (0.5 * (t_cl7 + t_cl2)) / max(res_w["runtime_sec"], 1e-6),
            "speedup_vs_cl1e4_warm": (0.5 * (t_cl4 + t_cl2_4)) / max(res_w["runtime_sec"], 1e-6),
            "speedup_vs_scs_warm": t_scs / max(res_w["runtime_sec"], 1e-6),
        }
        rows.append(row)
        print(
            f"  N={N:4d} H={H:2d} | Cl(1e-7)={row['clarabel_1e7_sec']:6.3f}s (KKT={kkt_cl7['full_kkt']:.1e}) | "
            f"SCS(1e-4)={t_scs:6.3f}s (gap={row['scs_1e4_gap_pct']:+.3f}%, KKT={kkt_scs['full_kkt']:.1e}) | "
            f"SSNAL-C={row['ssnal_cold_sec']:5.3f}s (gap={row['ssnal_cold_gap_pct']:+.3f}%, KKT={kkt_c['full_kkt']:.1e}) | "
            f"SSNAL-W={row['ssnal_warm_sec']:5.3f}s (gap={row['ssnal_warm_gap_pct']:+.3f}%, KKT={kkt_w['full_kkt']:.1e}, "
            f"{row['speedup_vs_cl1e7_warm']:.1f}x Cl, {row['speedup_vs_scs_warm']:.1f}x SCS)",
            flush=True,
        )

    pd.DataFrame(rows).to_csv(RESULTS_DIR / "ssnal_v2_kkt_benchmark.csv", index=False)
    print("[OK] Saved ssnal_v2_kkt_benchmark.csv", flush=True)


def run_exp_b_algorithmic_ablation() -> None:
    print("\n=== Exp B: Fair 4-Way Algorithmic Ablation (BB Dual Ascent vs. Hub SSN & Arrowhead SSN) ===", flush=True)
    params = CostGovernanceParams()
    scales = [(1000, 8), (2000, 10), (4000, 12)]
    variants = [
        ("Generic_ALM_BB_PG", False, False),
        ("ALM_Hub_SSN_Only", True, False),
        ("ALM_Arrowhead_SSN_Only", False, True),
        ("Full_PPERM_SSNAL", True, True),
    ]
    rows = []
    for N, H in scales:
        rng = np.random.default_rng(777 + N)
        dist_hi = rng.uniform(3.0, 55.0, size=(H, N))
        vuln_w = rng.uniform(0.8, 2.2, size=N)
        mu_hat = np.column_stack([rng.uniform(12.0, 85.0, size=N), rng.uniform(18.0, 110.0, size=N)])
        sig_sq = (0.28 * mu_hat) ** 2
        cap = np.column_stack([
            np.full(H, 0.78 * mu_hat[:, 0].sum() / H),
            np.full(H, 0.80 * mu_hat[:, 1].sum() / H),
        ])
        x_cl, _, _, _, _, t_cl = solve_nonneg_socp_cvxpy(
            dist_hi, vuln_w, params, mu_hat, sig_sq, cap, solver="CLARABEL", tol=1e-7
        )
        o_cl = exact_nonneg_dro_obj(x_cl, dist_hi, vuln_w, mu_hat, sig_sq, params)

        for vname, use_hub, use_arr in variants:
            res = solve_pperm_ssnal(
                dist_hi, vuln_w, params, mu_hat, sig_sq, cap,
                max_outer=25, tol=5e-4,
                use_hub_reduction=use_hub, use_arrowhead_reduction=use_arr,
            )
            o_v = exact_nonneg_dro_obj(res["x"], dist_hi, vuln_w, mu_hat, sig_sq, params)
            gap = 100.0 * (o_v - o_cl) / abs(o_cl)
            st = res["state"]
            ukkt = evaluate_unified_original_kkt(
                res["x"], st["nu"], st["gamma_nutr"], st["psi"], st["zeta"],
                dist_hi, vuln_w, mu_hat, sig_sq, cap, params,
            )
            row = {
                "N_tracts": N, "H_hubs": H, "variant": vname,
                "runtime_sec": res["runtime_sec"],
                "outer_iters": res["iters"],
                "gap_pct": gap,
                "cons_res": res["kkt"]["cons_res"],
                "cap_viol": ukkt["cap_viol"],
                "comp_res": ukkt["comp_res"],
                "orig_kkt": ukkt["max_orig_kkt"],
                "clarabel_sec": t_cl,
            }
            rows.append(row)
            print(
                f"  N={N:4d} | {vname:24s} | t={res['runtime_sec']:6.3f}s | gap={gap:+.3f}% | "
                f"cons={res['kkt']['cons_res']:.2e} | cap={ukkt['cap_viol']:.2e} | comp={ukkt['comp_res']:.2e}",
                flush=True,
            )

    pd.DataFrame(rows).to_csv(RESULTS_DIR / "ssnal_algorithmic_ablation.csv", index=False)
    print("[OK] Saved ssnal_algorithmic_ablation.csv", flush=True)


def run_exp_c_finite_sample_coverage() -> None:
    print("\n=== Exp C: Finite-Sample (M=16) Deconvolution & Cantelli Calibration Coverage ===", flush=True)
    params = CostGovernanceParams()
    regions = ["Baltimore_Urban_MD", "Appalachia_Coalfield_KY", "Mississippi_Delta_MS", "SE_Texas_Gulf_TX"]
    eps_list = [0.25, 0.50, 1.00]
    M = params.history_window
    T_eval = 16
    rows = []

    for eps in eps_list:
        floor_rates, cov1_rates, cov2_rates, hub_feas_rates, hub_naive_feas_rates = [], [], [], [], []
        for rid in regions:
            eco = load_regional_ecosystem(rid)
            traj = simulate_ecosystem_trajectories(eco, params, n_eval_periods=T_eval, shock_severity=1.0, seed=2026)
            D_sig, D_real, A_don, A_tot = traj["D_signal"], traj["D_realized"], traj["A_donor_true"], traj["A_total_true"]
            delta_vec = float(np.hypot(params.sensitivity_demand_P, params.sensitivity_demand_S))
            sig_rdp_d = sigma_rdp_gaussian(delta_vec, eps, params.delta_dp, params.n_subweekly_queries)
            var_dp_d = sig_rdp_d ** 2
            sig_rdp_s = sigma_rdp_gaussian(params.sensitivity_donor_store, eps, params.delta_dp, params.n_subweekly_queries)
            var_dp_s = sig_rdp_s ** 2

            rng = np.random.default_rng(9000 + int(eps * 100) + len(rid))
            Y_rdp = D_sig + rng.normal(0.0, np.sqrt(var_dp_d), size=D_sig.shape)
            G_rdp = A_don + rng.normal(0.0, np.sqrt(var_dp_s * eco.hub_donor_counts[None, :, None]), size=A_don.shape)

            for t in range(M, M + T_eval):
                hist_Y = Y_rdp[t - M : t]
                hist_G = G_rdp[t - M : t]
                s_var_Y = np.var(hist_Y, axis=0, ddof=1)
                floor_val = (0.12 * eco.mu_prior) ** 2
                raw_deconv = s_var_Y - var_dp_d
                floor_rates.append(float(np.mean(raw_deconv < floor_val)))

                v_dec_Y = np.maximum(floor_val, raw_deconv)
                gam_Y = v_dec_Y / (v_dec_Y + var_dp_d + 1e-9)
                mu_eb = np.maximum(gam_Y * Y_rdp[t] + (1.0 - gam_Y) * eco.mu_prior, 1.0)
                tau_Y = (v_dec_Y * var_dp_d) / (v_dec_Y + var_dp_d + 1e-9)
                sig_pred = np.sqrt(tau_Y + (0.35 + 1.0 / M) * v_dec_Y)

                err = np.abs(D_real[t] - mu_eb)
                cov1_rates.append(float(np.mean(err <= 1.0 * sig_pred)))
                cov2_rates.append(float(np.mean(err <= 2.0 * sig_pred)))

                s_var_G = np.var(hist_G, axis=0, ddof=1)
                dp_var_G = var_dp_s * eco.hub_donor_counts[:, None]
                v_dec_G = np.maximum((0.10 * eco.hub_donor_mean) ** 2, s_var_G - dp_var_G)
                gam_G = v_dec_G / (v_dec_G + dp_var_G + 1e-9)
                G_eb = gam_G * G_rdp[t] + (1.0 - gam_G) * eco.hub_donor_mean
                tau_G = (v_dec_G * dp_var_G) / (v_dec_G + dp_var_G + 1e-9)
                cant = np.sqrt((1.0 - params.supply_reliability_alpha) / params.supply_reliability_alpha)
                cap_dec = np.maximum(eco.hub_tefap + G_eb - 0.55 * cant * np.sqrt(tau_G + 0.25 * v_dec_G), 0.35 * eco.hub_tefap)
                cap_naive = np.maximum(eco.hub_tefap + G_rdp[t], 0.35 * eco.hub_tefap)

                hub_feas_rates.append(float(np.mean(cap_dec <= A_tot[t])))
                hub_naive_feas_rates.append(float(np.mean(cap_naive <= A_tot[t])))

        row = {
            "epsilon": eps,
            "var_floor_activation_pct": 100.0 * float(np.mean(floor_rates)),
            "demand_1sigma_cov_pct": 100.0 * float(np.mean(cov1_rates)),
            "demand_2sigma_cov_pct": 100.0 * float(np.mean(cov2_rates)),
            "cantelli_hub_feas_pct": 100.0 * float(np.mean(hub_feas_rates)),
            "naive_hub_feas_pct": 100.0 * float(np.mean(hub_naive_feas_rates)),
        }
        rows.append(row)
        print(
            f"  eps={eps:4.2f} | FloorAct={row['var_floor_activation_pct']:5.1f}% | "
            f"Dem 1sig/2sig Cov={row['demand_1sigma_cov_pct']:5.1f}% / {row['demand_2sigma_cov_pct']:5.1f}% | "
            f"Hub Feas (Cantelli vs Naive)={row['cantelli_hub_feas_pct']:5.1f}% vs {row['naive_hub_feas_pct']:5.1f}%",
            flush=True,
        )

    pd.DataFrame(rows).to_csv(RESULTS_DIR / "finite_sample_coverage.csv", index=False)
    print("[OK] Saved finite_sample_coverage.csv", flush=True)


if __name__ == "__main__":
    run_exp_a_kkt_benchmark()
    run_exp_b_algorithmic_ablation()
    run_exp_c_finite_sample_coverage()
