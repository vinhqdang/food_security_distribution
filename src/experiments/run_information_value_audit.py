#!/usr/bin/env python3
"""
Information-value audit: 4 (demand estimate) x 3 (hub supply estimate) factorial plus the
static siloed benchmark, all solved with the same nonnegative-support SOCP dispatch
(equity CVaR, vulnerability weights and perishable floor switched on), to isolate how much
of the cost gap between the static baseline and PPERM-DRO comes from demand information,
supply information, and the robust (ambiguity) treatment.

Cluster seeds, trajectory seeds, DP stream seeds and evaluation horizon are identical to
src/experiments/run_cor_round7_donor_dp_aligned.py::_run_cluster (16 evaluation periods,
seeds 2020-2029, the 4 REGIONS). DP streams are regenerated per epsilon exactly as in
src/models/pperm_dro.py::run_policy_suite_on_trajectory.

Outputs:
  results/information_value_audit.csv      one row per (region, seed, eps, policy), period-averaged
  results/information_value_contrasts.csv  paired cluster-level (n=40) contrasts with bootstrap CIs
"""

from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import argparse
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from src.models.pperm_dro import (
    CostGovernanceParams,
    load_regional_ecosystem,
    simulate_ecosystem_trajectories,
    solve_socp_dispatch,
    evaluate_dispatch_realization,
    compute_predictive_moments,
    sigma_rdp_gaussian,
)
from src.experiments.run_all_experiments import REGIONS

ROOT = Path(__file__).resolve().parents[2]
SEEDS_DEFAULT = list(range(2020, 2030))
EPS_DEFAULT = [0.1, 0.25, 0.5, 1.0, 2.0]
N_EVAL = 16
ACCEPT_EPS = 0.5
ACCEPT_RTOL = 1e-4          # 0.01 % relative
BOOT_B = 2000
BOOT_SEED = 20260427

DEMAND_LEVELS = ["static_point", "static_robust", "private_point", "private_robust", "private_calibrated"]
SUPPLY_LEVELS = ["mean", "eb", "cantelli"]
SIL_POLICY = "original_siloed"
METRIC_COLS = [
    "total_social_cost", "transport_cost", "shortage_cost", "spoilage_cost",
    "agg_fill_rate", "perishable_waste_rate", "cvar90_weighted_deprivation",
    "small_tract_fill_rate", "hub_dock_rationed_cases", "hub_marginal_feasible_rate",
]


def _cell_name(demand: str, supply: str) -> str:
    return f"{demand}|{supply}"


def _solve(eco, params, mu_hat, sig_amb, hub_cap, flags: str, realized: tuple[np.ndarray, np.ndarray]):
    """Solve one cell and evaluate it on the realized period (D_real[t], A_tot[t])."""
    if flags == "full":
        x, _ = solve_socp_dispatch(
            eco, params, mu_hat=mu_hat, sigma_sq_amb=sig_amb, hub_supply_cap=hub_cap,
            use_equity_cvar=True, use_vuln_weights=True, use_perishable_floor=True,
            nonneg_support=True,
        )
    elif flags == "siloed":
        # identical call to No_Share_Siloed in run_policy_suite_on_trajectory
        x, _ = solve_socp_dispatch(
            eco, params, mu_hat=mu_hat, sigma_sq_amb=sig_amb, hub_supply_cap=hub_cap,
            use_equity_cvar=True, use_vuln_weights=False, use_perishable_floor=False,
        )
    else:
        raise ValueError(flags)
    D_real_t, A_tot_t = realized
    return evaluate_dispatch_realization(eco, params, x, D_real_t, A_tot_t)


def calibrated_demand(eco, Y_t: np.ndarray, sig_vec: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Private demand with the public calibrated variance (68/32 split) instead of the 16-week deconvolved estimate."""
    v = 0.68 * eco.true_sigma_d ** 2
    s2 = sig_vec ** 2
    gamma = v / (v + s2)
    mu_hat = np.maximum(gamma * Y_t + (1.0 - gamma) * eco.mu_prior, 1.0)
    sigma_sq_amb = v * s2 / (v + s2) + 0.32 * eco.true_sigma_d ** 2
    return mu_hat, sigma_sq_amb


def _audit_cluster(args: tuple[int, str, int, list[float]]) -> list[dict]:
    reg_idx, reg_id, seed, eps_list = args
    traj_seed = 10000 * (reg_idx + 1) + seed
    dp_seed = 50000 + 10000 * (reg_idx + 1) + seed
    params = CostGovernanceParams(cantelli_scale=1.0, naive_var_mult=1.0, donor_dev_clip_radius=15.0)
    eco = load_regional_ecosystem(reg_id)
    traj = simulate_ecosystem_trajectories(eco, params, n_eval_periods=N_EVAL, shock_severity=1.0, seed=traj_seed)

    M = params.history_window
    D_sig = traj["D_signal"]
    D_real = traj["D_realized"]
    A_donor_clip = traj.get("A_donor_clipped", traj["A_donor_true"])
    A_tot = traj["A_total_true"]
    total_T, N, _ = D_sig.shape
    H = eco.dist_hi.shape[0]

    joint_sens_demand = float(np.hypot(params.sensitivity_demand_P, params.sensitivity_demand_S))
    delta_sup_l2 = 2.0 * float(params.donor_dev_clip_radius)

    # DP streams regenerated per epsilon, exactly as run_policy_suite_on_trajectory does
    streams = {}
    for eps in eps_list:
        rng = np.random.default_rng(dp_seed)
        sig_joint = sigma_rdp_gaussian(joint_sens_demand, eps, params.delta_dp, params.n_subweekly_queries)
        sig_vec = np.array([sig_joint, sig_joint])
        z_demand = rng.standard_normal(size=(total_T, N, 2))
        Y_rdp = D_sig + z_demand * sig_vec[None, None, :]
        sig_hub = sigma_rdp_gaussian(delta_sup_l2, eps, params.delta_dp, params.n_subweekly_queries)
        hub_dp_std = np.full((H, 2), sig_hub, dtype=float)
        z_donor = rng.standard_normal(size=(total_T, H, 2))
        G_rdp = A_donor_clip + z_donor * hub_dp_std[None, :, :]
        streams[eps] = (sig_vec, hub_dp_std, Y_rdp, G_rdp)

    zeros = np.zeros_like(eco.mu_prior)
    hub_static = eco.hub_tefap + eco.hub_donor_mean
    records: dict[tuple[float, str], list[dict]] = {}

    def _push(eps, cell, metrics):
        records.setdefault((eps, cell), []).append(metrics)

    for t in range(M, total_T):
        D_t, A_t = D_real[t], A_tot[t]

        # eps-independent cells: solved once per cluster-period, recorded for every eps
        static_metrics = {
            _cell_name("static_point", "mean"): _solve(eco, params, eco.mu_prior, zeros, hub_static, "full", (D_t, A_t)),
            _cell_name("static_robust", "mean"): _solve(eco, params, eco.mu_prior, eco.true_sigma_d ** 2, hub_static, "full", (D_t, A_t)),
            SIL_POLICY: _solve(eco, params, eco.mu_prior, zeros, hub_static, "siloed", (D_t, A_t)),
        }
        for eps in eps_list:
            for cell, m in static_metrics.items():
                _push(eps, cell, m)

        for eps in eps_list:
            sig_vec, hub_dp_std, Y_rdp, G_rdp = streams[eps]
            hist = slice(t - M, t)
            mom = compute_predictive_moments(
                eco, params,
                Y_rdp[hist], Y_rdp[t],
                G_rdp[hist], G_rdp[t],
                sig_vec, hub_dp_std,
            )
            demand_est = {
                "static_point": (eco.mu_prior, zeros),
                "static_robust": (eco.mu_prior, eco.true_sigma_d ** 2),
                "private_point": (mom["mu_eb"], zeros),
                "private_robust": (mom["mu_eb"], mom["sigma_sq_pperm"]),
                "private_calibrated": calibrated_demand(eco, Y_rdp[t], sig_vec),
            }
            supply_est = {
                "mean": hub_static,
                "eb": eco.hub_tefap + mom["donor_eb"],
                "cantelli": mom["hub_cap_pperm"],
            }
            for dem in DEMAND_LEVELS:
                for sup in SUPPLY_LEVELS:
                    cell = _cell_name(dem, sup)
                    if sup == "mean" and dem.startswith("static"):
                        continue  # already recorded above
                    mu_hat, sig_amb = demand_est[dem]
                    _push(eps, cell, _solve(eco, params, mu_hat, sig_amb, supply_est[sup], "full", (D_t, A_t)))

    rows = []
    for (eps, cell), per_period in records.items():
        df_p = pd.DataFrame(per_period)
        avg = df_p[METRIC_COLS].mean()
        if cell == SIL_POLICY:
            demand_col, supply_col = "static_point (siloed)", "mean (siloed)"
        else:
            demand_col, supply_col = cell.split("|")
        row = {
            "region": reg_id,
            "seed": seed,
            "eps": eps,
            "policy": cell,
            "demand": demand_col,
            "supply": supply_col,
        }
        row.update({k: float(avg[k]) for k in METRIC_COLS})
        row["n_periods"] = len(per_period)
        rows.append(row)
    return rows


def _load_archive_for_check(clusters: list[tuple[str, int]]) -> dict[str, float]:
    arch = pd.read_csv(ROOT / "results" / "exp1_theory_aligned_640.csv")
    arch = arch[arch["epsilon_dp"] == ACCEPT_EPS]
    keys = pd.MultiIndex.from_tuples(clusters, names=["region_id", "seed"])
    arch = arch[pd.MultiIndex.from_frame(arch[["region_id", "seed"]]).isin(keys)]
    out = {}
    for pol in ["PPERM_DRO", "No_Share_Siloed"]:
        out[pol] = float(arch[arch["policy"] == pol]["total_social_cost"].mean())
    return out


def _contrast_specs() -> list[tuple[str, str, str]]:
    specs = []
    specs.append(("private_robust|cantelli minus original_siloed", "private_robust|cantelli", SIL_POLICY))
    for sup in SUPPLY_LEVELS:
        for dt in ["point", "robust"]:
            specs.append((f"private_{dt}|{sup} minus static_{dt}|{sup}", f"private_{dt}|{sup}", f"static_{dt}|{sup}"))
    for dem in DEMAND_LEVELS:
        specs.append((f"{dem}|cantelli minus {dem}|eb", f"{dem}|cantelli", f"{dem}|eb"))
        specs.append((f"{dem}|eb minus {dem}|mean", f"{dem}|eb", f"{dem}|mean"))
    for st in ["static", "private"]:
        for sup in SUPPLY_LEVELS:
            specs.append((f"{st}_robust|{sup} minus {st}_point|{sup}", f"{st}_robust|{sup}", f"{st}_point|{sup}"))
    # added with private_calibrated
    for sup in SUPPLY_LEVELS:
        specs.append((f"private_calibrated|{sup} minus static_robust|{sup}", f"private_calibrated|{sup}", f"static_robust|{sup}"))
    for sup in SUPPLY_LEVELS:
        specs.append((f"private_robust|{sup} minus private_calibrated|{sup}", f"private_robust|{sup}", f"private_calibrated|{sup}"))
    # private_calibrated supply contrasts (cantelli-eb, eb-mean) are already produced by the demand loop above
    for cell in ["static_robust|mean", "private_robust|eb", "private_calibrated|eb"]:
        specs.append((f"{cell} minus original_siloed", cell, SIL_POLICY))
    specs.append(("private_calibrated|eb minus static_robust|mean", "private_calibrated|eb", "static_robust|mean"))
    return specs


def _build_contrasts(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for eps, sub in df.groupby("eps"):
        piv = sub.pivot_table(index=["region", "seed"], columns="policy", values="total_social_cost")
        piv = piv.sort_index()
        n = len(piv)
        for label, a, b in _contrast_specs():
            diff = (piv[a] - piv[b]).to_numpy()
            # per-contrast fixed seed, so each CI is independent of the contrast list and eps grid
            rng = np.random.default_rng(BOOT_SEED)
            idx = rng.integers(0, n, size=(BOOT_B, n))
            boot = diff[idx].mean(axis=1)
            lo, hi = np.percentile(boot, [2.5, 97.5])
            out.append({
                "eps": eps,
                "contrast": label,
                "minuend": a,
                "subtrahend": b,
                "n_clusters": n,
                "mean_diff": float(diff.mean()),
                "ci95_low": float(lo),
                "ci95_high": float(hi),
                "ci_excludes_zero": bool(lo > 0 or hi < 0),
            })
    return pd.DataFrame(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--regions", default=",".join(REGIONS))
    ap.add_argument("--seeds", default=",".join(str(s) for s in SEEDS_DEFAULT))
    ap.add_argument("--eps", default=",".join(str(e) for e in EPS_DEFAULT))
    ap.add_argument("--out-dir", default=str(ROOT / "results"))
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    regions = [r.strip() for r in args.regions.split(",") if r.strip()]
    seeds = [int(s) for s in args.seeds.split(",")]
    eps_list = [float(e) for e in args.eps.split(",")]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tasks = [(REGIONS.index(r), r, s, eps_list) for r in regions for s in seeds]
    print(f"Clusters: {len(tasks)}  eps: {eps_list}  workers: {args.workers}", flush=True)

    t0 = time.perf_counter()
    rows: list[dict] = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_audit_cluster, t) for t in tasks]
        for i, fut in enumerate(as_completed(futs), 1):
            rows.extend(fut.result())
            print(f"  completed {i}/{len(tasks)} clusters ({time.perf_counter() - t0:.1f}s)", flush=True)
    runtime = time.perf_counter() - t0

    df = pd.DataFrame(rows).sort_values(["region", "seed", "eps", "policy"]).reset_index(drop=True)
    cols = ["region", "seed", "eps", "policy", "demand", "supply"] + METRIC_COLS + ["n_periods"]
    df = df[cols]
    audit_path = out_dir / "information_value_audit.csv"
    df.to_csv(audit_path, index=False)

    con = _build_contrasts(df)
    con_path = out_dir / "information_value_contrasts.csv"
    con.to_csv(con_path, index=False)

    # Pooled mean table
    pooled = df.groupby(["policy", "eps"])["total_social_cost"].mean().unstack("eps")
    order = [_cell_name(d, s) for d in DEMAND_LEVELS for s in SUPPLY_LEVELS] + [SIL_POLICY]
    pooled = pooled.loc[order]

    print(f"\nRuntime: {runtime:.1f}s  rows: audit={len(df)} contrasts={len(con)}")
    print(f"Wrote {audit_path}\nWrote {con_path}\n")
    print("Pooled mean total_social_cost (cluster-averaged over periods; mean over clusters)")
    print(pooled.round(1).to_string())

    # Acceptance check: eps=0.5 cells vs archived exp1 run
    if ACCEPT_EPS in eps_list:
        clusters = [(r, s) for r in regions for s in seeds]
        arch = _load_archive_for_check(clusters)
        sub = df[df["eps"] == ACCEPT_EPS]
        ours = {
            "PPERM_DRO": float(sub[sub["policy"] == "private_robust|cantelli"]["total_social_cost"].mean()),
            "No_Share_Siloed": float(sub[sub["policy"] == SIL_POLICY]["total_social_cost"].mean()),
        }
        print("\nAcceptance check at eps=0.5 (pooled mean total_social_cost, tolerance 0.01% rel.)")
        ok = True
        for k in ["PPERM_DRO", "No_Share_Siloed"]:
            rel = abs(ours[k] - arch[k]) / abs(arch[k])
            print(f"  {k:16s} ours={ours[k]:.6f}  archive={arch[k]:.6f}  rel_diff={rel:.3e}")
            ok = ok and rel <= ACCEPT_RTOL
        assert ok, "Acceptance check failed: private_robust|cantelli or original_siloed does not match archived PPERM_DRO / No_Share_Siloed within 0.01%"
        print("  PASS")

    # Rationed cases for eps=0.5 cells
    if ACCEPT_EPS in eps_list:
        sub = df[df["eps"] == ACCEPT_EPS]
        print("\nHub dock rationed cases (eps=0.5, mean over clusters):")
        print(sub.groupby("policy")["hub_dock_rationed_cases"].mean().reindex(order).round(2).to_string())
        split_cells = ["private_robust|eb", "private_robust|cantelli", SIL_POLICY, "static_robust|mean"]
        print("\nCost split at eps=0.5 (pooled mean over clusters):")
        print(sub.groupby("policy")[["total_social_cost", "shortage_cost", "spoilage_cost", "transport_cost"]].mean().reindex(split_cells).round(1).to_string())


if __name__ == "__main__":
    main()
