#!/usr/bin/env python3
"""
Deployable variance rules for privately observed demand.

Tests whether a variance estimator that does not use the latent physical demand
dispersion (eco.true_sigma_d) rescues the private (DP-noisy) demand policy. Three
estimators of the signal variance v are compared, all built from the M past noisy
reports of each tract and commodity and the public baseline m:

  plugin  v = max(s2 - n2, (0.10 m)^2)                           (as deconv_sig_var)
  pooled  v = c2 m^2, one c2 per commodity per period per region  (precision-weighted)
  shrunk  per-tract James-Stein-type shrinkage of r toward the pooled c2

where s2 = sample variance (ddof=1) of the M past noisy reports, n2 = DP noise
variance, r = (s2 - n2)/m^2. Given v, every private policy uses the submitted formulas
gamma = v/(v+n2), mu_hat = max(gamma Y_t + (1-gamma) m, 1),
amb = v n2/(v+n2) + 0.47 v (1 + 1/M).

Benchmarks: static_nominal (m, true_sigma_d^2), static_pooled (m, v_pooled inflated by
0.47(1+1/M)), calibrated (oracle 0.68 * true_sigma_d^2 split, as private_calibrated in the
information-value audit, with m in place of mu_prior).

Beliefs use m (public baseline); simulation and evaluation always use the true ecosystem.
No estimator reads eco.true_sigma_d (only the static benchmark and the oracle calibrated
policy, as in the audit). Every policy uses the audit's 'eb' hub supply cap and the same
solver flags as the audit's 'full' cells.

Cluster seeds, trajectory seeds, DP stream seeds and evaluation horizon are identical to
src/experiments/run_information_value_audit.py (16 evaluation periods, seeds 2020-2029,
the 4 REGIONS, 4 workers).

Outputs (results/):
  pooled_variance_rule.csv       one row per (config, region, seed, eps, policy), period-averaged
  pooled_variance_contrasts.csv  paired cluster-level (n=40) contrasts with 95% cluster bootstrap CIs
"""

from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import argparse
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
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
from src.experiments.run_information_value_audit import (
    EPS_DEFAULT,
    SEEDS_DEFAULT,
    N_EVAL,
    BOOT_B,
    BOOT_SEED,
    METRIC_COLS,
    ROOT,
)

ACCEPT_RTOL = 1e-4          # 0.01 % relative tolerance for the audit-match assertions
C2_START = 0.04
C2_FLOOR = 0.01
N_ITER = 5
V_FLOOR = 0.01              # relative floor on v/m^2 (same as plugin's (0.10 m)^2)
MISSPEC_SEED_BASE = 880000  # dedicated rng stream for random misspecification
HET_SEED_BASE = 990000      # dedicated rng stream for volatility heterogeneity
HET_CLIP = (0.2, 4.0)       # clip for the per-tract volatility multiplier f

POLICIES = ["static_nominal", "static_pooled", "plugin", "pooled", "shrunk", "calibrated"]
POLICIES_HET = POLICIES + ["static_oracle"]
CONFIGS = {
    # name: (history window M, multiplier on public baseline, random misspecification flag, het scale s)
    "base": (16, 1.0, False, None),
    "M8": (8, 1.0, False, None),
    "M52": (52, 1.0, False, None),
    "bias_plus25": (16, 1.25, False, None),
    "bias_minus25": (16, 0.75, False, None),
    "random_misspec": (16, 1.0, True, None),
    # volatility heterogeneity: true_sigma_d <- true_sigma_d * clip(exp(s z - s^2/2), 0.2, 4), z ~ N(0,1) per tract/commodity
    "het50": (16, 1.0, False, 0.5),
    "het100": (16, 1.0, False, 1.0),
}
HET_CONFIGS = [c for c, v in CONFIGS.items() if v[3] is not None]
CONTRAST_SPECS = [
    ("pooled-plugin", "pooled", "plugin"),
    ("shrunk-plugin", "shrunk", "plugin"),
    ("shrunk-pooled", "shrunk", "pooled"),
    ("pooled-static_nominal", "pooled", "static_nominal"),
    ("shrunk-static_nominal", "shrunk", "static_nominal"),
    ("pooled-static_pooled", "pooled", "static_pooled"),
    ("shrunk-static_pooled", "shrunk", "static_pooled"),
    ("plugin-static_nominal", "plugin", "static_nominal"),
    ("shrunk-calibrated", "shrunk", "calibrated"),
]
# added for the volatility-heterogeneity configs only (they have the static_oracle policy)
CONTRAST_SPECS_HET = [
    ("pooled-static_oracle", "pooled", "static_oracle"),
    ("shrunk-static_oracle", "shrunk", "static_oracle"),
]
# audit cell that each base-config policy must reproduce (eb supply)
ASSERT_MAP = [
    ("plugin", "private_robust|eb"),
    ("static_nominal", "static_robust|eb"),
    ("calibrated", "private_calibrated|eb"),
]


def _solve_checked(eco, params, mu_hat, sig_amb, hub_cap, realized):
    """Same call and flags as run_information_value_audit._solve ('full' cells), plus a failure flag.

    solve_socp_dispatch does not expose the solver status and maps a missing primal value to zeros,
    so a solve is counted as failed when the dispatch is non-finite or identically zero.
    """
    x, _ = solve_socp_dispatch(
        eco, params, mu_hat=mu_hat, sigma_sq_amb=sig_amb, hub_supply_cap=hub_cap,
        use_equity_cvar=True, use_vuln_weights=True, use_perishable_floor=True,
        nonneg_support=True,
    )
    failed = (not np.all(np.isfinite(x))) or float(np.sum(x)) <= 0.0
    D_real_t, A_tot_t = realized
    return evaluate_dispatch_realization(eco, params, x, D_real_t, A_tot_t), failed


def _public_baseline(eco, cfg_name: str, reg_idx: int, seed: int) -> np.ndarray:
    _, mult, misspec, _ = CONFIGS[cfg_name]
    m = eco.mu_prior * mult
    if misspec:
        rng = np.random.default_rng(MISSPEC_SEED_BASE + 10000 * (reg_idx + 1) + seed)
        z = rng.standard_normal(size=eco.mu_prior.shape)
        m = eco.mu_prior * np.exp(0.25 * z - 0.25 ** 2 / 2.0)
    return m


def _weights(m: np.ndarray, n2: np.ndarray, c2: np.ndarray) -> np.ndarray:
    return m ** 4 / (n2[None, :] + c2[None, :] * m ** 2) ** 2


def _pooled_c2(r: np.ndarray, m: np.ndarray, n2: np.ndarray) -> np.ndarray:
    """One c2 per commodity over all tracts of the region (N_ITER weight updates, floored)."""
    c2 = np.full(2, C2_START)
    for _ in range(N_ITER):
        w = _weights(m, n2, c2)
        c2 = np.maximum((w * r).sum(axis=0) / w.sum(axis=0), C2_FLOOR)
    return c2


def _shrunk_v(r: np.ndarray, m: np.ndarray, n2: np.ndarray, c2: np.ndarray, M: int) -> np.ndarray:
    w = _weights(m, n2, c2)
    samp = 2.0 * (n2[None, :] + c2[None, :] * m ** 2) ** 2 / ((M - 1) * m ** 4)
    T2 = np.maximum(0.0, (w * ((r - c2[None, :]) ** 2 - samp)).sum(axis=0) / w.sum(axis=0))
    a = T2[None, :] / (T2[None, :] + samp)
    return np.maximum(a * r + (1.0 - a) * c2[None, :], V_FLOOR) * m ** 2


def _signal_policy(Y_t, m, n2, v, M):
    """Submitted formulas given a signal variance v: returns (mu_hat, sigma_sq_amb)."""
    gamma = v / (v + n2[None, :])
    mu_hat = np.maximum(gamma * Y_t + (1.0 - gamma) * m, 1.0)
    amb = v * n2[None, :] / (v + n2[None, :]) + 0.47 * v * (1.0 + 1.0 / M)
    return mu_hat, amb


def _het_ecosystem(eco, s: float, reg_idx: int, seed: int):
    """Return a copy of eco whose true_sigma_d is multiplied per tract and commodity by
    f = clip(exp(s z - s^2/2), HET_CLIP), z ~ N(0,1) from a dedicated cluster-seeded rng.
    The original eco object is not mutated; the returned eco is used for simulation and evaluation.
    """
    rng = np.random.default_rng(HET_SEED_BASE + 10000 * (reg_idx + 1) + seed)
    z = rng.standard_normal(size=eco.true_sigma_d.shape)
    f = np.clip(np.exp(s * z - s ** 2 / 2.0), HET_CLIP[0], HET_CLIP[1])
    return replace(eco, true_sigma_d=eco.true_sigma_d * f), f


def _cluster(args):
    reg_idx, reg_id, seed, cfg_name, eps_list = args
    M, _, _, het_s = CONFIGS[cfg_name]
    traj_seed = 10000 * (reg_idx + 1) + seed
    dp_seed = 50000 + 10000 * (reg_idx + 1) + seed
    params = CostGovernanceParams(
        cantelli_scale=1.0, naive_var_mult=1.0, donor_dev_clip_radius=15.0, history_window=M,
    )
    eco = load_regional_ecosystem(reg_id)
    orig_var = eco.true_sigma_d ** 2  # public nominal benchmark (static_nominal), never changed
    if het_s is not None:
        eco, _ = _het_ecosystem(eco, het_s, reg_idx, seed)
    traj = simulate_ecosystem_trajectories(eco, params, n_eval_periods=N_EVAL, shock_severity=1.0, seed=traj_seed)

    D_real = traj["D_realized"]
    A_tot = traj["A_total_true"]
    D_sig = traj["D_signal"]
    total_T, N, _ = D_sig.shape
    H = eco.dist_hi.shape[0]
    assert total_T == M + N_EVAL

    joint_sens_demand = float(np.hypot(params.sensitivity_demand_P, params.sensitivity_demand_S))
    delta_sup_l2 = 2.0 * float(params.donor_dev_clip_radius)

    # DP streams regenerated per epsilon, exactly as in run_information_value_audit._audit_cluster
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
        G_rdp = traj.get("A_donor_clipped", traj["A_donor_true"]) + z_donor * hub_dp_std[None, :, :]
        streams[eps] = (sig_vec, hub_dp_std, Y_rdp, G_rdp)

    m = _public_baseline(eco, cfg_name, reg_idx, seed)
    true_var = eco.true_sigma_d ** 2  # current true ecosystem (equals orig_var outside het configs)
    pols = POLICIES_HET if het_s is not None else POLICIES
    v_oracle_ref = 0.68 * true_var

    metrics_acc: dict[tuple[float, str], list[dict]] = {}
    vratio_acc: dict[tuple[float, str], list[float]] = {}
    fail_acc: dict[tuple[float, str], int] = {}

    for t in range(M, total_T):
        D_t, A_t = D_real[t], A_tot[t]
        hist = slice(t - M, t)
        for eps in eps_list:
            sig_vec, hub_dp_std, Y_rdp, G_rdp = streams[eps]
            n2 = sig_vec ** 2
            Yh, Yt = Y_rdp[hist], Y_rdp[t]

            # shared with the audit: eb hub supply cap = TEFAP + donor empirical-Bayes estimate
            mom = compute_predictive_moments(
                eco, params, Yh, Yt, G_rdp[hist], G_rdp[t], sig_vec, hub_dp_std,
            )
            supply_eb = eco.hub_tefap + mom["donor_eb"]

            # variance estimators (history only, plus Y_t for the posterior mean)
            s2 = np.var(Yh, axis=0, ddof=1)
            r = (s2 - n2[None, :]) / m ** 2
            c2 = _pooled_c2(r, m, n2)
            v_pool = c2[None, :] * m ** 2
            v_shr = _shrunk_v(r, m, n2, c2, M)
            v_plug = np.maximum(s2 - n2[None, :], (0.10 * m) ** 2)

            mu_plug, amb_plug = _signal_policy(Yt, m, n2, v_plug, M)
            mu_pool, amb_pool = _signal_policy(Yt, m, n2, v_pool, M)
            mu_shr, amb_shr = _signal_policy(Yt, m, n2, v_shr, M)

            gamma_c = v_oracle_ref / (v_oracle_ref + n2[None, :])
            mu_cal = np.maximum(gamma_c * Yt + (1.0 - gamma_c) * m, 1.0)
            amb_cal = v_oracle_ref * n2[None, :] / (v_oracle_ref + n2[None, :]) + 0.32 * true_var

            spec = {
                "static_nominal": (m, orig_var, orig_var),
                "static_pooled": (m, v_pool * (1.0 + 0.47 * (1.0 + 1.0 / M)), v_pool),
                "plugin": (mu_plug, amb_plug, v_plug),
                "pooled": (mu_pool, amb_pool, v_pool),
                "shrunk": (mu_shr, amb_shr, v_shr),
                "calibrated": (mu_cal, amb_cal, v_oracle_ref),
                "static_oracle": (m, true_var, true_var),  # het configs only: current (true) volatility
            }
            for pol in pols:
                mu_hat, sig_amb, v_est = spec[pol]
                met, failed = _solve_checked(eco, params, mu_hat, sig_amb, supply_eb, (D_t, A_t))
                key = (eps, pol)
                metrics_acc.setdefault(key, []).append(met)
                vratio_acc.setdefault(key, []).append(float(np.mean(np.asarray(v_est) / v_oracle_ref)))
                fail_acc[key] = fail_acc.get(key, 0) + int(failed)

    rows = []
    for (eps, pol), per_period in metrics_acc.items():
        avg = pd.DataFrame(per_period)[METRIC_COLS].mean()
        row = {"region": reg_id, "seed": seed, "config": cfg_name, "eps": eps, "policy": pol}
        row.update({k: float(avg[k]) for k in METRIC_COLS})
        row["n_periods"] = len(per_period)
        row["v_ratio_mean"] = float(np.mean(vratio_acc[(eps, pol)]))
        row["n_solve_fail"] = int(fail_acc[(eps, pol)])
        rows.append(row)
    return rows


def _build_contrasts(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for (cfg, eps), sub in df.groupby(["config", "eps"]):
        piv = sub.pivot_table(index=["region", "seed"], columns="policy", values="total_social_cost").sort_index()
        n = len(piv)
        regions = piv.index.get_level_values("region")
        specs = list(CONTRAST_SPECS)
        if "static_oracle" in piv.columns:
            specs += CONTRAST_SPECS_HET
        for label, a, b in specs:
            diff = (piv[a] - piv[b]).to_numpy()
            # fixed bootstrap seed per contrast (same resampling indices for every contrast, i.e. paired)
            rng = np.random.default_rng(BOOT_SEED)
            idx = rng.integers(0, n, size=(BOOT_B, n))
            boot = diff[idx].mean(axis=1)
            lo, hi = np.percentile(boot, [2.5, 97.5])
            reg_means = pd.Series(diff, index=regions).groupby(level=0).mean()
            out.append({
                "config": cfg,
                "eps": eps,
                "contrast": label,
                "minuend": a,
                "subtrahend": b,
                "n_clusters": n,
                "mean_diff": float(diff.mean()),
                "ci95_low": float(lo),
                "ci95_high": float(hi),
                "ci_excludes_zero": bool(lo > 0 or hi < 0),
                "n_regions_negative": int((reg_means < 0).sum()),
                "n_regions": int(len(reg_means)),
            })
    return pd.DataFrame(out)


def _assert_against_audit(df: pd.DataFrame, audit_path: Path) -> tuple[bool, pd.DataFrame]:
    audit = pd.read_csv(audit_path)
    rows = []
    ok = True
    base = df[df["config"] == "base"]
    for ours, theirs in ASSERT_MAP:
        a = base[base["policy"] == ours][["region", "seed", "eps", "total_social_cost"]]
        b = audit[audit["policy"] == theirs][["region", "seed", "eps", "total_social_cost"]]
        mm = a.merge(b, on=["region", "seed", "eps"], suffixes=("_ours", "_audit"))
        rel = (mm["total_social_cost_ours"] - mm["total_social_cost_audit"]).abs() / mm["total_social_cost_audit"].abs()
        passed = bool(len(mm) > 0 and (rel <= ACCEPT_RTOL).all())
        ok = ok and passed
        for eps, g in mm.assign(rel=rel).groupby("eps"):
            rows.append({
                "ours": ours,
                "audit": theirs,
                "eps": eps,
                "n_clusters": len(g),
                "max_rel_diff": float(g["rel"].max()),
                "pass": bool(g["rel"].max() <= ACCEPT_RTOL),
            })
    return ok, pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--regions", default=",".join(REGIONS))
    ap.add_argument("--seeds", default=",".join(str(s) for s in SEEDS_DEFAULT))
    ap.add_argument("--eps", default=",".join(str(e) for e in EPS_DEFAULT))
    ap.add_argument("--configs", default=",".join(CONFIGS))
    ap.add_argument("--out-dir", default=str(ROOT / "results"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument(
        "--append", action="store_true",
        help="append the new configs' rows/contrasts to existing CSVs in --out-dir without re-sorting or rewriting existing rows",
    )
    args = ap.parse_args()

    regions = [r.strip() for r in args.regions.split(",") if r.strip()]
    seeds = [int(s) for s in args.seeds.split(",")]
    eps_list = [float(e) for e in args.eps.split(",")]
    cfgs = [c.strip() for c in args.configs.split(",") if c.strip()]
    for c in cfgs:
        if c not in CONFIGS:
            raise ValueError(c)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tasks = [(REGIONS.index(r), r, s, c, eps_list) for c in cfgs for r in regions for s in seeds]
    print(f"Clusters: {len(tasks)}  configs: {cfgs}  eps: {eps_list}  workers: {args.workers}", flush=True)

    t0 = time.perf_counter()
    rows: list[dict] = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_cluster, t) for t in tasks]
        for i, fut in enumerate(as_completed(futs), 1):
            rows.extend(fut.result())
            print(f"  completed {i}/{len(tasks)} clusters ({time.perf_counter() - t0:.1f}s)", flush=True)
    runtime = time.perf_counter() - t0

    df = pd.DataFrame(rows).sort_values(["config", "region", "seed", "eps", "policy"]).reset_index(drop=True)
    cols = ["region", "seed", "config", "eps", "policy"] + METRIC_COLS + ["n_periods", "v_ratio_mean", "n_solve_fail"]
    df = df[cols]
    rule_path = out_dir / "pooled_variance_rule.csv"
    con = _build_contrasts(df)
    con_path = out_dir / "pooled_variance_contrasts.csv"

    if args.append:
        for path, new in [(rule_path, df), (con_path, con)]:
            if not path.exists():
                raise FileNotFoundError(path)
            with path.open("rb") as fh:
                header = fh.readline().decode().rstrip("\n")
                fh.seek(-1, 2)
                last = fh.read(1)
            if header != ",".join(new.columns):
                raise ValueError(f"header mismatch in {path}")
            if last != b"\n":
                raise ValueError(f"{path} does not end with a newline")
            new.to_csv(path, mode="a", header=False, index=False)
            print(f"Appended {len(new)} rows to {path}")
    else:
        df.to_csv(rule_path, index=False)
        con.to_csv(con_path, index=False)

    print(f"\nRuntime: {runtime:.1f}s  rows: rule={len(df)} contrasts={len(con)}")
    print(f"Wrote {rule_path}\nWrote {con_path}\n")

    pooled = df.groupby(["config", "policy", "eps"])["total_social_cost"].mean().unstack("eps")
    print("Pooled mean total_social_cost (mean over clusters of period-averaged cost)")
    print(pooled.round(1).to_string())

    print("\nFailed solves (count over all periods) by config x policy:")
    fails = df.groupby(["config", "policy"])["n_solve_fail"].sum().unstack("policy")
    print(fails.to_string())
    total_fail = int(df["n_solve_fail"].sum())
    print(f"Total failed solves: {total_fail}")

    print("\nMean ratio of estimated v to 0.68*true_sigma_d^2 (mean over clusters):")
    print(df.groupby(["config", "policy"])["v_ratio_mean"].mean().unstack("policy").round(3).to_string())

    audit_path = ROOT / "results" / "information_value_audit.csv"  # archived audit, never --out-dir
    if audit_path.exists() and "base" in cfgs:
        ok, arows = _assert_against_audit(df, audit_path)
        print("\nAssertions: base config vs results/information_value_audit.csv (total_social_cost, rel tol 1e-4)")
        print(arows.to_string(index=False))
        print("ASSERTIONS PASS" if ok else "ASSERTIONS FAIL")
        if not ok:
            raise AssertionError("Base-config policies do not reproduce the audit cells within 1e-4 relative")
    else:
        print("\nAssertions skipped (base config not in this run, or audit file missing)")


if __name__ == "__main__":
    main()
