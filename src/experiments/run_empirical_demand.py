#!/usr/bin/env python3
"""
Deployable variance rules under non-normal, gamma-like weekly demand.

Demand is regenerated for every cluster. The supply arrays (A_*) come from
simulate_ecosystem_trajectories exactly as in run_pooled_variance_rule.py; its demand arrays
are discarded. Two demand models are compared:

  gamma      S = m * GammaQuantile(U; shape = 1/cv_s^2, scale = cv_s^2)
  empirical  S = m * max(1 + cv_s q(U), 0.05), q = quantile function of the pooled standardised
             residuals in results/pantry_demand_residuals.csv (three sites, each standardised
             to mean 0 and sd 1, pooled, then standardised again; linear interpolation over the
             sorted values at (i - 0.5)/n)

with m = eco.mu_prior, cv = eco.true_sigma_d / eco.mu_prior, cv_s = cv sqrt(0.68) and
U = Phi(z), where z = chol_L @ standard_normal(N) has the spatial correlation of
simulate_ecosystem_trajectories (0.55 exp(-d/8) + 0.45 I, jitter 1e-6), normalised to unit
variance. Realised demand D given S is Gamma with mean S and variance
kappa (cv_s m)^2 S / m, kappa = 0.32/0.68, so E[D | S] = S and var(D) = true_sigma_d^2 for the
gamma model.

Config gamma_drift: the per-tract mean moves over the M + N_EVAL weeks,
m_t = m exp(w_t - Var(w_t)/2), with w_t a Gaussian random walk (step sd 0.03, w_0 = 0),
independent across tracts and common to both commodities. Policies still use the initial
public baseline.

Direct release (direct_b25 and dshrunk_b*, static_direct): from the first M weeks (M even),
J = M/2 disjoint pairs; A = mean_j |S_{2j} - S_{2j-1}| (1-indexed) per tract and commodity;
q = 2/M; K = (4/pi)(1 + (pi/2 - 1)/J); the remaining formulas are those of the pooled rule.

Observation noise, supply cap, solver flags, public baselines, misspecification, heterogeneity,
history windows, seeds, evaluation horizon and bootstrap are those of run_pooled_variance_rule.py
and run_information_value_audit.py. The DP streams use the same seed and draw order as
run_pooled_variance_rule.py (z_demand, then z_donor).

Policies: static_nominal, plugin, shrunk, calibrated (as in run_pooled_variance_rule.py),
direct_b25 and dshrunk_b10/b25/b50 (direct privacy-budget split), static_direct, and
static_oracle (het configs only).

Release frequency (wshrunk_b25, wshrunk_b50, weekly_b25): the same pair statistic A, released after every
block of two weeks (B = 2) with per-block noise (2/B)^2 n/b; the M/2 block noises average to one draw with
variance 2 n/(b M), so w2 = 2 n/(b M) in _release_v. Weekly reports use share 1 - b as for dshrunk. The
shrunk (wshrunk) and raw (weekly) variances are formed as for dshrunk_b25 and direct_b25.

Configs: gamma_{base, M52, random_misspec, bias_minus25, het100, drift};
         empirical_{base, M52, het100}.

Sensitivity suite (--suite sensitivity), M = 16, true observable share frac and AR(1) coefficient phi
of the spatial normals per commodity (z_t = phi z_{t-1} + sqrt(1 - phi^2) e_t, z_0 = e_0):
  gamma_f40 (frac .40), gamma_f55 (.55), gamma_f85 (.85), gamma_ar30 (phi .3), gamma_ar60 (phi .6),
  gamma_f40ar60 (both), empirical_ar30, gamma_het100ar30 (het100 with phi .3).
Total variance is fixed; the policies keep 0.47. shrunk_k and dshrunk_b25_k (frac != .68 only) use
the same signal variance as shrunk and dshrunk_b25 with the true ratio (1 - frac)/frac in the ambiguity.

Outputs (results/):
  empirical_demand_rule.csv        one row per (config, region, seed, eps, policy), period-averaged;
                                   each config is appended as soon as all of its clusters finish
  empirical_demand_contrasts.csv   paired cluster-level contrasts (n=40) with 95% cluster bootstrap CIs
                                   (diff = minuend - subtrahend in total_social_cost)
  demand_sensitivity_rule.csv, demand_sensitivity_contrasts.csv   the same for --suite sensitivity

--checks prints the demand-model diagnostics over a long sample and the direct-release
variance estimates with and without DP noise; no outputs are written.
--resume keeps configs already present in the rule CSV and runs only the missing ones.
--policies P1,P2 reruns only those policies for the suite's configs and replaces their rows in the
existing rule CSV (all other rows stay byte-identical); the contrasts are then rebuilt.
"""

from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import argparse
import csv
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import ndtr

from src.models.pperm_dro import (
    CostGovernanceParams,
    load_regional_ecosystem,
    simulate_ecosystem_trajectories,
    compute_predictive_moments,
    sigma_rdp_gaussian,
    haversine_matrix,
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
from src.experiments.run_pooled_variance_rule import (
    CONFIGS,
    C2_START,
    C2_FLOOR,
    N_ITER,
    V_FLOOR,
    _public_baseline,
    _het_ecosystem,
    _solve_checked,
    _signal_policy,
    _pooled_c2,
    _shrunk_v,
)

FRAC_OBS = 0.68                       # share of total variance observable before dispatch
FRAC_UNOBS = 0.32                     # unobservable share, written as a literal so that 0.68 reproduces the stored runs bitwise
KAPPA = FRAC_UNOBS / FRAC_OBS         # realised-demand Gamma dispersion factor (true ratio (1 - frac)/frac)
POLICY_KAPPA = 0.47                   # ambiguity dispersion used by every deployable policy (fixed)
DEMAND_SEED_BASE = 660000             # dedicated rng stream for the demand model
DRIFT_SEED_BASE = 550000              # dedicated rng stream for the drifting mean
DRIFT_STEP_SD = 0.03                  # sd of the weekly log-mean random-walk step
RESID_PATH = ROOT / "results" / "pantry_demand_residuals.csv"
CHECK_PERIODS = 4000                  # long-sample length for --checks
CHECK_TOL = 0.03                      # gamma variance-ratio tolerance in --checks
RELEASE_Z2_BASE = 770000              # dedicated rng stream for the release noise z2

# direct privacy-budget split: release share b; weekly-report share is 1 - b
DIRECT_B_SHARES = {10: 0.10, 25: 0.25, 50: 0.50}
RELEASE_B = (0.10, 0.25, 0.50, 1.0)   # b = 1.0 is the static_direct release
PAIR_BLOCK = 2                        # weeks per block release of the pair statistic
PAIR_B_SHARES = {25: 0.25, 50: 0.50}  # release share b for wshrunk_b* and weekly_b25

EXTRA_CONFIGS = {"drift": (16, 1.0, False, None)}   # (M, multiplier, misspec, het); drifting mean
DEMAND_MODELS = ("gamma", "empirical")
GAMMA_CONFIGS = ("base", "M52", "random_misspec", "bias_minus25", "het100", "drift")
EMPIRICAL_CONFIGS = ("base", "M52", "het100")
CONFIG_RUNS = [f"gamma_{c}" for c in GAMMA_CONFIGS] + [f"empirical_{c}" for c in EMPIRICAL_CONFIGS]
POLICIES = [
    "static_nominal", "plugin", "shrunk", "calibrated",
    "direct_b25", "dshrunk_b10", "dshrunk_b25", "dshrunk_b50", "static_direct",
    "wshrunk_b25", "wshrunk_b50", "weekly_b25",
]
NEW_POLICIES = ["wshrunk_b25", "wshrunk_b50", "weekly_b25"]
POLICIES_HET = POLICIES + ["static_oracle"]
CONTRAST_REFS = ["shrunk", "static_nominal", "plugin", "calibrated"]
CONTRAST_DIRECT = ["dshrunk_b10", "dshrunk_b25", "dshrunk_b50", "direct_b25", "static_direct"]
CONTRAST_NEW_REFS = ["shrunk", "static_nominal", "calibrated"]
CONTRAST_NEW_PAIRS = [
    ("wshrunk_b25", "dshrunk_b25"), ("wshrunk_b50", "dshrunk_b25"),
    ("wshrunk_b25", "static_direct"), ("wshrunk_b50", "static_direct"),
]
RULE_COLS = ["region", "seed", "config", "eps", "policy"] + METRIC_COLS + ["n_periods", "v_ratio_mean", "n_solve_fail"]

# Sensitivity suite. name: (M, het scale, frac, unobs, phi, public baseline config).
# Demand setting per run is given by the config name: gamma_<name> or empirical_<name>.
SENS_SPECS = {
    "f40": (16, None, 0.40, 0.60, 0.0, "base"),
    "f55": (16, None, 0.55, 0.45, 0.0, "base"),
    "f85": (16, None, 0.85, 0.15, 0.0, "base"),
    "ar30": (16, None, FRAC_OBS, FRAC_UNOBS, 0.3, "base"),
    "ar60": (16, None, FRAC_OBS, FRAC_UNOBS, 0.6, "base"),
    "f40ar60": (16, None, 0.40, 0.60, 0.6, "base"),
    "het100ar30": (16, 1.0, FRAC_OBS, FRAC_UNOBS, 0.3, "het100"),
}
SENS_RUNS = [
    "gamma_f40", "gamma_f55", "gamma_f85", "gamma_ar30", "gamma_ar60", "gamma_f40ar60",
    "empirical_ar30", "gamma_het100ar30",
]
SENS_POLICIES = ["static_nominal", "plugin", "shrunk", "calibrated", "dshrunk_b10", "dshrunk_b25", "static_direct",
                 "wshrunk_b25", "wshrunk_b50", "weekly_b25"]
SENS_KAPPA_POLICIES = ["shrunk_k", "dshrunk_b25_k"]   # same v as shrunk / dshrunk_b25, true ratio in the ambiguity
SENS_EXTRA_CONTRASTS = [
    ("shrunk-calibrated", "shrunk", "calibrated"),
    ("shrunk-shrunk_k", "shrunk", "shrunk_k"),
    ("dshrunk_b25-dshrunk_b25_k", "dshrunk_b25", "dshrunk_b25_k"),
    ("shrunk_k-static_nominal", "shrunk_k", "static_nominal"),
    ("dshrunk_b25_k-static_nominal", "dshrunk_b25_k", "static_nominal"),
]
RULE_SENS = "demand_sensitivity_rule.csv"
CONTRASTS_SENS = "demand_sensitivity_contrasts.csv"


def _cfg(cfg_name: str):
    return CONFIGS[cfg_name] if cfg_name in CONFIGS else EXTRA_CONFIGS[cfg_name]


def _settings(cfg_name: str):
    """(M, het scale, frac, unobs, phi, public baseline config) for a config name."""
    if cfg_name in SENS_SPECS:
        return SENS_SPECS[cfg_name]
    M, _, _, het_s = _cfg(cfg_name)
    pub = "base" if cfg_name == "drift" else cfg_name  # drift keeps the initial public baseline
    return (M, het_s, FRAC_OBS, FRAC_UNOBS, 0.0, pub)


def _policies_for(cfg_name: str) -> list[str]:
    """Policies run for a config (order fixed; the sensitivity suite has its own list)."""
    M, het_s, frac, _, _, _ = _settings(cfg_name)
    if cfg_name in SENS_SPECS:
        pols = list(SENS_POLICIES)
        if frac != FRAC_OBS:
            pols += SENS_KAPPA_POLICIES
    else:
        pols = list(POLICIES)
    if het_s is not None:
        pols = pols + ["static_oracle"]
    return pols


def _release_samp(c2, m, w2, K, J):
    """Sampling variance of r at a given pooled c2 (paired-difference release), under normal weeks
    with the mean and variance of A matched. The skewness of A is ignored: at J = 8 this gives 4-8%
    error when the release noise w2 is negligible, and at most 0.3% at the noise levels used here
    (w2 / (c2 m^2) above 7)."""
    c2m = c2[None, :] * m ** 2
    return (
        4.0 * w2 * K * c2m
        + (4.0 * (4.0 / np.pi) * (2.0 - 4.0 / np.pi) / J + 2.0 * (2.0 - 4.0 / np.pi) ** 2 / J ** 2) * c2m ** 2
        + 2.0 * w2 ** 2
    ) / (K ** 2 * m ** 4)


def _release_v(A, m, w2, z2, J):
    """Signal variance from one release. Returns (raw v, shrunk v), both shape (N, 2)."""
    K = (4.0 / np.pi) * (1.0 + (np.pi / 2.0 - 1.0) / J)
    Ahat = A + np.sqrt(w2) * z2
    r = (Ahat ** 2 - w2) / (K * m ** 2)
    c2 = np.full(2, C2_START)
    for _ in range(N_ITER):
        wgt = 1.0 / _release_samp(c2, m, w2, K, J)
        c2 = np.maximum((wgt * r).sum(axis=0) / wgt.sum(axis=0), C2_FLOOR)
    samp = _release_samp(c2, m, w2, K, J)
    wgt = 1.0 / samp
    T2 = np.maximum(0.0, (wgt * ((r - c2[None, :]) ** 2 - samp)).sum(axis=0) / wgt.sum(axis=0))
    a = T2[None, :] / (T2[None, :] + samp)
    v_raw = np.maximum(r, V_FLOOR) * m ** 2
    v_shr = np.maximum(a * r + (1.0 - a) * c2[None, :], V_FLOOR) * m ** 2
    return v_raw, v_shr


def _pair_abs_dev(S_hist: np.ndarray) -> np.ndarray:
    """A = mean over J = M/2 disjoint pairs of |S_{2j} - S_{2j-1}| (1-indexed), shape (N, 2)."""
    M = S_hist.shape[0]
    assert M % 2 == 0, "paired release needs an even history window"
    return np.mean(np.abs(S_hist[1::2] - S_hist[0::2]), axis=0)


def _signal_policy_k(Y_t, m, n2, v, M, kappa):
    """_signal_policy of run_pooled_variance_rule with the ambiguity dispersion kappa in place of 0.47."""
    gamma = v / (v + n2[None, :])
    mu_hat = np.maximum(gamma * Y_t + (1.0 - gamma) * m, 1.0)
    amb = v * n2[None, :] / (v + n2[None, :]) + kappa * v * (1.0 + 1.0 / M)
    return mu_hat, amb


def _spatial_factor(eco):
    """Cholesky factor of the tract correlation (as in simulate_ecosystem_trajectories) and its unit-variance scale."""
    H, N = eco.dist_hi.shape
    coords = eco.tracts_df[["INTPTLAT", "INTPTLONG"]].to_numpy()
    d_nn = haversine_matrix(coords[:, 0], coords[:, 1], coords[:, 0], coords[:, 1])
    cov_corr = 0.55 * np.exp(-d_nn / 8.0) + 0.45 * np.eye(N)
    L = np.linalg.cholesky(cov_corr + 1e-6 * np.eye(N))
    unit_sd = np.sqrt(np.sum(L * L, axis=1))
    return L, unit_sd


def _empirical_sorted_residuals() -> np.ndarray:
    """Pooled standardised residuals: each site to mean 0 and sd 1, pooled, pooled again standardised."""
    r = pd.read_csv(RESID_PATH)
    parts = []
    for _, g in r.groupby("site")["relative_demand"]:
        x = g.to_numpy(dtype=float)
        parts.append((x - x.mean()) / x.std())
    pool = np.concatenate(parts)
    pool = (pool - pool.mean()) / pool.std()
    return np.sort(pool)


def _mean_path(eco, total_T: int, drift: bool, reg_idx: int, seed: int) -> np.ndarray:
    """Demand mean m_t per period, tract and commodity, shape (total_T, N, 2)."""
    mu = eco.mu_prior
    if not drift:
        return np.broadcast_to(mu, (total_T,) + mu.shape).copy()
    rng = np.random.default_rng(DRIFT_SEED_BASE + 10000 * (reg_idx + 1) + seed)
    N = mu.shape[0]
    w = np.zeros((total_T, N))
    w[1:] = np.cumsum(rng.normal(0.0, DRIFT_STEP_SD, size=(total_T - 1, N)), axis=0)
    var_w = DRIFT_STEP_SD ** 2 * np.arange(total_T)
    mult = np.exp(w - var_w[:, None] / 2.0)
    return mu[None, :, :] * mult[:, :, None]


def _generate_demand(eco, demand: str, total_T: int, rng, L, unit_sd, sorted_resid, m_path,
                     frac=FRAC_OBS, unobs=FRAC_UNOBS, phi=0.0):
    """Signal S and realised demand D, both (total_T, N, 2), and the count of empirical-floor hits.

    frac: observable share of Var(D); unobs = 1 - frac (literal); the total variance is unchanged.
    phi: AR(1) coefficient of the spatial normals per commodity, z_t = phi z_{t-1} + sqrt(1-phi^2) e_t,
         z_0 = e_0; phi = 0 gives the independent weekly normals.
    """
    cv = eco.true_sigma_d / eco.mu_prior
    cv_s = cv * np.sqrt(frac)
    kappa_true = unobs / frac             # D given S: var = ((1 - frac)/frac) (cv_s m)^2 S / m
    N = eco.mu_prior.shape[0]
    if demand == "empirical":
        n_q = len(sorted_resid)
        probs = (np.arange(n_q) + 0.5) / n_q
    elif demand != "gamma":
        raise ValueError(demand)
    sd_innov = np.sqrt(1.0 - phi ** 2)
    z_prev = [None, None]
    S = np.empty((total_T, N, 2))
    D = np.empty((total_T, N, 2))
    floor_hits = 0
    for t in range(total_T):
        for k in range(2):
            m_t = m_path[t, :, k]
            scale_d = kappa_true * cv_s[:, k] ** 2 * m_t   # Gamma scale of D given S: var = shape * scale^2 = S * scale
            e = (L @ rng.standard_normal(N)) / unit_sd
            if t == 0 or phi == 0.0:
                z = e
            else:
                z = phi * z_prev[k] + sd_innov * e
            z_prev[k] = z
            U = ndtr(z)
            if demand == "gamma":
                s = m_t * stats.gamma.ppf(U, a=1.0 / cv_s[:, k] ** 2, scale=cv_s[:, k] ** 2)
            else:
                raw = 1.0 + cv_s[:, k] * np.interp(U, probs, sorted_resid)
                floor_hits += int(np.sum(raw < 0.05))
                s = m_t * np.maximum(raw, 0.05)
            S[t, :, k] = s
            D[t, :, k] = rng.gamma(shape=s / scale_d, scale=scale_d)
    return S, D, floor_hits


def _dp_streams(eco, params, traj, eps_list, dp_seed):
    """Same draws, in the same order, as run_pooled_variance_rule._cluster, plus the demand z-draws."""
    D_sig = traj["D_signal"]
    total_T, N, _ = D_sig.shape
    H = eco.dist_hi.shape[0]
    joint_sens_demand = float(np.hypot(params.sensitivity_demand_P, params.sensitivity_demand_S))
    delta_sup_l2 = 2.0 * float(params.donor_dev_clip_radius)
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
        streams[eps] = (sig_vec, hub_dp_std, Y_rdp, G_rdp, z_demand)
    return streams


def _cluster(args):
    reg_idx, reg_id, seed, cfg_run, eps_list, pol_filter = args
    demand, cfg_name = cfg_run.split("_", 1)
    M, het_s, frac, unobs, phi, pub_cfg = _settings(cfg_name)
    kappa_true = unobs / frac
    traj_seed = 10000 * (reg_idx + 1) + seed
    dem_seed = DEMAND_SEED_BASE + 10000 * (reg_idx + 1) + seed
    dp_seed = 50000 + 10000 * (reg_idx + 1) + seed
    params = CostGovernanceParams(
        cantelli_scale=1.0, naive_var_mult=1.0, donor_dev_clip_radius=15.0, history_window=M,
    )
    eco = load_regional_ecosystem(reg_id)
    orig_var = eco.true_sigma_d ** 2  # public nominal benchmark (static_nominal), never changed
    if het_s is not None:
        eco, _ = _het_ecosystem(eco, het_s, reg_idx, seed)

    sim = simulate_ecosystem_trajectories(eco, params, n_eval_periods=N_EVAL, shock_severity=1.0, seed=traj_seed)
    total_T = M + N_EVAL
    assert sim["A_total_true"].shape[0] == total_T
    L, unit_sd = _spatial_factor(eco)
    sorted_resid = _empirical_sorted_residuals() if demand == "empirical" else None
    m_path = _mean_path(eco, total_T, cfg_name == "drift", reg_idx, seed)
    S, D_real, _ = _generate_demand(
        eco, demand, total_T, np.random.default_rng(dem_seed), L, unit_sd, sorted_resid, m_path,
        frac=frac, unobs=unobs, phi=phi,
    )
    traj = {
        "D_signal": S,
        "D_realized": D_real,
        "A_donor_true": sim["A_donor_true"],
        "A_donor_clipped": sim["A_donor_clipped"],
        "A_total_true": sim["A_total_true"],
    }
    A_tot = traj["A_total_true"]
    D_sig = traj["D_signal"]
    assert D_sig.shape[0] == total_T

    streams = _dp_streams(eco, params, traj, eps_list, dp_seed)

    m = _public_baseline(eco, pub_cfg, reg_idx, seed)
    true_var = eco.true_sigma_d ** 2  # current true ecosystem (equals orig_var outside het configs)
    pols = _policies_for(cfg_name)
    if pol_filter is not None:
        missing = [p for p in pol_filter if p not in pols]
        if missing:
            raise ValueError(f"{cfg_run} does not run {missing}")
        pols = [p for p in pols if p in pol_filter]
    v_oracle_ref = frac * true_var  # true observable variance (frac = 0.68 in the original configs)

    # direct releases: one per (eps, b), from the true signal over the first M weeks only
    J = M // 2
    A_dev = _pair_abs_dev(D_sig[:M])  # (N, 2)
    q = 2.0 / M
    z2 = np.random.default_rng(RELEASE_Z2_BASE + 10000 * (reg_idx + 1) + seed).standard_normal(size=A_dev.shape)
    releases = {}
    for eps in eps_list:
        n2_rel = streams[eps][0] ** 2
        for b in RELEASE_B:
            w2 = q ** 2 * n2_rel / b
            releases[(eps, b)] = _release_v(A_dev, m, w2, z2, J)

    # block releases every PAIR_BLOCK weeks: average of M/B block noises (variance (2/B)^2 n/b each) is one
    # draw with variance 4 n/(b B M); the same z2 keeps the comparison with the direct releases paired
    pair_releases = {}
    for eps in eps_list:
        n2_rel = streams[eps][0] ** 2
        for b in PAIR_B_SHARES.values():
            w2 = 4.0 * n2_rel / (b * PAIR_BLOCK * M)
            pair_releases[(eps, b)] = _release_v(A_dev, m, w2, z2, J)

    metrics_acc: dict[tuple[float, str], list[dict]] = {}
    vratio_acc: dict[tuple[float, str], list[float]] = {}
    fail_acc: dict[tuple[float, str], int] = {}

    for t in range(M, total_T):
        D_t, A_t = D_real[t], A_tot[t]
        hist = slice(t - M, t)
        for eps in eps_list:
            sig_vec, hub_dp_std, Y_rdp, G_rdp, z_demand = streams[eps]
            n2 = sig_vec ** 2
            Yh, Yt = Y_rdp[hist], Y_rdp[t]

            # shared with the audit: eb hub supply cap = TEFAP + donor empirical-Bayes estimate
            mom = compute_predictive_moments(
                eco, params, Yh, Yt, G_rdp[hist], G_rdp[t], sig_vec, hub_dp_std,
            )
            supply_eb = eco.hub_tefap + mom["donor_eb"]

            # pooled-report variance estimators (history only, plus Y_t for the posterior mean)
            s2 = np.var(Yh, axis=0, ddof=1)
            r = (s2 - n2[None, :]) / m ** 2
            c2 = _pooled_c2(r, m, n2)
            v_shr = _shrunk_v(r, m, n2, c2, M)
            v_plug = np.maximum(s2 - n2[None, :], (0.10 * m) ** 2)

            mu_plug, amb_plug = _signal_policy(Yt, m, n2, v_plug, M)
            mu_shr, amb_shr = _signal_policy(Yt, m, n2, v_shr, M)

            gamma_c = v_oracle_ref / (v_oracle_ref + n2[None, :])
            mu_cal = np.maximum(gamma_c * Yt + (1.0 - gamma_c) * m, 1.0)
            amb_cal = v_oracle_ref * n2[None, :] / (v_oracle_ref + n2[None, :]) + unobs * true_var
            mu_shk, amb_shk = _signal_policy_k(Yt, m, n2, v_shr, M, kappa_true)

            spec = {
                "static_nominal": (m, orig_var, orig_var),
                "plugin": (mu_plug, amb_plug, v_plug),
                "shrunk": (mu_shr, amb_shr, v_shr),
                "shrunk_k": (mu_shk, amb_shk, v_shr),          # sensitivity suite: true ratio in the ambiguity
                "calibrated": (mu_cal, amb_cal, v_oracle_ref),
                "static_oracle": (m, true_var, true_var),  # het configs only: current (true) volatility
            }

            # direct privacy-budget split: weekly reports at share 1 - b, release at share b
            for pct, b_rel in DIRECT_B_SHARES.items():
                n2_b = n2 / (1.0 - b_rel)
                Yt_b = D_sig[t] + z_demand[t] * np.sqrt(n2_b)[None, :]
                v_raw, v_rel_shr = releases[(eps, b_rel)]
                mu_r, amb_r = _signal_policy(Yt_b, m, n2_b, v_raw, M)
                mu_s, amb_s = _signal_policy(Yt_b, m, n2_b, v_rel_shr, M)
                if pct == 25:
                    spec["direct_b25"] = (mu_r, amb_r, v_raw)
                    mu_sk, amb_sk = _signal_policy_k(Yt_b, m, n2_b, v_rel_shr, M, kappa_true)
                    spec["dshrunk_b25_k"] = (mu_sk, amb_sk, v_rel_shr)
                spec[f"dshrunk_b{pct}"] = (mu_s, amb_s, v_rel_shr)
            _, v_sd = releases[(eps, 1.0)]
            spec["static_direct"] = (m, v_sd * (1.0 + 0.47 * (1.0 + 1.0 / M)), v_sd)

            # block release of the pair statistic: weekly reports at share 1 - b, release at share b
            for pct, b_rel in PAIR_B_SHARES.items():
                n2_b = n2 / (1.0 - b_rel)
                Yt_b = D_sig[t] + z_demand[t] * np.sqrt(n2_b)[None, :]
                v_raw, v_rel_shr = pair_releases[(eps, b_rel)]
                mu_r, amb_r = _signal_policy(Yt_b, m, n2_b, v_raw, M)
                mu_s, amb_s = _signal_policy(Yt_b, m, n2_b, v_rel_shr, M)
                if pct == 25:
                    spec["weekly_b25"] = (mu_r, amb_r, v_raw)
                spec[f"wshrunk_b{pct}"] = (mu_s, amb_s, v_rel_shr)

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
        row = {"region": reg_id, "seed": seed, "config": cfg_run, "eps": eps, "policy": pol}
        row.update({k: float(avg[k]) for k in METRIC_COLS})
        row["n_periods"] = len(per_period)
        row["v_ratio_mean"] = float(np.mean(vratio_acc[(eps, pol)]))
        row["n_solve_fail"] = int(fail_acc[(eps, pol)])
        rows.append(row)
    return rows


def _contrast_specs(cols, extra: bool = False) -> list[tuple[str, str, str]]:
    """Contrasts whose two policies are both among cols (the policies this config runs)."""
    specs = [
        ("shrunk-plugin", "shrunk", "plugin"),
        ("shrunk-static_nominal", "shrunk", "static_nominal"),
        ("plugin-static_nominal", "plugin", "static_nominal"),
    ]
    for p in CONTRAST_DIRECT:
        for ref in CONTRAST_REFS:
            specs.append((f"{p}-{ref}", p, ref))
    for pct in DIRECT_B_SHARES:
        specs.append((f"dshrunk_b{pct}-static_direct", f"dshrunk_b{pct}", "static_direct"))
    if "static_oracle" in cols:
        for p in ["shrunk"] + [f"dshrunk_b{pct}" for pct in DIRECT_B_SHARES] + ["static_direct"]:
            specs.append((f"{p}-static_oracle", p, "static_oracle"))
    for p in NEW_POLICIES:
        for ref in CONTRAST_NEW_REFS:
            specs.append((f"{p}-{ref}", p, ref))
    for a, b in CONTRAST_NEW_PAIRS:
        specs.append((f"{a}-{b}", a, b))
    if extra:
        specs += SENS_EXTRA_CONTRASTS
    specs = [s for s in specs if s[1] in cols and s[2] in cols]
    labels = [s[0] for s in specs]
    assert len(labels) == len(set(labels)), "duplicate contrast rows"
    return specs


def _build_contrasts(df: pd.DataFrame, extra: bool = False) -> pd.DataFrame:
    out = []
    for (cfg, eps), sub in df.groupby(["config", "eps"]):
        piv = sub.pivot(index=["region", "seed"], columns="policy", values="total_social_cost").sort_index()
        n = len(piv)
        regions = piv.index.get_level_values("region")
        for label, a, b in _contrast_specs(set(piv.columns), extra):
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


def _mean_corr(X: np.ndarray, Y: np.ndarray) -> float:
    Xc = X - X.mean(axis=0)
    Yc = Y - Y.mean(axis=0)
    c = (Xc * Yc).sum(axis=0) / np.sqrt((Xc ** 2).sum(axis=0) * (Yc ** 2).sum(axis=0))
    return float(np.mean(c))


def _run_checks() -> None:
    reg_idx, reg_id, seed = 0, REGIONS[0], SEEDS_DEFAULT[0]
    M = CONFIGS["base"][0]
    params = CostGovernanceParams(
        cantelli_scale=1.0, naive_var_mult=1.0, donor_dev_clip_radius=15.0, history_window=M,
    )
    eco = load_regional_ecosystem(reg_id)
    sim = simulate_ecosystem_trajectories(
        eco, params, n_eval_periods=CHECK_PERIODS - M, shock_severity=1.0, seed=10000 * (reg_idx + 1) + seed,
    )
    total_T = sim["A_total_true"].shape[0]
    assert total_T == CHECK_PERIODS
    L, unit_sd = _spatial_factor(eco)
    resid = _empirical_sorted_residuals()
    m = eco.mu_prior
    tv = eco.true_sigma_d ** 2
    N = m.shape[0]
    dem_seed = DEMAND_SEED_BASE + 10000 * (reg_idx + 1) + seed
    joint_sens = float(np.hypot(params.sensitivity_demand_P, params.sensitivity_demand_S))
    q = 2.0 / M
    J = M // 2
    m_path = _mean_path(eco, total_T, False, reg_idx, seed)

    print(f"CHECKS  region={reg_id}  periods={total_T}  tracts={N}  (ratios averaged over tracts and commodities)")
    gamma_fail = []
    for demand in DEMAND_MODELS:
        S, D, hits = _generate_demand(
            eco, demand, total_T, np.random.default_rng(dem_seed), L, unit_sd,
            resid if demand == "empirical" else None, m_path,
        )
        mean_ratio = float((S.mean(axis=0) / m).mean())
        var_S = float((S.var(axis=0, ddof=1) / (FRAC_OBS * tv)).mean())
        var_D = float((D.var(axis=0, ddof=1) / tv).mean())
        corr = _mean_corr(D - S, S)
        skew_S = float(np.mean(stats.skew(S, axis=0)))
        skew_D = float(np.mean(stats.skew(D, axis=0)))
        print(f"\n[{demand}]")
        print(f"  mean(S)/m                 {mean_ratio:.4f}")
        print(f"  var(S)/(0.68 true_var)    {var_S:.4f}")
        print(f"  var(D)/true_var           {var_D:.4f}")
        print(f"  corr(D-S, S)              {corr:.4f}")
        print(f"  min(D)                    {float(D.min()):.4f}")
        print(f"  skewness S / D            {skew_S:.4f} / {skew_D:.4f}")
        if demand == "empirical":
            print(f"  empirical floor hit rate  {hits / (total_T * N * 2):.6f}  ({hits} of {total_T * N * 2})")
        if demand == "gamma" and (abs(var_S - 1) > CHECK_TOL or abs(var_D - 1) > CHECK_TOL):
            gamma_fail.append(f"var(S) ratio {var_S:.4f}, var(D) ratio {var_D:.4f}")

        # direct-release variance estimates (paired release), averaged over 16-week windows of this sample
        windows = total_T // M
        print(f"  direct estimates, mean of v_hat/(0.68 true_var) over {windows} windows (raw / shrunk):")
        for eps in EPS_DEFAULT:
            n2 = sigma_rdp_gaussian(joint_sens, eps, params.delta_dp, params.n_subweekly_queries) ** 2
            parts = []
            for b in (0.25, 1.0):
                for dp in (True, False):
                    zr = np.random.default_rng(RELEASE_Z2_BASE + 1000 * int(eps * 100) + int(b * 100) + int(dp))
                    rr, rs = [], []
                    for w in range(windows):
                        A = _pair_abs_dev(S[w * M:(w + 1) * M])
                        w2 = q ** 2 * n2 / b if dp else np.zeros(2)
                        vr, vs = _release_v(A, m, w2, zr.standard_normal((N, 2)), J)
                        rr.append(float(np.mean(vr / (FRAC_OBS * tv))))
                        rs.append(float(np.mean(vs / (FRAC_OBS * tv))))
                    tag = f"b={b:.2f} {'DP' if dp else 'noDP'}"
                    parts.append(f"{tag}: {np.mean(rr):.3f}/{np.mean(rs):.3f}")
            print(f"    eps={eps:<5} " + "   ".join(parts))

    if gamma_fail:
        raise AssertionError("gamma variance ratios off by more than 3%: " + "; ".join(gamma_fail))
    print("\nCHECK PASS: gamma var(S) and var(D) within 3% of their targets")


def _write_config_chunk(rows: list[dict], path: Path) -> int:
    """Append one finished config to the rule CSV (header written when the file is new)."""
    chunk = pd.DataFrame(rows).sort_values(["config", "region", "seed", "eps", "policy"])[RULE_COLS]
    chunk.to_csv(path, mode="a", header=not path.exists(), index=False)
    return len(chunk)


def _replace_policy_rows(path: Path, rows: list[dict], policies: set[str], configs: set[str]) -> int:
    """Replace the rule-CSV rows of (config in configs, policy in policies) by rows.

    Every other line is kept as the same bytes. Each rerun config keeps its block position and its rows
    are sorted by (region, seed, eps, policy), the order the writer already uses.
    """
    new = pd.DataFrame(rows)[RULE_COLS].sort_values(["config", "region", "seed", "eps", "policy"]).reset_index(drop=True)
    new_text = new.to_csv(index=False, header=False).splitlines()
    assert len(new_text) == len(new)
    with path.open("r", newline="") as fh:
        lines = fh.read().splitlines(keepends=True)
    if lines[0].rstrip("\r\n") != ",".join(RULE_COLS):
        raise ValueError(f"header mismatch in {path}")
    if not lines[-1].endswith("\n"):
        raise ValueError(f"{path} does not end with a newline")
    blocks: dict[str, list[tuple[tuple, str]]] = {}
    for line in lines[1:]:
        f = next(csv.reader([line]))
        blocks.setdefault(f[2], []).append(((f[0], int(f[1]), float(f[3]), f[4]), line))
    for cfg in configs:
        blocks.setdefault(cfg, [])
    n_added = 0
    for cfg in list(blocks):
        if cfg not in configs:
            continue
        kept = [(k, ln) for k, ln in blocks[cfg] if k[3] not in policies]
        added = [
            ((row.region, int(row.seed), float(row.eps), row.policy), new_text[i])
            for i, row in new[new["config"] == cfg].iterrows()
        ]
        dropped = {k for k, _ in blocks[cfg] if k[3] in policies}
        if dropped - {k for k, _ in added}:
            raise ValueError(f"partial rerun would delete existing rows of {cfg}")
        items = sorted(kept + added, key=lambda kl: kl[0])
        keys = [k for k, _ in items]
        if len(keys) != len(set(keys)):
            raise ValueError(f"duplicate rule rows for {cfg}")
        blocks[cfg] = items
        n_added += len(added)
    out = [lines[0]]
    for items in blocks.values():
        for _, ln in items:
            out.append(ln if ln.endswith("\n") else ln + "\n")
    with path.open("w", newline="") as fh:
        fh.write("".join(out))
    return n_added


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--regions", default=",".join(REGIONS))
    ap.add_argument("--seeds", default=",".join(str(s) for s in SEEDS_DEFAULT))
    ap.add_argument("--eps", default=",".join(str(e) for e in EPS_DEFAULT))
    ap.add_argument("--suite", choices=["original", "sensitivity"], default="original",
                    help="original: nine configs -> empirical_demand_*.csv; sensitivity: demand-sensitivity configs "
                         "-> demand_sensitivity_*.csv")
    ap.add_argument("--configs", default=None,
                    help="comma-separated config runs (default: the suite's configs)")
    ap.add_argument("--policies", default=None,
                    help="run only these policies and replace their rows in the existing rule CSV (other rows kept "
                         "byte-identical), then rebuild the contrasts")
    ap.add_argument("--out-dir", default=str(ROOT / "results"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--checks", action="store_true",
                    help="print demand-model and direct-estimate diagnostics over a long sample; no outputs written")
    ap.add_argument("--resume", action="store_true",
                    help="keep configs already complete in the rule CSV and run only the missing ones")
    ap.add_argument("--contrasts-only", action="store_true",
                    help="rebuild the suite's contrasts CSV from its rule CSV; no simulation")
    args = ap.parse_args()

    if args.checks:
        _run_checks()
        return

    sensitivity = args.suite == "sensitivity"
    out_dir = Path(args.out_dir)
    rule_path = out_dir / (RULE_SENS if sensitivity else "empirical_demand_rule.csv")
    con_path = out_dir / (CONTRASTS_SENS if sensitivity else "empirical_demand_contrasts.csv")
    if sensitivity:
        # the kappa policies must reduce to the deployable ones at 0.47 (bitwise)
        _probe = np.array([[0.3, 0.7]])
        _n2 = np.array([0.2, 0.4])
        _a = _signal_policy_k(_probe, 1.0, _n2, np.array([[0.05, 0.09]]), 16, POLICY_KAPPA)
        _b = _signal_policy(_probe, 1.0, _n2, np.array([[0.05, 0.09]]), 16)
        assert all(np.array_equal(x, y) for x, y in zip(_a, _b)), "_signal_policy_k(0.47) != _signal_policy"

    if args.contrasts_only:
        df = pd.read_csv(rule_path).sort_values(
            ["config", "region", "seed", "eps", "policy"]).reset_index(drop=True)
        con = _build_contrasts(df, extra=sensitivity)
        con.to_csv(con_path, index=False)
        print(f"Wrote {con_path}  rows={len(con)}")
        return

    regions = [r.strip() for r in args.regions.split(",") if r.strip()]
    seeds = [int(s) for s in args.seeds.split(",")]
    eps_list = [float(e) for e in args.eps.split(",")]
    default_cfgs = SENS_RUNS if sensitivity else CONFIG_RUNS
    cfgs = [c.strip() for c in (args.configs or ",".join(default_cfgs)).split(",") if c.strip()]
    pol_filter = None if args.policies is None else tuple(p.strip() for p in args.policies.split(",") if p.strip())
    for c in cfgs:
        demand, cfg_name = c.split("_", 1)
        if demand not in DEMAND_MODELS or (cfg_name not in CONFIGS and cfg_name not in EXTRA_CONFIGS
                                           and cfg_name not in SENS_SPECS):
            raise ValueError(c)
        if sensitivity != (cfg_name in SENS_SPECS):
            raise ValueError(f"{c} is not in the {args.suite} suite")
        if pol_filter is not None:
            missing = [p for p in pol_filter if p not in _policies_for(cfg_name)]
            if missing:
                raise ValueError(f"{c} does not run {missing}")
    out_dir.mkdir(parents=True, exist_ok=True)

    done_cfgs: set[str] = set()
    if pol_filter is not None:
        if not rule_path.exists():
            raise FileNotFoundError(f"--policies replaces rows in an existing file: {rule_path}")
        if args.resume:
            raise ValueError("--policies and --resume are not combined")
        print(f"Policy rerun: {list(pol_filter)} for {cfgs}", flush=True)
    elif args.resume and rule_path.exists():
        existing = pd.read_csv(rule_path)
        clusters = existing[["config", "region", "seed"]].drop_duplicates().groupby("config").size()
        done_cfgs = {c for c, n in clusters.items() if n >= len(regions) * len(seeds)}
        print(f"Resume: keeping {sorted(done_cfgs)}", flush=True)
    elif rule_path.exists():
        rule_path.unlink()

    run_cfgs = [c for c in cfgs if c not in done_cfgs]
    tasks = [(REGIONS.index(r), r, s, c, eps_list, pol_filter) for c in run_cfgs for r in regions for s in seeds]
    per_cfg = len(regions) * len(seeds)
    print(f"Clusters: {len(tasks)}  configs: {run_cfgs}  eps: {eps_list}  workers: {args.workers}", flush=True)

    t0 = time.perf_counter()
    rows_by: dict[str, list[dict]] = {c: [] for c in run_cfgs}
    seen: dict[str, int] = {c: 0 for c in run_cfgs}
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        fut_cfg = {ex.submit(_cluster, t): t[3] for t in tasks}
        for i, fut in enumerate(as_completed(fut_cfg), 1):
            cfg = fut_cfg[fut]
            rows_by[cfg].extend(fut.result())
            seen[cfg] += 1
            print(f"  completed {i}/{len(tasks)} clusters ({time.perf_counter() - t0:.1f}s)", flush=True)
            if seen[cfg] == per_cfg and pol_filter is None:
                n_written = _write_config_chunk(rows_by[cfg], rule_path)
                print(f"  wrote config {cfg}: {n_written} rule rows to {rule_path}", flush=True)
    runtime = time.perf_counter() - t0

    if pol_filter is not None:
        new_rows = [r for c in run_cfgs for r in rows_by[c]]
        n_new = _replace_policy_rows(rule_path, new_rows, set(pol_filter), set(run_cfgs))
        print(f"  replaced rows for {list(pol_filter)} in {len(run_cfgs)} configs: {n_new} new rule rows",
              flush=True)

    df = pd.read_csv(rule_path).sort_values(["config", "region", "seed", "eps", "policy"]).reset_index(drop=True)
    con = _build_contrasts(df, extra=sensitivity)
    con.to_csv(con_path, index=False)

    print(f"\nRuntime: {runtime:.1f}s  rows: rule={len(df)} contrasts={len(con)}")
    print(f"Wrote {rule_path}\nWrote {con_path}\n")

    pooled = df.groupby(["config", "policy", "eps"])["total_social_cost"].mean().unstack("eps")
    print("Mean total_social_cost (mean over clusters of period-averaged cost)")
    print(pooled.round(1).to_string())

    print("\nFailed solves (count over all periods) by config x policy:")
    fails = df.groupby(["config", "policy"])["n_solve_fail"].sum().unstack("policy")
    print(fails.to_string())
    print(f"Total failed solves: {int(df['n_solve_fail'].sum())}")

    print("\nMean ratio of estimated v to 0.68*true_sigma_d^2 (mean over clusters):")
    print(df.groupby(["config", "policy"])["v_ratio_mean"].mean().unstack("policy").round(3).to_string())


if __name__ == "__main__":
    main()
