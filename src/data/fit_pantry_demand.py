#!/usr/bin/env python3
"""
Shape of observed food-pantry demand.

1. Each observation is divided by the mean of its neighbours in calendar time (13 weeks, the
   observation itself left out; 9 for the short Mesa series; 7 months for Virginia after removing
   the common monthly factor). Zero counts are treated as closures.
2. Normality is tested with a parametric bootstrap that passes simulated normal demand through
   the same detrending, because detrending alone creates some skewness.
3. Consecutive differences d are used for the shape constant chi = E d^2 / (E|d|)^2. It equals
   pi/2 for normal demand; shape_ratio = (pi/2)/chi.
4. conversion_ratio is the variance inferred from detrended consecutive differences under
   independent normal weeks, divided by the detrended variance. It reflects both the shape and
   the correlation of consecutive weeks.
5. results/pantry_demand_normality.csv repeats the bootstrap for other windows and for a null
   whose noise has a constant standard deviation around the observed local level.

Writes results/pantry_demand_fit.csv, results/pantry_demand_virginia.csv and
results/pantry_demand_residuals.csv (relative demand, mean one, used by the simulation).
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "processed" / "pantry_demand"
FAMILIES = {
    "normal": (stats.norm, {}), "gamma": (stats.gamma, {"floc": 0}),
    "lognormal": (stats.lognorm, {"floc": 0}), "weibull": (stats.weibull_min, {"floc": 0}),
    "laplace": (stats.laplace, {}),
}
HOLIDAY = {"mesa_az": [2778, 2441]}  # weeks before Thanksgiving and Christmas 2020
N_BOOT = 2000


def relative_demand(z, window):
    """z is on calendar positions with NaN for closed weeks."""
    z = pd.Series(np.asarray(z, float))
    roll = z.rolling(window, center=True, min_periods=window // 2 + 1)
    r = z / ((roll.sum() - z.fillna(0)) / (roll.count() - 1))
    return r / r.mean()


def shape_ratio(z):
    d = np.diff(np.asarray(z, float))
    d = d[~np.isnan(d)]
    return float(np.pi / 2 * np.abs(d).mean() ** 2 / (d**2).mean()), len(d)


def conversion_ratio(r):
    d = np.diff(np.asarray(r, float))
    return float(np.pi / 4 * np.nanmean(np.abs(d)) ** 2 / np.nanvar(np.asarray(r, float)))


def bootstrap_p(z, window, seed=0, additive=False, n_boot=N_BOOT):
    """Share of simulated normal series whose Shapiro statistic is at most the observed one."""
    r = relative_demand(z, window)
    obs, cv, rng = stats.shapiro(r.dropna())[0], r.std(), np.random.default_rng(seed)
    s = pd.Series(np.asarray(z, float))
    gap = s.isna().to_numpy()
    if additive:
        level = s.rolling(window, center=True, min_periods=1).mean().interpolate().to_numpy()
        sd = np.nanstd(s.to_numpy() - level)
    else:
        level, sd = np.ones(len(gap)), cv
    hits = 0
    for _ in range(n_boot):
        x = level + sd * rng.standard_normal(len(gap))
        x[gap] = np.nan
        hits += stats.shapiro(relative_demand(x, window).dropna())[0] <= obs
    return (hits + 1) / (n_boot + 1)


def describe(z, window):
    z = np.asarray(z, float)
    r = relative_demand(z, window)
    x = r.dropna()
    sr, npairs = shape_ratio(z)
    out = {"n": len(x), "closed_or_missing": int(np.isnan(z).sum()), "mean_served": np.nanmean(z),
           "cv": x.std(), "raw_cv": np.nanstd(z, ddof=1) / np.nanmean(z), "skew": stats.skew(x),
           "excess_kurtosis": stats.kurtosis(x), "autocorr_1": r.autocorr(1),
           "raw_autocorr_1": pd.Series(z).autocorr(1), "normality_p": bootstrap_p(z, window),
           "shape_ratio": sr,
           "conversion_ratio": conversion_ratio(r), "n_differences": npairs}
    for name, (dist, kw) in FAMILIES.items():
        par = dist.fit(x, **kw)
        out[f"aic_{name}"] = 2 * (len(par) - len(kw)) - 2 * dist.logpdf(x, *par).sum()
    return out, x


def main():
    weekly = pd.read_csv(DATA / "weekly_visits.csv")
    rows, resid, sens = [], [], []
    for site, g in weekly.groupby("site"):
        z = g.sort_values("index").visits.astype(float).replace(0, np.nan).to_numpy()
        w = 9 if site == "mesa_az" else 13
        d, x = describe(z, w)
        rows.append({"site": site, **d})
        resid.append(pd.DataFrame({"site": site, "relative_demand": x.to_numpy()}))
        for win in (7, 9, 13, 27):
            for add in (False, True):
                sens.append({"site": site, "window": win, "null": "additive" if add else "proportional",
                             "p": bootstrap_p(z, win, 1, add, 500)})
        if site in HOLIDAY:
            z2 = np.where(np.isin(z, HOLIDAY[site]), np.nan, z)
            rows.append({"site": site + "_no_holidays", **describe(z2, w)[0]})
    sens = pd.DataFrame(sens)
    sens.to_csv(ROOT / "results" / "pantry_demand_normality.csv", index=False)
    print(sens.pivot(index=["site", "null"], columns="window", values="p").round(3).to_string())
    fit = pd.DataFrame(rows)
    fit.to_csv(ROOT / "results" / "pantry_demand_fit.csv", index=False)
    pd.concat(resid).to_csv(ROOT / "results" / "pantry_demand_residuals.csv", index=False)

    va, out = pd.read_csv(DATA / "virginia_monthly_households.csv"), []
    va["t"] = va.year * 12 + va.month
    for src, g in va[va.households > 0].groupby("source"):
        p = g.pivot_table(index="t", columns="locality", values="households")
        p = p.loc[:, p.notna().sum() >= 26]
        p = p.div(p.div(p.median()).median(axis=1), axis=0)
        for loc in p:
            x = relative_demand(p[loc], 7).dropna()
            out.append({"source": src, "locality": loc, "n": len(x), "mean_households": p[loc].mean(),
                        "cv": x.std(), "skew": stats.skew(x), "excess_kurtosis": stats.kurtosis(x),
                        "shape_ratio": shape_ratio(p[loc])[0], "shapiro_p": stats.shapiro(x).pvalue})
    va = pd.DataFrame(out)
    va.to_csv(ROOT / "results" / "pantry_demand_virginia.csv", index=False)
    print(fit.set_index("site").T.round(3).to_string())
    print(f"\nVirginia: {len(va)} series; Shapiro p < 0.05 in {(va.shapiro_p < 0.05).mean():.0%}")
    print(va[["cv", "skew", "shape_ratio"]].quantile([0, 0.1, 0.25, 0.5, 0.75, 0.9]).round(2).to_string())


if __name__ == "__main__":
    main()
