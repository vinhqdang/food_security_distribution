#!/usr/bin/env python3
"""
Numerical checks for the theory section (manuscript_itor/theory_body.tex).

1. Random search for violations of Theorem 1 and Proposition 1.
2. Smallest history M for which the plug-in rule beats the public benchmark,
   compared with the asymptotic value lambda* r^3 (threshold table).

Writes results/theory_threshold.csv. Runs in under a minute.
"""
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

KAPPA, FLOOR = 0.47, 0.1
PRODUCTS = {"perishable": (28.0, 14.0), "staple": (20.0, 2.0)}
R_GRID = [1, 2, 3, 5, 10, 30, 100, 300, 1000]


def cost(x, v, n, kappa, p, h):
    """Guaranteed cost C(x), residual variance R(x) and believed variance S(x)."""
    c = (p - h) / (2 * np.sqrt(p * h))
    g = x / (x + n)
    R = (1 - g) ** 2 * v + g**2 * n + kappa * v
    S = x * n / (x + n) + kappa * x
    b = c * np.sqrt(S)
    return 0.5 * (p + h) * np.sqrt(R + b**2) - 0.5 * (p - h) * b, R, S


def check_identities(trials=20000, seed=0):
    rng = np.random.default_rng(seed)
    worst = 0.0
    for _ in range(trials):
        v, n = np.exp(rng.uniform(-4, 4, 2))
        kappa, p, h = rng.uniform(0, 2), rng.uniform(1.01, 30), 1.0
        x = np.sort(v * np.exp(rng.uniform(-6, 6, 60)))
        W, R, S = cost(x, v, n, kappa, p, h)
        Wv, Rv, _ = cost(v, v, n, kappa, p, h)
        assert np.allclose(R - Rv, n**2 * (x - v) ** 2 / ((x + n) ** 2 * (v + n)), atol=1e-9 * (1 + R.max()))
        assert np.allclose(S - R, (x - v) * ((n / (x + n)) ** 2 + kappa), atol=1e-9 * (1 + S.max()))
        assert np.isclose(Wv, np.sqrt(p * h * Rv))
        d = np.diff(W)
        assert not (d[x[1:] < v] > 1e-10 * Wv).any() and not (d[x[:-1] > v] < -1e-10 * Wv).any()
        c2 = (p - h) ** 2 / (4 * p * h)
        K = np.sqrt(p * h) * (1 / (2 * (v + n) * np.sqrt(Rv))
                              + np.sqrt(1 + c2) * c2 * (1 + kappa) ** 2 / (2 * Rv**1.5))
        worst = max(worst, ((W - Wv) / (K * (x - v) ** 2)).max())
    assert worst <= 1.0
    return worst


def expected_cost(M, r, p, h, nodes=20000, floor=FLOOR, public=False):
    d = M - 1
    u = (np.arange(nodes) + 0.5) / nodes
    s2 = (1 + r) * stats.chi2.ppf(u, d) / d
    x = np.maximum(s2 - r, floor)
    if public:  # ignores the current report but uses the same estimated variance
        c = (p - h) / (2 * np.sqrt(p * h))
        b = c * np.sqrt((1 + KAPPA) * x)
        return (0.5 * (p + h) * np.sqrt(1 + KAPPA + b**2) - 0.5 * (p - h) * b).mean()
    return cost(x, 1.0, r, KAPPA, p, h)[0].mean()


def threshold(args):
    name, r = args
    p, h = PRODUCTS[name]
    public = np.sqrt(p * h * (1 + KAPPA))
    asym = 0.5 * (1 + KAPPA) * ((p - h) / (p + h)) ** 2 * r**3
    grid = np.unique(np.round(np.geomspace(2, 1e3 * max(r**3, 10), 60)).astype(int))
    ok = np.array([expected_cost(m, r, p, h) < public for m in grid])
    if ok.all():
        return name, r, 2, asym
    i = np.where(~ok)[0].max()
    lo, hi = int(grid[i]), int(grid[i + 1])
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if expected_cost(mid, r, p, h) < public:
            hi = mid
        else:
            lo = mid
    return name, r, hi, asym


if __name__ == "__main__":
    print("largest excess/bound ratio in Proposition 1:", round(check_identities(), 4))
    with Pool(4) as pool:
        rows = pool.map(threshold, [(q, r) for q in PRODUCTS for r in R_GRID], chunksize=1)
    df = pd.DataFrame(rows, columns=["product", "r", "M_exact", "M_asymptotic"])
    df["ratio"] = df.M_exact / df.M_asymptotic
    out = Path(__file__).resolve().parents[2] / "results" / "theory_threshold.csv"
    df.to_csv(out, index=False)
    print(df.round(3).to_string(index=False))

    print("\nTheorem 3: r * (private - public with the same estimated variance), limit",
          round(-0.5 / np.sqrt(1 + KAPPA), 4))
    for name, (p, h) in PRODUCTS.items():
        for r in (30, 100, 300):
            vals = [r * (expected_cost(int(a * r**2), r, p, h)
                         - expected_cost(int(a * r**2), r, p, h, public=True)) / np.sqrt(p * h)
                    for a in (1, 10, 100)]
            print(name, r, "M/r^2 = 1, 10, 100:", np.round(vals, 4))
