#!/usr/bin/env python3
"""
Numerical check of the direct-release theorem (manuscript_itor/theory_body.tex).

Smallest history M for which the rule based on one private release of the mean absolute
deviation beats the public benchmark that knows the true variance, compared with the
asymptotic value lambda_beta * r. The search stops within 1%. The mean absolute deviation is
simulated exactly for M <= 400 and by its normal limit above that; the privacy noise is
stratified. Signal variance is scaled to one.

Writes results/theory_direct_release.csv. Runs in under a minute.
"""
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

KAPPA, FLOOR = 0.47, 0.1
PRODUCTS = {"perishable": (28.0, 14.0), "staple": (20.0, 2.0)}
R_GRID = [3, 5, 10, 30, 100, 1000]
BETAS = [0.1, 0.25, 0.5]


def cost(x, n, p, h):
    c = (p - h) / (2 * np.sqrt(p * h))
    g = x / (x + n)
    R = (1 - g) ** 2 + g * g * n + KAPPA
    b = c * np.sqrt(x * n / (x + n) + KAPPA * x)
    return 0.5 * (p + h) * np.sqrt(R + b * b) - 0.5 * (p - h) * b


def abs_dev(M, rng, N, chunks=20):
    if M > 400:
        return np.sqrt(2 / np.pi * (1 - 1 / M)) + np.sqrt((1 - 2 / np.pi) / M) * rng.standard_normal(N)
    out = []
    for _ in range(chunks):
        S = rng.standard_normal((N // chunks, M))
        out.append(np.abs(S - S.mean(1, keepdims=True)).mean(1))
    return np.concatenate(out)


def second_moment(M):
    """E[A^2] for M independent standard normal values (A = mean absolute deviation)."""
    rho = -1 / (M - 1)
    return (1 - 1 / M) / M + (1 - 1 / M) ** 2 * 2 / np.pi * (np.sqrt(1 - rho**2) + rho * np.arcsin(rho))


def excess(M, r, beta, p, h, seed=1):
    """Expected guaranteed cost of the direct-release rule minus the public benchmark."""
    N = 400000 if M <= 60 else 40000
    rng = np.random.default_rng(seed)
    A = abs_dev(M, rng, N)
    w2 = (2 * (1 - 1 / M) / M) ** 2 * r / beta
    K = second_moment(M)
    z = norm.ppf((rng.permutation(N) + 0.5) / N)
    x = np.maximum(((A + np.sqrt(w2) * z) ** 2 - w2) / K, FLOOR)
    return cost(x, r / (1 - beta), p, h).mean() - np.sqrt(p * h * (1 + KAPPA))


def limit_constant(beta, p, h):
    ls = 0.5 * (1 + KAPPA) * ((p - h) / (p + h)) ** 2
    B = ls * (np.pi - 2)
    return (B + np.sqrt(B * B + 16 * np.pi * ls * (1 - beta) / beta)) / (2 * (1 - beta))


def job(args):
    name, r, beta = args
    p, h = PRODUCTS[name]
    lo = hi = 2
    while excess(hi, r, beta, p, h) >= 0:
        lo, hi = hi, int(np.ceil(hi * 1.5))
    while hi - lo > 1 and hi / lo > 1.01:
        mid = (lo + hi) // 2
        if excess(mid, r, beta, p, h) < 0:
            hi = mid
        else:
            lo = mid
    asym = limit_constant(beta, p, h) * r
    return name, beta, r, hi, asym, hi / asym


if __name__ == "__main__":
    jobs = [(q, r, b) for q in PRODUCTS for b in BETAS for r in R_GRID]
    with Pool(4) as pool:
        rows = pool.map(job, jobs, chunksize=1)
    df = pd.DataFrame(rows, columns=["product", "beta", "r", "M_numerical", "M_asymptotic", "ratio"])
    df.to_csv(Path(__file__).resolve().parents[2] / "results" / "theory_direct_release.csv", index=False)
    print(df.round(2).to_string(index=False))
