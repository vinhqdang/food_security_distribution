#!/usr/bin/env python3
"""
Numerical check of the release-frequency extension of the direct-release theorem.

The history of M weeks is split into blocks of B weeks (B even, B divides M). After each block the
mean absolute pair change over the block's B/2 pairs is released with noise variance (2/B)^2 r / beta.
The M/B block values are averaged, so the privacy noise of the final estimate has variance
w2 = 4 r / (beta B M). B = M is the single release of check_theory_direct_release.py; B = 2 is one
noisy absolute change per pair of weeks. The estimator, the signal statistic and the cost are unchanged.

For each product, r and (beta, B) the script finds the smallest M (a multiple of B) from which the rule
beats the public benchmark, by a bracket search over the number of blocks, stopping when the bracket is
adjacent or within 1%. It is compared with the asymptotic value
M_B = 4 lam r / (1 - beta) (CHI - 1 + CHI r / (beta B)), lam = (1 + KAPPA)/2 ((p - h)/(p + h))^2.

Writes results/theory_release_frequency.csv. Uses the simulation and cost of check_theory_direct_release.py.
"""
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from src.experiments.check_theory_direct_release import (
    CHI, FLOOR, KAPPA, PRODUCTS, abs_change, cost, excess,
)

R_GRID = [3, 5, 10, 30, 100, 1000]
BB_GRID = [(0.25, 2), (0.5, 2), (0.25, 12), (0.25, 52)]


def excess_block(M, B, r, beta, p, h, seed=1):
    """Expected guaranteed cost of the block-release rule minus the public benchmark.

    Same estimator as check_theory_direct_release.excess, with the privacy noise of the average of
    the M/B block releases: w2 = (2/B)^2 r / beta / (M/B) = 4 r / (beta B M). At B = M the expression
    is bitwise the single-release noise (2/M)^2 r / beta.
    """
    N = 200000 if M <= 60 else 40000
    rng = np.random.default_rng(seed)
    A = abs_change(M, rng, N)
    w2 = (2 / B) ** 2 * r / beta / (M / B)
    K = 2 / CHI * (1 + 2 * (CHI - 1) / M)
    z = norm.ppf((rng.permutation(N) + 0.5) / N)
    x = np.maximum(((A + np.sqrt(w2) * z) ** 2 - w2) / K, FLOOR)
    return cost(x, r / (1 - beta), p, h).mean() - np.sqrt(p * h * (1 + KAPPA))


def asymptotic(beta, B, r, p, h):
    lam = 0.5 * (1 + KAPPA) * ((p - h) / (p + h)) ** 2
    return 4 * lam * r / (1 - beta) * (CHI - 1 + CHI * r / (beta * B))


def _self_check():
    """At B = M the block excess must equal the excess of check_theory_direct_release.py."""
    for r, beta, name, M in [(10, 0.25, "perishable", 16), (100, 0.5, "staple", 40)]:
        p, h = PRODUCTS[name]
        a = excess_block(M, M, r, beta, p, h)
        b = excess(M, r, beta, p, h)
        assert a == b, f"B=M mismatch for {name} r={r} beta={beta} M={M}: {a} vs {b}"


def job(args):
    name, beta, B, r = args
    p, h = PRODUCTS[name]
    lo = hi = 1  # number of blocks; M = B * blocks
    while excess_block(B * hi, B, r, beta, p, h) >= 0:
        lo, hi = hi, int(np.ceil(hi * 1.5))
    while hi - lo > 1 and hi / lo > 1.01:
        mid = (lo + hi) // 2
        if excess_block(B * mid, B, r, beta, p, h) < 0:
            hi = mid
        else:
            lo = mid
    M = B * hi
    asym = asymptotic(beta, B, r, p, h)
    return name, beta, B, r, M, asym, M / asym


if __name__ == "__main__":
    _self_check()
    jobs = [(q, b, B, r) for q in PRODUCTS for (b, B) in BB_GRID for r in R_GRID]
    with Pool(4) as pool:
        rows = pool.map(job, jobs, chunksize=1)
    df = pd.DataFrame(rows, columns=["product", "beta", "B", "r", "M_numerical", "M_asymptotic", "ratio"])
    df.to_csv(Path(__file__).resolve().parents[2] / "results" / "theory_release_frequency.csv", index=False)
    print(df.round(2).to_string(index=False))
