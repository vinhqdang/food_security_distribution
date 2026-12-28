#!/usr/bin/env python3
"""
Effect of assuming the wrong ratio kappa0 between demand variance after and before dispatch.

With a known signal variance v, computes the largest noise ratio r = n/v at which the private signal
still has a lower guaranteed cost than the public benchmark that knows the total variance, and
compares it with the approximation 4 (1 + kappa) / (rho^2 (kappa0 - kappa)^2).
Writes results/theory_split.csv.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parents[2]
KAPPA0 = 0.47


def excess(r, kappa, p, h, kappa0=KAPPA0):
    """Guaranteed cost of the signal rule minus that of the public benchmark, v = 1."""
    c = (p - h) / (2 * np.sqrt(p * h))
    pre = r / (1 + r)
    R, sigma = pre + kappa, pre + kappa0
    return (p + h) / 2 * np.sqrt(R + c**2 * sigma) - (p - h) / 2 * c * np.sqrt(sigma) - np.sqrt(p * h * (1 + kappa))


def main():
    rows = []
    for name, p, h in (("perishable", 28, 14), ("staple", 20, 2)):
        rho = (p - h) / (p + h)
        for share in (0.40, 0.55, 0.62, 0.75, 0.85):
            k = (1 - share) / share
            grid = np.geomspace(1e-2, 1e6, 4000)
            bad = excess(grid, k, p, h) > 0
            assert bad[-1] and (np.diff(bad.astype(int)) >= 0).all()  # a single crossing
            i = int(np.argmax(bad))
            rows.append({"product": name, "share_before_dispatch": share, "kappa": round(k, 4),
                         "largest_r": brentq(excess, grid[i - 1], grid[i], args=(k, p, h)),
                         "approximation": 4 * (1 + k) / (rho**2 * (KAPPA0 - k) ** 2)})
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "results" / "theory_split.csv", index=False)
    print(df.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
