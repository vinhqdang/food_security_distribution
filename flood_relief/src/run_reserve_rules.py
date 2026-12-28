"""Rule C, added after run_risk_rules.py: there the smallest food charge on the pre-stated grid (0.05) was already too
large, so rule B never had a fair test. Rule C = rule B with a finer grid for c_F and a food reserve: in every period but
the last, at most D - R of the D units at the depot may be sent. Tuned on the tuning paths only (seed SEED + 1), then run
once on the test paths of run_large.py. Search per h: coordinate search over c_F, R, c_T, c_D from rule A's tuned
charges for that h (read from risk_rules_tuning.csv), at most 3 cycles.
Writes ../results/reserve_rules.txt, reserve_rules_tuning.csv and large_parts/<case>_reserve_rule.npz (key C)."""
import argparse
import csv
import os
import sys
from multiprocessing import Pool

import run_risk_rules as RR                              # sets the thread limits
import numpy as np
from large import Planner, make_setting, simulate, uniforms
from run_large import CASES, PARTS, RESULTS, SEED, case_name
from village import VillageGraph

GRID_F = (0, 0.0005, 0.002, 0.005, 0.01, 0.02, 0.05)
GRID_R = (0, 0.1, 0.2, 0.3, 0.45, 0.6)                   # reserve as a share of F_0
GRID_V = (0, 0.5, 2, 4)


class ReservePolicy(RR.RiskPolicy):
    def __init__(self, pl, store, h, cT, cD, cF, R):
        super().__init__(pl, store, h, cT, cD, cF)
        self.R = R

    def act(self, t, W, Z, D, lost):
        return super().act(t, W, Z, D if t == self.pl.T - 1 else max(0, D - self.R), lost)


def rule_a_start(name, h):
    rows = [r for r in csv.DictReader(open(os.path.join(RESULTS, "risk_rules_tuning.csv")))
            if r["case"] == name and int(r["h"]) == h and float(r["c_F"]) == 0]
    b = min(rows, key=lambda r: (float(r["tuning_mean"]), float(r["c_T"]), float(r["c_D"])))
    return float(b["c_T"]), float(b["c_D"]), float(b["tuning_mean"])


def job(k):
    n, variant = CASES[k]
    name = case_name(k)
    S = make_setting(n, variant)
    pl = Planner(S.common, n, {("true", tp): VillageGraph(S.tparams[tp], "true") for tp in set(S.vtype)}, S.vtype)
    store, rows = {}, []
    Ut = uniforms(np.random.default_rng(RR.TUNE_SEED), 500, S.common.T, n)
    Ue = uniforms(np.random.default_rng(SEED), 500, S.common.T, n)
    best = None
    for h in RR.HS:
        cT, cD, m0 = rule_a_start(name, h)
        memo = {}

        def ev(x):
            if x not in memo:
                c, _ = simulate(S, ReservePolicy(pl, store, h, x[2], x[3], x[0], int(round(x[1] * S.common.F0))), Ut,
                                strict=True)
                memo[x] = float(c.mean())
                rows.append([name, h, *x, memo[x]])
            return memo[x]
        x = (0, 0, cT, cD)
        assert abs(ev(x) - m0) < 1e-9, "rule A not reproduced"
        for _ in range(3):
            old = x
            for j, grid in enumerate((GRID_F, GRID_R, GRID_V, GRID_V)):
                cand = [x] + [x[:j] + (v,) + x[j + 1:] for v in grid]
                x = min(cand, key=lambda y: (ev(y), y))
            if x == old:
                break
        if best is None or ev(x) < best[0]:
            best = (ev(x), h, x)
    m, h, x = best
    c, v = simulate(S, ReservePolicy(pl, store, h, x[2], x[3], x[0], int(round(x[1] * S.common.F0))), Ue, strict=True)
    np.savez(os.path.join(PARTS, name + "_reserve_rule.npz"), C=c)
    z = np.load(os.path.join(PARTS, name + ".npz"))
    out = [name, h, *x, m, c.mean()]
    for q in ("reprice", "fixed_price"):
        d = c - z[q]
        out += [z[q].mean(), d.mean(), d.std(ddof=1) / np.sqrt(500)]
    line = ("%s: h=%d c_F=%g R=%g*F0 c_T=%g c_D=%g tuning %.3f test %.3f | reprice %.3f, C minus it %.3f (%.3f) | fixed "
            "%.3f, C minus it %.3f (%.3f)" % tuple(out)) + " | violations %d" % sum(v.values())
    print(line, flush=True)
    return k, line, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=2)
    a = ap.parse_args()
    with Pool(a.procs) as pool:
        res = sorted(pool.imap_unordered(job, [4, 5, 6, 7, 0, 1, 2, 3]))
    with open(os.path.join(RESULTS, "reserve_rules.txt"), "w") as f:
        f.write(__doc__ + "\n\n" + "\n".join(r[1] for r in res) + "\n")
    with open(os.path.join(RESULTS, "reserve_rules_tuning.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["case", "h", "c_F", "R_share", "c_T", "c_D", "tuning_mean"])
        for r in res:
            w.writerows(r[2])


if __name__ == "__main__":
    sys.exit(main())
