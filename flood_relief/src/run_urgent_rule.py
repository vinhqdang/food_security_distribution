"""Rule D of MODEL.md section 6 ("Urgent villages first"): a simple rule that serves threatened villages first.

Option cost = expected hunger of this period and the next h with no later deliveries + c_T P(truck cut off next period)
+ c_D P(drone lost) + c_F load - c_X load P(road open and closed next period) for trucks. Ties between villages go to
exposed, then refuge, then safe villages; ties within a village to the larger load. Joint choice exact, true limits.
Tuning: 500 paths, seed SEED + 1. Final test: 2,000 new paths, seed SEED + 2, against fixed_price run on the same paths;
and the 500 paths of run_large.py against the stored re-priced costs. Also on the new paths: the same rule without
charges, with correct and with permanent-road beliefs, for each h.
Writes ../results/urgent_rule.txt, .csv, urgent_rule_tuning.csv and large_parts/<case>_urgent_rule.npz."""
import argparse
import csv
import os
import sys
from multiprocessing import Pool

import run_risk_rules as RR                              # sets the thread limits
import numpy as np
from large import LOAD, CasePolicy, Planner, choose_joint, make_setting, simulate, uniforms
from run_large import CASES, PARTS, RESULTS, SEED, case_name
from run_lookahead import lookahead_costs
from village import VillageGraph

PRIORITY = {"exposed": 0, "refuge": 1, "safe": 2}
GRIDS = ((0, 0.025, 0.05, 0.1, 0.2, 0.4, 0.8),           # c_X
         (0, 0.5, 1, 2, 4),                              # c_T
         (0, 0.5, 1, 2, 4),                              # c_D
         (0, 0.002, 0.01, 0.03))                         # c_F
NEW_PATHS = 2000


def tables(pl, kind, tp, h, store):
    """Per layer: hunger costs, P(cut off next period) for trucks, P(drone lost), load of every option."""
    if (kind, tp, h) not in store:
        g = pl.graphs[(kind, tp)]
        Q, L, out = lookahead_costs(g, h), pl.lay(kind, tp).lay, []
        for t, Ls in enumerate(L):
            cut = np.zeros(Ls.no)
            if t < g.T - 1:
                cut = Ls.isTruck * np.bincount(Ls.e_opt, weights=Ls.e_w * L[t + 1].nZ[Ls.e_child], minlength=Ls.no)
            out.append((Q[t], cut, np.asarray(Ls.cLost, float), np.array(LOAD, float)[Ls.opt_act]))
        store[(kind, tp, h)] = out
    return store[(kind, tp, h)]


class UrgentPolicy(CasePolicy):
    def __init__(self, pl, store, h, x, kind="true"):
        super().__init__(pl, "myopic" if kind == "true" else "static_myopic")
        self.store, self.h, self.x, self.memo = store, h, x, {}
        self.order = sorted(range(pl.n), key=lambda i: (PRIORITY[pl.vtype[i]], i))

    def act(self, t, W, Z, D, lost):
        key = (t, tuple(self.nodes), tuple(Z), D, lost)
        if key not in self.memo:
            pl, (cX, cT, cD, cF), opts = self.pl, self.x, []
            for i in self.order:
                tp = pl.vtype[i]
                Ls = pl.lay(self.kind, tp).lay[t]
                li = pl.graph_of(self.kind, i).local[self.nodes[i]]
                pv = Ls.pad[li][Ls.valid[li]]
                pv = pv[np.argsort([-LOAD[a] for a in Ls.opt_act[pv]], kind="stable")]
                q, cut, lo, ld = (a[pv] for a in tables(pl, self.kind, tp, self.h, self.store)[t])
                opts.append((Ls.opt_act[pv], q + cT * cut + cD * lo + cF * ld - cX * ld * cut))
            acts = [0] * pl.n
            for i, a in zip(self.order, choose_joint(opts, pl.p.M - sum(Z), pl.p.K - lost, D)):
                acts[i] = int(a)
            self.memo[key] = acts
        self.acts = list(self.memo[key])
        return list(self.acts)


def diff(a, b):
    d = a - b
    return float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d)))


def job(k):
    n, variant = CASES[k]
    name = case_name(k)
    S = make_setting(n, variant)
    pl = Planner(S.common, n, {(kd, tp): VillageGraph(S.tparams[tp], kd) for tp in set(S.vtype)
                               for kd in ("true", "static")}, S.vtype)
    store, rows, T = {}, [], S.common.T
    draw = lambda seed, m: uniforms(np.random.default_rng(seed), m, T, n)  # noqa: E731
    run = lambda pol, U: simulate(S, pol, U, strict=True)[0]  # noqa: E731
    Ut, best = draw(SEED + 1, 500), None
    for h in RR.HS:
        memo = {}

        def ev(x):
            if x not in memo:
                memo[x] = float(run(UrgentPolicy(pl, store, h, x), Ut).mean())
                rows.append([name, h, *x, memo[x]])
            return memo[x]
        x = (0, 0, 0, 0)
        for _ in range(3):
            old = x
            for j, grid in enumerate(GRIDS):
                x = min([x[:j] + (v,) + x[j + 1:] for v in grid], key=lambda y: (ev(y), y))
            if x == old:
                break
        if best is None or ev(x) < best[0]:
            best = (ev(x), h, x)
    m, h, x = best
    z = np.load(os.path.join(PARTS, name + ".npz"))
    old_paths = run(UrgentPolicy(pl, store, h, x), draw(SEED, 500))
    Un = draw(SEED + 2, NEW_PATHS)
    cD, cFix = run(UrgentPolicy(pl, store, h, x), Un), run(CasePolicy(pl, "fixed_price"), Un)
    save = dict(D_old=old_paths, D_new=cD, fixed_new=cFix)
    line = ["%s: h=%d c_X=%g c_T=%g c_D=%g c_F=%g, tuning mean %.3f" % (name, h, *x, m)]
    d1, s1 = diff(cD, cFix)
    line.append("   new paths: rule D %.3f, fixed_price %.3f, D minus fixed %.3f (%.3f), fixed lower by %.1f%%"
                % (cD.mean(), cFix.mean(), d1, s1, 100 * d1 / cD.mean()))
    d2, s2 = diff(old_paths, z["reprice"])
    line.append("   old paths: rule D %.3f, reprice %.3f, D minus reprice %.3f (%.3f), reprice lower by %.1f%%"
                % (old_paths.mean(), z["reprice"].mean(), d2, s2, 100 * d2 / old_paths.mean()))
    row = [name, h, *x, m, cD.mean(), cFix.mean(), d1, s1, old_paths.mean(), z["reprice"].mean(), d2, s2]
    for hh in RR.HS:
        a, b = (run(UrgentPolicy(pl, store, hh, (0, 0, 0, 0), kd), Un) for kd in ("true", "static"))
        save["true_h%d" % hh], save["static_h%d" % hh] = a, b
        dd, ss = diff(b, a)
        line.append("   no charges, h=%d: correct road belief %.3f, permanent roads %.3f, difference %.3f (%.3f)"
                    % (hh, a.mean(), b.mean(), dd, ss))
    np.savez(os.path.join(PARTS, name + "_urgent_rule.npz"), **save)
    print("\n".join(line), flush=True)
    return k, line, row, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    with Pool(a.procs) as pool:
        res = sorted(pool.imap_unordered(job, [4, 5, 6, 7, 0, 1, 2, 3], chunksize=1), key=lambda r: r[0])
    with open(os.path.join(RESULTS, "urgent_rule.txt"), "w") as f:
        f.write(__doc__ + "\n\n" + "\n".join(ln for r in res for ln in r[1]) + "\n")
    for fn, head, body in (
            ("urgent_rule.csv", ["case", "h", "c_X", "c_T", "c_D", "c_F", "tuning_mean", "D_new", "fixed_new",
                                 "D_minus_fixed", "se", "D_old", "reprice_old", "D_minus_reprice", "se"],
             [r[2] for r in res]),
            ("urgent_rule_tuning.csv", ["case", "h", "c_X", "c_T", "c_D", "c_F", "tuning_mean"],
             [q for r in res for q in r[3]])):
        with open(os.path.join(RESULTS, fn), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(head)
            w.writerows(body)


if __name__ == "__main__":
    sys.exit(main())
