"""Data cases of MODEL.md section 6, "Parameters from public flood data": n = 10 and 20 villages, five parameter
variants built from the public data (see data/README.md and data/estimates.txt). Common resources as in make_setting.

Parameters: u = 0.20, v = 0.68 (water); l = (0.001, 0.25) and b = (0.25, 0.10) common to all types; road closure
a = safe (0.02, 0.08), refuge (0.05, 0.21), exposed (0.05, 0.44); headcount g = safe and exposed (0.05, 0.35),
refuge (0.10, 0.50). Variants: data (as above); data_slow b = (0.09, 0.04); data_fast b = (0.40, 0.20);
data_calm l = (0.001, 0.01); data_few g = (0.013, 0.013) for all types. Every type's Params is checked for
check_monotone().

Per case, as in run_urgent_rule:
  rule D is tuned on 500 paths (seed SEED + 1) over h in (1, 2, 5) and GRIDS (coordinate search), then run on
  2,000 new paths (seed SEED + 3) with the same paths for all policies below.
  Test 1, no charges: static minus true road belief, UrgentPolicy with x = (0, 0, 0, 0), for each h.
          Percent = 100 * difference / static mean.
  Test 2, urgent-first versus safe-first, both with road belief true and no other charges. Urgent-first uses
          x = (c_X*, 0, 0, 0), where c_X* is the c_X in GRIDS[0] with the lowest mean on the tuning paths for that h.
          Safe-first is a subclass of UrgentPolicy with ties ordered safe, refuge, exposed and x = (0, 0, 0, 0).
          Difference = safe-first minus urgent-first. Percent = 100 * difference / safe-first mean.
  Test 3, tuned rule D minus fixed_price. Percent = 100 * difference / rule D mean.
Standard errors are of the paired differences (diff in run_urgent_rule). Cost arrays of each case are saved to
<out>/large_parts/<case>_data_cases.npz as soon as the case is finished; the txt and csv files are rewritten after
each case.

Usage (from the src directory):
  python run_data_cases.py                          # all ten cases, writes ../results/
  python run_data_cases.py --procs 2 --tune 20 --paths 40 --cases n10_data --out <folder>
A run with --paths or --tune other than the defaults may not write into results/.
Writes <out>/data_cases.txt, data_cases.csv, data_cases_tuning.csv.
"""
import run_risk_rules as RR                              # sets the thread limits (import first)
import argparse
import csv
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
from large import CasePolicy, Planner, Setting, TYPES, make_setting, simulate, uniforms
from run_large import RESULTS, SEED
from run_urgent_rule import GRIDS, UrgentPolicy, diff
from village import VillageGraph

NEW_PATHS, TUNE_PATHS = 2000, 500
U, V = 0.20, 0.68
L, B = (0.001, 0.25), (0.25, 0.10)
A = {"safe": (0.02, 0.08), "refuge": (0.05, 0.21), "exposed": (0.05, 0.44)}
G = {"safe": (0.05, 0.35), "refuge": (0.10, 0.50), "exposed": (0.05, 0.35)}
VARIANTS = ("data", "data_slow", "data_fast", "data_calm", "data_few")
VARIANT_KW = {"data": {}, "data_slow": dict(b=(0.09, 0.04)), "data_fast": dict(b=(0.40, 0.20)),
              "data_calm": dict(l=(0.001, 0.01)), "data_few": dict(g=(0.013, 0.013))}
CASES = [(n, v) for n in (10, 20) for v in VARIANTS]
NAMES = ["n%d_%s" % c for c in CASES]
SAFE_FIRST = {"safe": 0, "refuge": 1, "exposed": 2}


def data_setting(n, variant):
    """Setting of a data case: M, K, F0, F and vtype of make_setting(n, "base"), with the public-data parameters."""
    assert variant in VARIANTS
    base = make_setting(n, "base")
    kw = VARIANT_KW[variant]
    common = base.common.with_(u=U, v=V, l=kw.get("l", L), b=kw.get("b", B))
    tparams = {}
    for t in TYPES:
        p = common.with_(a=A[t], g=kw.get("g", G[t]))
        assert p.check_monotone(), (n, variant, t)
        assert (p.u, p.v, p.l, p.b) == (common.u, common.v, common.l, common.b)
        tparams[t] = p
    return Setting(f"n{n}_{variant}", n, common, tparams, base.vtype)


class SafeFirstPolicy(UrgentPolicy):
    """UrgentPolicy with ties between villages given to safe, then refuge, then exposed villages."""

    def __init__(self, pl, store, h, x, kind="true"):
        super().__init__(pl, store, h, x, kind)
        self.order = sorted(range(pl.n), key=lambda i: (SAFE_FIRST[pl.vtype[i]], i))


def job(arg):
    k, paths, tune, out = arg
    n, variant = CASES[k]
    name = NAMES[k]
    t0 = time.time()
    S = data_setting(n, variant)
    c = S.common
    pl = Planner(c, n, {(kd, tp): VillageGraph(S.tparams[tp], kd) for tp in set(S.vtype)
                        for kd in ("true", "static")}, S.vtype)
    store, rows, T = {}, [], c.T
    draw = lambda seed, m: uniforms(np.random.default_rng(seed), m, T, n)  # noqa: E731
    run = lambda pol, U_: simulate(S, pol, U_, strict=True)[0]  # noqa: E731
    Ut, best, memos = draw(SEED + 1, tune), None, {}
    for h in RR.HS:
        memo = memos[h] = {}

        def ev(x, h=h, memo=memo):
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
    cX = {hh: min(GRIDS[0], key=lambda v, hh=hh: (memos[hh][(v, 0, 0, 0)], v)) for hh in RR.HS}

    Un = draw(SEED + 3, paths)
    cD = run(UrgentPolicy(pl, store, h, x), Un)
    cFix = run(CasePolicy(pl, "fixed_price"), Un)
    save = dict(D_new=cD, fixed_new=cFix)
    line = ["%s: M=%d K=%d F0=%d F=%d u=%g v=%g l=%s b=%s; a, g: %s"
            % (name, c.M, c.K, c.F0, c.F, c.u, c.v, c.l, c.b,
               "; ".join("%s a=%s g=%s" % (t, S.tparams[t].a, S.tparams[t].g) for t in TYPES)),
            "%s: h=%d c_X=%g c_T=%g c_D=%g c_F=%g, tuning mean %.3f" % (name, h, *x, m)]
    d3, s3 = diff(cD, cFix)
    line.append("   test 3, rule D minus fixed_price: rule D %.3f, fixed_price %.3f, difference %.3f (%.3f), "
                "%.1f%% of rule D" % (cD.mean(), cFix.mean(), d3, s3, 100 * d3 / cD.mean()))
    row = [name, n, variant, h, *x, m, cD.mean(), cFix.mean(), d3, s3, 100 * d3 / cD.mean()]
    for hh in RR.HS:
        tr = run(UrgentPolicy(pl, store, hh, (0, 0, 0, 0), "true"), Un)
        st = run(UrgentPolicy(pl, store, hh, (0, 0, 0, 0), "static"), Un)
        sf = run(SafeFirstPolicy(pl, store, hh, (0, 0, 0, 0)), Un)
        uf = run(UrgentPolicy(pl, store, hh, (cX[hh], 0, 0, 0), "true"), Un)
        save.update({"true_h%d" % hh: tr, "static_h%d" % hh: st, "safefirst_h%d" % hh: sf,
                     "urgentfirst_h%d" % hh: uf})
        d1, s1 = diff(st, tr)
        d2, s2 = diff(sf, uf)
        line.append("   test 1, no charges, h=%d: true %.3f, static %.3f, static minus true %.3f (%.3f), "
                    "%.1f%% of static" % (hh, tr.mean(), st.mean(), d1, s1, 100 * d1 / st.mean()))
        line.append("   test 2, h=%d, c_X=%g: safe-first %.3f, urgent-first %.3f, safe-first minus urgent-first "
                    "%.3f (%.3f), %.1f%% of safe-first" % (hh, cX[hh], sf.mean(), uf.mean(), d2, s2,
                                                          100 * d2 / sf.mean()))
        row += [d1, s1, 100 * d1 / st.mean(), cX[hh], d2, s2, 100 * d2 / sf.mean()]
    secs = time.time() - t0
    line.append("   time %.0f s" % secs)
    lp = os.path.join(out, "large_parts")
    os.makedirs(lp, exist_ok=True)
    np.savez(os.path.join(lp, name + "_data_cases.npz"), **save)
    return dict(k=k, lines=line, row=row + [secs], rows=rows)


HEAD = ["case", "n", "variant", "h", "c_X", "c_T", "c_D", "c_F", "tuning_mean", "D_new", "fixed_new",
        "t3_D_minus_fixed", "t3_se", "t3_pct"]
for _hh in RR.HS:
    HEAD += ["t1_h%d_static_minus_true" % _hh, "t1_h%d_se" % _hh, "t1_h%d_pct" % _hh,
             "t2_h%d_cX" % _hh, "t2_h%d_safe_minus_urgent" % _hh, "t2_h%d_se" % _hh, "t2_h%d_pct" % _hh]
HEAD.append("seconds")


def write_outputs(out, done):
    with open(os.path.join(out, "data_cases.txt"), "w") as f:
        f.write(__doc__ + "\n\n" + "\n".join(ln for r in done for ln in r["lines"]) + "\n")
    for fn, head, body in (
            ("data_cases.csv", HEAD, [r["row"] for r in done]),
            ("data_cases_tuning.csv", ["case", "h", "c_X", "c_T", "c_D", "c_F", "tuning_mean"],
             [q for r in done for q in r["rows"]])):
        with open(os.path.join(out, fn), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(head)
            w.writerows(body)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--paths", type=int, default=NEW_PATHS, help="new test paths (default 2000)")
    ap.add_argument("--tune", type=int, default=TUNE_PATHS, help="tuning paths (default 500)")
    ap.add_argument("--cases", default="", help="comma list of case names, e.g. n10_data,n20_data_few")
    ap.add_argument("--out", default=RESULTS, help="output folder (default ../results)")
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    if (a.paths, a.tune) != (NEW_PATHS, TUNE_PATHS) and os.path.realpath(out) == os.path.realpath(RESULTS):
        sys.exit("a trial with --paths or --tune other than the defaults may not write into results/; use --out")
    os.makedirs(out, exist_ok=True)
    ks = list(range(len(CASES))) if not a.cases else [NAMES.index(s.strip()) for s in a.cases.split(",")]
    done = []
    with Pool(a.procs) as pool:
        for res in pool.imap_unordered(job, [(k, a.paths, a.tune, out) for k in ks], chunksize=1):
            done.append(res)
            done.sort(key=lambda r: r["k"])
            write_outputs(out, done)
            print("\n".join(res["lines"]), flush=True)


if __name__ == "__main__":
    sys.exit(main())
