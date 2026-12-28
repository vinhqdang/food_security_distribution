"""Simple rules that charge for risk (MODEL.md section 6, 'Next comparison: simple rules that charge for risk').

Option cost in every village, period t, with h = 1, 2 or 5 (the expected hunger of period t and the next h periods
with no later deliveries, true beliefs, as lookahead_costs in run_lookahead.py), plus
  c_T * P(truck cut off at the start of period t+1)   (options that send a truck now; zero in the last period)
  c_D * P(drone lost)                                  (the option's cLost)
  c_F * load                                           (rule B only; rule A has c_F = 0).
Joint choice by choose_joint under the true trucks, drones and food. Ties between options go to the larger load.

Tuning on paths with seed SEED + 1 (500 paths); test on the paths of run_large.py (seed SEED, 500 paths). Per case and
h, a coordinate search from zero charges (rule A: c_T, c_D; rule B: c_T, c_D, c_F, started from rule A's optimum for
that h), at most 4 cycles, then the best h on the tuning paths. Results: ../results/risk_rules.txt and .csv,
../results/risk_rules_tuning.csv, ../results/large_parts/<case>_risk_rules.npz (keys A, B: per-path test costs).

Usage (from the src directory):
  python run_risk_rules.py                    # checks, then all eight cases (2 processes)
  python run_risk_rules.py --cases 0 --tune 50 --test 50 --out SCRATCH --skip-checks   # debugging only
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse                                          # noqa: E402
import csv                                               # noqa: E402
import sys                                               # noqa: E402
import time                                              # noqa: E402
from multiprocessing import Pool                         # noqa: E402

import numpy as np                                       # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import large as LG                                       # noqa: E402
from large import LOAD, CasePolicy, Planner, choose_joint, make_setting, simulate, uniforms  # noqa: E402
from run_large import CASES, PARTS, RESULTS, SEED, case_name  # noqa: E402
from run_lookahead import LookaheadPolicy, lookahead_costs  # noqa: E402
from village import VillageGraph                         # noqa: E402

HS = (1, 2, 5)
GRID_T = (0, 0.25, 0.5, 1, 2, 4, 8, 16)                  # for c_T and c_D
GRID_F = (0, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6)              # for c_F
MAX_CYCLES = 4
TUNE_SEED = SEED + 1
TOL = 1e-12
LOADV = np.array(LOAD, dtype=float)
PROB_RANGE = {"cut": [np.inf, -np.inf], "lost": [np.inf, -np.inf], "sum_e_w": [np.inf, -np.inf]}


# ---------------------------------------------------------------- tables of one village type
def risk_tables(pl, tp, h, store):
    """Per layer t: base (lookahead_costs), cut (P truck cut off at t+1 for truck options, else 0), lost (cLost),
    load (food of each option), sumw (sum of edge weights per option, diagnostic). Asserts that every probability
    lies in [0, 1]."""
    key = (tp, h)
    if key in store:
        return store[key]
    g = pl.graphs[("true", tp)]
    Q = lookahead_costs(g, h)
    Lz = pl.lay("true", tp).lay
    out = []
    for t in range(g.T):
        Ls = Lz[t]
        if t < g.T - 1:
            nZ_next = Lz[t + 1].nZ                       # 1 where a truck is cut off at the start of t+1
            cut = np.bincount(Ls.e_opt, weights=Ls.e_w * nZ_next[Ls.e_child], minlength=Ls.no)
            sumw = np.bincount(Ls.e_opt, weights=Ls.e_w, minlength=Ls.no)
            assert np.all(sumw <= 1 + 1e-9), "edge weights of an option exceed 1"
        else:
            cut = np.zeros(Ls.no)                        # no next period
            sumw = np.zeros(Ls.no)
        cut = cut * Ls.isTruck                           # only options that send a truck now
        lost = Ls.cLost
        for name, arr in (("cut", cut), ("lost", lost)):
            assert arr.min() >= -TOL and arr.max() <= 1 + TOL, "%s outside [0,1]: %r" % (name, (tp, h, t))
            PROB_RANGE[name][0] = min(PROB_RANGE[name][0], float(arr.min()))
            PROB_RANGE[name][1] = max(PROB_RANGE[name][1], float(arr.max()))
        PROB_RANGE["sum_e_w"][0] = min(PROB_RANGE["sum_e_w"][0], float(sumw.min()))
        PROB_RANGE["sum_e_w"][1] = max(PROB_RANGE["sum_e_w"][1], float(sumw.max()))
        out.append(dict(base=np.asarray(Q[t], float), cut=cut, lost=lost, load=LOADV[Ls.opt_act], sumw=sumw))
    assert np.all(out[g.T - 1]["cut"] == 0), "charge in the last period must be zero"
    store[key] = out
    return out


# ---------------------------------------------------------------- policy
class RiskPolicy(CasePolicy):
    """Rule (h, c_T, c_D, c_F) on true beliefs. Decisions cached on (period, nodes, Z, food, lost drones)."""

    def __init__(self, pl, store, h, cT, cD, cF):
        super().__init__(pl, "myopic")                   # kind 'true', as LookaheadPolicy
        self.store, self.h, self.cT, self.cD, self.cF = store, h, cT, cD, cF
        self.dcache = {}

    def option_costs(self, t, i, nid):
        pl, tp = self.pl, self.pl.vtype[i]
        g = pl.graph_of("true", i)
        Ls = pl.lay("true", tp).lay[t]
        tb = risk_tables(pl, tp, self.h, self.store)[t]
        li = g.local[nid]
        pv = Ls.pad[li][Ls.valid[li]]
        pv = pv[np.argsort([-LOAD[a] for a in Ls.opt_act[pv]], kind="stable")]     # ties to the larger load
        cost = tb["base"][pv] + self.cT * tb["cut"][pv] + self.cD * tb["lost"][pv] + self.cF * tb["load"][pv]
        return Ls, pv, cost

    def act(self, t, W, Z, D, lost):
        self.calls += 1
        key = (t, tuple(self.nodes), tuple(Z), D, lost)
        if key in self.dcache:
            self.hits += 1
            acts = self.dcache[key]
        else:
            opts = []
            for i, nid in enumerate(self.nodes):
                Ls, pv, cost = self.option_costs(t, i, nid)
                opts.append((Ls.opt_act[pv], cost))
            acts = [int(a) for a in choose_joint(opts, self.pl.p.M - sum(Z), self.pl.p.K - lost, D)]
            self.dcache[key] = acts
        self.acts = list(acts)
        return list(acts)


def run_rule(S, pl, store, U, h, cT, cD, cF):
    pol = RiskPolicy(pl, store, h, cT, cD, cF)
    c, v = simulate(S, pol, U, strict=True)
    return c, v, pol


def sl(U, m):
    return tuple(a[:m] for a in U)


def logged(pol):
    """Records every action vector returned by pol.act, in order."""
    log, orig = [], pol.act

    def act(t, W, Z, D, lost):
        a = orig(t, W, Z, D, lost)
        log.append(tuple(a))
        return a
    pol.act = act
    return log


# ---------------------------------------------------------------- checks
def check_zero_charges(S, pl, store, Ue, m, lines):
    for h in HS:
        lp = LookaheadPolicy(pl, "true", h, "large")
        la = logged(lp)
        c_l, _ = simulate(S, lp, sl(Ue, m), strict=True)
        rp = RiskPolicy(pl, store, h, 0.0, 0.0, 0.0)
        ra = logged(rp)
        c_r, _ = simulate(S, rp, sl(Ue, m), strict=True)
        same_c = bool(np.array_equal(c_l, c_r))
        same_a = la == ra
        lines.append("check 1 (zero charges vs LookaheadPolicy(true, h=%d, large), first %d test paths of %s): "
                     "costs identical %s, decisions identical %s (%d decisions)"
                     % (h, m, S.name, same_c, same_a, len(la)))
        assert same_c and same_a, "zero-charge rule does not reproduce run_lookahead"


def check_huge(S, pl, store, Ue, m, lines):
    for h in HS:
        cnt = dict(decisions=0, truck_chosen=0, drone_chosen=0, opt_pos_cut=0, opt_pos_lost=0,
                   chosen_cut_positive=0, cut_events=0, lost_events=0)
        rp = RiskPolicy(pl, store, h, 1e6, 1e6, 0.0)
        orig_act, orig_obs = rp.act, rp.observe

        def act(t, W, Z, D, lost):
            a = orig_act(t, W, Z, D, lost)
            for i, nid in enumerate(rp.nodes):
                tb = risk_tables(pl, pl.vtype[i], h, store)[t]
                Ls = pl.lay("true", pl.vtype[i]).lay[t]
                li = pl.graph_of("true", i).local[nid]
                rows = np.flatnonzero(Ls.opt_node == li)
                cnt["decisions"] += 1
                cnt["opt_pos_cut"] += int(np.any(tb["cut"][rows] > 0))
                cnt["opt_pos_lost"] += int(np.any(tb["lost"][rows] > 0))
                r = rows[Ls.opt_act[rows] == a[i]][0]
                if a[i] in (1, 2):
                    cnt["truck_chosen"] += int(tb["cut"][r] > 0)
                    cnt["chosen_cut_positive"] += int(tb["cut"][r] > 0)
                if a[i] == 3:
                    cnt["drone_chosen"] += int(tb["lost"][r] > 0)
            return a

        def observe(t, W2, keys, learned, delivered):
            for i in range(rp.n):
                if rp.acts[i] in (1, 2) and learned[i] == 0:
                    cnt["cut_events"] += 1
            return orig_obs(t, W2, keys, learned, delivered)

        rp.act, rp.observe = act, observe
        orig_draw = LG.enum_village_draw

        def draw(p, x, W, a_, Zi, u):
            r = orig_draw(p, x, W, a_, Zi, u)
            cnt["lost_events"] += int(r[3])
            return r
        LG.enum_village_draw = draw
        try:
            c, v = simulate(S, rp, sl(Ue, m), strict=True)
        finally:
            LG.enum_village_draw = orig_draw
        lines.append("check 2 (c_T = c_D = 1e6, h=%d, first %d test paths of %s): decisions %d; decisions with a "
                     "positive cut-off option %d, with a positive lost-drone option %d; chosen truck with positive "
                     "cut-off %d, chosen drone with positive loss %d; simulated cut-offs %d, lost drones %d"
                     % (h, m, S.name, cnt["decisions"], cnt["opt_pos_cut"], cnt["opt_pos_lost"],
                        cnt["truck_chosen"], cnt["drone_chosen"], cnt["cut_events"], cnt["lost_events"]))
        assert cnt["truck_chosen"] == 0 and cnt["drone_chosen"] == 0, "huge charges did not remove risk"
        assert cnt["cut_events"] == 0 and cnt["lost_events"] == 0, "risk events with huge charges"


def run_checks(pl, S, store, Ue, lines):
    check_zero_charges(S, pl, store, Ue, 100, lines)
    check_huge(S, pl, store, Ue, 100, lines)
    lines.append("probability ranges over all tables built (must lie in [0, 1]): cut-off %.3g..%.3g, lost %.3g..%.3g; "
                 "sum of edge weights per option %.6g..%.6g"
                 % (PROB_RANGE["cut"][0], PROB_RANGE["cut"][1], PROB_RANGE["lost"][0], PROB_RANGE["lost"][1],
                    PROB_RANGE["sum_e_w"][0], PROB_RANGE["sum_e_w"][1]))


# ---------------------------------------------------------------- tuning
def coord_search(evalf, start, coords, grids):
    """Coordinate search: each cycle evaluates the whole grid of each coordinate in turn, moving to the best value
    (ties to the smaller charge). Stops after a full cycle that changes nothing, or after MAX_CYCLES."""
    x = dict(start)
    converged, cycles = False, 0
    for cyc in range(MAX_CYCLES):
        before = dict(x)
        for c in coords:
            best = min(((evalf(dict(x, **{c: v})), v) for v in grids[c]), key=lambda z: (z[0], z[1]))
            x[c] = best[1]
        cycles = cyc + 1
        if x == before:
            converged = True
            break
    return x, cycles, converged


def tune_case(name, S, pl, store, Ut, tuning_rows, log):
    memo = {}

    def mean(h, cT, cD, cF, rule):
        key = (h, cT, cD, cF)
        if key not in memo:
            t0 = time.time()
            c, v, pol = run_rule(S, pl, store, Ut, h, cT, cD, cF)
            memo[key] = float(c.mean())
            nv = sum(v.values())
            tuning_rows.append([name, rule, h, cT, cD, cF, memo[key], nv])
            log("  tune %s h=%d cT=%g cD=%g cF=%g mean %.4f viol %d (%.1fs, %d decisions)"
                % (rule, h, cT, cD, cF, memo[key], nv, time.time() - t0, len(pol.dcache)))
        return memo[key]

    A, B = {}, {}
    for h in HS:
        x, cyc, conv = coord_search(lambda p: mean(h, p["cT"], p["cD"], 0.0, "A"),
                                    {"cT": 0.0, "cD": 0.0}, ["cT", "cD"], {"cT": GRID_T, "cD": GRID_T})
        A[h] = dict(x, cycles=cyc, converged=conv, mean=mean(h, x["cT"], x["cD"], 0.0, "A"))
        log("rule A h=%d: cT=%g cD=%g mean %.4f (cycles %d, converged %s)"
            % (h, x["cT"], x["cD"], A[h]["mean"], cyc, conv))
    for h in HS:
        start = {"cT": A[h]["cT"], "cD": A[h]["cD"], "cF": 0.0}
        x, cyc, conv = coord_search(lambda p: mean(h, p["cT"], p["cD"], p["cF"], "B"), start,
                                    ["cT", "cD", "cF"], {"cT": GRID_T, "cD": GRID_T, "cF": GRID_F})
        B[h] = dict(x, cycles=cyc, converged=conv, mean=mean(h, x["cT"], x["cD"], x["cF"], "B"))
        log("rule B h=%d: cT=%g cD=%g cF=%g mean %.4f (cycles %d, converged %s)"
            % (h, x["cT"], x["cD"], x["cF"], B[h]["mean"], cyc, conv))
    hA = min(HS, key=lambda h: (A[h]["mean"], h))
    hB = min(HS, key=lambda h: (B[h]["mean"], h))
    return A, B, hA, hB, len(memo)


# ---------------------------------------------------------------- one case
def run_case(args):
    k, n_tune, n_test, outdir = args
    n, variant = CASES[k]
    name = case_name(k)
    tuning_rows, lines = [], []

    def log(msg):
        print("[%s] %s" % (name, msg), flush=True)

    t_case = time.time()
    S = make_setting(n, variant)
    graphs = {("true", tp): VillageGraph(S.tparams[tp], "true") for tp in sorted(set(S.vtype))}
    pl = Planner(S.common, n, graphs, S.vtype)
    store = {}
    T = S.common.T
    Ut = uniforms(np.random.default_rng(TUNE_SEED), n_tune, T, n)
    Ue = uniforms(np.random.default_rng(SEED), n_test, T, n)
    z = np.load(os.path.join(PARTS, name + ".npz"))
    r_all, f_all = z["reprice"][:n_test], z["fixed_price"][:n_test]
    A, B, hA, hB, n_points = tune_case(name, S, pl, store, Ut, tuning_rows, log)
    res = {}
    costs = {}
    for rule, tuned, h in (("A", A, hA), ("B", B, hB)):
        x = tuned[h]
        cT, cD = x["cT"], x["cD"]
        cF = x.get("cF", 0.0)
        c, v, pol = run_rule(S, pl, store, Ue, h, cT, cD, cF)
        costs[rule] = c
        se = lambda d: d.std(ddof=1) / np.sqrt(len(d))  # noqa: E731
        top = (cT == GRID_T[-1]) or (cD == GRID_T[-1]) or (rule == "B" and cF == GRID_F[-1])
        res[rule] = dict(h=h, cT=cT, cD=cD, cF=cF, tune_mean=tuned[h]["mean"], test_mean=float(c.mean()),
                         test_se=float(se(c)), d_r=float((c - r_all).mean()), d_r_se=float(se(c - r_all)),
                         d_f=float((c - f_all).mean()), d_f_se=float(se(c - f_all)),
                         viol=sum(v.values()), at_top=bool(top), cycles=tuned[h]["cycles"],
                         converged=tuned[h]["converged"], evals=n_points,
                         sub_means={hh: tuned[hh]["mean"] for hh in HS})
        log("test rule %s: mean %.4f, minus reprice %.4f (%.4f), minus fixed %.4f (%.4f), viol %d"
            % (rule, c.mean(), res[rule]["d_r"], res[rule]["d_r_se"], res[rule]["d_f"], res[rule]["d_f_se"],
               res[rule]["viol"]))
    os.makedirs(os.path.join(outdir, "large_parts"), exist_ok=True)
    np.savez(os.path.join(outdir, "large_parts", name + "_risk_rules.npz"), A=costs["A"], B=costs["B"])
    return dict(k=k, name=name, n=n, variant=variant, res=res, reprice=float(r_all.mean()),
                fixed=float(f_all.mean()), tuning_rows=tuning_rows, seconds=time.time() - t_case,
                paths=n_test, tune_paths=n_tune)


# ---------------------------------------------------------------- output
def write_outputs(results, checks, outdir):
    results = sorted(results, key=lambda d: d["k"])
    lines = ["Simple rules that charge for risk (MODEL.md section 6, next comparison). Cost = expected total hunger cost.",
             "Rule A: h-period expected hunger + c_T * P(truck cut off next period) + c_D * P(drone lost).",
             "Rule B: rule A + c_F * load. Tuned on seed SEED+1 paths (500), tested once on the run_large paths (500).",
             "Paired differences per path; SE = sd / sqrt(500). Negative means the rule costs less.", ""]
    lines += ["Checks (run before the cases):"] + ["  " + c for c in checks] + [""]
    hdr = "%-12s %9s %9s | %-34s %8s %14s %14s | %-38s %8s %14s %14s"
    lines.append(hdr % ("case", "reprice", "fixed", "rule A (h, c_T, c_D) test mean", "A-rep", "(SE)", "A-fixed (SE)",
                        "rule B (h, c_T, c_D, c_F) test mean", "B-rep", "(SE)", "B-fixed (SE)"))
    csv_rows = []
    for d in results:
        a, b = d["res"]["A"], d["res"]["B"]
        lines.append(hdr % (
            d["name"], "%.2f" % d["reprice"], "%.2f" % d["fixed"],
            "h=%d %.2f %g %g" % (a["h"], a["test_mean"], a["cT"], a["cD"]), "%+.3f" % a["d_r"],
            "(%.3f)" % a["d_r_se"], "%+.3f (%.3f)" % (a["d_f"], a["d_f_se"]),
            "h=%d %.2f %g %g %g" % (b["h"], b["test_mean"], b["cT"], b["cD"], b["cF"]), "%+.3f" % b["d_r"],
            "(%.3f)" % b["d_r_se"], "%+.3f (%.3f)" % (b["d_f"], b["d_f_se"])))
    lines.append("")
    for d in results:
        lines.append("== %s (n=%d, %s): test paths %d, tune paths %d, %.0f s" % (
            d["name"], d["n"], d["variant"], d["paths"], d["tune_paths"], d["seconds"]))
        lines.append("   reprice %.3f, fixed_price %.3f" % (d["reprice"], d["fixed"]))
        for rule in ("A", "B"):
            r = d["res"][rule]
            lines.append("   rule %s: h=%d (tuning means by h: %s); c_T=%g c_D=%g c_F=%g; tuning mean %.3f; "
                         "test mean %.3f (SE %.3f)" % (
                             rule, r["h"], ", ".join("h%d %.3f" % (hh, m) for hh, m in r["sub_means"].items()),
                             r["cT"], r["cD"], r["cF"], r["tune_mean"], r["test_mean"], r["test_se"]))
            lines.append("          minus reprice %.3f (SE %.3f); minus fixed_price %.3f (SE %.3f); "
                         "resource violations %d; at top of grid %s; search cycles %d, converged %s" % (
                             r["d_r"], r["d_r_se"], r["d_f"], r["d_f_se"], r["viol"], r["at_top"], r["cycles"],
                             r["converged"]))
            csv_rows.append([d["name"], d["n"], d["variant"], rule, r["h"], r["cT"], r["cD"], r["cF"],
                             r["tune_mean"], d["paths"], r["test_mean"], r["test_se"], r["d_r"], r["d_r_se"],
                             r["d_f"], r["d_f_se"], d["reprice"], d["fixed"], r["viol"], r["at_top"],
                             r["cycles"], r["converged"]])
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, "risk_rules.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(outdir, "risk_rules.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["case", "n", "variant", "rule", "h", "c_T", "c_D", "c_F", "tuning_mean", "paths", "test_mean",
                    "test_se", "minus_reprice", "se", "minus_fixed", "se", "reprice_mean", "fixed_mean",
                    "violations", "at_grid_top", "search_cycles", "converged"])
        w.writerows(csv_rows)
    with open(os.path.join(outdir, "risk_rules_tuning.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["case", "searched_by", "h", "c_T", "c_D", "c_F", "tuning_mean", "violations"])
        for d in results:
            w.writerows(d["tuning_rows"])
    print("\n".join(lines), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", type=int, nargs="*", default=None)
    ap.add_argument("--tune", type=int, default=500)
    ap.add_argument("--test", type=int, default=500)
    ap.add_argument("--procs", type=int, default=2)
    ap.add_argument("--out", default=RESULTS)
    ap.add_argument("--skip-checks", action="store_true")
    a = ap.parse_args()
    cases = a.cases if a.cases else list(range(len(CASES)))
    checks = []
    if not a.skip_checks:
        k = 0
        n, variant = CASES[k]
        S = make_setting(n, variant)
        graphs = {("true", tp): VillageGraph(S.tparams[tp], "true") for tp in sorted(set(S.vtype))}
        pl = Planner(S.common, n, graphs, S.vtype)
        # the first 100 of the 500 run_large test paths (the draws of a 500-path set, not of a 100-path set)
        Ue = uniforms(np.random.default_rng(SEED), 500, S.common.T, n)
        t = time.time()
        run_checks(pl, S, {}, Ue, checks)
        checks.append("checks took %.0f s" % (time.time() - t))
        print("\n".join(checks), flush=True)
    jobs = [(k, a.tune, a.test, a.out) for k in cases]
    results = []
    with Pool(min(a.procs, len(cases), 4)) as pool:
        for d in pool.imap_unordered(run_case, jobs):
            print("done", d["name"], "%.0f s" % d["seconds"], flush=True)
            results.append(d)
    write_outputs(results, checks, a.out)


if __name__ == "__main__":
    main()
