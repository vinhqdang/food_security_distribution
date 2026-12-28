"""Experiment of MODEL.md section 6, "Next experiment: 10 to 20 villages": eight cases, seven policies, common random
numbers within a case, paired differences to the re-priced policy.

Usage (from the src directory):
  python run_large.py --cases 0 1 --paths 500      # computes the listed cases, writes ../results/large_parts/
  python run_large.py --report                      # assembles ../results/large_run.csv and large_run.txt

Cases: 0..3 are n = 10 (base, trucks x2, food x2, strong water); 4..7 the same for n = 20.
Each case writes its cost arrays (npz) and a JSON summary; --report reads all parts present.
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse                                          # noqa: E402
import json                                              # noqa: E402
import sys                                               # noqa: E402
import time                                              # noqa: E402
from multiprocessing import Pool                         # noqa: E402

import numpy as np                                       # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
RESULTS = os.path.join(HERE, "..", "results")
PARTS = os.path.join(RESULTS, "large_parts")

from large import CasePolicy, Planner, Setting, VARIANTS, make_setting, simulate, uniforms  # noqa: E402
from village import VillageGraph  # noqa: E402


SEED = 20260
CASES = [(n, v) for n in (10, 20) for v in VARIANTS]
POLICIES = ["reprice", "fixed_price", "reprice_no_loss", "reprice_static", "myopic", "static_myopic", "no_delivery"]


def case_name(k):
    n, v = CASES[k]
    return "n%d_%s" % (n, v)


def run_case(args):
    k, paths = args
    n, variant = CASES[k]
    S = make_setting(n, variant)
    t_case = time.time()
    graphs = {}
    for tp in sorted(set(S.vtype)):
        for kind in ("true", "static"):
            graphs[(kind, tp)] = VillageGraph(S.tparams[tp], kind)
    pl = Planner(S.common, n, graphs, S.vtype, cap=40.0, tol=1e-3)
    T = S.common.T
    bounds = {}
    t = time.time()
    mk = pl.base_prices("true", True, True)
    bounds["markov"] = dict(lower=mk["best"], upper=mk["upper"], gap=mk["gap"], iters=mk["iters"],
                            hit_cap=mk["hit_cap"], seconds=time.time() - t)
    t = time.time()
    tr = pl.tree_bound("true", True, True, max_iter=800)
    bounds["tree"] = dict(lower=tr["best"], upper=tr["upper"], gap=tr["gap"], iters=tr["iters"],
                          hit_cap=tr["hit_cap"], markov_start=tr["markov_start"], seconds=time.time() - t)
    U = uniforms(np.random.default_rng(SEED), paths, T, n)
    costs, viol, stats = {}, {}, {}
    for mode in POLICIES:
        before = len(pl.dstats)
        pol = CasePolicy(pl, mode)
        t = time.time()
        c, v = simulate(S, pol, U, strict=True)
        el = time.time() - t
        new = pl.dstats[before:]
        costs[mode] = c
        viol[mode] = v
        sec = [s["seconds"] for s in new]
        gaps = [s["gap"] for s in new]
        stats[mode] = dict(seconds=el, calls=pol.calls, cache_hits=pol.hits, uncached=len(new),
                           sec_per_uncached=float(np.mean(sec)) if sec else None,
                           sec_max=float(np.max(sec)) if sec else None,
                           gap_mean=float(np.mean(gaps)) if gaps else None,
                           gap_max=float(np.max(gaps)) if gaps else None,
                           not_converged=int(sum(not s["converged"] for s in new)),
                           hit_cap=int(sum(s["hit_cap"] for s in new)),
                           iters_mean=float(np.mean([s["iters"] for s in new])) if new else None,
                           reset_count=int(pol.reset_count))
    os.makedirs(PARTS, exist_ok=True)
    name = case_name(k)
    np.savez(os.path.join(PARTS, name + ".npz"), **{m: costs[m] for m in POLICIES})
    summ = dict(case=name, n=n, variant=variant, paths=paths, M=S.common.M, K=S.common.K, F0=S.common.F0,
                F=S.common.F, types=S.vtype, bounds=bounds, violations=viol, stats=stats,
                seconds=time.time() - t_case)
    with open(os.path.join(PARTS, name + ".json"), "w") as f:
        json.dump(summ, f, indent=1, default=float)
    return name


def refine_tree(args):
    """Recomputes only the tree bound of a finished case with more cutting-plane iterations (the first run stops
    at 800). The earlier value is kept under bounds['tree_first']."""
    k, max_iter = args
    n, variant = CASES[k]
    S = make_setting(n, variant)
    graphs = {}
    for tp in sorted(set(S.vtype)):
        for kind in ("true", "static"):
            graphs[(kind, tp)] = VillageGraph(S.tparams[tp], kind)
    pl = Planner(S.common, n, graphs, S.vtype, cap=40.0, tol=1e-3)
    jp = os.path.join(PARTS, case_name(k) + ".json")
    summ = json.load(open(jp))
    t = time.time()
    tr = pl.tree_bound("true", True, True, max_iter=max_iter)
    summ["bounds"].setdefault("tree_first", summ["bounds"]["tree"])
    summ["bounds"]["tree"] = dict(lower=tr["best"], upper=tr["upper"], gap=tr["gap"], iters=tr["iters"],
                                  hit_cap=tr["hit_cap"], markov_start=tr["markov_start"],
                                  seconds=time.time() - t, max_iter=max_iter)
    with open(jp, "w") as f:
        json.dump(summ, f, indent=1, default=float)
    return case_name(k)


def report():
    rows, lines = [], []
    P = lines.append
    P("Large experiment (MODEL.md section 6, next experiment). Cost = expected total hunger cost.")
    P("Paired differences are per path, common random numbers within a case; SE = sd / sqrt(paths).")
    P("reprice: Markov prices re-optimised at every period from the actual state (bound of the remaining problem),")
    P("current-period charges removed. fixed_price: Markov prices from t = 0. reprice_no_loss: without later charges")
    P("for cut-off trucks and lost drones. reprice_static: re-priced on the static-road belief graph.")
    P("bound: Markov (prices on current water) and tree (prices on the water history) bounds at t = 0, with the")
    P("LP upper value of the cutting-plane model; gap = (reprice - tree bound) / tree bound.")
    P("The LP upper value limits the best tree bound, not the optimal cost: the optimal cost lies anywhere between the")
    P("tree lower value and the cost of the best policy. The myopic policy here is weak; stronger simple rules are in")
    P("large_lookahead.txt. Two comparison cells recomputed with a longer price optimisation are in large_retry.txt.")
    csv_rows = []
    header = ["case", "n", "variant", "policy", "paths", "mean_cost", "se", "diff_vs_reprice", "diff_se",
              "markov_lower", "markov_upper", "tree_lower", "tree_upper", "gap_reprice_to_tree",
              "sec_per_uncached_decision", "uncached_decisions", "cache_hits", "gap_bound_upper_mean",
              "gap_bound_upper_max", "not_converged", "hit_cap_decisions", "violations"]
    for k in range(len(CASES)):
        name = case_name(k)
        jp = os.path.join(PARTS, name + ".json")
        if not os.path.exists(jp):
            P("")
            P("== %s: MISSING (not run)" % name)
            continue
        summ = json.load(open(jp))
        cz = np.load(os.path.join(PARTS, name + ".npz"))
        costs = {m: cz[m] for m in POLICIES}
        Pn = len(costs["reprice"])
        b, tb = summ["bounds"]["markov"], summ["bounds"]["tree"]
        P("")
        P("== %s (n=%d, %s): paths %d, M=%d K=%d F0=%d F=%d, types %s" % (
            name, summ["n"], summ["variant"], Pn, summ["M"], summ["K"], summ["F0"], summ["F"],
            {t: summ["types"].count(t) for t in ("safe", "exposed", "refuge")}))
        P("   Markov bound %.3f (LP upper %.3f, gap %.2e, hit cap %s); tree bound %.3f (LP upper %.3f, gap %.2e, "
          "hit cap %s, started from Markov %.3f)" % (b["lower"], b["upper"], b["gap"], b["hit_cap"],
                                                  tb["lower"], tb["upper"], tb["gap"], tb["hit_cap"],
                                                  tb["markov_start"]))
        first = tb.get("max_iter", None)
        tf = summ["bounds"].get("tree_first")
        P("   tree bound: %d cutting-plane iterations%s; first pass (800 iterations, no fallback step): lower %s, "
          "LP upper %s" % (tb["iters"], (" (limit %d)" % first) if first else "",
                           "%.3f" % tf["lower"] if tf else "-", "%.3f" % tf["upper"] if tf else "-"))
        P("   gap of reprice to the tree bound (reprice mean - tree lower) / tree lower: %.2f%%"
          % (100.0 * (costs["reprice"].mean() - tb["lower"]) / tb["lower"]))
        P("   %-16s %10s %8s %16s %12s %10s %12s" % ("policy", "mean", "SE", "minus reprice", "sec/decision",
                                                     "decisions", "viol"))
        r = costs["reprice"]
        for m in POLICIES:
            c = costs[m]
            d = c - r
            se = c.std(ddof=1) / np.sqrt(Pn)
            dse = d.std(ddof=1) / np.sqrt(Pn)
            st = summ["stats"][m]
            sec = st["sec_per_uncached"]
            gap_tree = (c.mean() - tb["lower"]) / tb["lower"]
            P("   %-16s %10.3f %8.3f %8.3f (%5.3f) %12s %10s %12s" % (
                m, c.mean(), se, d.mean(), dse,
                ("%.3f" % sec) if sec is not None else "-",
                ("%d" % st["uncached"]) if m.startswith("reprice") else "-",
                sum(summ["violations"][m].values())))
            csv_rows.append([name, summ["n"], summ["variant"], m, Pn, c.mean(), se, d.mean(), dse,
                             b["lower"], b["upper"], tb["lower"], tb["upper"], gap_tree, sec, st["uncached"],
                             st["cache_hits"], st["gap_mean"], st["gap_max"], st["not_converged"],
                             st["hit_cap"], sum(summ["violations"][m].values())])
        st = summ["stats"]["reprice"]
        P("   reprice re-pricing: %d uncached decisions, cache hits %d, relative gap bound-to-LP-upper mean %s max %s, "
          "not converged %d, decisions at price cap %d" % (
              st["uncached"], st["cache_hits"],
              "%.2e" % st["gap_mean"] if st["gap_mean"] is not None else "-",
              "%.2e" % st["gap_max"] if st["gap_max"] is not None else "-",
              st["not_converged"], st["hit_cap"]))
        P("   reprice_static re-pricing: %d uncached decisions, gap mean %s max %s, not converged %d, at cap %d" % (
            summ["stats"]["reprice_static"]["uncached"],
            "%.2e" % summ["stats"]["reprice_static"]["gap_mean"]
            if summ["stats"]["reprice_static"]["gap_mean"] is not None else "-",
            "%.2e" % summ["stats"]["reprice_static"]["gap_max"]
            if summ["stats"]["reprice_static"]["gap_max"] is not None else "-",
            summ["stats"]["reprice_static"]["not_converged"], summ["stats"]["reprice_static"]["hit_cap"]))
        P("   reprice_no_loss re-pricing: %d uncached decisions, gap mean %s max %s, not converged %d, at cap %d" % (
            summ["stats"]["reprice_no_loss"]["uncached"],
            "%.2e" % summ["stats"]["reprice_no_loss"]["gap_mean"]
            if summ["stats"]["reprice_no_loss"]["gap_mean"] is not None else "-",
            "%.2e" % summ["stats"]["reprice_no_loss"]["gap_max"]
            if summ["stats"]["reprice_no_loss"]["gap_max"] is not None else "-",
            summ["stats"]["reprice_no_loss"]["not_converged"], summ["stats"]["reprice_no_loss"]["hit_cap"]))
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, "large_run.csv"), "w", newline="") as f:
        import csv
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(csv_rows)
    with open(os.path.join(RESULTS, "large_run.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", type=int, nargs="*", default=None)
    ap.add_argument("--paths", type=int, default=500)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--refine-tree", type=int, default=0, metavar="ITERS",
                    help="recompute the tree bound of the selected finished cases with this many iterations")
    a = ap.parse_args()
    if a.report:
        report()
        return
    cases = a.cases if a.cases else list(range(len(CASES)))
    if a.refine_tree:
        with Pool(min(a.procs, len(cases), 4)) as pool:
            for name in pool.imap_unordered(refine_tree, [(k, a.refine_tree) for k in cases]):
                print("refined tree", name, flush=True)
        return
    with Pool(min(a.procs, len(cases), 4)) as pool:
        for name in pool.imap_unordered(run_case, [(k, a.paths) for k in cases]):
            print("done", name, flush=True)


if __name__ == "__main__":
    main()
