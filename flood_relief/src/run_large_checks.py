"""Checks of large.py, written to ../results/large_checks.txt. Failures are printed and kept; nothing is loosened.

  1. choose_joint against brute-force enumeration (random small cases, exact ties included);
  2. tiny instances of checks.TINY (n = 2): bound <= exact optimum <= exact cost of the policies; tree bound >= Markov
     bound and <= exact optimum; re-optimised bound at random later states <= exact cost-to-go from that state;
  3. base case n = 3 (Params()): new Markov bound at the old optimiser's prices equals the old bound; re-optimised
     bound at t = 0 against the initial Markov bound; fixed price with the old prices reproduces 20.301 on the same
     10000 paths; identical village types reproduce the homogeneous model.
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import json  # noqa: E402
import sys  # noqa: E402
from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
RESULTS = os.path.join(HERE, "..", "results")


def tiny_job(k):
    from checks import TINY
    from large_checks import tiny_checks
    label = list(TINY.keys())[k]
    r = tiny_checks(label, TINY[label])
    return r


def base_checks():
    from bound import maximise_bound
    from large import CasePolicy, Planner, Setting, evaluate, uniforms, simulate
    from model import Params
    from village import VillageGraph
    p = Params()
    n = 3
    out = {}
    g_true = VillageGraph(p, "true")
    g_static = VillageGraph(p, "static")
    old = maximise_bound(g_true, iters=400)
    x_old = np.stack([old["mu"], old["nu"], old["eta"]]).reshape(-1)
    graphs = {("true", "safe"): g_true, ("static", "safe"): g_static}
    pl = Planner(p, n, graphs, ["safe"] * n)
    rc, hier, lays, Dfood, Kt = pl._problem("true", True, True, 0, [0] * n, p.F0, 0)
    b_old_prices = evaluate(lays, rc, hier, x_old, Dfood, Kt, p.M, True, True, grad=False)[0]
    mk = pl.base_prices("true", True, True)
    out["old_bound_bound_py"] = old["best_bound"]
    out["old_bound_upper"] = old["upper"]
    out["new_value_at_old_prices"] = float(b_old_prices)
    out["new_markov_optimiser"] = mk["best"]
    out["new_markov_upper"] = mk["upper"]
    rb = pl.bound_at("true", True, True, 0, [0] * n, p.F0, 0)
    out["reoptimised_t0"] = rb["best"]
    out["reoptimised_t0_minus_markov"] = rb["best"] - mk["best"]
    U = uniforms(np.random.default_rng(20260), 10000, p.T, n)
    S = Setting("base_n3", n, p, {"safe": p}, ["safe"] * n)
    pl_old = Planner(p, n, graphs, ["safe"] * n)
    pl_old._base[("true", True, True)] = dict(x=x_old, best=old["best_bound"], upper=old["upper"], gap=0.0,
                                             iters=0, hit_cap=False, converged=True)
    c, v = simulate(S, CasePolicy(pl_old, "fixed_price"), U)
    out["fixed_price_old_prices_mean"] = float(c.mean())
    out["fixed_price_old_prices_se"] = float(c.std(ddof=1) / np.sqrt(len(c)))
    out["fixed_price_old_prices_violations"] = v
    c2, _ = simulate(S, CasePolicy(pl, "fixed_price"), U)
    out["fixed_price_own_prices_mean"] = float(c2.mean())
    gi = {(k, t): (g_true if k == "true" else g_static) for k in ("true", "static") for t in ("safe", "exposed", "refuge")}
    pi = Planner(p, n, gi, ["safe", "exposed", "refuge"])
    out["identical_types_bound"] = pi.base_prices("true", True, True)["best"]
    out["homogeneous_bound"] = mk["best"]
    Ui = uniforms(np.random.default_rng(20260), 2000, p.T, n)
    Si = Setting("ident", n, p, {"safe": p, "exposed": p, "refuge": p}, ["safe", "exposed", "refuge"])
    ci, _ = simulate(Si, CasePolicy(pi, "fixed_price"), Ui)
    ch, _ = simulate(S, CasePolicy(pl, "fixed_price"), Ui)
    out["identical_types_max_path_diff_2000"] = float(np.abs(ci - ch).max())
    return out


def main():
    lines = []
    P = lines.append
    P("Checks of large.py (MODEL.md section 5 and 6 extension). Failures are shown as they are.")
    from large_checks import check_dp
    dp = check_dp(cases=3000)
    P("1. choose_joint against enumeration: %s" % dp)
    with Pool(4) as pool:
        tiny = pool.map(tiny_job, range(6))
    P("2. tiny instances (n = 2, exact)")
    for r in tiny:
        keys = ["optimum", "markov_bound", "markov_upper", "tree_bound", "tree_upper", "reprice", "fixed_price",
                "myopic", "reprice_no_loss", "reprice_static", "static_myopic"]
        P("   %s" % r["name"])
        P("      " + " ".join("%s=%.4f" % (k, r[k]) for k in keys))
        P("      flags: bound_le_opt=%s tree_ge_markov=%s tree_le_opt=%s policies_ge_opt=%s states_ok=%s "
          "passed=%s" % (r["bound_le_opt"], r["tree_ge_markov"], r["tree_le_opt"], r["policies_ge_opt"],
                         r["states_ok"], r["passed"]))
        for s in r["state_checks"]:
            P("      state t=%d: bound %.5f <= exact cost-to-go %.5f : %s" % (s["t"], s["bound"], s["exact_ctg"],
                                                                         s["ok"]))
    base = base_checks()
    P("3. base case n = 3")
    for k, v in base.items():
        P("   %s: %s" % (k, v))
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, "large_checks.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
