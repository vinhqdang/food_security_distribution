"""Runs all checks and the comparison of policies. Writes ../results/first_run.csv and ../results/first_run.txt.

Policies (all see the same news and have the same trucks, drones and food):
  price          MODEL.md section 5
  zero_price     the same with all prices set to zero: later value of vehicles and food is ignored in the plan
  no_loss_price  the same without the later charges for a cut-off truck or a lost drone
  myopic         true beliefs; minimises expected hunger of this and the next period
  static_roads   price policy planned with roads that never change after the last sighting
  static_myopic  myopic policy with that same wrong belief
  separate       price policy that believes roads and headcounts follow two independent waters
  no_delivery    sends nothing (scale only)
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import csv                                              # noqa: E402
import sys                                              # noqa: E402
from multiprocessing import Pool                        # noqa: E402

import numpy as np                                      # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
RESULTS = os.path.join(HERE, "..", "results")

from bound import maximise_bound                        # noqa: E402
from checks import (TINY, check_detect, check_marginal_laws, check_perturbations, check_sep_kernel,  # noqa: E402
                    check_single_village, paths_uniforms, tiny_instance)
from model import Params, simulate                      # noqa: E402
from policy import MyopicPolicy, NoDeliveryPolicy, PricePolicy  # noqa: E402
from prop1 import check_a, check_b_capped, check_b_general, example_check  # noqa: E402
from village import VillageGraph                        # noqa: E402

PATHS = 10000
SEED = 20260
STRONG = dict(a=(0.02, 0.6), g=(0.02, 0.6))
SETTINGS = [
    ("strong water, W0=1", dict(STRONG)),
    ("strong water, W0=0", dict(STRONG, W0=0)),
    ("base", {}),
    ("M=2", dict(M=2)),
    ("F_t=12", dict(F=12)),
    ("calm roads a(1)=.05", dict(a=(0.05, 0.05))),
    ("calm headcounts g(1)=.05", dict(g=(0.05, 0.05))),
]
POLS = ["price", "zero_price", "no_loss_price", "myopic", "static_roads", "static_myopic", "separate", "no_delivery"]


def run_setting(item):
    name, kw = item
    p = Params(label=name, **kw)
    gT, gS, gP = (VillageGraph(p, k) for k in ("true", "static", "sep"))
    rT, rS, rP = (maximise_bound(g, iters=400) for g in (gT, gS, gP))
    rV = maximise_bound(gT, iters=400, zcharge=False, lostfut=False)
    zero = np.zeros((p.T, 2))
    pr = lambda r: (r["mu"], r["nu"], r["eta"])  # noqa: E731
    pols = {
        "price": PricePolicy(gT, *pr(rT)),
        "zero_price": PricePolicy(gT, zero, zero, zero),
        "no_loss_price": PricePolicy(gT, *pr(rV), zcharge=False, lostfut=False),
        "myopic": MyopicPolicy(gT),
        "static_roads": PricePolicy(gS, *pr(rS)),
        "static_myopic": MyopicPolicy(gS),
        "separate": PricePolicy(gP, *pr(rP)),
        "no_delivery": NoDeliveryPolicy(),
    }
    U = paths_uniforms(np.random.default_rng(SEED), PATHS, p)
    c, viol = {}, 0
    for k in POLS:
        c[k], v, _, _ = simulate(p, pols[k], *U)
        viol += sum(v.values())
    rows = []
    for k in POLS:
        d = c[k] - c["price"]
        rows.append([name, k, c[k].mean(), c[k].std(ddof=1) / PATHS ** .5, d.mean(), d.std(ddof=1) / PATHS ** .5])
    return dict(name=name, rows=rows, bound=rT["best_bound"], upper=rT["upper"], viol=viol,
                nodes=dict(true=gT.n_nodes(), static=gS.n_nodes(), sep=gP.n_nodes()))


def tiny_task(label):
    r = tiny_instance(TINY[label], label)
    pert = check_perturbations(r, n_draws=200)
    r.pop("_prices")
    return r, pert


def main():
    lines = ["Base numbers are invented for illustration. Cost = expected total hunger cost."]
    P = lines.append
    with Pool(4) as pool:
        fs = [pool.apply_async(run_setting, (s,)) for s in SETTINGS]
        ft = [pool.apply_async(tiny_task, (k,)) for k in TINY]
        fc = [(f.__name__, pool.apply_async(f)) for f in
              (check_single_village, check_detect, check_a, example_check, check_b_capped, check_b_general)]
        ps = [Params(), Params(**STRONG), Params(W0=0, **STRONG)]
        fc += [("%s W0=%d a=%s" % (f.__name__, p.W0, p.a), pool.apply_async(f, (p,)))
               for f in (check_marginal_laws, check_sep_kernel) for p in ps]
        P("\n== Checks ==")
        for name, f in fc:
            P("%s: %s" % (name, f.get()))
        P("\n== Tiny instances (n=2): exact optimum, exact cost of every policy ==")
        for f in ft:
            r, pert = f.get()
            P(", ".join("%s %s" % (k, "%.4f" % v if isinstance(v, float) else v) for k, v in r.items()))
            P("   bounds at perturbed prices: min %.4f max %.4f, all <= optimum: %s"
              % (pert["min"], pert["max"], pert["passed"]))
        P("\n== Comparison: %d paths, common random numbers, paired differences to price ==" % PATHS)
        rows = []
        for f in fs:
            r = f.get()
            P("-- %s: lower bound %.3f (optimiser upper value %.3f), violations %d, nodes %s"
              % (r["name"], r["bound"], r["upper"], r["viol"], r["nodes"]))
            for row in r["rows"]:
                P("   %-14s %8.3f (SE %.3f)   minus price %8.3f (SE %.3f)" % tuple(row[1:]))
                rows.append(row + [r["bound"], r["viol"]])
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, "first_run.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["setting", "policy", "mean_cost", "se", "diff_vs_price", "diff_se", "lower_bound",
                    "violations_all_policies"])
        w.writerows(rows)
    with open(os.path.join(RESULTS, "first_run.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
