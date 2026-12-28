"""Recomputes selected comparison policies with better optimised prices: a decision whose prices miss the tolerance is
continued with fallback steps (Planner.retry). All other decisions are as in run_large.py. The paths are those of
run_large.py, split over processes. Writes ../results/large_retry.txt next to the first-pass values."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import json                                              # noqa: E402
from multiprocessing import Pool                         # noqa: E402

import numpy as np                                       # noqa: E402

from large import CasePolicy, Planner, make_setting, simulate, uniforms  # noqa: E402
from run_large import CASES, PARTS, RESULTS, SEED, case_name  # noqa: E402
from village import VillageGraph                         # noqa: E402

CELLS = [(6, "reprice_static"), (3, "reprice_no_loss")]
PATHS, PARTS_N = 500, 4


def job(a):
    k, mode, part = a
    n, variant = CASES[k]
    S = make_setting(n, variant)
    graphs = {(kind, tp): VillageGraph(S.tparams[tp], kind) for tp in set(S.vtype) for kind in ("true", "static")}
    pl = Planner(S.common, n, graphs, S.vtype, cap=40.0, tol=1e-3)
    pl.retry = True
    U = uniforms(np.random.default_rng(SEED), PATHS, S.common.T, n)
    ix = np.arange(PATHS)[part::PARTS_N]
    c, v = simulate(S, CasePolicy(pl, mode), tuple(u[ix] for u in U), strict=True)
    return ix, c, [s["gap"] for s in pl.dstats], sum(v.values())


def main():
    out = []
    with Pool(4) as pool:
        for k, mode in CELLS:
            new, gaps, viol = np.empty(PATHS), [], 0
            for ix, c, g, v in pool.imap_unordered(job, [(k, mode, j) for j in range(PARTS_N)]):
                new[ix] = c
                gaps += g
                viol += v
            z = np.load(os.path.join(PARTS, case_name(k) + ".npz"))
            np.savez(os.path.join(PARTS, case_name(k) + "_" + mode + "_retry.npz"), cost=new)
            r, first = z["reprice"], z[mode]
            d = new - r
            out.append("%s %s: first pass %.3f; continued %.3f; minus reprice %.3f (SE %.3f); paths changed %d; "
                       "max gap %.2e; decisions above tolerance %d; violations %d" % (
                           case_name(k), mode, first.mean(), new.mean(), d.mean(), d.std(ddof=1) / np.sqrt(PATHS),
                           int((new != first).sum()), max(gaps), sum(g > 1e-3 for g in gaps), viol))
            print(out[-1], flush=True)
    with open(os.path.join(RESULTS, "large_retry.txt"), "w") as f:
        f.write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
