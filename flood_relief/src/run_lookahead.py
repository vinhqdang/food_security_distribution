"""Stronger simple rules, added after an independent check of run_large.py found that its myopic policy is weak: it sees
one period ahead and, when two loads cost the same over that horizon, takes the smaller one.
Rule (h, tie): expected hunger of this period and the next h periods with no later deliveries, allocated jointly and
exactly; ties go to the smaller load ('small', as in run_large.py) or to the larger load ('large').
Same paths as run_large.py. (1, small) must reproduce its myopic (true belief) and static_myopic costs exactly.
Writes ../results/large_lookahead.txt and .csv. All rules are listed; none is selected."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import csv                                               # noqa: E402

import numpy as np                                       # noqa: E402

from large import LOAD, CasePolicy, Planner, choose_joint, make_setting, simulate, uniforms  # noqa: E402
from run_large import CASES, PARTS, RESULTS, SEED, case_name  # noqa: E402
from village import VillageGraph, hunger_vec             # noqa: E402

RULES = [(k, h, tie) for k in ("true", "static") for h in (1, 2, 5) for tie in ("small", "large")]


def lookahead_costs(g, h):
    """Per layer, option costs over periods t..t+h with no deliveries after t (action 0 later)."""
    T, hv = g.T, hunger_vec(0)
    V = [np.array([g.nodes_B[i] @ hv for i in L.ids]) for L in g.layers]      # k = 0: the period's own hunger
    none = [np.flatnonzero(np.asarray(L.opt_act) == 0) for L in g.layers]
    for t, L in enumerate(g.layers):
        assert np.array_equal(np.asarray(L.opt_node)[none[t]], np.arange(len(L.ids)))
    for k in range(1, h + 1):
        Q = [np.asarray(L.opt_base, float).copy() for L in g.layers]
        for t in range(T - 1):
            L = g.layers[t]
            Q[t] += np.bincount(L.e_opt, weights=L.e_w * V[t + 1][L.e_child], minlength=len(L.opt_act))
        V = [Q[t][none[t]] for t in range(T)]
    return Q


class LookaheadPolicy(CasePolicy):
    def __init__(self, pl, kind, h, tie):
        super().__init__(pl, "myopic" if kind == "true" else "static_myopic")
        self.h, self.tie, self.tab = h, tie, {}

    def act(self, t, W, Z, D, lost):
        pl, opts = self.pl, []
        for i, nid in enumerate(self.nodes):
            g, tp = pl.graph_of(self.kind, i), self.pl.vtype[i]
            if tp not in self.tab:
                self.tab[tp] = lookahead_costs(g, self.h)
            Ls = pl.lay(self.kind, tp).lay[t]
            li = g.local[nid]
            pv = Ls.pad[li][Ls.valid[li]]
            if self.tie == "large":
                pv = pv[np.argsort([-LOAD[a] for a in Ls.opt_act[pv]], kind="stable")]
            opts.append((Ls.opt_act[pv], self.tab[tp][t][pv]))
        self.acts = [int(a) for a in choose_joint(opts, pl.p.M - sum(Z), pl.p.K - lost, D)]
        return list(self.acts)


def main():
    lines, rows = [__doc__.split("\n\n")[0].strip(), ""], []
    for k, (n, variant) in enumerate(CASES):
        z = np.load(os.path.join(PARTS, case_name(k) + ".npz"))
        S = make_setting(n, variant)
        graphs = {(kd, tp): VillageGraph(S.tparams[tp], kd) for tp in set(S.vtype) for kd in ("true", "static")}
        pl = Planner(S.common, n, graphs, S.vtype)
        P = len(z["reprice"])
        U = uniforms(np.random.default_rng(SEED), P, S.common.T, n)
        r, f = z["reprice"], z["fixed_price"]
        lines.append("== %s: reprice %.3f, fixed_price %.3f" % (case_name(k), r.mean(), f.mean()))
        for kind, h, tie in RULES:
            c, v = simulate(S, LookaheadPolicy(pl, kind, h, tie), U, strict=True)
            if (h, tie) == (1, "small"):
                assert np.array_equal(c, z["myopic" if kind == "true" else "static_myopic"])
            se = lambda d: d.std(ddof=1) / np.sqrt(P)  # noqa: E731
            lines.append("   %-6s h=%d ties %-5s mean %8.3f  minus reprice %7.3f (%.3f)  minus fixed %7.3f (%.3f)"
                         "  reprice lower by %5.1f%%" % (kind, h, tie, c.mean(), (c - r).mean(), se(c - r),
                                                        (c - f).mean(), se(c - f), 100 * (1 - r.mean() / c.mean())))
            rows.append([case_name(k), kind, h, tie, c.mean(), se(c), (c - r).mean(), se(c - r), (c - f).mean(),
                         se(c - f), sum(v.values())])
        print("\n".join(lines[-len(RULES) - 1:]), flush=True)
    with open(os.path.join(RESULTS, "large_lookahead.txt"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    with open(os.path.join(RESULTS, "large_lookahead.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["case", "belief", "h", "ties", "mean", "se", "minus_reprice", "se", "minus_fixed", "se", "violations"])
        w.writerows(rows)


if __name__ == "__main__":
    main()
