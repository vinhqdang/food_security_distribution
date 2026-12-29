"""Diagnosis of the fixed-price policy in the fleet experiment (MODEL.md section 6, "Looking ahead with the whole
fleet", paragraph "Diagnosis").

Cases: (n, variant) = (20, data), (10, data), (10, data_slow), (10, data_calm), with the public-data parameters of
data_setting (run_data_cases.py). Paths: 400 new paths with seed SEED + 4 (SEED = 20260, run_large.py). These paths
are not used for any test.

Per case, all policies on the same paths:
  fixed        fixed-price policy (Planner.fixed with the Markov prices of the true model).
  cap j        fixed prices, except that the period-0 action is the cheapest joint action (choose_joint, true
               limits) in which only the first j exposed villages in index order may receive a truck. All
               villages of one type start in the same state, so this is the same as at most j trucks to exposed
               villages. Periods 1 on: fixed prices. j runs from 0 to M.
  k missing    cap 0 in period 0; in periods 1 and 2 the number of trucks available is reduced by k (never below
               the number of trucks already cut off). Each row also gives the change from k - 1 missing trucks.

Printed: the expected cost of each policy, paired differences to the reference with standard errors, and the
fixed prices of the trucks, drones and food for each period (index 0 = falling water, 1 = rising water).

Output: results/diagnosis.txt, one block per case, written after each case finishes.

Usage (from the src directory):
  python run_diagnosis.py                  # four cases, one process (default)
  python run_diagnosis.py --procs 2        # cases in parallel
  python run_diagnosis.py --out <folder>   # other output folder (default ../results)
"""

import argparse
import contextlib
import os
from multiprocessing import Pool

import numpy as np

from large import CasePolicy, Planner, choose_joint, evaluate, simulate, uniforms
from run_data_cases import data_setting
from run_large import SEED
from village import VillageGraph

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "..", "results")
PATHS = 400
PATH_SEED = SEED + 4
CASES = [(20, "data"), (10, "data"), (10, "data_slow"), (10, "data_calm")]
MISSING_PERIODS = (1, 2)            # periods in which trucks can be missing


def se(d):
    return d.std(ddof=1) / np.sqrt(len(d))


class DiagPolicy(CasePolicy):
    """Fixed-price policy with an optional forced period-0 action and an optional number of missing trucks."""

    def __init__(self, pl, first=None, missing=0):
        super().__init__(pl, "fixed_price")
        self.first = first
        self.missing = missing

    def act(self, t, W, Z, D, lost):
        if t == 0 and self.first is not None:
            self.acts = list(self.first)
            return list(self.acts)
        key = (t, tuple(self.nodes), tuple(Z), D, lost)
        if key not in self.cache:
            pl = self.pl
            old = pl.p
            if self.missing and t in MISSING_PERIODS:
                pl.p = old.with_(M=max(sum(Z), old.M - self.missing))
            try:
                self.cache[key] = [int(a) for a in pl.fixed("true", True, True, t, self.nodes, Z, D, lost)]
            finally:
                pl.p = old
        self.acts = list(self.cache[key])
        return list(self.acts)


def first_period_choices(pl):
    """Period-0 joint action for j = 0..M: only the first j exposed villages (index order) may receive a truck.

    Uses the true-model graphs, the Markov optimum (Planner._warm) and the period-0 problem (Planner._problem);
    these helpers are private to large.py."""
    n = pl.n
    nodes = [0] * n
    rc, hier, lays, dfood, kt = pl._problem("true", True, True, 0, nodes, pl.p.F0, 0)
    x = pl._warm("true", True, True, 0)
    store = evaluate(lays, rc, hier, x, dfood, kt, pl.p.M, True, True, grad=False)[2]
    exposed = [i for i in range(n) if pl.vtype[i] == "exposed"]
    out = {}
    for j in range(pl.p.M + 1):
        options = []
        for i in range(n):
            tp = pl.vtype[i]
            layer = pl.lay("true", tp).lay[0]
            li = pl.graph_of("true", i).local[0]
            pv = layer.pad[li][layer.valid[li]]
            if i in exposed[j:]:
                pv = pv[[a not in (1, 2) for a in layer.opt_act[pv]]]
            options.append((layer.opt_act[pv], store[tp][0][0][:, 0][pv]))
        out[j] = choose_joint(options, pl.p.M, kt, pl.p.F0)
    return out


def run_case(case):
    n, variant = case
    S = data_setting(n, variant)
    graphs = {("true", tp): VillageGraph(S.tparams[tp], "true") for tp in set(S.vtype)}
    pl = Planner(S.common, n, graphs, S.vtype)
    U = uniforms(np.random.default_rng(PATH_SEED), PATHS, S.common.T, n)

    def run(policy):
        return simulate(S, policy, U, strict=True)[0]

    lines = ["== n%d_%s M=%d types %s" % (n, variant, S.common.M, "".join(t[0] for t in S.vtype))]
    x = pl.base_prices()["x"].reshape(3, S.common.T, 2).round(2)
    lines.append("truck prices (falling,rising) " + str(x[0].tolist()))
    lines.append("drone prices (falling,rising) " + str(x[1].tolist()))
    lines.append("food " + str(x[2].tolist()))

    fixed = run(DiagPolicy(pl))
    lines.append("fixed %.2f" % fixed.mean())
    choices = first_period_choices(pl)
    for j, a in choices.items():
        c = run(DiagPolicy(pl, first=a))
        d = c - fixed
        lines.append("cap %d: %s %.2f (%+.2f se %.2f)" % (j, "".join(map(str, a)), c.mean(), d.mean(), se(d)))
    prev = run(DiagPolicy(pl, first=choices[0]))
    for k in range(1, S.common.M + 1):
        c = run(DiagPolicy(pl, first=choices[0], missing=k))
        d = c - prev
        lines.append("%d trucks missing in periods 1-2: %.2f, last truck adds %.2f se %.2f"
                     % (k, c.mean(), d.mean(), se(d)))
        prev = c
    return lines


def write_output(out, blocks):
    head = ("Diagnosis of the fixed-price policy with trucks sent to exposed villages in period 0, and of trucks "
            "missing in periods 1 and 2. %d paths, seed %d (run_diagnosis.py)." % (PATHS, PATH_SEED))
    with open(os.path.join(out, "diagnosis.txt"), "w") as f:
        f.write(head + "\n\n" + "\n\n".join("\n".join(b) for b in blocks) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default=RESULTS, help="output folder (default ../results)")
    ap.add_argument("--procs", type=int, default=1, help="processes (default 1)")
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    blocks = []
    if a.procs > 1:
        pool_cm = Pool(a.procs)
    else:
        pool_cm = contextlib.nullcontext()
    with pool_cm as pool:
        results = pool.imap(run_case, CASES) if a.procs > 1 else map(run_case, CASES)
        for lines in results:
            blocks.append(lines)
            write_output(out, blocks)
            print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
