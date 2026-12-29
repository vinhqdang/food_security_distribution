"""Follow-up to run_data_cases.py, decided after seeing its results (MODEL.md section 6), on the same 2,000 test paths.

fixed_static: the fixed-price policy planned with roads that never change after the last sighting, against fixed_price.
first_move: tuned rule D chooses in period 0, fixed prices from period 1 on, against fixed_price and rule D.
Writes ../results/data_followup.txt; run_data_cases.py must have run."""
import run_risk_rules as RR                              # noqa: F401  sets the thread limits (import first)
import csv
import os
import sys
from multiprocessing import Pool

import numpy as np
import large
from large import CasePolicy, Planner, simulate, uniforms
from run_data_cases import CASES, NAMES, NEW_PATHS, data_setting
from run_large import PARTS, RESULTS, SEED
from run_urgent_rule import UrgentPolicy, diff
from village import VillageGraph

large.POLICY_SPEC["fixed_static"] = ("static", True, True, "fixed")


class FirstMove(UrgentPolicy):
    def __init__(self, pl, h, x):
        super().__init__(pl, {}, h, x)
        self.later = {}

    def act(self, t, W, Z, D, lost):
        if t == 0:
            return super().act(t, W, Z, D, lost)
        key = (t, tuple(self.nodes), tuple(Z), D, lost)
        if key not in self.later:
            self.later[key] = [int(a) for a in self.pl.fixed("true", True, True, t, self.nodes, Z, D, lost)]
        self.acts = list(self.later[key])
        return list(self.acts)


def job(k):
    (n, variant), name = CASES[k], NAMES[k]
    S = data_setting(n, variant)
    pl = Planner(S.common, n, {(kd, tp): VillageGraph(S.tparams[tp], kd) for tp in set(S.vtype)
                               for kd in ("true", "static")}, S.vtype)
    with open(os.path.join(RESULTS, "data_cases.csv")) as f:
        r = next(r for r in csv.DictReader(f) if r["case"] == name)
    z = np.load(os.path.join(PARTS, name + "_data_cases.npz"))
    U = uniforms(np.random.default_rng(SEED + 3), NEW_PATHS, S.common.T, n)
    st = simulate(S, CasePolicy(pl, "fixed_static"), U, strict=True)[0]
    fm = simulate(S, FirstMove(pl, int(r["h"]), tuple(float(r[c]) for c in ("c_X", "c_T", "c_D", "c_F"))), U,
                  strict=True)[0]
    fx, D = z["fixed_new"], z["D_new"]
    out = ["%s: fixed_price %.2f, rule D %.2f" % (name, fx.mean(), D.mean())]
    for lab, a, b in (("fixed_static %.2f, minus fixed_price" % st.mean(), st, fx),
                      ("first_move %.2f, fixed_price minus it" % fm.mean(), fx, fm), ("rule D minus first_move", D, fm)):
        d, s = diff(a, b)
        out.append("   %s %.2f (%.2f), %.1f%%" % (lab, d, s, 100 * d / a.mean()))
    return "\n".join(out)


def main():
    ks = [k for k, (_, v) in enumerate(CASES) if v != "data_few"]
    with Pool(4) as pool:
        lines = pool.map(job, ks, chunksize=1)
    with open(os.path.join(RESULTS, "data_followup.txt"), "w") as f:
        f.write(__doc__ + "\n\n" + "\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    sys.exit(main())
