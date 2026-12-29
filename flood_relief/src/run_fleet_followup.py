"""Post hoc follow-up of run_fleet.py (fleet look-ahead), on the same test paths.

These runs are post hoc: they were chosen after the results of run_fleet.py had been seen. They use the same test
paths as run_fleet.py (uniforms of seed SEED + 6 drawn for 2,000 paths; Part A uses the first 1,000 of them for the
n = 10 cases).

Part A (the five n = 10 cases, first 1,000 paths). Two questions:
  - Is the gain of FleetPolicy a matter of the seed of its simulated futures? fleet_seed8 is FleetPolicy with seed 8
    instead of 7 (FleetPolicy seed 7 is the policy of run_fleet.py).
  - How much comes from the first period's decision and how much from the later ones? first_only uses FleetPolicy
    (seed 7) in period 0 and fixed prices afterwards. later_only uses fixed prices in period 0 and FleetPolicy
    (seed 7) afterwards. When the period-0 decisions of FleetPolicy (seed 7) and of fixed prices are identical,
    later_only is the same policy as FleetPolicy (seed 7) on every path, so it is not run again and the stored fleet
    array is used.

Part B (all ten cases). Trucks sent in period 0 to exposed, refuge and safe villages for FleetPolicy with seeds 7, 8,
9 and 10, and whether the full period-0 action list equals that of seed 7 (with the number of villages whose action
differs). The state at t = 0 is the same on every path, so these are decisions, not path averages.

Sanity checks (asserted): on the first 20 paths, fixed prices and FleetPolicy (seed 7) reproduce the stored arrays
(fixed_price and fleet in results/large_parts/<case>_fleet.npz) exactly.

Paired differences are on the same paths, with standard errors of the paired differences.

Outputs: results/fleet_followup.txt (this docstring, then the tables). Intermediate results are kept in the work
folder WORK (environment variable FLEET_WORK), outside the repository. Jobs run in a pool of four processes, one job per (case, policy) or per
(case, seed).

Usage (from the src directory):
  python run_fleet_followup.py                                   # full run, writes ../results/fleet_followup.txt
  python run_fleet_followup.py --paths 20 --cases n10_data --out <scratch>/t.txt   # trial, may not write results/
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import tempfile                                          # noqa: E402
import argparse                                          # noqa: E402
import sys                                               # noqa: E402
import time                                              # noqa: E402
from multiprocessing import Pool                         # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np                                       # noqa: E402

import fleet as FL                                       # noqa: E402
from large import CasePolicy, simulate, uniforms         # noqa: E402
from run_fleet import (CASES, DEFAULT_PATHS, case_name, period0_counts,  # noqa: E402
                       se, setting_of)
from run_large import RESULTS, SEED                      # noqa: E402

WORK = os.environ.get("FLEET_WORK", os.path.join(tempfile.gettempdir(), "fleet_followup"))
OUT = os.path.join(RESULTS, "fleet_followup.txt")
PATHS_A = 1000
CHECK_PATHS = 20
PROCS = 4
PARTB_SEEDS = (7, 8, 9, 10)
MEANS_ORDER = ("fleet", "fleet_seed8", "first_only", "later_only", "fixed_price", "rule_d")
PAIRS = [("fleet_seed8", "fleet"), ("fleet_seed8", "fixed_price"), ("fleet_seed8", "rule_d"),
         ("first_only", "fixed_price"), ("later_only", "fixed_price"), ("fleet", "first_only"),
         ("fleet", "later_only"), ("fleet", "fixed_price")]
_CACHE = {}


class HybridPolicy(FL.FleetPolicy):
    """FleetPolicy (seed FLEET_SEED) in the periods not in fixed_periods; fixed prices in the other periods.
    The fixed-price policy is given the current nodes, and its actions become this policy's actions, so that the
    node update of CasePolicy.observe uses them."""

    def __init__(self, pl, h, x, fixed_periods, seed=FL.FLEET_SEED):
        super().__init__(pl, h, x, seed=seed)
        self.fixed_periods = frozenset(fixed_periods)
        self.inner = CasePolicy(pl, "fixed_price")

    def act(self, t, W, Z, D, lost):
        if t not in self.fixed_periods:
            return super().act(t, W, Z, D, lost)
        self.calls += 1
        self.inner.nodes = list(self.nodes)
        self.acts = list(self.inner.act(t, W, Z, D, lost))
        return list(self.acts)


def objects(name, n, v):
    """Setting, planner and rule D parameters of one case; only the current case is kept in a worker."""
    if _CACHE.get("name") != name:
        _CACHE.clear()
        S = setting_of(n, v)
        pl = FL.planner_for(S)
        h, x = FL.rule_d_of(name)
        _CACHE.update(name=name, S=S, pl=pl, h=h, x=x)
    return _CACHE


def make_policy(policy, pl, h, x, T):
    if policy == "fixed_price":
        return CasePolicy(pl, "fixed_price")
    if policy.startswith("fleet_seed"):
        return FL.FleetPolicy(pl, h, x, seed=int(policy[len("fleet_seed"):]))
    if policy == "first_only":
        return HybridPolicy(pl, h, x, range(1, T))
    if policy == "later_only":
        return HybridPolicy(pl, h, x, [0])
    raise ValueError(policy)


def period0_actions(S, pol):
    """Full period-0 action list of a policy (same call as period0_counts in run_fleet.py)."""
    pol.start(0)
    return [int(a) for a in pol.act(0, S.common.W0, [0] * S.n, S.common.cumF(0), 0)]


def run_job(job):
    """One (case, policy) job: period-0 counts and actions, and, if P > 0, the costs of the first P paths."""
    name, n, v, policy, P = job
    path = os.path.join(WORK, "%s__%s__%d.npz" % (name, policy, P))
    t0 = time.time()
    if os.path.exists(path):
        z = np.load(path)
        return job, z["costs"], z["acts0"], z["counts"], 0.0, True
    c = objects(name, n, v)
    S, pl, h, x = c["S"], c["pl"], c["h"], c["x"]
    pol = make_policy(policy, pl, h, x, S.common.T)
    counts = np.array(period0_counts(S, pol))
    acts0 = np.array(period0_actions(S, pol))            # memoised for FleetPolicy: the same decision
    costs = np.zeros(0)
    if P > 0:
        U = uniforms(np.random.default_rng(SEED + 6), DEFAULT_PATHS, S.common.T, n)
        Uc = tuple(a[:P] for a in U)                     # slice of the 2,000-path draw, not a new draw
        costs = simulate(S, pol, Uc, strict=True)[0]
    os.makedirs(WORK, exist_ok=True)
    np.savez(path + ".tmp.npz", costs=costs, acts0=acts0, counts=counts)
    os.replace(path + ".tmp.npz", path)
    return job, costs, acts0, counts, time.time() - t0, False


def stored(name):
    z = np.load(os.path.join(RESULTS, "large_parts", name + "_fleet.npz"))
    arr = {k: z[k] for k in ("fleet", "fixed_price", "rule_d")}
    assert all(len(arr[k]) == DEFAULT_PATHS for k in arr), name
    return arr


def fmt_pair(a, b, arr):
    d = arr[a] - arr[b]
    return d.mean(), se(d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paths", type=int, default=PATHS_A, help="test paths for Part A (default 1000)")
    ap.add_argument("--check-paths", type=int, default=CHECK_PATHS, help="paths of the sanity checks (default 20)")
    ap.add_argument("--cases", default="", help="comma list of cases, e.g. n10_data (default all ten)")
    ap.add_argument("--out", default=OUT, help="output file (default ../results/fleet_followup.txt)")
    a = ap.parse_args()
    trial = (a.paths, a.check_paths, a.cases) != (PATHS_A, CHECK_PATHS, "")
    out = os.path.abspath(a.out)
    if trial and os.path.realpath(out) == os.path.realpath(OUT):
        sys.exit("a trial (non-default --paths, --check-paths or --cases) may not write into results/")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    names = [case_name(n, v) for n, v in CASES]
    wanted = [s.strip() for s in a.cases.split(",")] if a.cases else names
    if set(wanted) - set(names):
        sys.exit("unknown cases: %s" % ", ".join(sorted(set(wanted) - set(names))))
    A_cases = [(n, v) for n, v in CASES if n == 10 and case_name(n, v) in wanted]
    B_cases = [(n, v) for n, v in CASES if case_name(n, v) in wanted]
    CP, P = a.check_paths, a.paths

    jobs1 = []
    for n, v in A_cases:
        nm = case_name(n, v)
        jobs1 += [(nm, n, v, "fixed_price", CP), (nm, n, v, "fleet_seed7", CP),
                  (nm, n, v, "fleet_seed8", P), (nm, n, v, "first_only", P)]
    for n, v in B_cases:
        nm = case_name(n, v)
        jobs1 += [(nm, n, v, "fleet_seed%d" % s, 0) for s in PARTB_SEEDS]

    R = {}
    t0 = time.time()
    with Pool(PROCS) as pool:
        for job, costs, acts0, counts, secs, skipped in pool.imap_unordered(run_job, jobs1, chunksize=1):
            R[job[0], job[3], job[4]] = dict(costs=costs, acts0=acts0, counts=counts)
            print("%s %s %s P=%d elapsed %.0f s" % ("skipped" if skipped else "done %.0f s" % secs,
                                                    job[0], job[3], job[4], time.time() - t0), flush=True)
        # later_only only where the period-0 decisions differ: otherwise it is the same policy as FleetPolicy seed 7
        identical = {}
        jobs2 = []
        for n, v in A_cases:
            nm = case_name(n, v)
            same = np.array_equal(R[nm, "fixed_price", CP]["acts0"], R[nm, "fleet_seed7", CP]["acts0"])
            identical[nm] = same
            if not same:
                jobs2.append((nm, n, v, "later_only", P))
        for job, costs, acts0, counts, secs, skipped in pool.imap_unordered(run_job, jobs2, chunksize=1):
            R[job[0], job[3], job[4]] = dict(costs=costs, acts0=acts0, counts=counts)
            print("%s %s %s P=%d elapsed %.0f s" % ("skipped" if skipped else "done %.0f s" % secs,
                                                    job[0], job[3], job[4], time.time() - t0), flush=True)

    lines = []
    for n, v in A_cases:
        nm = case_name(n, v)
        st = stored(nm)
        fixed_cp, fleet_cp = R[nm, "fixed_price", CP]["costs"], R[nm, "fleet_seed7", CP]["costs"]
        assert np.array_equal(fixed_cp, st["fixed_price"][:CP]), "fixed_price check failed: " + nm
        assert np.array_equal(fleet_cp, st["fleet"][:CP]), "fleet seed 7 check failed: " + nm
        arr = {k: st[k][:P] for k in ("fleet", "fixed_price", "rule_d")}
        arr["fleet_seed8"] = R[nm, "fleet_seed8", P]["costs"]
        arr["first_only"] = R[nm, "first_only", P]["costs"]
        if identical[nm]:
            arr["later_only"] = arr["fleet"].copy()
            lo_note = "not re-run: period-0 decisions of fleet (seed 7) and fixed prices are identical; equals fleet"
        else:
            arr["later_only"] = R[nm, "later_only", P]["costs"]
            lo_note = "run"
        assert all(len(arr[k]) == P for k in MEANS_ORDER)
        means = {k: arr[k].mean() for k in MEANS_ORDER}
        ses = {k: se(arr[k]) for k in MEANS_ORDER}
        lines.append("%s: first %d of %d test paths" % (nm, P, DEFAULT_PATHS))
        lines.append("   means (se): " + ", ".join("%s %.3f (%.3f)" % (k, means[k], ses[k]) for k in MEANS_ORDER))
        for p1, p2 in PAIRS:
            d, s = fmt_pair(p1, p2, arr)
            lines.append("   %s - %s: %.3f (%.3f)" % (p1, p2, d, s))
        lines.append("   period-0 actions of fleet (seed 7) and fixed prices identical: %s; later_only: %s"
                     % ("yes" if identical[nm] else "no", lo_note))
        lines.append("   sanity, first %d paths, exact equality with stored arrays: fixed_price OK, fleet (seed 7) OK"
                     % CP)
        lines.append("")

    lines.append("Period-0 decisions of FleetPolicy by seed (trucks to exposed, refuge, safe villages; whether the full")
    lines.append("period-0 action list equals that of seed 7, and the number of villages whose action differs)")
    lines.append("%-14s %-6s %8s %6s %6s  %-22s %s" % ("case", "seed", "exposed", "refuge", "safe",
                                                       "identical to seed 7", "villages differing"))
    for n, v in B_cases:
        nm = case_name(n, v)
        ref = R[nm, "fleet_seed7", 0]["acts0"]
        for s in PARTB_SEEDS:
            r = R[nm, "fleet_seed%d" % s, 0]
            same = np.array_equal(r["acts0"], ref)
            ndiff = int(np.sum(r["acts0"] != ref))
            lines.append("%-14s %-6d %8d %6d %6d  %-22s %d" % (nm, s, *r["counts"], "yes" if same else "no", ndiff))

    text = __doc__ + "\n\n" + "\n".join(lines) + "\n"
    with open(out, "w") as f:
        f.write(text)
    print("\n".join(lines), flush=True)
    print("wrote", out, flush=True)


if __name__ == "__main__":
    sys.exit(main())
