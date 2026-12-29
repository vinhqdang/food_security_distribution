"""Post hoc check of the fixed-price policy: a tie-break toward safety or risk in period 0, on the same test paths.

These runs are post hoc: they were chosen after the results of run_fleet.py and run_fleet_size.py had been seen. In
period 0 with 3 trucks the fixed prices give almost the same priced cost to "all trucks to exposed villages" and to
"all trucks to refuge villages", so the choice of the fixed-price policy in that period is an arbitrary tie.

Policy "fixed prices with tie-break" (TieBreakPolicy): in every period, every option of every village gets
eps * P(the truck is cut off next period) added to its fixed price (fleet.py, FleetTables.ocut), and the joint choice
is the fixed-price knapsack of fleet.py. eps = 0.02 and eps = 0.1 favour safety, eps = -0.02 favours risk. eps = 0 is
the fixed-price policy and must reproduce the stored fixed_price costs exactly; this is asserted for every case.

Margins (period 0, start state, fixed prices): the priced cost of the best joint choice without any truck to an
exposed village, and the same without any truck to a refuge village, minus the priced cost of the free optimum. The
restriction is made with a penalty of 1,000 added to the fixed price of every option that sends a truck to a village
of the excluded type; the priced cost is always taken without the penalty, and the number of exposed and refuge
trucks of each chosen joint choice is reported, so a choice that could not avoid the excluded type shows up.

Cases: all 20 cases of run_fleet_size.py (3,000 paths, seed SEED + 7, large_parts/<case>_fleet_size.npz) and all 10
cases of run_fleet.py (2,000 paths for n = 10, 1,000 for n = 20, seed SEED + 6, large_parts/<case>_fleet.npz). The
stored arrays give fixed_price and the look-ahead costs (key fleet); the uniforms are drawn again with the same seeds
and sizes, so the policies see the same paths.

Per case and eps: trucks sent in period 0 to exposed, refuge and safe villages; the mean cost; the difference to
fixed_price (paired, standard error); the stored look-ahead minus this policy (paired, standard error, and percent of
this policy).

Groups: for each M of run_fleet_size.py, the averages over the four data cases (data, data_slow, data_fast,
data_calm) of the relative saving of the tie-break policy against fixed prices, 1 - tie / fixed, and of the look-ahead
against the tie-break policy, 1 - fleet / tie, for eps = 0.02 and eps = 0.1. Standard errors by bootstrap over paths:
2,000 draws with the path indices of run_fleet_size.py (bootstrap_idx), the same for all cases and policies. The
differences s(2) - s(7) and the adjacent steps are given for the look-ahead against the tie-break policy.

Outputs in <out> (default ../results): tie_break.txt (this docstring, then the tables), tie_break.csv (one row per
case and eps) and large_parts/<case>_tie_break.npz (keys eps_<value>: cost arrays per eps, counts: trucks to exposed,
refuge, safe per eps in the order of EPS, eps: the eps values). Intermediate results are kept in the work folder
--work, outside the repository: one file per case and eps, and one margin file per case, so a rerun skips finished
jobs. Outputs are written only at the end of a full run.

Usage (from the src directory):
  python run_tie_break.py --work <scratch folder>                          # full run, writes ../results/
  python run_tie_break.py --work <scratch> --cases n10_data_M3 --out <scratch>/trial
A run with --cases other than the default (all 30 cases) is a trial and may not write into results/.
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse                                          # noqa: E402
import csv                                               # noqa: E402
import json                                              # noqa: E402
import sys                                               # noqa: E402
import time                                              # noqa: E402
from multiprocessing import Pool                         # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np                                       # noqa: E402

import fleet as FL                                       # noqa: E402
import run_fleet as RF                                   # noqa: E402  (sets the thread limits too)
import run_fleet_size as R                               # noqa: E402
from large import simulate, uniforms                     # noqa: E402
from run_large import RESULTS                            # noqa: E402

EPS = (0.0, 0.02, -0.02, 0.1)
GROUP_EPS = (0.02, 0.1)
PENALTY = 1e3
PROCS = 4


class TieBreakPolicy(FL.FleetPolicy):
    """Fixed prices plus eps * P(truck cut off next period) for every option; the fixed-price knapsack of fleet.py."""

    def __init__(self, pl, eps):
        super().__init__(pl, 1, (0, 0, 0, 0))            # rule D parameters are not used by this policy
        self.eps = eps

    def _decide(self, t, W, Z, D, lost):
        tb = self.tb
        g = np.array([tb.gid(i, self.nodes[i], t) for i in range(self.n)], dtype=np.int64)
        OG, A, cnt, C, _ = self._mats(g, t, W)
        k = FL.knap(C + self.eps * tb.ocut[OG], A, cnt, self.pl.p.M - int(sum(Z)), self.pl.p.K - lost, D)
        return [int(tb.oact[o]) for o in OG[np.arange(self.n), k]]


# ---------------------------------------------------------------- cases
def all_specs():
    """Case specs: ("size", series, M) for the 20 cases of run_fleet_size.py, then ("fleet", n, variant) for the
    10 cases of run_fleet.py."""
    specs = [("size", s, M) for s in R.SERIES for M in R.MS]
    specs += [("fleet", n, v) for n, v in RF.CASES]
    return specs


def case_name(spec):
    kind, x, y = spec
    return R.case_of(x, y) if kind == "size" else RF.case_name(x, y)


def stored_path(spec):
    kind, x, y = spec
    stem = R.case_of(x, y) + "_fleet_size" if kind == "size" else RF.case_name(x, y) + "_fleet"
    return os.path.join(RESULTS, "large_parts", stem + ".npz")


def setting_and_seed(spec):
    """Setting, path seed and number of paths of a case (the same as in its stored run)."""
    kind, x, y = spec
    if kind == "size":
        return R.setting_of(x, y), R.PATH_SEED, R.DEFAULT_PATHS
    return RF.setting_of(x, y), RF.SEED + 6, (RF.DEFAULT_PATHS if x == 10 else RF.DEFAULT_PATHS_LARGE)


def eps_file(work, spec, eps, seed, P):
    return os.path.join(work, "%s_eps%g_seed%d_paths%d.npz" % (case_name(spec), eps, seed, P))


def margin_file(work, spec, seed, P):
    return os.path.join(work, "%s_margin_seed%d_paths%d.json" % (case_name(spec), seed, P))


# ---------------------------------------------------------------- jobs
def margins(S):
    """Period-0 margins of fixed prices: free optimum, best without exposed trucks, best without refuge trucks."""
    pl = FL.planner_for(S)
    pol = FL.FleetPolicy(pl, 1, (0, 0, 0, 0))
    pol.start(0)
    tb, n = pol.tb, S.n
    g = np.array([tb.gid(i, 0, 0) for i in range(n)], dtype=np.int64)
    W, D = S.common.W0, S.common.cumF(0)
    OG, A, cnt, C, _ = pol._mats(g, 0, W)
    tr = (A == 1) | (A == 2)
    vt = np.array(S.vtype)
    ar = np.arange(n)

    def choice(Cm):
        k = FL.knap(Cm, A, cnt, pl.p.M, pl.p.K, D)
        return [float(C[ar, k].sum()), int(tr[ar, k][vt == "exposed"].sum()), int(tr[ar, k][vt == "refuge"].sum())]

    out = {"free": choice(C)}
    for tp, key in (("exposed", "no_exposed"), ("refuge", "no_refuge")):
        out[key] = choice(C + PENALTY * (tr & (vt == tp)[:, None]))
    return out


def margin_job(job):
    spec, work = job
    S, seed, P = setting_and_seed(spec)
    path = margin_file(work, spec, seed, P)
    if os.path.exists(path):
        return spec, 0.0, True
    t0 = time.time()
    with open(path + ".tmp", "w") as f:
        json.dump(margins(S), f)
    os.replace(path + ".tmp", path)
    return spec, time.time() - t0, False


def eps_job(job):
    spec, eps, work = job
    S, seed, P = setting_and_seed(spec)
    path = eps_file(work, spec, eps, seed, P)
    if os.path.exists(path):
        return spec, eps, 0.0, True
    t0 = time.time()
    pol = TieBreakPolicy(FL.planner_for(S), eps)
    counts = RF.period0_counts(S, pol)
    U = uniforms(np.random.default_rng(seed), P, S.common.T, S.n)
    c = simulate(S, pol, U, strict=True)[0]
    assert c.shape == (P,), (case_name(spec), eps)
    if eps == 0:
        stored = np.load(stored_path(spec))["fixed_price"]
        assert np.array_equal(c, stored), "eps = 0 does not reproduce fixed_price: %s" % case_name(spec)
    np.savez(path + ".tmp.npz", cost=c, counts=np.array(counts))
    os.replace(path + ".tmp.npz", path)
    return spec, eps, time.time() - t0, False


def job_weight(spec):
    """Larger jobs first, so that the four processes finish at about the same time."""
    kind, x, y = spec
    n = 10 if kind == "size" else x
    M = y if kind == "size" else 0
    P = setting_and_seed(spec)[2]
    return (n * P, M)


# ---------------------------------------------------------------- results
def se(d):
    """Standard error of the mean of the paths."""
    return float(np.std(d, ddof=1) / np.sqrt(len(d)))


def boot_se(draws):
    """Bootstrap standard error: standard deviation of the draws."""
    return float(np.std(draws, ddof=1))


def case_lines(spec, stored, margin, per):
    """Text lines of one case: margins, then one line per eps in the format of run_fleet_size.py's trial output."""
    name = case_name(spec)
    S, seed, P = setting_and_seed(spec)
    fixed, fleet = stored["fixed_price"], stored["fleet"]
    f, ne, nr = margin["free"], margin["no_exposed"], margin["no_refuge"]
    lines = ["%s: M=%d, n=%d, %d paths; margins: free %.4f (%d,%d); no exposed +%.4f (%d,%d); no refuge +%.4f (%d,%d)"
             % (name, S.common.M, S.n, P, f[0], f[1], f[2], ne[0] - f[0], ne[1], ne[2], nr[0] - f[0], nr[1], nr[2])]
    rows = []
    for eps in EPS:
        c, cnt = per[eps]["cost"], per[eps]["counts"]
        d, e = c - fixed, fleet - c
        lines.append("%s eps %5.2f t0 %s cost %.3f; minus fixed %.3f(%.3f); fleet minus this %.3f(%.3f) %.1f%%"
                     % (name, eps, cnt, c.mean(), d.mean(), se(d), e.mean(), se(e), 100 * e.mean() / c.mean()))
        rows.append(dict(case=name, kind=spec[0], label=spec[1] if spec[0] == "size" else spec[2],
                         n=S.n, M=S.common.M, eps=eps, paths=P, exposed=cnt[0], refuge=cnt[1], safe=cnt[2],
                         mean_cost=c.mean(), minus_fixed=d.mean(), se_minus_fixed=se(d),
                         fleet_minus_this=e.mean(), se_fleet_minus_this=se(e),
                         pct_of_this=100 * e.mean() / c.mean(),
                         free_exposed=f[1], free_refuge=f[2],
                         margin_no_exposed=ne[0] - f[0], margin_no_refuge=nr[0] - f[0]))
    return lines, rows


def group_block(per_case, idx_of):
    """Averages over the four data cases per M, for eps in GROUP_EPS. per_case[(series, M)] = arrays."""
    lines = ["Averages over the four data cases (%s), bootstrap over paths (%d draws; SE in brackets):"
             % (", ".join(R.FOUR), R.BOOTS),
             "   s_tie(M): 1 - mean tie-break / mean fixed prices;  s_look(M): 1 - mean look-ahead / mean tie-break"]
    res = {}
    for eps in GROUP_EPS:
        for M in R.MS:
            members = [per_case[(s, M)] for s in R.FOUR if (s, M) in per_case]
            if len(members) != len(R.FOUR):
                lines.append("   eps %.2f M=%d: %d of 4 data cases present, not computed" % (eps, M, len(members)))
                continue
            pts = {"tie": [], "look": []}
            drs = {"tie": [], "look": []}
            for m in members:
                fx, fl, tb = m["fixed"], m["fleet"], m["tie"][eps]
                idx = idx_of(len(fx))
                pts["tie"].append(1 - tb.mean() / fx.mean())
                drs["tie"].append(1 - tb[idx].mean(axis=1) / fx[idx].mean(axis=1))
                pts["look"].append(1 - fl.mean() / tb.mean())
                drs["look"].append(1 - fl[idx].mean(axis=1) / tb[idx].mean(axis=1))
            res[(eps, M)] = {k: (float(np.mean(pts[k])), np.mean(drs[k], axis=0)) for k in pts}
    for eps in GROUP_EPS:
        lines.append("eps %.2f" % eps)
        lines.append("   M  s_tie(M)           s_look(M)")
        for M in R.MS:
            if (eps, M) not in res:
                continue
            r = res[(eps, M)]
            lines.append("   %d  %.4f (%.4f)   %.4f (%.4f)" % (M, r["tie"][0], boot_se(r["tie"][1]),
                                                             r["look"][0], boot_se(r["look"][1])))
        if all((eps, M) in res for M in R.MS):
            d27 = res[(eps, 2)]["look"][0] - res[(eps, 7)]["look"][0]
            s27 = boot_se(res[(eps, 2)]["look"][1] - res[(eps, 7)]["look"][1])
            lines.append("   s_look(2) - s_look(7) = %.4f (%.4f)" % (d27, s27))
            for a, b in zip(R.MS[:-1], R.MS[1:]):
                st = res[(eps, b)]["look"][0] - res[(eps, a)]["look"][0]
                ss = boot_se(res[(eps, b)]["look"][1] - res[(eps, a)]["look"][1])
                lines.append("   step s_look(%d) - s_look(%d) = %.4f (%.4f)" % (b, a, st, ss))
    return lines


def write_outputs(out, text, rows, arrays):
    with open(os.path.join(out, "tie_break.txt"), "w") as f:
        f.write(__doc__ + "\n\n" + "\n".join(text) + "\n")
    with open(os.path.join(out, "tie_break.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    for name, arr in arrays.items():
        np.savez(os.path.join(out, "large_parts", name + "_tie_break.npz"), **arr)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--procs", type=int, default=PROCS)
    ap.add_argument("--cases", default="", help="comma list of case names (default all 30); a trial if given")
    ap.add_argument("--out", default=RESULTS, help="output folder (default ../results)")
    ap.add_argument("--work", default=None, help="scratch folder for job files (required; keep it outside the repo)")
    a = ap.parse_args()
    if a.work is None:
        sys.exit("--work is required (scratch folder for job files, outside the repository)")
    out = os.path.abspath(a.out)
    all_specs_ = all_specs()
    wanted = [s.strip() for s in a.cases.split(",")] if a.cases else [case_name(s) for s in all_specs_]
    unknown = set(wanted) - set(case_name(s) for s in all_specs_)
    if unknown:
        sys.exit("unknown cases: %s" % ", ".join(sorted(unknown)))
    if a.cases and os.path.realpath(out) == os.path.realpath(RESULTS):
        sys.exit("a trial (--cases) may not write into results/")
    sel = [s for s in all_specs_ if case_name(s) in wanted]
    os.makedirs(os.path.join(out, "large_parts"), exist_ok=True)
    os.makedirs(a.work, exist_ok=True)
    t0 = time.time()

    with Pool(a.procs) as pool:
        for spec, secs, skipped in pool.imap_unordered(margin_job, [(s, a.work) for s in sel], chunksize=1):
            print("margins %s %s, elapsed %.0f s" % (case_name(spec), "skipped" if skipped else "%.0f s" % secs,
                                                     time.time() - t0), flush=True)
        jobs = [(s, eps, a.work) for s in sorted(sel, key=job_weight, reverse=True) for eps in EPS]
        for spec, eps, secs, skipped in pool.imap_unordered(eps_job, jobs, chunksize=1):
            print("eps %5.2f %s %s, elapsed %.0f s" % (eps, case_name(spec),
                                                       "skipped" if skipped else "%.0f s" % secs,
                                                       time.time() - t0), flush=True)

    # assembly: every number is read back from the work folder
    text, rows, arrays, per_case = [], [], {}, {}
    for spec in sel:
        name = case_name(spec)
        S, seed, P = setting_and_seed(spec)
        stored = dict(np.load(stored_path(spec)))
        with open(margin_file(a.work, spec, seed, P)) as f:
            margin = json.load(f)
        per = {}
        for eps in EPS:
            z = np.load(eps_file(a.work, spec, eps, seed, P))
            per[eps] = dict(cost=z["cost"], counts=[int(v) for v in z["counts"]])
        assert np.array_equal(per[0.0]["cost"], stored["fixed_price"]), name
        lines, rs = case_lines(spec, stored, margin, per)
        text += lines
        rows += rs
        arrays[name] = dict([("eps_%g" % eps, per[eps]["cost"]) for eps in EPS]
                            + [("eps", np.array(EPS)),
                               ("counts", np.array([per[eps]["counts"] for eps in EPS]))])
        if spec[0] == "size":
            per_case[(spec[1], spec[2])] = dict(fixed=stored["fixed_price"], fleet=stored["fleet"],
                                                tie={eps: per[eps]["cost"] for eps in GROUP_EPS})
    text.append("")
    text.append("check: eps = 0 equals the stored fixed_price arrays exactly in all %d cases" % len(sel))

    idx_cache = {}

    def idx_of(P):
        if P not in idx_cache:
            idx_cache[P] = R.bootstrap_idx(P)
        return idx_cache[P]

    if per_case:
        text += [""] + group_block(per_case, idx_of)
    write_outputs(out, text, rows, arrays)
    print("\n".join(text), flush=True)
    print("total %.0f s; outputs in %s" % (time.time() - t0, out), flush=True)


if __name__ == "__main__":
    sys.exit(main())
