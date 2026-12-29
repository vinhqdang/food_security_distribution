"""Experiment of MODEL.md section 6, "Looking ahead with the whole fleet": FleetPolicy (fleet.py) against fixed prices and
rule D, and the fleet-blind version, on new paths (seed SEED + 6).

Cases: n = 10 and n = 20 villages, each with data, data_slow, data_fast, data_calm (data_setting, parameters of
data_cases.csv; rule D parameters from data_cases.csv) and base (make_setting(n, "base"), rule D parameters from
urgent_rule.csv). Paths: 2,000 for n = 10 and 1,000 for n = 20 (--paths, --paths-large).

Policies on the same paths: fleet (FleetPolicy, 10,000 futures in period 0, 200 later), fleet_blind (blind=True), fixed_price, rule_d.
Paired differences use the same paths: fleet minus fixed_price, fleet minus rule_d, fleet_blind minus fleet, with
standard errors of the paired differences. Percent: of fixed_price, of rule_d and of fleet_blind respectively.
Also reported: trucks sent in period 0 to exposed, refuge and safe villages for each policy. The state at t = 0 is the
same on every path, so these counts are the same for every path.

Paths are split into chunks of CHUNK paths. Each chunk's costs are saved to --work as soon as they are computed, and
a rerun skips finished chunks. Uniforms are drawn once per case and sliced; the four policies see the same slice.
Outputs: <out>/fleet.txt, fleet.csv, large_parts/<case>_fleet.npz (keys fleet, fleet_blind, fixed_price, rule_d).

Usage (from the src directory):
  python run_fleet.py --work <scratch folder>                    # full run, writes ../results/ (not started here)
  python run_fleet.py --work <scratch> --paths 8 --paths-large 4 --seed-offset -2 --cases n10_data --out <scratch>/t
A run with --paths, --paths-large, --seed-offset or --cases other than the defaults is a trial and may not write
into results/. Development and timing use --seed-offset -2 (seed SEED + 4); the defaults use SEED + 6.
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

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np                                       # noqa: E402

import fleet as FL                                       # noqa: E402
from large import CasePolicy, TYPES, make_setting, simulate, uniforms  # noqa: E402
from run_data_cases import data_setting                  # noqa: E402
from run_large import RESULTS, SEED                      # noqa: E402
from run_urgent_rule import UrgentPolicy                 # noqa: E402

PARTS = os.path.join(RESULTS, "large_parts")
DEFAULT_PATHS, DEFAULT_PATHS_LARGE = 2000, 1000
CHUNK = 50
VARIANTS = ("data", "data_slow", "data_fast", "data_calm", "base")
POLICIES = ("fleet", "fleet_blind", "fixed_price", "rule_d")
CASES = [(n, v) for n in (10, 20) for v in VARIANTS]
_CACHE = {}


def case_name(n, v):
    return "n%d_%s" % (n, v)


def setting_of(n, v):
    return make_setting(n, "base") if v == "base" else data_setting(n, v)


def paths_of(n, a):
    return a.paths if n == 10 else a.paths_large


def _case_objects(name, n, v):
    """Setting, planner, rule D parameters and the rule D store of one case; only the current case is kept."""
    if _CACHE.get("name") != name:
        _CACHE.clear()
        S = setting_of(n, v)
        pl = FL.planner_for(S)
        h, x = FL.rule_d_of(name)
        pols = {                                       # kept over chunks: decisions are remembered, not path-dependent
            "fleet": FL.FleetPolicy(pl, h, x, blind=False),
            "fleet_blind": FL.FleetPolicy(pl, h, x, blind=True),
            "fixed_price": CasePolicy(pl, "fixed_price"),
            "rule_d": UrgentPolicy(pl, {}, h, x),
        }
        _CACHE.update(name=name, S=S, pl=pl, h=h, x=x, pols=pols)
    return _CACHE


def period0_counts(S, pol):
    """Trucks sent in period 0 to exposed, refuge, safe villages (vtype), from the policy's own period-0 decision."""
    pol.start(0)
    acts = pol.act(0, S.common.W0, [0] * S.n, S.common.cumF(0), 0)
    out = {tp: 0 for tp in TYPES}
    for i, a in enumerate(acts):
        if a in (1, 2):
            out[S.vtype[i]] += 1
    return [out["exposed"], out["refuge"], out["safe"]]


def run_chunk(job):
    """One chunk: costs of the four policies on paths lo..hi-1 of the case; saved to the work folder."""
    name, n, v, lo, hi, P, seed, work = job
    path = os.path.join(work, "%s_%06d_%06d.npz" % (name, lo, hi))
    if os.path.exists(path):
        return path, 0.0, True
    t0 = time.time()
    c = _case_objects(name, n, v)
    S, pols = c["S"], c["pols"]
    T = S.common.T
    U = uniforms(np.random.default_rng(seed), P, T, n)
    Uc = tuple(a[lo:hi] for a in U)
    counts = {k: period0_counts(S, p) for k, p in pols.items()}
    save = {}
    for k, p in pols.items():
        save[k] = simulate(S, p, Uc, strict=True)[0]
    save["counts"] = np.array([counts[k] for k in POLICIES])
    np.savez(path + ".tmp.npz", **save)
    os.replace(path + ".tmp.npz", path)
    return path, time.time() - t0, False


def se(d):
    return d.std(ddof=1) / np.sqrt(len(d))


def assemble(name, n, v, work, P):
    parts = []
    for lo in range(0, P, CHUNK):
        hi = min(P, lo + CHUNK)
        f = os.path.join(work, "%s_%06d_%06d.npz" % (name, lo, hi))
        if not os.path.exists(f):
            raise FileNotFoundError(f)
        z = np.load(f)
        parts.append({k: z[k] for k in list(POLICIES) + ["counts"]})
    arr = {k: np.concatenate([p[k] for p in parts]) for k in POLICIES}
    assert all(len(arr[k]) == P for k in POLICIES)
    counts = parts[0]["counts"]
    return arr, counts


REF = {("fleet", "fixed_price"): "fixed_price", ("fleet", "rule_d"): "rule_d", ("fleet_blind", "fleet"): "fleet_blind"}


def pair(a, b, arr):
    """Paired difference a minus b with its standard error, and the percent of the reference policy REF."""
    d = arr[a] - arr[b]
    return d.mean(), se(d), 100 * d.mean() / arr[REF[(a, b)]].mean()


def summarise(name, n, v, arr, counts, h, x):
    P = len(arr["fleet"])
    means = {k: arr[k].mean() for k in POLICIES}
    ses = {k: se(arr[k]) for k in POLICIES}
    pairs = [("fleet", "fixed_price"), ("fleet", "rule_d"), ("fleet_blind", "fleet")]
    pr = {p: pair(p[0], p[1], arr) for p in pairs}
    lines = ["%s: h=%d c_X=%g c_T=%g c_D=%g c_F=%g, %d paths" % (name, h, *x, P),
             "   means: " + ", ".join("%s %.3f (%.3f)" % (k, means[k], ses[k]) for k in POLICIES)]
    for (a, b), (d, s, pc) in pr.items():
        lines.append("   %s minus %s: %.3f (%.3f), %.1f%% of %s" % (a, b, d, s, pc, REF[(a, b)]))
    for k, c in zip(POLICIES, counts):
        lines.append("   period 0 trucks to exposed, refuge, safe villages, %s: %d, %d, %d" % (k, *c))
    row = [name, n, v, P, h, *x] + [means[k] for k in POLICIES] + [ses[k] for k in POLICIES]
    for (a, b), (d, s, pc) in pr.items():
        row += [d, s, pc]
    for c in counts:
        row += list(c)
    return lines, row


HEAD = (["case", "n", "variant", "paths", "h", "c_X", "c_T", "c_D", "c_F"]
        + ["mean_" + k for k in POLICIES] + ["se_" + k for k in POLICIES]
        + ["fleet_minus_fixed", "se", "pct", "fleet_minus_rule_d", "se", "pct", "blind_minus_fleet", "se", "pct"]
        + ["t0_%s_%s" % (k, tp) for k in POLICIES for tp in ("exposed", "refuge", "safe")])


def write_outputs(out, done):
    with open(os.path.join(out, "fleet.txt"), "w") as f:
        f.write(__doc__ + "\n\n" + "\n".join(ln for r in done for ln in r["lines"]) + "\n")
    with open(os.path.join(out, "fleet.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(HEAD)
        w.writerows(r["row"] for r in done)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--paths", type=int, default=DEFAULT_PATHS, help="paths for n = 10 (default 2000)")
    ap.add_argument("--paths-large", type=int, default=DEFAULT_PATHS_LARGE, help="paths for n = 20 (default 1000)")
    ap.add_argument("--seed-offset", type=int, default=0, help="seed = SEED + 6 + offset (default 0)")
    ap.add_argument("--cases", default="", help="comma list, e.g. n10_data,n20_base (default all ten)")
    ap.add_argument("--out", default=RESULTS, help="output folder (default ../results)")
    ap.add_argument("--work", default=None, help="scratch folder for chunk files (required; keep it outside the repo)")
    a = ap.parse_args()
    if a.work is None:
        sys.exit("--work is required (scratch folder for chunk files, outside the repository)")
    trial = (a.paths, a.paths_large, a.seed_offset, a.cases) != (DEFAULT_PATHS, DEFAULT_PATHS_LARGE, 0, "")
    out = os.path.abspath(a.out)
    if trial and os.path.realpath(out) == os.path.realpath(RESULTS):
        sys.exit("a trial (non-default --paths, --paths-large, --seed-offset or --cases) may not write into results/")
    os.makedirs(out, exist_ok=True)
    os.makedirs(os.path.join(out, "large_parts"), exist_ok=True)
    os.makedirs(a.work, exist_ok=True)
    seed = SEED + 6 + a.seed_offset
    wanted = [case_name(n, v) for n, v in CASES]
    if a.cases:
        wanted = [s.strip() for s in a.cases.split(",")]
    unknown = set(wanted) - set(case_name(n, v) for n, v in CASES)
    if unknown:
        sys.exit("unknown cases: %s" % ", ".join(sorted(unknown)))
    sel = [(n, v) for n, v in CASES if case_name(n, v) in wanted]
    jobs = []
    for n, v in sel:
        P = paths_of(n, a)
        name = case_name(n, v)
        for lo in range(0, P, CHUNK):
            jobs.append((name, n, v, lo, min(P, lo + CHUNK), P, seed, a.work))
    t0 = time.time()
    with Pool(a.procs) as pool:
        for path, secs, skipped in pool.imap_unordered(run_chunk, jobs, chunksize=1):
            print("%s %s %s" % ("skipped" if skipped else "done %.0f s" % secs, os.path.basename(path),
                                "elapsed %.0f s" % (time.time() - t0)), flush=True)
    done = []
    for n, v in sel:
        name = case_name(n, v)
        P = paths_of(n, a)
        arr, counts = assemble(name, n, v, a.work, P)
        h, x = FL.rule_d_of(name)
        np.savez(os.path.join(out, "large_parts", name + "_fleet.npz"), fleet=arr["fleet"],
                 fleet_blind=arr["fleet_blind"], fixed_price=arr["fixed_price"], rule_d=arr["rule_d"])
        lines, row = summarise(name, n, v, arr, counts, h, x)
        print("\n".join(lines), flush=True)
        done.append(dict(lines=lines, row=row))
    write_outputs(out, done)


if __name__ == "__main__":
    sys.exit(main())
