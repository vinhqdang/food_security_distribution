"""Does a smaller fleet gain more? (MODEL.md section 6, "Does a smaller fleet gain more? (written before running it)")

Question: is looking ahead with the whole fleet worth more when there are fewer trucks? Policies on the same paths, as
in run_fleet.py: look-ahead with the whole fleet (fleet), fleet-blind look-ahead (fleet_blind), fixed prices
(fixed_price) and rule D (rule_d).

Cases: n = 10 villages, M in (2, 3, 5, 7) trucks, in five series: data, data_slow, data_fast, data_calm (the
data_setting(10, variant) of run_data_cases.py) and data_food2 (data with twice the food: F0 and F doubled). Names:
n10_<variant>_M<M> and n10_data_food2_M<M>; 20 cases. M replaces M in the common parameters and in the parameters of
every village type; drones, food (apart from data_food2), villages, chances and the random numbers stay the same.
The fixed prices are computed again and rule D is tuned again for every case: 500 paths, seed SEED + 1, the coordinate
search and tie rule of run_data_cases.py, true-belief graphs only. For M = 3 without food2 the setting must equal
data_setting, and the tuned rule D parameters must equal those of results/data_cases.csv (asserted when --tune is the
default).

Paths: --paths new paths (default 3,000) with seed SEED + 7 + seed offset, drawn once for the full number of paths and
sliced, the same slice in every case. Chunks of 50 paths (run_fleet.CHUNK) are saved to --work as they are computed; a
rerun skips finished chunks. File names of chunks and tuning results contain the seed and the path count.

Measures: s(M) = 1 - mean cost of fleet / mean cost of fixed_price, and b(M) = 1 - mean cost of fleet / mean cost of
fleet_blind, each averaged over the four data cases (data, data_slow, data_fast, data_calm). Absolute savings are
fixed_price minus fleet and fleet_blind minus fleet. Standard errors by bootstrap over paths: 2,000 draws with a fixed
seed, the same path indices for all cases, policies and M.

Tests (MODEL.md):
 1. A smaller fleet gains more if s(2) - s(7) exceeds two standard errors and no step from one M to the next larger one
    raises s by more than two standard errors.
 2. The reason is the loss of trucks if the same holds for b.
 3. If s(7) - s(2) exceeds two standard errors, the opposite holds. In every other case the question stays open.
The series with twice the food and the absolute savings are reported as description. Trucks sent to exposed villages
in period 0 are reported next to the number of refuge villages, but are not evidence for the claim.

Outputs in <out>: fleet_size.txt (this docstring, then the tables), fleet_size.csv (one row per case),
fleet_size_tuning.csv (tuned rule D parameters per case), large_parts/<case>_fleet_size.npz (per case: fleet,
fleet_blind, fixed_price, rule_d, counts).

Usage (from the src directory):
  python run_fleet_size.py --work <scratch folder>                    # full run, writes ../results/
  python run_fleet_size.py --work <scratch> --paths 20 --tune 20 --seed-offset -3 --out <scratch>/trial
A run with --paths, --tune, --seed-offset or --cases other than the defaults is a trial and may not write into
results/. Trials use --seed-offset -3 (seed SEED + 4).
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
from collections import Counter                          # noqa: E402
from multiprocessing import Pool                         # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np                                       # noqa: E402

import fleet as FL                                       # noqa: E402
import run_fleet as RF                                   # noqa: E402  (sets the thread limits too)
import run_risk_rules as RR                              # noqa: E402
from large import CasePolicy, Planner, Setting, simulate, uniforms  # noqa: E402
from run_data_cases import data_setting                  # noqa: E402
from run_large import RESULTS, SEED                      # noqa: E402
from run_urgent_rule import GRIDS, UrgentPolicy          # noqa: E402
from village import VillageGraph                         # noqa: E402

N = 10
SERIES = ("data", "data_slow", "data_fast", "data_calm", "data_food2")
FOUR = SERIES[:4]
MS = (2, 3, 5, 7)
DEFAULT_PATHS, DEFAULT_TUNE, DEFAULT_OFFSET = 3000, 500, 0
TUNE_SEED = SEED + 1
PATH_SEED = SEED + 7
BOOTS = 2000
BOOT_SEED = [SEED, 9]
CHUNK = RF.CHUNK
POLICIES = RF.POLICIES
PAIRS = [("fleet", "fixed_price"), ("fleet", "rule_d"), ("fleet_blind", "fleet")]
DEFAULT_M = round(N / 3)
_CASE, _UNI = {}, {}


def case_of(series, M):
    return "n%d_%s_M%d" % (N, series, M)


# ---------------------------------------------------------------- settings
def with_trucks(S, name, M, F0=None, F=None):
    """Setting S with M (and F0, F if given) replaced in the common parameters and in every village type."""
    kw = {"M": M}
    if F0 is not None:
        kw.update(F0=F0, F=F)
    common = S.common.with_(**kw)
    tparams = {t: p.with_(**kw) for t, p in S.tparams.items()}
    for p in tparams.values():
        assert (p.M, p.F0, p.F) == (common.M, common.F0, common.F)
    assert common.M == M
    return Setting(name, S.n, common, tparams, S.vtype)


def setting_of(series, M):
    name = case_of(series, M)
    if series == "data_food2":
        base = data_setting(N, "data")
        return with_trucks(base, name, M, F0=2 * base.common.F0, F=2 * base.common.F)
    S = with_trucks(data_setting(N, series), name, M)
    if M == DEFAULT_M and series != "data_food2":
        ref = data_setting(N, series)
        assert S.common == ref.common and S.tparams == ref.tparams and S.vtype == ref.vtype, name
    return S


# ---------------------------------------------------------------- phase 1: rule D tuning
def tune_rule_d(S, tune):
    """Rule D tuning as job() of run_data_cases.py: same start, grids, tie rule, paths (seed SEED + 1) and
    true-belief graphs only. Returns (h, x, tuning mean)."""
    n, c, T = S.n, S.common, S.common.T
    pl = Planner(c, n, {("true", tp): VillageGraph(S.tparams[tp], "true") for tp in set(S.vtype)}, S.vtype)
    store = {}
    Ut = uniforms(np.random.default_rng(TUNE_SEED), tune, T, n)
    best = None
    for h in RR.HS:
        memo = {}

        def ev(x, h=h, memo=memo):
            if x not in memo:
                memo[x] = float(simulate(S, UrgentPolicy(pl, store, h, x), Ut, strict=True)[0].mean())
            return memo[x]
        x = (0, 0, 0, 0)
        for _ in range(3):
            old = x
            for j, grid in enumerate(GRIDS):
                x = min([x[:j] + (v,) + x[j + 1:] for v in grid], key=lambda y: (ev(y), y))
            if x == old:
                break
        if best is None or ev(x) < best[0]:
            best = (ev(x), h, x)
    m, h, x = best
    return h, x, m


def tune_job(arg):
    series, M, tune, work = arg
    name = case_of(series, M)
    path = os.path.join(work, "%s_tune_seed%d_paths%d.json" % (name, TUNE_SEED, tune))
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f), True
    t0 = time.time()
    h, x, m = tune_rule_d(setting_of(series, M), tune)
    rec = dict(case=name, series=series, M=M, h=h, c_X=x[0], c_T=x[1], c_D=x[2], c_F=x[3], tuning_mean=m,
               tune_seed=TUNE_SEED, tune_paths=tune, seconds=time.time() - t0)
    with open(path + ".tmp", "w") as f:
        json.dump(rec, f, indent=1)
    os.replace(path + ".tmp", path)
    return rec, False


def check_against_data_cases(tuned):
    """For M = 3: tuned rule D parameters equal those of results/data_cases.csv (the four data cases)."""
    with open(os.path.join(RESULTS, "data_cases.csv"), newline="") as f:
        ref = {row["case"]: row for row in csv.DictReader(f)}
    for s in FOUR:
        name = case_of(s, DEFAULT_M)
        if name not in tuned:
            continue
        r, c = tuned[name], ref["n%d_%s" % (N, s)]
        got = (r["h"], r["c_X"], r["c_T"], r["c_D"], r["c_F"])
        want = (int(c["h"]), float(c["c_X"]), float(c["c_T"]), float(c["c_D"]), float(c["c_F"]))
        assert got == want, (name, got, want)


# ---------------------------------------------------------------- phase 2: chunks of paths
def chunk_name(name, seed, P, lo, hi):
    return "%s_seed%d_paths%d_%06d_%06d.npz" % (name, seed, P, lo, hi)


def case_objects(series, M, h, x):
    name = case_of(series, M)
    if _CASE.get("name") != name:
        _CASE.clear()
        S = setting_of(series, M)
        pl = FL.planner_for(S)
        pols = {                                       # kept over chunks: decisions are remembered, not path-dependent
            "fleet": FL.FleetPolicy(pl, h, x, blind=False),
            "fleet_blind": FL.FleetPolicy(pl, h, x, blind=True),
            "fixed_price": CasePolicy(pl, "fixed_price"),
            "rule_d": UrgentPolicy(pl, {}, h, x),
        }
        _CASE.update(name=name, S=S, pols=pols)
    return _CASE


def uniform_slice(seed, P, T, lo, hi):
    """Uniforms of all P paths (drawn once per process, the same in every case), sliced to lo..hi-1."""
    key = (seed, P, T)
    if key not in _UNI:
        _UNI.clear()
        _UNI[key] = uniforms(np.random.default_rng(seed), P, T, N)
    return tuple(a[lo:hi] for a in _UNI[key])


def run_chunk(job):
    series, M, h, x, lo, hi, P, seed, work = job
    name = case_of(series, M)
    path = os.path.join(work, chunk_name(name, seed, P, lo, hi))
    if os.path.exists(path):
        return path, 0.0, True
    t0 = time.time()
    c = case_objects(series, M, h, x)
    S, pols = c["S"], c["pols"]
    Uc = uniform_slice(seed, P, S.common.T, lo, hi)
    counts = {k: RF.period0_counts(S, p) for k, p in pols.items()}
    save = {k: simulate(S, p, Uc, strict=True)[0] for k, p in pols.items()}
    save["counts"] = np.array([counts[k] for k in POLICIES])
    np.savez(path + ".tmp.npz", **save)
    os.replace(path + ".tmp.npz", path)
    return path, time.time() - t0, False


def assemble(name, seed, P, work):
    parts = []
    for lo in range(0, P, CHUNK):
        hi = min(P, lo + CHUNK)
        f = os.path.join(work, chunk_name(name, seed, P, lo, hi))
        if not os.path.exists(f):
            raise FileNotFoundError(f)
        z = np.load(f)
        parts.append({k: z[k] for k in list(POLICIES) + ["counts"]})
    arr = {k: np.concatenate([p[k] for p in parts]) for k in POLICIES}
    assert all(len(arr[k]) == P for k in POLICIES)
    return arr, parts[0]["counts"]


# ---------------------------------------------------------------- per case
def measure(f, fx, bl):
    """Relative and absolute savings from the means (or from draws of the means)."""
    return dict(s=1 - f / fx, b=1 - f / bl, a=fx - f, ab=bl - f)


def case_block(name, c):
    arr, counts, S = c["arr"], c["counts"], c["S"]
    P = len(arr["fleet"])
    means = {k: arr[k].mean() for k in POLICIES}
    ses = {k: RF.se(arr[k]) for k in POLICIES}
    pr = {p: RF.pair(p[0], p[1], arr) for p in PAIRS}
    nt = Counter(S.vtype)
    m = measure(means["fleet"], means["fixed_price"], means["fleet_blind"])
    lines = ["%s: M=%d, villages refuge %d, exposed %d, safe %d; h=%d c_X=%g c_T=%g c_D=%g c_F=%g, %d paths"
             % (name, c["M"], nt["refuge"], nt["exposed"], nt["safe"], c["h"], *c["x"], P),
             "   means: " + ", ".join("%s %.3f (%.3f)" % (k, means[k], ses[k]) for k in POLICIES)]
    for (a, b), (d, s, pc) in pr.items():
        lines.append("   %s minus %s: %.3f (%.3f), %.1f%% of %s" % (a, b, d, s, pc, RF.REF[(a, b)]))
    for k, cc in zip(POLICIES, counts):
        lines.append("   period 0 trucks to exposed, refuge, safe villages, %s: %d, %d, %d" % (k, *cc))
    lines.append("   relative saving s = %.4f, b = %.4f; absolute saving fixed minus fleet %.3f, blind minus fleet %.3f"
                 % (m["s"], m["b"], m["a"], m["ab"]))
    row = [name, c["series"], c["M"], N, P, c["h"], *c["x"], nt["refuge"], nt["exposed"], nt["safe"]]
    row += [means[k] for k in POLICIES] + [ses[k] for k in POLICIES]
    for (a, b), (d, s, pc) in pr.items():
        row += [d, s, pc]
    row += [m["s"], m["b"], m["a"], m["ab"]]
    for cc in counts:
        row += list(cc)
    return lines, row


CASE_HEAD = (["case", "series", "M", "n", "paths", "h", "c_X", "c_T", "c_D", "c_F", "refuge", "exposed", "safe"]
             + ["mean_" + k for k in POLICIES] + ["se_" + k for k in POLICIES]
             + ["fleet_minus_fixed", "se", "pct", "fleet_minus_rule_d", "se", "pct", "blind_minus_fleet", "se", "pct"]
             + ["s", "b", "abs_fixed_minus_fleet", "abs_blind_minus_fleet"]
             + ["t0_%s_%s" % (k, tp) for k in POLICIES for tp in ("exposed", "refuge", "safe")])


# ---------------------------------------------------------------- bootstrap and tests
def bootstrap_idx(P):
    return np.random.default_rng(BOOT_SEED).integers(0, P, size=(BOOTS, P))


def group_values(cases, pt, dr, members):
    """members(M) -> case names averaged at M. Returns point values and bootstrap draws per measure and M."""
    P_, D_ = {}, {}
    for M in MS:
        mem = [n for n in members(M) if n in cases]
        if not mem:
            continue
        for key in ("s", "b", "a", "ab"):
            P_.setdefault(key, {})[M] = float(np.mean([pt[n][key] for n in mem]))
            D_.setdefault(key, {})[M] = np.mean([dr[n][key] for n in mem], axis=0)
    return P_, D_, {M: len([n for n in members(M) if n in cases]) for M in MS}


def se_of(d):
    return float(np.std(d, ddof=1))


def diff_line(label, P_, D_, a, b):
    if a in P_ and b in P_:
        d = P_[a] - P_[b]
        s = se_of(D_[a] - D_[b])
        return "   %s: %.4f (%.4f)" % (label, d, s), d, s
    return "   %s: not computable (missing M)" % label, None, None


def tests_block(label, key, P_, D_):
    """Test 1 (for s), test 2 (for b), test 3 (opposite, for s) of MODEL.md; returns lines and results."""
    Ms = [M for M in MS if M in P_.get(key, {})]
    out = {}
    if 2 not in Ms or 7 not in Ms:
        return ["   %s: not computable (missing M)" % label], None
    p, d = P_[key], D_[key]
    d27 = p[2] - p[7]
    se27 = se_of(d[2] - d[7])
    steps = [(a, b, p[b] - p[a], se_of(d[b] - d[a])) for a, b in zip(Ms[:-1], Ms[1:])]
    if not np.isfinite([d27, se27] + [st[2] for st in steps] + [st[3] for st in steps]).all():
        return ["   %s: not computable (undefined ratio of costs in a bootstrap draw)" % label], None
    up = [st for st in steps if st[2] > 2 * st[3]]
    t_small = d27 > 2 * se27 and not up
    t_large = -d27 > 2 * se27
    lines = ["   %s(2) - %s(7) = %.4f (%.4f)" % (key, key, d27, se27)]
    for a, b, st, s_ in steps:
        lines.append("   step %s(%d) - %s(%d) = %.4f (%.4f)%s" % (key, b, key, a, st, s_,
                     "  raises by more than 2 SE" if st > 2 * s_ else ("  lowers by more than 2 SE" if st < -2 * s_ else "")))
    return lines, dict(small=t_small, large=t_large, d27=d27, se27=se27)


# ---------------------------------------------------------------- analysis over the cases
def analyse(cases, pt, dr):
    lines = []
    main_names = lambda M: [case_of(s, M) for s in FOUR]         # noqa: E731
    food_names = lambda M: [case_of("data_food2", M)]            # noqa: E731
    present_main = [case_of(s, M) for s in FOUR for M in MS if case_of(s, M) in cases]
    lines.append("Averages over the four data cases (data, data_slow, data_fast, data_calm): present cases per M: "
                 + ", ".join("M=%d: %d of 4" % (M, sum(n in cases for n in main_names(M))) for M in MS))
    lines.append("Series data_food2 (twice the food): present per M: "
                 + ", ".join("M=%d: %d of 1" % (M, sum(n in cases for n in food_names(M))) for M in MS))
    missing = [n for n in [case_of(s, M) for s in SERIES for M in MS] if n not in cases]
    if missing:
        lines.append("Cases not run (skipped): " + ", ".join(missing))
    results = {}
    for gname, members in (("main", main_names), ("food2", food_names)):
        P_, D_, cnt = group_values(cases, pt, dr, members)
        if not P_:
            continue
        lines.append("")
        lines.append("Group %s, bootstrap over paths (%d draws; SE in brackets):" % (gname, BOOTS))
        lines.append("   M  cases     s(M)            b(M)           abs fixed-fleet      abs blind-fleet")
        for M in MS:
            if M not in P_["s"]:
                lines.append("   %d  (no cases)" % M)
                continue
            lines.append("   %d  %d      %.4f (%.4f)   %.4f (%.4f)   %.3f (%.3f)   %.3f (%.3f)" % (
                M, cnt[M], P_["s"][M], se_of(D_["s"][M]), P_["b"][M], se_of(D_["b"][M]),
                P_["a"][M], se_of(D_["a"][M]), P_["ab"][M], se_of(D_["ab"][M])))
        lines.append("   differences M=2 minus M=7 and adjacent steps, point (SE):")
        for key in ("s", "b", "a", "ab"):
            lines.append(diff_line("%s(2)-%s(7)" % (key, key), P_[key], D_[key], 2, 7)[0])
            for a, b in zip(MS[:-1], MS[1:]):
                lines.append(diff_line("%s(%d)-%s(%d)" % (key, b, key, a), P_[key], D_[key], b, a)[0])
        results[gname] = (P_, D_)
    lines.append("")
    if "main" in results:
        P_, D_ = results["main"]
        lines.append("Verdicts (four data cases, relative saving s; the same rule for b):")
        t1_lines, t1 = tests_block("test 1 (s)", "s", P_, D_)
        t2_lines, t2 = tests_block("test 2 (b)", "b", P_, D_)
        lines.append("  test 1, smaller fleet gains more (s):")
        lines += t1_lines
        lines.append("  test 2, loss of trucks (b):")
        lines += t2_lines
        if t1 is None or t2 is None:
            lines.append("  verdict: not computable (missing M or undefined ratio)")
        else:
            lines.append("  test 1: %s" % ("HOLDS: a smaller fleet gains more" if t1["small"] else "does not hold"))
            lines.append("  test 2: %s" % ("the condition on b holds" if t2["small"]
                                           else "does not hold"))
            lines.append("  test 3: %s" % ("HOLDS: a larger fleet gains more (the opposite)" if t1["large"]
                                           else "does not hold"))
            if t1["small"]:
                overall = "a smaller fleet gains more" + ("; the reason is the loss of trucks" if t2["small"]
                                                          else "; the truck reason is not shown")
            elif t1["large"]:
                overall = "the opposite: a larger fleet gains more"
            else:
                overall = "open"
            lines.append("  overall: " + overall)
            if t1 is not None and "a" in P_ and 2 in P_["a"] and 7 in P_["a"]:
                if np.sign(P_["a"][2] - P_["a"][7]) != np.sign(t1["d27"]):
                    lines.append("  absolute savings point the other way from s: the claim must name the relative saving")
    return lines


def write_outputs(out, text_lines, rows, tune_rows):
    with open(os.path.join(out, "fleet_size.txt"), "w") as f:
        f.write(__doc__ + "\n\n" + "\n".join(text_lines) + "\n")
    with open(os.path.join(out, "fleet_size.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(CASE_HEAD)
        w.writerows(rows)
    with open(os.path.join(out, "fleet_size_tuning.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["case", "series", "M", "h", "c_X", "c_T", "c_D", "c_F", "tuning_mean", "tune_seed", "tune_paths"])
        for r in tune_rows:
            w.writerow([r["case"], r["series"], r["M"], r["h"], r["c_X"], r["c_T"], r["c_D"], r["c_F"],
                        r["tuning_mean"], r["tune_seed"], r["tune_paths"]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--paths", type=int, default=DEFAULT_PATHS, help="new paths per case (default 3000)")
    ap.add_argument("--tune", type=int, default=DEFAULT_TUNE, help="rule D tuning paths (default 500)")
    ap.add_argument("--seed-offset", type=int, default=DEFAULT_OFFSET, help="path seed = SEED + 7 + offset (default 0)")
    ap.add_argument("--cases", default="", help="comma list, e.g. n10_data_M3,n10_data_food2_M7 (default all 20)")
    ap.add_argument("--out", default=RESULTS, help="output folder (default ../results)")
    ap.add_argument("--work", default=None, help="scratch folder for tuning and chunk files (required)")
    a = ap.parse_args()
    if a.work is None:
        sys.exit("--work is required (scratch folder for tuning and chunk files, outside the repository)")
    trial = (a.paths, a.tune, a.seed_offset, a.cases) != (DEFAULT_PATHS, DEFAULT_TUNE, DEFAULT_OFFSET, "")
    out = os.path.abspath(a.out)
    if trial and os.path.realpath(out) == os.path.realpath(RESULTS):
        sys.exit("a trial (non-default --paths, --tune, --seed-offset or --cases) may not write into results/")
    all_names = [case_of(s, M) for s in SERIES for M in MS]
    wanted = [s.strip() for s in a.cases.split(",")] if a.cases else all_names
    unknown = set(wanted) - set(all_names)
    if unknown:
        sys.exit("unknown cases: %s" % ", ".join(sorted(unknown)))
    sel = [(s, M) for s in SERIES for M in MS if case_of(s, M) in wanted]
    os.makedirs(out, exist_ok=True)
    os.makedirs(os.path.join(out, "large_parts"), exist_ok=True)
    os.makedirs(a.work, exist_ok=True)
    seed = PATH_SEED + a.seed_offset
    t0 = time.time()

    # phase 1: rule D tuning, one job per case
    tuned = {}
    with Pool(a.procs) as pool:
        for rec, skipped in pool.imap_unordered(tune_job, [(s, M, a.tune, a.work) for s, M in sel], chunksize=1):
            tuned[rec["case"]] = rec
            print("tuning %s: h=%d c_X=%g c_T=%g c_D=%g c_F=%g, tuning mean %.3f, %s, elapsed %.0f s"
                  % (rec["case"], rec["h"], rec["c_X"], rec["c_T"], rec["c_D"], rec["c_F"], rec["tuning_mean"],
                     "skipped" if skipped else "%.0f s" % rec["seconds"], time.time() - t0), flush=True)
    if a.tune == DEFAULT_TUNE:
        check_against_data_cases(tuned)
        print("check: tuned rule D of M = %d equals results/data_cases.csv" % DEFAULT_M, flush=True)

    # phase 2: chunks, one case after the other so that each worker keeps its case cache
    jobs = []
    for s, M in sel:
        r = tuned[case_of(s, M)]
        h, x = r["h"], (r["c_X"], r["c_T"], r["c_D"], r["c_F"])
        for lo in range(0, a.paths, CHUNK):
            jobs.append((s, M, h, x, lo, min(a.paths, lo + CHUNK), a.paths, seed, a.work))
    with Pool(a.procs) as pool:
        for path, secs, skipped in pool.imap_unordered(run_chunk, jobs, chunksize=1):
            print("%s %s elapsed %.0f s" % ("skipped" if skipped else "done %.0f s" % secs,
                                            os.path.basename(path), time.time() - t0), flush=True)

    # analysis
    cases = {}
    for s, M in sel:
        name = case_of(s, M)
        arr, counts = assemble(name, seed, a.paths, a.work)
        r = tuned[name]
        c = dict(series=s, M=M, S=setting_of(s, M), arr=arr, counts=counts, h=r["h"],
                 x=(r["c_X"], r["c_T"], r["c_D"], r["c_F"]))
        cases[name] = c
        np.savez(os.path.join(out, "large_parts", name + "_fleet_size.npz"), counts=counts, **arr)
    text, rows = [], []
    for name, c in cases.items():
        lines, row = case_block(name, c)
        text += lines
        rows.append(row)
    idx = bootstrap_idx(a.paths)
    pt, dr = {}, {}
    for name, c in cases.items():
        arr = c["arr"]
        means = {k: arr[k].mean() for k in POLICIES}
        pt[name] = measure(means["fleet"], means["fixed_price"], means["fleet_blind"])
        draws = {k: arr[k][idx].mean(axis=1) for k in ("fleet", "fixed_price", "fleet_blind")}
        dr[name] = measure(draws["fleet"], draws["fixed_price"], draws["fleet_blind"])
    text += [""] + analyse(cases, pt, dr)
    tune_rows = [tuned[case_of(s, M)] for s, M in sel]
    write_outputs(out, text, rows, tune_rows)
    print("\n".join(text), flush=True)
    print("total %.0f s; outputs in %s" % (time.time() - t0, out), flush=True)


if __name__ == "__main__":
    sys.exit(main())
