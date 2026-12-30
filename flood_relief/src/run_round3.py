"""Third round of the revision (REVISION.md, section "Third round: plan written before the runs"): runs G1, G2r and G2c.

G1   the simple rule (revision.RuleD) tuned again on the 100 cases of R3 and R4b (run_revision.jobs_all), with the wider
     grids. Tuning paths: revision.draws with seed TUNE_SEED = SEED + 1, 500 paths, as in run_round2. Evaluation on the
     paths of the case's stored run (run_revision.paths_of, revision.run). The old rule (h and x of the second round,
     read from its file) is rerun on the same paths: its costs must equal the stored cost__rule_d of that file, and its
     tuning mean the stored tune_mean, both to 1e-9 (on the first P paths when --paths is given).
G2r  the eight R1 cases with n = 10 and M = 2, 3, on the paths of R1. The same, with the old rule taken from
     run_confirm.rule_d_params: M = 3 from part B (n = 10, the series of the case), M = 2 from part C (the series, 2).
G2c  the ten main cases of part B of run_confirm (n = 10 and 20; four data series and base). Setting and paths as
     run_confirm evaluates them: seed SEED_BASE, 2,000 paths (the first P of them with --paths). Policy:
     run_urgent_rule.UrgentPolicy simulated with large.simulate. The new rule is tuned on the tuning paths of
     run_urgent_rule (large.uniforms with seed TUNE_SEED, 500 paths). The old rule is rerun and must reproduce the
     costs of <case>__rule_d in results/large_parts/confirm.npz (relative tolerance 1e-6).

Tuning, all parts: for every h in HS3 = (0, 1, 2, 3, 5), the coordinate search of run_round2.tune_rule_d with the grids
GRIDS3 (at most three sweeps, tie rule min(..., key=lambda y: (ev(y), y))), started from zero and from the old
parameters, memo shared per h. The old (h, x) is a candidate too. The lowest tuning mean wins, ties by (h, x). The new
tuning mean is asserted to be at most the old one plus 1e-9.

Engine: revision.py (G1, G2r) and large.py (G2c). Cases, paths and stored results: run_revision.py, run_confirm.py and
run_round2.py (read only). A job writes one npz file in the work folder under a temporary name and then renames it; a
job whose file exists is skipped, so a run can be resumed. Costs are stored per path; policies rule_w (new rule) and
rule_o (old rule). Vehicle costs by village kind (vkp) exist for G1 and G2r; large.simulate gives none for G2c.

Report (--report): results/round3.txt and round3.csv, with the tests 18 and 19 (safe prices and prices without loss
charges against the new and the old rule, bootstrap as make_tables.saving), the ten main cases, the ends of the wide
grids, the new rule against the old one, and the counts of equity (case means of p11 from revision.csv and of
w1.25 from round2.csv against rule_w). Pack (--pack): large_parts/round3.npz with float32 costs.

Usage (from the src directory; the interpreter and the folders are given on the command line):
  python run_round3.py --work <folder> --list
  python run_round3.py --work <folder> --part G1 --first 1 --paths 50          # smoke test of one part
  python run_round3.py --work <folder> --match n20_data --part G2c             # one job by name
  python run_round3.py --work <folder> --stored <first round> --stored2 <second round> --procs 4      # full run
  python run_round3.py --work <folder> --stored <first round> --stored2 <second round> --report --out <folder>
  python run_round3.py --work <folder> --pack --out <folder>
A run with --paths other than the default is a trial and must use its own work folder. --match keeps only the jobs whose
name contains the text. The output of the report and the pack goes to --out (default: the results folder next to src).
Log output goes to stdout; redirect it in the shell.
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
import traceback                                         # noqa: E402
from multiprocessing import Pool                         # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np                                       # noqa: E402

import fleet as FL                                       # noqa: E402
import large as LG                                       # noqa: E402
import revision as R                                     # noqa: E402
import run_confirm as RC                                 # noqa: E402
import run_revision as RV                                # noqa: E402
import run_round2 as R2                                  # noqa: E402
import run_urgent_rule as RU                             # noqa: E402
from run_large import SEED                               # noqa: E402

_LOOKAHEAD_ORIG = RU.lookahead_costs


def lookahead_any(g, h):
    """run_lookahead.lookahead_costs for h >= 1. For h = 0 that function returns an unbound name (its loop over k = 1..h
    never runs), so here the option costs of the period alone are returned: the layers' opt_base, from which the loop
    starts (opt_base is the expected hunger of the period under the option). Used by run_urgent_rule.tables, which looks
    the name up in its own module, so the replacement applies to every UrgentPolicy of this process (also in workers)."""
    if h == 0:
        return [np.asarray(L.opt_base, dtype=float).copy() for L in g.layers]
    return _LOOKAHEAD_ORIG(g, h)


RU.lookahead_costs = lookahead_any

TUNE_SEED = SEED + 1                                     # tuning paths of the simple rule (as run_round2)
TUNE_PATHS = 500
HS3 = (0, 1, 2, 3, 5)
GRIDS3 = ((0, 0.025, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6, 3.2),  # c_X
          (0, 0.5, 1, 2, 4, 8, 16),                        # c_T
          (0, 0.5, 1, 2, 4, 8, 16),                        # c_D
          (0, 0.002, 0.01, 0.03, 0.05, 0.1, 0.2, 0.4))     # c_F
SWEEPS = 3
PARTS = ("G1", "G2r", "G2c")
BOOT_B = 2000                                            # make_tables.B
TEST_SE = 2.5
RESULTS_DIR = os.path.join(HERE, "..", "results")
REPORT_CSV = "round3.csv"
REPORT_TXT = "round3.txt"
PACK_DIR = "large_parts"
PACK_FILE = "round3.npz"
PNAMES = ("h", "c_X", "c_T", "c_D", "c_F")
GROUPS_R3 = (("all", lambda m: True), ("M2", lambda m: m == 2), ("M3", lambda m: m == 3))
GROUPS_R4B = (("all", lambda m: True), ("M2-3", lambda m: m in (2, 3)), ("M4-5", lambda m: m in (4, 5)))


# ---------------------------------------------------------------- jobs
def jobs_round3():
    """All jobs of G1, G2r and G2c in order. Each: dict(part, name, P, base, kw, spec)."""
    items = RV.jobs_all()
    out = []
    for run, job in items:                                    # G1: R3 and R4b
        if run in ("R3", "R4b"):
            out.append(dict(part="G1", name="G1__" + job["name"], P=job["P"], base=job["name"], kw=job["kw"], spec=None))
    for run, job in items:                                    # G2r: R1 with n = 10, M = 2, 3
        if run == "R1" and job["kw"]["n"] == 10 and job["kw"].get("M") in (2, 3):
            out.append(dict(part="G2r", name="G2r__" + job["name"], P=job["P"], base=job["name"], kw=job["kw"],
                            spec=None))
    for spec in RC.all_specs():                               # G2c: the ten part B cases of run_confirm
        if spec[0] == "B":
            out.append(dict(part="G2c", name="G2c__" + RC.spec_name(spec), P=RC.P_BC, base=RC.spec_name(spec), kw=None,
                            spec=spec))
    return out


def select(items, parts, first, match):
    out = []
    for part in PARTS:
        if parts and part not in parts:
            continue
        sel = [it for it in items if it["part"] == part and (not match or match in it["name"])]
        out.extend(sel[:first] if first else sel)
    return out


def job_file(work, name):
    return os.path.join(work, "%s.npz" % name)


def load_npz(folder, name):
    path = job_file(folder, name)
    if not os.path.exists(path):
        return None
    z = np.load(path, allow_pickle=False)
    d = {k: z[k] for k in z.files}
    d["meta"] = json.loads(str(d["meta"]))
    return d


def sl(U, lo, hi):
    return tuple(a[lo:hi] for a in U)


def old_params_g2r(kw):
    """Old rule D of an R1 case: M = 3 from part B of run_confirm (n = 10, its series), M = 2 from part C."""
    if kw["M"] == 3:
        spec = ("B", 10, kw["variant"], None)
    else:
        spec = ("C", kw["variant"], int(kw["M"]), None)
    return spec, RC.rule_d_params(spec)


# ---------------------------------------------------------------- tuning
def ev_revision(S, pl, Ut, store):
    """Tuning mean of revision.RuleD (revision.run) for a given h: make(h) returns ev(x) with a memo."""
    def make(h):
        memo = {}

        def ev(x):
            if x not in memo:
                pol = R.RuleD(pl, h, x)
                pol.store = store
                memo[x] = float(R.run(S, pol, Ut)["cost"].mean())
            return memo[x]
        ev.memo = memo
        return ev
    return make


def ev_urgent(S, pl, Ut, store):
    """Tuning mean of run_urgent_rule.UrgentPolicy (large.simulate) for a given h: make(h) returns ev(x)."""
    def make(h):
        memo = {}

        def ev(x):
            if x not in memo:
                memo[x] = float(LG.simulate(S, RU.UrgentPolicy(pl, store, h, x), Ut, strict=True)[0].mean())
            return memo[x]
        ev.memo = memo
        return ev
    return make


def tune_wide(make, old_h, old_x):
    """Coordinate search for every h of HS3, from zero and from the old parameters, plus the old (h, x) itself.
    Returns (new h, new x, new tuning mean, old tuning mean, number of distinct evaluations)."""
    evs = {}

    def ev_of(h):
        if h not in evs:
            evs[h] = make(h)
        return evs[h]

    old_x = tuple(float(v) for v in old_x)
    cands = []
    for h in HS3:
        ev = ev_of(h)
        for start in ((0, 0, 0, 0), old_x):
            x = tuple(start)
            for _ in range(SWEEPS):
                old = x
                for j, grid in enumerate(GRIDS3):
                    x = min([x[:j] + (v,) + x[j + 1:] for v in grid], key=lambda y: (ev(y), y))
                if x == old:
                    break
            cands.append((ev(x), h, x))
    old_m = ev_of(int(old_h))(old_x)
    cands.append((old_m, int(old_h), old_x))
    m, h, x = min(cands, key=lambda c: (c[0], c[1], c[2]))
    evals = sum(len(e.memo) for e in evs.values())
    return int(h), tuple(x), float(m), float(old_m), evals


def revision_policy(pl, h, x, store):
    pol = R.RuleD(pl, h, x)
    pol.store = store
    return pol


# ---------------------------------------------------------------- G1 and G2r
def revision_job(item, S, pl, P, old_h, old_x):
    """Tuning and the evaluation of the new and the old rule on the paths of the case (revision engine)."""
    n, T = S.n, S.common.T
    Ut = R.draws(TUNE_SEED, TUNE_PATHS, T, n)
    store = {}
    h, x, tm, old_m, evals = tune_wide(ev_revision(S, pl, Ut, store), old_h, old_x)
    assert tm <= old_m + 1e-9, "new tuning mean above the old one: %r %r" % (tm, old_m)
    U = RV.paths_of(n, T, P)
    out_w = R.run(S, revision_policy(pl, h, x, store), U)
    out_o = R.run(S, revision_policy(pl, old_h, old_x, store), U)
    arrays = {"cost__rule_w": np.asarray(out_w["cost"], dtype=float), "vkp__rule_w": R2.vkp_of(out_w, S),
              "cost__rule_o": np.asarray(out_o["cost"], dtype=float), "vkp__rule_o": R2.vkp_of(out_o, S)}
    meta = dict(paths=int(P), old_h=int(old_h), old_x=[float(v) for v in old_x], old_tuning_mean=old_m,
                new_h=int(h), new_x=[float(v) for v in x], new_tuning_mean=tm, tune_evals=int(evals),
                tune_paths=TUNE_PATHS, tune_seed=int(TUNE_SEED), n=n, T=T, kinds=S.kinds, vtype=S.vtype,
                M=int(S.common.M))
    return arrays, meta


def job_g1(item, ctx, paths_over):
    S = RV.build_setting(item["kw"])
    pl = RV.planner_of(S)
    n, T = S.n, S.common.T
    P = paths_over or item["P"]
    st = load_npz(ctx["stored2"], "S1__" + item["base"])
    if st is None:
        raise FileNotFoundError("second round file of %s not found in %s" % (item["base"], ctx["stored2"]))
    old_h, old_x = int(st["tune_h"]), tuple(float(v) for v in st["tune_x"])
    arrays, meta = revision_job(item, S, pl, P, old_h, old_x)
    stored_mean = float(st["tune_mean"])
    assert abs(meta["old_tuning_mean"] - stored_mean) <= 1e-9, \
        "old tuning mean %r differs from the stored %r" % (meta["old_tuning_mean"], stored_mean)
    ref = np.asarray(st["cost__rule_d"], dtype=float)
    assert len(ref) >= P, "stored costs shorter than P"
    diff = float(np.max(np.abs(arrays["cost__rule_o"] - ref[:P])))
    assert diff <= 1e-9, "old rule does not reproduce the stored costs: max difference %.3g" % diff
    meta.update(part="G1", rerun_check_max_abs=diff, stored_tuning_mean=stored_mean)
    return arrays, meta


def job_g2r(item, ctx, paths_over):
    S = RV.build_setting(item["kw"])
    pl = RV.planner_of(S)
    P = paths_over or item["P"]
    spec, (old_h, old_x) = old_params_g2r(item["kw"])
    arrays, meta = revision_job(item, S, pl, P, old_h, old_x)
    meta.update(part="G2r", old_spec=RC.spec_name(spec))
    return arrays, meta


# ---------------------------------------------------------------- G2c
def job_g2c(item, ctx, paths_over):
    spec = item["spec"]
    S = RC.spec_setting(spec)
    pl = FL.planner_for(S)
    n, T = S.n, S.common.T
    P = paths_over or item["P"]
    old_h, old_x = RC.rule_d_params(spec)
    Ut = LG.uniforms(np.random.default_rng(TUNE_SEED), TUNE_PATHS, T, n)
    store = {}
    h, x, tm, old_m, evals = tune_wide(ev_urgent(S, pl, Ut, store), old_h, old_x)
    assert tm <= old_m + 1e-9, "new tuning mean above the old one: %r %r" % (tm, old_m)
    # the paths of run_confirm (seed SEED_BASE, P_BC paths); the first P of them when P is smaller
    U = sl(RC.uniform_of(RC.SEED_BASE, RC.P_BC, T, n), 0, P)
    out_w = LG.simulate(S, RU.UrgentPolicy(pl, store, h, x), U, strict=True)[0]
    out_o = LG.simulate(S, RU.UrgentPolicy(pl, {}, int(old_h), tuple(float(v) for v in old_x)), U, strict=True)[0]
    arrays = {"cost__rule_w": np.asarray(out_w, dtype=float), "cost__rule_o": np.asarray(out_o, dtype=float)}
    with np.load(ctx["confirm"]) as z:
        ref = np.asarray(z[item["base"] + "__rule_d"], dtype=float)[:P]
    ok = bool(np.allclose(arrays["cost__rule_o"], ref, rtol=1e-6, atol=1e-6))
    diff = float(np.max(np.abs(arrays["cost__rule_o"] - ref)))
    assert ok, "old rule does not reproduce confirm rule_d of %s: max difference %.3g" % (item["base"], diff)
    meta = dict(part="G2c", paths=int(P), old_h=int(old_h), old_x=[float(v) for v in old_x], old_tuning_mean=old_m,
                new_h=int(h), new_x=[float(v) for v in x], new_tuning_mean=tm, tune_evals=int(evals),
                tune_paths=TUNE_PATHS, tune_seed=int(TUNE_SEED), n=n, T=T,
                kinds=[lab.split("|")[0] for lab in S.vtype], vtype=list(S.vtype),
                M=int(S.common.M), spec=[str(v) if v is not None else None for v in spec],
                rerun_check_max_abs=diff)
    return arrays, meta


# ---------------------------------------------------------------- running
def run_item(args):
    item, work, paths_over, ctx = args
    name = item["name"]
    path = job_file(work, name)
    if os.path.exists(path):
        return name, 0.0, True, None, None
    t0 = time.perf_counter()
    try:
        fn = {"G1": job_g1, "G2r": job_g2r, "G2c": job_g2c}[item["part"]]
        arrays, meta = fn(item, ctx, paths_over)
        meta.update(name=name, seconds=time.perf_counter() - t0)
        arrays["meta"] = np.array(json.dumps(meta, default=float))
        tmp = path + ".tmp.npz"
        np.savez(tmp, **arrays)
        os.replace(tmp, path)
        return name, time.perf_counter() - t0, False, None, meta
    except Exception:
        return name, time.perf_counter() - t0, False, traceback.format_exc(), None


# ---------------------------------------------------------------- statistics (report)
def saving_like(A, C, seed=1):
    """make_tables.saving on arrays of cases x paths: average over cases of 1 - mean(A) / mean(C), bootstrap over paths
    with one weight vector per draw (the same for all cases). Returns (mean, standard error, per case), as fractions."""
    A = np.asarray(A, dtype=float)
    C = np.asarray(C, dtype=float)
    single = 1 - A.mean(1) / C.mean(1)
    rng = np.random.default_rng(seed)
    P = A.shape[1]
    draws = np.empty(BOOT_B)
    for k in range(BOOT_B):
        w = np.bincount(rng.integers(0, P, P), minlength=P)
        draws[k] = np.mean(1 - (A @ w) / (C @ w))
    return float(single.mean()), float(draws.std(ddof=1)), single


def pair_arrays(A_list, C_list):
    """Stacks two lists of path arrays on their common number of paths."""
    P = min(min(len(a) for a in A_list), min(len(c) for c in C_list))
    return (np.array([np.asarray(a, dtype=float)[:P] for a in A_list]),
            np.array([np.asarray(c, dtype=float)[:P] for c in C_list]))


def verdict(m, se):
    if not se > 0:
        return "no standard error"
    z = m / se
    return ("clearly positive (saving)" if z > TEST_SE else "clearly negative (cost)" if z < -TEST_SE
            else "no clear difference")


def saving_line(lines, title, A_list, C_list, names):
    if not A_list or any(a is None for a in A_list) or any(c is None for c in C_list):
        lines.append("%s: not computable (missing jobs)" % title)
        return None
    A, C = pair_arrays(A_list, C_list)
    m, se, single = saving_like(A, C)
    z = m / se if se > 0 else float("nan")
    lines.append("%s: mean saving %+.3f%%, standard error %.3f%% (z = %+.2f), cases %d, positive in %d, min %+.2f%%, "
                 "max %+.2f%%, %s" % (title, 100 * m, 100 * se, z, len(single), int(np.sum(single > 0)),
                                       100 * single.min(), 100 * single.max(), verdict(m, se)))
    lines.append("   per case: " + ", ".join("%s %+.2f%%" % (nm, 100 * s) for nm, s in zip(names, single)))
    return m, se


# ---------------------------------------------------------------- report
def report(work, stored, stored2, confirm, out_dir, items):
    lines, rows = [], []
    w = lines.append
    loaded = {it["name"]: load_npz(work, it["name"]) for it in items}
    missing = [it["name"] for it in items if loaded[it["name"]] is None]
    cache1 = {}

    def stored1(base):
        if base not in cache1:
            cache1[base] = load_npz(stored, base) if stored else None
        return cache1[base]

    def get(it, key):
        d = loaded[it["name"]]
        return None if d is None or key not in d else np.asarray(d[key], dtype=float)

    def meta(it):
        d = loaded[it["name"]]
        return None if d is None else d["meta"]

    def sget(it, key):
        d = stored1(it["base"])
        return None if d is None or key not in d else np.asarray(d[key], dtype=float)

    g1 = [it for it in items if it["part"] == "G1"]
    g2r = [it for it in items if it["part"] == "G2r"]
    g2c = [it for it in items if it["part"] == "G2c"]
    w("Third round of the revision: results of the runs of REVISION.md, section \"Third round\"")
    w("Written by run_round3.py --report. Bootstrap as make_tables.saving (seed 1, %d draws). A saving is clear when it is"
      " beyond %.1f standard errors. Results are reported as they are." % (BOOT_B, TEST_SE))
    w("Missing jobs: %d%s" % (len(missing), (" (" + ", ".join(missing[:12]) + (" ..." if len(missing) > 12 else ""))
                              + ")" if missing else ""))
    w("")
    # tuning summary
    w("== Tuning: old and new rule on the tuning paths")
    for part_name, group in (("G1", g1), ("G2r", g2r), ("G2c", g2c)):
        ms = [meta(it) for it in group if meta(it) is not None]
        if not ms:
            w("   %s: not computable (missing jobs)" % part_name)
            continue
        better = sum(m["new_tuning_mean"] < m["old_tuning_mean"] - 1e-9 for m in ms)
        hch = sum(m["new_h"] != m["old_h"] for m in ms)
        xch = sum(tuple(m["new_x"]) != tuple(m["old_x"]) for m in ms)
        w("   %s: %d jobs; tuning mean lower in %d, h changed in %d, x changed in %d; mean of old %.4f, new %.4f"
          % (part_name, len(ms), better, hch, xch, np.mean([m["old_tuning_mean"] for m in ms]),
             np.mean([m["new_tuning_mean"] for m in ms])))
    w("")
    # parameters at the ends of the wide grids
    w("== Parameters at the ends of the wide grids (new rule; lower end = first grid value, upper end = last)")
    grids = (HS3,) + GRIDS3
    for title, group in (("G1 R3", [it for it in g1 if it["base"].startswith("R3__")]),
                         ("G1 R4b", [it for it in g1 if it["base"].startswith("R4b__")]),
                         ("G2r", g2r), ("G2c", g2c)):
        ms = [meta(it) for it in group if meta(it) is not None]
        if not ms:
            w("   %s: not computable (missing jobs)" % title)
            continue
        parts = []
        for j, pn in enumerate(PNAMES):
            vals = [m["new_h"] if j == 0 else m["new_x"][j - 1] for m in ms]
            g = grids[j]
            lo = sum(v == g[0] for v in vals)
            hi = sum(v == g[-1] for v in vals)
            parts.append("%s at lower end %d, at upper end %d" % (pn, lo, hi))
        w("   %s (%d jobs): %s" % (title, len(ms), "; ".join(parts)))
    w("")
    # tests 18 and 19
    w("== Tests 18 and 19: average saving of the stored prices against the new rule (rule_w) and the old rule (rule_o)")
    for base_prefix, groups in (("R3__", GROUPS_R3), ("R4b__", GROUPS_R4B)):
        for gname, pred in groups:
            sel = [it for it in g1 if it["base"].startswith(base_prefix) and pred(it["kw"]["M"])]
            label = "%s %s (%d cases)" % (base_prefix[:-2], gname, len(sel))
            names = [it["base"][len(base_prefix):] for it in sel]
            for test, pol in ((18, "cost__p11"), (19, "cost__p00")):
                for ref in ("rule_w", "rule_o"):
                    saving_line(lines, "  Test %d %s, %s against %s" % (test, label, pol[6:], ref),
                                [sget(it, pol) for it in sel], [get(it, "cost__" + ref) for it in sel], names)
    w("")
    # the ten main cases
    w("== The ten main cases: safe prices (confirm, <case>__safe) against rule_w and rule_o")
    conf = None
    if confirm and os.path.exists(confirm):
        conf = np.load(confirm)
    main = []
    for it in g2c:
        n_, v_ = it["spec"][1], it["spec"][2]
        safe = np.asarray(conf[it["base"] + "__safe"], dtype=float) if conf is not None else None
        main.append((it, n_, v_, safe))
    for gname, pred in (("all ten", lambda n_, v_: True), ("n = 10 (five)", lambda n_, v_: n_ == 10),
                        ("n = 20 (five)", lambda n_, v_: n_ == 20),
                        ("data n = 10 (four)", lambda n_, v_: n_ == 10 and v_ != "base"),
                        ("data n = 20 (four)", lambda n_, v_: n_ == 20 and v_ != "base"),
                        ("base (two)", lambda n_, v_: v_ == "base")):
        sel = [(it, s) for it, n_, v_, s in main if pred(n_, v_)]
        for ref in ("rule_w", "rule_o"):
            saving_line(lines, "  Main cases %s: safe against %s" % (gname, ref),
                        [s for _, s in sel] if conf is not None else [None], [get(it, "cost__" + ref) for it, _ in sel],
                        [it["base"] for it, _ in sel])
    for it, n_, v_, s in main:
        for ref in ("rule_w", "rule_o"):
            saving_line(lines, "  Main case %s: safe against %s" % (it["base"], ref),
                        [s] if s is not None else [None], [get(it, "cost__" + ref)], [it["base"]])
    w("")
    # new against old
    w("== Mean cost of the new rule against the old rule (saving of rule_w: positive means rule_w is cheaper)")
    for title, group in (("G1 R3", [it for it in g1 if it["base"].startswith("R3__")]),
                         ("G1 R4b", [it for it in g1 if it["base"].startswith("R4b__")]),
                         ("G2r", g2r), ("G2c", g2c)):
        saving_line(lines, "  %s: rule_w against rule_o" % title, [get(it, "cost__rule_w") for it in group],
                    [get(it, "cost__rule_o") for it in group], [it["base"] for it in group])
    w("")
    # equity
    rev_rows = read_rows(os.path.join(RESULTS_DIR, "revision.csv"))
    rev = {(r["case"], r["policy"]): r for r in rev_rows}
    r2_rows = read_rows(os.path.join(RESULTS_DIR, "round2.csv"))
    r2 = {(r["case"], r["policy"]): r for r in r2_rows}
    w("== Equity: case means of p11 (revision.csv) and of w1.25 (round2.csv) against rule_w")
    eq_groups = (("R3", [it for it in g1 if it["base"].startswith("R3__")]),
                 ("R4b", [it for it in g1 if it["base"].startswith("R4b__")]),
                 ("R1 n10 M2-3", g2r))
    for title, group in eq_groups:
        ent = [(it, loaded[it["name"]]) for it in group if loaded[it["name"]] is not None]
        if not ent:
            w("   %s: not computable (missing jobs)" % title)
            continue
        cnt = dict(tot=0, exp=0, both=0, n=0, miss=0)
        ctyp = {"p00": [], "p11": [], "rule_o": [], "rule_w": []}
        for it, d in ent:
            base = it["base"]
            p11, p00 = rev.get((base, "p11")), rev.get((base, "p00"))
            if p11 is None or p00 is None:
                cnt["miss"] += 1
                continue
            tot_w, exp_w = float(d["cost__rule_w"].mean()), float(d["vkp__rule_w"][:, 1].mean())
            t11, e11 = float(p11["mean"]), float(p11["vcost_exposed"])
            cnt["n"] += 1
            cnt["tot"] += int(t11 < tot_w)
            cnt["exp"] += int(e11 < exp_w)
            cnt["both"] += int(t11 < tot_w and e11 < exp_w)
            for key, row in (("p00", p00), ("p11", p11)):
                ctyp[key].append([float(row[c]) for c in ("vcost_safe", "vcost_exposed", "vcost_refuge")])
            ctyp["rule_o"].append(d["vkp__rule_o"].mean(axis=0))
            ctyp["rule_w"].append(d["vkp__rule_w"].mean(axis=0))
        w("   %s (%d cases, %d without revision.csv rows): p11 lower in total %d, exposed %d, both %d"
          % (title, cnt["n"], cnt["miss"], cnt["tot"], cnt["exp"], cnt["both"]))
        if cnt["n"]:
            w("      mean cost by village type (safe, exposed, refuge): " + "; ".join(
                "%s %s" % (k, "(%.3f, %.3f, %.3f)" % tuple(np.mean(np.asarray(v, float), axis=0)))
                for k, v in ctyp.items()))
        # w1.25 of S2 against rule_w
        c_tot = c_exp = c_both = c_n = 0
        for it, d in ent:
            row = r2.get(("S2__" + it["base"], "w1.25"))
            if row is None:
                continue
            c_n += 1
            tot_w, exp_w = float(d["cost__rule_w"].mean()), float(d["vkp__rule_w"][:, 1].mean())
            a, b = float(row["mean"]) < tot_w, float(row["vk_exposed"]) < exp_w
            c_tot += int(a)
            c_exp += int(b)
            c_both += int(a and b)
        w("   %s, weight w1.25 of S2 (round2.csv) against rule_w (%d cases): total lower %d, exposed lower %d, both %d"
          % (title, c_n, c_tot, c_exp, c_both))
    w("")
    # rows of the csv
    for it in items:
        d = loaded[it["name"]]
        if d is None:
            continue
        m = d["meta"]
        for pol in ("rule_o", "rule_w"):
            if "cost__" + pol not in d:
                continue
            c = np.asarray(d["cost__" + pol], dtype=float)
            se = c.std(ddof=1) / np.sqrt(len(c))
            vk = ("vkp__" + pol) in d
            v = np.asarray(d["vkp__" + pol], dtype=float) if vk else None
            h, x, tm = (m["old_h"], m["old_x"], m["old_tuning_mean"]) if pol == "rule_o" else (
                m["new_h"], m["new_x"], m["new_tuning_mean"])
            rows.append(dict(part=it["part"], case=it["base"], policy=pol, paths=len(c), mean=float(c.mean()),
                             se=float(se), vk_safe=float(v[:, 0].mean()) if vk else "",
                             vk_exposed=float(v[:, 1].mean()) if vk else "",
                             vk_refuge=float(v[:, 2].mean()) if vk else "", h=int(h), c_X=x[0], c_T=x[1], c_D=x[2],
                             c_F=x[3], tuning_mean=float(tm)))
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, REPORT_CSV), "w", newline="") as f:
        if rows:
            wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            wr.writeheader()
            wr.writerows(rows)
    with open(os.path.join(out_dir, REPORT_TXT), "w") as f:
        f.write("\n".join(lines) + "\n")
    return lines, missing


def read_rows(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------- pack
def pack(work, out_dir, items):
    arrays, missing = {}, []
    for it in items:
        d = load_npz(work, it["name"])
        if d is None:
            missing.append(it["name"])
            continue
        for k in d:
            if not k.startswith("cost__"):
                continue
            if k == "cost__rule_o" and it["part"] == "G1":
                continue                                   # G1 carries the new rule only
            c = np.asarray(d[k], dtype=float)
            if not np.all(np.isfinite(c)):
                raise RuntimeError("non-finite costs: %s %s" % (it["name"], k))
            arrays["%s__%s" % (it["name"], k[len("cost__"):])] = c.astype(np.float32)
    os.makedirs(os.path.join(out_dir, PACK_DIR), exist_ok=True)
    path = os.path.join(out_dir, PACK_DIR, PACK_FILE)
    tmp = path + ".tmp.npz"
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)
    print("missing jobs %d" % len(missing), flush=True)
    print("arrays %d, packed file %s, size %.2f MB" % (len(arrays), os.path.abspath(path),
                                                      os.path.getsize(path) / 1e6), flush=True)
    return path


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--work", required=True, help="work folder of the job files of this round")
    ap.add_argument("--stored", default=None, help="folder of the npz files of the first round (read only)")
    ap.add_argument("--stored2", default=None, help="folder of the npz files of the second round (read only)")
    ap.add_argument("--confirm", default=os.path.join(RESULTS_DIR, "large_parts", "confirm.npz"),
                    help="confirm.npz of run_confirm (read only)")
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--part", action="append", default=None, help="part to run (G1, G2r, G2c)")
    ap.add_argument("--first", type=int, default=0, help="only the first N jobs of each selected part")
    ap.add_argument("--match", default="", help="only the jobs whose name contains this text")
    ap.add_argument("--paths", type=int, default=None, help="paths of every job (trial)")
    ap.add_argument("--list", action="store_true", help="list the jobs and exit")
    ap.add_argument("--report", action="store_true", help="read the jobs and write the report")
    ap.add_argument("--pack", action="store_true", help="read the jobs and write large_parts/round3.npz under --out")
    ap.add_argument("--out", default=RESULTS_DIR, help="folder of the report and the pack")
    a = ap.parse_args()
    items_all = jobs_round3()
    if a.list:
        for it in items_all:
            print(it["part"], it["name"], it["P"])
        print("jobs", len(items_all))
        return
    os.makedirs(a.work, exist_ok=True)
    if a.pack:
        pack(a.work, a.out, items_all)
        return
    if a.report:
        if a.stored is None:
            raise SystemExit("--report needs --stored (the first round)")
        lines, missing = report(a.work, a.stored, a.stored2, a.confirm, a.out, items_all)
        print("report written to", os.path.abspath(a.out), "missing jobs", len(missing), flush=True)
        print("\n".join(lines), flush=True)
        return
    if a.stored2 is None:
        raise SystemExit("the jobs need --stored2 (the second round)")
    ctx = dict(stored2=a.stored2, confirm=a.confirm)
    sel = select(items_all, a.part, a.first, a.match)
    print("jobs selected %d, paths override %s, procs %d" % (len(sel), a.paths, a.procs), flush=True)
    t0 = time.perf_counter()
    done, failed = 0, []
    with Pool(a.procs) as pool:
        for name, secs, skipped, err, meta in pool.imap(run_item, [(it, a.work, a.paths, ctx) for it in sel],
                                                       chunksize=1):
            done += 1
            if err is not None:
                failed.append(name)
                print("FAILED %s after %.1f s:\n%s" % (name, secs, err), flush=True)
                continue
            extra = ""
            if meta is not None:
                extra = " | tune h %d x %s mean %.4f (old h %d x %s mean %.4f)" % (
                    meta["new_h"], meta["new_x"], meta["new_tuning_mean"], meta["old_h"], meta["old_x"],
                    meta["old_tuning_mean"])
            print("%4d done %-62s %8.1f s%s  (elapsed %.1f min)%s"
                  % (done, name, secs, " (skipped)" if skipped else "", (time.perf_counter() - t0) / 60, extra),
                  flush=True)
    print("finished %d jobs in %.1f min, failed %d%s" % (done, (time.perf_counter() - t0) / 60, len(failed),
                                                       (": " + ", ".join(failed)) if failed else ""), flush=True)


if __name__ == "__main__":
    main()
