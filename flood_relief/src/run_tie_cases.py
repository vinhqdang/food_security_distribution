"""Are such ties common, and does breaking them toward safety help? (MODEL.md section 6, "Are such ties common, and
does breaking them toward safety help? (written before running it)")

Setting: n = 10 villages with the data parameters of data_setting(10, variant), variant in data, data_slow, data_fast,
data_calm. The number of villages of each type (safe, exposed, refuge; the order of TYPES in large.py) is a mix. New
mixes: (6,2,2), (2,4,4), (4,2,4), (4,4,2), (3,2,5), (3,5,2). The reference mix (4,3,3) is the mix of data_setting and
enters no test. M in (2, 3, 4, 5) trucks (with_trucks). Vtype is replaced by the mix; all other parameters are those
of data_setting. New mixes: 96 cases; reference: 16 cases. Names: n10_<variant>_mix<safe>-<exposed>-<refuge>_M<M>.

Policies on the same paths:
  fixed     fixed prices (CasePolicy "fixed_price"), with the first 20 paths checked against the eps = 0 policy;
  safe      fixed prices plus 0.02 * P(truck cut off next period) for every option (TieBreakPolicy, eps = 0.02),
            i.e. the tie-break toward safety;
  risky     the same with eps = -0.02, the tie-break toward risk;
  look      the look-ahead with the whole fleet (FleetPolicy, not blind), only in the 28 data cases (variant data,
            all mixes, all M), with rule D tuned per case on 500 paths (seed SEED + 1, run_fleet_size.tune_rule_d).
Fixed, safe and risky run on all paths of all cases; look-ahead in chunks of 50 paths.

Tie: a case has a tie if the safe and the risky tie-break send different numbers of trucks to exposed villages in
period 0 and the priced costs of the two choices, without the eps term and in the true period-0 state, differ by less
than 0.01. The priced cost of a choice is the sum of its fixed-price costs (the knapsack costs of fleet.py).

Paths: --paths new paths (default 2,000) with seed SEED + 8 + seed offset, drawn once and sliced, the same paths in
every case. The default offset is 0. The first 20 paths of each case are checked: the eps = 0 policy equals the fixed
prices of CasePolicy. Period-0 actions of each policy are recomputed from the policy and checked against the
margin code of run_tie_break.py.

Tests (new mixes only; relative saving 1 - mean(a) / mean(b) per case; standard errors by bootstrap over paths,
2,000 draws with the path indices of run_fleet_size.py, the same for all cases; averages over cases are averages of
the per-case point values, their draws are averages of the per-case draws):
 1. Ties are common if at least a quarter of the 96 new-mix cases have a tie.
 2. Safety is the right side if, averaged over the tie cases, the relative saving of safe against risky exceeds two
    standard errors, and safe is worse than risky by more than two standard errors (its own standard error) in at
    most a tenth of the tie cases. If no case has a tie, the test is not computable.
 3. The tie-break toward safety is worth adding if its relative saving against fixed prices, averaged over all 96
    new-mix cases, exceeds two standard errors.
 4. Looking ahead adds something if its relative saving against the safe tie-break, averaged over the 24 new-mix
    data cases, exceeds two standard errors.
The reference mix and the ties by M, by mix and by variant are reported as description.

Outputs in <out> (default ../results): tie_cases.txt (this docstring, per-case lines, description tables, tests and
the reference mix), tie_cases.csv (one row per case), large_parts/tie_cases.npz (one compressed file: per case the
costs of fixed, safe, risky and look (exact values, integer type when a value set is integral, otherwise float64),
the full period-0 actions, the period-0 truck counts per type, the priced costs of the choices and the tie flag),
tie_cases_tuning.csv (tuned rule D parameters per look-ahead case). Intermediate files are kept in --work, outside the
repository: one file per case for the tuning, the cheap policies and each look-ahead chunk; file names contain the seed
and the number of paths, so a rerun skips finished jobs.

Usage (from the src directory):
  python run_tie_cases.py --work <scratch folder>                              # full run, writes ../results/
  python run_tie_cases.py --work <scratch> --paths 20 --tune 20 --seed-offset -4 --cases n10_data_mix6-2-2_M2 \
      --out <scratch>/trial
A run with --paths, --tune, --seed-offset or --cases other than the defaults is a trial and may not write into
results/. Trials use --seed-offset -4 (seed SEED + 4).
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
import run_tie_break as TB                               # noqa: E402
from large import TYPES, CasePolicy, Setting, simulate   # noqa: E402
from run_data_cases import data_setting                  # noqa: E402
from run_large import RESULTS, SEED                      # noqa: E402

N = 10
VARIANTS = ("data", "data_slow", "data_fast", "data_calm")
NEW_MIXES = ((6, 2, 2), (2, 4, 4), (4, 2, 4), (4, 4, 2), (3, 2, 5), (3, 5, 2))
REF_MIX = (4, 3, 3)
MIXES = NEW_MIXES + (REF_MIX,)
MS = (2, 3, 4, 5)
REF_M = 3
DEFAULT_PATHS, DEFAULT_TUNE, DEFAULT_OFFSET = 2000, 500, 0
PATH_SEED = SEED + 8
TUNE_SEED = R.TUNE_SEED                                  # SEED + 1, as in run_fleet_size.py
CHUNK = RF.CHUNK
BOOTS = R.BOOTS
EPS_SAFE, EPS_RISK = 0.02, -0.02
TIE_TOL = 0.01
CHECK_PATHS = 20
PROCS = 4
_LOOK = {}

assert all(sum(m) == N for m in MIXES) and len(set(MIXES)) == len(MIXES)
assert TUNE_SEED == SEED + 1


# ---------------------------------------------------------------- cases and settings
def case_name(variant, mix, M):
    return "n%d_%s_mix%d-%d-%d_M%d" % (N, variant, mix[0], mix[1], mix[2], M)


def all_specs():
    return [(v, mix, M) for v in VARIANTS for mix in MIXES for M in MS]


def is_ref(mix):
    return mix == REF_MIX


def is_look(variant):
    return variant == "data"


def mix_setting(spec):
    """data_setting(N, variant) with M replaced (with_trucks) and vtype replaced by the mix, in TYPES order."""
    variant, mix, M = spec
    name = case_name(variant, mix, M)
    base = data_setting(N, variant)
    S = R.with_trucks(base, name, M)
    vt = [t for t, c in zip(TYPES, mix) for _ in range(c)]
    assert len(vt) == N and all(vt.count(t) == c for t, c in zip(TYPES, mix)), name
    if is_ref(mix) and M == REF_M:
        assert vt == base.vtype and S.common == base.common and S.tparams == base.tparams, name
    return Setting(name, N, S.common, S.tparams, vt)


# ---------------------------------------------------------------- period-0 helpers
def period0_actions(pol, S):
    """Period-0 actions of a policy at the start state (the policy's own decision)."""
    pol.start(0)
    return [int(a) for a in pol.act(0, S.common.W0, [0] * S.n, S.common.cumF(0), 0)]


def period0_choice(S, pl, eps):
    """Period-0 choice of TieBreakPolicy with this eps, as its _decide with no trucks out, and the priced cost of
    the choice without the eps term (the margin code of run_tie_break.margins)."""
    pol = TB.TieBreakPolicy(pl, eps)
    pol.start(0)
    tb, n = pol.tb, S.n
    g = np.array([tb.gid(i, pol.nodes[i], 0) for i in range(n)], dtype=np.int64)
    W, D = S.common.W0, S.common.cumF(0)
    OG, A, cnt, C, _ = pol._mats(g, 0, W)
    ar = np.arange(n)
    k = FL.knap(C + eps * tb.ocut[OG], A, cnt, pl.p.M, pl.p.K, D)
    acts = [int(tb.oact[o]) for o in OG[ar, k]]
    return acts, float(C[ar, k].sum())


def truck_counts(acts, vtype):
    """Trucks sent to villages of each type, in TYPES order (safe, exposed, refuge)."""
    return [sum(1 for a, t in zip(acts, vtype) if a in (1, 2) and t == tp) for tp in TYPES]


def exact(x):
    """Costs as they are: integer type if every value is an integer, otherwise float64. Never float32."""
    x = np.asarray(x, dtype=float)
    if np.all(np.isfinite(x)) and np.array_equal(x, np.round(x)):
        return x.astype(np.int64)
    return x


# ---------------------------------------------------------------- phase 1: rule D tuning (look-ahead cases)
def tune_file(work, name, tune):
    return os.path.join(work, "%s_tune_seed%d_paths%d.json" % (name, TUNE_SEED, tune))


def tune_job(arg):
    spec, tune, work = arg
    name = case_name(*spec)
    path = tune_file(work, name, tune)
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f), True
    t0 = time.time()
    h, x, m = R.tune_rule_d(mix_setting(spec), tune)
    rec = dict(case=name, variant=spec[0], safe=spec[1][0], exposed=spec[1][1], refuge=spec[1][2], M=spec[2],
               h=h, c_X=x[0], c_T=x[1], c_D=x[2], c_F=x[3], tuning_mean=m, tune_seed=TUNE_SEED, tune_paths=tune,
               seconds=time.time() - t0)
    with open(path + ".tmp", "w") as f:
        json.dump(rec, f, indent=1)
    os.replace(path + ".tmp", path)
    return rec, False


# ---------------------------------------------------------------- phase 2: the cheap policies on all paths
def cheap_file(work, name, seed, P):
    return os.path.join(work, "%s_cheap_seed%d_paths%d.npz" % (name, seed, P))


def cheap_job(arg):
    spec, seed, P, work = arg
    name = case_name(*spec)
    path = cheap_file(work, name, seed, P)
    if os.path.exists(path):
        return path, 0.0, True
    t0 = time.time()
    S = mix_setting(spec)
    pl = FL.planner_for(S)                               # one planner per case: tables are built once
    T = S.common.T
    acts, cost = {}, {}
    for key, eps in (("fixed", 0.0), ("safe", EPS_SAFE), ("risky", EPS_RISK)):
        acts[key], cost[key] = period0_choice(S, pl, eps)
        assert period0_actions(TB.TieBreakPolicy(pl, eps), S) == acts[key], (name, key)
    fixed_pol = CasePolicy(pl, "fixed_price")
    assert period0_actions(fixed_pol, S) == acts["fixed"], name
    Uall = R.uniform_slice(seed, P, T, 0, P)
    k = min(CHECK_PATHS, P)
    Uk = R.uniform_slice(seed, P, T, 0, k)
    c_fix = simulate(S, CasePolicy(pl, "fixed_price"), Uk, strict=True)[0]
    c_tb0 = simulate(S, TB.TieBreakPolicy(pl, 0.0), Uk, strict=True)[0]
    assert np.array_equal(c_fix, c_tb0), "eps = 0 differs from fixed_price on the first paths: %s" % name
    costs = {
        "fixed": simulate(S, fixed_pol, Uall, strict=True)[0],
        "safe": simulate(S, TB.TieBreakPolicy(pl, EPS_SAFE), Uall, strict=True)[0],
        "risky": simulate(S, TB.TieBreakPolicy(pl, EPS_RISK), Uall, strict=True)[0],
    }
    save = {}
    for key in ("fixed", "safe", "risky"):
        assert costs[key].shape == (P,), name
        save["cost_" + key] = exact(costs[key])
        save["acts_" + key] = np.array(acts[key], dtype=np.int8)
        save["counts_" + key] = np.array(truck_counts(acts[key], S.vtype), dtype=np.int64)
        save["choice_" + key] = np.array(cost[key], dtype=float)
    np.savez(path + ".tmp.npz", **save)
    os.replace(path + ".tmp.npz", path)
    return path, time.time() - t0, False


# ---------------------------------------------------------------- phase 3: look-ahead chunks (data cases)
def look_file(work, name, seed, P, lo, hi):
    return os.path.join(work, "%s_look_seed%d_paths%d_%06d_%06d.npz" % (name, seed, P, lo, hi))


def look_job(arg):
    spec, h, x, lo, hi, P, seed, work = arg
    name = case_name(*spec)
    path = look_file(work, name, seed, P, lo, hi)
    if os.path.exists(path):
        return path, 0.0, True
    t0 = time.time()
    if _LOOK.get("name") != name:                        # decisions are remembered over chunks, not path-dependent
        _LOOK.clear()
        S = mix_setting(spec)
        pl = FL.planner_for(S)
        _LOOK.update(name=name, S=S, pol=FL.FleetPolicy(pl, h, tuple(x), blind=False))
    S, pol = _LOOK["S"], _LOOK["pol"]
    Uc = R.uniform_slice(seed, P, S.common.T, lo, hi)
    acts0 = period0_actions(pol, S)
    cost = simulate(S, pol, Uc, strict=True)[0]
    assert cost.shape == (hi - lo,), name
    np.savez(path + ".tmp.npz", cost=exact(cost), acts0=np.array(acts0, dtype=np.int8),
             counts0=np.array(truck_counts(acts0, S.vtype), dtype=np.int64))
    os.replace(path + ".tmp.npz", path)
    return path, time.time() - t0, False


def assemble_look(spec, seed, P, work):
    name = case_name(*spec)
    parts = []
    for lo in range(0, P, CHUNK):
        hi = min(P, lo + CHUNK)
        f = look_file(work, name, seed, P, lo, hi)
        if not os.path.exists(f):
            raise FileNotFoundError(f)
        z = np.load(f)
        parts.append((np.asarray(z["cost"], float), z["acts0"], z["counts0"]))
    cost = np.concatenate([p[0] for p in parts])
    assert len(cost) == P, name
    assert all(np.array_equal(p[1], parts[0][1]) for p in parts), name   # period-0 decision is the same in all chunks
    return cost, parts[0][1].astype(int).tolist(), parts[0][2].astype(int).tolist()


# ---------------------------------------------------------------- statistics
def rel_saving(a, b, idx):
    """1 - mean(a) / mean(b) on the paths, and its bootstrap draws (the same index rows for every case)."""
    point = float(1 - a.mean() / b.mean())
    draws = 1 - a[idx].mean(axis=1) / b[idx].mean(axis=1)
    return point, draws


def group(recs, key):
    """Average over cases of a relative saving: point value, bootstrap draws of the average, and their SE."""
    pts = [r[key][0] for r in recs]
    draws = np.mean([r[key][1] for r in recs], axis=0)
    return float(np.mean(pts)), draws, float(np.std(draws, ddof=1))


def fmt_bool(x):
    return "yes" if x else "no"


# ---------------------------------------------------------------- text
def case_line(r):
    f = "%s: safe %d, exposed %d, refuge %d; M=%d%s, %d paths" % (
        r["name"], *r["mix"], r["M"], " (reference mix)" if r["ref"] else "", r["P"])
    p0 = "; period-0 trucks (safe, exposed, refuge): fixed %s, safe %s, risky %s" % (
        tuple(r["counts"]["fixed"]), tuple(r["counts"]["safe"]), tuple(r["counts"]["risky"]))
    cc = "; priced cost of the choice: fixed %.4f, safe %.4f, risky %.4f" % (
        r["choice"]["fixed"], r["choice"]["safe"], r["choice"]["risky"])
    tie = "; tie: %s" % fmt_bool(r["tie"])
    means = "; means: fixed %.3f, safe %.3f, risky %.3f" % (r["mean"]["fixed"], r["mean"]["safe"], r["mean"]["risky"])
    if "look" in r:
        means += ", look %.3f" % r["mean"]["look"]
    sav = "; safe vs fixed %.4f (%.4f), safe vs risky %.4f (%.4f)" % (
        r["fs"][0], r["fs_se"], r["sr"][0], r["sr_se"])
    if "look" in r:
        sav += ", look vs safe %.4f (%.4f)" % (r["ls"][0], r["ls_se"])
    return f + p0 + cc + tie + means + sav


def description(lines, recs, title, keyf, keys):
    lines.append(title)
    lines.append("   %-18s %6s %6s" % ("", "cases", "ties"))
    for k in keys:
        sub = [r for r in recs if keyf(r) == k]
        lines.append("   %-18s %6d %6d" % (str(k), len(sub), sum(r["tie"] for r in sub)))
    lines.append("")


def tests_text(new, look_new, P, partial):
    if not new:
        return ["Tests: not computable (no new-mix case present)"]
    lines = []
    tie = [r for r in new if r["tie"]]
    K = len(new)
    if partial:
        lines.append("Partial run: the cases present are used; the verdicts below are not the test of MODEL.md.")
    lines.append("Test 1, ties are common: %d of %d new-mix cases have a tie (at least a quarter is %.1f): %s"
                 % (len(tie), K, 0.25 * K, "holds" if len(tie) >= 0.25 * K else "does not hold"))
    if not tie:
        lines.append("Test 2, safety is the right side: not computable (no case has a tie)")
    else:
        m, draws, se = group(tie, "sr")
        t_a = m > 2 * se
        worse = [r for r in tie if r["sr"][0] < -2 * r["sr_se"]]
        t_b = len(worse) <= 0.1 * len(tie)
        lines.append("Test 2, safety is the right side (%d tie cases): mean relative saving of safe against risky %.4f "
                     "(SE %.4f, 2 SE = %.4f): %s" % (len(tie), m, se, 2 * se, "exceeds 2 SE" if t_a else "not above 2 SE"))
        lines.append("   cases where safe is worse by more than 2 SE: %d of %d (at most a tenth is %.1f): %s"
                     % (len(worse), len(tie), 0.1 * len(tie), "within" if t_b else "above"))
        for r in tie:
            lines.append("      %s: safe vs risky %.4f (%.4f)" % (r["name"], r["sr"][0], r["sr_se"]))
        lines.append("Test 2 verdict: %s" % ("holds" if (t_a and t_b) else "does not hold"))
    m3, _, se3 = group(new, "fs")
    lines.append("Test 3, the tie-break toward safety is worth adding (%d cases): mean relative saving against fixed "
                 "prices %.4f (SE %.4f): %s" % (K, m3, se3, "holds" if m3 > 2 * se3 else "does not hold"))
    if look_new:
        m4, _, se4 = group(look_new, "ls")
        lines.append("Test 4, looking ahead adds something (%d data cases): mean relative saving of look-ahead against "
                     "the safe tie-break %.4f (SE %.4f): %s" % (len(look_new), m4, se4,
                                                             "holds" if m4 > 2 * se4 else "does not hold"))
    else:
        lines.append("Test 4, looking ahead adds something: not computable (no data case present)")
    return lines


def write_outputs(out, text, rows, tune_rows, arrays):
    with open(os.path.join(out, "tie_cases.txt"), "w") as f:
        f.write(__doc__ + "\n\n" + "\n".join(text) + "\n")
    with open(os.path.join(out, "tie_cases.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(out, "tie_cases_tuning.csv"), "w", newline="") as f:
        cols = ["case", "variant", "safe", "exposed", "refuge", "M", "h", "c_X", "c_T", "c_D", "c_F",
                "tuning_mean", "tune_seed", "tune_paths"]
        w = csv.writer(f)
        w.writerow(cols)
        for t in tune_rows:
            w.writerow([t[c] for c in cols])
    np.savez_compressed(os.path.join(out, "large_parts", "tie_cases.npz"), **arrays)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=PROCS)
    ap.add_argument("--paths", type=int, default=DEFAULT_PATHS, help="new paths per case (default 2000)")
    ap.add_argument("--tune", type=int, default=DEFAULT_TUNE, help="rule D tuning paths (default 500)")
    ap.add_argument("--seed-offset", type=int, default=DEFAULT_OFFSET,
                    help="path seed = SEED + 8 + offset (default 0; trials use -4)")
    ap.add_argument("--cases", default="", help="comma list of case names (default all 112)")
    ap.add_argument("--out", default=RESULTS, help="output folder (default ../results)")
    ap.add_argument("--work", default=None, help="scratch folder for job files (required, outside the repository)")
    a = ap.parse_args()
    if a.work is None:
        sys.exit("--work is required (scratch folder for job files, outside the repository)")
    trial = (a.paths, a.tune, a.seed_offset, a.cases) != (DEFAULT_PATHS, DEFAULT_TUNE, DEFAULT_OFFSET, "")
    out = os.path.abspath(a.out)
    if trial and os.path.realpath(out) == os.path.realpath(RESULTS):
        sys.exit("a trial (non-default --paths, --tune, --seed-offset or --cases) may not write into results/")
    specs = all_specs()
    names = {case_name(*s): s for s in specs}
    wanted = [s.strip() for s in a.cases.split(",")] if a.cases else list(names)
    unknown = set(wanted) - set(names)
    if unknown:
        sys.exit("unknown cases: %s" % ", ".join(sorted(unknown)))
    sel = [s for s in specs if case_name(*s) in wanted]
    look_sel = [s for s in sel if is_look(s[0])]
    P = a.paths
    seed = PATH_SEED + a.seed_offset
    os.makedirs(os.path.join(out, "large_parts"), exist_ok=True)
    os.makedirs(a.work, exist_ok=True)
    t0 = time.time()
    print("cases %d (look-ahead %d), paths %d, seed %d, tune paths %d, procs %d"
          % (len(sel), len(look_sel), P, seed, a.tune, a.procs), flush=True)

    tuned = {}
    with Pool(a.procs) as pool:
        for rec, skipped in pool.imap_unordered(tune_job, [(s, a.tune, a.work) for s in look_sel], chunksize=1):
            tuned[rec["case"]] = rec
            print("tuning %s: h=%d c_X=%g c_T=%g c_D=%g c_F=%g, tuning mean %.3f, %s, elapsed %.0f s"
                  % (rec["case"], rec["h"], rec["c_X"], rec["c_T"], rec["c_D"], rec["c_F"], rec["tuning_mean"],
                     "skipped" if skipped else "%.0f s" % rec["seconds"], time.time() - t0), flush=True)
        for path, secs, skipped in pool.imap_unordered(cheap_job, [(s, seed, P, a.work) for s in sel], chunksize=1):
            print("cheap %s %s, elapsed %.0f s" % (os.path.basename(path), "skipped" if skipped else "%.0f s" % secs,
                                                  time.time() - t0), flush=True)

    if a.tune == DEFAULT_TUNE:
        with open(os.path.join(RESULTS, "data_cases.csv"), newline="") as f:
            ref = {row["case"]: row for row in csv.DictReader(f)}
        compared = []
        for s in look_sel:
            name = case_name(*s)
            if is_ref(s[1]) and s[2] == REF_M:
                r, c = tuned[name], ref["n%d_%s" % (N, s[0])]
                got = (r["h"], r["c_X"], r["c_T"], r["c_D"], r["c_F"])
                want = (int(c["h"]), float(c["c_X"]), float(c["c_T"]), float(c["c_D"]), float(c["c_F"]))
                assert got == want, (name, got, want)
                compared.append(name)
        if compared:
            print("check: tuned rule D of %s equals results/data_cases.csv" % ", ".join(compared), flush=True)

    jobs = []
    for s in look_sel:
        rec = tuned[case_name(*s)]
        x = (rec["c_X"], rec["c_T"], rec["c_D"], rec["c_F"])
        for lo in range(0, P, CHUNK):
            jobs.append((s, rec["h"], x, lo, min(P, lo + CHUNK), P, seed, a.work))
    with Pool(a.procs) as pool:
        for path, secs, skipped in pool.imap_unordered(look_job, jobs, chunksize=1):
            print("look %s %s, elapsed %.0f s" % (os.path.basename(path), "skipped" if skipped else "%.0f s" % secs,
                                                  time.time() - t0), flush=True)

    # assembly: every number is read back from the work folder
    idx = R.bootstrap_idx(P)
    recs, arrays = [], {}
    for s in sel:
        name = case_name(*s)
        z = np.load(cheap_file(a.work, name, seed, P))
        fixed, safe, risky = (np.asarray(z["cost_" + k], float) for k in ("fixed", "safe", "risky"))
        assert np.array_equal(exact(fixed), z["cost_fixed"]) and fixed.shape == (P,), name
        r = dict(name=name, variant=s[0], mix=s[1], M=s[2], ref=is_ref(s[1]), P=P,
                 counts={k: [int(v) for v in z["counts_" + k]] for k in ("fixed", "safe", "risky")},
                 choice={k: float(z["choice_" + k]) for k in ("fixed", "safe", "risky")},
                 mean={"fixed": float(fixed.mean()), "safe": float(safe.mean()), "risky": float(risky.mean())})
        acts = {k: [int(v) for v in z["acts_" + k]] for k in ("fixed", "safe", "risky")}
        store = {"fixed": exact(fixed), "safe": exact(safe), "risky": exact(risky)}
        for k in ("fixed", "safe", "risky"):
            store["acts_" + k] = np.array(acts[k], dtype=np.int8)
            store["counts_" + k] = np.array(r["counts"][k], dtype=np.int64)
            store["choice_" + k] = np.array(r["choice"][k], dtype=float)
        # tie flag of MODEL.md: different exposed truck counts and priced costs within 0.01
        ex_s, ex_r = r["counts"]["safe"][1], r["counts"]["risky"][1]
        r["tie"] = bool(ex_s != ex_r and abs(r["choice"]["safe"] - r["choice"]["risky"]) < TIE_TOL)
        store["tie"] = np.array(r["tie"])
        r["fs"] = rel_saving(safe, fixed, idx)
        r["fs_se"] = float(np.std(r["fs"][1], ddof=1))
        r["sr"] = rel_saving(safe, risky, idx)
        r["sr_se"] = float(np.std(r["sr"][1], ddof=1))
        if is_look(s[0]):
            look, lacts, lcounts = assemble_look(s, seed, P, a.work)
            r["look"] = look
            r["mean"]["look"] = float(look.mean())
            r["ls"] = rel_saving(look, safe, idx)
            r["ls_se"] = float(np.std(r["ls"][1], ddof=1))
            r["counts"]["look"] = lcounts
            store["look"] = exact(look)
            store["acts_look"] = np.array(lacts, dtype=np.int8)
            store["counts_look"] = np.array(lcounts, dtype=np.int64)
        for k, v in store.items():
            arrays["%s__%s" % (name, k)] = v
        recs.append(r)

    new = [r for r in recs if not r["ref"]]
    ref_recs = [r for r in recs if r["ref"]]
    look_new = [r for r in new if "look" in r]
    partial = trial or len(new) != len(VARIANTS) * len(NEW_MIXES) * len(MS)

    text = [case_line(r) for r in recs]
    text += [""]
    text += ["Description, new mixes (tie flag of MODEL.md):"]
    description(text, new, "By M:", lambda r: r["M"], MS)
    description(text, new, "By mix (safe, exposed, refuge):", lambda r: r["mix"], NEW_MIXES)
    description(text, new, "By variant:", lambda r: r["variant"], VARIANTS)
    text += ["Tie cases (new mixes): " + (", ".join(r["name"] for r in new if r["tie"]) or "none")]
    text += [""]
    text += ["Tests (new mixes only):"]
    text += tests_text(new, look_new, P, partial)
    text += [""]
    text += ["Reference mix (4,3,3), separately, not in any test:"]
    for r in sorted(ref_recs, key=lambda r: (r["variant"], r["M"])):
        text.append("   %s: tie %s; safe vs fixed %.4f (%.4f), safe vs risky %.4f (%.4f)%s"
                    % (r["name"], fmt_bool(r["tie"]), r["fs"][0], r["fs_se"], r["sr"][0], r["sr_se"],
                       (", look vs safe %.4f (%.4f)" % (r["ls"][0], r["ls_se"])) if "look" in r else ""))
    text += ["Reference mix ties: %d of %d" % (sum(r["tie"] for r in ref_recs), len(ref_recs))]

    fields = ["case", "variant", "safe", "exposed", "refuge", "M", "reference", "paths", "tie",
              "choice_fixed", "choice_safe", "choice_risky", "mean_fixed", "mean_safe", "mean_risky", "mean_look"]
    fields += ["p0_%s_%s" % (k, tp) for k in ("fixed", "safe", "risky", "look") for tp in ("safe", "exposed", "refuge")]
    fields += ["safe_vs_fixed", "se_safe_vs_fixed", "safe_vs_risky", "se_safe_vs_risky", "look_vs_safe", "se_look_vs_safe"]
    fields += ["h", "c_X", "c_T", "c_D", "c_F", "tuning_mean"]
    rows = []
    for r in recs:
        t = tuned.get(r["name"], {})
        row = dict(case=r["name"], variant=r["variant"], safe=r["mix"][0], exposed=r["mix"][1], refuge=r["mix"][2],
                   M=r["M"], reference=int(r["ref"]), paths=P, tie=int(r["tie"]),
                   choice_fixed=r["choice"]["fixed"], choice_safe=r["choice"]["safe"],
                   choice_risky=r["choice"]["risky"], mean_fixed=r["mean"]["fixed"], mean_safe=r["mean"]["safe"],
                   mean_risky=r["mean"]["risky"], mean_look=r["mean"].get("look", ""),
                   safe_vs_fixed=r["fs"][0], se_safe_vs_fixed=r["fs_se"], safe_vs_risky=r["sr"][0],
                   se_safe_vs_risky=r["sr_se"], look_vs_safe=r.get("ls", ("",))[0],
                   se_look_vs_safe=r.get("ls_se", ""))
        for k in ("fixed", "safe", "risky", "look"):
            for j, tp in enumerate(("safe", "exposed", "refuge")):
                row["p0_%s_%s" % (k, tp)] = r["counts"][k][j] if k in r["counts"] else ""
        for c in ("h", "c_X", "c_T", "c_D", "c_F", "tuning_mean"):
            row[c] = t.get(c, "")
        rows.append({k: row[k] for k in fields})
    tune_rows = [tuned[case_name(*s)] for s in look_sel]
    write_outputs(out, text, rows, tune_rows, arrays)
    print("\n".join(text), flush=True)
    print("total %.0f s; outputs in %s" % (time.time() - t0, out), flush=True)


if __name__ == "__main__":
    sys.exit(main())
