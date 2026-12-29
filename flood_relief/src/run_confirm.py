"""Confirmation of the tie-break and look-ahead results with exact fixed prices
(MODEL.md, "Confirmation with exact prices (written before running it)").

Why: the fixed prices of the earlier runs were only found to a relative gap of 1e-3, and ties in period 0 were broken by
a hand-made rule. Here the fixed prices of every case are computed to a relative gap of 1e-5 (exact_prices.py), and
ties are also broken by the mixed solution of the price problem (exact_prices.MixedPolicy), which is the known remedy.
Every policy of a case uses the exact prices of that case; the prices are computed once and cached in the work folder.

Parts. Paths are new: seed SEED + 9 + offset, drawn once per case and sliced, the same paths in all cases with the same
number of villages within a part. Part A has 1,000 paths, Parts B and C 2,000 (--paths overrides all).
  A  The 96 new-mix cases of run_tie_cases.py (four variants, six mixes, M in 2, 3, 4, 5; the reference mix is
     not run). Policies: plain (fixed prices), safe (tie-break 0.02), risky (tie-break -0.02), mixed. Period-0
     truck counts per type and the priced costs of the period-0 choices are stored, with the tie flag of
     run_tie_cases.py.
  B  The ten cases of run_fleet.py (n = 10 and 20; data, data_slow, data_fast, data_calm, base). Policies: plain, safe,
     mixed, rule D (parameters of fleet.rule_d_of), and for n = 10 the look-ahead (FleetPolicy, not blind).
  C  n = 10, the four data series of run_fleet_size.py, M in 2, 5, 7. Policies: safe, mixed, look-ahead with the rule D
     parameters tuned in results/fleet_size_tuning.csv.
The look-ahead runs in chunks of 50 paths. The mixed policy draws its uniform numbers from default_rng([SEED, 77]) for
the full number of paths and indexes them by absolute path, so the results do not depend on how the paths are split.

Tests. Relative savings 1 - mean(a) / mean(b) per case; averages over cases are averages of the case values, with
bootstrap standard errors (2,000 draws of path indices, the same indices for all cases with the same number of paths).
"Clearly" means beyond two standard errors, except in Test 4, which uses 2.5 standard errors (four tests, two-sided 5%).
  1. Prices beat rule D with 10 villages and with 20: safe against rule D over the four data cases of each size
     is clearly positive, and no case is clearly negative.
  2. Safety is the right side, with exact prices: tests 2 and 3 of run_tie_cases.py on Part A. Ties are counted again,
     in all and by M. Every number of test 2 is also given without M = 3. Safe against plain is reported as well.
  3. Simple rule against known remedy: safe against mixed over all 96 cases of Part A, and over its tie cases. A clearly
     positive value means the simple rule is better; a clearly negative value means the mixed tie-break is better;
     otherwise no difference is shown.
  4. Look-ahead adds something at a given fleet size: look-ahead against safe over the four data cases, separately for
     M = 2, 3, 5 and 7 (M = 3 from Part B, the others from Part C).
Cases that did not reach the price gap are listed. If a part is missing, the tests that need it print "not computable".

Outputs in --out (default ../results): confirm.txt (this docstring, per-case lines, description, tests),
confirm.csv (one row per case and policy: mean, standard error, price gap, convergence, ties, period-0 trucks),
large_parts/confirm.npz (per-path costs as integers where integral, period-0 truck counts per path, the exact fixed
prices of each case).
Intermediate files stay in --work, outside the repository: one price file per case, one file per (case, policy) job and
one file per look-ahead chunk. File names contain the seed and the number of paths, so a rerun skips finished jobs.

Usage (from the src directory):
  python run_confirm.py --work <scratch folder>                             # full run, writes ../results/
  python run_confirm.py --work <scratch> --paths 20 --seed-offset -5 --cases n10_data,n20_base --out <scratch>/trial
A run with --paths, --seed-offset, --cases, --parts or --prices-only other than the defaults is a trial and may
not write into results/. Trials use --seed-offset -5 (seed SEED + 4). --prices-only computes and checks the exact
prices only.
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

import exact_prices as EP                                # noqa: E402
import fleet as FL                                       # noqa: E402
import large as LG                                       # noqa: E402
import run_fleet as RF                                   # noqa: E402  (sets the thread limits too)
import run_fleet_size as R                               # noqa: E402
import run_tie_break as TB                               # noqa: E402
import run_tie_cases as RT                               # noqa: E402
from large import TYPES                                  # noqa: E402
from run_large import RESULTS, SEED                      # noqa: E402
from run_urgent_rule import UrgentPolicy                 # noqa: E402

SEED_BASE = SEED + 9
MIX_SEED = [SEED, 77]
P_A, P_BC = 1000, 2000
C_MS = (2, 5, 7)
EPS_SAFE, EPS_RISK = RT.EPS_SAFE, RT.EPS_RISK
TIE_TOL = RT.TIE_TOL
CHECK = 20                               # paths of the identity checks
CHUNK = RF.CHUNK
BOOTS = R.BOOTS
FOUR = R.FOUR
TEST4_SE = 2.5
PROCS = 4
PARTS_ALL = ("A", "B", "C")

_CASE, _UNI, _MIXU = {}, {}, {}


# ---------------------------------------------------------------- cases
def all_specs():
    """Spec = (part, x, y, z): A: (variant, mix, M); B: (n, variant, None); C: (series, M, None)."""
    a = [("A", v, mix, M) for v, mix, M in RT.all_specs() if not RT.is_ref(mix)]
    b = [("B", n, v, None) for n, v in RF.CASES]
    c = [("C", s, M, None) for s in FOUR for M in C_MS]
    return a + b + c


def spec_name(spec):
    part, x, y, z = spec
    if part == "A":
        return RT.case_name(x, y, z)
    if part == "B":
        return RF.case_name(x, y)
    return R.case_of(x, y)


def spec_setting(spec):
    part, x, y, z = spec
    if part == "A":
        return RT.mix_setting((x, y, z))
    if part == "B":
        return RF.setting_of(x, y)
    return R.setting_of(x, y)


def spec_policies(spec):
    part, x = spec[0], spec[1]
    if part == "A":
        return ["plain", "safe", "risky", "mixed"]
    if part == "B":
        return ["plain", "safe", "mixed", "rule_d"] + (["look"] if x == RT.N else [])
    return ["safe", "mixed", "look"]


def tuned_of(name):
    """Rule D parameters tuned for a fleet-size case (results/fleet_size_tuning.csv, read only)."""
    with open(os.path.join(RESULTS, "fleet_size_tuning.csv"), newline="") as f:
        for row in csv.DictReader(f):
            if row["case"] == name:
                return int(row["h"]), (float(row["c_X"]), float(row["c_T"]), float(row["c_D"]), float(row["c_F"]))
    raise KeyError(name)


def rule_d_params(spec):
    if spec[0] == "C":
        return tuned_of(spec_name(spec))
    return FL.rule_d_of(spec_name(spec))


def n_villages(spec):
    return spec[1] if spec[0] == "B" else RT.N


def case_variant(spec):
    return spec[1] if spec[0] == "A" else (spec[2] if spec[0] == "B" else spec[1])


# ---------------------------------------------------------------- files and random numbers
def price_file(work, name):
    return os.path.join(work, "prices_%s.npz" % name)


def cheap_file(work, name, pol, seed, P):
    return os.path.join(work, "%s__%s_seed%d_paths%d.npz" % (name, pol, seed, P))


def look_file(work, name, seed, P, lo, hi):
    return os.path.join(work, "%s__look_seed%d_paths%d_%06d_%06d.npz" % (name, seed, P, lo, hi))


def uniform_of(seed, P, T, n):
    """Uniforms of the true system for all P paths (drawn once per process and key)."""
    key = (seed, P, T, n)
    if key not in _UNI:
        _UNI.clear()
        _UNI[key] = LG.uniforms(np.random.default_rng(seed), P, T, n)
    return _UNI[key]


def mixed_uniform(P, T, n):
    key = (P, T, n)
    if key not in _MIXU:
        _MIXU.clear()
        _MIXU[key] = np.random.default_rng(MIX_SEED).uniform(size=(P, T, n))
    return _MIXU[key]


def sl(U, lo, hi):
    return tuple(a[lo:hi] for a in U)


def price_meta(work, name):
    with np.load(price_file(work, name)) as z:
        return json.loads(str(z["meta"]))


# ---------------------------------------------------------------- worker caches
def case_objects(spec, work):
    """Setting, planner (with the exact prices of the case from the work folder) and policies of the current case."""
    name = spec_name(spec)
    if _CASE.get("name") != name:
        _CASE.clear()
        S = spec_setting(spec)
        pl = FL.planner_for(S)
        EP.load_prices(pl, price_file(work, name))
        _CASE.update(name=name, spec=spec, S=S, pl=pl, pols={})
    return _CASE


def policy_of(c, pol):
    if pol not in c["pols"]:
        pl, spec = c["pl"], c["spec"]
        if pol == "plain":
            p = LG.CasePolicy(pl, "fixed_price")
        elif pol == "safe":
            p = TB.TieBreakPolicy(pl, EPS_SAFE)
        elif pol == "risky":
            p = TB.TieBreakPolicy(pl, EPS_RISK)
        elif pol == "mixed":
            p = EP.MixedPolicy(pl)
        elif pol == "rule_d":
            h, x = rule_d_params(spec)
            p = UrgentPolicy(pl, {}, h, x)
        else:
            h, x = rule_d_params(spec)
            p = FL.FleetPolicy(pl, h, x, blind=False)
        c["pols"][pol] = p
    return c["pols"][pol]


# ---------------------------------------------------------------- jobs
def price_job(job):
    """Exact prices of one case and the checks of the mixture. Cached in the work folder."""
    spec, work = job
    name = spec_name(spec)
    path = price_file(work, name)
    if os.path.exists(path):
        return spec, 0.0, True
    t0 = time.time()
    pl = EP.exact_planner(spec_setting(spec), tol=EP.EXACT_TOL)
    chk = EP.check_mixture(pl, name, verbose=False)
    EP.save_prices(path, pl, chk)
    return spec, time.time() - t0, False


def cheap_job(job):
    """One (case, policy) over all paths; plain is also checked against eps = 0 of TieBreakPolicy, the mixed policy
    against two halves of its first paths."""
    spec, pol_name, P, seed, work = job
    name = spec_name(spec)
    path = cheap_file(work, name, pol_name, seed, P)
    if os.path.exists(path):
        return path, 0.0, True
    t0 = time.time()
    c = case_objects(spec, work)
    S, pl = c["S"], c["pl"]
    T, n = S.common.T, S.n
    pol = policy_of(c, pol_name)
    U = uniform_of(seed, P, T, n)
    k = min(CHECK, P)
    save = {}
    if pol_name == "mixed":
        pol.U, pol.offset, pol.p0 = mixed_uniform(P, T, n), 0, {}
        cost = LG.simulate(S, pol, U, strict=True)[0]
        counts = np.array([pol.p0[i] for i in range(P)], dtype=np.int64)
        h = k // 2
        pol.p0, pol.offset = {}, 0
        first = LG.simulate(S, pol, sl(U, 0, h), strict=True)[0]
        pol.offset = h
        second = LG.simulate(S, pol, sl(U, h, k), strict=True)[0]
        assert np.array_equal(np.concatenate([first, second]), cost[:k]), \
            "mixed policy depends on the path split: " + name
        pol.offset = 0
    else:
        eps = {"plain": 0.0, "safe": EPS_SAFE, "risky": EPS_RISK}.get(pol_name)
        if eps is not None:
            acts, choice = RT.period0_choice(S, pl, eps)
            save["choice"] = np.array(choice, dtype=float)
        else:
            acts = RT.period0_actions(pol, S)
        assert RT.period0_actions(pol, S) == acts, (name, pol_name)
        cost = LG.simulate(S, pol, U, strict=True)[0]
        counts = np.tile(np.array(RT.truck_counts(acts, S.vtype), dtype=np.int64), (P, 1))
        if pol_name == "plain":
            tb0 = TB.TieBreakPolicy(pl, 0.0)
            assert np.array_equal(LG.simulate(S, tb0, sl(U, 0, k), strict=True)[0], cost[:k]), \
                "eps = 0 differs from fixed_price: " + name
    assert cost.shape == (P,), name
    np.savez(path + ".tmp.npz", cost=RT.exact(cost), counts=counts, **save)
    os.replace(path + ".tmp.npz", path)
    return path, time.time() - t0, False


def look_job(job):
    """One chunk of the look-ahead of an n = 10 or a fleet-size case."""
    spec, lo, hi, P, seed, work = job
    name = spec_name(spec)
    path = look_file(work, name, seed, P, lo, hi)
    if os.path.exists(path):
        return path, 0.0, True
    t0 = time.time()
    c = case_objects(spec, work)
    S = c["S"]
    pol = policy_of(c, "look")
    T, n = S.common.T, S.n
    Uc = sl(uniform_of(seed, P, T, n), lo, hi)
    acts0 = RT.period0_actions(pol, S)
    cost = LG.simulate(S, pol, Uc, strict=True)[0]
    counts = np.tile(np.array(RT.truck_counts(acts0, S.vtype), dtype=np.int64), (hi - lo, 1))
    np.savez(path + ".tmp.npz", cost=RT.exact(cost), counts=counts)
    os.replace(path + ".tmp.npz", path)
    return path, time.time() - t0, False


def run_job(job):
    if job[0] == "look":
        return look_job(job[1:])
    return cheap_job(job[1:])


# ---------------------------------------------------------------- statistics
_IDX = {}


def idx_of(P):
    if P not in _IDX:
        _IDX[P] = R.bootstrap_idx(P)
    return _IDX[P]


def rel_saving(a, b, idx):
    """1 - mean(a) / mean(b): point value, bootstrap draws, bootstrap standard error."""
    point = float(1 - a.mean() / b.mean())
    draws = 1 - a[idx].mean(axis=1) / b[idx].mean(axis=1)
    return point, draws, float(np.std(draws, ddof=1))


def group(recs, key):
    """Average over cases of a relative saving: point value, bootstrap draws of the average, their standard error."""
    pts = [r["rel"][key][0] for r in recs]
    draws = np.mean([r["rel"][key][1] for r in recs], axis=0)
    return float(np.mean(pts)), draws, float(np.std(draws, ddof=1))


def truck_mean(arr):
    return [float(v) for v in arr.mean(axis=0)]


# ---------------------------------------------------------------- assembly
def assemble(spec, seed, P, work):
    name = spec_name(spec)
    S = spec_setting(spec)
    meta = price_meta(work, name)
    with np.load(price_file(work, name)) as z:
        xprice = np.array(z["x"], dtype=float)
    costs, counts, choice = {}, {}, {}
    for pol in spec_policies(spec):
        if pol == "look":
            cs, ks = [], []
            for lo in range(0, P, CHUNK):
                hi = min(P, lo + CHUNK)
                with np.load(look_file(work, name, seed, P, lo, hi)) as z:
                    cs.append(z["cost"])
                    ks.append(z["counts"])
            costs[pol], counts[pol] = np.concatenate(cs), np.concatenate(ks)
        else:
            with np.load(cheap_file(work, name, pol, seed, P)) as z:
                costs[pol], counts[pol] = z["cost"], z["counts"]
                if "choice" in z.files:
                    choice[pol] = float(z["choice"])
        assert len(costs[pol]) == P, (name, pol)
    f = {k: np.asarray(v, dtype=float) for k, v in costs.items()}
    idx = idx_of(P)
    rel = {}

    def add(label, a, b):
        if a in f and b in f:
            rel[label] = rel_saving(f[a], f[b], idx)

    part = spec[0]
    if part == "A":
        add("safe_vs_plain", "safe", "plain")
        add("safe_vs_risky", "safe", "risky")
        add("safe_vs_mixed", "safe", "mixed")
        add("mixed_vs_plain", "mixed", "plain")
    if part == "B":
        add("safe_vs_plain", "safe", "plain")
        add("safe_vs_rule_d", "safe", "rule_d")
        add("mixed_vs_plain", "mixed", "plain")
    add("look_vs_safe", "look", "safe")
    tie = False
    if part == "A":
        ex_s, ex_r = int(counts["safe"][0, 1]), int(counts["risky"][0, 1])
        tie = bool(ex_s != ex_r and abs(choice["safe"] - choice["risky"]) < TIE_TOL)
    vt = list(S.vtype)
    return dict(name=name, spec=spec, part=part, variant=case_variant(spec), n=S.n, M=S.common.M, P=P,
                mix=tuple(sum(1 for t in vt if t == tp) for tp in TYPES), pols=spec_policies(spec),
                mean={k: float(v.mean()) for k, v in f.items()}, se={k: float(v.std(ddof=1) / np.sqrt(P))
                                                                    for k, v in f.items()},
                counts_mean={k: truck_mean(v) for k, v in counts.items()}, choice=choice, tie=tie,
                rel=rel, costs=costs, counts=counts, x=xprice, gap=float(meta["gap"]),
                converged=bool(meta["converged"]), iters=int(meta["iters"]), check=meta["check"])


def case_line(r):
    tail = []
    if r["part"] == "A":
        parts = []
        for p in ("plain", "safe", "risky", "mixed"):
            if p == "mixed":
                parts.append("mixed mean %s" % str(tuple(round(v, 2) for v in r["counts_mean"][p])))
            else:
                parts.append("%s %s" % (p, str(tuple(int(v) for v in r["counts"][p][0]))))
        tail.append("period-0 trucks (safe, exposed, refuge): " + ", ".join(parts))
        tail.append("tie %s" % ("yes" if r["tie"] else "no"))
    means = ", ".join("%s %.3f" % (p, r["mean"][p]) for p in r["pols"])
    rels = ", ".join("%s %.4f (%.4f)" % (k, v[0], v[2]) for k, v in r["rel"].items())
    head = "%s: n=%d, variant/series %s, M=%d, villages (safe, exposed, refuge) %s, %d paths" % (
        r["name"], r["n"], r["variant"], r["M"], r["mix"], r["P"])
    prices = "prices gap %.1e, converged %s, %d iterations" % (r["gap"], "yes" if r["converged"] else "NO", r["iters"])
    return "%s; %s; means: %s; relative savings: %s; %s" % (head, prices, means, rels, "; ".join(tail))


def description(lines, recs):
    A = [r for r in recs if r["part"] == "A"]
    if not A:
        lines.append("Description: not computable (no Part A case present)")
        return
    lines.append("Ties (Part A), by M:  " + ", ".join("M=%d: %d of %d" % (
        M, sum(r["tie"] for r in A if r["M"] == M), sum(r["M"] == M for r in A)) for M in RT.MS if
        any(r["M"] == M for r in A)))
    mixes = sorted(set(r["mix"] for r in A))
    lines.append("Ties (Part A), by mix (safe, exposed, refuge): " + ", ".join("%s: %d of %d" % (
        "-".join(str(v) for v in mx), sum(r["tie"] for r in A if r["mix"] == mx),
        sum(r["mix"] == mx for r in A)) for mx in mixes))
    lines.append("Ties (Part A), by variant: " + ", ".join("%s: %d of %d" % (
        v, sum(r["tie"] for r in A if r["variant"] == v), sum(r["variant"] == v for r in A))
        for v in FOUR if any(r["variant"] == v for r in A)))
    lines.append("Ties in all: %s" % (", ".join(r["name"] for r in A if r["tie"]) or "none"))
    lines.append("Safe against plain (Part A), mean of the case values by M: " + ", ".join(
        "M=%d %.4f" % (M, np.mean([r["rel"]["safe_vs_plain"][0] for r in A if r["M"] == M]))
        for M in RT.MS if any(r["M"] == M for r in A)))
    lines.append("Safe against plain (Part A) without M = 3: %.4f over %d cases" % (
        np.mean([r["rel"]["safe_vs_plain"][0] for r in A if r["M"] != 3]),
        sum(r["M"] != 3 for r in A)) if any(r["M"] != 3 for r in A) else
        "Safe against plain (Part A) without M = 3: not computable")


def cases_word(k):
    return "case" if k == 1 else "cases"


def safety_block(ties, label):
    """Test 2 numbers (safe against risky over the tie cases) for a set of tie cases."""
    if not ties:
        return ["   %s: not computable (no tie case)" % label]
    m, _, se = group(ties, "safe_vs_risky")
    worse = [r["name"] for r in ties if r["rel"]["safe_vs_risky"][0] < -2 * r["rel"]["safe_vs_risky"][2]]
    t_a = m > 2 * se
    t_b = len(worse) <= 0.1 * len(ties)
    return ["   %s (%d tie cases): safe against risky %.4f (SE %.4f, 2 SE %.4f): %s"
            % (label, len(ties), m, se, 2 * se, "exceeds 2 SE" if t_a else "not above 2 SE"),
            "      cases where safe is worse by more than 2 SE: %d of %d (at most a tenth is %.1f): %s (%s)"
            % (len(worse), len(ties), 0.1 * len(ties), "within" if t_b else "above", ", ".join(worse) or "none"),
            "      verdict: %s" % ("holds" if (t_a and t_b) else "does not hold")]


def tests_text(recs, partial):
    lines = []
    if partial:
        lines.append("Partial run: the cases present are used; the verdicts are not the confirmation of MODEL.md.")
    # Test 1
    for n in (10, 20):
        cs = [r for r in recs if r["part"] == "B" and r["n"] == n and r["variant"] in FOUR]
        if not cs:
            lines.append("Test 1, n = %d: not computable (no data case present)" % n)
            continue
        m, _, se = group(cs, "safe_vs_rule_d")
        neg = [r["name"] for r in cs if r["rel"]["safe_vs_rule_d"][0] < -2 * r["rel"]["safe_vs_rule_d"][2]]
        holds = m > 2 * se and not neg
        lines.append("Test 1, n = %d (%d data %s): mean relative saving of safe against rule D %.4f (SE %.4f, "
                     "2 SE %.4f): %s; cases clearly negative: %s; verdict: %s"
                     % (n, len(cs), cases_word(len(cs)), m, se, 2 * se,
                        "clearly positive" if m > 2 * se else "not clearly positive",
                        ", ".join(neg) or "none", "holds" if holds else "does not hold"))
    # Test 2
    A = [r for r in recs if r["part"] == "A"]
    if not A:
        lines.append("Test 2: not computable (no Part A case present)")
    else:
        ties = [r for r in A if r["tie"]]
        lines.append("Test 2, safety is the right side (Part A, %d new-mix cases): ties %d of %d; ties in all: %s"
                     % (len(A), len(ties), len(A), ", ".join(r["name"] for r in ties) or "none"))
        lines += safety_block(ties, "all M")
        lines += safety_block([r for r in ties if r["M"] != 3], "without M = 3")
        for label, sub in (("all M", A), ("without M = 3", [r for r in A if r["M"] != 3])):
            if not sub:
                lines.append("   tie-break worth adding (%s): not computable" % label)
                continue
            m, _, se = group(sub, "safe_vs_plain")
            lines.append("   tie-break worth adding (%s, %d %s): safe against plain %.4f (SE %.4f, 2 SE %.4f): "
                         "%s; verdict: %s" % (label, len(sub), cases_word(len(sub)), m, se, 2 * se,
                                              "exceeds 2 SE" if m > 2 * se else "not above 2 SE",
                                              "holds" if m > 2 * se else "does not hold"))
    # Test 3
    if not A:
        lines.append("Test 3: not computable (no Part A case present)")
    else:
        m, _, se = group(A, "safe_vs_mixed")
        ties = [r for r in A if r["tie"]]
        lines.append("Test 3, simple rule against known remedy (all %d cases): safe against mixed %.4f (SE %.4f, "
                     "2 SE %.4f): %s" % (len(A), m, se, 2 * se, verdict3(m, se)))
        if ties:
            mt, _, set_ = group(ties, "safe_vs_mixed")
            lines.append("   over the %d tie cases: safe against mixed %.4f (SE %.4f, 2 SE %.4f): %s"
                         % (len(ties), mt, set_, 2 * set_, verdict3(mt, set_)))
        else:
            lines.append("   over the tie cases: not computable (no tie case)")
    # Test 4
    lines.append("Test 4, look-ahead against safe, four data cases per M (threshold %.1f SE):" % TEST4_SE)
    for M in R.MS:
        mem = [r for r in recs if "look_vs_safe" in r["rel"] and r["variant"] in FOUR and r["M"] == M]
        if not mem:
            lines.append("   M = %d: not computable (no data case present)" % M)
            continue
        m, _, se = group(mem, "look_vs_safe")
        if m > TEST4_SE * se:
            v = "holds (looking ahead adds something)"
        elif m < -TEST4_SE * se:
            v = "clearly negative (looking ahead is worse)"
        else:
            v = "does not hold"
        lines.append("   M = %d (%d %s: %s): look-ahead against safe %.4f (SE %.4f, %.1f SE %.4f): %s"
                     % (M, len(mem), cases_word(len(mem)), ", ".join(r["name"] for r in mem), m, se,
                        TEST4_SE, TEST4_SE * se, v))
    return lines


def verdict3(m, se):
    if m > 2 * se:
        return "clearly positive: the simple rule is better"
    if m < -2 * se:
        return "clearly negative: the known remedy is better"
    return "no difference shown"


def not_converged(recs):
    bad = [r["name"] for r in recs if not r["converged"]]
    off = [r["name"] for r in recs if not r["check"]["ok"]]
    return ["Prices not converged to the gap (%d of %d cases): %s" % (len(bad), len(recs), ", ".join(bad) or "none"),
            "Mixture checks failed (%d of %d cases): %s" % (len(off), len(recs), ", ".join(off) or "none")]


def write_outputs(out, text, rows, arrays):
    os.makedirs(os.path.join(out, "large_parts"), exist_ok=True)
    with open(os.path.join(out, "confirm.txt"), "w") as f:
        f.write(__doc__ + "\n\n" + "\n".join(text) + "\n")
    fields = ["case", "part", "n", "variant", "M", "villages_safe", "villages_exposed", "villages_refuge", "policy",
              "paths", "mean", "se", "prices_gap", "prices_converged", "prices_iters", "tie", "p0_safe", "p0_exposed",
              "p0_refuge", "priced_cost_period0"]
    with open(os.path.join(out, "confirm.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    np.savez_compressed(os.path.join(out, "large_parts", "confirm.npz"), **arrays)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--procs", type=int, default=PROCS)
    ap.add_argument("--parts", default="A,B,C", help="comma list of parts (default A,B,C)")
    ap.add_argument("--paths", type=int, default=None, help="paths of every part (default 1,000 for A, 2,000 for B, C)")
    ap.add_argument("--seed-offset", type=int, default=0, help="path seed = SEED + 9 + offset (default 0; trials -5)")
    ap.add_argument("--cases", default="", help="comma list of case names (default all)")
    ap.add_argument("--prices-only", action="store_true", help="compute and check the exact prices only")
    ap.add_argument("--out", default=RESULTS, help="output folder (default ../results)")
    ap.add_argument("--work", default=None, help="scratch folder for prices and job files (required)")
    a = ap.parse_args()
    if a.work is None:
        sys.exit("--work is required (scratch folder, outside the repository)")
    parts = set(p.strip() for p in a.parts.split(","))
    if not parts <= set(PARTS_ALL):
        sys.exit("unknown parts: %s" % a.parts)
    trial = (a.paths is not None or a.seed_offset != 0 or bool(a.cases) or parts != set(PARTS_ALL) or a.prices_only)
    if trial and a.seed_offset == 0 and not a.prices_only:
        sys.exit("a trial needs another --seed-offset (for example -5): the test paths belong to the full run")
    out = os.path.abspath(a.out)
    if trial and os.path.realpath(out) == os.path.realpath(RESULTS):
        sys.exit("a trial (non-default --paths, --seed-offset, --cases, --parts or --prices-only) "
                 "may not write into results/")
    specs = all_specs()
    names = {spec_name(s): s for s in specs}
    wanted = [s.strip() for s in a.cases.split(",")] if a.cases else list(names)
    unknown = set(wanted) - set(names)
    if unknown:
        sys.exit("unknown cases: %s" % ", ".join(sorted(unknown)))
    sel = [s for s in specs if spec_name(s) in wanted and s[0] in parts]
    seed = SEED_BASE + a.seed_offset

    def paths_of(spec):
        if a.paths is not None:
            return a.paths
        return P_A if spec[0] == "A" else P_BC

    os.makedirs(a.work, exist_ok=True)
    os.makedirs(out, exist_ok=True)
    print("cases %d, parts %s, seed %d (SEED + 9 + %d), paths A %s, B and C %s, procs %d"
          % (len(sel), ",".join(sorted(parts)), seed, a.seed_offset, a.paths or P_A, a.paths or P_BC, a.procs),
          flush=True)
    t0 = time.time()
    with Pool(a.procs) as pool:
        for spec, secs, skipped in pool.imap_unordered(price_job, [(s, a.work) for s in sel], chunksize=1):
            meta = price_meta(a.work, spec_name(spec))
            chk = meta["check"]
            print("prices %s %s, gap %.1e, converged %s, iters %d, evals %d; mixture: multipliers %d, viol %.1e, "
                  "near0 %.1e, reach err %.1e, value %.6f, LP %.6f, best %.6f, ok %s; elapsed %.0f s"
                  % (spec_name(spec), "skipped" if skipped else "%.0f s" % secs, meta["gap"],
                     "yes" if meta["converged"] else "NO", meta["iters"], meta["evals"], chk["multipliers"],
                     chk["viol"], chk["near0"], chk["tot_err"], chk["value"], chk["theta"], chk["best"], chk["ok"],
                     time.time() - t0), flush=True)
    if a.prices_only:
        print("total %.0f s (prices only)" % (time.time() - t0), flush=True)
        return

    jobs = []
    for spec in sel:
        P = paths_of(spec)
        name = spec_name(spec)
        for pol in spec_policies(spec):
            if pol == "look":
                for lo in range(0, P, CHUNK):
                    jobs.append(("look", spec, lo, min(P, lo + CHUNK), P, seed, a.work))
            else:
                jobs.append(("cheap", spec, pol, P, seed, a.work))
    # look-ahead chunks first (the heaviest), then cheap jobs, larger ones first
    jobs.sort(key=lambda j: (0, 0) if j[0] == "look" else (1, -j[3] * n_villages(j[1])))
    timing = {}
    with Pool(a.procs) as pool:
        for job, (path, secs, skipped) in zip(jobs, pool.imap(run_job, jobs, chunksize=1)):
            kind = "look" if job[0] == "look" else "cheap " + job[2]
            units = (job[3] - job[2]) if job[0] == "look" else job[3]
            if not skipped:
                t = timing.setdefault(kind, [0.0, 0, 0])
                t[0] += secs
                t[1] += 1
                t[2] += units
            print("%s %s %s, elapsed %.0f s" % ("skipped" if skipped else "done %.0f s" % secs,
                                                os.path.basename(path), kind, time.time() - t0), flush=True)

    recs = []
    for spec in sel:
        recs.append(assemble(spec, seed, paths_of(spec), a.work))
    text, rows, arrays = [], [], {}
    for r in recs:
        text.append(case_line(r))
    text += [""]
    text += ["Description:"]
    description(text, recs)
    text += [""]
    text += ["Tests (relative savings in brackets are standard errors; bootstrap over paths):"]
    partial = len(sel) != len(specs) or a.paths is not None or a.seed_offset != 0
    text += tests_text(recs, partial)
    text += [""]
    text += not_converged(recs)
    text += ["Timing (seconds per 100 paths, this run, setup included): " + ("; ".join(
        "%s %.1f over %d jobs" % (k, 100.0 * v[0] / v[2], v[1]) for k, v in sorted(timing.items()) if v[2])
        or "no job ran in this run (all results were found in the work folder)")]
    text += ["total %.0f s" % (time.time() - t0)]
    for r in recs:
        P = r["P"]
        for pol in r["pols"]:
            p0 = r["counts_mean"][pol] if pol in r["counts_mean"] else [None, None, None]
            rows.append(dict(case=r["name"], part=r["part"], n=r["n"], variant=r["variant"], M=r["M"],
                             villages_safe=r["mix"][0], villages_exposed=r["mix"][1], villages_refuge=r["mix"][2],
                             policy=pol, paths=P, mean=r["mean"][pol], se=r["se"][pol], prices_gap=r["gap"],
                             prices_converged=int(r["converged"]), prices_iters=r["iters"],
                             tie=int(r["tie"]) if r["part"] == "A" else "",
                             p0_safe=p0[0], p0_exposed=p0[1], p0_refuge=p0[2],
                             priced_cost_period0=r["choice"].get(pol, "")))
            arrays["%s__%s" % (r["name"], pol)] = RT.exact(r["costs"][pol])
            arrays["%s__counts_%s" % (r["name"], pol)] = np.asarray(r["counts"][pol], dtype=np.int64)
            if pol in r["choice"]:
                arrays["%s__priced_cost_period0_%s" % (r["name"], pol)] = np.array(r["choice"][pol])
        with np.load(price_file(a.work, r["name"])) as z:
            arrays["%s__price_x" % r["name"]] = np.array(z["x"], dtype=float)
        arrays["%s__price_gap" % r["name"]] = np.array(r["gap"])
    if trial:
        print("trial outputs (not results/) in %s" % out, flush=True)
    write_outputs(out, text, rows, arrays)
    print("\n".join(text), flush=True)
    print("total %.0f s; outputs in %s" % (time.time() - t0, out), flush=True)


if __name__ == "__main__":
    sys.exit(main())
