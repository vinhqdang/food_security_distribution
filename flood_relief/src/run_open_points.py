"""Experiment on the two open points of MODEL.md ("Two open points: the usual form of mixing, and vehicle loss with ties
settled (written before running it)").

Why: (a) the mixed tie-break of run_confirm.py draws each village's action on its own, while Brown and Smith (2020)
use proportional assignment of complete plans; (b) pricing vehicle loss was compared only with policies that leave
ties to chance, so the saving of loss prices may be partly the effect of the safe tie-break itself.

Cases and paths. The 118 cases of run_confirm.py (96 of Part A, 22 of Parts B and C). Paths are new: seed SEED + 10 +
offset, the same uniforms as run_confirm (LG.uniforms of default_rng(seed), sliced by path). Part A has 1,000 paths,
Parts B and C 2,000 (--paths overrides all). The mixed policy draws its uniforms as in run_confirm (MIX_SEED, indexed by
absolute path). The proportional assignment draws from default_rng([SEED, 78, absolute path]), so the results do not
depend on how the paths are split.

Exact prices. Fixed prices of every case: the exact prices of run_confirm (one file per case, prices_<case>.npz) when
--prices <folder> is given and the file is there, otherwise computed into --work (exact_prices.exact_planner). The
relaxed prices (zc = False, lf = False) of Parts B and C are computed in --work (open_points.exact_noloss), to the same
tolerance.

Policies. All cases: safe (TieBreakPolicy, eps 0.02), mixed (exact_prices.MixedPolicy, tracked), proportional
(open_points.ProportionalPolicy). Parts B and C also: plain (fixed prices), noloss (eps 0) and noloss_safe (eps 0.02),
both open_points.NoLossPolicy with the relaxed prices. Every policy uses the true capacities.

Tracking (mixed and proportional). Per period: the share of villages at nodes without mixture mass (mixed only), and the
share of villages whose final action equals the action named for them (drawn action for mixed, plan action for
proportional; villages without a named action count as not equal). Tie flag of Part A in period 0, as in run_confirm:
the exposed-truck counts of safe and risky differ and their priced period-0 costs agree within 0.01.

Tests (average relative savings over the cases named; 1 - mean(a) / mean(b) per case, bootstrap standard errors over
paths, the same draws for all cases of one size).
  5. Safe against proportional, Bonferroni over three tests: clearly means beyond 2.4 standard errors, either way.
     (a) all 96 cases of Part A; (b) their tie cases; (c) the four data cases with n = 20.
  6. Pricing vehicle loss still saves once ties are settled: safe against no-loss safe, over the four data cases for
     n = 10 with M = 2, 3, 5 and 7 and for n = 20. Five tests, clearly means beyond 2.6 standard errors, either way.
     Where it is not clearly positive, no saving from pricing loss is claimed for that fleet size.
Description: noloss and noloss_safe against plain and against safe, per case and as averages over all 22 cases,
over the 17 cases with n = 10 and over the five with n = 20; ties of Part A; the tracking diagnostics per case.
Cases whose price search did not reach the tolerance are listed, for the fixed prices and for the relaxed ones.
Lower bound: the best value of the exact price search (Markov bound with the cut-off and lost-drone charges). Share:
(cost - bound) / cost of the best policy of a case.

Outputs in --out (default ../results): open_points.txt (this docstring, per-case lines, description, tests),
open_points.csv
(one row per case and policy, with the bound and the share), large_parts/open_points.npz (per-path costs as
<case>__<policy>, tracking counts as <case>__track_<policy>, the fixed and relaxed prices of each case).
Intermediate files stay in --work: one price file per case when computed, one relaxed-price file per case of Parts B
and C, one file per (case, policy). File names contain the seed and the number of paths, so a rerun skips finished jobs.

Checks (--check; no output files): (1) open_points.price_table with zc = lf = True and the exact prices equals
FleetTables.ffix; NoLossPolicy with that table reproduces TieBreakPolicy for eps 0 and 0.02 on 20 paths (costs equal).
(2) With the relaxed Markov prices of the 1e-3 search, NoLossPolicy with eps 0 makes the same decision as Planner.fixed
with zc = lf = False in every period of 20 paths. (3) Proportional assignment: over 20,000 absolute paths the number of
villages per plan of each type differs from m lam_k by less than 1 on every path, and its mean is m lam_k (z-scores).
(4) Proportional policy: the costs of paths 0 to 19 equal those of paths 0 to 9 and 10 to 19 with offset 10. (5) Mixed
tracked and exact_prices.MixedPolicy have the same costs. Checks use the path seed SEED + 4.

Usage (from the src directory):
  python run_open_points.py --work <scratch folder> --prices <folder of prices_<case>.npz> --check
  python run_open_points.py --work <scratch> --prices <folder> --paths 100 --seed-offset -6 \
      --cases n10_data,n10_data_M5,n20_data,n10_data_mix2-4-4_M3 --out <scratch>/trial     # trial
  python run_open_points.py --work <scratch> --prices <folder>                       # full run, writes ../results/
A run with --paths, --seed-offset, --cases or --parts other than the defaults is a trial: it needs a nonzero
--seed-offset (-6 gives seed SEED + 4) and may not write into results/.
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
import open_points as OP                                 # noqa: E402
import run_confirm as RC                                 # noqa: E402  (cases, uniforms, bootstrap, statistics)
import run_fleet as RF                                   # noqa: E402  (sets the thread limits too)
import run_fleet_size as R                               # noqa: E402
import run_tie_break as TB                               # noqa: E402
import run_tie_cases as RT                               # noqa: E402
from large import TYPES                                  # noqa: E402
from run_large import RESULTS, SEED                      # noqa: E402

SEED_BASE = SEED + 10
P_A, P_BC = 1000, 2000
CHECK = 20
CHECK_SEED = SEED + 4
EPS_SAFE, EPS_RISK = RT.EPS_SAFE, RT.EPS_RISK
TIE_TOL = RT.TIE_TOL
FOUR = R.FOUR
TEST5_SE, TEST6_SE = 2.4, 2.6
PROCS = 4
PARTS_ALL = ("A", "B", "C")
POLICIES_BC = ("plain", "noloss", "noloss_safe")
POLICIES_ALL = ("safe", "mixed", "proportional")
BOUND_KEY = "best"

_CASE = {}


# ---------------------------------------------------------------- cases and policies
def spec_policies(spec):
    return list(POLICIES_ALL) if spec[0] == "A" else list(POLICIES_ALL) + list(POLICIES_BC)


def price_path(work, prices_dir, name):
    """Price file of a case: the file in prices_dir when it exists, otherwise the one in the work folder."""
    if prices_dir:
        p = os.path.join(prices_dir, "prices_%s.npz" % name)
        if os.path.exists(p):
            return p
    return os.path.join(work, "prices_%s.npz" % name)


def noloss_file(work, name):
    return os.path.join(work, "noloss_%s.npz" % name)


def cheap_file(work, name, pol, seed, P):
    return os.path.join(work, "%s__%s_seed%d_paths%d.npz" % (name, pol, seed, P))


def case_objects(spec, work, prices_dir):
    """Setting, planner with the exact prices, the relaxed table (Parts B and C) and policies of the current case."""
    name = RC.spec_name(spec)
    if _CASE.get("name") != name:
        _CASE.clear()
        S = RC.spec_setting(spec)
        pl = FL.planner_for(S)
        EP.load_prices(pl, price_path(work, prices_dir, name))
        table = None
        if spec[0] != "A":
            x, _ = OP.load_noloss(noloss_file(work, name))
            table = OP.price_table(pl, False, False, x)
        _CASE.update(name=name, spec=spec, S=S, pl=pl, table=table, pols={})
    return _CASE


def policy_of(c, pol):
    if pol not in c["pols"]:
        pl = c["pl"]
        if pol == "safe":
            p = TB.TieBreakPolicy(pl, EPS_SAFE)
        elif pol == "mixed":
            p = OP.MixedTracked(pl)
        elif pol == "proportional":
            p = OP.ProportionalPolicy(pl)
        elif pol == "plain":
            p = LG.CasePolicy(pl, "fixed_price")
        elif pol == "noloss":
            p = OP.NoLossPolicy(pl, 0.0, c["table"])
        else:
            p = OP.NoLossPolicy(pl, EPS_SAFE, c["table"])
        c["pols"][pol] = p
    return c["pols"][pol]


# ---------------------------------------------------------------- jobs
def price_job(job):
    """Exact fixed prices of one case (skipped when a file exists in --prices or in the work folder)."""
    spec, work, prices_dir = job
    name = RC.spec_name(spec)
    if os.path.exists(price_path(work, prices_dir, name)):
        return spec, 0.0, True
    t0 = time.time()
    pl = EP.exact_planner(RC.spec_setting(spec), tol=EP.EXACT_TOL)
    chk = EP.check_mixture(pl, name, verbose=False)
    EP.save_prices(os.path.join(work, "prices_%s.npz" % name), pl, chk)
    return spec, time.time() - t0, False


def noloss_job(job):
    """Relaxed prices (zc = False, lf = False) of one case of Parts B and C."""
    spec, work = job
    name = RC.spec_name(spec)
    path = noloss_file(work, name)
    if os.path.exists(path):
        return spec, 0.0, True
    t0 = time.time()
    x, meta = OP.exact_noloss(RC.spec_setting(spec))
    OP.save_noloss(path, x, meta)
    return spec, time.time() - t0, False


def cheap_job(job):
    """One (case, policy) over all paths. Mixed and proportional also check the split of the paths; plain is checked
    against eps = 0 of TieBreakPolicy; safe in Part A also stores the period-0 tie data."""
    spec, pol_name, P, seed, work, prices_dir = job
    name = RC.spec_name(spec)
    path = cheap_file(work, name, pol_name, seed, P)
    if os.path.exists(path):
        return path, 0.0, True
    t0 = time.time()
    c = case_objects(spec, work, prices_dir)
    S, pl = c["S"], c["pl"]
    T, n = S.common.T, S.n
    pol = policy_of(c, pol_name)
    U = RC.uniform_of(seed, P, T, n)
    k = min(CHECK, P)
    h = k // 2
    save = {}
    if pol_name == "mixed":
        pol.U, pol.offset, pol.p0 = RC.mixed_uniform(P, T, n), 0, {}
        pol.track[:] = 0
        cost = LG.simulate(S, pol, U, strict=True)[0]
        save["track"] = pol.track.copy()
        pol.p0, pol.offset = {}, 0
        first = LG.simulate(S, pol, RC.sl(U, 0, h), strict=True)[0]
        pol.offset = h
        second = LG.simulate(S, pol, RC.sl(U, h, k), strict=True)[0]
        assert np.array_equal(np.concatenate([first, second]), cost[:k]), "mixed depends on the split: " + name
        pol.offset = 0
    elif pol_name == "proportional":
        pol.track[:] = 0
        pol.offset = 0
        cost = LG.simulate(S, pol, U, strict=True)[0]
        save["track"] = pol.track.copy()
        first = LG.simulate(S, pol, RC.sl(U, 0, h), strict=True)[0]
        pol.offset = h
        second = LG.simulate(S, pol, RC.sl(U, h, k), strict=True)[0]
        assert np.array_equal(np.concatenate([first, second]), cost[:k]), "proportional depends on split: " + name
        pol.offset = 0
    else:
        if pol_name == "safe" and spec[0] == "A":
            acts_s, choice_s = RT.period0_choice(S, pl, EPS_SAFE)
            acts_r, choice_r = RT.period0_choice(S, pl, EPS_RISK)
            assert RT.period0_actions(pol, S) == acts_s, name
            cs, cr = RT.truck_counts(acts_s, S.vtype), RT.truck_counts(acts_r, S.vtype)
            tie = bool(cs[1] != cr[1] and abs(choice_s - choice_r) < TIE_TOL)
            save.update(tie_counts_safe=np.array(cs, dtype=np.int64), tie_counts_risky=np.array(cr, dtype=np.int64),
                        tie_choice_safe=np.array(choice_s), tie_choice_risky=np.array(choice_r), tie=np.array(int(tie)))
        cost = LG.simulate(S, pol, U, strict=True)[0]
        if pol_name == "plain":
            tb0 = TB.TieBreakPolicy(pl, 0.0)
            assert np.array_equal(LG.simulate(S, tb0, RC.sl(U, 0, k), strict=True)[0], cost[:k]), name
    assert cost.shape == (P,), name
    np.savez(path + ".tmp.npz", cost=RT.exact(cost), **save)
    os.replace(path + ".tmp.npz", path)
    return path, time.time() - t0, False


def run_job(job):
    if job[0] == "noloss":
        return noloss_job(job[1:])
    if job[0] == "price":
        return price_job(job[1:])
    return cheap_job(job[1:])


# ---------------------------------------------------------------- statistics and assembly
def price_meta_of(work, prices_dir, name):
    with np.load(price_path(work, prices_dir, name)) as z:
        return json.loads(str(z["meta"]))


def noloss_meta_of(work, name):
    return OP.load_noloss(noloss_file(work, name))[1]


def assemble(spec, seed, P, work, prices_dir):
    name = RC.spec_name(spec)
    S = RC.spec_setting(spec)
    meta = price_meta_of(work, prices_dir, name)
    costs, track, tie = {}, {}, None
    for pol in spec_policies(spec):
        with np.load(cheap_file(work, name, pol, seed, P)) as z:
            costs[pol] = z["cost"]
            if "track" in z.files:
                track[pol] = z["track"]
            if pol == "safe" and "tie" in z.files:
                tie = bool(int(z["tie"]))
        assert len(costs[pol]) == P, (name, pol)
    f = {k: np.asarray(v, dtype=float) for k, v in costs.items()}
    idx = RC.idx_of(P)
    rel = {}

    def add(label, a, b):
        rel[label] = RC.rel_saving(f[a], f[b], idx)

    add("safe_vs_mixed", "safe", "mixed")
    add("safe_vs_prop", "safe", "proportional")
    add("prop_vs_mixed", "proportional", "mixed")
    if spec[0] != "A":
        add("noloss_vs_plain", "noloss", "plain")
        add("noloss_vs_safe", "noloss", "safe")
        add("noloss_safe_vs_plain", "noloss_safe", "plain")
        add("noloss_safe_vs_safe", "noloss_safe", "safe")
        add("safe_vs_noloss_safe", "safe", "noloss_safe")
    vt = list(S.vtype)
    nl_meta = noloss_meta_of(work, name) if spec[0] != "A" else {}
    return dict(name=name, spec=spec, part=spec[0], variant=RC.case_variant(spec), n=S.n, M=S.common.M, P=P,
                mix=tuple(sum(1 for t in vt if t == tp) for tp in TYPES), pols=spec_policies(spec),
                mean={k: float(v.mean()) for k, v in f.items()},
                se={k: float(v.std(ddof=1) / np.sqrt(P)) for k, v in f.items()}, rel=rel, costs=costs,
                track=track, tie=bool(tie) if spec[0] == "A" else None, bound=float(meta[BOUND_KEY]),
                gap=float(meta["gap"]), converged=bool(meta["converged"]), iters=int(meta["iters"]),
                check=meta["check"], nl_meta=nl_meta)


def tracking_shares(tr):
    """Per period: (villages, share equal to the named action, share without a named action)."""
    tot = tr[:, 0].astype(float)
    return tot, tr[:, 1] / tot, tr[:, 2] / tot


def fmt(v):
    return "[" + ", ".join("%.3f" % x for x in v) + "]"


def case_line(r):
    head = "%s: n=%d, variant/series %s, M=%d, villages (safe, exposed, refuge) %s, %d paths" % (
        r["name"], r["n"], r["variant"], r["M"], r["mix"], r["P"])
    prices = "prices gap %.1e, converged %s, %d iterations; lower bound (best of the exact price search) %.4f" % (
        r["gap"], "yes" if r["converged"] else "NO", r["iters"], r["bound"])
    means = ", ".join("%s %.3f" % (p, r["mean"][p]) for p in r["pols"])
    rels = ", ".join("%s %.4f (%.4f)" % (k, v[0], v[2]) for k, v in r["rel"].items())
    best = min(r["pols"], key=lambda p: r["mean"][p])
    share = (r["mean"][best] - r["bound"]) / r["mean"][best]
    tail = ["share (cost - bound) / cost of the best policy (%s): %.4f" % (best, share)]
    if r["part"] != "A":
        nl = r["nl_meta"]
        tail.append("relaxed prices gap %.1e, converged %s, %d iterations" % (
            nl["gap"], "yes" if nl["converged"] else "NO", nl["iters"]))
    if r["part"] == "A":
        tail.append("tie %s" % ("yes" if r["tie"] else "no"))
    for p in ("mixed", "proportional"):
        tr = r["track"][p]
        tot, agree, nomass = tracking_shares(tr)
        s = "%s: named action followed by period %s (mean %.3f)" % (p, fmt(agree), float(agree.mean()))
        if p == "mixed":
            s = "mixed: villages at nodes without mixture mass by period %s (mean %.3f); named action followed by " \
                "period %s (mean %.3f)" % (fmt(nomass), float(nomass.mean()), fmt(agree), float(agree.mean()))
        tail.append(s)
    return "%s; %s; means: %s; relative savings: %s; %s" % (head, prices, means, rels, "; ".join(tail))


def description(lines, recs):
    A = [r for r in recs if r["part"] == "A"]
    if A:
        lines.append("Ties (Part A), by M:  " + ", ".join("M=%d: %d of %d" % (
            M, sum(r["tie"] for r in A if r["M"] == M), sum(r["M"] == M for r in A)) for M in RT.MS if
            any(r["M"] == M for r in A)))
        lines.append("Ties in all: %s" % (", ".join(r["name"] for r in A if r["tie"]) or "none"))
    else:
        lines.append("Ties: not computable (no Part A case present)")
    bc = [r for r in recs if r["part"] != "A"]
    if not bc:
        lines.append("Description of the relaxed prices: not computable (no Part B or C case present)")
        return
    groups = [("all %d cases of Parts B and C" % len(bc), bc),
              ("n = 10 (%d %s)" % (sum(r["n"] == 10 for r in bc), RC.cases_word(sum(r["n"] == 10 for r in bc))),
               [r for r in bc if r["n"] == 10]),
              ("n = 20 (%d %s)" % (sum(r["n"] == 20 for r in bc), RC.cases_word(sum(r["n"] == 20 for r in bc))),
               [r for r in bc if r["n"] == 20])]
    for key, label in (("noloss_vs_plain", "noloss against plain"), ("noloss_vs_safe", "noloss against safe"),
                       ("noloss_safe_vs_plain", "noloss_safe against plain"),
                       ("noloss_safe_vs_safe", "noloss_safe against safe")):
        parts = []
        for gname, sub in groups:
            if not sub:
                parts.append("%s: not computable" % gname)
                continue
            m, _, se = RC.group(sub, key)
            parts.append("%s %.4f (SE %.4f)" % (gname, m, se))
        lines.append("Relative saving, %s: %s" % (label, "; ".join(parts)))
    for key, label in (("noloss_vs_plain", "noloss against plain"), ("noloss_safe_vs_safe", "noloss_safe vs safe")):
        vals = ["%s %.4f" % (r["name"], r["rel"][key][0]) for r in bc]
        lines.append("Per case, %s: %s" % (label, ", ".join(vals)))
    lines.append("Tracking, mean over periods (mixed: no-mass share, named share; proportional: named share), "
                 "all cases of Parts A to C:")
    for pol in ("mixed", "proportional"):
        nm = [tracking_shares(r["track"][pol])[2].mean() for r in recs if pol in r["track"]]
        ag = [tracking_shares(r["track"][pol])[1].mean() for r in recs if pol in r["track"]]
        if pol == "mixed":
            lines.append("   mixed: no-mass share mean %.4f (max over cases %.4f); named share mean %.4f (min %.4f)" % (
                np.mean(nm), np.max(nm), np.mean(ag), np.min(ag)))
        else:
            lines.append("   proportional: named share mean %.4f (min %.4f over cases)" % (np.mean(ag), np.min(ag)))


def verdict(m, se, k, pos, neg, none):
    if m > k * se:
        return pos
    if m < -k * se:
        return neg
    return none


def tests_text(recs, partial):
    lines = []
    if partial:
        lines.append("Partial run: the cases present are used; the verdicts are not the confirmation of MODEL.md.")
    A = [r for r in recs if r["part"] == "A"]
    # Test 5
    if not A:
        lines.append("Test 5: not computable (no Part A case present)")
    else:
        m, _, se = RC.group(A, "safe_vs_prop")
        lines.append("Test 5a, safe against proportional, all %d new-mix cases: %.4f (SE %.4f, %.1f SE %.4f): %s"
                     % (len(A), m, se, TEST5_SE, TEST5_SE * se,
                        verdict(m, se, TEST5_SE, "clearly positive: the simple rule is better",
                                "clearly negative: proportional assignment is better", "no difference shown")))
        ties = [r for r in A if r["tie"]]
        if ties:
            m, _, se = RC.group(ties, "safe_vs_prop")
            lines.append("Test 5b, safe against proportional, %d tie cases: %.4f (SE %.4f, %.1f SE %.4f): %s"
                         % (len(ties), m, se, TEST5_SE, TEST5_SE * se,
                            verdict(m, se, TEST5_SE, "clearly positive: the simple rule is better",
                                    "clearly negative: proportional assignment is better", "no difference shown")))
        else:
            lines.append("Test 5b, safe against proportional, tie cases: not computable (no tie case)")
    d20 = [r for r in recs if r["part"] == "B" and r["n"] == 20 and r["variant"] in FOUR]
    if d20:
        m, _, se = RC.group(d20, "safe_vs_prop")
        lines.append("Test 5c, safe against proportional, n = 20 data cases (%d %s): %.4f (SE %.4f, %.1f SE %.4f): %s"
                     % (len(d20), RC.cases_word(len(d20)), m, se, TEST5_SE, TEST5_SE * se,
                        verdict(m, se, TEST5_SE, "clearly positive: the simple rule is better",
                                "clearly negative: proportional assignment is better", "no difference shown")))
    else:
        lines.append("Test 5c, safe against proportional, n = 20 data cases: not computable (no such case present)")
    # Test 6
    for label, sub in [("n = 10, M = %d" % M, [r for r in recs if r["part"] in ("B", "C") and r["n"] == 10
                                               and r["variant"] in FOUR and r["M"] == M]) for M in (2, 3, 5, 7)] + \
            [("n = 20", d20)]:
        if not sub:
            lines.append("Test 6, %s: not computable (no data case present)" % label)
            continue
        m, _, se = RC.group(sub, "safe_vs_noloss_safe")
        lines.append("Test 6, %s (%d %s: %s): pricing loss against none, safe against noloss_safe: %.4f (SE %.4f, "
                     "%.1f SE %.4f): %s" % (label, len(sub), RC.cases_word(len(sub)),
                                            ", ".join(r["name"] for r in sub), m, se, TEST6_SE, TEST6_SE * se,
                                            verdict(m, se, TEST6_SE, "clearly positive: pricing loss saves",
                                                    "clearly negative: no price for loss is better",
                                                    "no saving from pricing loss is claimed")))
    return lines


def not_converged(recs):
    bad = [r["name"] for r in recs if not r["converged"]]
    bad_nl = [r["name"] for r in recs if r["part"] != "A" and not r["nl_meta"]["converged"]]
    bad_ck = [r["name"] for r in recs if not r["check"]["ok"]]
    return ["Fixed prices not converged to the gap (%d of %d cases): %s"
            % (len(bad), len(recs), ", ".join(bad) or "none"),
            "Relaxed prices not converged to the gap (%d of %d cases of Parts B and C): %s" % (
                len(bad_nl), sum(r["part"] != "A" for r in recs), ", ".join(bad_nl) or "none"),
            "Mixture checks failed (%d of %d cases): %s" % (len(bad_ck), len(recs), ", ".join(bad_ck) or "none")]


def write_outputs(out, text, rows, arrays):
    os.makedirs(os.path.join(out, "large_parts"), exist_ok=True)
    with open(os.path.join(out, "open_points.txt"), "w") as f:
        f.write(__doc__ + "\n\n" + "\n".join(text) + "\n")
    fields = ["case", "part", "n", "variant", "M", "villages_safe", "villages_exposed", "villages_refuge", "policy",
              "paths", "mean", "se", "bound", "share_over_bound", "prices_gap", "prices_converged", "prices_iters",
              "relaxed_gap", "relaxed_converged", "tie", "nomass_by_period", "named_by_period"]
    with open(os.path.join(out, "open_points.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    np.savez_compressed(os.path.join(out, "large_parts", "open_points.npz"), **arrays)


# ---------------------------------------------------------------- checks
def check_all(work, prices_dir):
    """The checks of the module docstring. Prints the numbers; raises AssertionError on failure."""
    S = RF.setting_of(10, "data")
    name = RF.case_name(10, "data")
    T, n = S.common.T, S.n
    pl = FL.planner_for(S)
    path = price_path(work, prices_dir, name)
    if os.path.exists(path):
        EP.load_prices(pl, path)
        src = "prices file"
    else:
        pl = EP.exact_planner(S)
        src = "computed"
    tb = FL.tables_of(pl)
    tab = OP.price_table(pl, True, True, pl._base[EP.KEY]["x"])
    diff = float(np.max(np.abs(tab - tb.ffix)))
    print("check 1a: price_table(zc, lf = True) with the exact prices of %s (%s): max |difference| to ffix %.1e, "
          "equal %s" % (name, src, diff, np.array_equal(tab, tb.ffix)), flush=True)
    assert np.array_equal(tab, tb.ffix)
    U = LG.uniforms(np.random.default_rng(CHECK_SEED), CHECK, T, n)
    for eps in (0.0, EPS_SAFE):
        a = LG.simulate(S, OP.NoLossPolicy(pl, eps, tab), U, strict=True)[0]
        b = LG.simulate(S, TB.TieBreakPolicy(pl, eps), U, strict=True)[0]
        assert np.array_equal(a, b), eps
        print("check 1b: NoLossPolicy(eps %.2f) with the exact table = TieBreakPolicy(eps %.2f): %d paths, costs "
              "equal, mean %.4f" % (eps, eps, CHECK, float(a.mean())), flush=True)

    pl2 = FL.planner_for(S)
    x1 = pl2.base_prices(*OP.NL_KEY)["x"]
    tab1 = OP.price_table(pl2, False, False, x1)

    class Compared(OP.NoLossPolicy):
        compared = 0

        def act(self, t, W, Z, D, lost):
            acts = super().act(t, W, Z, D, lost)
            ref = pl2.fixed(*OP.NL_KEY, t, list(self.nodes), list(Z), D, lost)
            assert [int(a) for a in ref] == [int(a) for a in acts], (t, W, Z, D, lost)
            self.compared += 1
            return acts

    pol = Compared(pl2, 0.0, tab1)
    LG.simulate(S, pol, U, strict=True)
    print("check 2: NoLossPolicy(eps 0) with the relaxed 1e-3 prices = Planner.fixed(zc = lf = False): %d decisions "
          "on %d paths, all equal" % (pol.compared, CHECK), flush=True)

    pr = OP.ProportionalPolicy(pl)
    K = len(pr.lam)
    NP = 20000
    cnt = np.zeros((NP, len(TYPES), K), dtype=np.int64)
    worst = 0
    for ap in range(NP):
        plan = OP.assign_plans(pr.lam, pl.vtype, ap)
        for ty, tp in enumerate(TYPES):
            vs = [i for i in range(n) if pl.vtype[i] == tp]
            if not vs:
                continue
            c = np.bincount(plan[vs], minlength=K)
            cnt[ap, ty] = c
            worst = max(worst, float(np.max(np.abs(c - len(vs) * pr.lam))))
    assert worst < 1.0, worst
    zmax = 0.0
    for ty, tp in enumerate(TYPES):
        m = sum(1 for t_ in pl.vtype if t_ == tp)
        if m == 0:
            continue
        z = (cnt[:, ty, :].mean(0) - m * pr.lam) / (0.5 / np.sqrt(NP))
        zmax = max(zmax, float(np.max(np.abs(z))))
    assert zmax < 5.0, zmax
    print("check 3: proportional assignment over %d absolute paths, %d plans: largest |count - m lam| on any path %.3f "
          "(must be < 1); largest |z| of the mean counts %.2f (z = 0 is m lam)" % (NP, K, worst, zmax), flush=True)

    pa = OP.ProportionalPolicy(pl)
    a = LG.simulate(S, pa, U, strict=True)[0]
    pa.offset = 0
    p1 = LG.simulate(S, pa, RC.sl(U, 0, 10), strict=True)[0]
    pa.offset = 10
    p2 = LG.simulate(S, pa, RC.sl(U, 10, 20), strict=True)[0]
    assert np.array_equal(np.concatenate([p1, p2]), a)
    print("check 4: proportional policy, costs of paths 0-19 = paths 0-9 and 10-19 with offset 10: equal, mean %.4f"
          % float(a.mean()), flush=True)

    mu = RC.mixed_uniform(CHECK, T, n)
    mt = OP.MixedTracked(pl)
    mt.U, mt.offset, mt.p0 = mu, 0, {}
    ref = EP.MixedPolicy(pl)
    ref.U, ref.offset, ref.p0 = mu, 0, {}
    cm = LG.simulate(S, mt, RC.sl(U, 0, CHECK), strict=True)[0]
    cr = LG.simulate(S, ref, RC.sl(U, 0, CHECK), strict=True)[0]
    assert np.array_equal(cm, cr)
    assert all(mt.track[t, 0] == CHECK * n for t in range(T))
    print("check 5: MixedTracked costs = exact_prices.MixedPolicy costs on %d paths (equal); tracked villages per "
          "period %d" % (CHECK, CHECK * n), flush=True)
    print("all checks passed", flush=True)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--procs", type=int, default=PROCS)
    ap.add_argument("--parts", default="A,B,C", help="comma list of parts (default A,B,C)")
    ap.add_argument("--paths", type=int, default=None, help="paths of every part (default 1,000 for A, 2,000 for B, C)")
    ap.add_argument("--seed-offset", type=int, default=0, help="path seed = SEED + 10 + offset (trials use -6)")
    ap.add_argument("--cases", default="", help="comma list of case names (default all)")
    ap.add_argument("--prices", default=None, help="folder with prices_<case>.npz written by run_confirm.py")
    ap.add_argument("--out", default=RESULTS, help="output folder (default ../results)")
    ap.add_argument("--work", default=None, help="scratch folder for prices and job files (required)")
    ap.add_argument("--check", action="store_true", help="run the checks of the module docstring and exit")
    a = ap.parse_args()
    if a.work is None:
        sys.exit("--work is required (scratch folder, outside the repository)")
    os.makedirs(a.work, exist_ok=True)
    prices_dir = os.path.abspath(a.prices) if a.prices else None
    if prices_dir and not os.path.isdir(prices_dir):
        sys.exit("--prices is not a folder: %s" % a.prices)
    if a.check:
        check_all(a.work, prices_dir)
        return
    parts = set(p.strip() for p in a.parts.split(","))
    if not parts <= set(PARTS_ALL):
        sys.exit("unknown parts: %s" % a.parts)
    if a.paths is not None and a.paths <= 0:
        sys.exit("--paths must be positive")
    trial = a.paths is not None or a.seed_offset != 0 or bool(a.cases) or parts != set(PARTS_ALL)
    if trial and a.seed_offset == 0:
        sys.exit("a trial needs a nonzero --seed-offset (for example -6): the test paths belong to the full run")
    out = os.path.abspath(a.out)
    if trial and os.path.realpath(out) == os.path.realpath(RESULTS):
        sys.exit("a trial (non-default --paths, --seed-offset, --cases or --parts) may not write into results/")
    specs = RC.all_specs()
    names = {RC.spec_name(s): s for s in specs}
    wanted = [s.strip() for s in a.cases.split(",")] if a.cases else list(names)
    unknown = set(wanted) - set(names)
    if unknown:
        sys.exit("unknown cases: %s" % ", ".join(sorted(unknown)))
    sel = [s for s in specs if RC.spec_name(s) in wanted and s[0] in parts]
    seed = SEED_BASE + a.seed_offset

    def paths_of(spec):
        if a.paths is not None:
            return a.paths
        return P_A if spec[0] == "A" else P_BC

    os.makedirs(out, exist_ok=True)
    print("cases %d, parts %s, seed %d (SEED + 10 + %d), paths A %s, B and C %s, procs %d, prices folder %s"
          % (len(sel), ",".join(sorted(parts)), seed, a.seed_offset, a.paths or P_A, a.paths or P_BC, a.procs,
             prices_dir or "none"), flush=True)
    t0 = time.time()
    with Pool(a.procs) as pool:
        for spec, secs, skipped in pool.imap_unordered(price_job, [(s, a.work, prices_dir) for s in sel], chunksize=1):
            name = RC.spec_name(spec)
            meta = price_meta_of(a.work, prices_dir, name)
            print("prices %s %s, gap %.1e, converged %s, iters %d; elapsed %.0f s"
                  % (name, "skipped" if skipped else "%.0f s" % secs, meta["gap"],
                     "yes" if meta["converged"] else "NO", meta["iters"], time.time() - t0), flush=True)
    bc = [s for s in sel if s[0] != "A"]
    with Pool(a.procs) as pool:
        for spec, secs, skipped in pool.imap_unordered(noloss_job, [(s, a.work) for s in bc], chunksize=1):
            name = RC.spec_name(spec)
            nl = noloss_meta_of(a.work, name)
            print("relaxed prices %s %s, gap %.1e, converged %s, iters %d; elapsed %.0f s"
                  % (name, "skipped" if skipped else "%.0f s" % secs, nl["gap"],
                     "yes" if nl["converged"] else "NO", nl["iters"], time.time() - t0), flush=True)

    jobs = []
    for spec in sel:
        P = paths_of(spec)
        for pol in spec_policies(spec):
            jobs.append(("cheap", spec, pol, P, seed, a.work, prices_dir))
    jobs.sort(key=lambda j: -j[3] * RC.n_villages(j[1]))
    timing = {}
    with Pool(a.procs) as pool:
        for job, (path, secs, skipped) in zip(jobs, pool.imap(run_job, jobs, chunksize=1)):
            kind = "cheap " + job[2]
            if not skipped:
                tt = timing.setdefault(kind, [0.0, 0, 0])
                tt[0] += secs
                tt[1] += 1
                tt[2] += job[3]
            print("%s %s %s, elapsed %.0f s" % ("skipped" if skipped else "done %.0f s" % secs,
                                                os.path.basename(path), kind, time.time() - t0), flush=True)

    recs = [assemble(spec, seed, paths_of(spec), a.work, prices_dir) for spec in sel]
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
            bound = r["bound"]
            mean = r["mean"][pol]
            tot, agree, nomass = tracking_shares(r["track"][pol]) if pol in r["track"] else (None, None, None)
            mix = r["mix"]
            rows.append(dict(case=r["name"], part=r["part"], n=r["n"], variant=r["variant"], M=r["M"],
                             villages_safe=mix[0], villages_exposed=mix[1], villages_refuge=mix[2], policy=pol,
                             paths=P, mean=mean, se=r["se"][pol], bound=bound,
                             share_over_bound=(mean - bound) / mean, prices_gap=r["gap"],
                             prices_converged=int(r["converged"]), prices_iters=r["iters"],
                             relaxed_gap=r["nl_meta"].get("gap", "") if r["part"] != "A" else "",
                             relaxed_converged=(int(r["nl_meta"]["converged"]) if r["part"] != "A" else ""),
                             tie=(int(r["tie"]) if r["part"] == "A" else ""),
                             nomass_by_period=(" ".join("%.4f" % v for v in nomass) if nomass is not None
                                               and pol == "mixed" else ""),
                             named_by_period=(" ".join("%.4f" % v for v in agree) if agree is not None else "")))
            arrays["%s__%s" % (r["name"], pol)] = RT.exact(r["costs"][pol])
            if pol in r["track"]:
                arrays["%s__track_%s" % (r["name"], pol)] = r["track"][pol]
        with np.load(price_path(a.work, prices_dir, r["name"])) as z:
            arrays["%s__price_x" % r["name"]] = np.array(z["x"], dtype=float)
        arrays["%s__price_gap" % r["name"]] = np.array(r["gap"])
        if r["part"] != "A":
            x, _ = OP.load_noloss(noloss_file(a.work, r["name"]))
            arrays["%s__relaxed_x" % r["name"]] = x
    if trial:
        print("trial outputs (not results/) in %s" % out, flush=True)
    write_outputs(out, text, rows, arrays)
    print("\n".join(text), flush=True)
    print("total %.0f s; outputs in %s" % (time.time() - t0, out), flush=True)


if __name__ == "__main__":
    sys.exit(main())
