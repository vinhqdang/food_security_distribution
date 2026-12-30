"""Second round of the revision (REVISION.md, section "Second round: plan written before the runs"): runs S1 to S4.

S1  simple rule and proportional assignment on the cases where villages differ (R3 and R4b). rule_d: revision.RuleD tuned
    as run_fleet_size.tune_rule_d (500 paths, seed SEED + 1, same grids, start, sweeps and tie rule); prop: the plans of
    the mixture of the exact 11 prices assigned to villages proportionally (class PropLabel, villages grouped by type
    label). Both on the paths of the case's stored run.
S2  weights on the hunger cost of exposed villages (R1 with n = 10, M = 2, 3, and R3). In the planning graph of exposed
    villages every option's expected hunger is multiplied by lam, for the prices and the choices; the simulator cost is
    not weighted. Policies w<lam> (lam = 1 is run through the same code path as a check of the stored p11), and p00 with
    the unweighted graphs, all with per-village-kind costs per path.
S3  closure chances that cross (10 villages: five exposed, five refuge with closure chances (q, 0.33)); p11, lex and
    fleet with delta 1e-6, 1e-2, 1e-1; the decisions of fleet are replayed in the states visited by lex.
S4  prices computed anew every day: revision.Reopt on paths 200 to 1199 of the six R7 cases, in chunks of 50 paths.

Engine: revision.py. Cases, paths and stored results: run_revision.py (its jobs_all, paths_of, planner_of, build_setting,
the stored npz files of the first round, read only). Paths: seed REV_SEED, the first P paths of the set of the case's
village count; S4 uses paths 200 to 1199 of the same set. A job writes one npz file in the work folder under a temporary
name and then renames it; a job whose file exists is skipped, so a run can be resumed.

Usage (from the src directory; the interpreter and the folders are given on the command line):
  python run_round2.py --work <folder> --list
  python run_round2.py --work <folder> --check --stored <folder of the first round>
  python run_round2.py --work <folder> --part S1 --first 1 --paths 10           # smoke test of one part
  python run_round2.py --work <folder> --stored <folder of the first round> --procs 4        # full run
  python run_round2.py --work <folder> --stored <folder of the first round> --report --out <folder>
  python run_round2.py --work <folder> --pack --out <folder>
A run with --paths other than the default is a trial and must use its own work folder. The output of the report and
the pack goes to --out (default: the results folder next to src). Log output goes to stdout; redirect it in the shell.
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
from collections import Counter                          # noqa: E402
from multiprocessing import Pool                         # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np                                       # noqa: E402

import exact_prices as EP                                # noqa: E402
import large as LG                                       # noqa: E402
import open_points as OP                                 # noqa: E402
import revision as R                                     # noqa: E402
import run_data_cases as RD                              # noqa: E402
import run_revision as RV                                # noqa: E402
import run_risk_rules as RR                              # noqa: E402
import run_urgent_rule as RU                             # noqa: E402
from large import TYPES, Planner                         # noqa: E402
from run_large import SEED                               # noqa: E402
from village import VillageGraph                         # noqa: E402

TUNE_SEED = SEED + 1                                     # tuning paths of the simple rule (as run_fleet_size)
TUNE_PATHS = 500
EPS = RV.EPS_SAFE                                        # 0.02, the charge of the safe prices
WEIGHTS = (1.25, 1.5, 2.0, 3.0)                          # hunger weights of exposed villages (w1 is the same code at 1)
S3_VARIANTS = RV.VARIANTS4
S3_QS = (0.05, 0.18, 0.31)
S3_MS = (2, 3)
S3_DELTAS = (1e-6, 1e-2, 1e-1)
S3_PATHS = 1000
S4_FIRST, S4_TOTAL, S4_CHUNK = 200, 1000, 50             # paths 200..1199 in chunks of 50
PARTS = ("S1", "S2", "S3", "S4")
TEST_SE = 2.5
REPORT_CSV = "round2.csv"
REPORT_TXT = "round2.txt"
PACK_DIR = "large_parts"
PACK_FILE = "round2.npz"


# ---------------------------------------------------------------- jobs
def jobs_round2():
    """All jobs of S1 to S4 in order. Each: dict(part, name, kw, base, P, chunk, s3)."""
    items = RV.jobs_all()
    out = []
    for run, job in items:                                    # S1: R3 and R4b
        if run in ("R3", "R4b"):
            out.append(dict(part="S1", name="S1__" + job["name"], kw=job["kw"], base=job["name"], P=job["P"],
                            chunk=None, s3=None))
    for run, job in items:                                    # S2: R1 with n = 10, M = 2, 3; and R3
        if (run == "R1" and job["kw"]["n"] == 10 and job["kw"].get("M") in (2, 3)) or run == "R3":
            out.append(dict(part="S2", name="S2__" + job["name"], kw=job["kw"], base=job["name"], P=job["P"],
                            chunk=None, s3=None))
    for v in S3_VARIANTS:                                     # S3: 4 variants x 3 q x 2 M = 24 cases
        for M in S3_MS:
            for q in S3_QS:
                out.append(dict(part="S3", name="S3__%s_q%g_M%d" % (v, q, M), kw=None, base=None, P=S3_PATHS,
                                chunk=None, s3=(v, q, M)))
    for run, job in items:                                    # S4: the six R7a cases, 20 chunks each
        if run == "R7a":
            for c in range(S4_TOTAL // S4_CHUNK):
                out.append(dict(part="S4", name="S4__%s__c%02d" % (job["name"], c), kw=job["kw"], base=job["name"],
                                P=S4_CHUNK, chunk=c, s3=None))
    return out


def select(items, parts, first):
    out = []
    for part in PARTS:
        if parts and part not in parts:
            continue
        sel = [it for it in items if it["part"] == part]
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


# ---------------------------------------------------------------- prices with the records
def price_rec(pl, zc, lf, tol=EP.EXACT_TOL):
    """revision.price with the cutting-plane records kept (copied from it): pl.exact_records is set to the records, as
    exact_prices.exact_planner does, so that the multipliers of the mixture can be computed. Returns (x, meta)."""
    import time as _t
    t0 = _t.perf_counter()
    warm = pl.base_prices("true", zc, lf)
    rc, hier, lays, Dfood, Kt = pl._problem("true", zc, lf, 0, [0] * pl.n, pl.p.F0, 0)
    recs = []

    def ev(x):
        B, g, _ = LG.evaluate(lays, rc, hier, x, Dfood, Kt, pl.p.M, zc, lf)
        recs.append((np.array(x, dtype=float), float(B), np.array(g, dtype=float)))
        return B, g

    res = LG.maximise(ev, warm["x"], cap=pl.cap, tol=tol, max_iter=EP.MAX_ITER, fallback=True)
    best_x, best_B = np.asarray(res["x"], dtype=float), float(res["best"])
    polish = 0
    for polish in range(1, EP.POLISH_MAX + 1):
        x_lp, theta, _ = EP._cut_lp(recs, pl.cap)
        B, _ = ev(x_lp)
        if B > best_B:
            best_x, best_B = np.asarray(x_lp, dtype=float), float(B)
        if theta - B <= EP.POLISH_TOL * max(1.0, abs(theta)):
            break
    theta = EP._cut_lp(recs, pl.cap)[1]
    gap = (theta - best_B) / max(1.0, abs(best_B))
    meta = dict(best=best_B, upper=float(theta), gap=float(gap), converged=bool(gap <= tol), iters=int(res["iters"]),
                evals=len(recs), tol=float(tol), polish=int(polish), warm_best=float(warm["best"]),
                hit_cap=bool(np.any(best_x >= pl.cap - 1e-6)), seconds=_t.perf_counter() - t0)
    pl.exact_records = recs
    return best_x, meta


# ---------------------------------------------------------------- planners and assignment
def weighted_planner(S, lam):
    """Planner whose graphs of exposed villages have every option's expected hunger (opt_base of every layer) times lam.
    The graphs are built here and not cached (run_revision._GRAPH holds unweighted graphs and must not be changed)."""
    graphs = {}
    for lab in sorted(set(S.vtype)):
        g = VillageGraph(S.tparams[lab], "true")
        if lab.split("|")[0] == "exposed":
            for L in g.layers:
                L.opt_base = np.asarray(L.opt_base, dtype=float) * float(lam)
        graphs[("true", lab)] = g
    return Planner(S.common, S.n, graphs, S.vtype)


def assign_plans_label(lam, vtype, apath):
    """open_points.assign_plans with the villages grouped by type label (kind and start) instead of by kind, so that
    every village type has its own proportional count. Groups are visited in the order of the kinds (TYPES), then of
    the labels; with one label per kind (common start) the random numbers and the assignment equal assign_plans."""
    rng = np.random.default_rng([SEED, OP.ASSIGN_SALT, int(apath)])
    lam = np.asarray(lam, dtype=float)
    K, n = len(lam), len(vtype)
    plan = np.full(n, -1, dtype=np.int64)
    for lab in sorted(set(vtype), key=lambda q: (TYPES.index(q.split("|")[0]), q)):
        vs = np.array([i for i in range(n) if vtype[i] == lab], dtype=np.int64)
        m = len(vs)
        order = rng.permutation(K)
        x = m * lam[order]
        base = np.floor(x).astype(np.int64)
        frac = x - base
        r = m - int(base.sum())
        u = rng.uniform()
        cnt = np.zeros(K, dtype=np.int64)
        cnt[order] = base
        if r > 0:
            cum = np.cumsum(frac)
            assert abs(cum[-1] - r) < 1e-6 and r <= K, (lab, r, cum[-1])
            cum[-1] = float(r)
            sel = np.searchsorted(cum, u + np.arange(r), side="right")
            assert len(np.unique(sel)) == r, "a plan got two extra villages"
            cnt[order[sel]] += 1
        labels = np.repeat(np.arange(K, dtype=np.int64), cnt)
        assert len(labels) == m
        plan[vs] = labels[rng.permutation(m)]
    assert (plan >= 0).all()
    return plan


class PropLabel(R.RevBase):
    """Proportional assignment of the plans of the mixture (exact_prices.mixture_weights of the 11 problem) to the
    villages of a revision setting. Every plan names, for every village label, layer, node and history, the option its
    optimal solution chooses there (open_points.ProportionalPolicy, with the graphs of the labels). Each village keeps one
    plan for the whole horizon (assign_plans_label, offset 0). In a period the named option gets the bonus
    exact_prices.BONUS in its fixed-price cost; the joint choice is revision.joint_knap under the true limits.
    tab: revision.Tables of the 11 prices. pl.exact_records must hold the records of the 11 problem."""

    def __init__(self, pl, tab, bonus=EP.BONUS):
        super().__init__(pl)
        self.tab, self.bonus = tab, float(bonus)
        mw = EP.mixture_weights(pl.exact_records, pl.cap)
        self.lam = np.asarray(mw["lam"], dtype=float)
        rc, hier, lays, Dfood, Kt = pl._problem("true", True, True, 0, [0] * pl.n, pl.p.F0, 0)
        self.hidx = OP.history_index(hier)
        per = {lab: {s: [] for s in range(pl.T)} for lab in lays}
        for rec in mw["idx"]:
            _, _, store = LG.evaluate(lays, rc, hier, pl.exact_records[rec][0], Dfood, Kt, pl.p.M, True, True,
                                      grad=False)
            for lab, Lz in lays.items():
                for s in range(pl.T):
                    per[lab][s].append(OP._slots(Lz.lay[s].pad, store[lab][s][1]))
        self.named = {lab: {s: np.stack(per[lab][s]) for s in range(pl.T)} for lab in lays}
        self.plan = None

    def start(self, path):
        super().start(path)
        self.plan = assign_plans_label(self.lam, self.pl.vtype, path)

    def act(self, t, W, Z, D, lost):
        self.calls += 1
        pl, n = self.pl, self.n
        h = int(self.hidx[t, W])
        assert h >= 0, "no history for water %d at period %d" % (W, t)
        opts = np.zeros(n, dtype=np.int64)
        for i in range(n):
            lab = pl.vtype[i]
            li = pl.graph_of("true", i).local[self.nodes[i]]
            Ls = pl.lay("true", lab).lay[t]
            slot = int(self.named[lab][t][self.plan[i], li, h])
            opts[i] = Ls.pad[li, slot]
            assert opts[i] >= 0
        key = (t, tuple(self.nodes), tuple(Z), D, lost, tuple(int(o) for o in opts))
        if key not in self.memo:
            self.memo[key] = self._decide_named(t, W, Z, D, lost, opts)
        self.acts = list(self.memo[key])
        return list(self.acts)

    def _decide_named(self, t, W, Z, D, lost, opts):
        rows = []
        for i in range(self.n):
            lab, pv, Ls = self._village(t, i)
            c = np.array(self.tab.f[(lab, t, W)][pv], dtype=float)
            c[pv == opts[i]] -= self.bonus
            rows.append((Ls.opt_act[pv], c, np.zeros(len(pv))))
        k = R.joint_knap(rows, self.pl.p.M - int(sum(Z)), self.pl.p.K - lost, D)
        return [int(rows[i][0][k[i]]) for i in range(self.n)]


def tune_rule_d(S, pl, Ut, store):
    """tune_rule_d of run_fleet_size, with revision.RuleD and revision.run: returns (h, x, tuning mean). The option
    tables (store) are shared by all evaluations of the case."""
    best = None
    for h in RR.HS:
        memo = {}

        def ev(x, h=h, memo=memo):
            if x not in memo:
                pol = R.RuleD(pl, h, x)
                pol.store = store
                memo[x] = float(R.run(S, pol, Ut)["cost"].mean())
            return memo[x]

        x = (0, 0, 0, 0)
        for _ in range(3):
            old = x
            for j, grid in enumerate(RU.GRIDS):
                x = min([x[:j] + (v,) + x[j + 1:] for v in grid], key=lambda y: (ev(y), y))
            if x == old:
                break
        if best is None or ev(x) < best[0]:
            best = (ev(x), h, x)
    m, h, x = best
    return h, x, m


def rule_d_policy(pl, h, x, store):
    pol = R.RuleD(pl, h, x)
    pol.store = store
    return pol


# ---------------------------------------------------------------- outputs
def vkp_of(out, S):
    """Cost of every village kind on every path, shape (paths, 3) in TYPES order."""
    kidx = np.array([TYPES.index(k) for k in S.kinds])
    vc = out["vcost"]
    return np.stack([vc[:, kidx == k].sum(axis=1) for k in range(3)], axis=1)


def add_outcome(arrays, key, out, S, m=None):
    arrays["cost__" + key] = np.asarray(out["cost"], dtype=float)
    arrays["vkp__" + key] = vkp_of(out, S)
    if m is not None:
        arrays["bound__" + key] = np.array(float(m["best"]))
        arrays["gap__" + key] = np.array(float(m["gap"]))
        arrays["hitcap__" + key] = np.array(int(m["hit_cap"]))


# ---------------------------------------------------------------- S1
def job_s1(item, paths_over):
    S = RV.build_setting(item["kw"])
    pl = RV.planner_of(S)
    n, T = S.n, S.common.T
    P = paths_over or item["P"]
    x11, m11 = price_rec(pl, True, True)
    tab = R.Tables(pl, True, True, x11)
    store = {}
    Ut = R.draws(TUNE_SEED, TUNE_PATHS, T, n)
    h, x, tm = tune_rule_d(S, pl, Ut, store)
    U = RV.paths_of(n, T, P)
    out_r = R.run(S, rule_d_policy(pl, h, x, store), U)
    prop = PropLabel(pl, tab)
    out_p = R.run(S, prop, U)
    arrays = {}
    add_outcome(arrays, "rule_d", out_r, S)
    add_outcome(arrays, "prop", out_p, S, m11)
    arrays["tune_h"] = np.array(int(h))
    arrays["tune_x"] = np.array(x, dtype=float)
    arrays["tune_mean"] = np.array(float(tm))
    meta = dict(part="S1", paths=int(P), price11=m11, plans=int(len(prop.lam)), tune_h=int(h),
                tune_x=[float(v) for v in x], tune_mean=float(tm), tune_paths=TUNE_PATHS, tune_seed=int(TUNE_SEED),
                n=n, T=T, kinds=S.kinds, vtype=S.vtype, M=int(S.common.M))
    return arrays, meta


# ---------------------------------------------------------------- S2
def job_s2(item, paths_over):
    S = RV.build_setting(item["kw"])
    pl0 = RV.planner_of(S)
    n, T = S.n, S.common.T
    P = paths_over or item["P"]
    U = RV.paths_of(n, T, P)
    arrays, prices = {}, {}
    x00, m00 = price_rec(pl0, False, False)
    add_outcome(arrays, "p00", R.run(S, R.Perturb(pl0, R.Tables(pl0, False, False, x00), EPS), U), S, m00)
    prices["p00"] = m00
    for lam in (1.0,) + WEIGHTS:
        key = "w%g" % lam
        plw = weighted_planner(S, lam)
        x, m = price_rec(plw, True, True)
        out = R.run(S, R.Perturb(plw, R.Tables(plw, True, True, x), EPS), U)
        add_outcome(arrays, key, out, S, m)
        prices[key] = m
    meta = dict(part="S2", paths=int(P), prices={k: {q: v for q, v in m.items()} for k, m in prices.items()},
                n=n, T=T, kinds=S.kinds, vtype=S.vtype, M=int(S.common.M))
    return arrays, meta


# ---------------------------------------------------------------- S3
def s3_setting(variant, q, M):
    """Ten villages, five exposed (a = (0.05, 0.44)) and five refuge (a = (q, 0.33)), both with the headcount rates of
    the exposed villages of the variant and the common start of the data setting."""
    base = RD.data_setting(10, variant)
    common = base.common.with_(M=int(M))
    ex = base.tparams["exposed"]
    assert tuple(ex.a) == (0.05, 0.44), ex.a
    st = tuple(int(s) for s in common.init)
    lab_e, lab_r = R.label_of("exposed", st), R.label_of("refuge", st)
    tparams = {lab_e: common.with_(a=(0.05, 0.44), g=tuple(ex.g), init=st, label=lab_e),
               lab_r: common.with_(a=(float(q), 0.33), g=tuple(ex.g), init=st, label=lab_r)}
    vtype = [lab_e] * 5 + [lab_r] * 5
    kinds = ["exposed"] * 5 + ["refuge"] * 5
    return R.RevSetting("s3_%s_q%g_M%d" % (variant, q, M), common, tparams, vtype, kinds)


class Recorder:
    """Wraps a policy and records the state of every decision: (path, t, W, Z, D, lost, nodes)."""

    def __init__(self, inner):
        self.inner, self.states, self.path = inner, [], -1

    def start(self, path):
        self.path = path
        self.inner.start(path)

    def act(self, t, W, Z, D, lost):
        self.states.append((self.path, t, int(W), tuple(int(z) for z in Z), int(D), int(lost),
                            tuple(int(v) for v in self.inner.nodes)))
        return self.inner.act(t, W, Z, D, lost)

    def observe(self, *a):
        return self.inner.observe(*a)


def choice_moments(pl, tab, t, W, nodes, acts):
    """E[L] and E[L^2] of the trucks sent with actions acts in state (t, W, nodes): L is the number of them cut off
    tomorrow, with the chances of tab (ocut and ocutw, the water split of the chances)."""
    wts = np.asarray(pl.Pw, dtype=float)[W]
    EL, pws = 0.0, []
    for i, a in enumerate(acts):
        if a not in (1, 2):
            continue
        lab = pl.vtype[i]
        li = pl.graph_of("true", i).local[nodes[i]]
        Ls = pl.lay("true", lab).lay[t]
        pv = Ls.pad[li][Ls.valid[li]]
        opt = pv[int(np.flatnonzero(Ls.opt_act[pv] == a)[0])]
        EL += float(tab.ocut[(lab, t)][opt])
        ow = np.asarray(tab.ocutw[(lab, t)][opt], dtype=float)
        pw = np.zeros(2)
        ok = wts > 0
        pw[ok] = ow[ok] / wts[ok]
        pws.append(pw)
    EL2 = R.el2_objective(np.array(pws).reshape(-1, 2), wts) if pws else 0.0
    return EL, float(EL2)


def replay(S, pl, tab, lex_out, states, fleet):
    """Fleet's decision in every state visited by lex (same history). Returns the arrays of the states (paths, T) and
    the summary."""
    P, T = lex_out["acts"].shape[0], lex_out["acts"].shape[1]
    differ = np.zeros((P, T), dtype=bool)
    el = np.zeros((P, T, 2, 2))                               # [path, t, lex/fleet, (E[L], E[L^2])]
    for (path, t, W, Z, D, lost, nodes) in states:
        fleet.start(path)
        fleet.nodes = list(nodes)
        af = [int(a) for a in fleet.decide(t, W, list(Z), D, lost)]
        al = [int(a) for a in lex_out["acts"][path, t]]
        differ[path, t] = Counter(zip(S.kinds, af)) != Counter(zip(S.kinds, al))
        el[path, t, 0] = choice_moments(pl, tab, t, W, nodes, al)
        el[path, t, 1] = choice_moments(pl, tab, t, W, nodes, af)
    return differ, el


def job_s3(item, paths_over):
    variant, q, M = item["s3"]
    S = s3_setting(variant, q, M)
    pl = RV.planner_of(S)
    n, T = S.n, S.common.T
    P = paths_over or item["P"]
    U = RV.paths_of(n, T, P)
    x11, m11 = price_rec(pl, True, True)
    tab = R.Tables(pl, True, True, x11)
    arrays = {}
    add_outcome(arrays, "p11", R.run(S, R.Perturb(pl, tab, EPS), U), S, m11)
    summary = {}
    for d in S3_DELTAS:
        dk = "%g" % d
        lex = Recorder(R.Lex(pl, tab, d, 1))
        out_l = R.run(S, lex, U)
        out_f = R.run(S, R.Fleet(pl, tab, d), U)
        add_outcome(arrays, "lex_%s_safe" % dk, out_l, S)
        add_outcome(arrays, "fleet_%s" % dk, out_f, S)
        cmp = RV.cmp_of(out_l, out_f)
        fleet = R.Fleet(pl, tab, d)
        differ, el = replay(S, pl, tab, out_l, lex.states, fleet)
        arrays["day0__" + dk] = np.array(cmp["day0"])
        arrays["differ__" + dk] = differ
        arrays["el__" + dk] = el
        summary[dk] = dict(day0=cmp["day0"], pathday_share=float(differ.mean()), states=int(differ.size))
    meta = dict(part="S3", paths=int(P), variant=variant, q=float(q), M=int(M), price11=m11, summary=summary,
                a_exposed=[0.05, 0.44], a_refuge=[float(q), 0.33], g=list(map(float, S.tparams[S.vtype[0]].g)),
                n=n, T=T, kinds=S.kinds, vtype=S.vtype, deltas=list(S3_DELTAS))
    return arrays, meta


# ---------------------------------------------------------------- S4
def job_s4(item, paths_over):
    S = RV.build_setting(item["kw"])
    pl = RV.planner_of(S)
    n, T = S.n, S.common.T
    L = paths_over or item["P"]
    a0 = S4_FIRST + item["chunk"] * S4_CHUNK
    full = RV.paths_of(n, T, S4_FIRST + S4_TOTAL)
    U = tuple(a[a0:a0 + L] for a in full)
    out = R.run(S, R.Reopt(pl, EPS), U)
    arrays = {}
    add_outcome(arrays, "reopt", out, S)
    arrays["first_path"] = np.array(a0)
    meta = dict(part="S4", paths=int(L), first_path=int(a0), chunk=int(item["chunk"]), n=n, T=T, kinds=S.kinds,
                vtype=S.vtype, M=int(S.common.M))
    return arrays, meta


# ---------------------------------------------------------------- running
def run_item(args):
    item, work, paths_over = args
    name = item["name"]
    path = job_file(work, name)
    if os.path.exists(path):
        return name, 0.0, True, None, None
    t0 = time.perf_counter()
    try:
        fn = {"S1": job_s1, "S2": job_s2, "S3": job_s3, "S4": job_s4}[item["part"]]
        arrays, meta = fn(item, paths_over)
        meta.update(name=name, seconds=time.perf_counter() - t0)
        arrays["meta"] = np.array(json.dumps(meta, default=float))
        tmp = path + ".tmp.npz"
        np.savez(tmp, **arrays)
        os.replace(tmp, path)
        return name, time.perf_counter() - t0, False, None, meta
    except Exception:
        return name, time.perf_counter() - t0, False, traceback.format_exc(), None


def run_check_lines(stored):
    """Checks (--check): proportional assignment, the class against open_points.ProportionalPolicy path by path, the
    lam = 1 code path against the stored p11 and p00, and the bound of a weighted problem against a recomputation with
    the scaling applied to the layers instead of the graphs."""
    print("== check 1: assignment by label", flush=True)
    S_k = RD.data_setting(10, "data")
    pk = EP.exact_planner(S_k)
    lam = EP.mixture_weights(pk.exact_records, pk.cap)["lam"]
    K, n = len(lam), S_k.n
    bad = sum(int(not np.array_equal(assign_plans_label(lam, pk.vtype, a), OP.assign_plans(lam, pk.vtype, a)))
              for a in range(2000))
    print("CHECK %s: assign_plans_label equals open_points.assign_plans on 2000 paths (common start): %d differ"
          % ("ok" if bad == 0 else "FAILED", bad), flush=True)
    vt = list(pk.vtype)
    vt[0] = "exposed|0,1,2,0"                                 # a type with a single village
    NP = 20000
    cnt = np.zeros((NP, K), dtype=np.int64)
    for a in range(NP):
        cnt[a] = np.bincount(assign_plans_label(lam, vt, a)[[0]], minlength=K)
    freq = cnt.mean(0)
    se = np.sqrt(np.maximum(lam * (1 - lam), 1e-12) / NP)
    z = float(np.max(np.abs(freq - lam) / se))
    print("CHECK %s: single-village type gets plan k with frequency lam_k: largest |z| = %.2f over %d plans, %d paths"
          % ("ok" if z < 5 else "FAILED", z, K, NP), flush=True)
    worst = 0.0
    groups = {lb: [i for i in range(n) if vt[i] == lb] for lb in set(vt)}
    for a in range(NP // 10):
        plan = assign_plans_label(lam, vt, a)
        for lb, vs in groups.items():
            c = np.bincount(plan[vs], minlength=K)
            worst = max(worst, float(np.max(np.abs(c - len(vs) * lam))))
    print("CHECK %s: label groups: largest |count - m lam| over %d paths = %.3f (must be < 1)"
          % ("ok" if worst < 1 else "FAILED", NP // 10, worst), flush=True)

    print("== check 2: PropLabel against open_points.ProportionalPolicy on the data setting, n = 10, M = 3", flush=True)
    T = S_k.common.T
    U5 = RV.paths_of(n, T, 2000)
    ref = OP.ProportionalPolicy(pk)
    c_ref = LG.simulate(S_k, ref, tuple(U5[:4]), strict=True)[0]
    S_r = RV.build_setting(dict(n=10, variant="data", M=3))
    pr = RV.planner_of(S_r)
    xr, mr = price_rec(pr, True, True)
    tab = R.Tables(pr, True, True, xr)
    mine = PropLabel(pr, tab)
    out = R.run(S_r, mine, U5)
    diff = float(np.max(np.abs(out["cost"] - c_ref)))
    same = bool(np.array_equal(out["cost"], c_ref))
    print("CHECK %s: costs of PropLabel equal ProportionalPolicy path by path (2000 paths): max abs difference %.3g, "
          "exactly equal %s; mean %.6f vs %.6f; bound %.9f vs exact %.9f"
          % ("ok" if diff < 1e-9 else "FAILED", diff, same, out["cost"].mean(), c_ref.mean(), mr["best"],
             pk.exact["best"]), flush=True)
    print("   plans: %d; mixture of exact prices: %d multipliers" % (len(mine.lam), len(lam)), flush=True)

    if stored is None:
        print("checks 3 and 4 need --stored: not run", flush=True)
        return
    print("== check 3: lam = 1 through the weighted code path against the stored p11 and p00 (200 paths)", flush=True)
    lab = "R1__" + RV.label_of(dict(n=10, variant="data", M=3))
    st = load_npz(stored, lab)
    U2 = tuple(a[:200] for a in U5)
    w1 = weighted_planner(S_r, 1.0)
    x1, _ = price_rec(w1, True, True)
    c1 = R.run(S_r, R.Perturb(w1, R.Tables(w1, True, True, x1), EPS), U2)["cost"]
    d1 = float(np.max(np.abs(c1 - st["cost__p11"][:200])))
    print("CHECK %s: w1 against stored p11 on 200 paths: max abs difference %.3g (equal %s)"
          % ("ok" if d1 < 1e-9 else "FAILED", d1, bool(np.array_equal(c1, st["cost__p11"][:200]))), flush=True)
    p0 = RV.planner_of(S_r)
    x00, _ = price_rec(p0, False, False)
    c00 = R.run(S_r, R.Perturb(p0, R.Tables(p0, False, False, x00), EPS), U2)["cost"]
    d00 = float(np.max(np.abs(c00 - st["cost__p00"][:200])))
    print("CHECK %s: p00 (no charges) against stored p00 on 200 paths: max abs difference %.3g"
          % ("ok" if d00 < 1e-9 else "FAILED", d00), flush=True)
    print("== check 4: bound of a weighted problem (lam = 2) against a recomputation scaling the layers", flush=True)
    w2 = weighted_planner(S_r, 2.0)
    x2, m2 = price_rec(w2, True, True)
    B = R.planner(S_r)
    for lb, Lz in ((lb, B.lay("true", lb)) for lb in sorted(set(S_r.vtype))):
        if lb.split("|")[0] == "exposed":
            for Ls in Lz.lay:
                Ls.base = np.asarray(Ls.base, dtype=float) * 2.0
    rc, hier, lays, Dfood, Kt = B._problem("true", True, True, 0, [0] * B.n, B.p.F0, 0)
    Bx, _, _ = LG.evaluate(lays, rc, hier, x2, Dfood, Kt, B.p.M, True, True, grad=False)
    x2b, m2b = price_rec(B, True, True)
    rel_eval = abs(float(Bx) - m2["best"]) / max(1.0, abs(m2["best"]))
    rel_max = abs(m2b["best"] - m2["best"]) / max(1.0, abs(m2["best"]))
    print("CHECK %s: lam = 2 bound %.9f; recomputed at the same prices %.9f (relative %.1e); re-maximised with scaled "
          "layers %.9f (relative %.1e); hit cap %s"
          % ("ok" if max(rel_eval, rel_max) < 1e-7 else "FAILED", m2["best"], float(Bx), rel_eval,
             m2b["best"], rel_max, m2["hit_cap"]), flush=True)


def run_checks(stored):
    t0 = time.perf_counter()
    run_check_lines(stored)
    print("checks finished in %.1f s" % (time.perf_counter() - t0), flush=True)


# ---------------------------------------------------------------- report
def _sav_line(title, pairs, names, lines, tests):
    if not pairs or any(a is None or b is None for a, b in pairs):
        lines.append("%s: not computable (missing jobs)" % title)
        tests.append((title, None))
        return None
    pairs = [(np.asarray(a)[:min(len(a), len(b))], np.asarray(b)[:min(len(a), len(b))]) for a, b in pairs]
    m, se, per = R.boot(pairs)
    z = m / se if se > 0 else float("nan")
    if not se > 0:
        verdict = "no standard error (a single case or no variation)"
    else:
        verdict = ("clearly positive (saving)" if z > TEST_SE else "clearly negative (cost)" if z < -TEST_SE
                   else "no clear difference")
    lines.append("%s: mean saving %+.3f%%, standard error %.3f%% (z = %+.2f), cases %d, positive in %d, min %+.2f%%, "
                 "max %+.2f%%, %s" % (title, 100 * m, 100 * se, z, len(pairs), int(np.sum(per > 0)),
                                       100 * per.min(), 100 * per.max(), verdict))
    lines.append("   per case: " + ", ".join("%s %+.2f%%" % (nm, 100 * p) for nm, p in zip(names, per)))
    tests.append((title, (m, se, z, verdict)))
    return m, se, per


def report(work, stored, out_dir, items):
    lines, tests, rows = [], [], []
    w = lines.append
    loaded = {it["name"]: load_npz(work, it["name"]) for it in items}
    missing = [it["name"] for it in items if loaded[it["name"]] is None]
    base_stored = {}

    def stored_job(run_name):
        if run_name not in base_stored:
            base_stored[run_name] = load_npz(stored, run_name) if stored else None
        return base_stored[run_name]

    def get(it, pol):
        d = loaded[it["name"]]
        return None if d is None or ("cost__" + pol) not in d else d["cost__" + pol]

    def getv(it, pol):
        d = loaded[it["name"]]
        return None if d is None or ("vkp__" + pol) not in d else d["vkp__" + pol]

    def sget(it, pol, sl=slice(None)):
        d = stored_job(it["base"]) if it["base"] else None
        if d is None or ("cost__" + pol) not in d:
            return None
        return d["cost__" + pol][sl]

    w("Second round of the revision: results of the runs of REVISION.md, section \"Second round\"")
    w("Written by run_round2.py --report. Standard errors from revision.boot (2,000 draws of path indices). A difference"
      " is clear when it is beyond %.1f standard errors. Results are reported as they are." % TEST_SE)
    w("Missing jobs: %d%s" % (len(missing), (" (" + ", ".join(missing[:12]) + (" ..." if len(missing) > 12 else "") + ")")
                              if missing else ""))
    w("")
    w("== Tests")
    s1 = [it for it in items if it["part"] == "S1"]
    groups = [("all", lambda it: True), ("M2", lambda it: it["kw"]["M"] == 2), ("M3", lambda it: it["kw"]["M"] == 3),
              ("M4-5", lambda it: it["kw"]["M"] in (4, 5)), ("M2-3", lambda it: it["kw"]["M"] in (2, 3))]
    for part_name, base_run in (("R3", "R3"), ("R4b", "R4b")):
        sel_run = [it for it in s1 if it["base"].startswith(base_run + "__")]
        for gname, pred in groups:
            if part_name == "R3" and gname in ("M4-5", "M2-3"):
                continue
            if part_name == "R4b" and gname == "M2":
                continue
            if part_name == "R4b" and gname == "M3":
                continue
            sel = [it for it in sel_run if pred(it)]
            if not sel:
                continue
            for test, pol_ref, title in (
                    (12, "p11", "Test 12 safe prices (11) against the simple rule"),
                    (13, "p00", "Test 13 prices without loss charges (00) against the simple rule"),
                    (14, "p11", "Test 14 safe prices (11) against proportional assignment (prop)")):
                if test == 14:
                    new_pairs = [(sget(it, "p11"), get(it, "prop")) for it in sel]
                    label = "%s %s" % (part_name, gname)
                else:
                    new_pairs = [(sget(it, pol_ref), get(it, "rule_d")) for it in sel]
                    label = "%s %s" % (part_name, gname)
                _sav_line("  Test %d %s" % (test, label), new_pairs, [it["base"][len(base_run) + 2:] for it in sel],
                          lines, tests)
        # (the title of each block says which policy is compared)
    w("   Test 12 compares 11 (stored) with rule_d; Test 13 compares 00 (stored) with rule_d; Test 14 compares 11 (stored)"
      " with prop (S1). Savings are 1 - mean(new) / mean(reference).")
    w("")
    # Test 15: S2
    s2 = [it for it in items if it["part"] == "S2"]
    w("Test 15: S2, hunger weight of exposed villages. Change of the mean cost (+ is a higher cost of the weighted"
      " policy), against w1 and against p00, cases %d (R1 n = 10 with M = 2, 3; R3)" % len(s2))
    for lam in WEIGHTS:
        wk = "w%g" % lam
        for ref in ("w1", "p00"):
            for quantity, fn in (("total", lambda it, p: get(it, p)),
                                 ("exposed", lambda it, p: None if getv(it, p) is None else getv(it, p)[:, 1]),
                                 ("refuge", lambda it, p: None if getv(it, p) is None else getv(it, p)[:, 2]),
                                 ("safe", lambda it, p: None if getv(it, p) is None else getv(it, p)[:, 0])):
                pairs = [(fn(it, wk), fn(it, ref)) for it in s2]
                if any(a is None or b is None for a, b in pairs) or not pairs:
                    w("   %s against %s, %s: not computable (missing jobs)" % (wk, ref, quantity))
                    continue
                m, se, per = R.boot(pairs)
                z = m / se if se > 0 else float("nan")
                w("   %s against %s, %s cost: change %+.3f%% (standard error %.3f%%, z = %+.2f)"
                  % (wk, ref, quantity, -100 * m, 100 * se, -z))
    caps = [(it["name"], k) for it in s2 if loaded[it["name"]] is not None
            for k, v in loaded[it["name"]]["meta"]["prices"].items() if v["hit_cap"]]
    w("   prices at the cap (any weight): %s" % ("none" if not caps else ", ".join("%s %s" % c for c in caps)))
    cons = []
    for it in s2:
        st1 = sget(it, "p11")
        if st1 is not None and get(it, "w1") is not None:
            cons.append(float(np.max(np.abs(get(it, "w1") - st1[:len(get(it, "w1"))]))))
        st0 = sget(it, "p00")
        if st0 is not None and get(it, "p00") is not None:
            cons.append(float(np.max(np.abs(get(it, "p00") - st0[:len(get(it, "p00"))]))))
    if cons:
        w("   consistency: largest difference of w1 from stored p11 and of p00 from stored p00 over all cases and paths:"
          " %.3g" % max(cons))
    w("")
    # Test 16: S3
    s3 = [it for it in items if it["part"] == "S3"]
    w("Test 16: S3, closure chances that cross. Cases with data: %d (4 variants, q = 0.05, 0.18, 0.31; M = 2, 3)"
      % sum(1 for it in s3 if loaded[it["name"]] is not None))
    for d in S3_DELTAS:
        dk = "%g" % d
        ds = [it for it in s3 if loaded[it["name"]] is not None]
        if not ds:
            w("   delta %s: not computable" % dk)
            continue
        day0 = [bool(loaded[it["name"]]["day0__" + dk]) for it in ds]
        share = [float(loaded[it["name"]]["differ__" + dk].mean()) for it in ds]
        w("   delta %s: cases %d; lex and fleet differ on day 0 in %d of them; share of path-days with a different"
          " choice (given the same history, by type counts) mean %.4f, min %.4f, max %.4f"
          % (dk, len(ds), sum(day0), np.mean(share), min(share), max(share)))
        _sav_line("   saving of fleet(%s) against lex(%s) safe" % (dk, dk),
                  [(get(it, "fleet_" + dk), get(it, "lex_%s_safe" % dk)) for it in ds],
                  [it["name"][4:] for it in ds], lines, tests)
    w("   S3 table (per case): name, day-0 difference, share of different path-days, mean E[L] and E[L^2] of the lex and"
      " fleet choices on the states where they differ")
    for it in s3:
        d = loaded[it["name"]]
        if d is None:
            w("   %s: missing" % it["name"])
            continue
        for dk in ["%g" % v for v in S3_DELTAS]:
            df = d["differ__" + dk]
            el = d["el__" + dk]
            if df.any():
                mk = [float(el[df][:, 0, j].mean()) for j in (0, 1)]
                mf = [float(el[df][:, 1, j].mean()) for j in (0, 1)]
                txt = "E[L] lex %.4f fleet %.4f; E[L^2] lex %.4f fleet %.4f" % (mk[0], mf[0], mk[1], mf[1])
            else:
                txt = "no different states"
            w("     %s delta %s: day0 %s, path-day share %.4f, %s"
              % (it["name"][4:], dk, bool(d["day0__" + dk]), float(df.mean()), txt))
    w("")
    # Test 17: S4
    s4 = [it for it in items if it["part"] == "S4"]
    cases4 = sorted(set(it["base"] for it in s4))
    w("Test 17: S4, reopt against the stored 11 on the further paths 200 to 1199 (the first 200 paths are not added),"
      " cases %d" % len(cases4))
    pairs17, names17 = [], []
    for cb in cases4:
        parts = [it for it in s4 if it["base"] == cb]
        if any(loaded[it["name"]] is None for it in parts):
            pairs17.append((None, None))
            names17.append(cb)
            continue
        re_ = np.concatenate([loaded[it["name"]]["cost__reopt"] for it in sorted(parts, key=lambda q: q["chunk"])])
        st = sget(dict(base=cb), "p11", slice(S4_FIRST, S4_FIRST + S4_TOTAL))
        pairs17.append((re_, st))
        names17.append(cb[len("R7a__"):])
    _sav_line("  Test 17 reopt against 11", pairs17, names17, lines, tests)
    w("")
    w("== Tables per run")
    for it in items:
        d = loaded[it["name"]]
        if d is None:
            continue
        seq = [k[len("cost__"):] for k in d if k.startswith("cost__")]
        for pol in seq:
            c = d["cost__" + pol]
            se = c.std(ddof=1) / np.sqrt(len(c))
            v = d["vkp__" + pol]
            rows.append(dict(part=it["part"], case=it["name"], policy=pol, paths=len(c), mean=float(c.mean()),
                             se=float(se), vk_safe=float(v[:, 0].mean()), vk_exposed=float(v[:, 1].mean()),
                             vk_refuge=float(v[:, 2].mean()), bound=float(d["bound__" + pol]) if "bound__" + pol in d
                             else np.nan, hit_cap=int(d["hitcap__" + pol]) if "hitcap__" + pol in d else -1,
                             tune_h=int(d["tune_h"]) if "tune_h" in d else -1,
                             tune_x=" ".join("%g" % q for q in d["tune_x"]) if "tune_x" in d else ""))
        if it["part"] == "S1":
            w("   %s: rule_d h=%d x=%s tuning mean %.4f; rule_d %.4f, prop %.4f"
              % (it["name"], int(d["tune_h"]), " ".join("%g" % v for v in d["tune_x"]), float(d["tune_mean"]),
                 float(d["cost__rule_d"].mean()), float(d["cost__prop"].mean())))
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, REPORT_CSV), "w", newline="") as f:
        if rows:
            wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            wr.writeheader()
            wr.writerows(rows)
    with open(os.path.join(out_dir, REPORT_TXT), "w") as f:
        f.write("\n".join(lines) + "\n")
    return tests, missing


# ---------------------------------------------------------------- pack
def pack(work, out_dir, items):
    arrays, missing = {}, []
    for it in items:
        d = load_npz(work, it["name"])
        if d is None:
            missing.append(it["name"])
            continue
        for k in d:
            if k.startswith("cost__"):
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
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--part", action="append", default=None, help="part to run (S1, S2, S3, S4)")
    ap.add_argument("--first", type=int, default=0, help="only the first N jobs of each selected part")
    ap.add_argument("--paths", type=int, default=None, help="paths of every job (trial)")
    ap.add_argument("--list", action="store_true", help="list the jobs and exit")
    ap.add_argument("--check", action="store_true", help="run the checks and exit")
    ap.add_argument("--report", action="store_true", help="read the jobs and write the report")
    ap.add_argument("--pack", action="store_true", help="read the jobs and write large_parts/round2.npz under --out")
    ap.add_argument("--out", default=os.path.join(HERE, "..", "results"), help="folder of the report and the pack")
    a = ap.parse_args()
    items_all = jobs_round2()
    if a.list:
        for it in items_all:
            print(it["part"], it["name"], it["P"], "" if it["chunk"] is None else "chunk %d" % it["chunk"])
        print("jobs", len(items_all))
        return
    if a.check:
        run_checks(a.stored)
        return
    os.makedirs(a.work, exist_ok=True)
    if a.pack:
        pack(a.work, a.out, items_all)
        return
    if a.report:
        if a.stored is None:
            raise SystemExit("--report needs --stored (the first round)")
        tests, missing = report(a.work, a.stored, a.out, items_all)
        print("report written to", os.path.abspath(a.out), "missing jobs", len(missing), flush=True)
        for t, r in tests:
            print(t, r, flush=True)
        return
    sel = select(items_all, a.part, a.first)
    print("jobs selected %d, paths override %s, procs %d" % (len(sel), a.paths, a.procs), flush=True)
    t0 = time.perf_counter()
    done, failed = 0, []
    with Pool(a.procs) as pool:
        for name, secs, skipped, err, meta in pool.imap(run_item, [(it, a.work, a.paths) for it in sel], chunksize=1):
            done += 1
            if err is not None:
                failed.append(name)
                print("FAILED %s after %.1f s:\n%s" % (name, secs, err), flush=True)
                continue
            extra = ""
            if meta is not None and meta["part"] == "S1":
                extra = " | tune h %d x %s mean %.4f" % (meta["tune_h"], meta["tune_x"], meta["tune_mean"])
            elif meta is not None and meta["part"] == "S2":
                extra = " | hit cap %s" % [k for k, v in meta["prices"].items() if v["hit_cap"]]
            elif meta is not None and meta["part"] == "S3":
                extra = " | " + "; ".join("%s day0 %s share %.4f" % (k, v["day0"], v["pathday_share"])
                                          for k, v in meta["summary"].items())
            print("%4d done %-62s %8.1f s%s  (elapsed %.1f min)%s"
                  % (done, name, secs, " (skipped)" if skipped else "", (time.perf_counter() - t0) / 60, extra),
                  flush=True)
    print("finished %d jobs in %.1f min, failed %d%s" % (done, (time.perf_counter() - t0) / 60, len(failed),
                                                       (": " + ", ".join(failed)) if failed else ""), flush=True)


if __name__ == "__main__":
    main()
