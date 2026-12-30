"""Runs of the revision (REVISION.md, section "Runs" and "Tests"): R1, R2, R3, R4a, R4b, R5, R7a, R7b.

Engine: revision.py. Every job is one case of one run and writes one npz file in the work folder, with the per-path
costs of every policy of the run and summary statistics (equity measures, cut-off days, price bounds and gaps of the
price problems, comparisons of day-0 actions). A job whose file exists is skipped, so a run can be resumed.

Paths: one set of uniforms per number of villages, drawn with seed REV_SEED (= SEED + 11) for 2,000 paths; a job with P
paths uses the first P of them. Every case with the same number of villages therefore sees the same paths.

Price problems. Each job computes the exact prices of the four problems (zc, lf) in {00, 10, 01, 11} by revision.price
(relative gap 1e-5) unless --bounds needed is given, in which case only the problems its policies use are computed.
Run R2 uses the exact prices of the 11 problem from run_confirm (--prices folder, prices_<case>.npz, bound recomputed).

Policy names (npz keys and tables):
  p00, p10, p01, p11   Perturb(0.02) with the prices of the flags (zc, lf) = (0,0), (1,0), (0,1), (1,1)
  r00, r10, r01, r11   Perturb(-0.02) with the same prices ("risky")
  plain                Perturb(0) with the 11 prices
  lex_<d>_safe|risky   Lex(d, +1 | -1) with the 11 prices
  fleet_<d>            Fleet(d) with the 11 prices
  current              Perturb(0.02, current=True) with the 11 prices (R7)
  reopt                Reopt(0.02) (R7b, 200 paths)

Usage (from the src directory):
  python run_revision.py --work <scratch>/rev/runs --prices <folder of prices_<case>.npz> --list
  python run_revision.py --work <scratch>/rev/runs --prices <folder> --part R1 --first 1 --paths 50   # smoke test
  python run_revision.py --work <scratch>/rev/runs --prices <folder> --procs 3                       # full run
  python run_revision.py --work <scratch>/rev/runs --report                                          # writes ../results
  python run_revision.py --work <scratch>/rev/runs --pack                                            # writes ../results/large_parts/revision.npz
A run with --paths or --out other than the defaults is a trial. Log output goes to stdout; redirect it in the shell.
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

import revision as R                                     # noqa: E402
import exact_prices as EP                                # noqa: E402
import large as LG                                       # noqa: E402
import run_data_cases as RD                              # noqa: E402
import run_tie_cases as RT                               # noqa: E402
from large import TYPES, Planner                         # noqa: E402
from village import VillageGraph                         # noqa: E402

REV_SEED = R.REV_SEED
P_MAX = 2000
PATHS = {"R1": 2000, "R2": 1000, "R3": 2000, "R4a": 2000, "R4b": 1000, "R5": 2000, "R7a": 2000, "R7b": 200}
RUN_ORDER = ("R1", "R2", "R3", "R4a", "R4b", "R5", "R7a", "R7b")
REPORT_CSV = "revision.csv"
REPORT_TXT = "revision.txt"
LEX_DELTAS = (1e-8, 1e-6, 1e-5, 1e-3)
FLEET_DELTAS = (1e-6, 1e-2)
VARIANTS4 = ("data", "data_slow", "data_fast", "data_calm")
FLAGS = {"00": (False, False), "10": (True, False), "01": (False, True), "11": (True, True)}
EPS_SAFE, EPS_RISK = 0.02, -0.02
MAX_GRAPH_KEYS = 16
TEST_SE = 2.5
PRICE_ORDER = ("11", "00", "10", "01")

RUN_POLICIES = {
    "R1": ["p00", "p10", "p01", "p11"],
    "R2": ["p11", "plain", "r11", "lex_1e-08_safe", "lex_1e-08_risky", "lex_1e-06_safe", "lex_1e-06_risky",
           "lex_1e-05_safe", "lex_1e-05_risky", "lex_0.001_safe", "lex_0.001_risky", "lex_0.01_safe",
           "fleet_1e-06", "fleet_0.01"],
    "R3": ["p00", "p11", "plain", "r11", "lex_1e-06_safe", "lex_1e-06_risky", "fleet_1e-06", "fleet_0.01",
           "lex_0.01_safe"],
    "R4a": ["p00", "p10", "p01", "p11", "r00", "r10", "r01", "r11"],
    "R4b": ["p00", "p10", "p01", "p11", "r00", "r10", "r01", "r11"],
    "R5": ["p00", "p11", "r11"],
    "R7a": ["current", "p11"],
    "R7b": ["reopt"],
}
KIND_NAMES = TYPES                                       # safe, exposed, refuge
REPORT_POLICY_FLAGS = {"p00": "00", "p10": "10", "p01": "01", "p11": "11", "r00": "00", "r10": "10", "r01": "01",
                       "r11": "11"}


def flags_of(pol):
    """Price problem used by a policy name (11 for policies without a flag)."""
    return REPORT_POLICY_FLAGS.get(pol, "11")


# ---------------------------------------------------------------- jobs
def label_of(kw, tag=""):
    """Case name from the values that the case uses (defaults of the data setting filled in)."""
    base = RD.data_setting(kw["n"], kw.get("variant", "data")).common
    mix = kw.get("mix")
    mix_s = "%d-%d-%d" % tuple(mix) if mix else "ref"
    M = kw.get("M") if kw.get("M") is not None else base.M
    K = kw.get("K") if kw.get("K") is not None else base.K
    l = kw.get("l") if kw.get("l") is not None else base.l[1]
    v = kw.get("v") if kw.get("v") is not None else base.v
    return "%s_n%d_M%d_K%d_l%g_g%g_f%g_a%g_b%g_v%g_c%g_mix%s%s" % (
        kw.get("variant", "data"), kw["n"], M, K, l, kw.get("g_mult", 1), kw.get("food_mult", 1),
        kw.get("a1_mult", 1), kw.get("b_mult", 1), v, kw.get("c0", 0.0), mix_s, tag)


def random_starts(rng, n):
    """Random starts (R, N, S, H) of n villages: road open with probability 0.9, class 0 or 1 with probability 1/2,
    stock 0 to 6 uniform, no hunger yet."""
    out = []
    for _ in range(n):
        r = 1 if rng.uniform() < 0.9 else 0
        nn = int(rng.integers(0, 2))
        s = int(rng.integers(0, 7))
        out.append((r, nn, s, 0))
    return out


def jobs_all():
    """All jobs in the order of RUN_ORDER: (run, job dict). Each job: name, kw (data_case arguments), prices file name
    (R2 only), policies, paths."""
    out = []

    def add(run, kw, tag="", prices=None):
        name = "%s__%s" % (run, label_of(kw, tag))
        out.append((run, dict(name=name, kw=kw, prices=prices, policies=RUN_POLICIES[run], P=PATHS[run])))

    # R1: charges apart
    for v in VARIANTS4:
        for M in (2, 3, 5, 7):
            add("R1", dict(n=10, variant=v, M=M))
    for v in VARIANTS4:
        add("R1", dict(n=20, variant=v))
    # R2: exact tie-break over the 96 mix cases
    for v in RT.VARIANTS:
        for mix in RT.NEW_MIXES:
            for M in RT.MS:
                add("R2", dict(n=10, variant=v, M=M, mix=list(mix)), prices=RT.case_name(v, mix, M))
    # R3: different starts
    for k in range(40):
        M = 2 if k < 20 else 3
        starts = random_starts(np.random.default_rng([REV_SEED, 3, k]), 10)
        add("R3", dict(n=10, variant="data", M=M, starts=[list(s) for s in starts]), tag="_s%02d" % k)
    # R4a: one at a time around the reference (data, n = 10, M = 3); the reference is the base case
    base = dict(n=10, variant="data", M=3)
    add("R4a", dict(base))
    for l in (0.0, 0.01, 0.05, 0.10, 0.15):
        add("R4a", dict(base, l=l))
    for g in (0.5, 1.5):
        add("R4a", dict(base, g_mult=g))
    for f in (0.5, 0.75, 1.25, 1.5):
        add("R4a", dict(base, food_mult=f))
    for K in (3, 5, 9):
        add("R4a", dict(base, K=K))
    for v in (0.5, 0.85):
        add("R4a", dict(base, v=v))
    # R4b: 60 Latin hypercube draws
    rng = np.random.default_rng([REV_SEED, 4])
    D = 60
    U = np.zeros((D, 8))
    for j in range(8):
        U[:, j] = (rng.permutation(D) + rng.uniform(size=D)) / D
    for d in range(D):
        u = U[d]
        kw = dict(n=10, variant="data", M=2 + min(3, int(u[7] * 4)), K=3 + min(6, int(u[3] * 7)),
                  l=0.25 * u[0], g_mult=0.5 + u[1], food_mult=0.5 + u[2], v=0.5 + 0.35 * u[4],
                  a1_mult=0.5 + u[5], b_mult=0.5 + u[6])
        kw["starts"] = [list(s) for s in random_starts(np.random.default_rng([REV_SEED, 5, d]), 10)]
        add("R4b", kw, tag="_d%02d" % d)
    # R5: small consumption
    for v in VARIANTS4:
        add("R5", dict(n=10, variant=v, M=3, c0=1.0 / 9.0))
    # R7: other price policies (a and b share the cases)
    for v in VARIANTS4:
        add("R7a", dict(n=10, variant=v, M=3))
    for M in (2, 5):
        add("R7a", dict(n=10, variant="data", M=M))
    for run in ("R7b",):
        for v in VARIANTS4:
            add(run, dict(n=10, variant=v, M=3))
        for M in (2, 5):
            add(run, dict(n=10, variant="data", M=M))
    return out


def job_file(work, run, name):
    return os.path.join(work, "%s.npz" % name)


def build_setting(kw):
    kw = dict(kw)
    if "starts" in kw:
        kw["starts"] = [tuple(int(v) for v in s) for s in kw["starts"]]
    if "mix" in kw and kw["mix"] is not None:
        kw["mix"] = tuple(int(v) for v in kw["mix"])
    return R.data_case(**kw)


# ---------------------------------------------------------------- planners with shared graphs
_GRAPH, _LAYS = {}, {}


def graph_key(tp):
    """Parameters of a village type that its graph depends on: everything but M, K, F0, F (VillageGraph does not
    read them; the planner's bounds do)."""
    return tuple(sorted((k, repr(v)) for k, v in tp.__dict__.items() if k not in ("M", "K", "F0", "F")))


def planner_of(S):
    """revision.planner(S) with the graphs and layers of the same village types shared across jobs of this process."""
    graphs = {}
    labs = sorted(set(S.vtype))
    for lab in labs:
        key = graph_key(S.tparams[lab])
        if key not in _GRAPH:
            if len(_GRAPH) >= MAX_GRAPH_KEYS:
                _GRAPH.clear()
                _LAYS.clear()
            _GRAPH[key] = VillageGraph(S.tparams[lab], "true")
        graphs[("true", lab)] = _GRAPH[key]
    pl = Planner(S.common, S.n, graphs, S.vtype)
    for lab in labs:
        key = graph_key(S.tparams[lab])
        if key not in _LAYS:
            _LAYS[key] = pl.lay("true", lab)
        else:
            pl._lays[("true", lab)] = _LAYS[key]
    return pl


def group_key(kw):
    S = build_setting(kw)
    return tuple(sorted(set(graph_key(S.tparams[lab]) for lab in set(S.vtype)))), S


# ---------------------------------------------------------------- paths
_U = {}


def paths_of(n, T, P):
    key = (n, T)
    if key not in _U:
        _U.clear()
        _U[key] = R.draws(REV_SEED, P_MAX, T, n)
    assert P <= P_MAX
    return tuple(a[:P] for a in _U[key])


# ---------------------------------------------------------------- prices
def load_file_prices(pl, path):
    """Exact 11 prices of run_confirm. The bound is recomputed at the stored prices and must equal the stored bound."""
    meta = EP.load_prices(pl, path)
    x = np.asarray(pl._base[EP.KEY]["x"], dtype=float)
    rc, hier, lays, Dfood, Kt = pl._problem("true", True, True, 0, [0] * pl.n, pl.p.F0, 0)
    B, _, _ = LG.evaluate(lays, rc, hier, x, Dfood, Kt, pl.p.M, True, True, grad=False)
    rel = abs(float(B) - float(meta["best"])) / max(1.0, abs(float(meta["best"])))
    if rel > 1e-7:
        raise RuntimeError("prices of file %s do not belong to this setting: bound %.9f stored %.9f"
                           % (path, float(B), float(meta["best"])))
    return x, dict(best=float(meta["best"]), upper=float(meta["upper"]), gap=float(meta["gap"]),
                   converged=bool(meta["converged"]), hit_cap=bool(meta["hit_cap"]), seconds=float("nan"),
                   source="file", bound_check=float(B))


# ---------------------------------------------------------------- policies
def make_policy(name, pl, tab_of):
    if name in ("p00", "p10", "p01", "p11"):
        return R.Perturb(pl, tab_of(name[1:]), EPS_SAFE)
    if name in ("r00", "r10", "r01", "r11"):
        return R.Perturb(pl, tab_of(name[1:]), EPS_RISK)
    if name == "plain":
        return R.Perturb(pl, tab_of("11"), 0.0)
    if name == "current":
        return R.Perturb(pl, tab_of("11"), EPS_SAFE, current=True)
    if name == "reopt":
        return R.Reopt(pl, EPS_SAFE)
    if name.startswith("lex_"):
        _, d, sign = name.split("_")
        return R.Lex(pl, tab_of("11"), float(d), 1 if sign == "safe" else -1)
    if name.startswith("fleet_"):
        return R.Fleet(pl, tab_of("11"), float(name.split("_")[1]))
    raise ValueError(name)


def price_flags_of(policies, bounds_all):
    if bounds_all:
        return list(PRICE_ORDER)
    need = set()
    for pol in policies:
        need.add(flags_of(pol) if not pol.startswith(("lex_", "fleet_", "plain", "current", "reopt")) else "11")
    return [f for f in PRICE_ORDER if f in need]


# ---------------------------------------------------------------- statistics
def stats_of(out, S, pol):
    """Summary arrays of one policy (kind = village type, in TYPES order)."""
    n, T = S.n, S.common.T
    kidx = np.array([TYPES.index(k) for k in S.kinds])
    vc, sh, got = out["vcost"], out["short"].astype(float), out["got"]
    d = {}
    d["cost__" + pol] = out["cost"]
    d["trips__" + pol] = out["trips_first"]
    d["vk__" + pol] = np.array([vc[:, kidx == k].sum(1).mean() if np.any(kidx == k) else np.nan for k in range(3)])
    d["sk__" + pol] = np.array([sh[:, kidx == k].mean() if np.any(kidx == k) else np.nan for k in range(3)])
    d["s3__" + pol] = np.array([(sh[:, kidx == k] >= 3).mean() if np.any(kidx == k) else np.nan for k in range(3)])
    d["nd__" + pol] = np.array([(got[:, kidx == k] == 0).mean() if np.any(kidx == k) else np.nan for k in range(3)])
    tot = vc.sum(1)
    ok = tot > 0
    d["ws__" + pol] = np.array((vc.max(1)[ok] / tot[ok]).mean() if ok.any() else np.nan)
    d["wn__" + pol] = np.array(int(ok.sum()))
    d["ms__" + pol] = np.array(sh.max(1).mean())
    d["cd__" + pol] = out["cut"].mean(0)
    d["lost__" + pol] = np.array(out["lost"].mean())
    return d


def cmp_of(out_a, out_b):
    """Day-0 and path-day comparisons of two policies on the same paths."""
    A, B = out_a["acts"], out_b["acts"]
    diff = (A != B)
    return dict(day0=bool(np.any(diff[:, 0, :])), any=bool(np.any(diff)),
                pathdays=float(np.mean(np.any(diff, axis=2))))


# ---------------------------------------------------------------- job
def run_job(task):
    """All jobs of one task (jobs sharing their graphs), run in this process. Returns a list of (name, seconds, skipped)."""
    items, work, paths_over, bounds, prices_dir = task
    results = []
    for run, job in items:
        t0 = time.perf_counter()
        path = job_file(work, run, job["name"])
        if os.path.exists(path):
            results.append((job["name"], 0.0, True))
            continue
        P = paths_over or job["P"]
        S = build_setting(job["kw"])
        pl = planner_of(S)
        T, n = S.common.T, S.n
        U = paths_of(n, T, P)
        prices, price_secs = {}, {}
        for f in price_flags_of(job["policies"], bounds == "all"):
            zc, lf = FLAGS[f]
            if f == "11" and job["prices"]:
                continue                                   # exact prices of run_confirm, loaded below
            t1 = time.perf_counter()
            x, meta = R.price(pl, zc, lf)
            price_secs[f] = time.perf_counter() - t1
            prices[f] = (x, dict(best=float(meta["best"]), upper=float(meta["upper"]), gap=float(meta["gap"]),
                                 converged=bool(meta["converged"]), hit_cap=bool(meta["hit_cap"]),
                                 seconds=price_secs[f], source="computed"))
        if job["prices"]:
            prices["11"] = load_file_prices(pl, os.path.join(prices_dir, "prices_%s.npz" % job["prices"]))
        tabs = {}

        def tab_of(f):
            if f not in tabs:
                zc, lf = FLAGS[f]
                tabs[f] = R.Tables(pl, zc, lf, prices[f][0])
            return tabs[f]

        outs, secs, acts_store = {}, {}, {}
        for pol in job["policies"]:
            t1 = time.perf_counter()
            obj = make_policy(pol, pl, tab_of)
            out = R.run(S, obj, U)
            secs[pol] = time.perf_counter() - t1
            outs[pol] = out
        arrays = {}
        for pol, out in outs.items():
            arrays.update(stats_of(out, S, pol))
            arrays["sec__" + pol] = np.array(secs[pol])
        if "lex_1e-06_safe" in outs and "lex_1e-06_risky" in outs:
            c = cmp_of(outs["lex_1e-06_safe"], outs["lex_1e-06_risky"])
            arrays["cmp_lex1e-06_day0"] = np.array(c["day0"])
            arrays["cmp_lex1e-06_any"] = np.array(c["any"])
            arrays["cmp_lex1e-06_pathdays"] = np.array(c["pathdays"])
        for f, (x, m) in prices.items():
            arrays["bound_" + f] = np.array(m["best"])
            arrays["gap_" + f] = np.array(m["gap"])
            arrays["upper_" + f] = np.array(m["upper"])
        price_meta = {f: {k: v for k, v in m.items()} for f, (x, m) in prices.items()}
        meta = dict(name=job["name"], run=run, kw=job["kw"], prices_file=job["prices"], policies=job["policies"],
                    paths=P, rev_seed=int(REV_SEED), n=n, T=T, kinds=S.kinds, vtype=S.vtype,
                    price_meta=price_meta, bounds=bounds, seconds=time.perf_counter() - t0,
                    price_seconds=price_secs,
                    params=dict(M=S.common.M, K=S.common.K, F0=S.common.F0, F=S.common.F, l=list(S.common.l),
                                b=list(S.common.b), u=S.common.u, v=S.common.v, c0=S.common.c0,
                                types={lab: dict(kind=lab.split("|")[0], a=list(S.tparams[lab].a),
                                                 g=list(S.tparams[lab].g), init=list(S.tparams[lab].init))
                                       for lab in sorted(set(S.vtype))}))
        arrays["meta"] = np.array(json.dumps(meta, default=float))
        tmp = path + ".tmp.npz"
        np.savez(tmp, **arrays)
        os.replace(tmp, path)
        results.append((job["name"], time.perf_counter() - t0, False))
    return results


PACK_DIR = "large_parts"
PACK_FILE = "revision.npz"


def pack(work, out_dir, items):
    """Writes out_dir/large_parts/revision.npz from the job files. Keys: <job>__<policy> = per-path costs (float32 if the
    round trip is exact to 1e-6 relative, else float64); <job>__day1__<policy> = first-day trips by village kind (int8).
    The first-day trips must be the same on every path, otherwise the function raises."""
    arrays, missing = {}, []
    n32 = n64 = 0
    for run, job in items:
        path = job_file(work, run, job["name"])
        if not os.path.exists(path):
            missing.append(job["name"])
            continue
        z = np.load(path, allow_pickle=False)
        for pol in job["policies"]:
            for key in ("cost__" + pol, "trips__" + pol):
                if key not in z.files:
                    raise KeyError("%s: no %s in %s" % (job["name"], key, path))
            c = np.asarray(z["cost__" + pol], dtype=float)
            c32 = c.astype(np.float32)
            if np.all(np.abs(c32 - c) <= 1e-6 * np.abs(c)):
                arrays["%s__%s" % (job["name"], pol)] = c32
                n32 += 1
            else:
                arrays["%s__%s" % (job["name"], pol)] = c
                n64 += 1
            tr = np.asarray(z["trips__" + pol])
            if not np.all(tr == tr[0]):
                raise RuntimeError("first-day trips differ between paths: %s %s" % (job["name"], pol))
            if np.any(np.abs(tr[0]) > 127):
                raise RuntimeError("first-day trips do not fit in int8: %s %s" % (job["name"], pol))
            arrays["%s__day1__%s" % (job["name"], pol)] = tr[0].astype(np.int8)
    os.makedirs(os.path.join(out_dir, PACK_DIR), exist_ok=True)
    path = os.path.join(out_dir, PACK_DIR, PACK_FILE)
    tmp = path + ".tmp.npz"
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)
    print("missing jobs %d%s" % (len(missing), (": " + ", ".join(missing)) if missing else ""), flush=True)
    print("arrays %d (float32 %d, float64 %d)" % (len(arrays), n32, n64), flush=True)
    print("packed file %s, size %.2f MB" % (os.path.abspath(path), os.path.getsize(path) / 1e6), flush=True)
    return path


def make_tasks(items, work, paths_over, bounds, prices_dir, chunk=8):
    """Groups of jobs with the same graphs, in chunks of at most `chunk` jobs (a task runs in one process)."""
    keyed = []
    for run, job in items:
        if os.path.exists(job_file(work, run, job["name"])):
            keyed.append((run, job, None))
            continue
        gk, _ = group_key(job["kw"])
        keyed.append((run, job, (run, gk)))
    tasks, cur, cur_key = [], [], None
    for run, job, gk in keyed:
        if gk is None:
            tasks.append(([(run, job)], work, paths_over, bounds, prices_dir))
            continue
        if gk != cur_key or len(cur) >= chunk:
            if cur:
                tasks.append((cur, work, paths_over, bounds, prices_dir))
            cur, cur_key = [], gk
        cur.append((run, job))
    if cur:
        tasks.append((cur, work, paths_over, bounds, prices_dir))
    return tasks


def select(items, parts, first):
    out = []
    for run in RUN_ORDER:
        if parts and run not in parts:
            continue
        sel = [(r, j) for r, j in items if r == run]
        if first:
            sel = sel[:first]
        out.extend(sel)
    return out


# ---------------------------------------------------------------- report
def load_job(work, run, name):
    path = job_file(work, run, name)
    if not os.path.exists(path):
        return None
    z = np.load(path, allow_pickle=False)
    d = {k: z[k] for k in z.files}
    d["meta"] = json.loads(str(d["meta"]))
    return d


def report(work, out_dir, items, bounds_label):
    loaded = {}
    missing = []
    for run, job in items:
        d = load_job(work, run, job["name"])
        if d is None:
            missing.append(job["name"])
        loaded[(run, job["name"])] = d
    lines = []
    w = lines.append

    def get(run, name, pol):
        d = loaded.get((run, name))
        if d is None or ("cost__" + pol) not in d:
            return None
        return d["cost__" + pol]

    def name_of(run, kw, tag=""):
        return "%s__%s" % (run, label_of(kw, tag))

    w("Revision of the manuscript: results of the runs of REVISION.md")
    w("Written by run_revision.py --report. Standard errors from revision.boot (2,000 draws of path indices, one draw for all"
      " cases). A difference is clear when it is beyond %.1f standard errors. Results against the expectations of the plan are"
      " reported as they are." % TEST_SE)
    w("Bounds: %s" % bounds_label)
    w("Missing jobs: %d%s" % (len(missing), (" (" + ", ".join(missing[:12]) + (" ..." if len(missing) > 12 else "") + ")")
                              if missing else ""))
    w("")
    w("== Settings")
    w("Path seed SEED + 11 (REV_SEED = %d); 2,000 uniform sets drawn once per village count, a job with P paths uses the first P."
      % REV_SEED)
    w("Policies per run: " + "; ".join("%s: %s" % (r, ", ".join(RUN_POLICIES[r])) for r in RUN_ORDER))
    w("R2 uses the exact prices of run_confirm for 11 (bound rechecked); R3 starts: 40 random starts, 20 with M = 2 and 20"
      " with M = 3; R4b: 60 Latin hypercube draws (8 dimensions, M = 2..5, K = 3..9).")
    w("")

    tests = []

    def boot_block(title, pairs, names):
        """pairs: list of (A, B) path-aligned arrays; names: case names. Returns (mean, se, per-case)."""
        if not pairs or any(a is None or b is None for a, b in pairs):
            w("%s: not computable (missing jobs)" % title)
            tests.append((title, None))
            return None
        m, se, per = R.boot(pairs)
        z = m / se if se > 0 else float("inf")
        verdict = ("clearly positive (saving)" if z > TEST_SE else "clearly negative (cost)" if z < -TEST_SE
                   else "no clear difference")
        w("%s: mean saving %+.3f%%, standard error %.3f%% (z = %+.2f), cases %d, %s"
          % (title, 100 * m, 100 * se, z, len(pairs), verdict))
        w("   per case: " + ", ".join("%s %+.2f%%" % (n_, 100 * p) for n_, p in zip(names, per)))
        tests.append((title, (m, se, z, verdict)))
        return m, se, per

    # the cases by run
    r1_cases = [(j["name"], j["kw"]) for r, j in items if r == "R1"]
    r1_n10 = [(nm, kw) for nm, kw in r1_cases if kw["n"] == 10 and kw.get("M") in (2, 3)]
    w("== Tests")
    # Test 1-3
    n_ = [nm for nm, _ in r1_n10]
    a = [(get("R1", nm, "p10"), get("R1", nm, "p00")) for nm in n_]
    w("Test 1: trucks alone (saving of 10 against 00, eight cases n = 10, M = 2 and 3)")
    boot_block("  Test 1", a, n_)
    b = [(get("R1", nm, "p01"), get("R1", nm, "p00")) for nm in n_]
    w("Test 2: drones alone (saving of 01 against 00)")
    boot_block("  Test 2", b, n_)
    best = []
    for nm in n_:
        x10, x01 = get("R1", nm, "p10"), get("R1", nm, "p01")
        if x10 is None or x01 is None:
            best.append((None, None))
        else:
            best.append((get("R1", nm, "p11"), x10 if x10.mean() <= x01.mean() else x01))
    w("Test 3: both charges (11) against the better single charge of each case")
    boot_block("  Test 3", best, n_)
    # Test 4
    lex_cases = [(j["name"], j) for r, j in items if r == "R2"]
    names2 = [nm for nm, _ in lex_cases]
    pairs4 = [(get("R2", nm, "lex_1e-06_safe"), get("R2", nm, "lex_1e-06_risky")) for nm in names2]
    w("Test 4: exact tie-break, lex(1e-6) safe against risky over the 96 mix cases")
    boot_block("  Test 4 (all 96)", pairs4, names2)
    sub = []
    for nm in names2:
        d = loaded.get(("R2", nm))
        if d is not None and bool(d["cmp_lex1e-06_day0"]):
            sub.append(nm)
    pairs4s = [(get("R2", nm, "lex_1e-06_safe"), get("R2", nm, "lex_1e-06_risky")) for nm in sub]
    w("   cases where the two differ on the first day: %d of %d" % (len(sub), len(names2)))
    if sub:
        boot_block("  Test 4 (cases differing on day 0)", pairs4s, sub)
    # Test 5
    r3 = [(j["name"], j) for r, j in items if r == "R3"]
    names3 = [nm for nm, _ in r3]
    pairs5 = [(get("R3", nm, "lex_1e-06_safe"), get("R3", nm, "lex_1e-06_risky")) for nm in names3]
    d0 = [bool(loaded[("R3", nm)]["cmp_lex1e-06_day0"]) for nm in names3 if loaded.get(("R3", nm))]
    anyd = [bool(loaded[("R3", nm)]["cmp_lex1e-06_any"]) for nm in names3 if loaded.get(("R3", nm))]
    w("Test 5: different starts, lex(1e-6) safe against risky over the 40 cases")
    boot_block("  Test 5", pairs5, names3)
    if d0:
        w("   share of cases differing on the first day: %.3f (%d of %d); on some day of some path: %.3f (%d of %d)"
          % (np.mean(d0), sum(d0), len(d0), np.mean(anyd), sum(anyd), len(anyd)))
    # Test 6
    pairs6 = [(get("R3", nm, "p11"), get("R3", nm, "p00")) for nm in names3]
    w("Test 6: charges with different starts, 11 against 00 over the 40 cases")
    boot_block("  Test 6", pairs6, names3)
    # Test 7 (R4b)
    r4b = [(j["name"], j) for r, j in items if r == "R4b"]
    names4 = [nm for nm, _ in r4b]
    w("Test 7: R4b, jointly varied (60 draws)")
    p7a = [(get("R4b", nm, "p11"), get("R4b", nm, "p00")) for nm in names4]
    p7b = [(get("R4b", nm, "p11"), get("R4b", nm, "r11")) for nm in names4]
    ra = boot_block("  Test 7 11 against 00", p7a, names4)
    rb = boot_block("  Test 7 safe against risky", p7b, names4)
    if ra is not None:
        w("   share of draws with a positive saving of 11 against 00: %.3f" % np.mean(ra[2] > 0))
    if rb is not None:
        w("   share of draws with a positive saving of safe against risky: %.3f" % np.mean(rb[2] > 0))
    if ra is not None and rb is not None:
        from scipy.stats import spearmanr
        inputs = {"storm drone loss l": lambda m: m["params"]["l"][1],
                  "arrivals x": lambda m: m["kw"].get("g_mult", 1),
                  "food x": lambda m: m["kw"].get("food_mult", 1),
                  "drones K": lambda m: m["params"]["K"],
                  "v": lambda m: m["params"]["v"],
                  "a(1) x": lambda m: m["kw"].get("a1_mult", 1),
                  "b x": lambda m: m["kw"].get("b_mult", 1),
                  "trucks M": lambda m: m["params"]["M"]}
        w("   rank correlation (Spearman) of the per-draw saving with each input:")
        for lab_in, fn in inputs.items():
            xs = [fn(loaded[("R4b", nm)]["meta"]) for nm in names4]
            r1_ = spearmanr(xs, ra[2])
            r2_ = spearmanr(xs, rb[2])
            w("     %-18s 11 vs 00: rho %+.3f (p %.3f); safe vs risky: rho %+.3f (p %.3f)"
              % (lab_in, r1_[0], r1_[1], r2_[0], r2_[1]))
    # Test 8
    r5 = [(j["name"], j) for r, j in items if r == "R5"]
    names5 = [nm for nm, _ in r5]
    p8a = [(get("R5", nm, "p11"), get("R5", nm, "p00")) for nm in names5]
    w("Test 8: small consumption c0 = 1/9 (R5) against c0 = 0 (R1 at M = 3; R4a reference for safe against risky)")
    boot_block("  Test 8 11 against 00, c0 = 1/9", p8a, names5)
    r1_m3 = [nm for nm, kw in r1_cases if kw["n"] == 10 and kw.get("M") == 3]
    p8c = [(get("R1", nm, "p11"), get("R1", nm, "p00")) for nm in r1_m3]
    boot_block("  Test 8 11 against 00, c0 = 0 (four data cases, M = 3)", p8c, r1_m3)
    p8b = [(get("R5", nm, "p11"), get("R5", nm, "r11")) for nm in names5]
    boot_block("  Test 8 safe against risky, c0 = 1/9", p8b, names5)
    ref_name = "R4a__" + label_of(dict(n=10, variant="data", M=3))
    p8d = [(get("R4a", ref_name, "p11"), get("R4a", ref_name, "r11"))]
    boot_block("  Test 8 safe against risky, c0 = 0 (reference case only)", p8d, [ref_name])
    # Test 9: R7a (current, safe; 2,000 paths) and R7b (reopt; 200 paths) share the case labels
    r7a_names = [j["name"] for r, j in items if r == "R7a"]
    lab7 = [nm.split("__", 1)[1] for nm in r7a_names]
    p9a = [(get("R7a", "R7a__" + lb, "current"), get("R7a", "R7a__" + lb, "p11")) for lb in lab7]
    p9b = []
    for lb in lab7:
        rb_ = get("R7b", "R7b__" + lb, "reopt")
        sa_ = get("R7a", "R7a__" + lb, "p11")
        p9b.append((None if rb_ is None else rb_[:200], None if sa_ is None else sa_[:200]))
    w("Test 9: other price policies against 11 safe (current: 2,000 paths; reopt: 200 paths, against safe on the same 200)")
    boot_block("  Test 9 current against 11", p9a, lab7)
    boot_block("  Test 9 reopt against 11 (200 paths)", p9b, lab7)
    # Test 10
    p10a = [(get("R2", nm, "fleet_1e-06"), get("R2", nm, "lex_1e-06_safe")) for nm in names2]
    p10b = [(get("R2", nm, "fleet_0.01"), get("R2", nm, "lex_0.01_safe")) for nm in names2]
    w("Test 10: fleet against lex (safe), over the 96 mix cases")
    boot_block("  Test 10 fleet(1e-6) against lex(1e-6) safe", p10a, names2)
    boot_block("  Test 10 fleet(1e-2) against lex(1e-2) safe", p10b, names2)
    w("")
    w("Test 11 (two-day example with exact numbers) is not part of these runs and is not reported here.")
    w("")

    # per run tables
    w("== Tables per run (mean cost, standard error, bound of the price problem used, gap of the price search)")
    csv_rows = []
    for run in RUN_ORDER:
        w("-- %s" % run)
        for r, job in items:
            if r != run:
                continue
            d = loaded.get((run, job["name"]))
            kw = job["kw"]
            if d is None:
                w("   %s: missing" % job["name"])
                continue
            seq = []
            for pol in job["policies"]:
                c = d["cost__" + pol]
                se = c.std(ddof=1) / np.sqrt(len(c))
                fl = flags_of(pol)
                bound = float(d["bound_" + fl]) if "bound_" + fl in d else np.nan
                gap = float(d["gap_" + fl]) if "gap_" + fl in d else np.nan
                seq.append("%s %.4f(%.4f)" % (pol, c.mean(), se))
                vk = d["vk__" + pol]
                csv_rows.append(dict(
                    run=run, case=job["name"], n=kw["n"], variant=kw.get("variant", "data"), M=d["meta"]["params"]["M"],
                    K=d["meta"]["params"]["K"], mix=("-".join(str(v) for v in kw["mix"]) if kw.get("mix") else ""),
                    c0=kw.get("c0", 0.0), l=d["meta"]["params"]["l"][1], g_mult=kw.get("g_mult", 1),
                    food_mult=kw.get("food_mult", 1), a1_mult=kw.get("a1_mult", 1), b_mult=kw.get("b_mult", 1),
                    v=d["meta"]["params"]["v"], policy=pol, paths=len(c), mean=c.mean(), se=se, price_flags=fl,
                    bound=bound, price_gap=gap, cost_over_bound=(c.mean() - bound) / c.mean(),
                    vcost_safe=vk[0], vcost_exposed=vk[1], vcost_refuge=vk[2],
                    short_safe=d["sk__" + pol][0], short_exposed=d["sk__" + pol][1], short_refuge=d["sk__" + pol][2],
                    short3_safe=d["s3__" + pol][0], short3_exposed=d["s3__" + pol][1], short3_refuge=d["s3__" + pol][2],
                    nodeliv_safe=d["nd__" + pol][0], nodeliv_exposed=d["nd__" + pol][1],
                    nodeliv_refuge=d["nd__" + pol][2], worst_village_share=float(d["ws__" + pol]),
                    mean_max_short=float(d["ms__" + pol]), lost_drones=float(d["lost__" + pol]),
                    trips_first_safe=float(d["trips__" + pol][:, 0].mean()),
                    trips_first_exposed=float(d["trips__" + pol][:, 1].mean()),
                    trips_first_refuge=float(d["trips__" + pol][:, 2].mean()), seconds=float(d["sec__" + pol])))
            bb = " ".join("%s %s" % (f, ("%.4f" % float(d["bound_" + f])) if "bound_" + f in d else "-")
                          for f in ("00", "10", "01", "11"))
            w("   %s: %s | bounds %s" % (job["name"], "; ".join(seq), bb))
    w("")
    w("== Price problems not reaching the gap 1e-5 (exact prices) or 1e-3 (none expected)")
    for (run, name), d in loaded.items():
        if d is None:
            continue
        for f, m in d["meta"]["price_meta"].items():
            if not m.get("converged", True):
                w("   %s %s: gap %.2e" % (run, name, m["gap"]))
    w("")
    w("== Equity measures (mean over paths; by village kind safe / exposed / refuge)")
    w("   columns: hunger cost by kind, mean longest shortage, share of villages with shortage >= 3 days, no-delivery share,"
      " share of hunger cost borne by the worst village, mean of the longest shortage over villages")
    w("   (the per-run detail is in %s)" % REPORT_CSV)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, REPORT_CSV), "w", newline="") as f:
        if csv_rows:
            wr = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            wr.writeheader()
            wr.writerows(csv_rows)
    with open(os.path.join(out_dir, REPORT_TXT), "w") as f:
        f.write("\n".join(lines) + "\n")
    return tests, missing


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--work", required=True, help="work folder for the job files")
    ap.add_argument("--prices", default=None, help="folder of prices_<case>.npz of run_confirm (R2)")
    ap.add_argument("--procs", type=int, default=3)
    ap.add_argument("--part", action="append", default=None, help="run to execute (R1, R2, R3, R4a, R4b, R5, R7a, R7b)")
    ap.add_argument("--first", type=int, default=0, help="only the first N jobs of each selected run")
    ap.add_argument("--paths", type=int, default=None, help="paths of every job (trial)")
    ap.add_argument("--bounds", choices=("all", "needed"), default="all",
                    help="all: the four price problems in every job; needed: only those the policies use")
    ap.add_argument("--list", action="store_true", help="list the jobs and exit")
    ap.add_argument("--report", action="store_true", help="read the jobs and write the report")
    ap.add_argument("--pack", action="store_true",
                    help="read the jobs and write large_parts/revision.npz under --out (costs and first-day trips)")
    ap.add_argument("--out", default=os.path.join(HERE, "..", "results"), help="folder of the report")
    a = ap.parse_args()
    os.makedirs(a.work, exist_ok=True)
    items = jobs_all()
    if a.list:
        for run, j in items:
            print(run, j["name"], j["P"], ",".join(j["policies"]), j["prices"] or "")
        print("jobs", len(items))
        return
    if a.pack:
        pack(a.work, a.out, items)
        return
    if a.report:
        tests, missing = report(a.work, a.out, items, "all four price problems" if a.bounds == "all" else "needed only")
        print("report written to", os.path.abspath(a.out), "missing jobs", len(missing), flush=True)
        for t, r in tests:
            print(t, r, flush=True)
        return
    if a.prices is None or not os.path.isdir(a.prices):
        raise SystemExit("--prices <folder> is required (run_confirm prices)")
    sel = select(items, a.part, a.first)
    tasks = make_tasks(sel, a.work, a.paths, a.bounds, os.path.abspath(a.prices))
    print("jobs selected %d, tasks %d, paths override %s, bounds %s" % (len(sel), len(tasks), a.paths, a.bounds),
          flush=True)
    t0 = time.perf_counter()
    done = 0
    with Pool(a.procs) as pool:
        for res in pool.imap_unordered(run_job, tasks):
            for name, secs, skipped in res:
                done += 1
                print("%4d done %-60s %8.1f s%s  (elapsed %.1f min)"
                      % (done, name, secs, " (skipped)" if skipped else "", (time.perf_counter() - t0) / 60), flush=True)
    print("finished %d jobs in %.1f min" % (done, (time.perf_counter() - t0) / 60), flush=True)


if __name__ == "__main__":
    main()
