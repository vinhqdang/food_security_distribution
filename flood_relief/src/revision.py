"""Engine of the revision (REVISION.md, section "Engine").

Village types are labels "<kind>|R,N,S,H": kind is safe, exposed or refuge (the road and headcount parameters of the
kind) and (R, N, S, H) the start state of the type. Every village starts in its own type's state. A village type has
its own graph (village.VillageGraph of the type's Params); the planner is large.Planner with one graph per label.

Prices: price(pl, zc, lf) maximises the Markov bound of the start state with charges for cut-off trucks (zc) and lost
drones (lf) (the procedure of exact_prices.exact_planner, generalised to the flags). Tables(pl, zc, lf, x) holds the
continuation costs of the fixed prices x for every label, layer and water, the chance that a truck is cut off
tomorrow (ocut) and the current prices.

Policies (subclasses of large.CasePolicy, so observe() and the node tracking are the same):
  Perturb(pl, tab, eps, current)  minimise cost + eps * ocut over joint actions (fleet.knap);
  Lex(pl, tab, delta, sign)       minimise sign * sum of ocut over joint actions with cost <= minimum + delta (exact);
  Reopt(pl, eps)                  prices re-maximised from the actual state on every decision, then cost + eps * ocut;
  RuleD(pl, h, x)                 run_urgent_rule.UrgentPolicy with priority by kind.

run(S, pol, U): the simulator of large.simulate with the type starts, the small consumption draw and the outputs of
the revision. draws(seed, P, T, n): the uniforms of large.uniforms plus the consumption uniforms, drawn last.
boot(pairs): saving 1 - mean(A) / mean(B) averaged over cases, bootstrap over path indices.

Usage (from the src directory):
  python revision.py --check     # checks (a) to (d) and timings; prints everything, raises AssertionError on failure
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse                                          # noqa: E402
import sys                                               # noqa: E402
import time                                              # noqa: E402
from itertools import product                            # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np                                       # noqa: E402
from numba import njit                                   # noqa: E402

import exact_prices as EP                                # noqa: E402
import fleet as FL                                       # noqa: E402
import large as LG                                       # noqa: E402
import run_data_cases as RD                              # noqa: E402
import run_urgent_rule as RU                             # noqa: E402
from large import LOAD, TYPES, Hier, Planner, type_counts  # noqa: E402
from model import CAP, NX, Params, draw_water, eat, enum_village_draw, hunger_cost, kernel, rn_trans, xidx  # noqa: E402
from run_large import RESULTS, SEED                      # noqa: E402
from village import VillageGraph                         # noqa: E402

REV_SEED = SEED + 11                                     # path seed of the revision (not used before)
ACT_T = np.array([0, 1, 1, 0], dtype=np.int64)
ACT_D = np.array([0, 0, 0, 1], dtype=np.int64)
LOADA = np.array(LOAD, dtype=np.int64)
INF = np.inf


# ---------------------------------------------------------------- settings
class RevSetting:
    """A case: common parameters, Params per village type label, the label of every village. n = len(vtype).
    kinds: safe / exposed / refuge of every village (taken from the labels when not given)."""

    def __init__(self, name, common, tparams, vtype, kinds=None):
        self.name, self.common, self.tparams, self.vtype = name, common, tparams, list(vtype)
        self.n = len(self.vtype)
        self.kinds = list(kinds) if kinds is not None else [lab.split("|")[0] for lab in self.vtype]
        assert len(self.kinds) == self.n
        assert all(lab in tparams for lab in self.vtype)
        assert all(tp.c0 == common.c0 for tp in tparams.values()), "c0 differs between common and types"
        assert all(tp.check_monotone() for tp in tparams.values()), "a type's parameters are not monotone"


def label_of(kind, start):
    return "%s|%d,%d,%d,%d" % ((kind,) + tuple(int(s) for s in start))


def data_case(n, variant="data", M=None, K=None, l=None, g_mult=1, food_mult=1, a1_mult=1, b_mult=1, u=None, v=None,
              c0=0.0, starts=None, mix=None):
    """Setting of run_data_cases.data_setting(n, variant) with the changes of REVISION.md.

    l: storm drone loss, l = (0.001, l). g_mult: headcount rates g * g_mult capped at 1. food_mult: F0 and F times
    food_mult, rounded. a1_mult: a(1) * a1_mult, and b * b_mult, both capped so that a(w) <= 1 - b(w). M, K: trucks and
    drones. c0: small consumption. starts: (R, N, S, H) of every village (default: the common start (1, 0, 1, 0)).
    mix: (safe, exposed, refuge) counts (default: as in large.make_setting)."""
    base = RD.data_setting(n, variant)
    com = base.common
    if mix is None:
        counts = type_counts(n)
        mix = (counts["safe"], counts["exposed"], counts["refuge"])
    kinds = [t for t, c in zip(TYPES, mix) for _ in range(c)]
    assert len(kinds) == n, (mix, n)
    starts = [tuple(com.init)] * n if starts is None else [tuple(int(s) for s in st) for st in starts]
    assert len(starts) == n
    b_old = com.b
    b_new = tuple(min(bw * b_mult, 1.0 - min(base.tparams[t].a[w] for t in TYPES)) for w, bw in enumerate(b_old))
    a_new = {t: (base.tparams[t].a[0], min(base.tparams[t].a[1] * a1_mult, 1.0 - b_new[1])) for t in TYPES}
    g_new = {t: tuple(min(1.0, gw * g_mult) for gw in base.tparams[t].g) for t in TYPES}
    common = com.with_(M=com.M if M is None else int(M), K=com.K if K is None else int(K),
                       F0=int(round(com.F0 * food_mult)), F=int(round(com.F * food_mult)),
                       l=com.l if l is None else (com.l[0], float(l)), b=b_new,
                       u=com.u if u is None else u, v=com.v if v is None else v, c0=float(c0))
    tparams, vtype = {}, []
    for kind, st in zip(kinds, starts):
        lab = label_of(kind, st)
        if lab not in tparams:
            tparams[lab] = common.with_(a=a_new[kind], g=g_new[kind], init=st, label=lab)
        vtype.append(lab)
    name = "%s_n%d_M%d_K%d_l%s_g%s_f%s_a%s_b%s_c%s_mix%d-%d-%d%s" % (
        variant, n, common.M, common.K, "%g" % common.l[1], "%g" % g_mult, "%g" % food_mult, "%g" % a1_mult,
        "%g" % b_mult, "%g" % c0, mix[0], mix[1], mix[2], "" if starts is None else "_starts")
    return RevSetting(name, common, tparams, vtype, kinds)


def planner(S):
    """Planner with one true graph per village type label."""
    graphs = {("true", lab): VillageGraph(S.tparams[lab], "true") for lab in set(S.vtype)}
    return Planner(S.common, S.n, graphs, S.vtype)


def ocut_arrays(pl):
    """ocut[(label, t)]: per option of layer t, isTruck * P(the truck is cut off next period) (0 in the last layer).
    Same computation as fleet.FleetTables (ocut)."""
    out = {}
    T = pl.T
    for lab in set(pl.vtype):
        g = pl.graphs[("true", lab)]
        for t in range(T):
            L = g.layers[t]
            no = len(L.opt_act)
            if t < T - 1:
                nZn = g.layers[t + 1].nZ
                out[(lab, t)] = np.asarray(L.opt_isTruck, float) * np.bincount(
                    np.asarray(L.e_opt, dtype=int), weights=np.asarray(L.e_w, float) * nZn[np.asarray(L.e_child, dtype=int)],
                    minlength=no)
            else:
                out[(lab, t)] = np.zeros(no)
    return out


def ocut_water_arrays(pl):
    """ocutw[(label, t)]: (options, 2) array, column w2 = isTruck * sum of e_w * nZ_next over the option's edges whose
    child has water w2. Its row sums are ocut_arrays. Dividing column w2 by P(w2 | W) gives p_i(w2), the chance that
    the truck is cut off tomorrow given tomorrow's water w2 (edge weights include the water transition)."""
    out = {}
    T = pl.T
    for lab in set(pl.vtype):
        g = pl.graphs[("true", lab)]
        for t in range(T):
            L = g.layers[t]
            no = len(L.opt_act)
            res = np.zeros((no, 2))
            if t < T - 1:
                nZn = g.layers[t + 1].nZ
                e_opt = np.asarray(L.e_opt, dtype=int)
                e_child = np.asarray(L.e_child, dtype=int)
                e_w2 = np.asarray(g.layers[t + 1].nw, dtype=int)[e_child]
                val = np.asarray(L.e_w, float) * nZn[e_child]
                for w2 in (0, 1):
                    res[:, w2] = np.asarray(L.opt_isTruck, float) * np.bincount(
                        e_opt, weights=val * (e_w2 == w2), minlength=no)
            out[(lab, t)] = res
    return out


# ---------------------------------------------------------------- prices
def price(pl, zc, lf, tol=EP.EXACT_TOL):
    """Prices of the Markov bound of the start state with charges zc (cut-off trucks) and lf (lost drones).
    The procedure of exact_prices.exact_planner: warm start from Planner.base_prices (relative gap 1e-3), maximise to
    relative gap tol, then the polish loop at the primal points of the cut LP. Returns (x, meta): x packed as
    (mu, nu, eta) of shape (3, T, 2) flattened, meta.best the bound at x, meta.gap the certified relative gap."""
    t0 = time.perf_counter()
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
                warm_gap=float(warm["gap"]), hit_cap=bool(np.any(best_x >= pl.cap - 1e-6)),
                seconds=time.perf_counter() - t0)
    return best_x, meta


class Tables:
    """Option costs of fixed prices x (packed as in price) for every label, layer and water, and the current prices.

    f[(label, t, W)]: continuation costs of the options of layer t (no current charges), as open_points.price_table.
    ocut[(label, t)]: see ocut_arrays. mu, nu, eta: arrays (T, 2) of the current prices by water."""

    def __init__(self, pl, zc, lf, x):
        T = pl.T
        x3 = np.asarray(x, dtype=float).reshape(3, T, 2)
        self.zc, self.lf = zc, lf
        self.mu, self.nu, self.eta = x3[0].copy(), x3[1].copy(), x3[2].copy()
        self.ocut = ocut_arrays(pl)
        self.ocutw = ocut_water_arrays(pl)
        self.f = {}
        for lab in sorted(set(pl.vtype)):
            lays = {lab: pl.lay("true", lab)}
            for t in range(T):
                for W in (0, 1):
                    hier = Hier(T, t, W, pl.Pw, "markov")
                    roots = {lab: np.zeros(lays[lab].lay[t].nn)}
                    _, _, store = LG.evaluate(lays, roots, hier, x3[:, t:, :].reshape(-1), np.zeros(T - t), 0.0,
                                              pl.p.M, zc, lf, grad=False)
                    self.f[(lab, t, W)] = np.array(store[lab][0][0][:, 0], dtype=float)


# ---------------------------------------------------------------- joint choice helpers
def pack(rows):
    """rows: per village (actions, costs, p). Returns C, PS, A (n, 4) and cnt (n,) as fleet.knap takes them."""
    n = len(rows)
    C = np.zeros((n, 4))
    PS = np.zeros((n, 4))
    A = np.zeros((n, 4), dtype=np.int64)
    cnt = np.zeros(n, dtype=np.int64)
    for i, (acts, costs, ps) in enumerate(rows):
        k = len(acts)
        A[i, :k] = acts
        C[i, :k] = costs
        PS[i, :k] = ps
        cnt[i] = k
    return C, PS, A, cnt


def joint_knap(rows, Mav, Kav, D):
    C, _, A, cnt = pack(rows)
    return [int(k) for k in FL.knap(C, A, cnt, int(Mav), int(Kav), int(D))]


@njit(cache=False)
def suffix_table(C, dt, dd, dq, cnt, n, Mv, Kv, Dv):
    """V[i, m, k, d]: least cost of villages i.. with m trucks, k drones and d food left (inf if infeasible)."""
    V = np.full((n + 1, Mv + 1, Kv + 1, Dv + 1), np.inf)
    for m in range(Mv + 1):
        for k in range(Kv + 1):
            for d in range(Dv + 1):
                V[n, m, k, d] = 0.0
    for i in range(n - 1, -1, -1):
        for m in range(Mv + 1):
            for k in range(Kv + 1):
                for d in range(Dv + 1):
                    best = np.inf
                    for o in range(cnt[i]):
                        if dt[i, o] <= m and dd[i, o] <= k and dq[i, o] <= d:
                            c = C[i, o] + V[i + 1, m - dt[i, o], k - dd[i, o], d - dq[i, o]]
                            if c < best:
                                best = c
                    V[i, m, k, d] = best
    return V


def lex_choose(C, PS, A, cnt, Mav, Kav, D, delta, sign):
    """Exact lexicographic choice. Minimises (sign * sum of PS, total cost) over the feasible joint actions whose total
    cost is at most the minimum cost + delta. Dynamic programme over villages: for every remaining capacity state the
    undominated pairs (cost, sign * p); a pair is dropped when it cannot be completed within the cost limit. Remaining
    capacities are capped at what the later villages can use. Returns the chosen option index of every village."""
    n = int(C.shape[0])
    Cl, PSl, Al, cl = C.tolist(), PS.tolist(), A.tolist(), cnt.tolist()
    dt = ACT_T[A]
    dd = ACT_D[A]
    dq = LOADA[A]
    maxload = [max(LOAD[Al[i][k]] for k in range(cl[i])) for i in range(n)]
    suf = [0] * (n + 1)
    for i in range(n - 1, -1, -1):
        suf[i] = suf[i + 1] + maxload[i]
    Mv, Kv, Dv = min(int(Mav), n), min(int(Kav), n), min(int(D), suf[0])
    V = suffix_table(C, dt, dd, dq, cnt, n, Mv, Kv, Dv)
    cstar = float(V[0, Mv, Kv, Dv])
    assert np.isfinite(cstar), "no feasible joint action"
    limit = cstar + delta + 1e-12
    dtl, ddl, dql = dt.tolist(), dd.tolist(), dq.tolist()
    prev = [((Mv, Kv, Dv), 0.0, 0.0, -1, -1)]          # (state, cost, objective, parent index, option)
    layers = []
    for i in range(n):
        new = {}
        for idx, (st, c, o, _, _) in enumerate(prev):
            m, k, d = st
            for j in range(cl[i]):
                if dtl[i][j] > m or ddl[i][j] > k or dql[i][j] > d:
                    continue
                m2, k2, d2 = m - dtl[i][j], k - ddl[i][j], d - dql[i][j]
                if i + 1 < n:
                    m2, k2, d2 = min(m2, n - i - 1), min(k2, n - i - 1), min(d2, suf[i + 1])
                    rest = float(V[i + 1, m2, k2, d2])
                else:
                    rest = 0.0
                c2 = c + Cl[i][j]
                if c2 + rest > limit:
                    continue
                new.setdefault((m2, k2, d2), []).append((c2, o + sign * PSl[i][j], idx, j))
        cur = []
        for st, lst in new.items():
            lst.sort(key=lambda e: (e[0], e[1], e[2], e[3]))
            best = INF
            for e in lst:
                if e[1] < best:                          # strictly better objective than every cheaper pair
                    best = e[1]
                    cur.append((st, e[0], e[1], e[2], e[3]))
        layers.append(cur)
        prev = cur
    last = layers[-1]
    e = min(range(len(last)), key=lambda q: (last[q][2], last[q][1], q))
    ks = [0] * n
    for i in range(n - 1, -1, -1):
        st, c, o, parent, j = layers[i][e]
        ks[i] = j
        e = parent
    return ks


def lex_bruteforce(C, PS, A, cnt, Mav, Kav, D, delta, sign):
    """Reference: enumerate every joint action. Returns (objective, cost) of the lexicographic optimum."""
    n = C.shape[0]
    feas = []
    for combo in product(*[range(int(cnt[i])) for i in range(n)]):
        acts = [int(A[i, k]) for i, k in enumerate(combo)]
        tr = sum(ACT_T[a] for a in acts)
        dr = sum(ACT_D[a] for a in acts)
        fd = sum(LOAD[a] for a in acts)
        if tr > Mav or dr > Kav or fd > D:
            continue
        cost = sum(float(C[i, k]) for i, k in enumerate(combo))
        obj = sign * sum(float(PS[i, k]) for i, k in enumerate(combo))
        feas.append((cost, obj))
    cstar = min(c for c, _ in feas)
    cand = [(o, c) for c, o in feas if c <= cstar + delta + 1e-12]
    o_best, c_best = min(cand)
    return o_best, c_best


def el2_objective(ps_acts, wts):
    """E[L^2] of the trucks of a joint action, from the per-village chances ps_acts (n_sent, 2) of the trucks sent (only
    trucks), with L the number cut off tomorrow: sum_w wts[w] * ((sum p)^2 + sum p - sum p^2)."""
    total = 0.0
    for w in (0, 1):
        p = ps_acts[:, w]
        s = float(p.sum())
        total += wts[w] * (s * s + s - float((p * p).sum()))
    return total


def fleet_objective(s, Q, wts):
    """The same quantity from the sums s = (sum p over trucks, water 0; water 1) and Q = sum_w wts[w] sum p^2."""
    return float(wts[0] * (s[0] * s[0] + s[0]) + wts[1] * (s[1] * s[1] + s[1]) - Q)


def fleet_choose(C, PW, A, cnt, Mav, Kav, D, delta, wts):
    """Exact fleet choice. C (n, 4) costs, PW (n, 4, 2) chances p_i(w2) by option and tomorrow's water (zero for
    options that send no truck), wts (2,) = P(w2 | W). Among the feasible joint actions with cost at most the minimum
    plus delta, minimises E[L^2] (fleet_objective), ties by lower cost. Dynamic programme over villages as lex_choose:
    labels (cost, s_0, s_1, Q) per remaining capacity state, a label is dropped when another one has cost, s_0, s_1
    no larger and Q no smaller (any completion then costs no more and its E[L^2] is no larger). Returns the option index
    of every village."""
    n = int(C.shape[0])
    Cl, PWl, Al, cl = C.tolist(), PW.tolist(), A.tolist(), cnt.tolist()
    dt = ACT_T[A]
    dd = ACT_D[A]
    dq = LOADA[A]
    maxload = [max(LOAD[Al[i][k]] for k in range(cl[i])) for i in range(n)]
    suf = [0] * (n + 1)
    for i in range(n - 1, -1, -1):
        suf[i] = suf[i + 1] + maxload[i]
    Mv, Kv, Dv = min(int(Mav), n), min(int(Kav), n), min(int(D), suf[0])
    V = suffix_table(C, dt, dd, dq, cnt, n, Mv, Kv, Dv)
    cstar = float(V[0, Mv, Kv, Dv])
    assert np.isfinite(cstar), "no feasible joint action"
    limit = cstar + delta + 1e-12
    dtl, ddl, dql = dt.tolist(), dd.tolist(), dq.tolist()
    w0, w1 = float(wts[0]), float(wts[1])
    # label: (state, cost, s0, s1, Q, parent index, option)
    prev = [((Mv, Kv, Dv), 0.0, 0.0, 0.0, 0.0, -1, -1)]
    layers = []
    for i in range(n):
        new = {}
        for idx, (st, c, s0, s1, Q, _, _) in enumerate(prev):
            m, k, d = st
            for j in range(cl[i]):
                if dtl[i][j] > m or ddl[i][j] > k or dql[i][j] > d:
                    continue
                m2, k2, d2 = m - dtl[i][j], k - ddl[i][j], d - dql[i][j]
                if i + 1 < n:
                    m2, k2, d2 = min(m2, n - i - 1), min(k2, n - i - 1), min(d2, suf[i + 1])
                    rest = float(V[i + 1, m2, k2, d2])
                else:
                    rest = 0.0
                c2 = c + Cl[i][j]
                if c2 + rest > limit:
                    continue
                p0, p1 = PWl[i][j]
                q2 = Q + w0 * p0 * p0 + w1 * p1 * p1
                new.setdefault((m2, k2, d2), []).append((c2, s0 + p0, s1 + p1, q2, idx, j))
        cur = []
        for st, lst in new.items():
            lst.sort(key=lambda e: (e[0], e[1], e[2], -e[3], e[4], e[5]))
            kept = []
            seen = set()
            for e in lst:
                key = tuple(round(x, 10) for x in e[:4])
                if key in seen:
                    continue
                seen.add(key)
                if any(f[1] <= e[1] and f[2] <= e[2] and f[3] >= e[3] for f in kept):
                    continue
                kept.append(e)
            for e in kept:
                cur.append((st,) + tuple(e))
        layers.append(cur)
        prev = [(l[0], l[1], l[2], l[3], l[4], l[5], l[6]) for l in cur]
    last = layers[-1]

    def final_key(q):
        l = last[q]
        obj = fleet_objective((l[2], l[3]), l[4], (w0, w1))
        return (obj, l[1], q)

    e = min(range(len(last)), key=final_key)
    ks = [0] * n
    for i in range(n - 1, -1, -1):
        l = layers[i][e]
        ks[i] = l[6]
        e = l[5]
    return ks


def fleet_bruteforce(C, PW, A, cnt, Mav, Kav, D, delta, wts):
    """Reference: enumerate every joint action; E[L^2] by enumerating the outcomes of the trucks. Returns the
    (objective, cost) of the fleet optimum and the objective by the closed form of the same action."""
    n = C.shape[0]
    feas = []
    for combo in product(*[range(int(cnt[i])) for i in range(n)]):
        acts = [int(A[i, k]) for i, k in enumerate(combo)]
        tr = sum(ACT_T[a] for a in acts)
        dr = sum(ACT_D[a] for a in acts)
        fd = sum(LOAD[a] for a in acts)
        if tr > Mav or dr > Kav or fd > D:
            continue
        cost = sum(float(C[i, k]) for i, k in enumerate(combo))
        pw = np.array([PW[i, k] for i, k in enumerate(combo) if ACT_T[acts[i]]]).reshape(-1, 2)
        obj = el2_objective(pw, wts)
        feas.append((cost, obj, pw, None))
    cstar = min(c for c, _, _, _ in feas)
    cand = [(o, c) for c, o, _, _ in feas if c <= cstar + delta + 1e-12]
    o_best, c_best = min(cand)
    return o_best, c_best


def el2_enum(pw, wts):
    """E[L^2] by enumerating every outcome of the independent cut-offs of the trucks (rows of pw, one per truck)."""
    total = 0.0
    for w in (0, 1):
        p = pw[:, w]
        k = len(p)
        e2 = 0.0
        for bits in product((0, 1), repeat=k):
            pr = 1.0
            for b, q in zip(bits, p):
                pr *= q if b else 1.0 - q
            e2 += pr * sum(bits) ** 2
        total += wts[w] * e2
    return total


# ---------------------------------------------------------------- policies
class RevBase(LG.CasePolicy):
    """Node tracking of large.CasePolicy (per village, in its own type's graph); decisions memoised on
    (t, nodes, Z, food, lost)."""

    def __init__(self, pl):
        super().__init__(pl, "fixed_price")
        self.memo = {}

    def start(self, path):
        self.nodes = [0] * self.n
        self.acts = [0] * self.n

    def act(self, t, W, Z, D, lost):
        self.calls += 1
        key = (t, tuple(self.nodes), tuple(Z), D, lost)
        if key not in self.memo:
            self.memo[key] = [int(a) for a in self.decide(t, W, Z, D, lost)]
        self.acts = list(self.memo[key])
        return list(self.acts)

    def _village(self, t, i):
        """Label, layer-local options (in the order of the node's option list) and layer arrays of village i."""
        lab = self.pl.vtype[i]
        g = self.pl.graph_of("true", i)
        Ls = self.pl.lay("true", lab).lay[t]
        li = g.local[self.nodes[i]]
        pv = Ls.pad[li][Ls.valid[li]]
        return lab, pv, Ls


class Perturb(RevBase):
    """Minimise cost + eps * ocut (current=True: the current prices are added to the costs too)."""

    def __init__(self, pl, tab, eps, current=False):
        super().__init__(pl)
        self.tab, self.eps, self.current = tab, float(eps), bool(current)

    def decide(self, t, W, Z, D, lost):
        rows = []
        for i in range(self.n):
            lab, pv, Ls = self._village(t, i)
            c = self.tab.f[(lab, t, W)][pv] + self.eps * self.tab.ocut[(lab, t)][pv]
            if self.current:
                c = c + self.tab.mu[t, W] * Ls.isTruck[pv] + self.tab.nu[t, W] * Ls.isDrone[pv] + self.tab.eta[t, W] * Ls.q[pv]
            rows.append((Ls.opt_act[pv], c, self.tab.ocut[(lab, t)][pv]))
        k = joint_knap(rows, self.pl.p.M - int(sum(Z)), self.pl.p.K - lost, D)
        return [int(rows[i][0][k[i]]) for i in range(self.n)]


class Lex(RevBase):
    """Exact lexicographic tie-break: among joint actions of cost at most the minimum + delta, minimise sign * sum ocut."""

    def __init__(self, pl, tab, delta, sign):
        super().__init__(pl)
        assert sign in (1, -1)
        self.tab, self.delta, self.sign = tab, float(delta), int(sign)

    def decide(self, t, W, Z, D, lost):
        rows = []
        for i in range(self.n):
            lab, pv, Ls = self._village(t, i)
            rows.append((Ls.opt_act[pv], self.tab.f[(lab, t, W)][pv], self.tab.ocut[(lab, t)][pv]))
        C, PS, A, cnt = pack(rows)
        ks = lex_choose(C, PS, A, cnt, self.pl.p.M - int(sum(Z)), self.pl.p.K - lost, D, self.delta, self.sign)
        return [int(rows[i][0][ks[i]]) for i in range(self.n)]


class Fleet(RevBase):
    """Among joint actions of cost at most the minimum + delta, minimise E[L^2] of the trucks sent today that are cut off
    tomorrow, with the common water (fleet_choose). Costs are the fixed-price continuation costs of Tables (no current
    charges), as in Lex."""

    def __init__(self, pl, tab, delta):
        super().__init__(pl)
        self.tab, self.delta = tab, float(delta)
        self.Pw = np.asarray(pl.Pw, dtype=float)

    def decide(self, t, W, Z, D, lost):
        wts = self.Pw[W]
        rows = []
        for i in range(self.n):
            lab, pv, Ls = self._village(t, i)
            nwo = np.asarray(self.pl.graph_of("true", i).layers[t].nw, dtype=int)[Ls.opt_node[pv]]
            assert np.all(nwo == W), "node water differs from the water of the day"
            ow = self.tab.ocutw[(lab, t)][pv]
            pw = np.zeros_like(ow)
            ok = wts > 0
            pw[:, ok] = ow[:, ok] / wts[ok]
            rows.append((Ls.opt_act[pv], self.tab.f[(lab, t, W)][pv], pw))
        C, PW, A, cnt = pack_fleet(rows)
        ks = fleet_choose(C, PW, A, cnt, self.pl.p.M - int(sum(Z)), self.pl.p.K - lost, D, self.delta, wts)
        return [int(rows[i][0][ks[i]]) for i in range(self.n)]


def pack_fleet(rows):
    """rows: per village (actions, costs, chances (k, 2)). Returns C (n, 4), PW (n, 4, 2), A (n, 4), cnt (n,)."""
    n = len(rows)
    C = np.zeros((n, 4))
    PW = np.zeros((n, 4, 2))
    A = np.zeros((n, 4), dtype=np.int64)
    cnt = np.zeros(n, dtype=np.int64)
    for i, (acts, costs, pw) in enumerate(rows):
        k = len(acts)
        A[i, :k] = acts
        C[i, :k] = costs
        PW[i, :k] = pw
        cnt[i] = k
    return C, PW, A, cnt


class Reopt(RevBase):
    """Prices maximised again on every decision from the actual nodes, food and drones (Planner.reprice, tol 1e-3);
    costs are those continuation costs plus eps * ocut; joint choice by fleet.knap."""

    def __init__(self, pl, eps):
        super().__init__(pl)
        self.eps = float(eps)
        self.ocut = ocut_arrays(pl)
        self.decisions = 0

    def decide(self, t, W, Z, D, lost):
        pl = self.pl
        rc, hier, lays, Dfood, Kt = pl._problem("true", True, True, t, self.nodes, D, lost)

        def ev(x):
            B, g, _ = LG.evaluate(lays, rc, hier, x, Dfood, Kt, pl.p.M, True, True)
            return B, g

        res = LG.maximise(ev, pl._warm("true", True, True, t), cap=pl.cap, tol=pl.tol, max_iter=300)
        _, _, store = LG.evaluate(lays, rc, hier, res["x"], Dfood, Kt, pl.p.M, True, True, grad=False)
        self.decisions += 1
        rows = []
        for i in range(self.n):
            lab, pv, Ls = self._village(t, i)
            f = store[lab][0][0][:, 0]
            rows.append((Ls.opt_act[pv], f[pv] + self.eps * self.ocut[(lab, t)][pv], np.zeros(len(pv))))
        k = joint_knap(rows, pl.p.M - int(sum(Z)), pl.p.K - lost, D)
        return [int(rows[i][0][k[i]]) for i in range(self.n)]


class RuleD(RU.UrgentPolicy):
    """run_urgent_rule.UrgentPolicy for village labels: ties ordered by kind (exposed, refuge, safe)."""

    def __init__(self, pl, h, x):
        LG.CasePolicy.__init__(self, pl, "myopic")       # kind "true", no charges of its own
        self.store, self.h, self.x, self.memo = {}, int(h), tuple(float(c) for c in x), {}
        kinds = [lab.split("|")[0] for lab in pl.vtype]
        self.order = sorted(range(pl.n), key=lambda i: (RU.PRIORITY[kinds[i]], i))


# ---------------------------------------------------------------- random numbers and simulator
def draws(seed, P, T, n):
    """large.uniforms (same draws, same order) plus the consumption uniforms U_c, drawn last."""
    rng = np.random.default_rng(seed)
    U = LG.uniforms(rng, P, T, n)
    return U + (rng.uniform(size=(P, T, n)),)


def run(S, pol, U, strict=True):
    """Simulation of the revision. Same loop, draws and order as large.simulate; each village starts in its own type's
    state; a class-0 village with stock after delivery uses one unit when U_c < c0. Raises on an infeasible action."""
    p = S.common
    n, T = S.n, p.T
    vp = [S.tparams[lab] for lab in S.vtype]
    kind_idx = [TYPES.index(k) for k in S.kinds]
    U_w, U_d, U_r, U_h, U_c = U
    P = U_w.shape[0]
    out = dict(cost=np.zeros(P), vcost=np.zeros((P, n)), short=np.zeros((P, n), dtype=np.int64),
               got=np.zeros((P, n)), visits=np.zeros((P, n), dtype=np.int64), cut=np.zeros((P, T), dtype=np.int64),
               lost=np.zeros(P, dtype=np.int64), trips_first=np.zeros((P, 3), dtype=np.int64),
               acts=np.zeros((P, T, n), dtype=np.int8))
    for path in range(P):
        pol.start(path)
        R = [vp[i].init[0] for i in range(n)]
        N = [vp[i].init[1] for i in range(n)]
        Sx = [vp[i].init[2] for i in range(n)]
        H = [vp[i].init[3] for i in range(n)]
        Z = [0] * n
        W = p.W0
        D = p.cumF(0)
        lost = 0
        total = 0.0
        run_len = [0] * n
        for t in range(T):
            acts = [int(a) for a in pol.act(t, W, list(Z), D, lost)]
            out["cut"][path, t] = sum(Z)
            sent = sum(1 for a in acts if a in (1, 2))
            drones = sum(1 for a in acts if a == 3)
            loads = sum(p.truck_loads[a - 1] for a in acts if a in (1, 2)) + drones
            bad = (sent + sum(Z) > p.M) or (drones > p.K - lost) or (loads > D)
            bad = bad or any(a in (1, 2) and Z[i] for i, a in enumerate(acts))
            if strict and bad:
                raise RuntimeError(f"infeasible action: path {path}, period {t}, acts {acts}, Z {Z}, D {D}, lost {lost}")
            out["acts"][path, t, :] = acts
            if t == 0:
                for i, a in enumerate(acts):
                    if a in (1, 2):
                        out["trips_first"][path, kind_idx[i]] += 1
            keys, deliv, learned = [None] * n, [0] * n, [None] * n
            pres = [False] * n
            used_tot = 0
            Sn_l, Hn_l = [0] * n, [0] * n
            for i in range(n):
                key, d, used, lf, pr = enum_village_draw(p, (R[i], N[i], Sx[i], H[i]), W, acts[i], Z[i], U_d[path, t, i])
                Sp = min(Sx[i] + d, CAP)
                if N[i] == 0 and Sp > 0 and U_c[path, t, i] < p.c0:
                    # the unit is used by the people of the village: nobody is hungry, as in kernel()
                    Sp -= 1
                    hungry, c, Sn, Hn = 0.0, 0.0, Sp, 0
                else:
                    hungry = eat(N[i], Sp, H[i])[0]
                    c, Sn, Hn = hunger_cost(N[i], Sp, H[i])
                total += c
                out["vcost"][path, i] += c
                out["got"][path, i] += d
                out["visits"][path, i] += int(d > 0)
                if hungry > 0:
                    run_len[i] += 1
                    out["short"][path, i] = max(out["short"][path, i], run_len[i])
                else:
                    run_len[i] = 0
                Sn_l[i], Hn_l[i] = Sn, Hn
                keys[i], deliv[i], pres[i] = key, d, pr
                used_tot += used
                lost += lf
            D -= used_tot
            if t < T - 1:
                W2 = draw_water(p, W, U_w[path, t])
                for i in range(n):
                    a_, g_ = vp[i].a, vp[i].g
                    if R[i] == 1:
                        r2 = 0 if U_r[path, t, i] < a_[W2] else 1
                    else:
                        r2 = 1 if U_r[path, t, i] < p.b[W2] else 0
                    n2 = N[i] + 1 if (N[i] < 2 and U_h[path, t, i] < g_[W2]) else N[i]
                    if pres[i]:
                        learned[i] = r2
                        Z[i] = 1 - r2
                    else:
                        Z[i] = 0
                    R[i], N[i], Sx[i], H[i] = r2, n2, Sn_l[i], Hn_l[i]
                D += p.F
                pol.observe(t, W2, keys, learned, deliv)
                W = W2
            else:
                for i in range(n):
                    Sx[i], H[i] = Sn_l[i], Hn_l[i]
        out["cost"][path] = total
        out["lost"][path] = lost
    return out


# ---------------------------------------------------------------- bootstrap
def boot(pairs, B=2000, seed=1):
    """Saving 1 - mean(A) / mean(B) per case (pairs of path-aligned arrays), averaged over the cases. One bootstrap
    draw of path indices (B draws) is used for all cases. Returns (mean, standard error, per-case savings)."""
    A = [np.asarray(a, dtype=float) for a, _ in pairs]
    Bs = [np.asarray(b, dtype=float) for _, b in pairs]
    P = len(A[0])
    assert all(len(a) == P for a in A) and all(len(b) == P for b in Bs)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, P, size=(B, P))
    per = np.array([1.0 - a.mean() / b.mean() for a, b in zip(A, Bs)])
    boots = np.zeros((B, len(pairs)))
    for c, (a, b) in enumerate(zip(A, Bs)):
        boots[:, c] = 1.0 - a[idx].mean(axis=1) / b[idx].mean(axis=1)
    avg = boots.mean(axis=1)
    return float(per.mean()), float(avg.std(ddof=1)), per


# ---------------------------------------------------------------- checks (--check)
FAILS = []


def expect(cond, msg):
    """Records a failed check (the run goes on; the failures are raised at the end)."""
    print("CHECK %s: %s" % ("ok" if cond else "FAILED", msg), flush=True)
    if not cond:
        FAILS.append(msg)


def kernel_before(p, d, w2):
    """Transition kernel of the model before the consumption change (no c0), written out again."""
    K = np.zeros((NX, NX))
    for i in range(NX):
        R, N, S, H = int(R_OF_[i]), int(N_OF_[i]), int(S_OF_[i]), int(H_OF_[i])
        Sp = min(S + d, CAP)
        _, Sn, Hn = hunger_cost(N, Sp, H)
        for pr, (r2, n2) in rn_trans(p, R, N, w2):
            K[i, xidx(r2, n2, Sn, Hn)] += pr
    return K


def _state_arrays():
    from model import xdec
    dec = [xdec(i) for i in range(NX)]
    return (np.array([x[0] for x in dec]), np.array([x[1] for x in dec]),
            np.array([x[2] for x in dec]), np.array([x[3] for x in dec]))


R_OF_, N_OF_, S_OF_, H_OF_ = _state_arrays()


def check_kernel():
    from model import Params
    print("== (d) kernel with c0 = 0 against the model before the change", flush=True)
    cases = [Params(), Params(a=(0.3, 0.5), b=(0.2, 0.1), g=(0.1, 0.4), l=(0.05, 0.2), u=0.1, v=0.6)]
    cases += [RD.data_setting(n, v).tparams[t] for n in (10, 20) for v in ("data", "data_slow") for t in TYPES]
    n_arr = 0
    identical = True
    for p in cases:
        assert p.c0 == 0.0
        for d in (0, 1, 2, 6, 12):
            for w2 in (0, 1):
                same = np.array_equal(kernel(p, d, w2), kernel_before(p, d, w2))
                identical &= same
                n_arr += 1
    expect(identical, "c0 = 0 kernels equal the reimplementation of the model before the change, %d arrays" % n_arr)
    p1 = Params(c0=1.0 / 9.0)
    rows_ok = all(np.allclose(kernel(p1, d, w).sum(1), 1.0) for d in (0, 1, 6) for w in (0, 1))
    expect(rows_ok, "kernels with c0 = 1/9 are stochastic")
    # class 0 with stock 0 and one unit delivered: after the day the stock is 0 with probability c0, else 1
    row = kernel(p1, 1, 0)[xidx(0, 0, 0, 0)]
    m0 = sum(row[j] for j in range(NX) if S_OF_[j] == 0)
    m1 = sum(row[j] for j in range(NX) if S_OF_[j] == 1)
    expect(np.isclose(m0, 1.0 / 9.0) and np.isclose(m1, 8.0 / 9.0) and np.isclose(m0 + m1, 1.0),
           "class-0 stock split with c0 = 1/9: P(stock 0) = %.6f, P(stock 1) = %.6f" % (m0, m1))
    return identical


def check_lex(seed, n_inst=300):
    print("== (b) lex against brute force on %d instances" % n_inst, flush=True)
    rng = np.random.default_rng(seed)
    bad = 0
    tie_cases = 0
    for it in range(n_inst):
        n = int(rng.integers(1, 5))
        M, K, D = int(rng.integers(0, n + 1)), int(rng.integers(0, n + 1)), int(rng.integers(0, 14))
        rows = []
        for i in range(n):
            acts = [0] + [a for a in (1, 2, 3) if rng.uniform() < 0.7]
            acts = np.array(acts, dtype=np.int64)
            costs = np.round(rng.uniform(0, 3, size=len(acts)) * 2) / 2
            ps = np.round(rng.uniform(0, 2, size=len(acts)) * 4) / 4
            rows.append((acts, costs, ps))
        C, PS, A, cnt = pack(rows)
        delta = [0.0, 1e-6, 0.1, 1.0][it % 4]
        sign = [1, -1][(it // 4) % 2]
        ks = lex_choose(C, PS, A, cnt, M, K, D, delta, sign)
        acts = [int(A[i, k]) for i, k in enumerate(ks)]
        feas = (sum(ACT_T[a] for a in acts) <= M and sum(ACT_D[a] for a in acts) <= K
                and sum(LOAD[a] for a in acts) <= D)
        cost = sum(float(C[i, k]) for i, k in enumerate(ks))
        obj = sign * sum(float(PS[i, k]) for i, k in enumerate(ks))
        o_b, c_b = lex_bruteforce(C, PS, A, cnt, M, K, D, delta, sign)
        ok = feas and abs(obj - o_b) <= 1e-9 and abs(cost - c_b) <= 1e-9
        if not ok:
            bad += 1
            print("  mismatch", it, n, M, K, D, delta, sign, obj, o_b, cost, c_b, feas, flush=True)
        # ties in the costs (the cost limit binds for delta > 0 only when some joint action sits exactly at it)
        tie_cases += int(len(set(np.round(C[C > 0], 9))) < np.count_nonzero(C > 0))
    expect(bad == 0, "lex agrees with brute force on all %d instances (%d with repeated costs), mismatches %d"
           % (n_inst, tie_cases, bad))
    return bad


def check_fleet(seed, n_inst=300):
    """fleet_choose against fleet_bruteforce on random small instances; E[L^2] closed form against enumeration."""
    print("== (e) fleet against brute force on %d instances" % n_inst, flush=True)
    rng = np.random.default_rng(seed)
    bad = bad_el2 = ties = 0
    for it in range(n_inst):
        n = int(rng.integers(1, 5))
        M, K, D = int(rng.integers(0, n + 1)), int(rng.integers(0, n + 1)), int(rng.integers(0, 14))
        rows = []
        for i in range(n):
            acts = np.array([0] + [a for a in (1, 2, 3) if rng.uniform() < 0.7], dtype=np.int64)
            costs = np.round(rng.uniform(0, 3, size=len(acts)) * 2) / 2
            pw = np.zeros((len(acts), 2))
            for k, a in enumerate(acts):
                if ACT_T[a]:
                    pw[k] = np.round(rng.uniform(0, 1, size=2) * 4) / 4 if it % 3 else rng.uniform(0, 1, size=2)
            rows.append((acts, costs, pw))
        C, PW, A, cnt = pack_fleet(rows)
        u = [0.2, 0.5, 0.7][it % 3]
        wts = np.array([1 - u, u])
        delta = [0.0, 1e-6, 0.1, 1.0][(it // 3) % 4]
        ks = fleet_choose(C, PW, A, cnt, M, K, D, delta, wts)
        acts = [int(A[i, k]) for i, k in enumerate(ks)]
        feas = (sum(ACT_T[a] for a in acts) <= M and sum(ACT_D[a] for a in acts) <= K
                and sum(LOAD[a] for a in acts) <= D)
        cost = sum(float(C[i, k]) for i, k in enumerate(ks))
        pw = np.array([PW[i, k] for i, k in enumerate(ks) if ACT_T[acts[i]]]).reshape(-1, 2)
        obj = el2_objective(pw, wts)
        bad_el2 += int(abs(obj - el2_enum(pw, wts)) > 1e-9)
        o_b, c_b = fleet_bruteforce(C, PW, A, cnt, M, K, D, delta, wts)
        ok = feas and abs(obj - o_b) <= 1e-9 and abs(cost - c_b) <= 1e-9
        if not ok:
            bad += 1
            print("  mismatch", it, n, M, K, D, delta, obj, o_b, cost, c_b, feas, flush=True)
        ties += int(len(set(np.round(C[C > 0], 9))) < np.count_nonzero(C > 0))
    expect(bad == 0, "fleet agrees with brute force on all %d instances (%d with repeated costs), mismatches %d"
           % (n_inst, ties, bad))
    expect(bad_el2 == 0, "E[L^2] closed form equals the enumeration of the truck outcomes on all %d instances, "
           "mismatches %d" % (n_inst, bad_el2))
    return bad


def check_fleet_tables():
    """The water split of the cut-off chances: its rows give ocut, its columns divided by P(w2 | W) are chances, and the
    edge weights of every option (nonempty options of layers before the last) sum to one."""
    print("== (e') water split of the cut-off chances on a small planner", flush=True)
    S = data_case(3, "data", M=2, K=2)
    pl = planner(S)
    x, _ = price(pl, True, True)
    tab = Tables(pl, True, True, x)
    T = pl.T
    worst_rows = worst_chance = worst_edges = 0.0
    n_bad_edges = 0
    for lab in set(pl.vtype):
        g = pl.graphs[("true", lab)]
        for t in range(T - 1):
            Lg = g.layers[t]
            ow = tab.ocutw[(lab, t)]
            worst_rows = max(worst_rows, float(np.abs(ow.sum(1) - tab.ocut[(lab, t)]).max()))
            nwo = np.asarray(Lg.nw, dtype=int)[np.asarray(Lg.opt_node, dtype=int)]     # water of each option's node
            pW = ow / pl.Pw[nwo]
            worst_chance = max(worst_chance, float(pW.max()) - 1.0)
            assert np.allclose((pW * pl.Pw[nwo]).sum(1), tab.ocut[(lab, t)])
            esum = np.bincount(np.asarray(Lg.e_opt, dtype=int), weights=np.asarray(Lg.e_w, float),
                               minlength=len(Lg.opt_act))
            n_bad_edges += int(np.count_nonzero(np.abs(esum - 1.0) > 1e-9))
            worst_edges = max(worst_edges, float(np.abs(esum - 1.0).max()))
    expect(worst_rows < 1e-12, "row sums of the water split equal ocut (max difference %.2e)" % worst_rows)
    expect(worst_chance <= 1e-9, "chances p_i(w2) at most one (max excess %.2e)" % worst_chance)
    print("  options whose edge weights do not sum to one: %d (max deviation %.2e)" % (n_bad_edges, worst_edges),
          flush=True)
    out = run(S, Fleet(pl, tab, 1e-6), draws(REV_SEED + 14, 50, T, S.n))
    expect(bool(np.all(np.isfinite(out["cost"]))), "Fleet runs on 50 paths of a small case (feasible joint actions)")
    return n_bad_edges


def check_bound(name, S, P, seed):
    print("== (c) %s: %d paths, bound vs simulated mean of Perturb(0), prices (True, True)" % (name, P), flush=True)
    pl = planner(S)
    x, meta = price(pl, True, True)
    tab = Tables(pl, True, True, x)
    pol = Perturb(pl, tab, 0.0)
    t0 = time.perf_counter()
    out = run(S, pol, draws(seed, P, S.common.T, S.n))
    c = out["cost"]
    mean, se = float(c.mean()), float(c.std(ddof=1) / np.sqrt(P))
    z = (mean - meta["best"]) / se
    print("  bound %.4f (gap %.1e, hit cap %s), simulated mean %.4f, standard error %.4f, difference in standard errors %.2f"
          % (meta["best"], meta["gap"], meta["hit_cap"], mean, se, z), flush=True)
    print("  prices (max abs) %.4f, simulation seconds %.1f" % (np.abs(x).max(), time.perf_counter() - t0), flush=True)
    expect(abs(z) <= 3.5, "%s: |difference| %.2f standard errors <= 3.5" % (name, abs(z)))
    return meta["best"], mean, se, z


def check_a(paths):
    print("== (a) n10 data case (M = 3), seed SEED + 10, %d paths" % paths, flush=True)
    z_st = np.load(os.path.join(RESULTS, "large_parts", "open_points.npz"))
    S = data_case(10, "data")
    base = RD.data_setting(10, "data")
    expect(S.common == base.common and S.kinds == list(base.vtype)
           and all(tp.a == base.tparams[lab.split("|")[0]].a and tp.g == base.tparams[lab.split("|")[0]].g
                   for lab, tp in S.tparams.items()),
           "data_case(10, 'data') has the parameters of run_data_cases.data_setting")
    pl = planner(S)
    x_pl, m_pl = price(pl, True, True)
    xr_pl, mr_pl = price(pl, False, False)
    x_st, xr_st = z_st["n10_data__price_x"], z_st["n10_data__relaxed_x"]
    print("  prices (True, True): bound %.6f, gap %.1e (stored gap %.1e), seconds %.1f; max |x - stored| %.2e"
          % (m_pl["best"], m_pl["gap"], float(z_st["n10_data__price_gap"]), m_pl["seconds"],
             np.abs(x_pl - x_st).max()), flush=True)
    print("  prices (False, False): bound %.6f, gap %.1e, seconds %.1f; max |x - stored| %.2e"
          % (mr_pl["best"], mr_pl["gap"], mr_pl["seconds"], np.abs(xr_pl - xr_st).max()), flush=True)
    U = draws(SEED + 10, paths, S.common.T, S.n)
    T_ = {"x_st": x_st, "xr_st": xr_st}
    tab_pl = Tables(pl, True, True, x_pl)
    tabr_pl = Tables(pl, False, False, xr_pl)
    tab_st = Tables(pl, True, True, x_st)
    tabr_st = Tables(pl, False, False, xr_st)
    rows = [
        ("Perturb 0.02, (True, True), own prices", Perturb(pl, tab_pl, 0.02), "n10_data__safe", False),
        ("Perturb 0, (True, True), own prices", Perturb(pl, tab_pl, 0.0), "n10_data__plain", False),
        ("Perturb 0.02, (False, False), own prices", Perturb(pl, tabr_pl, 0.02), "n10_data__noloss_safe", False),
        ("Perturb 0.02, (True, True), stored prices", Perturb(pl, tab_st, 0.02), "n10_data__safe", True),
        ("Perturb 0, (True, True), stored prices", Perturb(pl, tab_st, 0.0), "n10_data__plain", True),
        ("Perturb 0.02, (False, False), stored prices", Perturb(pl, tabr_st, 0.02), "n10_data__noloss_safe", True),
    ]
    res = {}
    for label, pol, key, stored in rows:
        t0 = time.perf_counter()
        c = run(S, pol, U)["cost"]
        ref = z_st[key][:paths].astype(float)
        nd = int(np.count_nonzero(c != ref))
        rel = (c.mean() - ref.mean()) / ref.mean()
        print("  %-44s paths differing %d of %d, max |diff| %.1f, mean %.4f vs stored %.4f (relative %+.3f%%), "
              "seconds %.1f" % (label, nd, paths, np.abs(c - ref).max(), c.mean(), ref.mean(), 100 * rel,
                                time.perf_counter() - t0), flush=True)
        res[label] = (nd, rel)
        if stored:
            expect(nd == 0, "%s equals the stored costs on every path" % label)
        else:
            expect(abs(rel) < 0.005, "%s: relative difference of the mean %.3f%% below 0.5%%" % (label, 100 * rel))
    return res


def check_c_and_timing(paths_c=4000):
    print("== (c) bound checks with c0 = 1/9 and random starts, n = 3, food huge", flush=True)
    rng = np.random.default_rng(REV_SEED + 40)
    starts = [(int(rng.integers(0, 2)), int(rng.integers(0, 3)), int(rng.integers(0, 13)), int(rng.integers(0, 3)))
              for _ in range(3)]
    print("  starts (R, N, S, H):", starts, flush=True)
    S1 = data_case(3, "data", M=3, K=0, food_mult=1000, c0=1.0 / 9.0, starts=starts)
    check_bound("M = n = 3, K = 0", S1, paths_c, REV_SEED + 41)
    S2 = data_case(3, "data", M=0, K=3, l=0, food_mult=1000, c0=1.0 / 9.0, starts=starts)
    check_bound("M = 0, K = n = 3, storm loss 0", S2, paths_c, REV_SEED + 42)


def check_boot():
    a = np.arange(10.0) + 1
    m, se, per = boot([(a, a), (2 * a, a)], B=50, seed=3)
    expect(abs(per[0]) < 1e-12 and abs(per[1] + 1.0) < 1e-12 and abs(m + 0.5) < 1e-12 and se < 1e-12,
           "boot: equal arrays give saving 0, half the cost gives saving 0.5 when averaged")


def timing(tag, S, paths=1000, reopt_paths=20):
    print("== timing: %s (n = %d, %d labels)" % (tag, S.n, len(set(S.vtype))), flush=True)
    t0 = time.perf_counter()
    pl = planner(S)
    t_plan = time.perf_counter() - t0
    x, meta = price(pl, True, True)
    t_price = meta["seconds"]
    t0 = time.perf_counter()
    tab = Tables(pl, True, True, x)
    t_tab = time.perf_counter() - t0
    print("  planner build %.2f s, price search (True, True) %.2f s (gap %.1e), tables %.2f s"
          % (t_plan, t_price, meta["gap"], t_tab), flush=True)
    U = draws(REV_SEED + 50, paths, S.common.T, S.n)
    pols = [("Perturb 0.02 (safe)", lambda: Perturb(pl, tab, 0.02), paths),
            ("Lex 1e-6 safe", lambda: Lex(pl, tab, 1e-6, 1), paths),
            ("Lex 1e-6 risky", lambda: Lex(pl, tab, 1e-6, -1), paths),
            ("RuleD (h 2, timing only)", lambda: RuleD(pl, 2, (0.1, 0.5, 0.5, 0.01)), paths),
            ("Reopt 0.02", lambda: Reopt(pl, 0.02), reopt_paths)]
    times = {}
    for name, mk, P in pols:
        pol = mk()
        t0 = time.perf_counter()
        out = run(S, pol, tuple(a[:P] for a in U))
        dt = time.perf_counter() - t0
        times[name] = dt
        print("  %-28s %5d paths: %8.2f s, mean cost %.4f" % (name, P, dt, out["cost"].mean()), flush=True)
    return dict(plan=t_plan, price=t_price, tables=t_tab, policies=times)


def run_checks(paths):
    global FAILS
    FAILS = []
    t_all = time.perf_counter()
    check_kernel()
    check_boot()
    check_lex(REV_SEED + 12)
    check_fleet(REV_SEED + 13)
    check_fleet_tables()
    check_a(paths)
    check_c_and_timing()
    S10 = data_case(10, "data")
    starts10 = [(1, 0, 1, 0), (0, 0, 0, 0), (1, 1, 3, 0), (0, 2, 6, 1), (1, 0, 12, 0), (0, 1, 2, 2), (1, 2, 0, 1),
                (0, 0, 8, 0), (1, 1, 9, 0), (0, 2, 4, 0)]
    S10s = data_case(10, "data", starts=starts10)
    timing("n10 data, one start (all villages at (1, 0, 1, 0))", S10)
    timing("n10 data, ten different starts", S10s)
    print("total seconds %.1f" % (time.perf_counter() - t_all), flush=True)
    if FAILS:
        raise AssertionError("failed checks: " + "; ".join(FAILS))
    print("all checks passed", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--check", action="store_true", help="run the checks (a) to (d) and the timings")
    ap.add_argument("--paths", type=int, default=2000, help="paths of check (a)")
    a = ap.parse_args()
    if a.check:
        run_checks(a.paths)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
