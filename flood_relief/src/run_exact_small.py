"""Exact optimum and exact policy costs on small instances (REVISION.md, run R6).

Joint information state at layer t: the node of every village (its water, cut-off flag and posterior are in the node),
the food left D and the drones lost. Given the common water, the villages' information states are independent, so the
expected cost of a joint action is the sum of the villages' node costs plus the expectation over the common next water
w2 and, given w2, over each village's outcome and learned road, which are independent across villages.

Backward recursion (optimum): dense arrays V_t[w][j_1..j_n, D, lost] over all label-consistent joint nodes (j_i is the
position of village i's node among the nodes of layer t with water w). Each value is the minimum over the feasible
joint actions of the sum of bases plus sum_w2 P(w2 | w) times the expectation over the joint edges. Edges (outcome,
learned road) carry the child node, the food used, the drone lost and the conditional probability given w2.

Forward recursion (policy): exact propagation of the probability mass over the same dense states, with the action at
every reachable state taken from the policy's decision function; the expected cost is the sum of mass times base.

Usage (from the src directory):
  python run_exact_small.py --check        # validation: exact optimum, simulation, bound ordering; writes nothing
  python run_exact_small.py                # full grid; writes ../results/exact_small.csv and exact_small.txt
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse                                          # noqa: E402
import csv                                               # noqa: E402
import sys                                               # noqa: E402
import time                                              # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np                                       # noqa: E402
from numba import njit                                   # noqa: E402

import exact as EX                                       # noqa: E402
import revision as RV                                    # noqa: E402
import run_data_cases as RD                              # noqa: E402
from large import LOAD                                   # noqa: E402
from run_large import RESULTS, SEED                      # noqa: E402

REV_SEED = RV.REV_SEED
KINDS = {2: ("exposed", "refuge"), 3: ("safe", "exposed", "refuge"), 4: ("safe", "safe", "exposed", "refuge")}
MK_LIST = ((1, 1), (2, 1))
T_LIST = {2: (3, 4, 5, 6), 3: (3, 4), 4: (3,)}
MEM_LIMIT = 4.5e9                                        # bytes for the dense arrays of one instance
QARR = np.array(LOAD, dtype=np.int64)
POLICY_NAMES = ("11s", "11r", "11lex", "00", "never")


# ---------------------------------------------------------------- settings
def make_setting(n, M, K, T, kinds, starts):
    """Data parameters of run_data_cases.data_setting(n, 'data') with M, K, T and the given start of every village."""
    base = RD.data_setting(n, "data")
    common = base.common.with_(M=int(M), K=int(K), T=int(T), n=int(n))
    tparams, vtype = {}, []
    for kind, st in zip(kinds, starts):
        st = tuple(int(x) for x in st)
        lab = RV.label_of(kind, st)
        if lab not in tparams:
            tparams[lab] = base.tparams[kind].with_(M=int(M), K=int(K), T=int(T), n=int(n), init=st, label=lab)
        vtype.append(lab)
    name = "n%d_M%d_K%d_T%d_%s" % (n, M, K, T, "-".join(kinds))
    return RV.RevSetting(name, common, tparams, vtype, list(kinds))


def random_starts(n):
    """Five random start sets: class (N) 0 or 1 with probability 1/2, stock uniform 0..6, road open with probability
    0.9, hunger 0; drawn per village in order with a fixed seed."""
    rng = np.random.default_rng(REV_SEED + 100 + n)
    sets = []
    for _ in range(5):
        st = []
        for _i in range(n):
            N = int(rng.integers(0, 2))
            S = int(rng.integers(0, 7))
            R = 1 if rng.uniform() < 0.9 else 0
            st.append((R, N, S, 0))
        sets.append(st)
    return sets


def start_sets(n):
    common = [(1, 0, 1, 0)] * n
    return [("common", common)] + [("rand%d" % (k + 1), st) for k, st in enumerate(random_starts(n))]


# ---------------------------------------------------------------- layer data
def label_lists(g, t):
    L = ([], [])
    pos = {}
    for nid in g.layer_nodes[t]:
        w = int(g.nodes_lab[nid])
        pos[nid] = len(L[w])
        L[w].append(nid)
    return L, pos


def build_layer(graphs, t, T, n):
    """Dense description of layer t: node lists per village and water, option bases, cut-off flags and edges.
    Edge (i, w, j, a, w2): child position (in label w2 of layer t+1), food used, drone lost, probability given w2."""
    lists, pos = [], []
    for g in graphs:
        L, p = label_lists(g, t)
        lists.append(L)
        pos.append(p)
    Nw = np.array([[len(lists[i][w]) for w in (0, 1)] for i in range(n)], dtype=np.int64)
    maxN = int(max(1, Nw.max()))
    base = np.full((n, 2, maxN, 4), np.inf)
    Zs = np.zeros((n, 2, maxN), dtype=np.int64)
    es = np.zeros((n, 2, maxN, 4, 2), dtype=np.int64)
    ec = np.zeros((n, 2, maxN, 4, 2), dtype=np.int64)
    ech, eu, el, ep = [], [], [], []
    Nn = np.zeros((n, 2), dtype=np.int64)
    npos = None
    if t < T - 1:
        nl = [label_lists(g, t + 1) for g in graphs]
        npos = [q for _, q in nl]
        Nn = np.array([[len(nl[i][0][w]) for w in (0, 1)] for i in range(n)], dtype=np.int64)
    for i, g in enumerate(graphs):
        for w in (0, 1):
            for j, nid in enumerate(lists[i][w]):
                Zs[i, w, j] = int(g.nodes_Z[nid])
                for a, od in g.node_opts[nid].items():
                    base[i, w, j, a] = float(od["base"])
                    for w2 in (0, 1):
                        start = len(ech)
                        es[i, w, j, a, w2] = start
                        if t < T - 1:
                            tot = 0.0
                            for key, o in od["outs"].items():
                                kind = key[0]
                                if kind == "T1":
                                    u, lf = int(LOAD[a]), 0
                                elif kind == "Dl":
                                    u, lf = 1, 1
                                elif kind == "D":
                                    u, lf = 1, 0
                                else:
                                    u, lf = 0, 0
                                for ck, (cid, wt) in o["children"].items():
                                    if ck[0] != w2 or wt <= 0:
                                        continue
                                    pr = float(o["p"]) * float(wt) / float(g.Pw[w, w2])
                                    ech.append(npos[i][cid])
                                    eu.append(u)
                                    el.append(lf)
                                    ep.append(pr)
                                    tot += pr
                            assert abs(tot - 1.0) < 1e-9, ("edge probabilities", t, i, w, j, a, w2, tot)
                        ec[i, w, j, a, w2] = len(ech) - start
    return dict(Nw=Nw, Nn=Nn, base=base, Zs=Zs, es=es, ec=ec,
                ech=np.array(ech, dtype=np.int64), eu=np.array(eu, dtype=np.int64),
                el=np.array(el, dtype=np.int64), ep=np.array(ep, dtype=float), lists=lists)


def dense_sizes(Nw, Dn, K):
    Dp1, Kp = Dn + 1, K + 1
    return [int(np.prod(Nw[:, w])) * Dp1 * Kp for w in (0, 1)]


# ---------------------------------------------------------------- numba kernels
@njit(cache=False)
def strides_of(Nn, n):
    st = np.zeros((n, 2), dtype=np.int64)
    for w2 in range(2):
        acc = 1
        for i in range(n - 1, -1, -1):
            st[i, w2] = acc
            acc *= Nn[i, w2]
    return st


@njit(cache=False)
def bw_layer(n, last, Nw, base, Zs, es, ec, ech, eu, el, ep, Pw, Dn, K, M, F, qarr, Nn, Vn, offn, outoff, out):
    """Backward step for one layer: fills out (flat, label offsets outoff) with the optimal cost-to-go."""
    Dn1 = Dn + F
    Kp = K + 1
    Dp1 = Dn + 1
    Ev = np.zeros((Dp1, Kp))
    j = np.zeros(n, dtype=np.int64)
    a = np.zeros(n, dtype=np.int64)
    cnt = np.zeros(n, dtype=np.int64)
    cidx = np.zeros(n, dtype=np.int64)
    strN = strides_of(Nn, n)
    for w in range(2):
        sizes = Nw[:, w]
        total = 1
        for i in range(n):
            total *= sizes[i]
        for s in range(total):
            rem = s
            for i in range(n - 1, -1, -1):
                j[i] = rem % sizes[i]
                rem //= sizes[i]
            for A in range(4 ** n):
                ok = True
                cost = 0.0
                trucks = 0
                drones = 0
                loads = 0
                zs = 0
                for i in range(n):
                    act_i = (A >> (2 * i)) & 3
                    a[i] = act_i
                    b = base[i, w, j[i], act_i]
                    if not np.isfinite(b):
                        ok = False
                        break
                    cost += b
                    zs += Zs[i, w, j[i]]
                    if act_i == 1 or act_i == 2:
                        trucks += 1
                    if act_i == 3:
                        drones += 1
                    loads += qarr[act_i]
                if not ok:
                    continue
                if trucks + zs > M:
                    continue
                if not last:
                    Ev[:, :] = 0.0
                    for w2 in range(2):
                        pw = Pw[w, w2]
                        if pw <= 0.0:
                            continue
                        nz = False
                        for i in range(n):
                            cnt[i] = ec[i, w, j[i], a[i], w2]
                            if cnt[i] == 0:
                                nz = True
                        if nz:
                            continue
                        for i in range(n):
                            cidx[i] = 0
                        while True:
                            prob = pw
                            child = 0
                            used = 0
                            lsum = 0
                            for i in range(n):
                                e = es[i, w, j[i], a[i], w2] + cidx[i]
                                prob *= ep[e]
                                child += ech[e] * strN[i, w2]
                                used += eu[e]
                                lsum += el[e]
                            bidx = offn[w2] + child * (Dn1 + 1) * Kp
                            for D in range(Dp1):
                                Dp = D - used + F
                                if Dp < 0 or Dp > Dn1:
                                    continue
                                for l in range(Kp):
                                    lp = l + lsum
                                    if lp > K:
                                        continue
                                    Ev[D, l] += prob * Vn[bidx + Dp * Kp + lp]
                            i = 0
                            while i < n:
                                cidx[i] += 1
                                if cidx[i] < cnt[i]:
                                    break
                                cidx[i] = 0
                                i += 1
                            if i == n:
                                break
                for D in range(Dp1):
                    if loads > D:
                        continue
                    for l in range(Kp):
                        if drones > K - l:
                            continue
                        val = cost
                        if not last:
                            val += Ev[D, l]
                        idx = outoff[w] + (s * Dp1 + D) * Kp + l
                        if val < out[idx]:
                            out[idx] = val


@njit(cache=False)
def fw_push(n, w, sizes, base, es, ec, ech, eu, el, ep, Pw, Dn, K, F, Nn, offn, massN, ss, DD, LL, acts, masses, last):
    """Forward step for the entries (state, D, lost) of label w with the given actions: adds the mass of the children
    to massN (flat, layer t+1) and returns the sum of mass times base (expected cost of this layer)."""
    Dn1 = Dn + F
    Kp = K + 1
    strN = strides_of(Nn, n)
    cost_tot = 0.0
    j = np.zeros(n, dtype=np.int64)
    a = np.zeros(n, dtype=np.int64)
    cnt = np.zeros(n, dtype=np.int64)
    cidx = np.zeros(n, dtype=np.int64)
    for k in range(ss.shape[0]):
        s = ss[k]
        D = DD[k]
        l = LL[k]
        m = masses[k]
        rem = s
        for i in range(n - 1, -1, -1):
            j[i] = rem % sizes[i]
            rem //= sizes[i]
        cost = 0.0
        for i in range(n):
            a[i] = acts[k, i]
            cost += base[i, w, j[i], a[i]]
        cost_tot += m * cost
        if last:
            continue
        for w2 in range(2):
            pw = Pw[w, w2]
            nz = False
            for i in range(n):
                cnt[i] = ec[i, w, j[i], a[i], w2]
                if cnt[i] == 0:
                    nz = True
            if nz:
                continue
            for i in range(n):
                cidx[i] = 0
            while True:
                prob = m * pw
                child = 0
                used = 0
                lsum = 0
                for i in range(n):
                    e = es[i, w, j[i], a[i], w2] + cidx[i]
                    prob *= ep[e]
                    child += ech[e] * strN[i, w2]
                    used += eu[e]
                    lsum += el[e]
                Dp = D - used + F
                lp = l + lsum
                if Dp >= 0 and Dp <= Dn1 and lp <= K:
                    massN[offn[w2] + (child * (Dn1 + 1) + Dp) * Kp + lp] += prob
                i = 0
                while i < n:
                    cidx[i] += 1
                    if cidx[i] < cnt[i]:
                        break
                    cidx[i] = 0
                    i += 1
                if i == n:
                    break
    return cost_tot


# ---------------------------------------------------------------- optimum
def solve_opt(S, layers, graphs):
    """Optimal expected hunger cost J* from the common start. Returns (J*, dense sizes per layer, seconds)."""
    n, T, M, K = S.n, S.common.T, S.common.M, S.common.K
    F0, F = S.common.F0, S.common.F
    W0 = S.common.W0
    Pw = np.asarray(graphs[0].Pw, dtype=float)
    t0 = time.perf_counter()
    Vn, offn, Nn = np.zeros(1), np.zeros(2, dtype=np.int64), np.zeros((n, 2), dtype=np.int64)
    dense = [0] * T
    J = None
    for t in reversed(range(T)):
        L = layers[t]
        Dn = F0 + F * t
        sz = dense_sizes(L["Nw"], Dn, K)
        outoff = np.array([0, sz[0]], dtype=np.int64)
        out = np.full(sz[0] + sz[1], np.inf)
        last = t == T - 1
        bw_layer(n, last, L["Nw"], L["base"], L["Zs"], L["es"], L["ec"], L["ech"], L["eu"], L["el"], L["ep"], Pw,
                 Dn, K, M, F, QARR, Nn, Vn, offn, outoff, out)
        dense[t] = sz[0] + sz[1]
        if t == 0:
            Dp1, Kp = Dn + 1, K + 1
            J = float(out[outoff[W0] + (0 * Dp1 + F0) * Kp + 0])
        Vn, offn, Nn = out, outoff, L["Nw"]
    return J, dense, time.perf_counter() - t0


# ---------------------------------------------------------------- policies: exact forward evaluation
class NeverPolicy:
    """Never delivers: no truck, no drone."""

    def __init__(self, n):
        self.n = n
        self.nodes = [0] * n

    def decide(self, t, W, Z, D, lost):
        return [0] * self.n


def digits(s, sizes, n):
    j = [0] * n
    rem = int(s)
    for i in range(n - 1, -1, -1):
        j[i] = rem % int(sizes[i])
        rem //= int(sizes[i])
    return j


def eval_policy(S, layers, pol):
    """Exact expected cost of pol from the common start, by forward propagation of the probability over dense states.
    Returns (J_pi, reachable state counts per layer, seconds). Decisions use the policy's own decide() at the nodes."""
    n, T, M, K = S.n, S.common.T, S.common.M, S.common.K
    F0, F = S.common.F0, S.common.F
    W0 = S.common.W0
    Pw = np.asarray(layers[0]["Pw"], dtype=float) if "Pw" in layers[0] else None
    t0 = time.perf_counter()
    lay0 = layers[0]
    sz = dense_sizes(lay0["Nw"], F0, K)
    mass = np.zeros(sz[0] + sz[1])
    off0 = np.array([0, sz[0]], dtype=np.int64)
    mass[off0[W0] + (0 * (F0 + 1) + F0) * (K + 1) + 0] = 1.0
    J = 0.0
    reach = []
    for t in range(T):
        L = layers[t]
        Dn = F0 + F * t
        Dp1, Kp = Dn + 1, K + 1
        sz = dense_sizes(L["Nw"], Dn, K)
        off = np.array([0, sz[0]], dtype=np.int64)
        last = t == T - 1
        if last:
            Nn, offn, massN = np.zeros((n, 2), dtype=np.int64), np.zeros(2, dtype=np.int64), np.zeros(1)
        else:
            Nn = layers[t + 1]["Nw"]
            szn = dense_sizes(Nn, Dn + F, K)
            offn = np.array([0, szn[0]], dtype=np.int64)
            massN = np.zeros(szn[0] + szn[1])
        nreach = 0
        for w in (0, 1):
            if sz[w] == 0:
                continue
            seg = mass[off[w]: off[w] + sz[w]].reshape(-1, Dp1, Kp)
            ss, DD, LL = np.nonzero(seg > 0)
            if len(ss) == 0:
                continue
            masses = seg[ss, DD, LL].astype(float)
            nreach += len(ss)
            acts = np.zeros((len(ss), n), dtype=np.int64)
            sizes = L["Nw"][:, w]
            for k in range(len(ss)):
                js = digits(ss[k], sizes, n)
                pol.nodes = [int(L["lists"][i][w][js[i]]) for i in range(n)]
                Z = [int(L["Zs"][i, w, js[i]]) for i in range(n)]
                D, lo = int(DD[k]), int(LL[k])
                a = [int(x) for x in pol.decide(t, w, Z, D, lo)]
                zs = sum(Z)
                trucks = sum(1 for x in a if x in (1, 2))
                drones = sum(1 for x in a if x == 3)
                loads = sum(int(QARR[x]) for x in a)
                assert trucks + zs <= M and drones <= K - lo and loads <= D, ("infeasible policy action", t, a)
                for i in range(n):
                    assert np.isfinite(L["base"][i, w, js[i], a[i]]), ("action not offered", t, a)
                    assert not (a[i] in (1, 2) and Z[i]), ("truck to a cut-off village", t, a)
                acts[k] = a
            c = fw_push(n, w, sizes.astype(np.int64), L["base"], L["es"], L["ec"], L["ech"], L["eu"], L["el"],
                        L["ep"], Pw_of(layers, t), Dn, K, F, Nn, offn, massN,
                        ss.astype(np.int64), DD.astype(np.int64), LL.astype(np.int64), acts, masses, last)
            J += float(c)
        reach.append(nreach)
        if not last:
            total = float(massN.sum())
            assert abs(total - 1.0) < 1e-9, ("mass not conserved", t, total)
            mass = massN
    return J, reach, time.perf_counter() - t0


def Pw_of(layers, t):
    return layers[t]["Pw"]


# ---------------------------------------------------------------- instance
def build_all(graphs, T, n):
    layers = [build_layer(graphs, t, T, n) for t in range(T)]
    Pw = np.asarray(graphs[0].Pw, dtype=float)
    for L in layers:
        L["Pw"] = Pw
    return layers


def dense_bytes(layers, S):
    """Peak bytes of the dense arrays: two consecutive layers are held at once (values or mass, 8 bytes each)."""
    n, T, K = S.n, S.common.T, S.common.K
    F0, F = S.common.F0, S.common.F
    per = [sum(dense_sizes(L["Nw"], F0 + F * t, K)) * 8 for t, L in enumerate(layers)]
    return max([per[0]] + [per[t] + per[t + 1] for t in range(T - 1)])


def run_instance(S, pl=None, with_sim=None, sim_paths=0):
    """All quantities of one instance. Returns a dict."""
    n, T = S.n, S.common.T
    t_all = time.perf_counter()
    if pl is None:
        pl = RV.planner(S)
    graphs = [pl.graph_of("true", i) for i in range(n)]
    layers = build_all(graphs, T, n)
    nbytes = dense_bytes(layers, S)
    res = dict(name=S.name, n=n, M=S.common.M, K=S.common.K, T=T, kinds=S.kinds,
               starts=[tuple(S.tparams[lab].init) for lab in S.vtype], feasible=True, note="")
    res["dense_bytes"] = nbytes
    if nbytes > MEM_LIMIT:
        res.update(feasible=False, note="dense arrays %.1f GB above the limit" % (nbytes / 1e9))
        return res
    t0 = time.perf_counter()
    x11, m11 = RV.price(pl, True, True)
    x00, m00 = RV.price(pl, False, False)
    res["LB"] = float(m11["best"])
    res["price_seconds"] = time.perf_counter() - t0
    res["price_gap"] = float(m11["gap"])
    tab11 = RV.Tables(pl, True, True, x11)
    tab00 = RV.Tables(pl, False, False, x00)
    Jstar, dense, sec_dp = solve_opt(S, layers, graphs)
    res.update(Jstar=Jstar, dense_states=dense, dp_seconds=sec_dp)
    pols = {"11s": RV.Perturb(pl, tab11, 0.02), "11r": RV.Perturb(pl, tab11, -0.02),
            "11lex": RV.Lex(pl, tab11, 1e-6, 1), "00": RV.Perturb(pl, tab00, 0.02), "never": NeverPolicy(n)}
    for name in POLICY_NAMES:
        J, reach, sec = eval_policy(S, layers, pols[name])
        res["J_" + name] = J
        res["reach_" + name] = reach
        res["sec_" + name] = sec
    res["total_seconds"] = time.perf_counter() - t_all
    if sim_paths:
        res["sim"] = simulate_11s(S, pl, tab11, sim_paths)
    return res


def simulate_11s(S, pl, tab11, P):
    T, n = S.common.T, S.n
    pol = RV.Perturb(pl, tab11, 0.02)
    out = RV.run(S, pol, RV.draws(REV_SEED + 200 + n, P, T, n))
    c = out["cost"]
    return dict(mean=float(c.mean()), se=float(c.std(ddof=1) / np.sqrt(P)), paths=P)


def gap(a, b):
    return (a - b) / b if abs(b) > 1e-12 else float("nan")


# ---------------------------------------------------------------- checks
def check_identical(FAILS):
    print("== exact optimum against the independent solver (identical villages)", flush=True)
    cases = [("exposed", "exposed", 1, 1, 2), ("exposed", "exposed", 1, 1, 3), ("refuge", "refuge", 2, 1, 2),
             ("refuge", "refuge", 1, 1, 3), ("safe", "safe", 1, 1, 3)]
    n_ok = 0
    for k1, k2, M, K, T in cases:
        S = make_setting(2, M, K, T, (k1, k2), [(1, 0, 1, 0)] * 2)
        pl = RV.planner(S)
        graphs = [pl.graph_of("true", i) for i in range(2)]
        layers = build_all(graphs, T, 2)
        J, _, _ = solve_opt(S, layers, graphs)
        p = S.tparams[S.vtype[0]]
        t0 = time.perf_counter()
        Jx, nodes = EX.exact_optimum(p)
        rel = abs(J - Jx) / max(1e-12, abs(Jx))
        ok = rel <= 1e-9
        n_ok += ok
        print("  %s,%s M=%d K=%d T=%d: J* %.12f, exact.exact_optimum %.12f, relative difference %.2e (%d posterior nodes, %.1f s)"
              % (k1, k2, M, K, T, J, Jx, rel, nodes, time.perf_counter() - t0), flush=True)
        if not ok:
            FAILS.append("J* differs from exact.exact_optimum for %s %s T=%d" % (k1, k2, T))
    print("  instances agreeing to 1e-9: %d of %d" % (n_ok, len(cases)), flush=True)
    if n_ok < 3:
        FAILS.append("fewer than three identical instances agree with exact.exact_optimum")


def check_sim(FAILS, paths):
    print("== policy 11 safe: exact cost against simulation with %d paths" % paths, flush=True)
    cases = [(2, 1, 1, 4, ("exposed", "refuge"), [(1, 0, 1, 0)] * 2),
             (2, 2, 1, 3, ("exposed", "refuge"), random_starts(2)[0])]
    for n, M, K, T, kinds, starts in cases:
        S = make_setting(n, M, K, T, kinds, starts)
        pl = RV.planner(S)
        res = run_instance(S, pl=pl, sim_paths=paths)
        sim = res["sim"]
        z = (sim["mean"] - res["J_11s"]) / sim["se"]
        print("  %s M=%d K=%d T=%d starts %s: exact %.6f, simulated %.6f (standard error %.6f), difference %.2f standard errors"
              % (kinds, M, K, T, starts, res["J_11s"], sim["mean"], sim["se"], z), flush=True)
        if abs(z) > 3.5:
            FAILS.append("simulation disagrees for %s M=%d T=%d (%.2f standard errors)" % (kinds, M, T, z))
        check_order(FAILS, res)


def check_order(FAILS, res):
    Js, LB = res["Jstar"], res["LB"]
    tol = 1e-6 * max(1.0, abs(Js))
    if not (LB <= Js + tol):
        FAILS.append("LB > J* for %s" % res["name"])
    for name in ("11s", "11r", "11lex", "00", "never"):
        if not (Js <= res["J_" + name] + tol):
            FAILS.append("J* > J_%s for %s" % (name, res["name"]))
    print("  order LB %.6f <= J* %.6f <= J_11s %.6f, J_11r %.6f, J_11lex %.6f, J_00 %.6f, J_never %.6f"
          % (LB, Js, res["J_11s"], res["J_11r"], res["J_11lex"], res["J_00"], res["J_never"]), flush=True)


def run_checks(paths):
    FAILS = []
    t_all = time.perf_counter()
    check_identical(FAILS)
    check_sim(FAILS, paths)
    print("total seconds %.1f" % (time.perf_counter() - t_all), flush=True)
    if FAILS:
        raise AssertionError("failed checks: " + "; ".join(FAILS))
    print("all checks passed", flush=True)


# ---------------------------------------------------------------- grid and outputs
def instances(only_n=None):
    for n in (2, 3, 4):
        if only_n and n not in only_n:
            continue
        for M, K in MK_LIST:
            for T in T_LIST[n]:
                for sname, starts in start_sets(n):
                    yield n, M, K, T, sname, starts


COLS = ["name", "n", "M", "K", "T", "kinds", "start_set", "starts", "feasible", "note", "J_star", "LB",
        "J_11s", "J_11r", "J_11lex", "J_00", "J_never", "gap_11s", "gap_11r", "gap_11lex", "gap_00", "gap_never",
        "bound_gap", "dense_states", "reach_11s", "reach_11r", "reach_11lex", "reach_00", "reach_never", "dense_MB",
        "price_seconds",
        "dp_seconds", "sec_11s", "sec_11r", "sec_11lex", "sec_00", "sec_never", "total_seconds"]


def row_of(res, sname):
    r = {c: "" for c in COLS}
    r.update(name=res["name"], n=res["n"], M=res["M"], K=res["K"], T=res["T"], kinds="-".join(res["kinds"]),
             start_set=sname, starts=";".join("(%d,%d,%d,%d)" % s for s in res["starts"]),
             feasible=int(res["feasible"]), note=res["note"], dense_MB="%.1f" % (res["dense_bytes"] / 1e6))
    if not res["feasible"]:
        return r
    Js = res["Jstar"]
    r.update(J_star="%.10f" % Js, LB="%.10f" % res["LB"], price_seconds="%.2f" % res["price_seconds"],
             dp_seconds="%.2f" % res["dp_seconds"], total_seconds="%.2f" % res["total_seconds"],
             dense_states="/".join(str(x) for x in res["dense_states"]))
    for name in POLICY_NAMES:
        r["J_" + name] = "%.10f" % res["J_" + name]
        r["sec_" + name] = "%.2f" % res["sec_" + name]
        r["reach_" + name] = "/".join(str(x) for x in res["reach_" + name])
    for name in ("11s", "11r", "11lex", "00", "never"):
        r["gap_" + name] = "%.6e" % gap(res["J_" + name], Js)
    r["bound_gap"] = "%.6e" % ((Js - res["LB"]) / Js) if abs(Js) > 1e-12 else "nan"
    return r


def normalise_rows(rows):
    """Integer fields as integers and rows in the order of the grid (kept rows of an earlier run included)."""
    starts_order = {"common": 0, **{"rand%d" % k: k for k in range(1, 6)}}
    for r in rows:
        for col in ("n", "M", "K", "T", "feasible"):
            r[col] = int(r[col])
    return sorted(rows, key=lambda r: (r["n"], r["M"], r["K"], r["T"], starts_order[r["start_set"]]))


def summarise(rows, lines):
    feas = [r for r in rows if r["feasible"]]
    lines.append("Mean and maximum gaps (J_pi - J*)/J* by (n, T, M), over feasible instances (the common start and")
    lines.append("the five random starts together). Bound gap (J* - LB)/J* in the last columns.")
    hdr = "%-3s %-3s %-3s %-4s | %-22s %-22s %-22s %-22s %-22s | %-22s"
    lines.append(hdr % ("n", "T", "M", "inst", "11 safe mean/max", "11 risky mean/max", "11 lex mean/max",
                        "00 mean/max", "never mean/max", "bound gap mean/max"))
    keys = sorted({(r["n"], r["T"], r["M"]) for r in feas})
    for n, T, M in keys:
        sub = [r for r in feas if (r["n"], r["T"], r["M"]) == (n, T, M)]

        def mm(col):
            v = np.array([float(r[col]) for r in sub])
            return "%9.5f / %9.5f" % (v.mean(), v.max())

        lines.append("%-3d %-3d %-3d %-4d | %-22s %-22s %-22s %-22s %-22s | %-22s" % (
            n, T, M, len(sub), mm("gap_11s"), mm("gap_11r"), mm("gap_11lex"), mm("gap_00"), mm("gap_never"),
            mm("bound_gap")))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--check", action="store_true", help="validation only")
    ap.add_argument("--paths", type=int, default=20000, help="paths of the simulation check")
    ap.add_argument("--n", type=int, nargs="*", default=None, help="restrict to these village counts")
    ap.add_argument("--T", type=int, nargs="*", default=None, help="restrict to these horizons")
    ap.add_argument("--out", default=os.path.join(RESULTS, "exact_small"), help="output base name (no extension)")
    ap.add_argument("--append", action="store_true",
                    help="merge with the existing CSV: rows of the selected (n, T) are recomputed, others kept")
    a = ap.parse_args()
    if a.check:
        run_checks(a.paths)
        return
    rows, full, viol = [], [], []
    selected = [(n, T) for n, M, K, T, sname, starts in instances(a.n) if not a.T or T in a.T]
    if a.append and os.path.exists(a.out + ".csv"):
        with open(a.out + ".csv", newline="") as fh:
            rows = [r for r in csv.DictReader(fh) if (int(r["n"]), int(r["T"])) not in set(selected)]
    for n, M, K, T, sname, starts in instances(a.n):
        if a.T and T not in a.T:
            continue
        S = make_setting(n, M, K, T, KINDS[n], starts)
        print("== %s (%s)" % (S.name, sname), flush=True)
        try:
            res = run_instance(S)
        except MemoryError:
            res = dict(name=S.name, n=n, M=M, K=K, T=T, kinds=S.kinds, starts=starts, feasible=False,
                       note="out of memory", dense_bytes=0)
        if res.get("feasible", True) and "Jstar" in res:
            check_order(viol, res)
        r = row_of(res, sname)
        rows.append(r)
        full.append(res)
        print("  feasible %s %s" % (r["feasible"], res["note"]), flush=True)
        if r["feasible"]:
            print("  J* %s LB %s J_11s %s J_11r %s J_11lex %s J_00 %s J_never %s"
                  % (r["J_star"], r["LB"], r["J_11s"], r["J_11r"], r["J_11lex"], r["J_00"], r["J_never"]), flush=True)
        with open(a.out + ".csv", "w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=COLS)
            wr.writeheader()
            wr.writerows(rows)
    rows = normalise_rows(rows)
    with open(a.out + ".csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=COLS)
        wr.writeheader()
        wr.writerows(rows)
    lines = ["Exact optimum and exact policy costs on small instances (run R6). Generated by run_exact_small.py.",
             "Settings: data parameters of run_data_cases 'data' (u 0.20, v 0.68, l (0.001, 0.25), b (0.25, 0.10),",
             "a and g by kind), F0 = 4n, F = 2n, c0 = 0, truck loads 6 and 12, drone 1. Common start (1,0,1,0) and five",
             "random start sets per n (class 0 or 1 with probability 1/2, stock 0..6, road open with probability 0.9).",
             "Policies: 11 safe = Perturb 0.02 with prices (True, True); 11 risky = Perturb -0.02; 11 lex = Lex 1e-6 safe;",
             "00 = Perturb 0.02 with prices (False, False); never = no delivery. LB = Markov bound with charges (True, True).",
             "Dense state arrays: all label-consistent joint nodes, food and drones lost per layer (t = 0 .. T-1).", ""]
    summarise(rows, lines)
    lines.append("")
    lines.append("Order violations (LB <= J* <= J_pi, tolerance 1e-6 relative): %s" % (viol if viol else "none"))
    lines.append("")
    lines.append("Instances and sizes:")
    for r in rows:
        lines.append("  %-44s feasible %s, dense states per layer %s, reachable under 11 safe %s, seconds %s, note %s"
                     % (r["name"] + " " + r["start_set"], r["feasible"], r["dense_states"], r["reach_11s"],
                        r["total_seconds"], r["note"]))
    with open(a.out + ".txt", "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
