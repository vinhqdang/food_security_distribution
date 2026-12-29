"""Fleet look-ahead policy (MODEL.md section 6, "Looking ahead with the whole fleet").

Two base policies are index policies: a cost per option of each village, then the exact joint choice under the true
remaining trucks, drones and food. Fixed prices (Planner.fixed) and rule D (run_urgent_rule.UrgentPolicy) are the
bases. FleetPolicy compares candidate joint actions by simulated futures of the whole fleet:

  candidates: the fixed-price choice after adding k1 p_i + k2 p_i S_i to every truck option of village i (p_i: P(truck
              cut off next period), S_i: sum of p_j over villages ranked before i by their gain from a truck at the
              fixed prices), for k1 in K1, k2 in K2; rule D's choice; duplicates dropped.
  futures:    R futures from the depot's information state (the village graphs, not hidden states). W2 is drawn once
              per future and period, common to all villages; each village draws one of its edges with that W2 with
              probability e_w / P(W2|W). Food used and drones lost per edge are rebuilt from the outcome keys in the
              order of VillageGraph._build_layers. Cost of a period: the expected hunger opt_base of each chosen option.
              After the current period the actions follow a base policy (fixed prices or rule D) with the same tables.
  choice:     start from the base policy whose own continuation is cheaper; move to the candidate with the lowest value
              (the lower of its two mean continuations) only if its mean paired saving exceeds margin * one standard
              error. In the last period the choice is exact (knapsack on the expected hunger).

blind=True: in simulated futures, cut-off trucks do not reduce the trucks available in later periods; the real limits
of the current period are respected in both versions.

Knapsack: numba version of large.choose_joint (same DP, same forward pass, same tolerance and option order; the
capacities are capped at the number of villages and at the largest food total that can be used, which does not change
any value). check() compares the two on random instances with ties and on real decisions.

Random numbers of a decision come from np.random.default_rng([seed, t]); the same for all candidates and both bases.

Usage (from the src directory):
  python fleet.py --check       # the four checks; prints the numbers, raises AssertionError on failure
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse                                          # noqa: E402
import sys                                               # noqa: E402
import time                                              # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np                                       # noqa: E402
from numba import njit                                   # noqa: E402

import large as LG                                       # noqa: E402
from large import (LOAD, TYPES, CasePolicy, Hier, Planner, choose_joint, evaluate,  # noqa: E402
                   make_setting, simulate, uniforms)
import run_urgent_rule as RU                             # noqa: E402
from run_urgent_rule import PRIORITY, UrgentPolicy, tables  # noqa: E402
from run_large import SEED                               # noqa: E402
from village import VillageGraph                         # noqa: E402

FLEET_SEED = 7                 # seed of the simulated futures (fixed; never the test paths)
R_FUTURES = 200                # futures per decision in periods 1..; the one decision of period 0 uses R0
R0_FUTURES = 10000
K1 = (0, 1, 2, 4, 8)
K2 = (0, 10, 30, 100)
INF = np.inf
TOL = 1e-11
ACT_T = np.array([0, 1, 1, 0], dtype=np.int64)
ACT_D = np.array([0, 0, 0, 1], dtype=np.int64)
LOADA = np.array(LOAD, dtype=np.int64)


# ---------------------------------------------------------------- knapsack (numba twin of large.choose_joint)
@njit(cache=False)
def _knap(C, A, cnt, n, Mav, Kav, D, ws, outk):
    """Cheapest feasible joint action. Row i: options k < cnt[i] with costs C[i, k] and actions A[i, k]; rows are the
    villages in the order of choose_joint. Writes the chosen option index per row into outk; returns 0, or -1 if no
    joint action is feasible. Same suffix DP and forward pass as choose_joint. Only the capacities that rows 0..i-1 can
    leave are computed, and capacity beyond what rows i.. can use is cut to that amount: both leave every value unchanged."""
    Mv = min(Mav, n)
    Kv = min(Kav, n)
    big = np.zeros(n, dtype=np.int64)
    suf = np.zeros(n + 1, dtype=np.int64)              # largest food use of rows i..
    for i in range(n - 1, -1, -1):
        for k in range(cnt[i]):
            big[i] = max(big[i], LOADA[A[i, k]])
        suf[i] = suf[i + 1] + big[i]
    Dc = min(D, suf[0])
    K1_ = Kv + 1
    D1 = Dc + 1
    st = (Mv + 1) * K1_ * D1
    ws[n * st] = 0.0
    for i in range(n - 1, -1, -1):
        b0 = i * st
        b1 = (i + 1) * st
        pl, ph, pc = max(0, Mv - i), min(Mv, n - i), min(Mv, n - i - 1)
        ql, qh, qc = max(0, Kv - i), min(Kv, n - i), min(Kv, n - i - 1)
        rl, rh, rc = max(0, Dc - (suf[0] - suf[i])), min(Dc, suf[i]), min(Dc, suf[i + 1])
        for p in range(pl, ph + 1):
            for q in range(ql, qh + 1):
                o0 = b0 + (p * K1_ + q) * D1
                for r in range(rl, rh + 1):
                    ws[o0 + r] = INF
                for k in range(cnt[i]):
                    a = A[i, k]
                    dt = ACT_T[a]
                    dd = ACT_D[a]
                    dq = LOADA[a]
                    if dt > p or dd > q:
                        continue
                    c = C[i, k]
                    o1 = b1 + (min(p - dt, pc) * K1_ + min(q - dd, qc)) * D1
                    lo = max(rl, dq)
                    mid = min(rh, rc + dq)
                    x0 = ws[o0 + lo:o0 + mid + 1]
                    x1 = ws[o1 + lo - dq:o1 + mid - dq + 1]
                    for r in range(mid - lo + 1):
                        x0[r] = min(x0[r], x1[r] + c)
                    if mid < rh:
                        cc = ws[o1 + rc] + c
                        for r in range(max(lo, mid + 1), rh + 1):
                            if cc < ws[o0 + r]:
                                ws[o0 + r] = cc
    a = Mv
    b = Kv
    c = Dc
    for i in range(n):
        b0 = i * st
        b1 = (i + 1) * st
        pc, qc, rc = min(Mv, n - i - 1), min(Kv, n - i - 1), min(Dc, suf[i + 1])
        target = ws[b0 + (min(a, n - i) * K1_ + min(b, n - i)) * D1 + min(c, suf[i])]
        chosen = -1
        for k in range(cnt[i]):
            act = A[i, k]
            dt = ACT_T[act]
            dd = ACT_D[act]
            dq = LOADA[act]
            if a < dt or b < dd or c < dq:
                continue
            cand = C[i, k] + ws[b1 + (min(a - dt, pc) * K1_ + min(b - dd, qc)) * D1 + min(c - dq, rc)]
            if cand <= target + TOL:
                chosen = k
                a -= dt
                b -= dd
                c -= dq
                break
        if chosen < 0:
            return -1
        outk[i] = chosen
    return 0


def knap(C, A, cnt, Mav, Kav, D):
    """Python entry of _knap: arrays C (n, 4) float, A (n, 4) int, cnt (n,) int. Returns chosen option index per row."""
    n = C.shape[0]
    Mv, Kv = min(Mav, n), min(Kav, n)
    maxf = sum(int(max([LOAD[A[i, k]] for k in range(cnt[i])])) for i in range(n))
    ws = np.empty((n + 1) * (Mv + 1) * (Kv + 1) * (min(D, maxf) + 1))
    outk = np.empty(n, dtype=np.int64)
    ok = _knap(np.ascontiguousarray(C, dtype=np.float64), np.ascontiguousarray(A, dtype=np.int64),
               np.ascontiguousarray(cnt, dtype=np.int64), n, int(Mav), int(Kav), int(D), ws, outk)
    if ok < 0:
        raise RuntimeError("no feasible joint action")
    return outk.copy()


def knap_from_options(options, Mav, Kav, D):
    """Same as choose_joint(options, Mav, Kav, D) for options = [(acts, costs)], returning the actions."""
    n = len(options)
    w = max(len(a) for a, _ in options)
    C = np.zeros((n, w))
    A = np.zeros((n, w), dtype=np.int64)
    cnt = np.zeros(n, dtype=np.int64)
    for i, (acts, costs) in enumerate(options):
        cnt[i] = len(acts)
        A[i, :len(acts)] = acts
        C[i, :len(acts)] = costs
    k = knap(C, A, cnt, Mav, Kav, D)
    return [int(A[i, k[i]]) for i in range(n)]


# ---------------------------------------------------------------- simulated futures (numba)
@njit(cache=False)
def _base_sim(kind, s, W, nodes, n, TB, cX, cT, cD, cF, Mav, Kav, D, C, A, cnt, ws, outk, out_og):
    """Base policy's joint action at layer s from the given nodes. kind 0: fixed prices; kind 1: rule D.
    Writes the chosen global option id of each village into out_og. Returns 0 or -1."""
    ffix = TB[0]
    nopt = TB[1]
    optg_fix = TB[2]
    optg_rd = TB[3]
    ord_id = TB[4]
    ord_rd = TB[5]
    oact = TB[6]
    obase = TB[7]
    oQ = TB[8]
    ocut = TB[9]
    ocLost = TB[10]
    oload = TB[11]
    for pos in range(n):
        if kind == 1:
            v = ord_rd[pos]
        else:
            v = ord_id[pos]
        g = nodes[v]
        cnt[pos] = nopt[g]
        for k in range(nopt[g]):
            if kind == 1:
                og = optg_rd[g, k]
                ld = oload[og]
                cut = ocut[og]
                cost = oQ[og] + cT * cut + cD * ocLost[og] + cF * ld - cX * ld * cut
            else:
                og = optg_fix[g, k]
                cost = ffix[s, W, og]
            C[pos, k] = cost
            A[pos, k] = oact[og]
    ok = _knap(C, A, cnt, n, Mav, Kav, D, ws, outk)
    for pos in range(n):
        if kind == 1:
            v = ord_rd[pos]
            out_og[v] = optg_rd[nodes[v], outk[pos]]
        else:
            v = ord_id[pos]
            out_og[v] = optg_fix[nodes[v], outk[pos]]
    return ok


@njit(cache=False)
def _sim(R, t0, W0, nodes0, D0, lost0, mav0, og0, use_given, kind_base, blind, M, K, F, T, n, u, v,
         cX, cT, cD, cF, TB, Uw, Ue, ws, costs):
    """Expected hunger cost of R futures from layer t0. Layer t0 uses og0 (candidate options) if use_given, else the
    base policy with the real trucks mav0; later layers use the base policy with the trucks left (M if blind)."""
    nZ = TB[12]
    eS = TB[13]
    eC = TB[14]
    eW2 = TB[15]
    eP = TB[16]
    eU = TB[17]
    eL = TB[18]
    obase = TB[7]
    nodes = np.empty(n, dtype=np.int64)
    C = np.zeros((n, 4))
    A = np.zeros((n, 4), dtype=np.int64)
    cnt = np.zeros(n, dtype=np.int64)
    outk = np.zeros(n, dtype=np.int64)
    out_og = np.zeros(n, dtype=np.int64)
    for r in range(R):
        for i in range(n):
            nodes[i] = nodes0[i]
        D = D0
        lost = lost0
        W = W0
        total = 0.0
        for s in range(t0, T):
            j = s - t0
            if s == t0 and use_given:
                for i in range(n):
                    out_og[i] = og0[i]
            else:
                sumZ = 0
                for i in range(n):
                    sumZ += int(nZ[nodes[i]])
                if s == t0:
                    mv = mav0
                elif blind:
                    mv = M
                else:
                    mv = M - sumZ
                    if mv < 0:
                        mv = 0
                kv = K - lost
                ok = _base_sim(kind_base, s, W, nodes, n, TB, cX, cT, cD, cF, mv, kv, D, C, A, cnt, ws, outk,
                               out_og)
                if ok < 0:
                    raise RuntimeError("no feasible joint action in a simulated future")
            for i in range(n):
                total += obase[out_og[i]]
            if s < T - 1:
                p1 = u if W == 0 else v
                W2 = 1 if Uw[r, j] < p1 else 0
                used = 0
                lnew = 0
                for i in range(n):
                    og = out_og[i]
                    tot = 0.0
                    for e in range(eS[og], eS[og + 1]):
                        if eW2[e] == W2:
                            tot += eP[e]
                    target = Ue[r, j, i] * tot
                    cum = 0.0
                    ch = -1
                    last = -1
                    for e in range(eS[og], eS[og + 1]):
                        if eW2[e] == W2:
                            last = e
                            cum += eP[e]
                            if cum >= target:
                                ch = e
                                break
                    if ch < 0:
                        ch = last
                    if ch < 0:
                        raise RuntimeError("no edge for the drawn water")
                    nodes[i] = eC[ch]
                    used += eU[ch]
                    lnew += eL[ch]
                D = D - used + F
                lost += lnew
                W = W2
        costs[r] = total
    return costs


# ---------------------------------------------------------------- tables of a planner (global arrays)
class FleetTables:
    """Global arrays of the true village graphs of a planner, one block per (village type, layer): nodes, options,
    edges, fixed-price costs by (layer, water), rule D costs by h. Built once per planner."""

    def __init__(self, pl: Planner):
        self.pl = pl
        self.n, self.T = pl.n, pl.T
        self.M, self.K, self.F = pl.p.M, pl.p.K, pl.p.F
        self.u, self.v = float(pl.p.u), float(pl.p.v)
        self.tyv = np.array([TYPES.index(tp) for tp in pl.vtype], dtype=np.int64)
        T = self.T
        present = sorted(set(pl.vtype), key=TYPES.index)
        self.node_off = np.zeros((3, T + 1), dtype=np.int64)
        self.opt_off = np.zeros((3, T + 1), dtype=np.int64)
        blocks = {}
        nn_tot = no_tot = 0
        for tp in TYPES:
            ty = TYPES.index(tp)
            for s in range(T):
                if tp in present:
                    Ls = pl.lay("true", tp).lay[s]
                    blocks[(ty, s)] = Ls
                    self.node_off[ty, s] = nn_tot
                    self.opt_off[ty, s] = no_tot
                    nn_tot += Ls.nn
                    no_tot += Ls.no
                else:
                    self.node_off[ty, s] = nn_tot
                    self.opt_off[ty, s] = no_tot
        N, O = nn_tot, no_tot
        self.N, self.O = N, O
        nZ = np.zeros(N)
        nopt = np.zeros(N, dtype=np.int64)
        optg_fix = np.zeros((N, 4), dtype=np.int64)
        optg_rd = np.zeros((N, 4), dtype=np.int64)
        oact = np.zeros(O, dtype=np.int64)
        obase = np.zeros(O)
        ocLost = np.zeros(O)
        oload = np.zeros(O)
        ocut = np.zeros(O)
        self.oQ = {}
        eS_cnt = np.zeros(O, dtype=np.int64)
        eC, eW2, eP, eU, eL = [], [], [], [], []
        self._graphs = {}
        for (ty, s), Ls in blocks.items():
            tp = TYPES[ty]
            g = pl.graphs[("true", tp)]
            self._graphs[(ty, s)] = g
            no_, nn_ = Ls.no, Ls.nn
            no0, nn0 = self.opt_off[ty, s], self.node_off[ty, s]
            pad = Ls.pad
            valid = pad >= 0
            nopt[nn0:nn0 + nn_] = valid.sum(1)
            optg_fix[nn0:nn0 + nn_] = np.where(valid, pad + no0, 0)
            rd = np.zeros((nn_, 4), dtype=np.int64)
            for li in range(nn_):
                pv = pad[li][valid[li]]
                pv = pv[np.argsort([-LOAD[a] for a in Ls.opt_act[pv]], kind="stable")]
                rd[li, :len(pv)] = pv + no0
            optg_rd[nn0:nn0 + nn_] = rd
            nZ[nn0:nn0 + nn_] = Ls.nZ
            oact[no0:no0 + no_] = Ls.opt_act
            obase[no0:no0 + no_] = Ls.base
            ocLost[no0:no0 + no_] = Ls.cLost
            oload[no0:no0 + no_] = np.array(LOAD, float)[Ls.opt_act]
            if s < T - 1:
                nZn = blocks[(ty, s + 1)].nZ
                ocut[no0:no0 + no_] = Ls.isTruck * np.bincount(Ls.e_opt, weights=Ls.e_w * nZn[Ls.e_child],
                                                               minlength=no_)
                child_gid = self.node_off[ty, s + 1] + Ls.e_child
                eS_cnt[no0:no0 + no_] = np.bincount(Ls.e_opt, minlength=no_)
                used, lost = self._news(g, s, Ls)
                eC.append(child_gid)
                eW2.append(np.asarray(g.layers[s + 1].nw, dtype=np.int64)[Ls.e_child])
                eP.append(Ls.e_w.copy())
                eU.append(used)
                eL.append(lost)
        self.nopt, self.optg_fix, self.optg_rd = nopt, optg_fix, optg_rd
        self.nZ, self.oact, self.obase, self.ocLost, self.oload, self.ocut = nZ, oact, obase, ocLost, oload, ocut
        self.eS = np.concatenate([[0], np.cumsum(eS_cnt)]).astype(np.int64)
        cat = lambda xs, dt: (np.concatenate(xs).astype(dt) if xs else np.zeros(0, dtype=dt))  # noqa: E731
        self.eC = cat(eC, np.int64)
        self.eW2 = cat(eW2, np.int64)
        self.eP = cat(eP, float)
        self.eU = cat(eU, np.int64)
        self.eL = cat(eL, np.int64)
        self.ord_id = np.arange(self.n, dtype=np.int64)
        self.ord_rd = np.array(sorted(range(self.n), key=lambda i: (PRIORITY[pl.vtype[i]], i)), dtype=np.int64)
        self.ffix = self._fixed_prices()

    def _news(self, g, s, Ls):
        """Food used and drones lost per edge, in the order of VillageGraph._build_layers."""
        used, lost = [], []
        Lg = g.layers[s]
        for li, nid in enumerate(Lg.ids):
            for act in sorted(g.node_opts[nid].keys()):
                od = g.node_opts[nid][act]
                for key, o in od["outs"].items():
                    for _, (cid, wt) in o["children"].items():
                        kind = key[0]
                        if kind == "T1":
                            used.append(LOAD[act])
                            lost.append(0)
                        elif kind == "Dl":
                            used.append(1)
                            lost.append(1)
                        elif kind == "D":
                            used.append(1)
                            lost.append(0)
                        else:
                            used.append(0)
                            lost.append(0)
        assert len(used) == len(Ls.e_opt), "edge order does not match VillageGraph._build_layers"
        return np.array(used, dtype=np.int64), np.array(lost, dtype=np.int64)

    def _fixed_prices(self):
        """ffix[t, W, option]: option costs of Planner.fixed at layer t with water W (f of evaluate, no current
        charges), for the options of layer t; other layers are not used."""
        pl, T = self.pl, self.T
        out = np.zeros((T, 2, self.O))
        lays = {tp: pl.lay("true", tp) for tp in set(pl.vtype)}
        for t in range(T):
            x = pl._warm("true", True, True, t)
            for W in (0, 1):
                hier = Hier(T, t, W, pl.Pw, "markov")
                roots = {tp: np.zeros(lays[tp].lay[t].nn) for tp in lays}
                _, _, store = evaluate(lays, roots, hier, x, np.zeros(T - t), 0.0, pl.p.M, True, True, grad=False)
                for tp in lays:
                    ty = TYPES.index(tp)
                    f = store[tp][0][0][:, 0]
                    o0 = self.opt_off[ty, t]
                    out[t, W, o0:o0 + len(f)] = f
        return out

    def qh(self, h):
        """Rule D's lookahead costs for h (run_urgent_rule.tables), global option array."""
        if h not in self.oQ:
            store, out = {}, np.zeros(self.O)
            for tp in set(self.pl.vtype):
                ty = TYPES.index(tp)
                tb = tables(self.pl, "true", tp, h, store)
                for s in range(self.T):
                    o0 = self.opt_off[ty, s]
                    out[o0:o0 + len(tb[s][0])] = tb[s][0]
            self.oQ[h] = out
        return self.oQ[h]

    def gid(self, i, nid, t):
        g = self.pl.graph_of("true", i)
        assert g.nodes_t[nid] == t, "node layer does not match the period"
        return self.node_off[self.tyv[i], t] + g.local[nid]

    def bundle(self, h):
        return (self.ffix, self.nopt, self.optg_fix, self.optg_rd, self.ord_id, self.ord_rd, self.oact, self.obase,
                self.qh(h), self.ocut, self.ocLost, self.oload, self.nZ, self.eS, self.eC, self.eW2, self.eP,
                self.eU, self.eL)

    def max_ws(self):
        n = self.n
        maxf = max(LOAD) * n                       # largest food total any joint action can use
        return np.empty((n + 1) * (min(self.M, n) + 1) * (min(self.K, n) + 1) * (maxf + 1))

    def sim(self, R, t0, W0, nodes0, D0, lost0, mav0, og0, kind_base, blind, Uw, Ue, h, x, ws=None):
        """Mean-free futures: costs (R,) of the base policy kind_base (og0 None) or of the given options og0 at t0."""
        cX, cT, cD, cF = x
        costs = np.zeros(R)
        ws = self.max_ws() if ws is None else ws
        og = np.zeros(self.n, dtype=np.int64) if og0 is None else np.asarray(og0, dtype=np.int64)
        _sim(R, t0, W0, np.asarray(nodes0, dtype=np.int64), int(D0), int(lost0), int(mav0), og,
             og0 is not None, kind_base, blind, self.M, self.K, self.F, self.T, self.n, self.u, self.v,
             float(cX), float(cT), float(cD), float(cF), self.bundle(h), Uw, Ue, ws, costs)
        return costs


_TABLES = {}


def tables_of(pl: Planner) -> FleetTables:
    """Tables of a planner, kept for the most recent planner only (a worker may move on to another case)."""
    key = id(pl)
    if key not in _TABLES:
        _TABLES.clear()
        _TABLES[key] = (pl, FleetTables(pl))
    return _TABLES[key][1]


# ---------------------------------------------------------------- the policy
class FleetPolicy(CasePolicy):
    """Fleet look-ahead (see the module docstring). Decisions are memoised on (t, nodes, Z, D, lost)."""

    def __init__(self, pl: Planner, h: int, x, R=R_FUTURES, margin=1.0, blind=False, seed=FLEET_SEED,
                 R0=R0_FUTURES):
        super().__init__(pl, "fixed_price")
        self.tb = tables_of(pl)
        self.h, self.x = h, tuple(x)
        self.R, self.R0, self.margin, self.blind, self.seed = R, R0, margin, blind, seed
        self.memo, self.rng_cache = {}, {}
        self.n, self.T = pl.n, pl.T
        self.decisions = []       # per computed decision: (t, chosen label, moved)

    def _draws(self, t):
        if t not in self.rng_cache:
            R = self.R0 if t == 0 else self.R
            rng = np.random.default_rng([self.seed, t])
            self.rng_cache[t] = (rng.uniform(size=(R, self.T)), rng.uniform(size=(R, self.T, self.n)))
        return self.rng_cache[t]

    def act(self, t, W, Z, D, lost):
        self.calls += 1
        key = (t, tuple(self.nodes), tuple(Z), D, lost)
        if key not in self.memo:
            self.memo[key] = self._decide(t, W, Z, D, lost)
        self.acts = list(self.memo[key])
        return list(self.acts)

    def _mats(self, g, t, W):
        tb = self.tb
        OG = tb.optg_fix[g]
        A = tb.oact[OG]
        cnt = tb.nopt[g]
        C_F = tb.ffix[t, W][OG]
        C_B = tb.obase[OG]
        return OG, A, cnt, C_F, C_B

    def _decide(self, t, W, Z, D, lost):
        pl, tb, n, T = self.pl, self.tb, self.n, self.T
        g = np.array([tb.gid(i, self.nodes[i], t) for i in range(n)], dtype=np.int64)
        Mav = pl.p.M - int(sum(Z))
        Kav = pl.p.K - lost
        OG, A, cnt, C_F, C_B = self._mats(g, t, W)
        ar = np.arange(n)
        if t == T - 1:
            k = knap(C_B, A, cnt, Mav, Kav, D)
            og = OG[ar, k]
            self.decisions.append((t, "exact", False))
            return [int(tb.oact[o]) for o in og]
        kF = knap(C_F, A, cnt, Mav, Kav, D)
        perm = tb.ord_rd
        OGr = tb.optg_rd[g]                            # rule D's own option order: larger load first
        cX, cT, cD, cF = self.x
        ld, cut, lo = tb.oload[OGr], tb.ocut[OGr], tb.ocLost[OGr]
        C_D = tb.qh(self.h)[OGr] + cT * cut + cD * lo + cF * ld - cX * ld * cut
        kp = knap(C_D[perm], tb.oact[OGr][perm], cnt[perm], Mav, Kav, D)
        kD = np.empty(n, dtype=np.int64)
        kD[perm] = kp
        og_F = OG[ar, kF]
        og_D = OGr[ar, kD]
        # penalties of the candidates: p_i = P(truck cut off next period) of the larger truck option of village i
        truck = ((A == 1) | (A == 2)) & (np.arange(4)[None, :] < cnt[:, None])
        p = np.zeros(n)
        gain = np.full(n, -INF)
        for i in range(n):
            ks = np.flatnonzero(truck[i])
            if len(ks) == 0:
                continue
            k_big = ks[np.argmax(A[i, ks])]
            p[i] = tb.ocut[OG[i, k_big]]
            k_none = np.flatnonzero((A[i] == 0) & (np.arange(4) < cnt[i]))[0]
            gain[i] = C_F[i, k_none] - C_F[i, ks].min()
        rank = sorted(range(n), key=lambda i: (-gain[i], i))
        S = np.zeros(n)
        acc = 0.0
        for i in rank:
            S[i] = acc
            acc += p[i]
        cands, seen = [], set()
        for og in (og_F, og_D):
            tup = tuple(int(o) for o in og)
            if tup not in seen:
                seen.add(tup)
                cands.append(tup)
        for k1 in K1:
            for k2 in K2:
                pen = (k1 * p + k2 * p * S)[:, None] * truck
                kc = knap(C_F + pen, A, cnt, Mav, Kav, D)
                tup = tuple(int(o) for o in OG[ar, kc])
                if tup not in seen:
                    seen.add(tup)
                    cands.append(tup)
        Uw, Ue = self._draws(t)
        res = []
        for tup in cands:
            c0 = tb.sim(len(Uw), t, W, g, D, lost, Mav, np.array(tup), 0, self.blind, Uw, Ue, self.h, self.x)
            c1 = tb.sim(len(Uw), t, W, g, D, lost, Mav, np.array(tup), 1, self.blind, Uw, Ue, self.h, self.x)
            res.append((c0, c1))
        i_F, i_D = cands.index(tuple(int(o) for o in og_F)), cands.index(tuple(int(o) for o in og_D))
        # start: the base policy whose own continuation is cheaper
        start = i_F if res[i_F][0].mean() <= res[i_D][1].mean() else i_D
        def value(j):
            m0, m1 = res[j][0].mean(), res[j][1].mean()
            return (m0, 0) if m0 <= m1 else (m1, 1)
        v_s, b_s = value(start)
        best = min(range(len(cands)), key=lambda j: (value(j)[0], j))
        v_b, b_b = value(best)
        choice, moved = start, False
        if best != start and v_b < v_s:
            d = res[start][b_s] - res[best][b_b]
            se = d.std(ddof=1) / np.sqrt(len(d))
            if d.mean() > self.margin * se:
                choice, moved = best, True
        self.decisions.append((t, "start_F" if start == i_F else "start_D", moved))
        return [int(tb.oact[o]) for o in cands[choice]]


# ---------------------------------------------------------------- planners and parameters for checks and runs
def planner_for(S):
    """Planner of a setting with the true village graphs only (what FleetPolicy, fixed prices and rule D use)."""
    graphs = {("true", tp): VillageGraph(S.tparams[tp], "true") for tp in set(S.vtype)}
    return Planner(S.common, S.n, graphs, S.vtype)


def rule_d_of(case):
    """(h, x) of rule D for a case name: n10_base / n20_base from urgent_rule.csv, the others from data_cases.csv."""
    import csv
    fn = "urgent_rule.csv" if case.endswith("_base") else "data_cases.csv"
    path = os.path.join(HERE, "..", "results", fn)
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            if row["case"] == case:
                return int(row["h"]), (float(row["c_X"]), float(row["c_T"]), float(row["c_D"]), float(row["c_F"]))
    raise KeyError(case)


def _se(d):
    return d.std(ddof=1) / np.sqrt(len(d))


def check_knapsack(seed=SEED + 4):
    """Check 1: numba knapsack against choose_joint on random instances with ties, and on real decisions."""
    rng = np.random.default_rng([seed, 1])
    mism = 0
    for _ in range(2000):
        n = int(rng.integers(1, 7))
        Mav, Kav, D = int(rng.integers(0, 4)), int(rng.integers(0, 5)), int(rng.integers(0, 25))
        options = []
        for _i in range(n):
            others = [a for a in (1, 2, 3) if rng.uniform() < 0.6]
            acts = [0] + others
            rng.shuffle(acts)
            costs = rng.integers(0, 5, size=len(acts)) * 0.5
            options.append((acts, costs))
        ref = choose_joint(options, Mav, Kav, D)
        got = knap_from_options(options, Mav, Kav, D)
        mism += ref != got
    print("check 1a: random instances with ties: %d, mismatches with choose_joint %d" % (2000, mism))
    assert mism == 0, "knapsack differs from choose_joint on random instances"

    counts = {"fixed": [0, 0], "rule D": [0, 0]}
    tag = ["fixed"]
    orig = choose_joint

    def checked(options, Mav, Kav, D, tol=1e-11):
        ref = orig(options, Mav, Kav, D, tol)
        got = knap_from_options(options, Mav, Kav, D)
        counts[tag[0]][0] += 1
        counts[tag[0]][1] += ref != got
        return ref

    S = data_setting_for_check(10, "data")
    pl = planner_for(S)
    U = uniforms(np.random.default_rng(seed), 150, S.common.T, S.n)
    LG.choose_joint = checked
    RU.choose_joint = checked
    try:
        tag[0] = "fixed"
        simulate(S, CasePolicy(pl, "fixed_price"), U, strict=True)
        h, x = rule_d_of("n10_data")
        tag[0] = "rule D"
        simulate(S, UrgentPolicy(pl, {}, h, x), U, strict=True)
    finally:
        LG.choose_joint = orig
        RU.choose_joint = orig
    for name, (c, m) in counts.items():
        print("check 1b: real decisions of %s, n10 data, seed %d: %d decisions, mismatches %d"
              % (name, seed, c, m))
        assert c >= 500 and m == 0, "knapsack differs on real decisions of " + name
    return pl, S


def data_setting_for_check(n, variant):
    from run_data_cases import data_setting
    return data_setting(n, variant)


def check_futures(seed=SEED + 4, R=20000, paths=2000):
    """Check 2: mean cost of each base policy from the initial state, futures against simulate."""
    out = []
    for n in (10, 20):
        S = data_setting_for_check(n, "data")
        pl = planner_for(S)
        tb = tables_of(pl)
        p = S.common
        T = p.T
        nodes0 = tb.node_off[tb.tyv, 0]
        rng = np.random.default_rng([FLEET_SEED, 2, n])
        Uw, Ue = rng.uniform(size=(R, T)), rng.uniform(size=(R, T, n))
        U = uniforms(np.random.default_rng(seed), paths, T, n)
        h, x = rule_d_of("n%d_data" % n)
        for name, kind, pol in (("fixed prices", 0, lambda: CasePolicy(pl, "fixed_price")),
                                ("rule D", 1, lambda: UrgentPolicy(pl, {}, h, x))):
            t0 = time.time()
            f = tb.sim(R, 0, p.W0, nodes0, p.cumF(0), 0, p.M, None, kind, False, Uw, Ue, h, x)
            real = simulate(S, pol(), U, strict=True)[0]
            diff = f.mean() - real.mean()
            comb = np.sqrt(_se(f) ** 2 + _se(real) ** 2)
            line = ("check 2: n=%d data, %s: futures %.3f (se %.3f, %d futures), simulate %.3f (se %.3f, %d paths), "
                    "difference %.3f = %.2f combined se (%.1f s)"
                    % (n, name, f.mean(), _se(f), R, real.mean(), _se(real), paths, diff, diff / comb,
                       time.time() - t0))
            print(line, flush=True)
            out.append(line)
            assert abs(diff) <= 3 * comb, "futures and simulate differ by more than 3 combined standard errors"
    return out


def check_blind_parity(seed=SEED + 4, paths=200):
    """Check 3: blind and non-blind futures give the same costs when no truck can be cut off (a = (0, 0))."""
    S = data_setting_for_check(10, "data")
    tp_ = {t: S.tparams[t].with_(a=(0.0, 0.0)) for t in TYPES}
    from large import Setting
    S2 = Setting("n10_noroadcut", S.n, S.common, tp_, S.vtype)
    assert all(tp_[t].check_monotone() for t in TYPES)
    pl = planner_for(S2)
    U = uniforms(np.random.default_rng(seed), paths, S2.common.T, S2.n)
    h, x = rule_d_of("n10_data")
    c_nb = simulate(S2, FleetPolicy(pl, h, x, blind=False), U, strict=True)[0]
    c_b = simulate(S2, FleetPolicy(pl, h, x, blind=True), U, strict=True)[0]
    dev = float(np.max(np.abs(c_nb - c_b)))
    print("check 3: a = (0, 0), n10, %d paths: mean blind %.6f, mean not blind %.6f, max abs difference %.2e"
          % (paths, c_b.mean(), c_nb.mean(), dev))
    assert dev <= 1e-9, "blind and non-blind differ although no truck can be cut off"
    return dev


def check_edges(seed=SEED + 4):
    """Check 4: for every option and water W2, the edge probabilities sum to P(W2|W); per option they sum to 1."""
    worst = 0.0
    n_opts = 0
    for n in (10, 20):
        S = data_setting_for_check(n, "data")
        pl = planner_for(S)
        for tp in sorted(set(S.vtype)):
            g = pl.graphs[("true", tp)]
            for s in range(pl.T - 1):
                Lg = g.layers[s]
                no = len(Lg.opt_act)
                nodeW = np.asarray(Lg.nw)[np.asarray(Lg.opt_node)]
                e_w2 = np.asarray(g.layers[s + 1].nw)[np.asarray(Lg.e_child)]
                for w2 in (0, 1):
                    sums = np.bincount(np.asarray(Lg.e_opt)[e_w2 == w2], weights=np.asarray(Lg.e_w)[e_w2 == w2],
                                       minlength=no)
                    expect = pl.Pw[nodeW, w2]
                    worst = max(worst, float(np.max(np.abs(sums - expect))))
                tot = np.bincount(np.asarray(Lg.e_opt), weights=np.asarray(Lg.e_w), minlength=no)
                worst = max(worst, float(np.max(np.abs(tot - 1.0))))
                n_opts += no
    print("check 4: edge probabilities of %d options (n10 and n20 data, all types, layers 0..T-2): largest deviation "
          "from P(W2|W) or from 1: %.2e" % (n_opts, worst))
    assert worst <= 1e-9, "edge probabilities do not sum to P(W2|W)"
    return worst


def run_checks():
    t0 = time.time()
    check_knapsack()
    check_edges()
    check_blind_parity()
    check_futures()
    print("all checks passed in %.0f s" % (time.time() - t0))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--check", action="store_true", help="run the four checks")
    a = ap.parse_args()
    if a.check:
        run_checks()
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
