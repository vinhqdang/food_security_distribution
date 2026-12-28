"""Scaled-up price policy (MODEL.md sections 5 and 6): village types, bounds with prices on the water history,
a joint action choice by a multiple-choice knapsack DP, and re-pricing from the actual state.

Built on village.VillageGraph (one graph per village type and per planning model). model.py, village.py, bound.py,
policy.py and run.py are not changed.

Price structure (class Hier). A subproblem starts at layer t0 with observed water Wt0. Prices of layer s are indexed
by the water history from t0 to s ('tree': 2^(s-t0) values) or by the current water only ('markov': 2 values).
Value arrays are V[node, h]; the child index ci[h, w] is 2h+w (tree) or w (markov), so one code path runs both.

Bound (Proposition 2 for the subproblem): sum over villages of their values at their current nodes, minus the
expected prices of M trucks, K_t drones and D_t + F_{t+1} + ... + F_s food in each period s.

Choice: cheapest joint action under the true remaining trucks, drones and food, with the current period's charges
removed (the true limits already impose current scarcity). Exact DP over (trucks, drones, food): choose_joint.
"""
from __future__ import annotations

import itertools
import time
from types import SimpleNamespace

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix

from model import CAP, Params, draw_water, enum_village_draw, hunger_cost
from village import VillageGraph, myopic_costs

INF = np.inf
TYPES = ("safe", "exposed", "refuge")
TYPE_KW = {"safe": dict(a=(0.02, 0.15)), "exposed": dict(a=(0.05, 0.5)), "refuge": dict(g=(0.1, 0.5))}
VARIANTS = ("base", "trucks2", "food2", "strong")
ACTION_TRUCK = (0, 1, 1, 0)   # truck sent for actions 1, 2
ACTION_DRONE = (0, 0, 0, 1)
LOAD = (0, 6, 12, 1)          # food loaded by action 0..3 (truck 6, truck 12, drone 1)


# ---------------------------------------------------------------- settings
def type_counts(n):
    """Equal shares as far as possible; the first types get the remainder (safe first, then exposed)."""
    base, rem = divmod(n, 3)
    counts = {t: base for t in TYPES}
    for t in TYPES[:rem]:
        counts[t] += 1
    return counts


class Setting:
    """A case: n villages, common resources and parameters, type Params (a, g per type), type of each village."""

    def __init__(self, name, n, common, tparams, vtype):
        self.name, self.n, self.common, self.tparams, self.vtype = name, n, common, tparams, vtype


def make_setting(n, variant="base"):
    assert variant in VARIANTS
    base = Params()
    M, K = round(n / 3), round(2 * n / 3)          # 1 truck, 2 drones per three villages
    F0, F = 4 * n, 2 * n                           # 12 and 6 units per three villages
    common = base.with_(n=n, M=M, K=K, F0=F0, F=F)
    if variant == "trucks2":
        common = common.with_(M=2 * M)
    if variant == "food2":
        common = common.with_(F=2 * F)
    tparams = {}
    for t in TYPES:
        p = common.with_(**TYPE_KW[t])
        if variant == "strong":
            p = p.with_(a=(p.a[0], p.a[1] + 0.2), g=(p.g[0], p.g[1] + 0.2))
        tparams[t] = p
    counts = type_counts(n)
    vtype = [t for t in TYPES for _ in range(counts[t])]
    return Setting(f"n{n}_{variant}", n, common, tparams, vtype)


# ---------------------------------------------------------------- layered arrays of one graph
class Layered:
    """Per-layer arrays of one VillageGraph in the form the vectorised recursion needs."""

    def __init__(self, g: VillageGraph):
        self.g = g
        self.T = g.T
        self.Pw = np.asarray(g.Pw)
        self.lay = []
        for s in range(self.T):
            Lg = g.layers[s]
            nn, no = len(Lg.ids), len(Lg.opt_act)
            cnt = np.diff(np.append(np.asarray(Lg.opt_start), no))
            assert cnt.max() <= 4
            pad = np.full((nn, 4), -1, dtype=int)
            for k in range(4):
                pad[:, k] = np.where(cnt > k, np.asarray(Lg.opt_start) + k, -1)
            valid = pad >= 0
            d = dict(nn=nn, no=no, nZ=np.asarray(Lg.nZ, float), pad=pad, valid=valid,
                     idx=np.where(valid, pad, 0), opt_node=np.asarray(Lg.opt_node, dtype=int),
                     opt_act=np.asarray(Lg.opt_act, dtype=int), base=np.asarray(Lg.opt_base, float),
                     cLost=np.asarray(Lg.opt_cLost, float), cUsed=np.asarray(Lg.opt_cUsed, float),
                     isTruck=np.asarray(Lg.opt_isTruck, float), isDrone=np.asarray(Lg.opt_isDrone, float),
                     q=np.asarray(Lg.opt_q, float))
            if s < self.T - 1:
                ne = len(Lg.e_opt)
                e_opt = np.asarray(Lg.e_opt, dtype=int)
                d.update(ne=ne, e_opt=e_opt, e_node=np.asarray(Lg.e_node, dtype=int),
                         e_child=np.asarray(Lg.e_child, dtype=int), e_w=np.asarray(Lg.e_w, float),
                         e_w2=np.asarray(g.layers[s + 1].nw, dtype=int)[np.asarray(Lg.e_child, dtype=int)],
                         A=csr_matrix((np.ones(ne), (e_opt, np.arange(ne))), shape=(no, ne)))
            self.lay.append(SimpleNamespace(**d))


# ---------------------------------------------------------------- price structure
class Hier:
    """Price indexing from start layer t0 with start water Wt0 ('tree' or 'markov')."""

    def __init__(self, T, t0, Wt0, Pw, mode):
        assert mode in ("tree", "markov")
        self.mode, self.t0, self.Wt0, self.Pw = mode, t0, Wt0, np.asarray(Pw)
        self.nS = T - t0
        self.H, self.labs, self.ci = [], [], []
        for j in range(self.nS):
            if mode == "markov":
                H = 1 if j == 0 else 2
                labs = np.array([Wt0]) if j == 0 else np.array([0, 1])
                ci = np.tile(np.array([0, 1]), (H, 1))
            else:
                H = 2 ** j
                labs = np.array([Wt0]) if j == 0 else np.arange(H) & 1
                ci = 2 * np.arange(H)[:, None] + np.array([0, 1])[None, :]
            self.H.append(H)
            self.labs.append(labs)
            self.ci.append(ci)
        self.dim = 3 * self.nS * 2 if mode == "markov" else 3 * sum(self.H)

    def expand(self, x):
        """Packed vector -> (mu, nu, eta); each is a list over j of arrays of length H[j]."""
        x = np.asarray(x, float)
        if self.mode == "markov":
            x3 = x.reshape(3, self.nS, 2)
            return tuple([x3[k, j][self.labs[j]] for j in range(self.nS)] for k in range(3))
        out, off = [], 0
        for k in range(3):
            lst = []
            for j in range(self.nS):
                lst.append(x[off:off + self.H[j]])
                off += self.H[j]
            out.append(lst)
        return tuple(out)

    def pack(self, lists):
        """(mu, nu, eta) full arrays -> packed vector."""
        if self.mode == "markov":
            x3 = np.zeros((3, self.nS, 2))
            for k in range(3):
                for j in range(self.nS):
                    x3[k, j][self.labs[j]] = lists[k][j]
            return x3.reshape(-1)
        return np.concatenate([np.concatenate(lists[k]) for k in range(3)])

    def reduce(self, grads):
        """Gradient w.r.t. the full arrays -> gradient w.r.t. the packed vector."""
        if self.mode == "markov":
            g3 = np.zeros((3, self.nS, 2))
            for k in range(3):
                for j in range(self.nS):
                    g3[k, j] = np.bincount(self.labs[j], weights=grads[k][j], minlength=2)
            return g3.reshape(-1)
        return np.concatenate([np.concatenate(grads[k]) for k in range(3)])


# ---------------------------------------------------------------- bound and subgradient
def evaluate(lays, roots, hier: Hier, x, Dfood, Kt, M, zc, lf, grad=True):
    """Bound of the subproblem at packed prices x (Proposition 2 with the subproblem's resources).

    lays: type -> Layered; roots: type -> counts over the nodes of layer t0 (one per village);
    Dfood[j]: food available for period t0+j; Kt: drones alive; M: trucks; zc / lf: include the cut-off-truck /
    lost-drone future charges. Returns (B, gradient or None, store) with store[type][j] = (f, chosen): f are option
    costs without the current period's charges, chosen the minimising option per (node, history)."""
    nS, H, ci, Pw = hier.nS, hier.H, hier.ci, hier.Pw
    mu, nu, eta = hier.expand(x)
    Pl = [Pw[hier.labs[j]] for j in range(nS)]
    pi = [np.ones(1)]
    for j in range(nS - 1):
        pi.append(np.bincount(ci[j].ravel(), weights=(pi[j][:, None] * Pl[j]).ravel(), minlength=H[j + 1]))
    Gnu = [np.zeros(H[j]) for j in range(nS)]
    Geta = [np.zeros(H[j]) for j in range(nS)]
    for j in range(nS - 2, -1, -1):
        if lf:
            Gnu[j] = (Pl[j] * (nu[j + 1] + Gnu[j + 1])[ci[j]]).sum(1)
        Geta[j] = (Pl[j] * (eta[j + 1] + Geta[j + 1])[ci[j]]).sum(1)
    rootval = 0.0
    store = {}
    for name, Lz in lays.items():
        rc = roots[name]
        Vn = None
        st = [None] * nS
        for j in range(nS - 1, -1, -1):
            Ls = Lz.lay[hier.t0 + j]
            if j < nS - 1 and hier.mode == "markov":
                # the child's index is its own water label, whatever the history: one value per edge
                vals = (Vn[Ls.e_child, Ls.e_w2] * Ls.e_w)[:, None]
                csum = (Ls.A @ vals)
            elif j < nS - 1:
                idx = ci[j][:, Ls.e_w2].T                          # (ne, H_j) child history index
                vals = Vn[Ls.e_child[:, None], idx] * Ls.e_w[:, None]
                csum = Ls.A @ vals
            else:
                csum = 0.0
            f = (Ls.base[:, None] + Ls.cLost[:, None] * Gnu[j][None, :]
                 + Ls.cUsed[:, None] * Geta[j][None, :] + csum)
            Q = (f + Ls.isTruck[:, None] * mu[j][None, :] + Ls.isDrone[:, None] * nu[j][None, :]
                 + Ls.q[:, None] * eta[j][None, :])
            Qg = np.where(Ls.valid[:, :, None], Q[Ls.idx], INF)
            mins = Qg.min(1)
            am = Qg.argmin(1)
            chosen = Ls.pad[np.arange(Ls.nn)[:, None], am]
            Vn = mins + zc * Ls.nZ[:, None] * mu[j][None, :]
            st[j] = (f, chosen)
        rootval += float(rc @ Vn[:, 0])
        store[name] = st
    pen = sum(float(pi[j] @ (M * mu[j] + Kt * nu[j] + Dfood[j] * eta[j])) for j in range(nS))
    B = rootval - pen
    if not grad:
        return B, None, store
    # forward pass: reach-weighted usage of the chosen actions, and lost / used mass for future charges
    use_mu = [np.zeros(H[j]) for j in range(nS)]
    use_nu = [np.zeros(H[j]) for j in range(nS)]
    use_eta = [np.zeros(H[j]) for j in range(nS)]
    lostE = [np.zeros(H[j]) for j in range(nS)]
    usedE = [np.zeros(H[j]) for j in range(nS)]
    reach = {name: np.asarray(roots[name], float)[:, None] for name in lays}
    for j in range(nS):
        for name, Lz in lays.items():
            Ls = Lz.lay[hier.t0 + j]
            _, chosen = store[name][j]
            r = reach[name]
            use_mu[j] += (r * (Ls.isTruck[chosen] + zc * Ls.nZ[:, None])).sum(0)
            use_nu[j] += (r * Ls.isDrone[chosen]).sum(0)
            use_eta[j] += (r * Ls.q[chosen]).sum(0)
            lostE[j] += (r * Ls.cLost[chosen]).sum(0)
            usedE[j] += (r * Ls.cUsed[chosen]).sum(0)
            if j < nS - 1:
                is_ch = chosen[Ls.opt_node] == np.arange(Ls.no)[:, None]
                w = r[Ls.e_node] * Ls.e_w[:, None] * is_ch[Ls.e_opt]
                idx = ci[j][:, Ls.e_w2].T
                nxt = Lz.lay[hier.t0 + j + 1]
                flat = Ls.e_child[:, None] * H[j + 1] + idx
                reach[name] = np.bincount(flat.ravel(), weights=w.ravel(),
                                          minlength=nxt.nn * H[j + 1]).reshape(nxt.nn, H[j + 1])
    ZL, ZU = [np.zeros(1)], [np.zeros(1)]
    for j in range(nS - 1):
        ZL.append(np.bincount(ci[j].ravel(), weights=(Pl[j] * (ZL[j] + lostE[j])[:, None]).ravel(),
                              minlength=H[j + 1]))
        ZU.append(np.bincount(ci[j].ravel(), weights=(Pl[j] * (ZU[j] + usedE[j])[:, None]).ravel(),
                              minlength=H[j + 1]))
    gmu = [use_mu[j] - M * pi[j] for j in range(nS)]
    gnu = [use_nu[j] + (ZL[j] if lf else 0.0) - Kt * pi[j] for j in range(nS)]
    geta = [use_eta[j] + ZU[j] - Dfood[j] * pi[j] for j in range(nS)]
    g = hier.reduce((gmu, gnu, geta))
    return B, g, store


# ---------------------------------------------------------------- maximising the bound
def maximise(evalf, x0, cap=40.0, tol=1e-3, max_iter=300, r0=None, fallback=False):
    """Concave maximisation over the box [0, cap]^dim by cutting planes with a box trust region around the centre.
    Every evaluation gives a valid lower value; the full-box cut LP gives a valid upper value (concavity).
    Stops when (upper - best) <= tol * max(1, |best|). Returns a dict with best, x, upper, gap, iters, hit_cap."""
    x0 = np.clip(np.asarray(x0, float), 0.0, cap)
    dim = len(x0)
    xc = x0.copy()
    Bc, gc = evalf(xc)
    best_B, best_x = Bc, xc.copy()
    G, c0 = [gc], [Bc - gc @ xc]
    r = (cap / 4.0) if r0 is None else r0
    obj = np.zeros(dim + 1)
    obj[-1] = -1.0
    full_bounds = [(0.0, cap)] * dim + [(None, None)]

    def cut_lp(bounds):
        A = np.hstack([-np.array(G), np.ones((len(G), 1))])
        res = linprog(obj, A_ub=A, b_ub=np.array(c0), bounds=bounds, method="highs")
        assert res.status == 0, res.message
        return res

    def tol_abs():
        return tol * max(1.0, abs(best_B))

    # the box optimum never exceeds the full-box optimum, so the full LP is only solved when the box prediction
    # is within tolerance of the best value (otherwise the gap is certainly above tol)
    ub = np.inf
    it = 0
    while it < max_iter:
        it += 1
        lo, hi = np.maximum(0.0, xc - r), np.minimum(cap, xc + r)
        resb = cut_lp([(lo[i], hi[i]) for i in range(dim)] + [(None, None)])
        xn, pred = resb.x[:dim], resb.x[-1]
        if pred - best_B <= tol_abs():
            resf = cut_lp(full_bounds)
            ub = resf.x[-1]
            if ub - best_B <= tol_abs():
                break
        if pred - Bc <= 1e-9 * max(1.0, abs(Bc)):
            if fallback:
                # the box holds no improvement: evaluate the full-box cut maximiser (Kelley step) and restart the box
                if pred - best_B > tol_abs():
                    resf = cut_lp(full_bounds)
                xn = resf.x[:dim]
                Bn, gn = evalf(xn)
                G.append(gn)
                c0.append(Bn - gn @ xn)
                if Bn > best_B:
                    best_B, best_x = Bn, xn.copy()
                if Bn > Bc:
                    xc, Bc, gc = xn, Bn, gn
                r = r0 if r0 is not None else cap / 4.0
                continue
            r /= 2.0
            if r < 1e-6 * cap:
                break
            continue
        Bn, gn = evalf(xn)
        G.append(gn)
        c0.append(Bn - gn @ xn)
        if Bn > best_B:
            best_B, best_x = Bn, xn.copy()
        if Bn - Bc >= 0.1 * (pred - Bc):
            xc, Bc, gc = xn, Bn, gn
            r = min(2.0 * r, cap)
        else:
            r /= 2.0
    if not np.isfinite(ub):
        ub = cut_lp(full_bounds).x[-1]
    gap = (ub - best_B) / max(1.0, abs(best_B))
    return dict(best=float(best_B), x=best_x, upper=float(ub), gap=float(gap), iters=it,
                hit_cap=bool(np.any(best_x >= cap - 1e-6)), converged=bool(gap <= tol))


# ---------------------------------------------------------------- joint action choice
def choose_joint(options, Mav, Kav, D, tol=1e-11):
    """Exact multiple-choice knapsack. options: per village a tuple (acts, costs); action k uses (trucks, drones,
    food) = (ACTION_TRUCK, ACTION_DRONE, LOAD). Returns the cheapest feasible joint action. Among equal-cost joint
    actions it returns the one that is lexicographically first in the option order (village 0 first), as the
    enumeration in policy.choose_from_options does.
    Suffix DP R[i][c] = least cost of villages i.. with remaining capacity c; then a forward pass."""
    shape = (Mav + 1, Kav + 1, D + 1)
    n = len(options)
    specs = []
    for acts, costs in options:
        acts = np.asarray(acts, dtype=int)
        costs = np.asarray(costs, dtype=float)
        dt = np.array([ACTION_TRUCK[a] for a in acts], dtype=int)
        dd = np.array([ACTION_DRONE[a] for a in acts], dtype=int)
        dq = np.array([LOAD[a] for a in acts], dtype=int)
        specs.append((acts, costs, dt, dd, dq))
    R = [None] * (n + 1)
    R[n] = np.zeros(shape)
    for i in range(n - 1, -1, -1):
        acts, costs, dt, dd, dq = specs[i]
        best = np.full(shape, INF)
        for k in range(len(acts)):
            if dt[k] > Mav or dd[k] > Kav or dq[k] > D:
                continue
            cand = np.full(shape, INF)
            cand[dt[k]:, dd[k]:, dq[k]:] = R[i + 1][:Mav + 1 - dt[k], :Kav + 1 - dd[k], :D + 1 - dq[k]] + costs[k]
            np.minimum(best, cand, out=best)
        R[i] = best
    c = (Mav, Kav, D)
    assert np.isfinite(R[0][c]), "no feasible joint action"
    out = []
    for i in range(n):
        acts, costs, dt, dd, dq = specs[i]
        target = R[i][c]
        for k in range(len(acts)):
            if c[0] < dt[k] or c[1] < dd[k] or c[2] < dq[k]:
                continue
            nc = (c[0] - dt[k], c[1] - dd[k], c[2] - dq[k])
            if costs[k] + R[i + 1][nc] <= target + tol:
                out.append(int(acts[k]))
                c = nc
                break
        else:
            raise AssertionError("forward pass found no option")
    return out


def choose_bruteforce(options, Mav, Kav, D):
    """Reference: enumerate all joint actions. Returns (cost, actions) of the cheapest feasible one."""
    best, best_acts = INF, None
    for combo in itertools.product(*[range(len(a)) for a, _ in options]):
        acts = [int(options[i][0][c]) for i, c in enumerate(combo)]
        tr = sum(ACTION_TRUCK[a] for a in acts)
        dr = sum(ACTION_DRONE[a] for a in acts)
        ld = sum({0: 0, 1: 6, 2: 12, 3: 1}[a] for a in acts)
        if tr > Mav or dr > Kav or ld > D:
            continue
        cost = sum(float(options[i][1][c]) for i, c in enumerate(combo))
        if cost < best - 1e-12:
            best, best_acts = cost, acts
    return best, best_acts


def markov_lists_to_tree(lists, ht: Hier):
    """Markov full arrays (value per label) -> tree full arrays (value per history) of the same prices."""
    out = []
    for k in range(3):
        out.append([lists[k][j] if j == 0 else lists[k][j][ht.labs[j]] for j in range(ht.nS)])
    return tuple(out)


# ---------------------------------------------------------------- the planner for a case
class Planner:
    """Graphs of a case (true and static planning models, per village type) and all bounds and decisions.
    graphs: (kind, type) -> VillageGraph. vtype: type of each village. tparams: type -> Params (common fields and
    the type's a, g). common: Params with the shared fields."""

    def __init__(self, common, n, graphs, vtype, cap=40.0, tol=1e-3):
        self.p = common
        self.n = n
        self.T = common.T
        self.Pw = common.Pw()
        self.graphs = graphs
        self.vtype = vtype
        self.cap, self.tol = cap, tol
        self._lays, self._myo, self._base = {}, {}, {}
        self.retry = False          # True: decisions whose prices have not converged are continued with fallback steps
        self.dstats = []            # one entry per re-pricing decision computed (cache misses)

    # ------------------------------------------------------------ helpers
    def lay(self, kind, tp):
        if (kind, tp) not in self._lays:
            self._lays[(kind, tp)] = Layered(self.graphs[(kind, tp)])
        return self._lays[(kind, tp)]

    def graph_of(self, kind, i):
        return self.graphs[(kind, self.vtype[i])]

    def water_of(self, kind, nodes):
        return self.graph_of(kind, 0).nodes_lab[nodes[0]]

    def roots(self, kind, t, nodes):
        rc = {}
        for i, nid in enumerate(nodes):
            tp = self.vtype[i]
            nn = self.lay(kind, tp).lay[t].nn
            r = rc.setdefault(tp, np.zeros(nn))
            r[self.graph_of(kind, i).local[nid]] += 1
        return rc

    def _dfood(self, t, D):
        return np.array([D + self.p.F * j for j in range(self.T - t)], dtype=float)

    def _warm(self, kind, zc, lf, t):
        """Markov optimum of the start-of-horizon problem, restricted to periods t.. (warm start)."""
        base = self.base_prices(kind, zc, lf)["x"].reshape(3, self.T, 2)
        return base[:, t:, :].reshape(-1)

    def _problem(self, kind, zc, lf, t, nodes, D, lost):
        rc = self.roots(kind, t, nodes)
        W = self.water_of(kind, nodes)
        hier = Hier(self.T, t, W, self.Pw, "markov")
        lays = {tp: self.lay(kind, tp) for tp in rc}
        Dfood = self._dfood(t, D)
        Kt = self.p.K - lost
        return rc, hier, lays, Dfood, Kt

    # ------------------------------------------------------------ bounds
    def base_prices(self, kind="true", zc=True, lf=True):
        """Markov prices optimised from the initial state at t = 0 (the Markov bound; fixed prices)."""
        key = (kind, zc, lf)
        if key not in self._base:
            nodes = [0] * self.n
            rc, hier, lays, Dfood, Kt = self._problem(kind, zc, lf, 0, nodes, self.p.F0, 0)
            ev = lambda x: evaluate(lays, rc, hier, x, Dfood, Kt, self.p.M, zc, lf)[:2]  # noqa: E731
            self._base[key] = maximise(ev, np.ones(hier.dim), cap=self.cap, tol=self.tol, max_iter=400)
        return self._base[key]

    def tree_bound(self, kind="true", zc=True, lf=True, max_iter=600):
        """Bound with prices on the whole water history from t = 0, started from the Markov optimum."""
        mk = self.base_prices(kind, zc, lf)
        nodes = [0] * self.n
        rc, _, lays, Dfood, Kt = self._problem(kind, zc, lf, 0, nodes, self.p.F0, 0)
        hm = Hier(self.T, 0, self.p.W0, self.Pw, "markov")
        ht = Hier(self.T, 0, self.p.W0, self.Pw, "tree")
        x0 = ht.pack(markov_lists_to_tree(hm.expand(mk["x"]), ht))
        ev = lambda x: evaluate(lays, rc, ht, x, Dfood, Kt, self.p.M, zc, lf)[:2]  # noqa: E731
        res = maximise(ev, x0, cap=self.cap, tol=self.tol, max_iter=max_iter, fallback=True)
        res["markov_start"] = mk["best"]
        return res

    def bound_at(self, kind, zc, lf, t, nodes, D, lost):
        """Re-optimised Markov bound of the remaining problem from the state at period t."""
        rc, hier, lays, Dfood, Kt = self._problem(kind, zc, lf, t, nodes, D, lost)
        ev = lambda x: evaluate(lays, rc, hier, x, Dfood, Kt, self.p.M, zc, lf)[:2]  # noqa: E731
        return maximise(ev, self._warm(kind, zc, lf, t), cap=self.cap, tol=self.tol, max_iter=300)

    # ------------------------------------------------------------ decisions
    def _choose(self, kind, t, nodes, Z, D, store, Kt):
        opts = []
        for i, nid in enumerate(nodes):
            tp = self.vtype[i]
            Ls = self.lay(kind, tp).lay[t]
            li = self.graph_of(kind, i).local[nid]
            assert self.graph_of(kind, i).nodes_Z[nid] == Z[i], "node and simulator disagree on cut-off truck"
            pv = Ls.pad[li][Ls.valid[li]]
            f = store[tp][0][0][:, 0]
            opts.append((Ls.opt_act[pv], f[pv]))
        return choose_joint(opts, self.p.M - sum(Z), Kt, D)

    def reprice(self, kind, zc, lf, t, nodes, Z, D, lost):
        """Re-priced decision: maximise the bound of the remaining problem from the actual state, then choose with
        its future charges only. Returns (actions, stats)."""
        t_start = time.perf_counter()
        rc, hier, lays, Dfood, Kt = self._problem(kind, zc, lf, t, nodes, D, lost)
        ev = lambda x: evaluate(lays, rc, hier, x, Dfood, Kt, self.p.M, zc, lf)[:2]  # noqa: E731
        res = maximise(ev, self._warm(kind, zc, lf, t), cap=self.cap, tol=self.tol, max_iter=300)
        if self.retry and not res["converged"]:
            again = maximise(ev, res["x"], cap=self.cap, tol=self.tol, max_iter=600, fallback=True)
            res = dict(again, iters=res["iters"] + again["iters"])
        _, _, store = evaluate(lays, rc, hier, res["x"], Dfood, Kt, self.p.M, zc, lf, grad=False)
        acts = self._choose(kind, t, nodes, Z, D, store, Kt)
        stats = dict(seconds=time.perf_counter() - t_start, gap=res["gap"], iters=res["iters"],
                     converged=res["converged"], hit_cap=res["hit_cap"], bound=res["best"])
        self.dstats.append(stats)
        return acts, stats

    def fixed(self, kind, zc, lf, t, nodes, Z, D, lost):
        """Markov prices fixed at t = 0 (no re-optimisation); same choice rule."""
        rc, hier, lays, Dfood, Kt = self._problem(kind, zc, lf, t, nodes, D, lost)
        x = self._warm(kind, zc, lf, t)
        _, _, store = evaluate(lays, rc, hier, x, Dfood, Kt, self.p.M, zc, lf, grad=False)
        return self._choose(kind, t, nodes, Z, D, store, Kt)

    def myopic(self, kind, t, nodes, Z, D, lost):
        """Myopic choice (this and the next period's expected hunger, no later deliveries)."""
        opts = []
        for i, nid in enumerate(nodes):
            g = self.graph_of(kind, i)
            tp = self.vtype[i]
            if (kind, tp) not in self._myo:
                self._myo[(kind, tp)] = myopic_costs(g)
            Ls = self.lay(kind, tp).lay[t]
            li = g.local[nid]
            pv = Ls.pad[li][Ls.valid[li]]
            opts.append((Ls.opt_act[pv], self._myo[(kind, tp)][t][pv]))
        return choose_joint(opts, self.p.M - sum(Z), self.p.K - lost, D)


# ---------------------------------------------------------------- policies and simulator
POLICY_SPEC = {
    # mode: (planning model, cut-off charges, lost-drone charges, how)
    "reprice": ("true", True, True, "opt"),
    "fixed_price": ("true", True, True, "fixed"),
    "reprice_no_loss": ("true", False, False, "opt"),
    "reprice_static": ("static", True, True, "opt"),
    "myopic": ("true", True, True, "myopic"),
    "static_myopic": ("static", True, True, "myopic"),
    "no_delivery": ("true", True, True, "none"),
}


class CasePolicy:
    """Policy on a case. Each village keeps its node in its type's graph and moves it with the news. Decisions are
    cached on (period, nodes, cut-off flags, food, lost drones): they depend on nothing else."""

    def __init__(self, planner: Planner, mode: str):
        self.pl = planner
        self.mode = mode
        self.kind, self.zc, self.lf, self.how = POLICY_SPEC[mode]
        self.n = planner.n
        self.cache = {}
        self.calls = 0
        self.hits = 0
        self.reset_count = 0

    def start(self, path):
        self.nodes = [0] * self.n
        self.acts = [0] * self.n

    def act(self, t, W, Z, D, lost):
        self.calls += 1
        if self.how == "none":
            self.acts = [0] * self.n
            return list(self.acts)
        key = (t, tuple(self.nodes), tuple(Z), D, lost)
        if key in self.cache:
            self.hits += 1
            acts = self.cache[key]
        else:
            pl, nodes = self.pl, self.nodes
            if self.how == "opt":
                acts, _ = pl.reprice(self.kind, self.zc, self.lf, t, nodes, Z, D, lost)
            elif self.how == "fixed":
                acts = pl.fixed(self.kind, self.zc, self.lf, t, nodes, Z, D, lost)
            else:
                acts = pl.myopic(self.kind, t, nodes, Z, D, lost)
            acts = [int(a) for a in acts]
            self.cache[key] = acts
        self.acts = list(acts)
        return list(acts)

    def observe(self, t, W2, keys, learned, delivered):
        for i in range(self.n):
            g = self.pl.graph_of(self.kind, i)
            cid, wt = g.child(self.nodes[i], self.acts[i], keys[i], W2, learned[i])
            if wt <= 0:
                self.reset_count += 1
            self.nodes[i] = cid


def uniforms(rng, P, T, n):
    """Common random numbers, same order of draws as checks.paths_uniforms."""
    return (rng.uniform(size=(P, T)), rng.uniform(size=(P, T, n)),
            rng.uniform(size=(P, T, n)), rng.uniform(size=(P, T, n)))


def simulate(setting: Setting, policy, U, strict=True):
    """True system with per-village a and g. Same loop and draws as model.simulate."""
    p = setting.common
    n, T = setting.n, p.T
    vp = [setting.tparams[tp] for tp in setting.vtype]
    U_w, U_d, U_r, U_h = U
    P = U_w.shape[0]
    costs = np.zeros(P)
    viol = {"trucks": 0, "drones": 0, "food": 0, "truck_to_stuck": 0}
    for path in range(P):
        policy.start(path)
        R = [p.init[0]] * n
        N = [p.init[1]] * n
        S = [p.init[2]] * n
        H = [p.init[3]] * n
        Z = [0] * n
        W = p.W0
        D = p.cumF(0)
        lost = 0
        total = 0.0
        for t in range(T):
            acts = [int(a) for a in policy.act(t, W, list(Z), D, lost)]
            sent = sum(1 for a in acts if a in (1, 2))
            drones = sum(1 for a in acts if a == 3)
            loads = sum(p.truck_loads[a - 1] for a in acts if a in (1, 2)) + drones
            if sent + sum(Z) > p.M:
                viol["trucks"] += 1
            if drones > p.K - lost:
                viol["drones"] += 1
            if loads > D:
                viol["food"] += 1
            if any(a in (1, 2) and Z[i] for i, a in enumerate(acts)):
                viol["truck_to_stuck"] += 1
            if strict and sum(viol.values()) > 0:
                raise RuntimeError(f"infeasible action: path {path}, period {t}, acts {acts}, Z {Z}, D {D}")
            keys, deliv, learned = [], [], [None] * n
            pres = [False] * n
            used_tot = 0
            Sn_l, Hn_l = [0] * n, [0] * n
            for i in range(n):
                x = (R[i], N[i], S[i], H[i])
                key, d, used, lostf, pr = enum_village_draw(p, x, W, acts[i], Z[i], U_d[path, t, i])
                Sp = min(S[i] + d, CAP)
                c, Sn, Hn = hunger_cost(N[i], Sp, H[i])
                total += c
                Sn_l[i], Hn_l[i] = Sn, Hn
                keys.append(key)
                deliv.append(d)
                pres[i] = pr
                used_tot += used
                lost += lostf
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
                    R[i], N[i], S[i], H[i] = r2, n2, Sn_l[i], Hn_l[i]
                D += p.F
                policy.observe(t, W2, keys, learned, deliv)
                W = W2
            else:
                for i in range(n):
                    S[i], H[i] = Sn_l[i], Hn_l[i]
        costs[path] = total
    return costs, viol
