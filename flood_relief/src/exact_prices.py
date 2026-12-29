"""Exact fixed prices and the mixed tie-break of the confirmation run (MODEL.md, "Confirmation with exact prices").

exact_planner(S, tol): the Markov bound of the start state (Planner.base_prices, relative gap 1e-3) is maximised again
to a relative gap of tol (default 1e-5), started from that solution. The fixed prices of the planner are replaced by
this solution before any FleetTables are built. The evaluation points of the maximisation (cutting planes) are kept.
A polish step adds cuts at the primal point of the cut LP until the bound there agrees with the LP optimum, so that
the prices and the multipliers of the mixture refer to the same point.

mixture_weights(records, cap): the multipliers of the cutting planes in the final linear program. They weight optimal
plans at the optimal prices so that the expected use of each resource is within its capacity.

mixed_flows(pl): the flow over the options of every node of every village type and layer, from the reach of each plan
weighted by its multiplier. Conditional probabilities per node are the mixed choice of a village at that node.

MixedPolicy: fixed prices. Each village draws an option at its node from the conditional probabilities with a uniform
number (absolute path, period, village). The drawn option gets a bonus of 0.01 in its fixed-price cost, and fleet.knap
chooses the joint action. Options are indexed by slot (position in the node's option list, as FleetPolicy._mats).

check_mixture(pl): the checks of the mixture (multipliers, expected use against capacity, reach totals per layer,
option order against the fleet tables, mixture value against the bound).

save_prices / load_prices: the exact prices and their evaluation points in one file, so that every worker uses
identical prices.

This module is imported by run_confirm.py and has no command line of its own.
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import json                                              # noqa: E402
import sys                                               # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np                                       # noqa: E402
from scipy.optimize import linprog                       # noqa: E402

import fleet as FL                                       # noqa: E402
import large as LG                                       # noqa: E402
from large import TYPES                                  # noqa: E402

EXACT_TOL = 1e-5
MAX_ITER = 2000
POLISH_MAX = 300                     # extra cuts at the LP point, at most
POLISH_TOL = 1e-7                    # ... until the bound at the LP point is within this relative gap of the LP optimum
KEY = ("true", True, True)           # the Markov bound of the start state, the key used by fixed prices
BONUS = 0.01
KEEP = 1e-10                         # multipliers at or below this are dropped
PRICE_EPS = 1e-6                     # prices above this are "priced" for the expected-use check
VIOL_TOL = 1e-3                      # tolerance of the expected-use checks


# ---------------------------------------------------------------- exact prices
def _cut_lp(records, cap):
    """Full-box cut LP: max theta s.t. theta <= B_k + g_k (x - x_k), 0 <= x <= cap. Returns (x, theta, raw multipliers)
    where the multiplier of constraint k is minus its marginal (HiGHS)."""
    X = np.array([r[0] for r in records], dtype=float)
    B = np.array([r[1] for r in records], dtype=float)
    G = np.array([r[2] for r in records], dtype=float)
    K, dim = G.shape
    c0 = B - np.einsum("kj,kj->k", G, X)
    A = np.hstack([-G, np.ones((K, 1))])
    obj = np.zeros(dim + 1)
    obj[-1] = -1.0
    bounds = [(0.0, cap)] * dim + [(None, None)]
    res = linprog(obj, A_ub=A, b_ub=c0, bounds=bounds, method="highs")
    assert res.status == 0, res.message
    return np.asarray(res.x[:dim], dtype=float), float(res.x[-1]), -np.asarray(res.ineqlin.marginals, dtype=float)


def exact_planner(S, tol=EXACT_TOL):
    """Planner of setting S whose fixed prices are the Markov bound maximised to relative gap tol.

    The maximisation starts from the solution of Planner.base_prices (relative gap 1e-3) and uses the same evaluation
    function. Every evaluation (x, B, g) is recorded: the records give the cutting planes of the final linear program.

    Polish (not in the plan's literal text): the optimal multipliers support the primal point of the cut LP, so the
    prices must be that point for the mixture to be consistent with them. The bound is therefore evaluated at the LP
    primal point, and the cut is added, until the bound there is within POLISH_TOL of the LP optimum (at most
    POLISH_MAX evaluations). The price is the best evaluated point. Its gap is still a valid certificate: every record
    is a supergradient of the concave bound, so the LP optimum is an upper bound on the maximum.
    """
    pl = FL.planner_for(S)
    warm = pl.base_prices()
    rc, hier, lays, Dfood, Kt = pl._problem("true", True, True, 0, [0] * pl.n, pl.p.F0, 0)
    recs = []

    def ev(x):
        B, g, _ = LG.evaluate(lays, rc, hier, x, Dfood, Kt, pl.p.M, True, True)
        recs.append((np.array(x, dtype=float), float(B), np.array(g, dtype=float)))
        return B, g

    res = LG.maximise(ev, warm["x"], cap=pl.cap, tol=tol, max_iter=MAX_ITER, fallback=True)
    best_x, best_B = np.asarray(res["x"], dtype=float), float(res["best"])
    polish = 0
    for polish in range(1, POLISH_MAX + 1):
        x_lp, theta, _ = _cut_lp(recs, pl.cap)
        B, _ = ev(x_lp)
        if B > best_B:
            best_x, best_B = x_lp, float(B)
        if theta - B <= POLISH_TOL * max(1.0, abs(theta)):
            break
    theta = _cut_lp(recs, pl.cap)[1]
    gap = (theta - best_B) / max(1.0, abs(best_B))
    pl._base[KEY] = dict(x=best_x, best=best_B, upper=theta, gap=float(gap), iters=int(res["iters"]),
                         converged=bool(gap <= tol), hit_cap=bool(np.any(best_x >= pl.cap - 1e-6)))
    pl.exact_records = recs
    pl.exact = dict(gap=float(gap), converged=bool(gap <= tol), iters=int(res["iters"]), best=best_B,
                    upper=float(theta), evals=len(recs), tol=float(tol), polish=int(polish),
                    maximise_gap=float(res["gap"]), maximise_converged=bool(res["converged"]),
                    warm_gap=float(warm["gap"]), warm_converged=bool(warm["converged"]),
                    warm_best=float(warm["best"]), hit_cap=bool(np.any(best_x >= pl.cap - 1e-6)))
    return pl


def save_prices(path, pl, check):
    """Writes the exact prices, their evaluation points and the metadata (one file, atomic)."""
    res, recs = pl._base[KEY], pl.exact_records
    meta = dict(pl.exact)
    meta["check"] = check
    tmp = path + ".tmp.npz"
    np.savez(tmp, x=np.asarray(res["x"], dtype=float),
             rec_x=np.array([r[0] for r in recs]), rec_b=np.array([r[1] for r in recs]),
             rec_g=np.array([r[2] for r in recs]), meta=np.array(json.dumps(meta)))
    os.replace(tmp, path)


def load_prices(pl, path):
    """Sets the fixed prices and evaluation points of planner pl from a file written by save_prices. Returns meta."""
    z = np.load(path)
    meta = json.loads(str(z["meta"]))
    pl._base[KEY] = dict(x=np.array(z["x"], dtype=float), best=meta["best"], upper=meta["upper"], gap=meta["gap"],
                         iters=meta["iters"], converged=meta["converged"], hit_cap=meta["hit_cap"])
    rx, rb, rg = z["rec_x"], z["rec_b"], z["rec_g"]
    pl.exact_records = [(rx[k], float(rb[k]), rg[k]) for k in range(len(rb))]
    pl.exact = {k: v for k, v in meta.items() if k != "check"}
    return meta


# ---------------------------------------------------------------- mixture of the cutting planes
def mixture_weights(records, cap):
    """Multipliers of the full-box cut LP: max theta s.t. theta <= B_k + g_k (x - x_k), 0 <= x <= cap.

    The multiplier of constraint k is minus its marginal (HiGHS). Multipliers above KEEP are kept and renormalised.
    Returns dict(idx: kept record indices, lam: their multipliers (sum 1), raw_sum: sum before renormalising,
    theta: LP optimum)."""
    _, theta, lam_raw = _cut_lp(records, cap)
    keep = np.flatnonzero(lam_raw > KEEP)
    lam = lam_raw[keep] / lam_raw[keep].sum()
    return dict(idx=keep, lam=lam, raw_sum=float(lam_raw.sum()), theta=theta)


def _forward(lays, roots, hier, store):
    """Reach of every layer for one plan: out[type][j] = (reach (nodes, histories), chosen option per node/history).
    Same forward pass as large.evaluate (with grad=True), before the choice of each layer is applied."""
    H, ci, nS = hier.H, hier.ci, hier.nS
    reach = {name: np.asarray(roots[name], dtype=float)[:, None] for name in lays}
    out = {name: [] for name in lays}
    for j in range(nS):
        for name, Lz in lays.items():
            Ls = Lz.lay[hier.t0 + j]
            chosen = store[name][j][1]
            r = reach[name]
            out[name].append((r, chosen))
            if j < nS - 1:
                is_ch = chosen[Ls.opt_node] == np.arange(Ls.no)[:, None]
                w = r[Ls.e_node] * Ls.e_w[:, None] * is_ch[Ls.e_opt]
                idx = ci[j][:, Ls.e_w2].T
                nxt = Lz.lay[hier.t0 + j + 1]
                flat = Ls.e_child[:, None] * H[j + 1] + idx
                reach[name] = np.bincount(flat.ravel(), weights=w.ravel(),
                                          minlength=nxt.nn * H[j + 1]).reshape(nxt.nn, H[j + 1])
    return out


def mixed_flows(pl):
    """Conditional choice per node. Returns (flows, mw): flows[(type, layer)] = dict(prob (nodes, 4) with NaN where the
    node has no mass, mass (nodes,), flow (nodes, 4) = sum over plans of multiplier * reach * 1{option chosen}); the
    slot of an option is its position in the node's option list (Layered.pad). mw: mixture_weights output."""
    mw = mixture_weights(pl.exact_records, pl.cap)
    rc, hier, lays, Dfood, Kt = pl._problem("true", True, True, 0, [0] * pl.n, pl.p.F0, 0)
    T = pl.T
    flow = {(tp, s): np.zeros((Lz.lay[s].nn, 4)) for tp, Lz in lays.items() for s in range(T)}
    for w, k in zip(mw["lam"], mw["idx"]):
        x = pl.exact_records[k][0]
        _, _, store = LG.evaluate(lays, rc, hier, x, Dfood, Kt, pl.p.M, True, True, grad=False)
        fw = _forward(lays, rc, hier, store)
        for tp, Lz in lays.items():
            for s in range(T):
                r, chosen = fw[tp][s]
                pad = Lz.lay[s].pad
                eq = pad[:, None, :] == chosen[:, :, None]           # (nodes, histories, 4)
                assert eq.any(-1)[r > 0].all(), "a chosen option is not an option of its node"
                slot = eq.argmax(-1)
                F = flow[(tp, s)]
                rows = np.arange(F.shape[0])
                for h in range(r.shape[1]):
                    F[rows, slot[:, h]] += w * r[:, h]               # rows are distinct: no index repeats
    flows = {}
    for key, F in flow.items():
        mass = F.sum(1)
        ok = mass > 0
        prob = np.full(F.shape, np.nan)
        prob[ok] = F[ok] / mass[ok, None]
        flows[key] = dict(prob=prob, mass=mass, flow=F)
    return flows, mw


def check_mixture(pl, name="", verbose=True):
    """Checks of the mixture at the exact prices. Returns a dict of plain numbers and an ok flag.

    raw_err: |sum of the raw multipliers - 1|; viol: largest expected use (sum lam g) on coordinates below the cap
    (should be <= 0; reported as the largest value); near0: largest |expected use| on coordinates with price > 1e-6
    below the cap (should be 0); tot_err: largest |reach total - number of villages| over types and layers;
    order_nodes: nodes whose option order was compared with FleetTables.optg_fix; value: sum lam (B - g x), the
    mixture value, which bounds the optimum from above; theta: LP optimum; best: best value of the maximisation."""
    flows, mw = mixed_flows(pl)
    idx, lam = mw["idx"], mw["lam"]
    recs = pl.exact_records
    X = np.array([recs[k][0] for k in idx])
    B = np.array([recs[k][1] for k in idx])
    G = np.array([recs[k][2] for k in idx])
    x = pl._base[KEY]["x"]
    best, upper = pl._base[KEY]["best"], pl._base[KEY]["upper"]
    raw_err = abs(mw["raw_sum"] - 1.0)
    use = lam @ G
    free = x < pl.cap - PRICE_EPS
    viol = float(use[free].max()) if free.any() else 0.0
    priced = free & (x > PRICE_EPS)
    near0 = float(np.abs(use[priced]).max()) if priced.any() else 0.0
    counts = {tp: sum(1 for t in pl.vtype if t == tp) for tp in TYPES}
    tot_err = max(abs(float(d["mass"].sum()) - counts[tp]) for (tp, s), d in flows.items())
    tb = FL.tables_of(pl)
    order_nodes = 0
    for (tp, s), d in flows.items():
        ty = TYPES.index(tp)
        Ls = pl.lay("true", tp).lay[s]
        for li in range(Ls.nn):
            gid = int(tb.node_off[ty, s]) + li
            valid = Ls.pad[li] >= 0
            assert int(tb.nopt[gid]) == int(valid.sum()), (name, tp, s, li)
            assert np.array_equal(tb.optg_fix[gid, valid], Ls.pad[li, valid] + tb.opt_off[ty, s]), (name, tp, s, li)
            order_nodes += 1
    value = float(lam @ (B - np.einsum("kj,kj->k", G, X)))
    theta = mw["theta"]
    ok = bool(raw_err < 1e-7 and tot_err < 1e-6 and viol <= VIOL_TOL and near0 <= VIOL_TOL
              and value >= theta - 1e-6 * max(1.0, abs(theta)))
    out = dict(multipliers=int(len(idx)), raw_err=float(raw_err), viol=viol, near0=near0, tot_err=float(tot_err),
               order_nodes=int(order_nodes), value=value, theta=float(theta), best=float(best), upper=float(upper),
               value_gap=float((value - best) / max(1.0, abs(best))), ok=ok)
    if verbose:
        print("mixture check %s: multipliers %d, raw sum error %.1e, expected use above capacity %.2e, "
              "priced expected use off by %.2e, reach total error %.1e, option order checked on %d nodes, "
              "mixture value %.6f, LP bound %.6f, best %.6f, value relative to best %.2e, ok %s"
              % (name, out["multipliers"], raw_err, viol, near0, tot_err, order_nodes, value, theta, best,
                 out["value_gap"], ok), flush=True)
    return out


# ---------------------------------------------------------------- the mixed policy
class MixedPolicy(FL.FleetPolicy):
    """Fixed prices with a bonus for the option drawn from the mixed choice of each village (see the module docstring).

    Set U (uniform numbers of the full path set, shape (P, T, n)) and offset (absolute index of local path 0) before
    simulate. p0[absolute path] holds the trucks per type (safe, exposed, refuge) sent in period 0."""

    def __init__(self, pl, bonus=BONUS):
        super().__init__(pl, 1, (0, 0, 0, 0))              # rule D parameters are not used by this policy
        self.bonus = bonus
        self.U, self.offset, self._path, self.p0 = None, 0, 0, {}
        flows, _ = mixed_flows(pl)
        tb = self.tb
        self.cum = np.zeros((tb.N, 4))
        self.has = np.zeros(tb.N, dtype=bool)
        for (tp, s), d in flows.items():
            ty = TYPES.index(tp)
            nn = d["mass"].shape[0]
            off = int(tb.node_off[ty, s])
            prob = np.nan_to_num(d["prob"], nan=0.0)
            cum = np.cumsum(prob, axis=1)
            tot = cum[:, -1:]
            self.cum[off:off + nn] = cum / np.where(tot > 0, tot, 1.0)
            self.has[off:off + nn] = d["mass"] > 0

    def start(self, path):
        super().start(path)
        self._path = path

    def act(self, t, W, Z, D, lost):
        self.calls += 1
        tb, n = self.tb, self.n
        g = np.array([tb.gid(i, self.nodes[i], t) for i in range(n)], dtype=np.int64)
        apath = self.offset + self._path
        slot = np.full(n, -1, dtype=np.int64)
        for i in range(n):
            if self.has[g[i]]:
                # the first slot whose cumulative probability exceeds the uniform number (probability 0 is never drawn)
                slot[i] = int(np.searchsorted(self.cum[g[i]], self.U[apath, t, i], side="right"))
        key = (t, tuple(self.nodes), tuple(Z), D, lost, tuple(int(s) for s in slot))
        if key not in self.memo:
            self.memo[key] = self._decide_mixed(t, W, Z, D, lost, g, slot)
        acts = list(self.memo[key])
        if t == 0:
            self.p0[apath] = [sum(1 for a, tp in zip(acts, self.pl.vtype) if a in (1, 2) and tp == ty)
                              for ty in TYPES]
        self.acts = list(acts)
        return list(acts)

    def _decide_mixed(self, t, W, Z, D, lost, g, slot):
        tb, n = self.tb, self.n
        OG, A, cnt, C, _ = self._mats(g, t, W)
        C = np.array(C, dtype=float)
        ar = np.arange(n)
        has = slot >= 0
        C[ar[has], slot[has]] -= self.bonus
        k = FL.knap(C, A, cnt, self.pl.p.M - int(sum(Z)), self.pl.p.K - lost, D)
        return [int(tb.oact[o]) for o in OG[ar, k]]
