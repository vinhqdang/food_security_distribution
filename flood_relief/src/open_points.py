"""Policies of the two open points (MODEL.md, "Two open points: the usual form of mixing, and vehicle loss with ties
settled"). The experiment is run_open_points.py.

Proportional assignment (ProportionalPolicy). The mixture of the cutting planes (exact_prices.mixture_weights, weights
lam) is a set of complete plans. Every plan names, for every node of every layer and every history, the option its
optimal solution chooses there (the same forward pass as exact_prices.mixed_flows, kept for all nodes, also those
with reach 0). The history used at layer j is the one whose water label is the current water; the check in
history_index asserts that such an index exists for every layer, layer 0 included.

Each village keeps one plan for the whole horizon. Per village type with m villages: plan k is given floor(m lam_k)
villages, and the remaining r = m - sum floor(m lam_k) villages are drawn by systematic sampling on the remaining
fractions, the plans taken in a random order with one uniform start and at most one extra village per plan; then the
plan labels are shuffled over the villages of the type (assign_plans). The random numbers of an absolute path come from
default_rng([SEED, 78, path]), so splitting the paths does not change any assignment.

In period t the action named by the village's plan at its node and the current water gets a bonus of
exact_prices.BONUS in the fixed-price cost; fleet.knap then chooses the joint action with the true capacities. This is
the decision rule of exact_prices.MixedPolicy with the drawn option replaced by the named one.

MixedTracked: exact_prices.MixedPolicy with the same decisions; it also counts, per period, the villages at nodes
without mixture mass and the villages whose final action equals the action drawn for them.

NoLossPolicy: option costs from the fixed prices of the relaxed problem (zc = False, lf = False, no charge for cut-off
trucks or lost drones), plus eps times the true chance that the truck is cut off (FleetTables.ocut). fleet.knap then
chooses with the true capacities. With the exact prices of the full problem and eps = 0.02 it is the code path of
run_tie_break.TieBreakPolicy; check_same_costs in run_open_points.py (check 1b, --check) asserts this.

exact_noloss(S): the Markov bound of the relaxed problem maximised to the tolerance of exact_prices.exact_planner (same
maximise, same polish, same tolerance). price_table(pl, zc, lf, x): option costs of the fixed prices x at every layer
and water, in the layout of FleetTables.ffix (computed as FleetTables._fixed_prices does, for any zc and lf).

This module has no command line of its own.
"""
from __future__ import annotations

import json
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import sys                                               # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np                                       # noqa: E402

import exact_prices as EP                                # noqa: E402
import fleet as FL                                       # noqa: E402
import large as LG                                       # noqa: E402
from large import TYPES, Hier                            # noqa: E402
from run_large import SEED                               # noqa: E402

ASSIGN_SALT = 78                  # third entry of the random seed of the assignment of a path
NL_KEY = ("true", False, False)   # relaxed problem: no charge for cut-off trucks and lost drones
TRACK_TOTAL, TRACK_AGREE, TRACK_NOMASS = 0, 1, 2


# ---------------------------------------------------------------- assignment of plans to villages
def assign_plans(lam, vtype, apath):
    """Plan index of every village for absolute path apath (proportional assignment, see the module docstring).

    Per type with m villages: base counts floor(m lam_k); the r = m - sum(base) extra villages go to distinct plans
    chosen by systematic sampling: points u, u + 1, ..., u + r - 1 (one uniform u) fall in the intervals of the
    remaining fractions, taken in a random plan order. Every plan gets at most one extra, since each fraction is below
    one. The plan labels are then shuffled over the villages of the type.
    """
    rng = np.random.default_rng([SEED, ASSIGN_SALT, int(apath)])
    lam = np.asarray(lam, dtype=float)
    K, n = len(lam), len(vtype)
    plan = np.full(n, -1, dtype=np.int64)
    for tp in TYPES:
        vs = np.array([i for i in range(n) if vtype[i] == tp], dtype=np.int64)
        m = len(vs)
        if m == 0:
            continue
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
            assert abs(cum[-1] - r) < 1e-6 and r <= K, (tp, r, cum[-1])
            cum[-1] = float(r)
            sel = np.searchsorted(cum, u + np.arange(r), side="right")
            assert len(np.unique(sel)) == r, "a plan got two extra villages"
            cnt[order[sel]] += 1
        labels = np.repeat(np.arange(K, dtype=np.int64), cnt)
        assert len(labels) == m
        plan[vs] = labels[rng.permutation(m)]
    assert (plan >= 0).all()
    return plan


def history_index(hier):
    """Index of the water state W in the history list of every layer: out[j, W], -1 if the layer has no such history.

    Markov histories: layer 0 has the single history of the start water; later layers have the histories 0 and 1, the
    water labels themselves. Asserts that every listed history is the water it is indexed by, and that layer 0 has
    the start water and no other."""
    out = np.full((hier.nS, 2), -1, dtype=np.int64)
    for j in range(hier.nS):
        labs = np.asarray(hier.labs[j])
        for W in (0, 1):
            hits = np.flatnonzero(labs == W)
            assert len(hits) <= 1
            if len(hits):
                out[j, W] = hits[0]
                assert labs[out[j, W]] == W
    assert out[0, int(hier.Wt0)] == 0 and out[0, 1 - int(hier.Wt0)] == -1, "layer 0 history is not the start water"
    assert all(out[j].max() >= 0 for j in range(hier.nS)), "a layer has no history for either water"
    return out


def _slots(pad, chosen):
    """Column (position in the node's option list) of the chosen layer-local option of every node and history."""
    eq = pad[:, None, :] == chosen[:, :, None]
    assert eq.any(-1).all(), "a chosen option is not an option of its node"
    return eq.argmax(-1)


def _named_actions(tb, g, slot):
    """Action named by column slot of the options of global nodes g."""
    OG = tb.optg_fix[g]
    return tb.oact[OG[np.arange(len(g)), slot]]


# ---------------------------------------------------------------- exact prices of the relaxed problem
def exact_noloss(S, tol=EP.EXACT_TOL):
    """Relaxed Markov prices (zc = False, lf = False) for setting S, maximised as exact_prices.exact_planner does with
    the key ("true", True, True). Returns (x, meta); x are the packed prices of the Markov problem from t = 0."""
    pl = FL.planner_for(S)
    warm = pl.base_prices(*NL_KEY)
    rc, hier, lays, Dfood, Kt = pl._problem("true", False, False, 0, [0] * pl.n, pl.p.F0, 0)
    recs = []

    def ev(x):
        B, g, _ = LG.evaluate(lays, rc, hier, x, Dfood, Kt, pl.p.M, False, False)
        recs.append((np.array(x, dtype=float), float(B), np.array(g, dtype=float)))
        return B, g

    res = LG.maximise(ev, warm["x"], cap=pl.cap, tol=tol, max_iter=EP.MAX_ITER, fallback=True)
    best_x, best_B = np.asarray(res["x"], dtype=float), float(res["best"])
    polish = 0
    for polish in range(1, EP.POLISH_MAX + 1):
        x_lp, theta, _ = EP._cut_lp(recs, pl.cap)
        B, _ = ev(x_lp)
        if B > best_B:
            best_x, best_B = x_lp, float(B)
        if theta - B <= EP.POLISH_TOL * max(1.0, abs(theta)):
            break
    theta = EP._cut_lp(recs, pl.cap)[1]
    gap = (theta - best_B) / max(1.0, abs(best_B))
    meta = dict(best=best_B, upper=float(theta), gap=float(gap), converged=bool(gap <= tol), iters=int(res["iters"]),
                evals=len(recs), tol=float(tol), polish=int(polish), maximise_gap=float(res["gap"]),
                maximise_converged=bool(res["converged"]), warm_gap=float(warm["gap"]),
                warm_best=float(warm["best"]), hit_cap=bool(np.any(best_x >= pl.cap - 1e-6)))
    return best_x, meta


def save_noloss(path, x, meta):
    tmp = path + ".tmp.npz"
    np.savez(tmp, x=np.asarray(x, dtype=float), meta=np.array(json.dumps(meta)))
    os.replace(tmp, path)


def load_noloss(path):
    with np.load(path) as z:
        return np.array(z["x"], dtype=float), json.loads(str(z["meta"]))


def price_table(pl, zc, lf, base_x):
    """Option costs of the fixed prices base_x (packed Markov prices from t = 0, key (zc, lf)) at every layer t and
    water W: out[t, W, option] = f of large.evaluate (no current charges), for the options of layer t. Same layout and
    same computation as FleetTables._fixed_prices, which is the case zc = lf = True with the exact prices."""
    tb = FL.tables_of(pl)
    T = pl.T
    lays = {tp: pl.lay("true", tp) for tp in set(pl.vtype)}
    x3 = np.asarray(base_x, dtype=float).reshape(3, T, 2)
    out = np.zeros((T, 2, tb.O))
    for t in range(T):
        x = x3[:, t:, :].reshape(-1)
        for W in (0, 1):
            hier = Hier(T, t, W, pl.Pw, "markov")
            roots = {tp: np.zeros(lays[tp].lay[t].nn) for tp in lays}
            _, _, store = LG.evaluate(lays, roots, hier, x, np.zeros(T - t), 0.0, pl.p.M, zc, lf, grad=False)
            for tp in lays:
                f = store[tp][0][0][:, 0]
                o0 = int(tb.opt_off[TYPES.index(tp), t])
                out[t, W, o0:o0 + len(f)] = f
    return out


# ---------------------------------------------------------------- policies
class ProportionalPolicy(FL.FleetPolicy):
    """Fixed exact prices with the proportional assignment of the plans of the mixture (see the module docstring).

    Set U and offset (absolute index of local path 0) as for exact_prices.MixedPolicy; U is not used here, the
    assignment needs no uniform numbers of the path. track[t] = (villages, villages whose final action equals the named
    action, villages without a named action), summed over the paths simulated since the last reset."""

    def __init__(self, pl, bonus=EP.BONUS):
        super().__init__(pl, 1, (0, 0, 0, 0))            # rule D parameters are not used by this policy
        self.bonus = bonus
        self.offset, self._apath, self.plan = 0, 0, None
        self.track = np.zeros((pl.T, 3), dtype=np.int64)
        mw = EP.mixture_weights(pl.exact_records, pl.cap)
        self.lam = np.asarray(mw["lam"], dtype=float)
        K = len(self.lam)
        rc, hier, lays, Dfood, Kt = pl._problem("true", True, True, 0, [0] * pl.n, pl.p.F0, 0)
        self.hidx = history_index(hier)
        tb = self.tb
        self.named = np.full((K, tb.N, 2), -1, dtype=np.int64)
        for k, rec in enumerate(mw["idx"]):
            _, _, store = LG.evaluate(lays, rc, hier, pl.exact_records[rec][0], Dfood, Kt, pl.p.M, True, True,
                                      grad=False)
            for tp, Lz in lays.items():
                ty = TYPES.index(tp)
                for s in range(pl.T):
                    chosen = store[tp][s][1]
                    slot = _slots(Lz.lay[s].pad, chosen)
                    off = int(tb.node_off[ty, s])
                    self.named[k, off:off + slot.shape[0], :slot.shape[1]] = slot

    def start(self, path):
        super().start(path)
        self._apath = self.offset + path
        self.plan = assign_plans(self.lam, self.pl.vtype, self._apath)

    def act(self, t, W, Z, D, lost):
        self.calls += 1
        tb, n = self.tb, self.n
        g = np.array([tb.gid(i, self.nodes[i], t) for i in range(n)], dtype=np.int64)
        h = int(self.hidx[t, W])
        assert h >= 0, "no history for water %d at period %d" % (W, t)
        slot = self.named[self.plan, g, h]
        assert (slot >= 0).all()
        key = (t, tuple(self.nodes), tuple(Z), D, lost, tuple(int(s) for s in slot))
        if key not in self.memo:
            self.memo[key] = self._decide_named(t, W, Z, D, lost, g, slot)
        acts = [int(a) for a in self.memo[key]]
        named = _named_actions(tb, g, slot)
        self.track[t] += (n, int(np.sum(named == np.array(acts))), 0)
        self.acts = list(acts)
        return list(acts)

    def _decide_named(self, t, W, Z, D, lost, g, slot):
        tb, n = self.tb, self.n
        OG, A, cnt, C, _ = self._mats(g, t, W)
        C = np.array(C, dtype=float)
        ar = np.arange(n)
        C[ar, slot] -= self.bonus
        k = FL.knap(C, A, cnt, self.pl.p.M - int(sum(Z)), self.pl.p.K - lost, D)
        return [int(tb.oact[o]) for o in OG[ar, k]]


class MixedTracked(EP.MixedPolicy):
    """exact_prices.MixedPolicy (same decisions) that also counts, per period, the villages at nodes without mixture
    mass and the villages whose final action is the action drawn for them. Counts are in track (see
    ProportionalPolicy)."""

    def __init__(self, pl, bonus=EP.BONUS):
        super().__init__(pl, bonus)
        self.track = np.zeros((pl.T, 3), dtype=np.int64)

    def act(self, t, W, Z, D, lost):
        acts = super().act(t, W, Z, D, lost)
        tb, n = self.tb, self.n
        g = np.array([tb.gid(i, self.nodes[i], t) for i in range(n)], dtype=np.int64)
        apath = self.offset + self._path
        has = self.has[g]
        slot = np.zeros(n, dtype=np.int64)
        for i in range(n):
            if has[i]:
                slot[i] = int(np.searchsorted(self.cum[g[i]], self.U[apath, t, i], side="right"))
        named = _named_actions(tb, g, slot)
        agree = int(np.sum(has & (named == np.array(acts))))
        self.track[t] += (n, agree, int(np.sum(~has)))
        return acts


class NoLossPolicy(FL.FleetPolicy):
    """Fixed-price costs table[t, W] (option costs of the relaxed problem, see price_table) plus eps times the true
    chance that the truck is cut off, and the joint choice with the true capacities (fleet.knap)."""

    def __init__(self, pl, eps, table):
        super().__init__(pl, 1, (0, 0, 0, 0))            # rule D parameters are not used by this policy
        self.eps = float(eps)
        self.table = np.asarray(table, dtype=float)
        assert self.table.shape == (pl.T, 2, self.tb.O), self.table.shape

    def _decide(self, t, W, Z, D, lost):
        tb, n = self.tb, self.n
        g = np.array([tb.gid(i, self.nodes[i], t) for i in range(n)], dtype=np.int64)
        OG, A, cnt, _, _ = self._mats(g, t, W)
        C = self.table[t, W][OG] + self.eps * tb.ocut[OG]
        k = FL.knap(C, A, cnt, self.pl.p.M - int(sum(Z)), self.pl.p.K - lost, D)
        return [int(tb.oact[o]) for o in OG[np.arange(n), k]]
