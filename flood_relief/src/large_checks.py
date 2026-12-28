"""Checks of large.py. Each check returns numbers and a pass/fail flag; failures are kept in the output, never
loosened. Exact values come from exact.py (tiny instances, n = 2) and from exact_ctg below, which is the exact
cost-to-go from an arbitrary information state (same recursion as exact.exact_optimum, started from a given state).
"""
from __future__ import annotations

import time
from collections import defaultdict

import numpy as np

from checks import TINY
from exact import _acts_for, _feasible, exact_optimum, exact_policy_cost, village_after
from large import Planner, CasePolicy, choose_bruteforce, choose_joint, simulate, uniforms, Setting
from model import Params, enum_village, rn_trans, xdec
from village import VillageGraph


# ---------------------------------------------------------------- DP against brute force
def check_dp(cases=3000, seed=5):
    """choose_joint against enumeration on random small cases: equal cost, equal (lexicographic) action, feasible."""
    rng = np.random.default_rng(seed)
    mism_cost = mism_act = infeasible = 0
    n_ties = 0
    for _ in range(cases):
        n = int(rng.integers(1, 6))
        Mav, Kav, D = int(rng.integers(0, 3)), int(rng.integers(0, 4)), int(rng.integers(0, 30))
        options = []
        for _v in range(n):
            if rng.uniform() < 0.3:
                acts = np.array([0, 3])
            else:
                acts = np.array([0, 1, 2, 3])
            if rng.uniform() < 0.5:
                costs = rng.integers(0, 4, size=len(acts)).astype(float)   # integer costs: many exact ties
            else:
                costs = rng.uniform(0, 5, size=len(acts))
            options.append((acts, costs))
        bc, ba = choose_brute_safe(options, Mav, Kav, D)
        if ba is None:
            continue
        ac = choose_joint(options, Mav, Kav, D)
        cost_dp = sum(float(options[i][1][list(options[i][0]).index(a)]) for i, a in enumerate(ac))
        if abs(cost_dp - bc) > 1e-9:
            mism_cost += 1
        if list(ac) != list(ba):
            mism_act += 1
        n_ties += int(_has_tie(options, Mav, Kav, D, bc))
    return dict(cases=cases, cost_mismatch=mism_cost, action_mismatch=mism_act, ties_seen=n_ties,
                passed=bool(mism_cost == 0 and mism_act == 0))


def choose_brute_safe(options, Mav, Kav, D):
    """Brute force that returns (None, None) when no joint action is feasible (never happens: all-nothing is)."""
    c, a = choose_bruteforce(options, Mav, Kav, D)
    return c, a


def _has_tie(options, Mav, Kav, D, best):
    """True if two different feasible joint actions attain the best cost (a real tie)."""
    import itertools
    from large import ACTION_DRONE, ACTION_TRUCK, LOAD
    cnt = 0
    for combo in itertools.product(*[range(len(a)) for a, _ in options]):
        acts = [int(options[i][0][c]) for i, c in enumerate(combo)]
        if sum(ACTION_TRUCK[a] for a in acts) > Mav or sum(ACTION_DRONE[a] for a in acts) > Kav:
            continue
        if sum(LOAD[a] for a in acts) > D:
            continue
        cost = sum(float(options[i][1][c]) for i, c in enumerate(combo))
        if abs(cost - best) <= 1e-9:
            cnt += 1
    return cnt > 1


# ---------------------------------------------------------------- exact cost-to-go from a given state
def exact_ctg(p: Params, t0, post, Z, D, lost):
    """Optimal expected hunger cost from period t0 on, from the depot's posterior post over (W, x1, x2) (n = 2)."""
    Pw = p.Pw()
    memo = {}

    def joint_value(t, post, Z, D, lost, acts):
        imm = 0.0
        groups = defaultdict(lambda: defaultdict(float))
        meta = {}
        for (w, x1, x2), pr in post.items():
            O1 = enum_village(p, x1, w, acts[0], Z[0])
            O2 = enum_village(p, x2, w, acts[1], Z[1])
            for o1 in O1:
                h1, xm1 = village_after(p, x1, o1)
                for o2 in O2:
                    h2, xm2 = village_after(p, x2, o2)
                    pp = pr * o1["p"] * o2["p"]
                    if pp <= 0:
                        continue
                    imm += pp * (h1 + h2)
                    if t == p.T - 1:
                        continue
                    for w2 in (0, 1):
                        pw = Pw[w, w2]
                        for q1, (r1, n1) in rn_trans(p, xm1[0], xm1[1], w2):
                            for q2, (r2, n2) in rn_trans(p, xm2[0], xm2[1], w2):
                                wt = pp * pw * q1 * q2
                                gk = (w2, o1["key"], o2["key"],
                                      r1 if o1["present"] else None, r2 if o2["present"] else None)
                                groups[gk][(w2, (r1, n1, xm1[2], xm1[3]), (r2, n2, xm2[2], xm2[3]))] += wt
                                meta[gk] = (o1, o2)
        total = imm
        if t < p.T - 1:
            for gk, hd in groups.items():
                tot = sum(hd.values())
                newpost = {h: v / tot for h, v in hd.items()}
                o1, o2 = meta[gk]
                Zn = (1 - gk[3] if gk[3] is not None else 0, 1 - gk[4] if gk[4] is not None else 0)
                Dn = D - o1["used"] - o2["used"] + p.F
                lostn = lost + o1["lost"] + o2["lost"]
                total += tot * value(t + 1, newpost, Zn, Dn, lostn)
        return total

    def value(t, post, Z, D, lost):
        if t == p.T:
            return 0.0
        key = (t, Z, D, lost, tuple(sorted((h, round(pr, 12)) for h, pr in post.items())))
        if key in memo:
            return memo[key]
        best = np.inf
        for a1 in _acts_for(Z[0]):
            for a2 in _acts_for(Z[1]):
                acts = (a1, a2)
                if not _feasible(p, acts, Z, D, lost):
                    continue
                best = min(best, joint_value(t, post, Z, D, lost, acts))
        memo[key] = best
        return best

    return value(t0, post, tuple(Z), D, lost)


def posterior_of(graph: VillageGraph, nodes, eps=1e-12):
    """Joint posterior (W, x1, x2) implied by the two village beliefs at their nodes (villages are conditionally
    independent given the observed water path, so the joint is the product)."""
    n1, n2 = nodes
    w = graph.nodes_lab[n1]
    assert graph.nodes_lab[n2] == w
    b1, b2 = graph.nodes_B[n1], graph.nodes_B[n2]
    x1s, x2s = np.flatnonzero(b1 > eps), np.flatnonzero(b2 > eps)
    return {(w, xdec(int(a)), xdec(int(b))): float(b1[a] * b2[b]) for a in x1s for b in x2s}


# ---------------------------------------------------------------- tiny instances
def tiny_checks(label, p_kw, n_states=6, seed=3):
    """Exact optimum, Markov bound, tree bound, exact costs of the policies, and bound vs exact cost-to-go at
    random later states reached by the re-pricing policy."""
    t_all = time.time()
    p = Params(**p_kw)
    opt, states = exact_optimum(p)
    g = VillageGraph(p, "true")
    gs = VillageGraph(p, "static")
    pl = Planner(p, 2, {("true", "x"): g, ("static", "x"): gs}, ["x", "x"])
    out = dict(name=label, optimum=opt, dp_states=states)
    out["markov_bound"] = pl.base_prices("true", True, True)["best"]
    out["markov_upper"] = pl.base_prices("true", True, True)["upper"]
    tr = pl.tree_bound("true", True, True)
    out["tree_bound"], out["tree_upper"] = tr["best"], tr["upper"]
    out["tree_ge_markov"] = bool(tr["best"] >= out["markov_bound"] - 1e-9)
    out["tree_le_opt"] = bool(tr["upper"] <= opt + 1e-9 and tr["best"] <= opt + 1e-9)
    for mode, fn in [
        ("reprice", lambda t, nd, Z, D, lo: pl.reprice("true", True, True, t, nd, Z, D, lo)[0]),
        ("fixed_price", lambda t, nd, Z, D, lo: pl.fixed("true", True, True, t, nd, Z, D, lo)),
        ("myopic", lambda t, nd, Z, D, lo: pl.myopic("true", t, nd, Z, D, lo)),
    ]:
        out[mode] = exact_policy_cost(p, g, fn)
    out["reprice_no_loss"] = exact_policy_cost(p, g, lambda t, nd, Z, D, lo: pl.reprice(
        "true", False, False, t, nd, Z, D, lo)[0])
    out["static_myopic"] = exact_policy_cost(p, gs, lambda t, nd, Z, D, lo: pl.myopic("static", t, nd, Z, D, lo))
    out["reprice_static"] = exact_policy_cost(p, gs, lambda t, nd, Z, D, lo: pl.reprice(
        "static", True, True, t, nd, Z, D, lo)[0])
    out["bound_le_opt"] = bool(out["markov_bound"] <= opt + 1e-9)
    out["policies_ge_opt"] = bool(all(out[k] >= opt - 1e-9 for k in
                                      ["reprice", "fixed_price", "myopic", "reprice_no_loss", "static_myopic",
                                       "reprice_static"]))
    # random later states visited by re-pricing: bound at the state versus exact cost-to-go from that state
    rng = np.random.default_rng(seed)
    S = Setting("tiny", 2, p, {"x": p}, ["x", "x"])
    U = uniforms(rng, 40, p.T, 2)
    pol = CasePolicy(pl, "reprice")
    seen = []
    orig_act = pol.act

    def logging_act(t, W, Z, D, lost):
        seen.append((t, list(pol.nodes), list(Z), D, lost))
        return orig_act(t, W, Z, D, lost)
    pol.act = logging_act
    simulate(S, pol, U)
    later = [s for s in seen if s[0] >= 1]
    pick = [later[i] for i in rng.permutation(len(later))[:n_states]] if later else []
    rows = []
    for (t, nodes, Z, D, lost) in pick:
        post = posterior_of(g, nodes)
        ctg = exact_ctg(p, t, post, Z, D, lost)
        b = pl.bound_at("true", True, True, t, nodes, D, lost)["best"]
        rows.append(dict(t=t, bound=b, exact_ctg=ctg, ok=bool(b <= ctg + 1e-9)))
    out["state_checks"] = rows
    out["states_ok"] = bool(all(r["ok"] for r in rows))
    out["passed"] = bool(out["bound_le_opt"] and out["policies_ge_opt"] and out["tree_ge_markov"]
                         and out["tree_le_opt"] and out["states_ok"])
    out["seconds"] = time.time() - t_all
    return out
