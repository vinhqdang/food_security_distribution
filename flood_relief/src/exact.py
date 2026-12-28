"""Exact solution of tiny instances (n = 2, T up to 4) for the checks.

Independent of the village graph: it works on explicit joint hidden states (W_t, x_t^1, x_t^2) and the depot's
posterior over them. exact_optimum() is the optimal expected hunger cost (backward recursion over posteriors).
exact_policy_cost() evaluates a policy's expected cost exactly by forward propagation of (hidden state, info).
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from model import CAP, Params, enum_village, eat, hunger_cost, rn_trans


def village_after(p, x, o):
    """Hunger cost of one village this period and the state after delivery and eating (before W' draw)."""
    R, N, S, H = x
    Sp = min(S + o["d"], CAP)
    c, Sn, Hn = hunger_cost(N, Sp, H)
    return c, (R, N, Sn, Hn)


def _acts_for(Z):
    return [0, 3] if Z == 1 else [0, 1, 2, 3]


def _feasible(p, acts, Z, D, lost):
    sent = sum(1 for a in acts if a in (1, 2))
    drones = sum(1 for a in acts if a == 3)
    loads = sum(p.truck_loads[a - 1] for a in acts if a in (1, 2)) + drones
    if sent + sum(Z) > p.M or drones > p.K - lost or loads > D:
        return False
    return all(not (a in (1, 2) and Z[i]) for i, a in enumerate(acts))


def initial(p):
    x0 = tuple(p.init)
    return {(p.W0, x0, x0): 1.0}


def exact_optimum(p: Params):
    """Optimal expected hunger cost over all feasible policies (n = 2 by construction of the state)."""
    assert p.n == 2
    Pw = p.Pw()
    memo = {}
    stats = {"nodes": 0}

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
            mass = 0.0
            for gk, hd in groups.items():
                tot = sum(hd.values())
                mass += tot
                o1, o2 = meta[gk]
                newpost = {h: v / tot for h, v in hd.items()}
                Zn = (1 - gk[3] if gk[3] is not None else 0, 1 - gk[4] if gk[4] is not None else 0)
                Dn = D - o1["used"] - o2["used"] + p.F
                lostn = lost + o1["lost"] + o2["lost"]
                total += tot * value(t + 1, newpost, Zn, Dn, lostn)
            assert abs(mass - 1.0) < 1e-9, mass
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
        stats["nodes"] += 1
        return best

    opt = value(0, initial(p), (0, 0), p.cumF(0), 0)
    return opt, stats["nodes"]


def exact_policy_cost(p: Params, graph, action_fn):
    """Exact expected cost of the price policy: forward propagation of (hidden state, policy information).
    The policy's action depends on its information only (village nodes, cut-off flags, food, drones).
    action_fn(t, nodes, Z, D, lost) -> actions."""
    assert p.n == 2
    Pw = p.Pw()
    info = {((graph.root(), graph.root()), (0, 0), p.cumF(0), 0): initial(p)}
    total = 0.0
    for t in range(p.T):
        new = defaultdict(lambda: defaultdict(float))
        for (nodes, Z, D, lost), hd in info.items():
            acts = action_fn(t, list(nodes), list(Z), D, lost)
            for (w, x1, x2), pr in hd.items():
                O1 = enum_village(p, x1, w, acts[0], Z[0])
                O2 = enum_village(p, x2, w, acts[1], Z[1])
                for o1 in O1:
                    h1, xm1 = village_after(p, x1, o1)
                    for o2 in O2:
                        h2, xm2 = village_after(p, x2, o2)
                        pp = pr * o1["p"] * o2["p"]
                        if pp <= 0:
                            continue
                        total += pp * (h1 + h2)
                        if t == p.T - 1:
                            continue
                        for w2 in (0, 1):
                            pw = Pw[w, w2]
                            for q1, (r1, n1) in rn_trans(p, xm1[0], xm1[1], w2):
                                for q2, (r2, n2) in rn_trans(p, xm2[0], xm2[1], w2):
                                    lr1 = r1 if o1["present"] else None
                                    lr2 = r2 if o2["present"] else None
                                    c1, wt1 = graph.child(nodes[0], acts[0], o1["key"], w2, lr1)
                                    c2, wt2 = graph.child(nodes[1], acts[1], o2["key"], w2, lr2)
                                    # wt == 0: observation outside the policy's own model (static reset);
                                    # the true probabilities below are what matter here
                                    Zn = (1 - lr1 if lr1 is not None else 0, 1 - lr2 if lr2 is not None else 0)
                                    Dn = D - o1["used"] - o2["used"] + p.F
                                    ln = lost + o1["lost"] + o2["lost"]
                                    nk = ((c1, c2), Zn, Dn, ln)
                                    new[nk][(w2, (r1, n1, xm1[2], xm1[3]), (r2, n2, xm2[2], xm2[3]))] += (
                                        pp * pw * q1 * q2)
        info = new
    return total
