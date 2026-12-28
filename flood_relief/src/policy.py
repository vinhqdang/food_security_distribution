"""Policies for the simulator. All see what the depot sees: observed water, its news, cut-off trucks, lost drones
and the food at the depot. A policy has start(path), act(t, W, Z, D, lost) -> actions (0 none, 1 truck 6,
2 truck 12, 3 drone 1), and observe(t, W_next, keys, learned, delivered).

Graph-based policies (price, static roads, separate waters, no loss price, myopic) keep one node per village and
move it with the news. The observed water is the label of the graph node (both labels for the separate planner)."""
from __future__ import annotations

import itertools

import numpy as np

from model import Params
from village import VillageGraph, myopic_costs, solve


def _feasible(p, acts, Z, D, lost):
    sent = sum(1 for a in acts if a in (1, 2))
    drones = sum(1 for a in acts if a == 3)
    loads = sum(p.truck_loads[a - 1] for a in acts if a in (1, 2)) + drones
    return sent + sum(Z) <= p.M and drones <= p.K - lost and loads <= D


def choose_from_options(p, options, Z, D, lost):
    """options: list (per village) of lists of (action, cost). Returns the cheapest feasible joint action."""
    best, best_acts = np.inf, None
    for combo in itertools.product(*[range(len(o)) for o in options]):
        acts = [options[i][c][0] for i, c in enumerate(combo)]
        if not _feasible(p, acts, Z, D, lost):
            continue
        cost = sum(options[i][c][1] for i, c in enumerate(combo))
        if cost < best - 1e-12:
            best, best_acts = cost, acts
    assert best_acts is not None
    return best_acts


def village_options(graph, layer_costs, t, nodes, Z):
    L = graph.layers[t]
    out = []
    for i, nid in enumerate(nodes):
        assert graph.nodes_Z[nid] == Z[i], "node and simulator disagree on cut-off truck"
        li = graph.local[nid]
        s = L.opt_start[li]
        e = L.opt_start[li + 1] if li + 1 < len(L.opt_start) else len(L.opt_act)
        out.append([(int(L.opt_act[oi]), float(layer_costs[oi])) for oi in range(s, e)])
    return out


def price_action_fn(graph, sol):
    """Price policy (MODEL.md section 5): village values with the current-period charges removed. The true limits on
    trucks, drones and food are imposed directly, so charging current use as well would count scarcity twice."""
    def fn(t, nodes, Z, D, lost):
        opts = village_options(graph, sol["fut"][t], t, nodes, Z)
        return choose_from_options(graph.p, opts, Z, D, lost)
    return fn


def myopic_action_fn(graph):
    costs = myopic_costs(graph)

    def fn(t, nodes, Z, D, lost):
        opts = village_options(graph, costs[t], t, nodes, Z)
        return choose_from_options(graph.p, opts, Z, D, lost)
    return fn


class NodePolicy:
    def __init__(self, graph: VillageGraph, action_fn):
        self.g = graph
        self.p = graph.p
        self.n = self.p.n
        self.action_fn = action_fn
        self.reset_count = 0      # observations that contradicted the planning model (zero-weight children)

    def start(self, path):
        self.nodes = [self.g.root()] * self.n
        self.acts = [0] * self.n

    def act(self, t, W, Z, D, lost):
        self.acts = list(self.action_fn(t, self.nodes, Z, D, lost))
        return self.acts

    def observe(self, t, W2, keys, learned, delivered):
        for i in range(self.n):
            cid, wt = self.g.child(self.nodes[i], self.acts[i], keys[i], W2, learned[i])
            if wt <= 0:
                self.reset_count += 1
            self.nodes[i] = cid


def PricePolicy(graph, mu, nu, eta, zcharge=True, lostfut=True):
    sol = solve(graph, mu, nu, eta, zcharge, lostfut)
    return NodePolicy(graph, price_action_fn(graph, sol))


def MyopicPolicy(graph):
    return NodePolicy(graph, myopic_action_fn(graph))


class NoDeliveryPolicy:
    def start(self, path):
        pass

    def act(self, t, W, Z, D, lost):
        return [0] * len(Z)

    def observe(self, t, W2, keys, learned, delivered):
        pass
