"""Single-village problem on information states (MODEL.md section 5), for three planning models.

kind = 'true'   : the model of section 3 (labels = water W).
kind = 'static' : planner that believes roads never change after the last sighting (a = b = 0 in the
                  road dynamics); headcounts and stock as in the true model; zero-probability observations that
                  contradict it reset the road belief to the observed road (zero-weight children).
kind = 'sep'    : separate-water planner. Labels are pairs (a, b): a drives the roads and the drone loss, b drives
                  headcounts; the planner believes the two chains are independent, each with the true water law, and
                  that it observes both. On the observed path a = b, so its beliefs about the present equal the
                  true ones and only its view of the future differs.

A node is (t, label, Z, belief): belief is the depot's posterior over x_t = (R, N, S, H), label is the observed
water (true, static) or the (a, b) pair (sep, label index 2a+b), Z = 1 if a truck is cut off at the village.

Options at a node: 0 nothing, 1 truck 6, 2 truck 12 (only if Z = 0), 3 drone 1.
Charges (section 5): truck sent mu_t(label); cut-off truck, every period it is cut off, mu_t(label) (flag
zcharge); drone sent nu_t(label) and, if lost, G_nu_t = E[sum_{s>t} nu_s | label] (flag lostfut); q food loaded
eta_t(label) q and, per unit used, G_eta_t = E[sum_{s>t} eta_s | label].
"""
from __future__ import annotations

import numpy as np

from model import (CAP, EPS, MASK_R, NR, NX, NN, NS, NH, R_OF, N_OF, S_OF, H_OF, Params, hunger_vec,
                   kernel, sep_kernel, xidx, rn_trans)


class Layer:
    pass


class VillageGraph:
    def __init__(self, p: Params, kind: str = "true"):
        assert kind in ("true", "static", "sep")
        self.p = p
        self.kind = kind
        self.static = kind == "static"
        self.sep = kind == "sep"
        self.Pw = p.Pw()
        self.nlab = 4 if self.sep else 2
        self.Lmat = np.kron(self.Pw, self.Pw) if self.sep else self.Pw
        self.T = p.T
        self.root_label = (2 * p.W0 + p.W0) if self.sep else p.W0
        self.nodes_t, self.nodes_lab, self.nodes_Z, self.nodes_B = [], [], [], []
        self.node_opts = []
        self.layer_nodes = [[] for _ in range(self.T)]
        self.keymap = [dict() for _ in range(self.T)]
        self.local = []
        ds = tuple(sorted({0, 1} | set(p.truck_loads)))
        if self.static:
            self.kern = self._static_kernels(p, ds)
        elif not self.sep:
            self.kern = {(d, w2): kernel(p, d, w2) for d in ds for w2 in (0, 1)}
        b0 = np.zeros(NX)
        b0[xidx(*p.init)] = 1.0
        self._new_node(0, self.root_label, 0, b0)
        for t in range(self.T):
            i = 0
            while i < len(self.layer_nodes[t]):
                self._expand(self.layer_nodes[t][i])
                i += 1
        self._build_layers()

    # ------------------------------------------------------------------ helpers
    def road_label(self, lab):
        return lab // 2 if self.sep else lab

    def _static_kernels(self, p, ds):
        K = {}
        for d in ds:
            for w2 in (0, 1):
                Kt = kernel(p, d, w2)
                Kd = np.zeros((NX, NX))
                for i in range(NX):
                    R, N = int(R_OF[i]), int(N_OF[i])
                    pn = [(p.g[w2], N + 1), (1 - p.g[w2], N)] if N < 2 else [(1.0, N)]
                    for j in np.flatnonzero(Kt[i]):
                        if int(R_OF[j]) != R:
                            continue
                        Kd[i, j] = sum(q_ for q_, nn in pn if nn == int(N_OF[j]))
                    s = Kd[i].sum()
                    if s > 0:
                        Kd[i] /= s
                K[(d, w2)] = Kd
        return K

    def _new_node(self, t, lab, Z, belief):
        b = np.where(belief < EPS, 0.0, belief)
        b = b / b.sum()
        key = (lab, Z, np.round(b, 10).tobytes())
        if key in self.keymap[t]:
            return self.keymap[t][key]
        nid = len(self.nodes_t)
        self.nodes_t.append(t)
        self.nodes_lab.append(lab)
        self.nodes_Z.append(Z)
        self.nodes_B.append(b)
        self.node_opts.append(None)
        self.local.append(len(self.layer_nodes[t]))
        self.layer_nodes[t].append(nid)
        self.keymap[t][key] = nid
        return nid

    def _nsh_support(self, b):
        m = b.reshape(NR, NN, NS, NH).sum(axis=0)
        return [(nn, s, h) for nn in range(NN) for s in range(NS) for h in range(NH) if m[nn, s, h] > EPS]

    def _reset_post(self, b, r):
        m = b.reshape(NR, NN, NS, NH).sum(axis=0)
        post = np.zeros((NR, NN, NS, NH))
        post[r] = m
        post = post.reshape(-1)
        return post / post.sum()

    def _outcomes(self, t, nid, act):
        p = self.p
        b = self.nodes_B[nid]
        lab = self.nodes_lab[nid]
        Z = self.nodes_Z[nid]
        w_road = self.road_label(lab)
        outs = []
        xs = np.flatnonzero(b > EPS)
        if act == 0:
            outs.append(dict(key=("none",), p=1.0, post=b, d=0, used=0, lost=0, present=(Z == 1)))
        elif act in (1, 2):
            q = p.truck_loads[act - 1]
            P1 = b[MASK_R[1]].sum()
            P0 = b[MASK_R[0]].sum()
            for x in xs:
                if R_OF[x] == 1:
                    e = np.zeros(NX)
                    e[x] = 1.0
                    outs.append(dict(key=("T1", int(x)), p=b[x], post=e, d=q, used=q, lost=0, present=True))
            if P0 > EPS:
                post = np.where(MASK_R[0], b, 0.0)
                outs.append(dict(key=("T0",), p=P0, post=post / P0, d=0, used=0, lost=0, present=False))
            elif self.static:
                outs.append(dict(key=("T0",), p=0.0, post=self._reset_post(b, 0), d=0, used=0, lost=0,
                                 present=False))
            if self.static and P1 <= EPS:
                for (nn, s, h) in self._nsh_support(b):
                    x = xidx(1, nn, s, h)
                    e = np.zeros(NX)
                    e[x] = 1.0
                    outs.append(dict(key=("T1", x), p=0.0, post=e, d=q, used=q, lost=0, present=True))
        else:
            lw = p.l[w_road]
            outs.append(dict(key=("Dl",), p=lw, post=b, d=0, used=1, lost=1, present=(Z == 1)))
            for x in xs:
                e = np.zeros(NX)
                e[x] = 1.0
                outs.append(dict(key=("D", int(x)), p=(1 - lw) * b[x], post=e, d=1, used=1, lost=0,
                                 present=(Z == 1)))
            if self.static:
                r_here = int(np.argmax([b[MASK_R[0]].sum(), b[MASK_R[1]].sum()]))
                for (nn, s, h) in self._nsh_support(b):
                    x = xidx(1 - r_here, nn, s, h)
                    e = np.zeros(NX)
                    e[x] = 1.0
                    outs.append(dict(key=("D", x), p=0.0, post=e, d=1, used=1, lost=0, present=(Z == 1)))
        return outs

    def _children(self, t, nid, out):
        """Children of one outcome: dict key -> (child id, probability weight).
        true/static key: (w2, learned R or None). sep key: (a2, b2, learned R or None)."""
        if t == self.T - 1:
            return {}
        lab = self.nodes_lab[nid]
        Z = self.nodes_Z[nid]
        ch = {}
        post = out["post"]
        d = out["d"]
        if self.sep:
            for a2 in (0, 1):
                for b2 in (0, 1):
                    lab2 = 2 * a2 + b2
                    pred = post @ sep_kernel(self.p, d, a2, b2)
                    if not out["present"]:
                        ch[(a2, b2, None)] = (self._new_node(t + 1, lab2, 0, pred), self.Lmat[lab, lab2])
                        continue
                    for r2 in (0, 1):
                        mass = pred[MASK_R[r2]].sum()
                        if mass > EPS:
                            vec = np.where(MASK_R[r2], pred, 0.0) / mass
                            ch[(a2, b2, r2)] = (self._new_node(t + 1, lab2, 1 - r2, vec),
                                                self.Lmat[lab, lab2] * mass)
            return ch
        for w2 in (0, 1):
            pw = self.Pw[lab, w2]
            pred = post @ self.kern[(d, w2)]
            if out["present"]:
                for r2 in (0, 1):
                    mass = pred[MASK_R[r2]].sum()
                    if mass > EPS:
                        vec = np.where(MASK_R[r2], pred, 0.0) / mass
                        wt = pw * mass
                    elif self.static:
                        m = pred.reshape(NR, NN, NS, NH).sum(axis=0).reshape(-1)
                        vec = np.zeros(NX)
                        vec[MASK_R[r2]] = m
                        vec = vec / vec.sum()
                        wt = 0.0
                    else:
                        continue
                    cid = self._new_node(t + 1, w2, 1 - r2, vec)
                    ch[(w2, r2)] = (cid, wt)
            else:
                cid = self._new_node(t + 1, w2, 0, pred)
                ch[(w2, None)] = (cid, pw)
        return ch

    def _expand(self, nid):
        t = self.nodes_t[nid]
        Z = self.nodes_Z[nid]
        acts = [0, 3] if Z == 1 else [0, 1, 2, 3]
        opts = {}
        for act in acts:
            outs = self._outcomes(t, nid, act)
            base = cLost = cUsed = 0.0
            od = {}
            for o in outs:
                base += o["p"] * float(o["post"] @ hunger_vec(o["d"]))
                cLost += o["p"] * o["lost"]
                cUsed += o["p"] * o["used"]
                od[o["key"]] = dict(p=o["p"], children=self._children(t, nid, o))
            opts[act] = dict(base=base, cLost=cLost, cUsed=cUsed, outs=od)
        self.node_opts[nid] = opts

    def _build_layers(self):
        T = self.T
        self.layers = []
        for t in range(T):
            L = Layer()
            ids = self.layer_nodes[t]
            L.ids = ids
            L.nw = np.array([self.nodes_lab[i] for i in ids], dtype=int)
            L.nZ = np.array([self.nodes_Z[i] for i in ids], dtype=float)
            opt_node, opt_act, opt_base, opt_cLost, opt_cUsed, opt_start = [], [], [], [], [], []
            e_opt, e_child, e_w = [], [], []
            for li, nid in enumerate(ids):
                opt_start.append(len(opt_act))
                for act in sorted(self.node_opts[nid].keys()):
                    od = self.node_opts[nid][act]
                    oi = len(opt_act)
                    opt_node.append(li)
                    opt_act.append(act)
                    opt_base.append(od["base"])
                    opt_cLost.append(od["cLost"])
                    opt_cUsed.append(od["cUsed"])
                    if t < T - 1:
                        for key, o in od["outs"].items():
                            for _, (cid, wt) in o["children"].items():
                                e_opt.append(oi)
                                e_child.append(self.local[cid])
                                e_w.append(o["p"] * wt)
            L.opt_node = np.array(opt_node, dtype=int)
            L.opt_act = np.array(opt_act, dtype=int)
            L.opt_base = np.array(opt_base, dtype=float)
            L.opt_cLost = np.array(opt_cLost, dtype=float)
            L.opt_cUsed = np.array(opt_cUsed, dtype=float)
            L.opt_start = np.array(opt_start, dtype=int)
            L.e_opt = np.array(e_opt, dtype=int)
            L.e_child = np.array(e_child, dtype=int)
            L.e_w = np.array(e_w, dtype=float)
            L.opt_isTruck = ((L.opt_act == 1) | (L.opt_act == 2)).astype(float)
            L.opt_isDrone = (L.opt_act == 3).astype(float)
            L.opt_q = np.select([L.opt_act == 1, L.opt_act == 2, L.opt_act == 3],
                                [self.p.truck_loads[0], self.p.truck_loads[1], 1], 0).astype(float)
            L.opt_w = L.nw[L.opt_node]
            L.e_node = L.opt_node[L.e_opt] if len(L.e_opt) else np.zeros(0, dtype=int)
            self.layers.append(L)

    # ------------------------------------------------------------------ queries
    def n_nodes(self):
        return len(self.nodes_t)

    def child(self, nid, act, key, w2, r):
        """Child after news `key` when the observed water is w2 (both labels for sep) and the learned road is r.
        Returns (child id, probability weight)."""
        od = self.node_opts[nid][act]["outs"][key]
        if self.sep:
            return od["children"][(w2, w2, r)]
        return od["children"][(w2, r)]

    def root(self):
        return 0


def solve(graph: VillageGraph, mu, nu, eta, zcharge=True, lostfut=True):
    """Backward recursion at label prices mu, nu, eta with shape (T, nlab)."""
    T = graph.T
    Lm = graph.Lmat
    Gnu = np.zeros((T, graph.nlab))
    Geta = np.zeros((T, graph.nlab))
    for t in range(T - 2, -1, -1):
        if lostfut:
            Gnu[t] = Lm @ (nu[t + 1] + Gnu[t + 1])
        Geta[t] = Lm @ (eta[t + 1] + Geta[t + 1])
    V, fut, Q = [None] * T, [None] * T, [None] * T
    Vnext = None
    for t in reversed(range(T)):
        L = graph.layers[t]
        if t < T - 1:
            child_sum = np.bincount(L.e_opt, weights=Vnext[L.e_child] * L.e_w, minlength=len(L.opt_act))
        else:
            child_sum = np.zeros(len(L.opt_act))
        f = L.opt_base + L.opt_cLost * Gnu[t][L.opt_w] + L.opt_cUsed * Geta[t][L.opt_w] + child_sum
        cur = L.opt_isTruck * mu[t][L.opt_w] + L.opt_isDrone * nu[t][L.opt_w] + L.opt_q * eta[t][L.opt_w]
        q = f + cur
        mins = np.minimum.reduceat(q, L.opt_start)
        Vt = mins + (mu[t][L.nw] * L.nZ if zcharge else 0.0)
        V[t], fut[t], Q[t] = Vt, f, q
        Vnext = Vt
    return dict(V=V, fut=fut, Q=Q, Gnu=Gnu, Geta=Geta, root=float(V[0][0]))


def myopic_costs(graph: VillageGraph):
    """Per layer, option costs for the myopic policy: this period's expected hunger plus the next period's
    expected hunger with no further deliveries."""
    T = graph.T
    hv0 = hunger_vec(0)
    out = []
    for t in range(T):
        L = graph.layers[t]
        if t < T - 1:
            H0 = np.array([graph.nodes_B[i] @ hv0 for i in graph.layers[t + 1].ids])
            nxt = np.bincount(L.e_opt, weights=L.e_w * H0[L.e_child], minlength=len(L.opt_act))
            out.append(L.opt_base + nxt)
        else:
            out.append(L.opt_base.copy())
    return out


def chosen_and_usage(graph, sol, mu, nu, eta, zcharge=True, lostfut=True):
    T = graph.T
    Lm = graph.Lmat
    nlab = graph.nlab
    reach = [np.array([1.0])]
    chosen = [None] * T
    usage_mu = np.zeros((T, nlab))
    usage_nu = np.zeros((T, nlab))
    usage_eta = np.zeros((T, nlab))
    lostE = np.zeros((T, nlab))
    usedE = np.zeros((T, nlab))
    for t in range(T):
        L = graph.layers[t]
        Q = sol["Q"][t]
        mins = np.minimum.reduceat(Q, L.opt_start)
        is_min = np.flatnonzero(Q <= mins[L.opt_node] + 1e-10)
        _, first = np.unique(L.opt_node[is_min], return_index=True)
        ch = is_min[first]
        chosen[t] = ch
        r = reach[t]
        zc = L.nZ if zcharge else 0.0
        cm = r * (L.opt_isTruck[ch] + zc)
        cn = r * L.opt_isDrone[ch]
        ce = r * L.opt_q[ch]
        cl = r * L.opt_cLost[ch]
        cu = r * L.opt_cUsed[ch]
        for lab in range(nlab):
            m = L.nw == lab
            usage_mu[t, lab] += cm[m].sum()
            usage_nu[t, lab] += cn[m].sum()
            usage_eta[t, lab] += ce[m].sum()
            lostE[t, lab] += cl[m].sum()
            usedE[t, lab] += cu[m].sum()
        if t < T - 1:
            is_ch = np.zeros(len(L.opt_act), dtype=bool)
            is_ch[ch] = True
            wts = r[L.e_node] * L.e_w * is_ch[L.e_opt]
            reach.append(np.bincount(L.e_child, weights=wts, minlength=len(graph.layers[t + 1].ids)))
    return dict(usage_mu=usage_mu, usage_nu=usage_nu, usage_eta=usage_eta, lostE=lostE, usedE=usedE,
                chosen=chosen)


def label_marginals(graph):
    T = graph.T
    e = np.zeros(graph.nlab)
    e[graph.root_label] = 1.0
    out = np.zeros((T, graph.nlab))
    for t in range(T):
        out[t] = e
        e = e @ graph.Lmat
    return out


def bound_and_subgradient(graph, mu, nu, eta, zcharge=True, lostfut=True):
    """Bound of the planning model at prices (all villages identical) and a supergradient."""
    p = graph.p
    T, n = p.T, p.n
    Lm = graph.Lmat
    sol = solve(graph, mu, nu, eta, zcharge, lostfut)
    use = chosen_and_usage(graph, sol, mu, nu, eta, zcharge, lostfut)
    Pm = label_marginals(graph)
    pen = 0.0
    for t in range(T):
        pen += p.M * (Pm[t] @ mu[t]) + p.K * (Pm[t] @ nu[t]) + p.cumF(t) * (Pm[t] @ eta[t])
    B = n * sol["root"] - pen
    gmu = n * use["usage_mu"] - p.M * Pm
    gnu = np.zeros((T, graph.nlab))
    geta = np.zeros((T, graph.nlab))
    for s in range(T):
        gnu[s] = n * use["usage_nu"][s]
        geta[s] = n * use["usage_eta"][s]
        for t in range(s):
            P_ts = np.linalg.matrix_power(Lm, s - t)
            if lostfut:
                gnu[s] += n * (use["lostE"][t] @ P_ts)
            geta[s] += n * (use["usedE"][t] @ P_ts)
        gnu[s] -= p.K * Pm[s]
        geta[s] -= p.cumF(s) * Pm[s]
    grad = np.concatenate([gmu.ravel(), gnu.ravel(), geta.ravel()])
    return B, grad, sol, use


def unpack(x, T, nlab=2):
    x = np.asarray(x, float)
    k = T * nlab
    return x[:k].reshape(T, nlab), x[k:2 * k].reshape(T, nlab), x[2 * k:3 * k].reshape(T, nlab)


def pack(mu, nu, eta):
    return np.concatenate([np.ravel(mu), np.ravel(nu), np.ravel(eta)])
