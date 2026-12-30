"""Section 3 of MODEL.md: parameters, transition kernels, hunger cost and the true simulator.

Village state x = (R, N, S, H): R in {0,1}, N in {0,1,2} (10, 180, 540 people), S in 0..12 units, H in 0..2.
Timing within period t (see MODEL.md section 3):
  1. depot sees W_t and its news; picks one action per village (0 none, 1 truck 6, 2 truck 12, 3 drone 1);
  2. truck: R=1 unloads and reveals x_t; R=0 turns back (load returned, R revealed).
     drone: lost with prob l(W_t) (nothing revealed, unit used); else unloads and reveals x_t.
     Stock above 12 is wasted.
  3. people eat; cost c_H per 90 hungry people, H = value before the period;
  4. W_{t+1} drawn; R and N move with a, b, g of W_{t+1};
  5. a truck that unloaded, or one still cut off, learns R_{t+1}; it is cut off (Z=1) iff R_{t+1}=0.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

NR, NN, NS, NH = 2, 3, 13, 3
NX = NR * NN * NS * NH          # 234 village states
CAP = 12                        # stock cap (units)
NEED = (0, 2, 6)                # need in units for classes 0, 1, 2
CH = (1.0, 2.0, 4.0)            # hunger cost per 90 hungry people, by H
EPS = 1e-12                     # belief mass below this is dropped


def xidx(R, N, S, H):
    return ((R * NN + N) * NS + S) * NH + H


def xdec(i):
    H = i % NH
    i //= NH
    S = i % NS
    i //= NS
    N = i % NN
    R = i // NN
    return R, N, S, H


R_OF = np.array([xdec(i)[0] for i in range(NX)])
N_OF = np.array([xdec(i)[1] for i in range(NX)])
S_OF = np.array([xdec(i)[2] for i in range(NX)])
H_OF = np.array([xdec(i)[3] for i in range(NX)])
MASK_R = [R_OF == 0, R_OF == 1]


@dataclass(frozen=True)
class Params:
    """Parameters of MODEL.md section 3. Units: food in units of 90 rations."""

    T: int = 6
    n: int = 3
    M: int = 1                   # trucks
    K: int = 2                   # drones
    F0: int = 12                 # food inflow at t = 0
    F: int = 6                   # food inflow at t >= 1
    u: float = 0.3               # P(W_{t+1}=1 | W_t=0)
    v: float = 0.7               # P(W_{t+1}=1 | W_t=1)
    a: tuple = (0.05, 0.35)      # P(open road cut | w)
    b: tuple = (0.4, 0.1)        # P(cut road reopens | w)
    g: tuple = (0.05, 0.35)      # P(headcount class rises | w)
    l: tuple = (0.05, 0.25)      # P(drone lost | w)
    W0: int = 1                  # water at t = 0 (known)
    truck_loads: tuple = (6, 12)
    init: tuple = (1, 0, 1, 0)   # (R, N, S, H) of every village at t = 0, known to the depot
    label: str = "base"
    c0: float = 0.0              # P(a class-0 village with stock > 0 after delivery uses one unit on a day)

    def cumF(self, t):
        return self.F0 + self.F * t

    def Pw(self):
        return np.array([[1 - self.u, self.u], [1 - self.v, self.v]])

    def check_monotone(self):
        ok = self.v >= self.u
        ok &= self.a[1] >= self.a[0] and self.g[1] >= self.g[0]
        ok &= self.b[1] <= self.b[0]
        ok &= all(self.a[w] <= 1 - self.b[w] + 1e-15 for w in (0, 1))
        return bool(ok)

    def with_(self, **kw):
        d = dict(self.__dict__)
        d.update(kw)
        return Params(**d)


def eat(N, Sp, H):
    """People eat. Returns (hungry people, stock after, H after)."""
    if N == 0:
        hungry = 10.0 if Sp == 0 else 0.0
        Sn = Sp
        anyh = Sp == 0
    else:
        need = NEED[N]
        short = max(need - Sp, 0)
        hungry = 90.0 * short
        Sn = max(Sp - need, 0)
        anyh = short > 0
    Hn = min(H + 1, 2) if anyh else 0
    return hungry, Sn, Hn


def hunger_cost(N, Sp, H):
    hungry, Sn, Hn = eat(N, Sp, H)
    return CH[H] * hungry / 90.0, Sn, Hn


def rn_trans(p, R, N, w2):
    """List of (prob, (R', N')) for one village given W_{t+1} = w2."""
    out_r = []
    if R == 1:
        out_r = [(p.a[w2], 0), (1 - p.a[w2], 1)]
    else:
        out_r = [(p.b[w2], 1), (1 - p.b[w2], 0)]
    if N < 2:
        out_n = [(p.g[w2], N + 1), (1 - p.g[w2], N)]
    else:
        out_n = [(1.0, N)]
    return [(pr * pn, (r, nn)) for pr, r in out_r for pn, nn in out_n if pr * pn > 0]


@lru_cache(maxsize=None)
def kernel(p: Params, d: int, w2: int):
    """Row-stochastic NX x NX matrix: x_t -> x_{t+1} given delivered units d and W_{t+1} = w2.
    Only the stock and hunger are deterministic; R and N move as in rn_trans."""
    K = np.zeros((NX, NX))
    for i in range(NX):
        R, N, S, H = int(R_OF[i]), int(N_OF[i]), int(S_OF[i]), int(H_OF[i])
        Sp = min(S + d, CAP)
        if p.c0 > 0 and N == 0 and Sp > 0:
            # small consumption: one unit is used with probability c0 (no hunger either way)
            splits = ((p.c0, Sp - 1, 0), (1 - p.c0, Sp, 0))
        else:
            _, Sn, Hn = hunger_cost(N, Sp, H)
            splits = ((1.0, Sn, Hn),)
        for pc, Sn, Hn in splits:
            for pr, (r2, n2) in rn_trans(p, R, N, w2):
                K[i, xidx(r2, n2, Sn, Hn)] += pr if pc == 1.0 else pr * pc
    return K


@lru_cache(maxsize=None)
def hunger_vec(d: int):
    """Expected hunger cost of each state x when d units are delivered this period."""
    out = np.zeros(NX)
    for i in range(NX):
        R, N, S, H = int(R_OF[i]), int(N_OF[i]), int(S_OF[i]), int(H_OF[i])
        out[i] = hunger_cost(N, min(S + d, CAP), H)[0]
    return out


def enum_village(p: Params, x, w, act, Z):
    """Exact outcomes at one village for explicit state x = (R,N,S,H), water w, action act and truck flag Z.
    Returns list of dicts: p, key (news), d (units delivered), used (food units used), lost (drone lost),
    present (truck at village, so R_{t+1} is learned)."""
    R, N, S, H = x
    res = []
    if act == 0:
        res.append(dict(p=1.0, key=("none",), d=0, used=0, lost=0, present=(Z == 1)))
    elif act in (1, 2):
        q = p.truck_loads[act - 1]
        if R == 1:
            res.append(dict(p=1.0, key=("T1", xidx(R, N, S, H)), d=q, used=q, lost=0, present=True))
        else:
            res.append(dict(p=1.0, key=("T0",), d=0, used=0, lost=0, present=False))
    else:
        pl = p.l[w]
        res.append(dict(p=pl, key=("Dl",), d=0, used=1, lost=1, present=(Z == 1)))
        res.append(dict(p=1 - pl, key=("D", xidx(R, N, S, H)), d=1, used=1, lost=0, present=(Z == 1)))
    return res


def draw_water(p: Params, W, uW):
    return 1 if uW < (p.v if W == 1 else p.u) else 0


def simulate(p: Params, policy, U_w, U_drone, U_road, U_head, strict=True):
    """True system, one row of common random numbers per path.
    U_w: (P, T); U_drone, U_road, U_head: (P, T, n). Returns per-path costs and a dict of checks."""
    P = U_w.shape[0]
    n, T = p.n, p.T
    costs = np.zeros(P)
    viol = {"trucks": 0, "drones": 0, "food": 0, "truck_to_stuck": 0}
    n_act = {k: 0 for k in range(4)}
    n_drone_lost = 0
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
            acts = list(policy.act(t, W, list(Z), D, lost))
            sent = sum(1 for a in acts if a in (1, 2))
            drones = sum(1 for a in acts if a == 3)
            loads = sum(p.truck_loads[a - 1] for a in acts if a in (1, 2)) + 1 * drones
            if sent + sum(Z) > p.M:
                viol["trucks"] += 1
            if drones > p.K - lost:
                viol["drones"] += 1
            if loads > D:
                viol["food"] += 1
            if any(a in (1, 2) and Z[i] for i, a in enumerate(acts)):
                viol["truck_to_stuck"] += 1
            if strict and sum(viol.values()) > 0:
                raise RuntimeError(f"infeasible action at path {path}, period {t}: acts {acts}, Z {Z}, D {D}, "
                                   f"lost {lost}")
            for a in acts:
                n_act[a] += 1
            keys, deliv, learned_flags = [], [], []
            used_tot = 0
            Sn_l, Hn_l = [0] * n, [0] * n
            for i in range(n):
                x = (R[i], N[i], S[i], H[i])
                act = acts[i]
                out = enum_village_draw(p, x, W, act, Z[i], U_drone[path, t, i])
                key, d, used, lostf, pres = out
                Sp = min(S[i] + d, CAP)
                c, Sn, Hn = hunger_cost(N[i], Sp, H[i])
                total += c
                Sn_l[i], Hn_l[i] = Sn, Hn
                keys.append(key)
                deliv.append(d)
                learned_flags.append(pres)
                used_tot += used
                lost += lostf
                n_drone_lost += lostf
            D -= used_tot
            if t < T - 1:
                W2 = draw_water(p, W, U_w[path, t])
                learned = [None] * n
                for i in range(n):
                    r2 = R[i]
                    if R[i] == 1:
                        r2 = 0 if U_road[path, t, i] < p.a[W2] else 1
                    else:
                        r2 = 1 if U_road[path, t, i] < p.b[W2] else 0
                    n2 = N[i] + 1 if (N[i] < 2 and U_head[path, t, i] < p.g[W2]) else N[i]
                    if learned_flags[i]:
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
    return costs, viol, n_act, n_drone_lost


def enum_village_draw(p, x, W, act, Zi, u_drone):
    """Simulator version of one village's action. Returns (news key, delivered, used, lost flag, present)."""
    R, N, S, H = x
    if act == 0:
        return ("none",), 0, 0, 0, Zi == 1
    if act in (1, 2):
        q = p.truck_loads[act - 1]
        if R == 1:
            return ("T1", xidx(R, N, S, H)), q, q, 0, True
        return ("T0",), 0, 0, 0, False
    if u_drone < p.l[W]:
        return ("Dl",), 0, 1, 1, Zi == 1
    return ("D", xidx(R, N, S, H)), 1, 1, 0, Zi == 1


# ---------------------------------------------------------------- separate-water planning model
def road_pmf(p: Params, a2, R):
    """[(prob, R')] when the road water of the next period is a2, as in the true model."""
    if R == 1:
        return [(p.a[a2], 0), (1 - p.a[a2], 1)]
    return [(p.b[a2], 1), (1 - p.b[a2], 0)]


def head_pmf(p: Params, b2, N):
    """[(prob, N')] when the headcount water of the next period is b2, as in the true model."""
    if N == 2:
        return [(1.0, 2)]
    return [(p.g[b2], N + 1), (1 - p.g[b2], N)]


@lru_cache(maxsize=None)
def sep_kernel(p: Params, d: int, a2: int, b2: int):
    """Village kernel given the two next-period labels. For a2 = b2 = w it equals kernel(p, d, w)."""
    K = np.zeros((NX, NX))
    for i in range(NX):
        R, N, S, H = int(R_OF[i]), int(N_OF[i]), int(S_OF[i]), int(H_OF[i])
        _, Sn, Hn = hunger_cost(N, min(S + d, CAP), H)
        for pr, r2 in road_pmf(p, a2, R):
            for pn, n2 in head_pmf(p, b2, N):
                K[i, xidx(r2, n2, Sn, Hn)] += pr * pn
    return K
