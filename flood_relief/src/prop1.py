"""Exact numerical checks of Proposition 1 (MODEL.md section 4, as revised).

Setting: in period t the water W_t, the village state (R_t = 1, since the truck unloads), and the headcount N_t are
given. Future periods s = t+1, ..., t+H are simulated exactly with the true joint law of (W, R, N).
  L  = number of consecutive cut periods starting at t+1 (L = 0 if R_{t+1} = 1), truncated at H;
  N_s = need in period t+1+s, need = (0, 2, 6) units for classes (0, 1, 2);
  D  = sum_{s < L} N_s.
D' uses N and L independent with the same marginal laws. C(q) = k q + E(D - q)^+ (p = 1, k = k/p in (0, 1)).
(b) capped form: a horizon of one future period, so L = 1{R_{t+1} = 0} in {0, 1} (the proof's D = N_0 1{L = 1}).
"""
from __future__ import annotations

import numpy as np

from model import NEED, Params, rn_trans


def random_monotone_params(rng):
    while True:
        u = rng.uniform()
        v = rng.uniform(u, 1.0)
        a0, a1 = sorted(rng.uniform(0, 1, size=2))
        b0 = rng.uniform()
        b1 = rng.uniform(0, b0)
        g0 = rng.uniform()
        g1 = rng.uniform(g0, 1.0)
        if a0 <= 1 - b0 and a1 <= 1 - b1:
            return dict(u=u, v=v, a=(a0, a1), b=(b0, b1), g=(g0, g1))


def path_law(pp, W_t, N_t, H):
    """Exact joint law of (future need path, L) given W_t, R_t = 1, N_t. Future need path has length H."""
    p = Params(T=H + 1, n=1, **pp)
    states = [(1.0, W_t, 1, N_t, (), ())]     # (prob, W, R, N, Rseq, Nseq)
    for _ in range(H):
        new = []
        for pr, W, R, N, Rs, Ns in states:
            for W2 in (0, 1):
                pw = p.Pw()[W, W2]
                for q, (R2, N2) in rn_trans(p, R, N, W2):
                    new.append((pr * pw * q, W2, R2, N2, Rs + (R2,), Ns + (N2,)))
        states = new
    joint = {}
    for pr, _, _, _, Rs, Ns in states:
        L = 0
        while L < H and Rs[L] == 0:
            L += 1
        joint[(Ns, L)] = joint.get((Ns, L), 0.0) + pr
    return joint


def cum_need(Ns, L):
    return sum(NEED[Ns[s]] for s in range(L))


def shortfall(pmf, q):
    return sum(pr * max(d - q, 0.0) for d, pr in pmf.items())


def pmf_coupled(joint):
    pmf = {}
    for (Ns, L), pr in joint.items():
        d = cum_need(Ns, L)
        pmf[d] = pmf.get(d, 0.0) + pr
    return pmf


def pmf_independent(joint):
    PN, PL = {}, {}
    for (Ns, L), pr in joint.items():
        PN[Ns] = PN.get(Ns, 0.0) + pr
        PL[L] = PL.get(L, 0.0) + pr
    pmf = {}
    for Ns, pn in PN.items():
        for L, pl in PL.items():
            d = cum_need(Ns, L)
            pmf[d] = pmf.get(d, 0.0) + pn * pl
    return pmf


def smallest_optimal_load(pmf, k, qgrid):
    """Smallest q on the grid minimising k q + E(D - q)^+ (p = 1)."""
    best, bq = np.inf, None
    for q in qgrid:
        c = k * q + shortfall(pmf, q)
        if c < best - 1e-12:
            best, bq = c, q
    return bq


KGRID = np.linspace(0.01, 0.99, 99)
QGRID = np.arange(0, 31, 1.0)


def check_a(n_sets=300, H=5, seed=11):
    rng = np.random.default_rng(seed)
    viol_sets = 0
    checks = 0
    min_margin = np.inf
    cases = differ = 0
    for _ in range(n_sets):
        pp = random_monotone_params(rng)
        W_t = int(rng.integers(0, 2))
        N_t = int(rng.integers(0, 3))
        joint = path_law(pp, W_t, N_t, H)
        pc, pi = pmf_coupled(joint), pmf_independent(joint)
        bad = False
        for q in QGRID:
            d = shortfall(pc, q) - shortfall(pi, q)
            checks += 1
            min_margin = min(min_margin, d)
            if d < -1e-12:
                bad = True
        viol_sets += bad
        for k in KGRID:
            cases += 1
            differ += smallest_optimal_load(pc, k, QGRID) != smallest_optimal_load(pi, k, QGRID)
    return dict(sets=n_sets, H=H, q_values=len(QGRID), checks=checks, violating_sets=viol_sets,
                min_margin=float(min_margin), load_cases=cases, load_differs=differ)


def check_b_capped(n_sets=300, seed=5):
    """(b) with a horizon of one future period: L = 1{R_{t+1} = 0}, D = need_{t+1} * L."""
    rng = np.random.default_rng(seed)
    cases = under = differ = 0
    for _ in range(n_sets):
        pp = random_monotone_params(rng)
        W_t = int(rng.integers(0, 2))
        N_t = int(rng.integers(0, 3))
        joint = path_law(pp, W_t, N_t, 1)
        pc, pi = pmf_coupled(joint), pmf_independent(joint)
        for k in KGRID:
            cases += 1
            qc = smallest_optimal_load(pc, k, QGRID)
            qi = smallest_optimal_load(pi, k, QGRID)
            under += qc < qi
            differ += qc != qi
    return dict(sets=n_sets, cases=cases, understated=under, load_differs=differ)


def check_b_general(n_sets=300, H=4, seed=9):
    """General L (information only, no claim): state given, horizon H."""
    rng = np.random.default_rng(seed)
    cases = under = differ = 0
    for _ in range(n_sets):
        pp = random_monotone_params(rng)
        W_t = int(rng.integers(0, 2))
        N_t = int(rng.integers(0, 3))
        joint = path_law(pp, W_t, N_t, H)
        pc, pi = pmf_coupled(joint), pmf_independent(joint)
        for k in KGRID:
            cases += 1
            qc = smallest_optimal_load(pc, k, QGRID)
            qi = smallest_optimal_load(pi, k, QGRID)
            under += qc < qi
            differ += qc != qi
    return dict(sets=n_sets, H=H, cases=cases, understated=under, load_differs=differ)


def example_check():
    """Section 4 example: cut next period with probability 0.2, and exactly then a rise to 180 people (2 units a period).
    Coupled: D = 2 with probability 0.2. Independent: P(cut) * P(surge) = 0.2 * 0.2 = 0.04. k/p = 0.1."""
    r = 0.1
    pmf_c = {0: 0.8, 2: 0.2}
    pmf_i = {0: 0.96, 2: 0.04}
    qc = smallest_optimal_load(pmf_c, r, QGRID)
    qi = smallest_optimal_load(pmf_i, r, QGRID)
    return dict(P_coupled=0.2, P_indep=0.04, k_over_p=r, q_star_coupled=qc, q_star_indep=qi)


if __name__ == "__main__":
    print(check_a())
    print(example_check())
    print(check_b_capped())
    print(check_b_general())
