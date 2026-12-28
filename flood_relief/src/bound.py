"""Maximise the Proposition 2 bound over non-negative prices (Kelley cutting-plane LP).

The bound B(x) is concave in the prices x = (mu, nu, eta) because each village value is a minimum of linear
functions of the prices. Each evaluation gives a valid lower bound on the optimal hunger cost (Proposition 2)
and a supergradient, which yields a cut. The best evaluated B is reported; the LP optimum is an upper bound
on max B over the box, so the gap between the two measures how well the prices were optimised.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linprog

from village import bound_and_subgradient, unpack


def maximise_bound(graph, cap=40.0, iters=150, tol=1e-3, x0=None, verbose=False, zcharge=True, lostfut=True):
    T = graph.p.T
    nl = graph.nlab
    dim = 3 * T * nl
    if x0 is None:
        x0 = np.full(dim, 1.0)
    cuts_A, cuts_b = [], []
    best_B, best_x = -np.inf, None
    x = np.clip(np.asarray(x0, float), 0, cap)
    ub = np.inf
    hit_cap = False
    for it in range(iters):
        B, grad, _, _ = bound_and_subgradient(graph, *unpack(x, T, nl), zcharge=zcharge, lostfut=lostfut)
        if B > best_B:
            best_B, best_x = B, x.copy()
        # cut: z <= B + grad . (y - x)  <=>  z - grad . y <= B - grad . x
        cuts_A.append(np.concatenate([-grad, [1.0]]))
        cuts_b.append(B - grad @ x)
        c = np.zeros(dim + 1)
        c[-1] = -1.0
        bounds = [(0.0, cap)] * dim + [(-1e6, 1e6)]
        res = linprog(c, A_ub=np.array(cuts_A), b_ub=np.array(cuts_b), bounds=bounds, method="highs")
        if res.status != 0:
            break
        ub = res.x[-1]
        x_new = res.x[:dim]
        if verbose and it % 10 == 0:
            print(f"  it {it:3d} best {best_B:.5f} upper {ub:.5f}")
        if ub - best_B <= tol * max(1.0, abs(best_B)):
            break
        x = x_new
    mu, nu, eta = unpack(best_x, T, nl)
    return dict(best_bound=float(best_B), upper=float(ub), mu=mu, nu=nu, eta=eta,
                at_cap=bool(np.any(best_x >= cap - 1e-6)), iters=it + 1)
