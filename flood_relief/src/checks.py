"""Checks. Each check returns numbers and a pass/fail flag; failures are kept in the output."""
from __future__ import annotations

import numpy as np

from bound import maximise_bound
from exact import exact_optimum, exact_policy_cost
from model import (MASK_R, NR, NX, Params, head_pmf, kernel, rn_trans, road_pmf, sep_kernel, simulate)
from policy import NodePolicy, PricePolicy, MyopicPolicy, NoDeliveryPolicy, myopic_action_fn, price_action_fn
from village import VillageGraph, bound_and_subgradient, pack, solve, unpack


def paths_uniforms(rng, P, p: Params):
    return (rng.uniform(size=(P, p.T)), rng.uniform(size=(P, p.T, p.n)),
            rng.uniform(size=(P, p.T, p.n)), rng.uniform(size=(P, p.T, p.n)))


def check_single_village(P=20000, seed=7):
    p = Params(n=1, M=50, K=50, F0=1000, F=1000)
    g = VillageGraph(p)
    z = np.zeros((p.T, 2))
    V = solve(g, z, z, z)["root"]
    rng = np.random.default_rng(seed)
    U = paths_uniforms(rng, P, p)
    costs, viol, _, _ = simulate(p, PricePolicy(g, z, z, z), *U)
    m, se = costs.mean(), costs.std(ddof=1) / np.sqrt(P)
    zs = (m - V) / se
    return dict(name="single village, ample resources, zero prices", dp_value=V, sim_mean=m, se=se,
                z=zs, paths=P, passed=bool(abs(zs) <= 3.0) and sum(viol.values()) == 0)


TINY = {
    "T1 T3 scarce(base-g,a=.2/.6)": dict(T=3, n=2, M=1, K=1, F0=2, F=2, g=(0.2, 0.6), a=(0.2, 0.6)),
    "T2 T4 scarce(g,a=.2/.6)": dict(T=4, n=2, M=1, K=1, F0=2, F=2, g=(0.2, 0.6), a=(0.2, 0.6)),
    "T3 T4 F3 base": dict(T=4, n=2, M=1, K=1, F0=3, F=3),
    "T4 T3 init N=1 a.3/.8 g.3/.6": dict(T=3, n=2, M=1, K=1, F0=2, F=2, a=(0.3, 0.8), g=(0.3, 0.6),
                                        init=(1, 1, 1, 0)),
    "T5 T4 a.3/.8 g.3/.6": dict(T=4, n=2, M=1, K=1, F0=2, F=2, a=(0.3, 0.8), g=(0.3, 0.6)),
    "T6 T4 F1 base": dict(T=4, n=2, M=1, K=1, F0=1, F=2),
}

POLICY_KEYS = ["price", "myopic", "static_roads", "static_myopic", "separate", "no_loss_price", "no_delivery"]


def _pricepol_exact(p, g, prices, zcharge=True, lostfut=True):
    sol = solve(g, *prices, zcharge=zcharge, lostfut=lostfut)
    return price_action_fn(g, sol)


def tiny_instance(p_kw, label):
    """Optimum, bound, and the exact cost of every policy on one tiny instance."""
    p = Params(**p_kw)
    opt, states = exact_optimum(p)
    out = dict(name=label, optimum=opt, dp_states=states)
    g = VillageGraph(p, "true")
    r = maximise_bound(g, iters=400)
    out["bound"], out["bound_upper"] = r["best_bound"], r["upper"]
    fn = _pricepol_exact(p, g, (r["mu"], r["nu"], r["eta"]))
    out["price"] = exact_policy_cost(p, g, fn)
    out["myopic"] = exact_policy_cost(p, g, lambda t, n, Z, D, lost: MyopicPolicy_actions(g, t, n, Z, D, lost))
    gs = VillageGraph(p, "static")
    rs = maximise_bound(gs, iters=400)
    out["static_roads"] = exact_policy_cost(p, gs, _pricepol_exact(p, gs, (rs["mu"], rs["nu"], rs["eta"])))
    out["static_myopic"] = exact_policy_cost(p, gs, myopic_action_fn(gs))
    rv = maximise_bound(g, iters=400, zcharge=False, lostfut=False)
    out["no_loss_price"] = exact_policy_cost(
        p, g, _pricepol_exact(p, g, (rv["mu"], rv["nu"], rv["eta"]), zcharge=False, lostfut=False))
    gse = VillageGraph(p, "sep")
    rse = maximise_bound(gse, iters=400)
    out["separate"] = exact_policy_cost(p, gse, _pricepol_exact(p, gse, (rse["mu"], rse["nu"], rse["eta"])))
    out["no_delivery"] = exact_policy_cost(p, g, lambda t, n, Z, D, lost: [0] * len(n))
    out["bound_le_opt"] = bool(out["bound"] <= opt + 1e-9)
    out["policies_ge_opt"] = bool(all(out[k] >= opt - 1e-9 for k in POLICY_KEYS))
    out["passed"] = out["bound_le_opt"] and out["policies_ge_opt"]
    out["_prices"] = (r["mu"], r["nu"], r["eta"], p, g)
    return out


def MyopicPolicy_actions(g, t, nodes, Z, D, lost):
    from policy import myopic_action_fn
    if not hasattr(g, "_myo"):
        g._myo = myopic_action_fn(g)
    return g._myo(t, nodes, Z, D, lost)


def check_perturbations(res, n_draws=200, seed=21):
    """Random perturbations of the optimised prices (relative size 5 to 50 percent, random signs, clipped at 0)."""
    mu, nu, eta, p, g = res["_prices"]
    x0 = pack(mu, nu, eta)
    rng = np.random.default_rng(seed)
    vals = []
    for k in range(n_draws):
        s = rng.uniform(0.05, 0.5)
        eps = rng.uniform(-1, 1, size=x0.size)
        x = np.maximum(x0 * (1 + s * eps), 0.0)
        B, _, _, _ = bound_and_subgradient(g, *unpack(x, p.T, g.nlab))
        vals.append(B)
    vals = np.array(vals)
    return dict(draws=n_draws, bound_at_opt=res["bound"], min=vals.min(), median=np.median(vals), max=vals.max(),
                all_positive=bool((vals > 0).all()), max_minus_opt=float(vals.max() - res["optimum"]),
                passed=bool(vals.max() <= res["optimum"] + 1e-9))


def check_marginal_laws(p: Params):
    """Full-path laws of the road and headcount processes.
    True model: joint path law of (W, R, N). Separate-water planner: road chain (label a, its own water law
    Pw) and headcount chain (label b, the same law), independent of each other, R and N stepping with their
    labels. The R-path and N-path marginals must agree with the true model; the joint (R, N) law is reported
    and is allowed to differ (that is the approximation)."""
    T = p.T
    Pw = p.Pw()

    def marg(paths):
        R, N, J = {}, {}, {}
        for pr, Rs, Ns in paths:
            R[Rs] = R.get(Rs, 0.0) + pr
            N[Ns] = N.get(Ns, 0.0) + pr
            J[(Rs, Ns)] = J.get((Rs, Ns), 0.0) + pr
        return R, N, J

    # true joint path law
    paths = [(1.0, p.W0, (1,), (0,))]
    for _ in range(T - 1):
        new = []
        for pr, W, Rs, Ns in paths:
            for w2 in (0, 1):
                for q, (R2, N2) in rn_trans(p, Rs[-1], Ns[-1], w2):
                    new.append((pr * Pw[W, w2] * q, w2, Rs + (R2,), Ns + (N2,)))
        paths = new
    Rt, Nt, Jt = marg([(pr, Rs, Ns) for pr, _, Rs, Ns in paths])

    # separate-water planner: road chain path and headcount chain path, independent
    def chain_paths(step):
        paths = [(1.0, p.W0, (1,) if step == "R" else (0,))]
        out = []
        cur = [(1.0, p.W0, (1,) if step == "R" else (0,))]
        for _ in range(T - 1):
            new = []
            for pr, lab, seq in cur:
                for l2 in (0, 1):
                    if step == "R":
                        for pr_s, s2 in road_pmf(p, l2, seq[-1]):
                            new.append((pr * Pw[lab, l2] * pr_s, l2, seq + (s2,)))
                    else:
                        for pr_s, s2 in head_pmf(p, l2, seq[-1]):
                            new.append((pr * Pw[lab, l2] * pr_s, l2, seq + (s2,)))
            cur = new
        return [(pr, seq) for pr, _, seq in cur]

    Rs_law = {}
    for pr, seq in chain_paths("R"):
        Rs_law[seq] = Rs_law.get(seq, 0.0) + pr
    Ns_law = {}
    for pr, seq in chain_paths("N"):
        Ns_law[seq] = Ns_law.get(seq, 0.0) + pr
    Js_law = {}
    for r, pr1 in Rs_law.items():
        for n, pr2 in Ns_law.items():
            Js_law[(r, n)] = Js_law.get((r, n), 0.0) + pr1 * pr2

    def maxdiff(a, b):
        return max(abs(a.get(k, 0.0) - b.get(k, 0.0)) for k in set(a) | set(b))

    dR = maxdiff(Rt, Rs_law)
    dN = maxdiff(Nt, Ns_law)
    dJ = maxdiff(Jt, Js_law)
    return dict(T=T, road_path_max_abs_diff=dR, headcount_path_max_abs_diff=dN,
                joint_path_max_abs_diff=dJ, passed=bool(dR < 1e-12 and dN < 1e-12))


def check_sep_kernel(p):
    """On the code the planner uses: sep_kernel with equal labels is the true kernel; its road marginal depends on the
    road label only and its (N, S, H) marginal on the headcount label only."""
    err = 0.0
    for d in (0, 1) + tuple(p.truck_loads):
        true = {w: kernel(p, d, w) for w in (0, 1)}
        for a2 in (0, 1):
            for b2 in (0, 1):
                K = sep_kernel(p, d, a2, b2)
                err = max(err, np.abs(K @ MASK_R[1].astype(float) - true[a2] @ MASK_R[1].astype(float)).max())
                shape = (NX, NR, NX // NR)
                err = max(err, np.abs(K.reshape(shape).sum(1) - true[b2].reshape(shape).sum(1)).max())
                if a2 == b2:
                    err = max(err, np.abs(K - true[a2]).max())
    return dict(max_error=float(err), passed=bool(err < 1e-12))


def check_detect(P=300, seed=1):
    p = Params()
    rng = np.random.default_rng(seed)
    U = paths_uniforms(rng, P, p)
    _, viol, _, _ = simulate(p, RandomPolicy(3), *U, strict=False)
    return dict(name="constraint counter fires on infeasible random policy", violations=viol,
                passed=bool(sum(viol.values()) > 0))


class RandomPolicy:
    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)

    def start(self, path):
        pass

    def act(self, t, W, Z, D, lost):
        return list(self.rng.integers(0, 4, size=len(Z)))

    def observe(self, t, W2, keys, learned, delivered):
        pass
