"""Day-by-day record of the reference case (10 villages, 3 trucks) for the figures of the manuscript.

Repeats the paths of run_open_points.py (seed SEED + 10, 2,000 paths) for the policies safe and noloss_safe and stores the
state of every village and the action on every day. The loop is that of large.simulate with a record added; the costs of all
paths must equal those stored in results/large_parts/open_points.npz, otherwise nothing is written.

Usage (from src): python run_trace.py --work <scratch folder> [--prices <folder of prices_<case>.npz>]
Writes ../results/large_parts/trace.npz. Arrays per policy, shape (paths, days, villages) unless noted: road (1 open), head
(class 0, 1, 2), cut (1 truck cut off there at the start of the day), act (0 none, 1 truck 6, 2 truck 12, 3 drone), got
(units delivered), hungry (people), dronelost (1 drone lost on the way); water (paths, days); cost (paths)."""
import argparse
import os

import numpy as np

import large as LG
import run_confirm as RC
import run_open_points as RO
from model import CAP, draw_water, eat, enum_village_draw, hunger_cost
from run_large import RESULTS

SPEC = ("B", 10, "data", None)
POLS = ("safe", "noloss_safe")
KEYS = ("road", "head", "cut", "act", "got", "hungry", "dronelost")


def trace(setting, policy, U):
    p, n = setting.common, setting.n
    T = p.T
    vp = [setting.tparams[tp] for tp in setting.vtype]
    Uw, Ud, Ur, Uh = U
    P = Uw.shape[0]
    out = {k: np.zeros((P, T, n), dtype=np.int16) for k in KEYS}
    out["water"] = np.zeros((P, T), dtype=np.int8)
    cost = np.zeros(P)
    for path in range(P):
        policy.start(path)
        R, N, S, H = ([p.init[j]] * n for j in range(4))
        Z, W, D, lost = [0] * n, p.W0, p.cumF(0), 0
        for t in range(T):
            acts = [int(a) for a in policy.act(t, W, list(Z), D, lost)]
            out["water"][path, t] = W
            for k, v in (("road", R), ("head", N), ("cut", Z), ("act", acts)):
                out[k][path, t] = v
            keys, learned, pres, used = [], [None] * n, [False] * n, 0
            for i in range(n):
                key, d, us, lf, pres[i] = enum_village_draw(p, (R[i], N[i], S[i], H[i]), W, acts[i], Z[i], Ud[path, t, i])
                Sp = min(S[i] + d, CAP)
                out["got"][path, t, i], out["dronelost"][path, t, i] = d, lf
                out["hungry"][path, t, i] = eat(N[i], Sp, H[i])[0]
                c, S[i], H[i] = hunger_cost(N[i], Sp, H[i])
                cost[path] += c
                keys.append(key)
                used += us
                lost += lf
            D -= used
            if t == T - 1:
                break
            W2 = draw_water(p, W, Uw[path, t])
            for i in range(n):
                if R[i] == 1:
                    r2 = 0 if Ur[path, t, i] < vp[i].a[W2] else 1
                else:
                    r2 = 1 if Ur[path, t, i] < p.b[W2] else 0
                if N[i] < 2 and Uh[path, t, i] < vp[i].g[W2]:
                    N[i] += 1
                learned[i] = r2 if pres[i] else None
                Z[i] = 1 - r2 if pres[i] else 0
                R[i] = r2
            D += p.F
            policy.observe(t, W2, keys, learned, None)
            W = W2
    return out, cost


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--work", required=True)
    ap.add_argument("--prices", default=None)
    a = ap.parse_args()
    os.makedirs(a.work, exist_ok=True)
    name = RC.spec_name(SPEC)
    RO.price_job((SPEC, a.work, a.prices))
    RO.noloss_job((SPEC, a.work))
    c = RO.case_objects(SPEC, a.work, a.prices)
    setting = c["S"]
    old = np.load(os.path.join(RESULTS, "large_parts", "open_points.npz"))
    U = RC.uniform_of(RO.SEED_BASE, RO.P_BC, setting.common.T, setting.n)
    save = {"vtype": np.array(setting.vtype)}
    for pol in POLS:
        out, cost = trace(setting, RO.policy_of(c, pol), U)
        assert np.allclose(cost, old[f"{name}__{pol}"], atol=1e-9, rtol=0), pol
        print(f"{name} {pol}: mean cost {cost.mean():.4f}, equal to the stored costs on all {len(cost)} paths")
        save[f"{pol}__cost"] = cost
        for k, v in out.items():
            save[f"{pol}__{k}"] = v
    np.savez_compressed(os.path.join(RESULTS, "large_parts", "trace.npz"), **save)


if __name__ == "__main__":
    main()
