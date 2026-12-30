"""Tables and figures of the manuscript, computed from ../results (confirm and open_points).

Writes tables/*.tex and figures/*.pdf next to this file. Bootstrap: 2,000 draws of path indices, the same draw for all
cases of a group. Usage: python make_tables.py"""
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
Z1 = np.load(os.path.join(RES, "large_parts", "confirm.npz"), allow_pickle=False)
Z2 = np.load(os.path.join(RES, "large_parts", "open_points.npz"), allow_pickle=False)
with open(os.path.join(RES, "open_points.csv")) as f:
    ROWS = list(csv.DictReader(f))
BOUND = {r["case"]: float(r["bound"]) for r in ROWS}
VAR = [("data", "Reference"), ("data_slow", "Slow"), ("data_fast", "Fast"), ("data_calm", "Calm")]
MIX = sorted({(r["case"], int(r["M"])) for r in ROWS if r["part"] == "A"})
B = 2000


def case(n, var, M=None):
    return f"n{n}_{var}" + ("" if M in (None, 3) or n == 20 else f"_M{M}")


def saving(Z, cases, a, b, seed=1):
    """Average over cases of 1 - mean(a)/mean(b), bootstrap standard error, single values."""
    A = np.array([Z[f"{c}__{a}"] for c in cases], float)
    C = np.array([Z[f"{c}__{b}"] for c in cases], float)
    single = 1 - A.mean(1) / C.mean(1)
    rng = np.random.default_rng(seed)
    P = A.shape[1]
    draws = np.empty(B)
    for k in range(B):
        w = np.bincount(rng.integers(0, P, P), minlength=P)
        draws[k] = np.mean(1 - (A @ w) / (C @ w))
    return 100 * single.mean(), 100 * draws.std(ddof=1), 100 * single


def put(name, text):
    os.makedirs(os.path.join(HERE, "tables"), exist_ok=True)
    with open(os.path.join(HERE, "tables", name), "w") as f:
        f.write(text)


def num(x):
    t = f"{x:.1f}"
    return "0.0" if t == "-0.0" else t.replace("-", "$-$")


def cell(x):
    return f"{num(x[0])} ({x[1]:.1f})"


def table_costs():
    out = []
    for n in (10, 20):
        for v, lab in VAR + [("base", "Assumed")]:
            c = case(n, v)
            m = [Z1[f"{c}__{p}"].mean() for p in ("rule_d", "plain", "mixed", "safe")]
            look = f"{Z1[c + '__look'].mean():.1f}" if n == 10 else "--"
            out.append(f"{n} & {lab} & " + " & ".join(f"{x:.1f}" for x in m) + f" & {look} & {BOUND[c]:.1f} \\\\")
        if n == 10:
            out.append("\\addlinespace")
    put("costs.tex", "\n".join(out) + "\n")


def table_loss():
    out = []
    for n, M in ((10, 2), (10, 3), (10, 5), (10, 7), (20, 7)):
        cs = [case(n, v, M) for v, _ in VAR]
        s = saving(Z2, cs, "safe", "noloss_safe")
        out.append(f"{n} & {M} & " + " & ".join(num(x) for x in s[2]) + f" & {cell(s)} \\\\")
    put("loss.tex", "\n".join(out) + "\n")


def table_ties():
    ties = [c for c, _ in MIX if any(r["case"] == c and r["tie"] == "1" for r in ROWS)]
    groups = [("All mixes", [c for c, _ in MIX])]
    groups += [(f"\\quad {M} trucks", [c for c, m in MIX if m == M]) for M in (2, 3, 4, 5)]
    groups += [("With a tie on day 1", ties), ("Without a tie on day 1", [c for c, _ in MIX if c not in ties])]
    out = []
    for lab, cs in groups:
        r = [saving(Z1, cs, "safe", "plain"), saving(Z1, cs, "safe", "risky"), saving(Z2, cs, "safe", "mixed"),
             saving(Z2, cs, "safe", "proportional")]
        out.append(f"{lab} & {len(cs)} & {sum(c in ties for c in cs)} & " + " & ".join(cell(x) for x in r) + " \\\\")
        if lab.endswith("5 trucks"):
            out.append("\\addlinespace")
    put("ties.tex", "\n".join(out) + "\n")


def table_prices():
    """Truck price while water rises, by day (packed prices: truck block first, two water values per day)."""
    out = []
    for M in (2, 3, 5, 7):
        x = Z1[case(10, "data", M) + "__price_x"]
        assert x.shape == (36,)
        out.append(f"{M} & " + " & ".join(f"{abs(x[2 * t + 1]):.2f}" for t in range(6)) + " \\\\")
    put("prices.tex", "\n".join(out) + "\n")


def figure():
    plt.rcParams.update({"font.size": 9, "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42})
    fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.7), constrained_layout=True)
    Ms, mk = (2, 3, 5, 7), "osv^"
    vals = [saving(Z2, [case(10, v, M) for v, _ in VAR], "safe", "noloss_safe") for M in Ms]
    ax[0].axhline(0, color="0.6", lw=.8)
    for j, (_, lab) in enumerate(VAR):
        ax[0].plot(np.arange(4) + (j - 1.5) * .09, [v[2][j] for v in vals], mk[j], ms=4.5, mfc="white", mec="0.35",
                   ls="none", label=lab)
    ax[0].plot(range(4), [v[0] for v in vals], "-", color="#1f5a99", lw=1.6, label="Average")
    ax[0].set_xticks(range(4), Ms)
    ax[0].set(xlabel="Trucks (10 villages)", ylabel="Cost saved (%)", title="(a) Pricing vehicle loss")
    ax[0].legend(frameon=False, fontsize=7.5)
    ax[1].axhline(0, color="0.6", lw=.8)
    for k, (b, lab, col, m) in enumerate((("mixed", "against Markov mixing", "#1f5a99", "o"),
                                          ("proportional", "against proportional", "#c2571a", "s"))):
        r = [saving(Z2, [c for c, x in MIX if x == M], "safe", b) for M in (2, 3, 4, 5)]
        ax[1].errorbar(np.arange(4) + (k - .5) * .1, [x[0] for x in r], yerr=[2 * x[1] for x in r], fmt=m + "-",
                       color=col, ms=4.5, lw=1.2, capsize=2.5, label=lab)
    ax[1].set_xticks(range(4), (2, 3, 4, 5))
    ax[1].set(xlabel="Trucks (10 villages, 24 cases each)", ylabel="Cost saved (%)", title="(b) Safe tie-break")
    ax[1].legend(frameon=False, fontsize=7.5)
    fig.savefig(os.path.join(HERE, "figures", "savings.pdf"), metadata={"Creator": None, "Producer": None,
                                                                    "CreationDate": None})


if __name__ == "__main__":
    os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
    table_costs()
    table_loss()
    table_ties()
    table_prices()
    figure()
    cs3 = [case(10, v) for v, _ in VAR]
    for lab, Z, cs, a, b in [("safe/rule D n10", Z1, cs3, "safe", "rule_d"),
                             ("safe/rule D n20", Z1, [case(20, v) for v, _ in VAR], "safe", "rule_d"),
                             ("plain/rule D n10", Z1, cs3, "plain", "rule_d"),
                             ("safe/plain n10", Z1, cs3, "safe", "plain"),
                             ("safe/rule D base10", Z1, ["n10_base"], "safe", "rule_d"),
                             ("safe/rule D base20", Z1, ["n20_base"], "safe", "rule_d"),
                             ("noloss base10", Z2, ["n10_base"], "safe", "noloss_safe"),
                             ("noloss base20", Z2, ["n20_base"], "safe", "noloss_safe")] + \
            [(f"look/safe M{M}", Z1, [case(10, v, M) for v, _ in VAR], "look", "safe") for M in (2, 3, 5, 7)]:
        s = saving(Z, cs, a, b)
        print(f"{lab:20s} {s[0]:6.2f} ({s[1]:.2f})", np.round(s[2], 1))
    six = [c for c in BOUND if c not in {x for x, _ in MIX}]
    pol = ("safe", "mixed", "plain", "rule_d", "look")
    g = sorted((1 - BOUND[c] / min(Z1[f"{c}__{p}"].mean() for p in pol if f"{c}__{p}" in Z1.files), c) for c in six)
    pc = [float(Z1[k]) for k in Z1.files if "__priced_cost_period0" in k]
    print("priced cost on the first day:", min(pc), max(pc))
    after = {v: max(Z1[case(10, v, 5) + "__price_x"][2:12]) for v, _ in VAR}
    print("largest truck price after the first day, five trucks:", after)
    d = [abs(Z2[f"{case(10, v, 5)}__safe"].mean() / Z2[f"{case(10, v, 5)}__plain"].mean() - 1) for v, _ in VAR]
    print("safe against plain, five trucks, largest relative difference:", max(d))
    print("share of cost above the bound:", g[0], g[-1])
