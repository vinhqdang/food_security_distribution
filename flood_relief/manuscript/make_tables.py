"""Tables and figures of the manuscript, computed from ../results (confirm and open_points).

Writes tables/*.tex and figures/*.pdf next to this file. Bootstrap: 2,000 draws of path indices, the same draw for all
cases of a group. The revision tables read large_parts/revision.npz and revision.csv (written by run_revision.py --pack
and --report) from the folder in the environment variable REVISION_RESULTS (default ../results). The simple rule is the one tuned
on the wider grids (large_parts/round3.npz and round3.csv, written by run_round3.py --pack and --report). Usage: python make_tables.py"""
import csv
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
REV = os.environ.get("REVISION_RESULTS") or RES
Z1 = np.load(os.path.join(RES, "large_parts", "confirm.npz"), allow_pickle=False)
Y3 = np.load(os.path.join(RES, "large_parts", "round3.npz"), allow_pickle=False)
with open(os.path.join(RES, "round3.csv")) as f:
    ROWS3 = list(csv.DictReader(f))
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
            m = [Y3[f"G2c__{c}__rule_w"].mean()] + [Z1[f"{c}__{p}"].mean() for p in ("plain", "mixed", "safe")]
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
    groups += [("With a tie on the first day", ties), ("Without a tie on the first day", [c for c, _ in MIX if c not in ties])]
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


# ---------------------------------------------------------------- revision tables
REF = dict(n=10, variant="data", M=3, K=7, l=0.25, g_mult=1, food_mult=1, a1_mult=1, b_mult=1, v=0.68, c0=0)
DELTAS = (("1e-08", "$10^{-8}$"), ("1e-06", "$10^{-6}$"), ("1e-05", "$10^{-5}$"), ("0.001", "$10^{-3}$"))
JOINT = (("Exposed", 0.05, 0.44), ("Refuge", 0.05, 0.21), ("Safe", 0.02, 0.08),
         ("Steady", 0.31, 0.33))  # (falling, rising) closure rates
V_RISE, TRUCKS, PHI = 0.68, 3, (1, 2, 4)


def load_revision():
    """Packed per-path costs and first-day trips, the report table (one row per case and policy), and the case metadata
    (first row of each case). Missing jobs are absent from all three."""
    Z = np.load(os.path.join(REV, "large_parts", "revision.npz"), allow_pickle=False)
    with open(os.path.join(REV, "revision.csv")) as f:
        rows = list(csv.DictReader(f))
    meta = {}
    for r in rows:
        meta.setdefault(r["case"], r)
    return Z, rows, meta


def same(value, want):
    return value == want if isinstance(want, str) else abs(float(value) - want) < 1e-9


def cases(meta, run, **conds):
    """Cases of a run whose metadata equal conds, in report order."""
    return [c for c, r in meta.items() if r["run"] == run and all(same(r[k], v) for k, v in conds.items())]


def has(Z, cs, *pols):
    """Cases with every policy stored."""
    return [c for c in cs if all(f"{c}__{p}" in Z.files for p in pols)]


def single_range(s):
    return f"{num(s.min())} to {num(s.max())}"


def table_apart(Z, meta):
    out = []
    pairs = (("p10", "p00"), ("p01", "p00"), ("p11", "p00"), ("p11", "p10"))
    for n, M in ((10, 2), (10, 3), (10, 5), (10, 7), (20, 7)):
        cs = has(Z, cases(meta, "R1", n=n, M=M), "p00", "p01", "p10", "p11")
        out.append(f"{n} & {M} & " + " & ".join(cell(saving(Z, cs, a, b)) for a, b in pairs) + " \\\\")
    put("apart.tex", "\n".join(out) + "\n")


def further_row(Z, label, cs):
    cs = has(Z, cs, "p00", "p11", "r11")
    a, b = saving(Z, cs, "p11", "p00"), saving(Z, cs, "p11", "r11")
    return f"{label} & {len(cs)} & {cell(a)} & {single_range(a[2])} & {cell(b)} & {single_range(b[2])} \\\\"


def table_further(Z, meta):
    out = [further_row(Z, "Different starts, 2 trucks", cases(meta, "R3", M=2)),
           further_row(Z, "Different starts, 3 trucks", cases(meta, "R3", M=3)), "\\addlinespace"]
    out += [further_row(Z, f"All varied, {M} trucks", cases(meta, "R4b", M=M)) for M in (2, 3, 4, 5)]
    out.append("\\addlinespace")
    # one parameter at a time: the cases of R4a that differ from the reference only in that parameter
    one = [("l", "Storm loss of drones 0 to 0.25"), ("g_mult", "Arrivals $\\times$0.5 to $\\times$1.5"),
           ("food_mult", "Food $\\times$0.5 to $\\times$1.5"), ("K", "Drones 3 to 9"),
           ("v", "Water persistence $v$ 0.5 to 0.85")]
    for key, label in one:
        cs = [c for c, r in meta.items() if r["run"] == "R4a"
              and all(same(r[k], v) for k, v in REF.items() if k != key)]
        out.append(further_row(Z, label, cs))
    out.append("\\addlinespace")
    out.append(further_row(Z, "Ten people eat", cases(meta, "R5")))
    put("further.tex", "\n".join(out) + "\n")


def table_delta(Z, meta):
    cs = has(Z, cases(meta, "R2"), *[f"lex_{d}_{s}" for d, _ in DELTAS for s in ("safe", "risky")])
    out = []
    for d, lab in DELTAS:
        a, b = f"lex_{d}_safe", f"lex_{d}_risky"
        cs_d = has(Z, cs, a, b)
        diff = [c for c in cs_d if np.any(Z[f"{c}__day1__{a}"] != Z[f"{c}__day1__{b}"])]
        whole = saving(Z, cs_d, a, b)
        part = saving(Z, diff, a, b) if diff else None
        out.append(f"{lab} & {len(diff)} & {cell(whole)} & " + (cell(part) if part else "--") + " & "
                   + (single_range(part[2]) if part else "--") + " \\\\")
    print("exact tie-break by tolerance:", *out, sep="\n")


def load_round2():
    """Second round: packed per-path costs and the report table."""
    Y = np.load(os.path.join(RES, "large_parts", "round2.npz"), allow_pickle=False)
    with open(os.path.join(RES, "round2.csv")) as f:
        return Y, list(csv.DictReader(f))


def table_rule(Z, meta, Y):
    """Safe prices and prices without loss charges against the simple rule and proportional assignment, villages that differ."""
    few, many = (2, 3), (4, 5)
    groups = (("Different starts, 2 trucks", cases(meta, "R3", M=2)), ("Different starts, 3 trucks", cases(meta, "R3", M=3)),
              ("Different starts, all", cases(meta, "R3")), None,
              ("All varied, 2 or 3 trucks", [c for c in cases(meta, "R4b") if float(meta[c]["M"]) in few]),
              ("All varied, 4 or 5 trucks", [c for c in cases(meta, "R4b") if float(meta[c]["M"]) in many]),
              ("All varied, all", cases(meta, "R4b")))
    out = []
    for g in groups:
        if g is None:
            out.append("\\addlinespace")
            continue
        lab, cs = g
        D = {f"{c}__{p}": Z[f"{c}__{p}"] for c in cs for p in ("p00", "p11")}
        D.update({f"{c}__prop": Y[f"S1__{c}__prop"] for c in cs})
        D.update({f"{c}__rule_w": Y3[f"G1__{c}__rule_w"] for c in cs})
        a, b, q = saving(D, cs, "p11", "rule_w"), saving(D, cs, "p00", "rule_w"), saving(D, cs, "p11", "prop")
        out.append(f"{lab} & {len(cs)} & {cell(a)} & {single_range(a[2])} & {int((a[2] > 0).sum())} & {cell(b)} & "
                   f"{int((b[2] > 0).sum())} & {cell(q)} & {single_range(q[2])} \\\\")
        print(f"simple rule: {lab}: safe {a[0]:.2f} ({a[1]:.2f}), no charge {b[0]:.2f} ({b[1]:.2f}), prop {q[0]:.2f} ({q[1]:.2f})")
    put("rule.tex", "\n".join(out) + "\n")


WEIGHTS = ("1.25", "1.5", "2", "3")


def table_bear(Z, rows, Y, rows2):
    """Hunger cost by type of village without a charge for loss, with it, and with a weight on the hunger of exposed villages
    in prices and choices. The costs themselves are unweighted. Rows without a charge or with weight 1 are the stored
    policies p00, p10 and p11."""
    few = lambda r: float(r["M"]) in (2, 3)
    groups = (("Alike", 8, lambda r: r["run"] == "R1" and float(r["n"]) == 10 and few(r), True, True),
              ("Different starts", 40, lambda r: r["run"] == "R3", False, True),
              ("All varied", 60, lambda r: r["run"] == "R4b", False, False))
    out = []
    for g, (name, size, keep, single, weighted) in enumerate(groups):
        if g:
            out.append("\\addlinespace")
        first = [r for r in rows if keep(r)]
        cs = sorted({r["case"] for r in first})
        assert len(cs) == size, (name, len(cs))
        cost = {(r["case"], r["policy"]): r for r in first}
        lines = [("none", "--", "p00")] + ([("trucks", "1", "p10")] if single else []) + [("both", "1", "p11")]
        none = {c: float(cost[c, "p00"]["vcost_exposed"]) for c in cs}
        for k, (charge, weight, pol) in enumerate(lines + ([("both", w, "w" + w) for w in WEIGHTS] if weighted else [])):
            if pol[0] == "p":
                v = np.array([[float(cost[c, pol][x]) for x in ("vcost_safe", "vcost_exposed", "vcost_refuge", "mean")] for c in cs])
                D = {f"{c}__{p}": Z[f"{c}__{p}"] for c in cs for p in (pol, "p00")}
            else:
                new = {r["case"][4:]: r for r in rows2 if r["part"] == "S2" and r["policy"] == pol}
                v = np.array([[float(new[c][x]) for x in ("vk_safe", "vk_exposed", "vk_refuge", "mean")] for c in cs])
                D = {f"{c}__p00": Z[f"{c}__p00"] for c in cs}
                D.update({f"{c}__{pol}": Y[f"S2__{c}__{pol}"] for c in cs})
            sv = "--" if pol == "p00" else cell(saving(D, cs, pol, "p00"))
            worse = "--" if pol == "p00" else str(sum(v[i, 1] > none[c] + 1e-9 for i, c in enumerate(cs)))
            out.append(f"{name + f' ({size})' if k == 0 else ''} & {charge} & {weight} & " + " & ".join(num(x) for x in v.mean(0))
                       + f" & {sv} & {worse} \\\\")
    put("bear.tex", "\n".join(out) + "\n")


def table_exact():
    """Exact optimum of the small instances (results/exact_small.csv, feasible rows); gaps in percent."""
    with open(os.path.join(RES, "exact_small.csv")) as f:
        rows = [r for r in csv.DictReader(f) if r["feasible"] in ("1", "True")]
    out = []
    for key in sorted({(int(r["n"]), int(r["T"])) for r in rows}):
        g = [r for r in rows if (int(r["n"]), int(r["T"])) == key]
        parts = [f"{key[0]} & {key[1]} & {len(g)}"]
        for col in ("gap_11s", "gap_11r", "gap_00"):
            x = 100 * np.array([float(r[col]) for r in g])
            parts += [num(x.mean()), num(x.max())]
        parts.append(num(100 * np.mean([float(r["bound_gap"]) for r in g])))
        out.append(" & ".join(parts) + "\\\\")
    put("exact.tex", "\n".join(out) + "\n")


def tail(p, n, j):
    """P(at least j successes in n trials, each with chance p)."""
    return sum(math.comb(n, k) * p ** k * (1 - p) ** (n - k) for k in range(j, n + 1))


def table_joint():
    """Trucks sent on a day of rising water, tomorrow's water rises with chance V_RISE. Cut-off counts L: binomial given
    the water (with the common water) or binomial with the averaged chance (independently). Cost = sum of PHI[j-1] P(L >= j)."""
    out = []
    for lab, fall, rise in JOINT:
        for k, (mode, common) in enumerate((("with the water", True), ("independently", False))):
            if common:
                t = [V_RISE * tail(rise, TRUCKS, j) + (1 - V_RISE) * tail(fall, TRUCKS, j) for j in (1, 2, 3)]
            else:
                p = V_RISE * rise + (1 - V_RISE) * fall
                t = [tail(p, TRUCKS, j) for j in (1, 2, 3)]
            cost = sum(f * x for f, x in zip(PHI, t))
            out.append(f"{lab if k == 0 else ''} & {mode} & {sum(t):.2f} & {100 * t[1]:.1f}\\% & {100 * t[2]:.1f}\\% & "
                       f"{cost:.3f} & {sum((2 * j + 1) * x for j, x in enumerate(t)):.3f}\\\\")
    put("joint.tex", "\n".join(out) + "\n")


def print_numbers(Z, rows, meta):
    """Numbers quoted in the text of the revision; single values are in percent."""
    def show(label, s, extra=""):
        print(f"{label:58s} {s[0]:7.2f} (s.e. {s[1]:.2f}), cases {len(s[2])}{extra}")

    def spread(label, rs):
        x = np.array([float(r["cost_over_bound"]) for r in rs])
        print(f"{label:58s} mean {x.mean():.4f}, min {x.min():.4f}, max {x.max():.4f}, cases {len(x)}")

    r1 = has(Z, [c for c in cases(meta, "R1") if float(meta[c]["n"]) == 10 and float(meta[c]["M"]) in (2, 3)],
             "p00", "p01", "p10", "p11")
    show("R1 p11 vs p00 (n = 10, M = 2, 3)", saving(Z, r1, "p11", "p00"))
    show("R1 p10 vs p00 (n = 10, M = 2, 3)", saving(Z, r1, "p10", "p00"))
    show("R1 p01 vs p00 (n = 10, M = 2, 3)", saving(Z, r1, "p01", "p00"))
    show("R1 p11 vs p10 (n = 10, M = 2, 3)", saving(Z, r1, "p11", "p10"))
    r3 = has(Z, cases(meta, "R3"), "p00", "p11", "r11")
    show("R3 p11 vs p00 (40 cases)", saving(Z, r3, "p11", "p00"))
    show("R3 p11 vs r11 (40 cases)", saving(Z, r3, "p11", "r11"))
    r4 = has(Z, cases(meta, "R4b"), "p00", "p10", "p01", "p11", "r11")
    for a, b in (("p11", "p00"), ("p10", "p00"), ("p01", "p00"), ("p11", "r11")):
        s = saving(Z, r4, a, b)
        x = s[2]
        show(f"R4b {a} vs {b} (draws)", s, f"; median {np.median(x):.2f}, single values > 0: {np.sum(x > 0)}, "
                                           f"> 1: {np.sum(x > 1)}")
    r2 = has(Z, cases(meta, "R2"), "fleet_1e-06", "lex_1e-06_safe", "fleet_0.01", "lex_0.01_safe", "p11")
    show("R2 fleet_1e-06 vs lex_1e-06_safe (96 cases)", saving(Z, r2, "fleet_1e-06", "lex_1e-06_safe"))
    show("R2 fleet_0.01 vs lex_0.01_safe (96 cases)", saving(Z, r2, "fleet_0.01", "lex_0.01_safe"))
    show("R2 p11 vs lex_1e-06_safe (96 cases)", saving(Z, r2, "p11", "lex_1e-06_safe"))
    r7a = has(Z, cases(meta, "R7a"), "current", "p11")
    show("R7a current vs p11 (6 cases)", saving(Z, r7a, "current", "p11"))
    Y, cs7 = {}, []
    for c in cases(meta, "R7a"):
        lb = c[len("R7a__"):]
        if f"R7b__{lb}__reopt" in Z.files and f"{c}__p11" in Z.files:
            Y[f"{lb}__reopt"] = Z[f"R7b__{lb}__reopt"][:200]
            Y[f"{lb}__p11"] = Z[f"{c}__p11"][:200]
            cs7.append(lb)
    show("R7b reopt vs R7a p11 (first 200 paths)", saving(Y, cs7, "reopt", "p11"))
    d1 = [Z[f"{c}__p00"].mean() - Z[f"{c}__p11"].mean() for c in r1]
    print(f"{'absolute mean cost, p00 minus p11, R1 (n = 10, M = 2, 3)':58s} mean {np.mean(d1):.4f}, min {np.min(d1):.4f}, "
          f"max {np.max(d1):.4f}, cases {len(d1)}")
    d3 = [Z[f"{c}__p00"].mean() - Z[f"{c}__p11"].mean() for c in r3]
    print(f"{'absolute mean cost, p00 minus p11, R3':58s} mean {np.mean(d3):.4f}, min {np.min(d3):.4f}, "
          f"max {np.max(d3):.4f}, cases {len(d3)}")
    p11 = [r for r in rows if r["policy"] == "p11"]
    spread("R1 bound gap (mean - bound) / mean, p11 (n = 10, M = 2, 3)",
           [r for r in p11 if r["run"] == "R1" and float(r["n"]) == 10 and float(r["M"]) in (2, 3)])
    spread("R3 (mean - bound) / mean, p11", [r for r in p11 if r["run"] == "R3"])
    spread("R4b (mean - bound) / mean, p11", [r for r in p11 if r["run"] == "R4b"])


def figure_tradeoff(rows, rows2):
    """Mean total cost against the mean cost of exposed villages for the simple rule, prices without loss charges, and
    prices with loss charges at several weights on exposed villages."""
    few = lambda r: float(r["M"]) in (2, 3)
    groups = (("(a) Villages start alike (8 cases)", 8, "G2r", lambda r: r["run"] == "R1" and float(r["n"]) == 10 and few(r)),
              ("(b) Different starts (40 cases)", 40, "G1", lambda r: r["run"] == "R3"))
    plt.rcParams.update({"font.size": 9, "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42})
    fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.5), constrained_layout=True)
    for a, (title, size, part, keep) in zip(ax, groups):
        first = [r for r in rows if keep(r)]
        cs = sorted({r["case"] for r in first})
        assert len(cs) == size
        mean = lambda rs, x, y: (np.mean([float(r[x]) for r in rs]), np.mean([float(r[y]) for r in rs]))
        old = lambda pol: mean([r for r in first if r["policy"] == pol], "mean", "vcost_exposed")
        two = lambda w: [r for r in rows2 if r["part"] == "S2" and r["policy"] == "w" + w and r["case"][4:] in cs]
        assert all(len(two(w)) == size for w in WEIGHTS)
        pts = [old("p11")] + [mean(two(w), "mean", "vk_exposed") for w in WEIGHTS]
        rule = [r for r in ROWS3 if r["part"] == part and r["policy"] == "rule_w" and r["case"] in cs]
        assert len(rule) == size
        x, y = zip(*pts)
        a.plot(x, y, "o-", color="#1f5a99", ms=4.5, lw=1.4, label="Loss priced, by weight")
        for w, p in zip(("1",) + WEIGHTS, pts):
            a.annotate(w, p, xytext=(5, 4), textcoords="offset points", fontsize=7.5)
        a.plot(*old("p00"), "s", mfc="white", mec="0.25", ms=5.5, ls="none", label="Loss not priced")
        a.plot(*mean(rule, "mean", "vk_exposed"), "^", color="#c2571a", ms=6, ls="none", label="Simple rule")
        print("trade-off", title, "rule", mean(rule, "mean", "vk_exposed"), "no charge", old("p00"), "weights", pts)
        a.margins(.12)
        a.set(xlabel="Hunger cost, all villages", ylabel="Hunger cost, exposed", title=title)
    ax[0].legend(frameon=False, fontsize=7.5)
    fig.savefig(os.path.join(HERE, "figures", "tradeoff.pdf"), metadata={"Creator": None, "Producer": None,
                                                                     "CreationDate": None})


if __name__ == "__main__":
    os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
    table_costs()
    table_loss()
    table_ties()
    table_prices()
    Z3, REV_ROWS, REV_META = load_revision()
    table_apart(Z3, REV_META)
    table_further(Z3, REV_META)
    table_delta(Z3, REV_META)
    R2COSTS, R2ROWS = load_round2()
    table_rule(Z3, REV_META, R2COSTS)
    table_bear(Z3, REV_ROWS, R2COSTS, R2ROWS)
    table_exact()
    table_joint()
    figure_tradeoff(REV_ROWS, R2ROWS)
    cs3 = [case(10, v) for v, _ in VAR]
    ZW = {k: Z1[k] for k in Z1.files if k.endswith(("__safe", "__plain"))}
    ZW.update({k[len("G2c__"):]: Y3[k] for k in Y3.files if k.startswith("G2c__") and k.endswith("__rule_w")})
    for lab, Z, cs, a, b in [("safe/rule n10", ZW, cs3, "safe", "rule_w"),
                             ("safe/rule n20", ZW, [case(20, v) for v, _ in VAR], "safe", "rule_w"),
                             ("plain/rule n10", ZW, cs3, "plain", "rule_w"),
                             ("safe/plain n10", Z1, cs3, "safe", "plain"),
                             ("safe/rule base10", ZW, ["n10_base"], "safe", "rule_w"),
                             ("safe/rule base20", ZW, ["n20_base"], "safe", "rule_w"),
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
    print_numbers(Z3, REV_ROWS, REV_META)
