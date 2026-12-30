"""Network and flood figures of the manuscript, from ../results/large_parts/trace.npz (written by ../src/run_trace.py).

Writes figures/network.pdf (an illustration of the model), figures/flood.pdf (one simulated flood, day by day) and
figures/days.pdf (averages over 2,000 floods). Usage: python make_maps.py"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch

HERE = os.path.dirname(os.path.abspath(__file__))
Z = np.load(os.path.join(HERE, "..", "results", "large_parts", "trace.npz"), allow_pickle=False)
BLUE, ORANGE, AQUA, INK, GREY = "#257de0", "#f47230", "#00b894", "#191919", "#8a8a8a"
RAD = {0: .085, 1: .125, 2: .17}
META = {"Creator": None, "Producer": None, "CreationDate": None}
VT = [str(v) for v in Z["vtype"]]
NAMES, _c = [], {}
for v in VT:
    _c[v] = _c.get(v, 0) + 1
    NAMES.append(v[0].upper() + str(_c[v]))
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42})


def positions(n):
    """Schematic positions on an ellipse around the depot; the model has no distances."""
    a = np.pi / 2 - 2 * np.pi * np.arange(n) / n
    return np.c_[1.35 * np.cos(a), np.sin(a)]


def draw(ax, pos, names, st):
    """st: road, head, cut, act, hungry, dronelost, one value per village."""
    for i, (x, y) in enumerate(pos):
        r = RAD[int(st["head"][i])]
        d = np.hypot(x, y)
        ux, uy = x / d, y / d
        tip = np.array([x - ux * (r + .02), y - uy * (r + .02)])
        op, a = st["road"][i] == 1, int(st["act"][i])
        ax.plot([0, tip[0]], [0, tip[1]], color=GREY if op else INK, lw=1.1, ls="-" if op else (0, (1.2, 2.2)), zorder=1)
        if a in (1, 2):
            end = tip if op else .55 * np.array([x, y])
            ax.add_patch(FancyArrowPatch((ux * .12, uy * .12), end, arrowstyle="-|>" if op else "-", mutation_scale=9,
                                         lw=2.4, color=BLUE, shrinkA=0, shrinkB=0, zorder=3))
            if not op:
                ax.plot([end[0] - uy * .09, end[0] + uy * .09], [end[1] + ux * .09, end[1] - ux * .09], color=BLUE, lw=2.4,
                        zorder=3, solid_capstyle="round")
        if a == 3:
            f = .62 if st["dronelost"][i] else 1
            p0, p2 = np.array([ux * .12, uy * .12]), tip
            p1 = (p0 + p2) / 2 + .2 * np.array([-uy, ux])
            s = np.linspace(0, f, 40)[:, None]
            q = (1 - s) ** 2 * p0 + 2 * s * (1 - s) * p1 + s ** 2 * p2
            ax.plot(q[:, 0], q[:, 1], color=AQUA, lw=1.5, zorder=3)
            if st["dronelost"][i]:
                ax.plot(*q[-1], marker="x", ms=6, mew=1.8, color=INK, zorder=5)
            else:
                ax.add_patch(FancyArrowPatch(q[-3], q[-1], arrowstyle="-|>", mutation_scale=7, lw=1.2, color=AQUA,
                                             shrinkA=0, shrinkB=0, zorder=3))
        ax.add_patch(plt.Circle((x, y), r, fc=ORANGE if st["hungry"][i] > 0 else "white", ec=INK, lw=.9, zorder=4))
        k = r + .16
        ax.text(x + ux * k, y + uy * k, names[i], ha="center", va="center", fontsize=7.5, color=INK, zorder=6)
        if st["cut"][i]:
            ax.plot(x, y, marker="s", ms=5.5, mfc=BLUE, mec="white", mew=.8, zorder=6)
    ax.plot(0, 0, marker="s", ms=8.5, color=INK, zorder=5)
    ax.set(xlim=(-1.78, 1.78), ylim=(-1.4, 1.4), aspect="equal")
    ax.axis("off")


HANDLES = [
    Line2D([], [], marker="s", ls="none", color=INK, ms=7, label="Depot"),
    Line2D([], [], color=GREY, lw=1.1, label="Road open"),
    Line2D([], [], color=INK, lw=1.1, ls=(0, (1.2, 2.2)), label="Road cut"),
    Line2D([], [], color=BLUE, lw=2.4, marker=">", ms=5, label="Truck delivers"),
    Line2D([], [], color=BLUE, lw=2.4, marker="|", ms=9, mew=2.2, label="Truck turns back"),
    Line2D([], [], marker="s", ls="none", mfc=BLUE, mec="white", ms=7, label="Truck cut off in village"),
    Line2D([], [], color=AQUA, lw=1.5, marker=">", ms=4, label="Drone delivers"),
    Line2D([], [], color=AQUA, lw=1.5, marker="x", mec=INK, ms=6, mew=1.6, label="Drone lost"),
    Line2D([], [], marker="o", ls="none", mfc=ORANGE, mec=INK, ms=8, label="People go hungry"),
]


def network():
    """Illustration with made-up states, to explain the symbols."""
    names = ["S1", "S2", "E1", "E2", "R1", "R2"]
    st = dict(road=[1, 1, 0, 0, 1, 0], head=[0, 1, 1, 0, 2, 2], cut=[0, 0, 1, 0, 0, 0], act=[3, 0, 3, 1, 2, 0],
              hungry=[0, 0, 0, 0, 0, 1], dronelost=[1, 0, 0, 0, 0, 0])
    fig, ax = plt.subplots(figsize=(6.3, 2.75))
    draw(ax, positions(6), names, st)
    ax.set_position([.0, .0, .62, 1])
    size = [Line2D([], [], marker="o", ls="none", mfc="white", mec=INK, ms=m, label=l)
            for m, l in ((5, "10 people"), (8, "180 people"), (11, "540 people"))]
    fig.legend(handles=HANDLES + size, loc="center right", frameon=False, fontsize=7.5, labelspacing=.55, handlelength=2.6)
    fig.savefig(os.path.join(HERE, "figures", "network.pdf"), metadata=META)


def example():
    """First path on which the safe policy has a truck cut off, a drone lost, a road that reopens, a village with 540
    people, water that both falls and rises, and a cost within 5% of the mean."""
    g = {k.split("__")[1]: Z[k] for k in Z.files if k.startswith("safe__")}
    up = (g["road"][:, 1:] == 1) & (g["road"][:, :-1] == 0)
    w = g["water"]
    ok = g["cut"].any((1, 2)) & g["dronelost"].any((1, 2)) & up.any((1, 2)) & (g["head"] == 2).any((1, 2)) & \
        (w[:, 1:] == 0).any(1) & (np.abs(g["cost"] / g["cost"].mean() - 1) < .05)
    return g, int(np.flatnonzero(ok)[0]), int(ok.sum())


def flood():
    g, k, m = example()
    print(f"flood shown: path {k} (first of {m}), cost {g['cost'][k]:.1f}, mean {g['cost'].mean():.1f}, "
          f"without loss prices {Z['noloss_safe__cost'][k]:.1f}")
    fig, axs = plt.subplots(2, 3, figsize=(6.9, 4.35))
    fig.subplots_adjust(left=.0, right=1, top=.95, bottom=.115, wspace=.02, hspace=.1)
    for t, ax in enumerate(axs.flat):
        st = {q: g[q][k, t] for q in ("road", "head", "cut", "act", "hungry", "dronelost")}
        draw(ax, positions(len(VT)), NAMES, st)
        ax.set_title(f"Day {t}: water {'rising' if g['water'][k, t] else 'falling'}, {int(st['hungry'].sum())} hungry",
                     fontsize=8.5, pad=1)
        print(t, {q: v.tolist() for q, v in st.items()}, "got", g["got"][k, t].tolist())
    fig.legend(handles=HANDLES, loc="lower center", ncol=5, frameon=False, fontsize=7.5, columnspacing=1.3, handlelength=2.4)
    fig.savefig(os.path.join(HERE, "figures", "flood.pdf"), metadata=META)


def days():
    fig, ax = plt.subplots(1, 3, figsize=(6.9, 2.25), constrained_layout=True)
    for p, lab, c, ls, mk in (("safe", "loss priced", BLUE, "-", "o"), ("noloss_safe", "loss not priced", ORANGE, "--", "s")):
        q = lambda s: Z[f"{p}__{s}"].sum(2).astype(float)
        ser = (q("cut"), q("dronelost").cumsum(1), q("hungry"))
        for a, y in zip(ax, ser):
            a.errorbar(range(6), y.mean(0), 2 * y.std(0, ddof=1) / np.sqrt(len(y)), color=c, ls=ls, marker=mk, ms=4, lw=1.6,
                       capsize=2, label=lab)
        act, vt = Z[f"{p}__act"], np.array(VT)
        tr = np.isin(act, (1, 2))
        print(p, *(f"{n} {np.round(y.mean(0), 2)}" for n, y in zip(("cut", "lost", "hungry"), ser)),
              "truck trips", {v: round(tr[:, :, vt == v].sum((1, 2)).mean(), 2) for v in ("safe", "exposed", "refuge")},
              "drones day 0", (act[:, 0] == 3).sum(1).mean(), "person-days", round(ser[2].sum(1).mean()))
    for a, t in zip(ax, ("(a) Trucks cut off", "(b) Drones lost so far", "(c) Hungry people")):
        a.set(title=t, xlabel="Day", xticks=range(6), ylim=(0, None))
    ax[0].legend(frameon=False, fontsize=7.5, loc="lower right")
    fig.savefig(os.path.join(HERE, "figures", "days.pdf"), metadata=META)


if __name__ == "__main__":
    os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
    network()
    flood()
    days()
