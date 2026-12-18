#!/usr/bin/env python3
"""
Generate publication-grade 300-DPI computational upgrade figure (`figures_ejor/fig6_cor_computational_upgrade.png`)
from the newly executed COR computational benchmark CSVs:
  (a) Large-scale runtime scaling up to N = 8,000 tracts (280,001 conic variables):
      Clarabel SOCP vs. PPERM-ADMM (Cold-Start) vs. PPERM-ADMM (Rolling Warm-Start).
  (b) Runtime-to-Target-Gap convergence profiles at N = 4,000 and N = 8,000 tracts.
  (c) Operational parameter sensitivity across p_P/h_P, pi_P, and alpha_sup (Baltimore, eps = 0.5).
"""

from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RESULTS = Path("results")
FIG_DIR = Path("figures_ejor")
FIG_DIR.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "legend.fontsize": 8.2,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def build_fig6() -> None:
    df_scale = pd.read_csv(RESULTS / "cor_scalability_8000.csv")
    df_trace = pd.read_csv(RESULTS / "cor_runtime_to_gap.csv")
    df_sens = pd.read_csv(RESULTS / "cor_param_sensitivity.csv")

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.4), dpi=300)

    # Panel (a): Log-scale runtime scaling up to N = 8,000
    ax = axes[0]
    N = df_scale["N_tracts"].values
    ax.plot(N, df_scale["clarabel_sec"], "o-", color="#b91c1c", lw=2.2, ms=6, label="Clarabel Interior-Point SOCP")
    ax.plot(N, df_scale["admm_cold_sec"], "s-", color="#1d4ed8", lw=2.2, ms=6, label="PPERM-ADMM (Cold-Start)")
    ax.plot(N, df_scale["admm_warm_sec"], "^-", color="#047857", lw=2.2, ms=6, label="PPERM-ADMM (Warm-Start)")
    ax.set_yscale("log")
    ax.set_xlabel("Census Tracts ($N$)")
    ax.set_ylabel("Wall-Clock Solve Time (s, log scale)")
    ax.set_title("(a) Scalability up to $N = 8{,}000$ Tracts")
    ax.grid(True, which="both", ls="--", alpha=0.28)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92)

    r8 = df_scale.iloc[-1]
    ax.annotate(
        f"N=8,000 (280k vars):\nCold: {r8['speedup_cold']:.1f}x ({r8['gap_cold_pct']:.2f}% gap)\nWarm: {r8['speedup_warm']:.1f}x ({r8['gap_warm_pct']:.2f}% gap)",
        xy=(8000, r8["admm_warm_sec"]),
        xytext=(3100, 0.045),
        fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.3", fc="#f0fdf4", ec="#047857", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#047857", lw=1.0),
    )
    ax.set_ylim(0.03, 95)

    # Panel (b): Runtime-to-Target-Gap trajectories at N = 4,000 and N = 8,000
    ax = axes[1]
    styles = [
        (4000, "Cold-Start", "#2563eb", "--", "N=4,000 Cold-Start"),
        (4000, "Warm-Start", "#10b981", "-", "N=4,000 Warm-Start"),
        (8000, "Cold-Start", "#7c3aed", "--", "N=8,000 Cold-Start"),
        (8000, "Warm-Start", "#d97706", "-", "N=8,000 Warm-Start"),
    ]
    for n_val, mode, col, ls, lbl in styles:
        sub = df_trace[(df_trace["N"] == n_val) & (df_trace["mode"] == mode)].sort_values("time_sec")
        if not sub.empty:
            ax.plot(sub["time_sec"], np.maximum(sub["gap_pct"], 0.05), ls=ls, color=col, lw=2.0, label=lbl)

    ax.axhline(1.0, color="#64748b", ls=":", lw=1.1, label="1.0% Target Gap")
    ax.axvline(df_scale.loc[df_scale["N_tracts"] == 4000, "clarabel_sec"].values[0], color="#b91c1c", ls="-.", lw=1.1, alpha=0.75, label="Clarabel N=4,000 (8.3s)")
    ax.set_xscale("log")
    ax.set_xlabel("Wall-Clock Time (s, log scale)")
    ax.set_ylabel("Relative Objective Gap vs. Clarabel (%)")
    ax.set_title("(b) Runtime-to-Target-Gap Profiles")
    ax.set_ylim(0.0, 5.5)
    ax.grid(True, which="both", ls="--", alpha=0.28)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.5)

    # Panel (c): Operational parameter sensitivity (relative cost savings of PPERM-DRO)
    ax = axes[2]
    order_labels = [
        ("p_P/h_P=1.5 (p_P=21)", "$p_P/h_P=1.5$"),
        ("p_P/h_P=2.0 (Baseline)", "$p_P/h_P=2.0$"),
        ("p_P/h_P=3.0 (p_P=42)", "$p_P/h_P=3.0$"),
        ("pi_P=0.20", "$\\underline{\\pi}_P=0.20$"),
        ("pi_P=0.45", "$\\underline{\\pi}_P=0.45$"),
        ("alpha_sup=0.10", "$\\alpha_{\\mathrm{sup}}=0.10$"),
        ("alpha_sup=0.40", "$\\alpha_{\\mathrm{sup}}=0.40$"),
    ]
    sav_silo, sav_naive, xlabels = [], [], []
    for raw_lbl, short_lbl in order_labels:
        sub = df_sens[df_sens["setting"] == raw_lbl].set_index("policy")
        c_p = sub.loc["PPERM_DRO", "total_social_cost"]
        c_s = sub.loc["No_Share_Siloed", "total_social_cost"]
        c_n = sub.loc["Naive_DP_DRO", "total_social_cost"]
        sav_silo.append(100.0 * (c_s - c_p) / c_s)
        sav_naive.append(100.0 * (c_n - c_p) / c_n)
        xlabels.append(short_lbl)

    x = np.arange(len(xlabels))
    w = 0.36
    ax.bar(x - w / 2, sav_silo, width=w, color="#0284c7", label="Savings vs. Siloed (%)")
    ax.bar(x + w / 2, sav_naive, width=w, color="#059669", label="Savings vs. Naive DP-DRO (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels, rotation=28, ha="right")
    ax.set_ylabel("PPERM-DRO Social Cost Reduction (%)")
    ax.set_title("(c) Parameter Sensitivity (Baltimore, $\\varepsilon=0.5$)")
    ax.set_ylim(0, 44)
    ax.grid(True, axis="y", ls="--", alpha=0.28)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92)

    fig.tight_layout()
    out = FIG_DIR / "fig6_cor_computational_upgrade.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Generated {out} ({out.stat().st_size / 1e3:.1f} KB)")


if __name__ == "__main__":
    build_fig6()
