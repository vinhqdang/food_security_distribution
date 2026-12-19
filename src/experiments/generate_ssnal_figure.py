#!/usr/bin/env python3
"""
Generate publication-grade 300-DPI 3-panel figure (`figures_ejor/fig7_ssnal_3way_performance.png`):
  (a) 3-Way Solver Scalability up to N = 8,000 tracts (280,001 SOCP variables):
      Clarabel (Exact D>=0 SOCP) vs. PPERM-ADMM (1st-order Warm) vs. PPERM-SSNAL (2nd-order Cold & Warm).
  (b) Convergence Precision vs. Wall-Clock Time at N = 4,000 and N = 8,000 tracts:
      PPERM-SSNAL superlinearly reaches 0.028%--0.029% gap (19x tighter than ADMM) 4.4x--11.4x faster than Clarabel.
  (c) Exact Nonnegative-Support Moment-DRO (D >= 0) vs. Scarf R-Relaxation across all 4 US regional benchmarks:
      Eliminates 9.0%--14.8% negative-demand-atom pairs and reduces perishable spoilage across all 4 regions.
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
    "axes.titlesize": 10.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.3,
    "legend.fontsize": 7.8,
    "xtick.labelsize": 8.4,
    "ytick.labelsize": 8.4,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def build_fig7() -> None:
    df_v2 = pd.read_csv(RESULTS / "ssnal_v2_kkt_benchmark.csv")
    df_3w = pd.read_csv(RESULTS / "ssnal_3way_benchmark.csv")
    df_tr = pd.read_csv(RESULTS / "ssnal_convergence_trace.csv")
    df_nn = pd.read_csv(RESULTS / "ssnal_nonneg_vs_scarf.csv")

    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.4), dpi=300)

    # Panel (a): 4-solver scalability up to N = 8,000 (Clarabel, SCS, SSNAL, ADMM)
    ax = axes[0]
    N = df_v2["N_tracts"].values
    ax.plot(N, df_v2["clarabel_1e7_sec"], "o-", color="#b91c1c", lw=2.2, ms=6, label="Clarabel ($10^{-7}$ SOCP)")
    ax.plot(N, df_v2["scs_1e4_sec"], "v-.", color="#7c3aed", lw=1.9, ms=5.5, label="SCS ($10^{-4}$ Conic Splitting)")
    ax.plot(N, df_v2["ssnal_cold_sec"], "s-", color="#1d4ed8", lw=2.1, ms=5.5, label="PPERM-SSNAL Cold (+0.001% gap)")
    ax.plot(N, df_v2["ssnal_warm_sec"], "^-", color="#0f766e", lw=2.2, ms=6, label="PPERM-SSNAL Warm (+0.002% gap)")
    ax.plot(df_3w["N_tracts"].values, df_3w["admm_warm_sec"], "d--", color="#d97706", lw=1.7, ms=5, label="PPERM-ADMM Warm (0.54% gap)")
    ax.set_yscale("log")
    ax.set_xlabel("Census Tracts ($N$)")
    ax.set_ylabel("Wall-Clock Solve Time (s, log scale)")
    ax.set_title("(a) Solver Scalability up to $N = 8{,}000$")
    ax.set_ylim(0.06, 95)
    ax.grid(True, which="both", ls="--", alpha=0.28)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.1)

    r8 = df_v2.iloc[-1]
    ax.annotate(
        f"N=8,000:\nSSNAL-W: {r8['speedup_vs_cl1e7_warm']:.1f}x vs Clarabel, {r8['speedup_vs_scs_warm']:.1f}x vs SCS\n({r8['ssnal_warm_gap_pct']:+.3f}% gap, full KKT {r8['ssnal_warm_full_kkt']:.1e})",
        xy=(8000, r8["ssnal_warm_sec"]),
        xytext=(2100, 0.30),
        fontsize=7.1,
        bbox=dict(boxstyle="round,pad=0.3", fc="#f0fdfa", ec="#0f766e", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#0f766e", lw=1.0),
    )

    # Panel (b): SSNAL convergence trajectory (log-log gap vs wall-clock time)
    ax = axes[1]
    styles = [
        (4000, "PPERM-SSNAL (Cold)", "#2563eb", "--", "SSNAL Cold ($N=4{,}000$)"),
        (4000, "PPERM-SSNAL (Warm)", "#0f766e", "-", "SSNAL Warm ($N=4{,}000$)"),
        (8000, "PPERM-SSNAL (Cold)", "#7c3aed", "--", "SSNAL Cold ($N=8{,}000$)"),
        (8000, "PPERM-SSNAL (Warm)", "#ea580c", "-", "SSNAL Warm ($N=8{,}000$)"),
    ]
    for n_val, solv, col, ls, lbl in styles:
        sub = df_tr[(df_tr["N"] == n_val) & (df_tr["solver"] == solv)].sort_values("time_sec")
        if not sub.empty:
            ax.plot(sub["time_sec"], np.maximum(sub["gap_pct"], 0.015), ls=ls, color=col, lw=2.0, label=lbl)

    ax.axhline(0.54, color="#d97706", ls=":", lw=1.2, label="ADMM 1st-Order Floor (~0.54%)")
    ax.axhline(0.05, color="#0f766e", ls="-.", lw=1.0, alpha=0.75, label="0.05% High-Precision Target")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks([0.1, 0.2, 0.5, 1.0, 2.0, 5.0])
    ax.set_xticklabels(["0.1", "0.2", "0.5", "1.0", "2.0", "5.0"])
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_xlabel("Wall-Clock Time (s, log scale)")
    ax.set_ylabel("Optimality Gap vs. Clarabel (%, log)")
    ax.set_title("(b) Second-Order SSNAL Convergence")
    ax.set_ylim(0.015, 25.0)
    ax.grid(True, which="both", ls="--", alpha=0.28)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.2)

    # Panel (c): Scarf R-relaxation vs Exact Nonnegative-Support (D>=0) across 4 US regions
    ax = axes[2]
    reg_order = [
        ("Baltimore_Urban_MD", "Baltimore\n(Urban)"),
        ("Appalachia_Coalfield_KY", "Appalachia\n(Rural Mtn)"),
        ("Mississippi_Delta_MS", "Miss. Delta\n(Deep Rural)"),
        ("SE_Texas_Gulf_TX", "SE Texas\n(Gulf Coast)"),
    ]
    agg = df_nn.groupby("region")[["neg_atom_frac_scarf", "waste_scarf", "waste_nonneg"]].mean()
    x = np.arange(len(reg_order))
    w = 0.26
    w_sc = [100.0 * agg.loc[r, "waste_scarf"] for r, _ in reg_order]
    w_nn = [100.0 * agg.loc[r, "waste_nonneg"] for r, _ in reg_order]
    neg_f = [100.0 * agg.loc[r, "neg_atom_frac_scarf"] for r, _ in reg_order]

    ax.bar(x - w, neg_f, width=w, color="#94a3b8", label="Scarf Neg.-Atom Pairs (%)")
    ax.bar(x, w_sc, width=w, color="#dc2626", label="Scarf $\\mathbb{R}$-Relax. Waste (%)")
    ax.bar(x + w, w_nn, width=w, color="#059669", label="Exact $D\\geq 0$ Waste (%)")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in reg_order])
    ax.set_ylabel("Percentage (%)")
    ax.set_title("(c) Exact $D \\geq 0$ vs. Scarf $\\mathbb{R}$-Relaxation")
    ax.set_ylim(0, 19.5)
    ax.grid(True, axis="y", ls="--", alpha=0.28)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.4)

    fig.tight_layout()
    out = FIG_DIR / "fig7_ssnal_3way_performance.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Generated {out} ({out.stat().st_size / 1e3:.1f} KB)")


if __name__ == "__main__":
    build_fig7()
