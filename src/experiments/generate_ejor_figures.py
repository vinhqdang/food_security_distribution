#!/usr/bin/env python3
"""
Generate all 5 publication-grade 300-DPI figures for the European Journal of Operational Research
(EJOR) manuscript using pure Operations Research terminology (zero CIMO/SCM jargon) and a unified
colorblind-safe Okabe-Ito academic palette:
  - figures_ejor/fig1_national_usda_audit.png          (reused clean copy of nationwide audit)
  - figures_ejor/fig2_privacy_utility_equity.png       (reused clean copy of privacy frontier)
  - figures_ejor/fig3_regional_and_ablation.png        (OR component ablation & 4-region equity)
  - figures_ejor/fig4_stress_pareto_scalability.png    (Disruption, Pareto, & N=4,000 scalability)
  - figures_ejor/fig5_saa_wdro_and_prior_bias.png      (DP-SAA/DP-WDRO comparison & ±25% prior bias)
"""

from __future__ import annotations

import shutil
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

FIG_EJOR = Path("figures_ejor")
FIG_EJOR.mkdir(parents=True, exist_ok=True)
RES_DIR = Path("results")

PALETTE = {
    "PPERM_DRO": "#0072B2",
    "Oracle_Equity_DRO": "#009E73",
    "No_Share_Siloed": "#7F7F7F",
    "Full_Vis_Utilitarian_LP": "#D55E00",
    "Full_Vis_Equity_LP": "#56B4E9",
    "Naive_DP_Equity_LP": "#E69F00",
    "Naive_DP_DRO": "#CC79A7",
    "EB_DP_NoDeconv_DRO": "#8C564B",
    "Deconvolved_Utilitarian_DRO": "#BCBD22",
    "DP_SAA": "#E69F00",
    "DP_WDRO": "#CC79A7",
}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 9.2,
    "axes.titlesize": 10.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.2,
    "xtick.labelsize": 8.2,
    "ytick.labelsize": 8.2,
    "legend.fontsize": 8.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
    "savefig.dpi": 300,
})


def copy_clean_figures() -> None:
    shutil.copyfile("figures/fig2_national_usda_audit.png", FIG_EJOR / "fig1_national_usda_audit.png")
    df2 = pd.read_csv(RES_DIR / "exp2_privacy_frontier.csv")
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.1))
    specs = [
        ("total_social_cost", 1e-3, "Mean Weekly Social Cost ($1,000s)", "(a) Weekly Social Cost vs. Privacy Budget"),
        ("perishable_waste_rate", 100.0, "Perishable Spoilage Rate (%)", "(b) Double-Buffered Perishable Spoilage"),
        ("small_tract_fill_rate", 100.0, "Q1 Small-Tract Fill Rate (%)", "(c) Small-Area (Q1) Equity Protection"),
    ]
    pol_styles = [
        ("Naive_DP_DRO", "Naive DP-DRO (Un-Deconvolved)", "#CC79A7", "^", "--"),
        ("Naive_DP_Equity_LP", "Naive DP-Equity-LP", "#E69F00", "s", "-."),
        ("PPERM_DRO", "Proposed PPERM-DRO", "#0072B2", "o", "-"),
    ]
    for ax, (col, scale, ylabel, title) in zip(axes, specs):
        silo = df2[df2["policy"] == "No_Share_Siloed"][col].mean() * scale
        orac = df2[df2["policy"] == "Oracle_Equity_DRO"][col].mean() * scale
        ax.axhline(silo, color="#7F7F7F", linestyle=":", linewidth=1.6, label="No-Share Siloed (ε=0)")
        ax.axhline(orac, color="#009E73", linestyle="--", linewidth=1.5, label="Oracle Equity-DRO (ε=∞)")
        for pol, lbl, c, mk, ls in pol_styles:
            sub = df2[df2["policy"] == pol].sort_values("epsilon_dp")
            ax.plot(sub["epsilon_dp"], sub[col] * scale, color=c, marker=mk, linestyle=ls, linewidth=2.1, markersize=5.5, label=lbl)
        ax.set_xscale("log")
        ax.set_xticks([0.15, 0.25, 0.5, 1.0, 2.0, 5.0])
        ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.set_xlabel("Privacy Budget (ε, log scale)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(alpha=0.25, linestyle="--")
    axes[0].legend(loc="upper right", fontsize=7.0, frameon=True, framealpha=0.92)
    plt.tight_layout()
    plt.savefig(FIG_EJOR / "fig2_privacy_utility_equity.png", bbox_inches="tight")
    plt.close()
    print("[OK] Copied Fig 1 and regenerated fresh figures_ejor/fig2_privacy_utility_equity.png")


def make_fig3_regional_and_ablation() -> None:
    df = pd.read_csv(RES_DIR / "exp1_regional_summary.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.35))

    # Panel (a): Road-network food desert fill rate across 4 US archetypes
    ax = axes[0]
    regions = ["Baltimore_Urban_MD", "SE_Texas_Gulf_TX", "Mississippi_Delta_MS", "Appalachia_Coalfield_KY"]
    reg_labels = ["Baltimore\nUrban (MD)", "SE Texas\nGulf (TX)", "Mississippi\nDelta (MS)", "Appalachia\nCoalfield (KY)"]
    pols = ["No_Share_Siloed", "Full_Vis_Utilitarian_LP", "Naive_DP_Equity_LP", "PPERM_DRO", "Oracle_Equity_DRO"]
    pol_names = ["Siloed No-Share", "Full-Vis Utilitarian LP", "Naive DP + Equity LP", "PPERM-DRO (Proposed)", "Oracle Equity-DRO"]

    x = np.arange(len(regions))
    w = 0.155
    for idx, (pol, pname) in enumerate(zip(pols, pol_names)):
        vals = [100.0 * df[(df["region_id"] == r) & (df["policy"] == pol)]["road_desert_fill_rate"].values[0] for r in regions]
        ax.bar(x + (idx - 2) * w, vals, width=w, color=PALETTE[pol], label=pname, edgecolor="#222", linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(reg_labels)
    ax.set_ylim(50, 95)
    ax.set_ylabel("Road-Network Food Desert Fill Rate (%)")
    ax.set_title("(a) Road-Network Food Desert Service Across 4 Territories (ε = 0.5)")
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.4)

    # Panel (b): Stepwise Algorithmic Component Ablation (pure OR naming)
    ax = axes[1]
    raw = pd.read_csv(RES_DIR / "exp1_regional_ablation_raw.csv")
    ab_pols = ["Naive_DP_DRO", "EB_DP_NoDeconv_DRO", "Deconvolved_Utilitarian_DRO", "PPERM_DRO", "Oracle_Equity_DRO"]
    ab_labels = ["Baseline:\nNaive DP-DRO", "+Rényi-EB\nFiltering", "+Variance\nDeconvolution", "Full Model:\nPPERM-DRO", "Upper Bound:\nOracle DRO"]
    costs = [raw[raw["policy"] == p]["total_social_cost"].mean() / 1e3 for p in ab_pols]
    cvars = [raw[raw["policy"] == p]["cvar90_weighted_deprivation"].mean() for p in ab_pols]

    x2 = np.arange(len(ab_pols))
    bars = ax.bar(x2, costs, width=0.48, color=[PALETTE[p] for p in ab_pols], edgecolor="#222", linewidth=0.6, alpha=0.90)
    for b, c in zip(bars, costs):
        ax.text(b.get_x() + b.get_width() / 2, c + 3.0, f"${c:.0f}k", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax.set_xticks(x2)
    ax.set_xticklabels(ab_labels, fontsize=7.8)
    ax.set_ylim(0, 265)
    ax.set_ylabel("Mean Weekly Social Cost ($1,000s)")
    ax.set_title("(b) Stepwise OR Component Ablation (K = 40 Clusters; 640 Weeks)")
    ax.grid(axis="y", alpha=0.25, linestyle="--")

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(x2, cvars, color="#B2182B", marker="D", markersize=6, linewidth=2.0, label="Weighted Tail Deprivation (CVaR_0.90)")
    ax2.set_ylabel("Weighted Tail Deprivation (CVaR_0.90, lower = fairer)", color="#B2182B")
    ax2.tick_params(axis="y", labelcolor="#B2182B")
    ax2.set_ylim(0.36, 1.38)

    plt.tight_layout()
    plt.savefig(FIG_EJOR / "fig3_regional_and_ablation.png", bbox_inches="tight")
    plt.close()
    print("[OK] Saved figures_ejor/fig3_regional_and_ablation.png")


def make_fig4_stress_pareto_scalability() -> None:
    df_s = pd.read_csv(RES_DIR / "exp3a_shock_severity.csv")
    df_p = pd.read_csv(RES_DIR / "exp3b_equity_pareto.csv")
    df_sc = pd.read_csv(RES_DIR / "exp6_extended_scalability_4000.csv")

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.85))

    # (a) Escalating Compound Shocks
    ax = axes[0]
    for pol, lbl, mk, ls in [
        ("Naive_DP_DRO", "Naive DP + Standard DRO", "^", ":"),
        ("Naive_DP_Equity_LP", "Naive DP + Equity LP", "s", "--"),
        ("No_Share_Siloed", "Siloed No-Share (Static)", "x", "-."),
        ("PPERM_DRO", "PPERM-DRO (Proposed, DP)", "o", "-"),
        ("Oracle_Equity_DRO", "Oracle Equity-DRO (Non-Private)", "D", "-."),
    ]:
        sub = df_s[df_s["policy"] == pol].sort_values("shock_severity")
        ax.plot(sub["shock_severity"], sub["cvar90_weighted_deprivation"], label=lbl, color=PALETTE[pol], marker=mk, linestyle=ls, linewidth=1.9, markersize=5.2)
    ax.set_xlabel("Compound Disruption Severity Multiplier")
    ax.set_ylabel("Weighted Tail Deprivation (CVaR_0.90)")
    ax.set_title("(a) Resilience Under Escalating Shocks")
    ax.grid(alpha=0.25, linestyle="--")
    ax.legend(loc="upper left", fontsize=7.0, frameon=True, framealpha=0.92)

    # (b) Price of Privacy-Preserving Fairness (Exact D >= 0, all 4 regions incl. SE Texas, c_sup = 1.0)
    ax = axes[1]
    df_p_exact = pd.read_csv(RES_DIR / "exp3_pareto_theory_aligned.csv")
    sub_ex = df_p_exact.groupby("lambda_equity")[["transport_cost", "cvar90_weighted_deprivation"]].mean().reset_index().sort_values("lambda_equity")
    ax.plot(sub_ex["transport_cost"] / 1e3, sub_ex["cvar90_weighted_deprivation"], label="PPERM-DRO (Exact D≥0, c_sup=1)", color=PALETTE["PPERM_DRO"], marker="o", linewidth=2.1, markersize=5.5)
    for lam_val, tag, off in [(0, "λ=0", (4, -10)), (18000, "λ=18k", (4, 5)), (60000, "λ=60k", (4, 5)), (100000, "λ=100k", (-28, 6))]:
        pt = sub_ex[sub_ex["lambda_equity"] == lam_val]
        if not pt.empty:
            ax.annotate(tag, (pt["transport_cost"].values[0] / 1e3, pt["cvar90_weighted_deprivation"].values[0]),
                        textcoords="offset points", xytext=off, fontsize=7.0, color=PALETTE["PPERM_DRO"])
    sub_or = df_p[df_p["policy"] == "Oracle_Equity_DRO"].sort_values("lambda_equity")
    ax.plot(sub_or["transport_cost"] / 1e3, sub_or["cvar90_weighted_deprivation"], label="Oracle Equity-DRO (Non-Private)", color=PALETTE["Oracle_Equity_DRO"], marker="D", linestyle="--", linewidth=1.8, markersize=5.0)
    ax.set_xlabel("Logistics Transport Cost ($1,000s / week)")
    ax.set_ylabel("Weighted Tail Deprivation (CVaR_0.90)")
    ax.set_title("(b) Exact D≥0 Efficiency–Equity Frontier")
    ax.grid(alpha=0.25, linestyle="--")
    ax.legend(loc="upper right", fontsize=7.0, frameon=True, framealpha=0.92)

    # (c) Extended Scalability up to N = 4,000 Tracts
    ax = axes[2]
    ax.plot(df_sc["N_Tracts"], df_sc["Clarabel_sec"], color="#D55E00", marker="s", linewidth=2.1, markersize=5.8, label="Interior-Point SOCP (Clarabel)")
    ax.plot(df_sc["N_Tracts"], df_sc["PPERM_ADMM_sec"], color="#0072B2", marker="o", linewidth=2.2, markersize=5.8, label="Proposed PPERM-ADMM")
    last = df_sc.iloc[-1]
    ax.annotate(
        f"{last['Speedup']:.2f}× speedup\n({last['PPERM_ADMM_sec']:.2f}s vs. {last['Clarabel_sec']:.2f}s;\n{last['Cost_Gap_Pct']:.2f}% cost gap)",
        xy=(last["N_Tracts"], last["PPERM_ADMM_sec"]), xytext=(1900, 5.2),
        arrowprops=dict(arrowstyle="->", color="#0072B2", lw=1.2), fontsize=7.5, fontweight="bold", color="#004C8C",
    )
    ax.set_xlabel("Number of Census Tracts (N)")
    ax.set_ylabel("Solve Wall-Clock Time (seconds)")
    ax.set_title("(c) Large-Scale Runtime (up to 108,001 Vars)")
    ax.grid(alpha=0.25, linestyle="--")
    ax.legend(loc="upper left", fontsize=7.3, frameon=True, framealpha=0.92)

    plt.tight_layout()
    plt.savefig(FIG_EJOR / "fig4_stress_pareto_scalability.png", bbox_inches="tight")
    plt.close()
    print("[OK] Saved figures_ejor/fig4_stress_pareto_scalability.png")


def make_fig5_saa_wdro_and_prior_bias() -> None:
    df5 = pd.read_csv(RES_DIR / "exp5_saa_wdro_comparison.csv")
    df6 = pd.read_csv(RES_DIR / "exp6_prior_misspecification.csv")

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.85))

    # (a) Perishable Waste: PPERM-DRO vs DP-SAA vs DP-WDRO
    ax = axes[0]
    eps_vals = [0.25, 0.50, 1.0]
    x = np.arange(len(eps_vals))
    w = 0.25
    for idx, (pol, lbl) in enumerate([("DP_SAA", "DP-SAA (Empirical)"), ("DP_WDRO", "DP-WDRO (Wasserstein)"), ("PPERM_DRO", "PPERM-DRO (Proposed)")]):
        vals = [100.0 * df5[(df5["Epsilon"] == e) & (df5["Policy"] == pol)]["perishable_waste_rate"].mean() for e in eps_vals]
        ax.bar(x + (idx - 1) * w, vals, width=w, color=PALETTE[pol], label=lbl, edgecolor="#222", linewidth=0.55)
    ax.set_xticks(x)
    ax.set_xticklabels([f"ε = {e}" for e in eps_vals])
    ax.set_ylim(0, 10.6)
    ax.set_ylabel("Perishable Food Spoilage Rate (%)")
    ax.set_title("(a) Perishable Waste: SAA/WDRO vs. PPERM-DRO")
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    ax.legend(loc="upper right", fontsize=7.3, frameon=True)

    # (b) Dockside Hub Rationing: PPERM-DRO vs DP-SAA/DP-WDRO
    ax = axes[1]
    for idx, (pol, lbl) in enumerate([("DP_SAA", "DP-SAA (Empirical)"), ("DP_WDRO", "DP-WDRO (Wasserstein)"), ("PPERM_DRO", "PPERM-DRO (Proposed)")]):
        vals = [df5[(df5["Epsilon"] == e) & (df5["Policy"] == pol)]["hub_dock_rationed_cases"].mean() for e in eps_vals]
        ax.bar(x + (idx - 1) * w, vals, width=w, color=PALETTE[pol], label=lbl, edgecolor="#222", linewidth=0.55)
    ax.set_xticks(x)
    ax.set_xticklabels([f"ε = {e}" for e in eps_vals])
    ax.set_ylabel("Dockside Rationed Cases / Week")
    ax.set_title("(b) Supply Over-Commitment & Rationing")
    ax.grid(axis="y", alpha=0.25, linestyle="--")

    # (c) Prior Misspecification Robustness (-25% to +25%)
    ax = axes[2]
    biases = [-25, -15, 0, 15, 25]
    for pol, lbl, mk, ls in [
        ("No_Share_Siloed", "Siloed No-Share (Static Prior)", "s", "--"),
        ("PPERM_DRO", "PPERM-DRO (Empirical-Bayes + Deconv.)", "o", "-"),
    ]:
        vals = [df6[(df6["Prior_Bias_Pct"] == b) & (df6["Policy"] == pol)]["total_social_cost"].mean() / 1e3 for b in biases]
        ax.plot(biases, vals, color=PALETTE[pol], label=lbl, marker=mk, linestyle=ls, linewidth=2.2, markersize=6.0)
    ax.axvline(0, color="#666", linestyle=":", linewidth=1.0)
    ax.set_xticks(biases)
    ax.set_xticklabels([f"{b:+d}%" for b in biases])
    ax.set_xlabel("Systematic SRAM Prior Bias (%)")
    ax.set_ylabel("Mean Weekly Social Cost ($1,000s)")
    ax.set_title("(c) Robustness to Prior Misspecification")
    ax.grid(alpha=0.25, linestyle="--")
    ax.legend(loc="upper center", fontsize=7.3, frameon=True)

    plt.tight_layout()
    plt.savefig(FIG_EJOR / "fig5_saa_wdro_and_prior_bias.png", bbox_inches="tight")
    plt.close()
    print("[OK] Saved figures_ejor/fig5_saa_wdro_and_prior_bias.png")


if __name__ == "__main__":
    copy_clean_figures()
    make_fig3_regional_and_ablation()
    make_fig4_stress_pareto_scalability()
    make_fig5_saa_wdro_and_prior_bias()
