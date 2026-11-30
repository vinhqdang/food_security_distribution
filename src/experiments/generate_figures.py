#!/usr/bin/env python3
"""
Generate all 5 publication-grade 300-DPI figures for the IJPDLM manuscript using a unified,
colorblind-safe Okabe-Ito academic style.
"""

from __future__ import annotations

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd

FIG_DIR = Path("figures")
PROC_DIR = Path("data/processed")
RES_DIR = Path("results")

# Okabe-Ito colorblind-safe academic palette
PALETTE = {
    "PPERM_DRO": "#0072B2",                  # Deep Sapphire Blue (Proposed)
    "Oracle_Equity_DRO": "#009E73",          # Bluish Green (Non-Private Upper Bound)
    "No_Share_Siloed": "#7F7F7F",            # Neutral Slate Gray
    "Full_Vis_Utilitarian_LP": "#D55E00",    # Vermilion (Efficiency-Biased, Exposed)
    "Full_Vis_Equity_LP": "#56B4E9",         # Sky Blue (Deterministic Exposed)
    "Naive_DP_Equity_LP": "#E69F00",         # Amber Orange (Standard DP LP)
    "Naive_DP_DRO": "#CC79A7",               # Reddish Purple (Un-deconvolved DP DRO)
    "EB_DP_NoDeconv_DRO": "#8C564B",         # Chestnut (DP1+DP3 without DP2)
    "Deconvolved_Utilitarian_DRO": "#BCBD22" # Olive (DP1+DP2 without DP3)
}

LABELS = {
    "PPERM_DRO": "PPERM-DRO (Proposed, DP)",
    "Oracle_Equity_DRO": "Oracle Equity-DRO (Non-Private)",
    "No_Share_Siloed": "Siloed No-Share (Static)",
    "Full_Vis_Utilitarian_LP": "Full-Vis Utilitarian LP (Exposed)",
    "Full_Vis_Equity_LP": "Full-Vis Equity LP (Exposed)",
    "Naive_DP_Equity_LP": "Naive DP + Equity LP",
    "Naive_DP_DRO": "Naive DP + Standard DRO",
    "EB_DP_NoDeconv_DRO": "Ablation: w/o Variance Deconv. (No DP2)",
    "Deconvolved_Utilitarian_DRO": "Ablation: w/o Impedance CVaR (No DP3)",
}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
    "savefig.dpi": 300,
})


def draw_box(ax, x, y, w, h, title, body, fc="#F4F7FA", ec="#2B4C7E", title_color="#102A43", lw=1.4):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        facecolor=fc, edgecolor=ec, linewidth=lw,
    )
    ax.add_patch(box)
    ax.text(x + w / 2, y + h - 0.038, title, ha="center", va="top", fontsize=9.2, fontweight="bold", color=title_color)
    ax.text(x + w / 2, y + h / 2 - 0.018, body, ha="center", va="center", fontsize=8.0, color="#1F2933", linespacing=1.28)


def make_fig1_cimo_architecture() -> None:
    fig, ax = plt.subplots(figsize=(11.2, 5.2))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(
        0.50, 0.965,
        "Resolving the Visibility–Vulnerability–Equity (VVE) Trilemma via CIMO Design Logic (PPERM-DRO)",
        ha="center", va="top", fontsize=11.5, fontweight="bold", color="#102A43"
    )

    # Left Column: Context & VVE Trilemma
    ax.text(0.145, 0.90, "Context (C): Ecosystem Tensions", ha="center", va="center", fontsize=9.2, fontweight="bold", color="#7B241C")
    draw_box(
        ax, 0.02, 0.63, 0.25, 0.22,
        "1. Visibility–Vulnerability",
        "• Retail grocers guard store-level\n  shrinkage & margin exposure\n• Agencies/SNAP guard household\n  stigma & re-identification",
        fc="#FDEDEC", ec="#C0392B"
    )
    draw_box(
        ax, 0.02, 0.35, 0.25, 0.22,
        "2. Small-Area DP Distortion",
        "• Standard DP noise CV scales\n  inversely with tract volume\n• Rural/Q1 tracts suffer 188–300%\n  noise spikes & double-buffering",
        fc="#FEF5E7", ec="#D35400"
    )
    draw_box(
        ax, 0.02, 0.07, 0.25, 0.22,
        "3. Hidden Road Impedance",
        "• USDA 2025 SRAM road distance\n  nearly triples LILA deserts (+167%)\n• 64.6% SNAP retailer exit churn\n  starves high-impedance tracts",
        fc="#F5EEF8", ec="#8E44AD"
    )

    # Center Column: Interventions & Generative Mechanisms (DP1 - DP4)
    ax.text(0.515, 0.90, "Interventions (I) & Mechanisms (M): PPERM-DRO", ha="center", va="center", fontsize=9.2, fontweight="bold", color="#004C8C")
    draw_box(
        ax, 0.33, 0.67, 0.37, 0.18,
        "DP1: Vector Rényi-DP + Empirical-Bayes Shrinkage",
        "Joint L2 Rényi-DP reporting paired with precision-weighted\nspatial shrinkage toward public SRAM priors (Prop. 1)",
        fc="#EBF5FB", ec="#0072B2"
    )
    draw_box(
        ax, 0.33, 0.45, 0.37, 0.18,
        "DP2: Spectral Variance-Deconvolved Conic DRO",
        "Subtracts known cryptographic variance σ²_RDP from noisy\nhistory; exact Lorentz SOCP prevents double-buffering (Thm. 1)",
        fc="#EBF5FB", ec="#0072B2"
    )
    draw_box(
        ax, 0.33, 0.23, 0.37, 0.18,
        "DP3: Road-Impedance CVaR_0.90 & Nutrition Floor",
        "Weights tail deprivation by road tortuosity & retail churn;\nenforces fresh produce floor ≥ π_P to prevent dumping (Prop. 2)",
        fc="#EBF5FB", ec="#0072B2"
    )
    draw_box(
        ax, 0.33, 0.04, 0.37, 0.15,
        "DP4: Conic Operator-Splitting Solver (PPERM-ADMM)",
        "Row-simplex hub updates + closed-form Lorentz-CVaR steps;\nlicense-free 2.9× speedup at N = 2,000 census tracts",
        fc="#E8F8F5", ec="#009E73"
    )

    # Right Column: Intended Outcomes (O)
    ax.text(0.865, 0.90, "Outcomes (O): Responsiveness", ha="center", va="center", fontsize=9.2, fontweight="bold", color="#0B5345")
    draw_box(
        ax, 0.75, 0.54, 0.23, 0.31,
        "Protected Visibility",
        "• Zero raw store or household\n  data centralization\n• Rigorous (ε, δ)-DP across\n  donors & SNAP/pantry nodes\n• Beats siloed non-sharing\n  across all ε ≥ 0.25",
        fc="#E8F8F5", ec="#117A65"
    )
    draw_box(
        ax, 0.75, 0.12, 0.23, 0.35,
        "Equitable Resilience",
        "• Cuts social cost by 14.4%–26.9%\n  vs. Naive DP baselines (ε=0.5)\n• Cuts perishable spoilage\n  vs. Naive DP by 43%–49%\n• Lifts Q1 small-tract fill\n  rate by +12.9 pp",
        fc="#E8F8F5", ec="#117A65"
    )

    # Connecting Arrows
    arrow_kw = dict(arrowstyle="-|>,head_length=0.6,head_width=0.35", color="#334E68", lw=1.4)
    for y_src, y_dst in [(0.74, 0.76), (0.46, 0.54), (0.18, 0.32)]:
        ax.annotate("", xy=(0.328, y_dst), xytext=(0.272, y_src), arrowprops=arrow_kw)
    for y_top, y_bot in [(0.67, 0.63), (0.45, 0.41), (0.23, 0.19)]:
        ax.annotate("", xy=(0.515, y_bot), xytext=(0.515, y_top), arrowprops=dict(arrowstyle="-|>", color="#0072B2", lw=1.2))
    for y_src, y_dst in [(0.76, 0.70), (0.54, 0.62), (0.32, 0.34), (0.115, 0.22)]:
        ax.annotate("", xy=(0.748, y_dst), xytext=(0.702, y_src), arrowprops=arrow_kw)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_cimo_architecture.png", bbox_inches="tight")
    plt.close(fig)


def make_fig2_national_usda_audit() -> None:
    strata = pd.read_csv(PROC_DIR / "national_strata_dp_impedance_audit.csv")
    macro = json.loads((PROC_DIR / "national_macro_summary.json").read_text(encoding="utf-8"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4))

    # Panel (a): Euclidean vs Road-Network LILA prevalence across Urban & Rural Quartiles
    q_labels = ["Q1\n(Smallest)", "Q2\n(Small-Mid)", "Q3\n(Mid-Large)", "Q4\n(Largest)"]
    x = np.arange(4)
    w = 0.20

    rural = strata[strata["Urban"] == 0].sort_values("Pop_Quartile")
    urban = strata[strata["Urban"] == 1].sort_values("Pop_Quartile")

    ax1.bar(x - 1.5 * w, 100 * urban["share_lila_euclidean"], width=w, color="#A6CEE3", edgecolor="#1F78B4", label="Urban: Straight-Line (SD)")
    ax1.bar(x - 0.5 * w, 100 * urban["share_lila_driving"], width=w, color="#0072B2", edgecolor="#08306B", label="Urban: Road Network (DD)")
    ax1.bar(x + 0.5 * w, 100 * rural["share_lila_euclidean"], width=w, color="#FDBF6F", edgecolor="#E69F00", label="Rural: Straight-Line (SD)")
    ax1.bar(x + 1.5 * w, 100 * rural["share_lila_driving"], width=w, color="#D55E00", edgecolor="#7F2704", label="Rural: Road Network (DD)")

    ax1.set_xticks(x)
    ax1.set_xticklabels(q_labels)
    ax1.set_ylabel("Low-Income Low-Access (LILA 1&10) Tracts (%)")
    ax1.set_title("(a) Hidden Road-Network Food Deserts (N = 83,487 Tracts)")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.9)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.annotate(
        f"Nationwide LILA 1&10:\n2,356 (Euclidean) → 6,301 (Road)\n(+{macro['lila_1and10_tract_increase_pct']:.1f}% tracts; 49.7M low-income pop.)",
        xy=(2.85, 10.1), xytext=(1.28, 11.3),
        fontsize=7.9, fontweight="bold", color="#102A43",
        bbox=dict(boxstyle="round,pad=0.3", fc="#FFF8E7", ec="#D55E00", lw=1.0),
    )
    ax1.set_ylim(0, 13.9)

    # Panel (b): Scale-Asymmetric DP Noise Pathology across Population Quartiles
    ax2.plot(x, 100 * rural["median_dp_noise_cv"], marker="o", lw=2.2, color="#D55E00", label="Rural Median DP Noise-to-Signal (%)")
    ax2.plot(x, 100 * urban["median_dp_noise_cv"], marker="s", lw=2.2, color="#0072B2", label="Urban Median DP Noise-to-Signal (%)")
    ax2.plot(x, 100 * rural["p90_dp_noise_cv"], marker="^", lw=1.8, ls="--", color="#E69F00", label="Rural 90th-Pct DP Noise-to-Signal (%)")
    ax2.plot(x, 100 * urban["p90_dp_noise_cv"], marker="d", lw=1.8, ls=":", color="#56B4E9", label="Urban 90th-Pct DP Noise-to-Signal (%)")

    ax2.set_xticks(x)
    ax2.set_xticklabels(q_labels)
    ax2.set_ylabel("Relative DP Noise CV at ε = 0.5 (% of SNAP HH)")
    ax2.set_title("(b) Scale-Asymmetric Differential Privacy Distortion")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=7.9)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.set_ylim(0, 325)
    ax2.annotate(
        "Small-Tract Noise Blow-Up:\n90th-pct noise hits 188–300%\nin Q1 tracts vs. 86–103% in Q4",
        xy=(0.05, 188), xytext=(0.45, 185),
        arrowprops=dict(arrowstyle="->", color="#7F2704", lw=1.1),
        fontsize=7.9, color="#102A43",
        bbox=dict(boxstyle="round,pad=0.3", fc="#FDEDEC", ec="#C0392B", lw=0.9),
    )

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_national_usda_audit.png", bbox_inches="tight")
    plt.close(fig)


def make_fig3_privacy_frontier() -> None:
    from matplotlib.ticker import NullFormatter, FixedLocator
    df = pd.read_csv(RES_DIR / "exp2_privacy_frontier.csv")
    eps_vals = sorted(df["epsilon_dp"].unique())

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.2))

    silo_cost = df[df["policy"] == "No_Share_Siloed"]["total_social_cost"].mean() / 1000.0
    orac_cost = df[df["policy"] == "Oracle_Equity_DRO"]["total_social_cost"].mean() / 1000.0
    silo_waste = 100.0 * df[df["policy"] == "No_Share_Siloed"]["perishable_waste_rate"].mean()
    orac_waste = 100.0 * df[df["policy"] == "Oracle_Equity_DRO"]["perishable_waste_rate"].mean()
    silo_small = 100.0 * df[df["policy"] == "No_Share_Siloed"]["small_tract_fill_rate"].mean()
    orac_small = 100.0 * df[df["policy"] == "Oracle_Equity_DRO"]["small_tract_fill_rate"].mean()

    curve_pols = [
        ("PPERM_DRO", "o", "-", 2.5),
        ("EB_DP_NoDeconv_DRO", "d", "-.", 1.9),
        ("Naive_DP_Equity_LP", "s", "--", 2.0),
        ("Naive_DP_DRO", "^", ":", 2.0),
    ]

    # Panel (a): Total Social Cost
    ax = axes[0]
    ax.axhline(silo_cost, color=PALETTE["No_Share_Siloed"], ls="--", lw=1.5, label="Siloed No-Share (ε = 0)")
    ax.axhline(orac_cost, color=PALETTE["Oracle_Equity_DRO"], ls="-.", lw=1.5, label="Oracle Equity-DRO (ε = ∞)")
    for pol, mk, ls, lw in curve_pols:
        sub = df[df["policy"] == pol].sort_values("epsilon_dp")
        ax.plot(sub["epsilon_dp"], sub["total_social_cost"] / 1000.0, marker=mk, ls=ls, lw=lw, color=PALETTE[pol], label=LABELS[pol])
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator(eps_vals))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xticklabels([str(e) for e in eps_vals])
    ax.set_xlabel("Privacy Budget ε (log scale; stricter ←)")
    ax.set_ylabel("Mean Weekly Social Cost ($1,000s)")
    ax.set_title("(a) Ecosystem Social Cost vs. Privacy ε")
    ax.grid(True, linestyle="--", alpha=0.35)

    # Panel (b): Perishable Spoilage Rate
    ax = axes[1]
    ax.axhline(silo_waste, color=PALETTE["No_Share_Siloed"], ls="--", lw=1.5)
    ax.axhline(orac_waste, color=PALETTE["Oracle_Equity_DRO"], ls="-.", lw=1.5)
    for pol, mk, ls, lw in curve_pols:
        sub = df[df["policy"] == pol].sort_values("epsilon_dp")
        ax.plot(sub["epsilon_dp"], 100.0 * sub["perishable_waste_rate"], marker=mk, ls=ls, lw=lw, color=PALETTE[pol])
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator(eps_vals))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xticklabels([str(e) for e in eps_vals])
    ax.set_xlabel("Privacy Budget ε (log scale; stricter ←)")
    ax.set_ylabel("Perishable Spoilage / Waste Rate (%)")
    ax.set_title("(b) Perishable Waste (Double-Buffering)")
    ax.grid(True, linestyle="--", alpha=0.35)

    # Panel (c): Small-Tract Fill Rate
    ax = axes[2]
    ax.axhline(silo_small, color=PALETTE["No_Share_Siloed"], ls="--", lw=1.5)
    ax.axhline(orac_small, color=PALETTE["Oracle_Equity_DRO"], ls="-.", lw=1.5)
    for pol, mk, ls, lw in curve_pols:
        sub = df[df["policy"] == pol].sort_values("epsilon_dp")
        ax.plot(sub["epsilon_dp"], 100.0 * sub["small_tract_fill_rate"], marker=mk, ls=ls, lw=lw, color=PALETTE[pol])
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator(eps_vals))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xticklabels([str(e) for e in eps_vals])
    ax.set_xlabel("Privacy Budget ε (log scale; stricter ←)")
    ax.set_ylabel("Q1 Small-Tract Fill Rate (%)")
    ax.set_title("(c) Small-Population Tract Protection")
    ax.grid(True, linestyle="--", alpha=0.35)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.09), ncol=3, frameon=True)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_privacy_utility_equity_frontier.png", bbox_inches="tight")
    plt.close(fig)


def make_fig4_regional_ablation_and_equity() -> None:
    reg_df = pd.read_csv(RES_DIR / "exp1_regional_summary.csv")
    pool_df = pd.read_csv(RES_DIR / "exp1_pooled_summary.csv").set_index("policy")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.5))

    # Panel (a): Road-Network Food Desert Fill Rate across 4 Regions
    reg_order = ["Baltimore_Urban_MD", "SE_Texas_Gulf_TX", "Mississippi_Delta_MS", "Appalachia_Coalfield_KY"]
    reg_short = ["Baltimore\nUrban (MD)", "SE Texas\nGulf (TX)", "Mississippi\nDelta (MS)", "Appalachia\nCoalfield (KY)"]
    pol_show = ["No_Share_Siloed", "Full_Vis_Utilitarian_LP", "Naive_DP_Equity_LP", "PPERM_DRO", "Oracle_Equity_DRO"]

    x = np.arange(len(reg_order))
    w = 0.155
    for idx, pol in enumerate(pol_show):
        vals = [
            100.0 * float(reg_df[(reg_df["region_id"] == r) & (reg_df["policy"] == pol)]["road_desert_fill_rate"].iloc[0])
            for r in reg_order
        ]
        ax1.bar(x + (idx - 2) * w, vals, width=w, color=PALETTE[pol], edgecolor="#1F2933", lw=0.6, label=LABELS[pol])

    ax1.set_xticks(x)
    ax1.set_xticklabels(reg_short)
    ax1.set_ylim(50, 95)
    ax1.set_ylabel("Road-Network Food Desert Fill Rate (%)")
    ax1.set_title("(a) Road-Network Food Desert Service Across 4 Archetypes (ε = 0.5)")
    ax1.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.8)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel (b): Stepwise CIMO Component Ablation (Pooled across 192 Ecosystem-Weeks)
    ablation_order = [
        "Naive_DP_DRO",
        "EB_DP_NoDeconv_DRO",
        "Deconvolved_Utilitarian_DRO",
        "PPERM_DRO",
        "Oracle_Equity_DRO",
    ]
    ablation_names = [
        "Baseline:\nNaive DP-DRO",
        "+DP1 Only:\nRényi+EB\n(No Deconv.)",
        "+DP1 & DP2:\nDeconv. DRO\n(No Equity)",
        "Full Artifact:\nPPERM-DRO\n(DP1+DP2+DP3)",
        "Upper Bound:\nOracle DRO\n(Non-Private)",
    ]
    costs = [pool_df.loc[p, "total_social_cost"] / 1000.0 for p in ablation_order]
    cvars = [pool_df.loc[p, "cvar90_weighted_deprivation"] for p in ablation_order]

    xa = np.arange(len(ablation_order))
    bars = ax2.bar(xa - 0.17, costs, width=0.34, color=[PALETTE[p] for p in ablation_order], edgecolor="#1F2933", lw=0.8, label="Total Social Cost ($1,000s)")
    ax2.set_ylabel("Mean Weekly Social Cost ($1,000s)", color="#102A43")
    ax2.set_xticks(xa)
    ax2.set_xticklabels(ablation_names, fontsize=7.9)
    ax2.set_title("(b) Stepwise CIMO Design Proposition Ablation")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.plot(xa + 0.12, cvars, marker="D", lw=2.2, color="#C0392B", label="Impedance-Weighted Tail CVaR_0.90")
    ax2_r.set_ylabel("Weighted Tail Deprivation (CVaR_0.90, lower = fairer)", color="#C0392B")
    ax2_r.tick_params(axis="y", labelcolor="#C0392B")

    for b in bars:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 2.5, f"${b.get_height():.0f}k", ha="center", va="bottom", fontsize=7.6, fontweight="bold")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_regional_ablation_and_equity.png", bbox_inches="tight")
    plt.close(fig)


def make_fig5_shock_pareto_and_scalability() -> None:
    df_sev = pd.read_csv(RES_DIR / "exp3a_shock_severity.csv")
    df_par = pd.read_csv(RES_DIR / "exp3b_equity_pareto.csv")
    df_sca = pd.read_csv(RES_DIR / "exp4_scalability.csv")

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.4, 4.2))

    # Panel (a): Shock Severity Sweep
    for pol, mk, ls in [
        ("Naive_DP_DRO", "^", ":"),
        ("Naive_DP_Equity_LP", "s", "--"),
        ("No_Share_Siloed", "v", "--"),
        ("PPERM_DRO", "o", "-"),
        ("Oracle_Equity_DRO", "P", "-."),
    ]:
        sub = df_sev[df_sev["policy"] == pol].sort_values("shock_severity")
        ax1.plot(sub["shock_severity"], sub["cvar90_weighted_deprivation"], marker=mk, ls=ls, lw=2.1, color=PALETTE[pol], label=LABELS[pol])
    ax1.set_xlabel("Compound Disruption Severity Multiplier")
    ax1.set_ylabel("Weighted Tail Deprivation (CVaR_0.90)")
    ax1.set_title("(a) Resilience Under Escalating Shocks")
    ax1.legend(loc="upper left", fontsize=7.3, frameon=True)
    ax1.grid(True, linestyle="--", alpha=0.35)

    # Panel (b): Efficiency-Equity Pareto Frontier
    for pol, mk, ls in [("PPERM_DRO", "o", "-"), ("Oracle_Equity_DRO", "s", "-.")]:
        sub = df_par[df_par["policy"] == pol].sort_values("lambda_equity")
        ax2.plot(sub["transport_cost"] / 1000.0, sub["cvar90_weighted_deprivation"], marker=mk, ls=ls, lw=2.2, color=PALETTE[pol], label=LABELS[pol])
        for _, r in sub.iterrows():
            if r["lambda_equity"] in (0.0, 18000.0, 60000.0):
                lbl = f"λ={int(r['lambda_equity']/1000)}k"
                ax2.annotate(lbl, (r["transport_cost"] / 1000.0, r["cvar90_weighted_deprivation"]), textcoords="offset points", xytext=(5, 4), fontsize=7.4)
    ax2.set_xlabel("Logistics Transport Cost ($1,000s / week)")
    ax2.set_ylabel("Weighted Tail Deprivation (CVaR_0.90)")
    ax2.set_title("(b) Price of Privacy-Preserving Fairness")
    ax2.legend(loc="upper right", fontsize=7.8, frameon=True)
    ax2.grid(True, linestyle="--", alpha=0.35)

    # Panel (c): State-Wide Scalability (`Clarabel` SOCP vs `PPERM-ADMM`)
    ax3.plot(df_sca["n_tracts"], df_sca["clarabel_socp_sec"], marker="s", lw=2.2, color="#D55E00", label="Interior-Point SOCP (Clarabel)")
    ax3.plot(df_sca["n_tracts"], df_sca["pperm_admm_sec"], marker="o", lw=2.2, color="#0072B2", label="PPERM-ADMM Operator Splitting (DP4)")
    ax3.set_xlabel("Number of Census Tracts (N)")
    ax3.set_ylabel("Solve Wall-Clock Time (seconds)")
    ax3.set_title("(c) State-Wide Scalability (Gap < 1.5%, N ≥ 500)")
    ax3.legend(loc="upper left", fontsize=7.8, frameon=True)
    ax3.grid(True, linestyle="--", alpha=0.35)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig5_shock_pareto_and_scalability.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    make_fig1_cimo_architecture()
    make_fig2_national_usda_audit()
    make_fig3_privacy_frontier()
    make_fig4_regional_ablation_and_equity()
    make_fig5_shock_pareto_and_scalability()
    print("Generated all 5 publication figures in figures/.")


if __name__ == "__main__":
    main()
