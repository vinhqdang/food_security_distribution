# Deconvolved Distributionally Robust Optimization for Equitable Food-Bank Allocation under Differential Privacy (`PPERM-DRO` & `PPERM-ADMM`)

**Target Journal:** *INFORMS Journal on Computing* (IJOC — Area: *Computational Modeling & Applications*)  
**Author:** Quang-Vinh Dang, British University Vietnam, Hung Yen, Vietnam (`vinh.dq4@buv.edu.vn`, ORCID: [0000-0002-3877-8024](https://orcid.org/0000-0002-3877-8024))  
**License:** Eclipse Public License v2.0 (see [`LICENSE`](LICENSE))

### Quick IJOC Manuscript Downloads (`manuscript_ijoc/`)
- **Main Manuscript PDF (IJOC Format: $\le 25$ pages, 12pt, 1.5-spaced, 1-in margins, Linearized `PDF-1.4`):** [Download IJOC_Manuscript.pdf](https://raw.githubusercontent.com/vinhqdang/food_security_distribution/main/manuscript_ijoc/IJOC_Manuscript.pdf) · [View on GitHub](manuscript_ijoc/IJOC_Manuscript.pdf)
- **Online Supplement / Electronic Companion PDF ($\le 10$ pages — Full Proofs & Parameter Calibrations):** [Download IJOC_Online_Supplement.pdf](https://raw.githubusercontent.com/vinhqdang/food_security_distribution/main/manuscript_ijoc/IJOC_Online_Supplement.pdf) · [View on GitHub](manuscript_ijoc/IJOC_Online_Supplement.pdf)
- **Complete 1-Click ScholarOne Submission ZIP (Main PDF + Online Supplement PDF + Cover Letter + Full LaTeX/BibTeX/300-DPI Figure Archive):** [Download IJOC_ScholarOne_Submission_Package.zip](https://raw.githubusercontent.com/vinhqdang/food_security_distribution/main/manuscript_ijoc/IJOC_ScholarOne_Submission_Package.zip)
- **IJOC Cover Letter (`.docx`):** [Download IJOC_Cover_Letter.docx](https://raw.githubusercontent.com/vinhqdang/food_security_distribution/main/manuscript_ijoc/IJOC_Cover_Letter.docx)

---

## Overview

This repository provides the complete data-processing pipelines, mathematical optimization models, license-free operator-splitting solver, computational benchmarks, and publication figure generators for **`PPERM-DRO`** (*Privacy-Preserving Equitable Responsiveness Mechanism via Deconvolved Distributionally Robust Optimization*) and **`PPERM-ADMM`**.

Key methodological and computational components:
1. **Valid $m$-Invariant R\'enyi-DP Accounting & Empirical-Bayes Precision Shrinkage:** Ensures rigorous weekly $(\varepsilon, \delta)$-DP composition across $m$ sub-weekly sensing updates with positivity-preserving post-processing.
2. **Known-Noise Variance Deconvolution & One-Sided Cantelli Hub Duality:** Separates known exogenous DP variance from latent physical demand and donor-supply volatility to prevent double-buffered perishable spoilage.
3. **Compact Lorentz Second-Order Cone Program (SOCP) with Road-Impedance $\mathrm{CVaR}_{0.90}$ Governance:** Embeds tract-level road-network driving impedance (`DD_SRAM` vs. `SD_SRAM`) and 20-year `STARS` retail exit churn across 84,119 audited US Census tracts.
4. **License-Free Inexact Proximal Consensus ADMM (`PPERM-ADMM`):** Pure-NumPy solver achieving $O(HN \log N + J_r N)$ per-iteration complexity and $O(1/K)$ ergodic convergence under summable inner KKT residuals, scaling up to $N = 4{,}000$ census tracts (108,001 conic variables).

---

## Key Computational Findings ($K = 40$ Independent Region-Seed Clusters; 640 Ecosystem-Weeks; Identical $(\varepsilon = 0.5, \delta = 10^{-5})$-DP Release)

| Policy | Raw Data Exposed? | Mean Weekly Social Cost (\$) | Aggregate Fill Rate (%) | Perishable Waste (%) | Weighted Tail $\text{CVaR}_{0.90}$ | Road-Desert Fill Rate (%) | Q1 Small-Tract Fill Rate (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `No_Share_Siloed` ($\varepsilon = 0$) | No | 162,953 | 75.20 | 6.74 | 0.582 | 78.52 | 78.92 |
| `Full_Vis_Utilitarian_LP` ($\varepsilon = \infty$) | Yes | 144,607 | 78.61 | 6.73 | 1.198 | 74.52 | 79.89 |
| `Naive_DP_Equity_LP` ($\varepsilon = 0.5$) | No | 189,331 | 71.28 | 14.79 | 1.065 | 73.56 | 64.65 |
| `Naive_DP_DRO` ($\varepsilon = 0.5$) | No | 227,512 | 63.45 | 19.61 | 1.239 | 65.28 | 66.64 |
| `EB_DP_NoDeconv_DRO` ($\varepsilon = 0.5$) | No | 182,595 | 70.92 | 7.75 | 0.720 | 77.12 | 75.76 |
| `Deconvolved_Utilitarian_DRO` ($\varepsilon = 0.5$) | No | 154,856 | 76.30 | 6.38 | 0.777 | 78.51 | 72.93 |
| **`PPERM_DRO` (Proposed, $\varepsilon = 0.5$)** | **No** | **154,936** | **76.27** | **6.39** | **0.578** | **80.97** | **81.00** |
| `Oracle_Equity_DRO` ($\varepsilon = \infty$) | Yes | 126,782 | 81.64 | 3.67 | 0.430 | 86.32 | 82.80 |

---

## Software Environment & Step-by-Step Replication

Tested on Linux (Ubuntu 24.04) with Python 3.12. Install all required packages via:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

### 1. Data Provenance & Benchmark Construction
All spatial inputs derive from publicly available US federal datasets:
- **2025 USDA ERS SNAP-authorized Retailer Access Map (`SRAM`)**: 84,119 US 2020 Census tracts (straight-line `SD_SRAM` vs. road-network `DD_SRAM` driving distances).
- **2005–2025 USDA FNA `STARS` Historical SNAP Retailer Locator**: 703,441 longitudinal retailer authorization records.
- **2020 US Census Tract Gazetteer**: Tract centroid coordinates and land areas.

Curated processed regional benchmark files are included in `data/processed/`. To re-fetch raw federal data and rebuild the benchmarks from scratch:

```bash
PYTHONPATH=. .venv/bin/python src/data/download_data.py
PYTHONPATH=. .venv/bin/python src/data/build_empirical_benchmarks.py
```

### 2. Reproducing All Six Computational Experimental Suites
```bash
# Experiments 1–4: 40-cluster multi-region comparison, privacy frontier, shock/Pareto sweeps, scalability
PYTHONPATH=. .venv/bin/python src/experiments/run_all_experiments.py

# Experiments 5–6: Naively centered DP-SAA/DP-WDRO benchmark, prior misspecification, N=4,000 scalability
PYTHONPATH=. .venv/bin/python src/experiments/run_ejor_extensions.py
```

### 3. Reproducing All 5 Publication Figures & Compiling the IJOC Manuscript Package
```bash
# Regenerate all 5 300-DPI figures in figures_ejor/
PYTHONPATH=. .venv/bin/python src/experiments/generate_ejor_figures.py

# Compile IJOC_Manuscript.pdf, IJOC_Online_Supplement.pdf, IJOC_Cover_Letter.docx, and ZIP bundle
PYTHONPATH=. .venv/bin/python src/manuscript/build_ijoc_package.py
```

---

## Repository Structure

```text
food_security_distribution/
├── AUTHORS                                    # IJOC-compliant author metadata
├── LICENSE                                    # Eclipse Public License v2.0
├── README.md                                  # Replication guide & overview
├── requirements.txt                           # Python dependencies
├── data/processed/                            # Curated nationwide audit & 4 US regional benchmarks
├── results/                                   # Aggregated CSV outputs & cluster-bootstrap statistical tests
├── figures_ejor/                              # 5 publication-grade 300-DPI PNG figures
├── manuscript_ijoc/                           # Official IJOC submission package (Main <= 25p + EC <= 10p)
├── manuscript_ejor/                           # Archival EJOR elsarticle submission package
└── src/
    ├── data/                                  # USDA SRAM / STARS / Census data fetch & benchmark builders
    ├── models/pperm_dro.py                    # PPERM-DRO SOCP (Clarabel), PPERM-ADMM, and all baselines
    ├── experiments/                           # All 6 experimental suites & publication figure scripts
    └── manuscript/build_ijoc_package.py       # Automated IJOC PDF, Online Supplement, Cover Letter & ZIP builder
```