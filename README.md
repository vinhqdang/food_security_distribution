# Nonnegative-Support Deconvolved DRO and a Constrained Semismooth Newton Augmented Lagrangian Algorithm for Privacy-Aware Food-Bank Allocation (`PPERM-DRO` & `PPERM-SSNAL`)

**Target Journal:** *Computers & Operations Research* (COR, Elsevier)  
**Author:** Quang-Vinh Dang, British University Vietnam, Hung Yen, Vietnam (`vinh.dq4@buv.edu.vn`, ORCID: [0000-0002-3877-8024](https://orcid.org/0000-0002-3877-8024))  
**Release Tag:** `COR-submission-v1.0`  
**License:** Eclipse Public License v2.0 (see [`LICENSE`](LICENSE))

### Quick COR Submission Downloads (`manuscript_cor/`)
- **Main Manuscript PDF (Elsevier `elsarticle` Format, 50 pp., Linearized `PDF-1.4`):** [Download COR_Manuscript.pdf](https://raw.githubusercontent.com/vinhqdang/food_security_distribution/main/manuscript_cor/COR_Manuscript.pdf) · [View on GitHub](manuscript_cor/COR_Manuscript.pdf)
- **COR Cover Letter (`.pdf`):** [Download COR_Cover_Letter.pdf](https://raw.githubusercontent.com/vinhqdang/food_security_distribution/main/manuscript_cor/COR_Cover_Letter.pdf)
- **COR Highlights (`.txt`, 5 bullets $\le 85$ chars):** [View COR_Highlights.txt](manuscript_cor/COR_Highlights.txt)
- **Complete 1-Click Editorial Manager Submission ZIP (PDFs + Highlights + Full LaTeX/BibTeX + 6 300-DPI Figures):** [Download COR_EditorialManager_Submission_Package.zip](https://raw.githubusercontent.com/vinhqdang/food_security_distribution/main/manuscript_cor/COR_EditorialManager_Submission_Package.zip)

---

## Overview

This repository contains the complete data-processing pipelines, mathematical optimization models, constrained second-order Semismooth Newton Augmented Lagrangian solver (`PPERM-SSNAL`), computational benchmarks, and figure scripts for **`PPERM-DRO`** and **`PPERM-SSNAL`**.

The folder [`flood_relief/`](flood_relief/) is separate work, not part of the food-bank papers above. It studies food distribution in a flood by truck and drone, with the model, proofs, plans and results in [`flood_relief/MODEL.md`](flood_relief/MODEL.md), and its scripts and results in `flood_relief/src/` and `flood_relief/results/`.

Key methodological and computational components:
1. **$m$-Invariant Rényi-DP Accounting & Store-Level Clipped-Deviation Donor DP:** Weekly event-level $(\varepsilon, \delta)$-DP composition across $m = 3$ sub-weekly updates, with explicit store-level $L_2$-clipped surplus deviations ($C_{\text{dev}} = 15.0$, $\Delta_{\text{sup}} = 30.0$ cases) around public contractual baselines across 405 commercial retail donors.
2. **Known-Noise Variance Deconvolution & One-Sided Cantelli Hub Capacity ($c_{\text{sup}} = 1.0$):** Separates known exogenous DP variance from latent demand/supply volatility via a single shared predictive-moment estimator (`compute_predictive_moments` in `src/models/pperm_dro.py`).
3. **Lifted Nonnegative-Support ($D \ge 0$) Lorentz SOCP with Road-Impedance $\mathrm{CVaR}_{0.90}$ Governance:** Embeds tract-level road-network driving impedance (`DD_SRAM` vs. `SD_SRAM`) and 20-year `STARS` retail exit churn across 84,119 audited US Census tracts, coupled with an adaptive effective perishable nutrition floor $\underline{\pi}_{P,t}^{\text{eff}}$.
4. **Constrained Semismooth Newton Augmented Lagrangian (`PPERM-SSNAL`):** Pure-NumPy second-order solver exploiting an $H \times H$ dual-hub complementarity SSN reduction (Proposition 6) and an $O(N)$ nonsymmetric arrowhead Schur-complement solve proved nonsingular for every symmetric Clarke projection Jacobian $\mathbf{0}_2 \preceq \mathbf{J}_{\Pi,i} \preceq \mathbf{I}_2$ (Theorem 2), scaling up to $N = 8{,}000$ census tracts (296,001 lifted SOCP variables).

---

## Main Benchmark Summary ($K = 40$ Independent Clusters; 640 Ecosystem-Weeks; Lifted $D \ge 0$ SOCP, $C_{\text{dev}} = 15$, $c_{\text{sup}} = 1.0$, $\varepsilon = 0.5$)

| Policy | Social Cost (\$) | Agg. Fill (%) | Perish. Waste (%) | Tail $\mathrm{CVaR}_{0.90}$ | Q1 Fill (%) | Atkinson ($A_{1.5}$) | Marg./Joint Hub Feas. (%) | Rationed (cases/wk) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `No_Share_Siloed` ($\varepsilon = 0$) | 156,828 | 75.97 | 6.79 | 0.570 | 79.67 | 0.0192 | 48.6 / 1.1 | 834.8 |
| `Naive_DP_Equity_LP` ($\varepsilon = 0.5$) | 187,524 | 70.57 | 13.46 | 1.074 | 64.44 | 0.1895 | 51.9 / 2.2 | 758.6 |
| `Naive_DP_DRO` ($D \ge 0$, $\varepsilon = 0.5$) | 241,669 | 57.46 | 10.91 | 1.379 | 32.18 | 0.9775 | 96.8 / 81.2 | 26.9 |
| `EB_DP_NoDeconv_DRO` ($D \ge 0$) | 214,087 | 61.77 | 4.34 | 1.300 | 27.11 | 0.9431 | 98.7 / 91.4 | 14.0 |
| **`PPERM_DRO` ($D \ge 0$, $\lambda_{\text{eq}} = 18\text{k}$)** | **166,782** | **72.91** | **4.66** | **0.702** | **73.74** | **0.1987** | **84.7 / 33.6** | **136.3** |
| **`PPERM_DRO` ($D \ge 0$, $\lambda_{\text{eq}} = 100\text{k}$)** | **168,602** | **72.64** | **5.17** | **0.608** | **78.25** | **0.0320** | **84.7 / 33.6** | **136.3** |
| `Oracle_Equity_DRO` ($D \ge 0$, $\varepsilon = \infty$) | 121,915 | 82.08 | 3.59 | 0.425 | 83.35 | 0.0082 | 100.0 / 100.0 | 0.0 |

---

## Software Environment & COR Replication Mapping

Tested on Linux (Ubuntu 24.04) with Python 3.12 (`numpy`, `scipy`, `pandas`, `cvxpy`, `clarabel`, `scs`, `matplotlib`). Install dependencies via:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

### Exact Manuscript-to-Script Replication Table

| COR Manuscript Results | Primary Reproduction Script | Archived Output CSV(s) |
| :--- | :--- | :--- |
| **Tables 2–4, Fig. 1** (Nationwide USDA `SRAM`/`STARS` audit & 4 regional benchmarks) | `src/data/download_data.py` & `src/data/build_empirical_benchmarks.py` | `data/processed/regions/*.csv` |
| **Tables 5–7, Table 8 (Panels A–B), Table 9B, Figs. 2–3** (40-cluster 11-policy benchmark, Regime-II fixed cohort, exact $D \ge 0$ privacy frontier & regional crossover, 4-region Pareto) | `src/experiments/run_cor_round7_donor_dp_aligned.py` | `results/exp1_theory_aligned_640.csv`, `results/exp1_theory_aligned_stats.csv`, `results/exp1_regime_theory_aligned.csv`, `results/exp1_cohort_theory_aligned.csv`, `results/exp2_privacy_theory_aligned.csv`, `results/exp3_pareto_theory_aligned.csv` |
| **Table 9A, Table 11 (Panels A–D), Adaptive Floor Audit, Figs. 4 & 6c** (Compound shock stress test, $C_{\text{dev}} \in \{10, 15, 25, 40\}$ clipping calibration, single-source $M=16$ calibration, $\pm 25\%$ prior bias, 9-regime sensitivity, 640-week adaptive floor audit) | `src/experiments/run_cor_round8_clipping_and_sync.py` | `results/cor_round8_shock_stress.csv`, `results/cor_round8_clipping_calibration.csv`, `results/cor_round8_finite_sample_cal.csv`, `results/cor_round8_prior_bias.csv`, `results/cor_param_sensitivity.csv`, `results/cor_round9_adaptive_floor_audit.csv` |
| **Table 10 (Panels A–C), Figs. 5 & 6a–b** ($N = 8{,}000$ scalability vs. `Clarabel`/`SCS`, 4-way algorithmic ablation, 3-rep timing decomposition, matched-KKT trace) | `src/experiments/run_ssnal_benchmark.py`, `src/experiments/run_cor_final_validation.py`, `src/experiments/run_cor_audit_experiments.py` | `results/ssnal_scalability_8000.csv`, `results/cor_final_validation_*.csv`, `results/cor_scalability_8000.csv`, `results/cor_runtime_to_gap.csv` |

### Running the Full COR Computational Pipeline

```bash
# 1. Main 40-cluster 11-policy benchmark, Regime-II audit, privacy frontier & 4-region Pareto
PYTHONPATH=. .venv/bin/python src/experiments/run_cor_round7_donor_dp_aligned.py

# 2. Clipping calibration, single-source M=16 diagnostics, prior bias, 9-regime sensitivity, shock stress & adaptive floor audit
PYTHONPATH=. .venv/bin/python src/experiments/run_cor_round8_clipping_and_sync.py

# 3. Large-scale solver benchmarks (N up to 8,000), 4-way ablation & matched-KKT validation
PYTHONPATH=. .venv/bin/python src/experiments/run_ssnal_benchmark.py
PYTHONPATH=. .venv/bin/python src/experiments/run_cor_final_validation.py

# 4. Compile COR_Manuscript.pdf and COR_Cover_Letter.pdf
cd manuscript_cor && pdflatex COR_Manuscript.tex && bibtex COR_Manuscript && pdflatex COR_Manuscript.tex && pdflatex COR_Manuscript.tex
```

---

## Repository Structure

```text
food_security_distribution/
├── LICENSE                                    # Eclipse Public License v2.0
├── README.md                                  # COR replication guide & mapping table
├── requirements.txt                           # Python dependencies
├── data/processed/                            # Curated nationwide audit & 4 US regional benchmarks
├── results/                                   # Archived CSV outputs for Tables 5–11
├── figures_ejor/                              # All 6 publication-grade 300-DPI PNG figures
├── manuscript_cor/                            # Official COR submission package (PDF, LaTeX, BibTeX, Highlights, Cover Letter, ZIP)
└── src/
    ├── data/                                  # USDA SRAM / STARS / Census data fetch & benchmark builders
    ├── models/
    │   ├── pperm_dro.py                       # Unified PPERM-DRO SOCP, store-clipped donor DP, compute_predictive_moments(), ADMM
    │   └── pperm_ssnal.py                     # Constrained PPERM-SSNAL solver (Prop. 6 & Thm. 2)
    └── experiments/                           # COR computational suites & figure generators
```