# Converting Protected Visibility into Equitable Responsiveness: Privacy-Preserving Food Security Distribution (`PPERM-DRO`)

**Target Journal:** *International Journal of Physical Distribution & Logistics Management* (IJPDLM, Emerald Publishing)  
**Article Type:** Regular Research Paper ($\le 10,000$ words including 280 words per figure/table; Harvard reference style; Microsoft Word `.docx` + Linearized `PDF-1.4` + Markdown source)

### Quick Manuscript Downloads (100% Emerald & IJPDLM Author Guidelines Compliant)
- **Preprint PDF (16 pages, inline figures & tables, with author block):** [Download PDF](https://raw.githubusercontent.com/vinhqdang/food_security_distribution/main/manuscript/IJPDLM_Manuscript_Preprint.pdf) · [View on GitHub](manuscript/IJPDLM_Manuscript_Preprint.pdf)
- **Blinded Review PDF (16 pages, double-anonymous):** [Download PDF](https://raw.githubusercontent.com/vinhqdang/food_security_distribution/main/manuscript/IJPDLM_Manuscript_Blinded.pdf) · [View on GitHub](manuscript/IJPDLM_Manuscript_Blinded.pdf)
- **ScholarOne Word Submission Suite (`.docx` + 300-DPI `.jpeg`/`.tif`):**
  - [Main Blinded Manuscript (`IJPDLM_Manuscript_Blinded.docx`)](https://raw.githubusercontent.com/vinhqdang/food_security_distribution/main/manuscript/IJPDLM_Manuscript_Blinded.docx)
  - [Separate Roman-Numeral Tables (`IJPDLM_Tables.docx`)](https://raw.githubusercontent.com/vinhqdang/food_security_distribution/main/manuscript/IJPDLM_Tables.docx)
  - [Separate Figures Document (`IJPDLM_Figures.docx`)](https://raw.githubusercontent.com/vinhqdang/food_security_distribution/main/manuscript/IJPDLM_Figures.docx) · [300-DPI `.jpeg` & `.tif` Figures](manuscript/submission_figures)
  - [Separate Author Title Page (`IJPDLM_Title_Page.docx`)](https://raw.githubusercontent.com/vinhqdang/food_security_distribution/main/manuscript/IJPDLM_Title_Page.docx)
  - [Separate Acknowledgements, Ethics & Biography (`IJPDLM_Acknowledgements_and_Declarations.docx`)](https://raw.githubusercontent.com/vinhqdang/food_security_distribution/main/manuscript/IJPDLM_Acknowledgements_and_Declarations.docx)
  - [Anonymized Supplementary Proofs (`IJPDLM_Supplementary_Appendix_S1.docx`)](https://raw.githubusercontent.com/vinhqdang/food_security_distribution/main/manuscript/IJPDLM_Supplementary_Appendix_S1.docx)
- **Markdown Source:** [manuscript/IJPDLM_Manuscript.md](manuscript/IJPDLM_Manuscript.md)

---

## Overview

Digital food-security platforms increasingly link commercial grocery retailers, public nutrition assistance networks (USDA SNAP / TEFAP), regional food banks, and neighborhood pantries. While real-time data sharing enables responsive allocation, it creates a structural **Visibility–Vulnerability–Equity (VVE) Trilemma**:
1. **Visibility vs. Vulnerability:** Commercial grocers guard store-level shrinkage/margin data, while agencies protect vulnerable households from surveillance and stigma.
2. **Scale-Asymmetric Differential Privacy Distortion:** Standard differential privacy (DP) noise scales inversely with tract volume, causing 188%–300% noise-to-signal spikes in smallest-quartile (Q1) census tracts and triggering severe "double-buffering" perishable food spoilage.
3. **Hidden Road-Network Travel Impedance:** Across all **84,119 US 2020 Census tracts** in the July 2026 USDA SNAP-authorized Retailer Access Map (`SRAM`) merged with **703,441 historical SNAP retailers (2005–2025)**, road-network driving distances nearly triple low-income, low-access (`LILA 1&10`) food deserts (+167.4%, from 2,356 Euclidean tracts to 6,301 road-network tracts; 49.67M low-income residents), compounded by a **64.59% 20-year SNAP retailer exit rate**.

Grounded in the **Responsiveness View** and **Design Science Research (CIMO logic)**, this repository implements and empirically evaluates **`PPERM-DRO`** (*Privacy-Preserving Equitable Responsiveness Mechanism via Deconvolved Distributionally Robust Optimization*) and **`PPERM-ADMM`** (a license-free pure-NumPy conic operator-splitting solver).

---

## Key Empirical Findings ($n = 192$ Paired Ecosystem-Weeks Across 4 US Archetypes, $\varepsilon = 0.5$)

| Policy | Raw Data Exposed? | Mean Weekly Social Cost (\$) | Aggregate Fill Rate (%) | Perishable Waste (%) | Weighted Tail $\text{CVaR}_{0.90}$ | Road-Desert Fill Rate (%) | Q1 Small-Tract Fill Rate (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `No_Share_Siloed` ($\varepsilon = 0$) | No | 162,493 | 75.52 | 7.02 | 0.576 | 78.54 | 79.28 |
| `Full_Vis_Utilitarian_LP` ($\varepsilon = \infty$) | Yes | 142,356 | 79.29 | 6.80 | 1.149 | 75.44 | 80.68 |
| `Naive_DP_Equity_LP` ($\varepsilon = 0.5$) | No | 167,714 | 74.81 | 10.15 | 0.922 | 76.98 | 69.17 |
| `Naive_DP_DRO` ($\varepsilon = 0.5$) | No | 196,565 | 68.54 | 11.24 | 0.966 | 71.43 | 70.56 |
| **`PPERM_DRO` (Proposed, $\varepsilon = 0.5$)** | **No** | **143,609** | **78.78** | **5.79** | **0.513** | **83.51** | **82.08** |
| `Oracle_Equity_DRO` ($\varepsilon = \infty$) | Yes | 125,399 | 82.20 | 3.94 | 0.421 | 86.71 | 83.30 |

---

## Repository Structure

```text
food_security_distribution/
├── manuscript/
│   ├── IJPDLM_Manuscript_Preprint.pdf                  # Full typeset 16-page PDF (with author block)
│   ├── IJPDLM_Manuscript_Blinded.pdf                   # Double-anonymous review 16-page PDF
│   ├── IJPDLM_Manuscript_Blinded.docx                  # ScholarOne double-anonymous main body (.docx)
│   ├── IJPDLM_Tables.docx                              # Separate Tables I–IV Word file (Emerald rule)
│   ├── IJPDLM_Figures.docx                             # Separate Figures 1–5 Word file (Emerald rule)
│   ├── submission_figures/                             # 300-DPI Figure_1..5.{jpeg,tif} (Emerald formats)
│   ├── IJPDLM_Title_Page.docx                          # Separate ScholarOne author title page
│   ├── IJPDLM_Acknowledgements_and_Declarations.docx   # Separate funding, ethics, TOP & bio file
│   ├── IJPDLM_Supplementary_Appendix_S1.docx           # Anonymized full mathematical proofs
│   ├── IJPDLM_Manuscript.md                            # Full Markdown manuscript source
│   └── word_count_audit.json                           # Automated IJPDLM word-count compliance audit
├── docs/
│   ├── literature_and_theory.md                        # VVE Trilemma & CIMO Propositions (DP1-DP4)
│   └── mathematical_proofs.md                          # Full proofs of Prop. 1, Thm. 1, Prop. 2
├── references/
│   ├── verified_references.json                        # 56 Crossref-verified & official USDA references
│   └── harvard_bibliography.md                         # Formatted Emerald Harvard bibliography
├── data/processed/                                     # Curated national macro audit & 4 regional ecosystems
├── results/                                            # Raw & aggregated CSV outputs + statistical tests
├── figures/                                            # 5 publication-grade 300-DPI PNG figures
└── src/
    ├── references/verify_references.py                 # Crossref API reference verification
    ├── data/download_data.py                           # Federal dataset fetcher (USDA SRAM, STARS, Census)
    ├── data/build_empirical_benchmarks.py
    ├── models/pperm_dro.py                             # PPERM-DRO SOCP, PPERM-ADMM, and 8 baselines
    ├── experiments/run_all_experiments.py
    ├── experiments/generate_figures.py
    └── manuscript/
        ├── normalize_emerald_markdown.py               # Emerald Harvard & style normalizer
        ├── build_docx.py                               # Full ScholarOne .docx + .jpeg/.tif builder
        ├── build_pdf.py                                # Linearized PDF-1.4 & HTML reader typesetter
        └── audit_emerald_compliance.py                 # 18-point Emerald Author Guidelines verifier
```

---

## End-to-End Reproduction

```bash
python3 -m venv .venv
.venv/bin/pip install numpy scipy pandas matplotlib seaborn scikit-learn statsmodels cvxpy highspy python-docx openpyxl requests tqdm markdown weasyprint Pillow

# 1. Fetch official USDA ERS 2025 SRAM, USDA FNA 2005-2025 STARS, and 2020 Census Gazetteer
PYTHONPATH=. .venv/bin/python src/data/download_data.py

# 2. Build nationwide macro audit (84,119 tracts) and 4 complete-territory regional benchmarks
PYTHONPATH=. .venv/bin/python src/data/build_empirical_benchmarks.py

# 3. Run all 4 experimental suites & statistical tests
PYTHONPATH=. .venv/bin/python src/experiments/run_all_experiments.py

# 4. Generate figures, export ScholarOne .docx/.pdf package, and run 18-point Emerald compliance audit
PYTHONPATH=. .venv/bin/python src/experiments/generate_figures.py
PYTHONPATH=. .venv/bin/python src/manuscript/build_docx.py
PYTHONPATH=. .venv/bin/python src/manuscript/build_pdf.py
PYTHONPATH=. .venv/bin/python src/manuscript/audit_emerald_compliance.py
```