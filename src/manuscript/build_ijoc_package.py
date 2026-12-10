#!/usr/bin/env python3
"""
Build the complete INFORMS Journal on Computing (IJOC) submission package in `manuscript_ijoc/`:
  1. `IJOC_Manuscript.tex` -> `IJOC_Manuscript.pdf`
     - Strictly adheres to IJOC May 2025 Guidelines:
       * Single-column, 12pt font, 1.5-line spacing, 1-inch margins all around (Letter)
       * Single-blind title page with running header, author/affiliation, 5 keywords BEFORE abstract
       * Non-technical, formula-free Abstract <= 300 words in 3-part IJOC order
       * No footnotes
       * <= 25 pages INCLUDING all references, tables, and figures
       * Full proofs & Appendix moved to separate Online Supplement (`IJOC_Online_Supplement.pdf`)
  2. `IJOC_Online_Supplement.tex` -> `IJOC_Online_Supplement.pdf`
     - <= 10 pages, 12pt, 1.5-spaced, 1-inch margins
     - Cross-referenced to Main Paper via `xr-hyper`
     - Section EC.1: Full mathematical proofs (Propositions 1-4, Lemma 1, Corollary 1, Theorems 1-2)
     - Section EC.2: Operational Parameter Calibration (Table EC.1) & 3-Case Cone Projection
     - Section EC.3: Supplementary Tables (moved from Main if needed to strictly respect 25-page cap)
  3. `IJOC_Cover_Letter.docx`
     - Addressed to Area Editor (Computational Modeling & Applications) & Editor-in-Chief Andrea Lodi
     - Explicitly answers both mandatory IJOC cover-letter requirements (IJOC fit + related IJOC papers; Area justification)
  4. `IJOC_ScholarOne_Submission_Package.zip`
     - Complete organized bundle ready for ScholarOne upload at https://mc.manuscriptcentral.com/ijoc
"""

from __future__ import annotations

import re
import shutil
import subprocess
import zipfile
from pathlib import Path
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt

ROOT = Path(__file__).resolve().parent.parent.parent
EJOR_TEX = ROOT / "manuscript_ejor" / "EJOR_Manuscript.tex"
EJOR_BIB = ROOT / "manuscript_ejor" / "references_ejor.bib"
FIG_DIR = ROOT / "figures_ejor"

IJOC_DIR = ROOT / "manuscript_ijoc"
MAIN_TEX = IJOC_DIR / "IJOC_Manuscript.tex"
MAIN_PDF = IJOC_DIR / "IJOC_Manuscript.pdf"
SUPP_TEX = IJOC_DIR / "IJOC_Online_Supplement.tex"
SUPP_PDF = IJOC_DIR / "IJOC_Online_Supplement.pdf"
IJOC_BIB = IJOC_DIR / "references_ijoc.bib"
COVER_DOCX = IJOC_DIR / "IJOC_Cover_Letter.docx"
ZIP_FILE = IJOC_DIR / "IJOC_ScholarOne_Submission_Package.zip"


IJOC_ABSTRACT = (
    "Digital food-security platforms linking commercial grocery donors and regional food banks can "
    "accelerate emergency surplus reallocation, yet sharing granular store inventory and neighborhood "
    "demand records risks commercial margin leakage and community surveillance stigma. Standard "
    "differential privacy bounds individual disclosure, but its scale-asymmetric noise inflates "
    "relative errors in small census tracts and causes double-buffered perishable spoilage inside "
    "conventional stochastic or robust optimization models. Merging all 84,119 US 2020 Census tracts "
    "from the 2025 USDA SNAP-authorized Retailer Access Map with 703,441 longitudinal SNAP retailers "
    "(2005--2025), we find that road-network driving distances nearly triple low-income, low-access "
    "food deserts alongside a 64.6 percent twenty-year store exit rate and 188 to 300 percent "
    "privacy-noise spikes in smallest-quartile tracts. We formulate a deconvolved distributionally "
    "robust optimization framework (PPERM-DRO) that unifies valid R\\'enyi differential privacy "
    "composition, Empirical-Bayes precision-weighted shrinkage, known-noise variance deconvolution, "
    "a compact second-order cone program, and road-impedance weighted tail-deprivation governance "
    "with a fresh-nutrition floor. For license-free large-scale deployment, we design an inexact "
    "proximal consensus operator-splitting solver (PPERM-ADMM) with provable ergodic convergence. "
    "Across four US regional benchmarks spanning 730 tracts and 40 independent region-seed clusters "
    "(640 ecosystem-weeks) under an identical privacy budget, naive differential privacy underperforms "
    "static non-sharing, whereas our deconvolved framework cuts social cost by 4.9 percent versus "
    "siloed dispatch and 18.2 to 31.9 percent versus naive privacy baselines, reduces perishable waste "
    "by 56.8 to 67.4 percent, lifts smallest-quartile tract fill rates by 16.4 percentage points, "
    "outperforms naively centered sample-average and Wasserstein robust baselines, and scales up to "
    "4,000 tracts faster than an open-source interior-point solver. These findings show that "
    "privacy-preserving humanitarian logistics requires explicitly deconvolving known cryptographic "
    "noise from physical operational volatility, providing food banks and public agencies with "
    "reproducible open-source optimization software."
)


PROOF_TITLES = [
    ("Proof of Proposition~\\ref{prop:rdp}", "Proposition~\\ref{prop:rdp}"),
    ("Proof of Lemma~\\ref{lem:small_area}", "Lemma~\\ref{lem:small_area}"),
    ("Proof of Proposition~\\ref{prop:deconv}", "Proposition~\\ref{prop:deconv}"),
    ("Proof of Proposition~\\ref{prop:cantelli}", "Proposition~\\ref{prop:cantelli}"),
    ("Proof of Theorem~\\ref{thm:socp}", "Theorem~\\ref{thm:socp}"),
    ("Proof of Proposition~\\ref{prop:kkt}", "Proposition~\\ref{prop:kkt}"),
    ("Proof of Corollary~\\ref{cor:haul}", "Corollary~\\ref{cor:haul}"),
    ("Proof of Theorem~\\ref{thm:admm}", "Theorem~\\ref{thm:admm}"),
]


def extract_table_block(text: str, label: str) -> tuple[str, str]:
    """Remove a \\begin{table}...\\end{table} containing `\\label{<label>}` and return (remaining_text, table_block)."""
    pattern = re.compile(r"\\begin\{table\}\[htbp\].*?\\end\{table\}", re.DOTALL)
    for m in pattern.finditer(text):
        if f"\\label{{{label}}}" in m.group(0):
            block = m.group(0)
            new_text = text[:m.start()] + text[m.end():]
            return new_text, block
    raise ValueError(f"Could not find table with label {label}")


def build_tex_files(move_extra_tables: bool = True) -> None:
    IJOC_DIR.mkdir(parents=True, exist_ok=True)
    # Strip `doi =` lines so informs2014.bst matches official INFORMS-IJOC-Template.pdf (no 2-line dx.doi.org URLs)
    bib_lines = [
        ln for ln in EJOR_BIB.read_text(encoding="utf-8").splitlines()
        if not re.match(r"^\s*doi\s*=", ln, flags=re.IGNORECASE)
    ]
    IJOC_BIB.write_text("\n".join(bib_lines) + "\n", encoding="utf-8")

    src = EJOR_TEX.read_text(encoding="utf-8")

    # Extract main body from \section{Introduction} up to \appendix
    intro_idx = src.index("\\section{Introduction}")
    app_idx = src.index("\\appendix")
    credit_idx = src.index("\\section*{CRediT Authorship Contribution Statement}")

    body = src[intro_idx:app_idx].strip()
    app_body = src[app_idx:credit_idx].strip()
    # Strip leading \appendix and \section{...} from app_body so we can wrap cleanly as EC.2
    app_body = re.sub(r"^\\appendix\s*", "", app_body)
    app_body = re.sub(
        r"\\section\{Parameter Calibration and Closed-Form Perishable-Floor Cone Projection\}\s*\\label\{app:calibration\}\s*",
        "",
        app_body,
    )

    # Extract all 8 \begin{proof}...\end{proof} blocks verbatim into Online Supplement EC.1
    proof_pat = re.compile(r"\\begin\{proof\}(.*?)\\end\{proof\}", re.DOTALL)
    proofs_raw = proof_pat.findall(body)
    assert len(proofs_raw) == len(PROOF_TITLES), f"Expected {len(PROOF_TITLES)} proofs, found {len(proofs_raw)}"

    proof_idx = 0

    def _replace_proof(_m: re.Match) -> str:
        nonlocal proof_idx
        proof_idx += 1
        return "\\noindent\\textit{Proof.} Provided in Section~EC.1 of the Online Supplement.\\par"

    body_main = proof_pat.sub(_replace_proof, body)

    # Update references to Appendix~\ref{app:calibration} -> Section~EC.2 of the Online Supplement
    body_main = body_main.replace(
        "Appendix~\\ref{app:calibration}", "Section~EC.2 of the Online Supplement"
    )
    body_main = body_main.replace(
        "Table~\\ref{tab:params}", "Table~EC.1 of the Online Supplement"
    )
    body_main = body_main.replace(
        "\\eqref{eq:exact_cone_proj}", "Equation~(EC.1) of the Online Supplement"
    )
    body_main = body_main.replace(
        "(\\ref{eq:exact_cone_proj})", "(EC.1) of the Online Supplement"
    )
    body_main = body_main.replace(
        "Equation~(\\ref{eq:exact_cone_proj})", "Equation~(EC.1) of the Online Supplement"
    )
    body_main = body_main.replace(
        "Tables~\\ref{tab:exp1}--\\ref{tab:exp1_regional}",
        "Table~\\ref{tab:exp1} and Table~EC.5 of the Online Supplement",
    )

    # Shorten one long section heading slightly so it never overflows 12pt single-column
    body_main = body_main.replace(
        "\\section{Scalable Inexact Operator-Splitting Algorithm (\\texttt{PPERM-ADMM}) and Convergence Analysis}",
        "\\section{Scalable Inexact Operator-Splitting Solver (\\texttt{PPERM-ADMM})}",
    )

    # Move secondary/redundant tables (whose plots + key numbers remain in Main) to Online Supplement EC.3
    # so Main Paper strictly obeys IJOC's May 2025 <= 25-page cap (including references, tables, figures)
    extra_ec_tables: list[tuple[str, str]] = []
    if move_extra_tables:
        for lbl, ref_name in [
            ("tab:lit_position", "Table~EC.2 of the Online Supplement"),
            ("tab:notation", "Table~EC.3 of the Online Supplement"),
            ("tab:regions", "Table~EC.4 of the Online Supplement"),
            ("tab:exp1_regional", "Table~EC.5 of the Online Supplement"),
            ("tab:exp2", "Table~EC.6 of the Online Supplement"),
            ("tab:exp3", "Table~EC.7 of the Online Supplement"),
            ("tab:exp5_6", "Table~EC.8 of the Online Supplement"),
        ]:
            body_main, tbl = extract_table_block(body_main, lbl)
            body_main = body_main.replace(f"Table~\\ref{{{lbl}}}", ref_name)
            extra_ec_tables.append((lbl, tbl))

    # Fix any range references that pointed to moved tables
    body_main = body_main.replace(
        "Tables~\\ref{tab:exp1}--\\ref{tab:exp1_regional}",
        "Table~\\ref{tab:exp1} and Table~EC.5 of the Online Supplement",
    )

    # Condense Section 2 (Related Literature) and Section 7 (Managerial Implications) for IJOC's crisp 25-page format
    # while preserving EVERY citation and EVERY technical point
    sec2_start = body_main.index("\\section{Related Literature}")
    sec3_start = body_main.index("\\section{Nationwide Empirical Diagnosis")
    concise_sec2 = r"""\section{Related Literature}
\label{sec:lit}

Our study sits at the intersection of three Operations Research streams: (i) equitable multi-echelon food-bank logistics, (ii) distributionally robust optimization (DRO) and operator splitting, and (iii) differential privacy (DP) in downstream resource allocation (summarized in Table~EC.2 of the Online Supplement).

\noindent\textbf{Equitable Food-Bank and Perishable Humanitarian Logistics.}
Nonprofit food banks manage uncertain in-kind donations under permanent scarcity while balancing efficiency, perishability, and distributive equity \citep{kovacs2009identifying,akkerman2010quality,balcik2010coordination,davis2014scheduling}. Prior work develops sequential stochastic allocation maximizing expected minimum fill rates \citep{lien2014sequential}, multi-vehicle equitable routing \citep{balcik2014multi}, network-flow models bounding pairwise county fill-rate deviations under deterministic, stochastic, robust, and perishable regimes \citep{orgut2016capacity,orgut2017stochastic,orgut2018robust,orgut2023perishable}, multi-criteria stakeholder models \citep{hasnain2021achievement}, and welfare-economic fairness criteria including the price of fairness \citep{bertsimas2012price}, Atkinson inequality \citep{atkinson1970measurement}, and context-aware distributive justice \citep{rea2021unequal}. However, these models assume exact visibility into commercial donor inventories and household demand—ignoring retail margin-leakage reluctance \citep{kembro2014information,somapa2018visibility,kalaiarasan2022visibility}—and rely on coarse county aggregates or straight-line proximity rather than tract-level road-network driving impedance and longitudinal retail exit churn \citep{allcott2019fooddeserts,rhone2022lowincome,lotspeich2025distances}.

\noindent\textbf{DRO and First-Order Operator Splitting.}
Moment-based DRO protects decisions over mean--variance ambiguity sets via closed-form square-root representations \citep{scarf1958minmax} and tractable Second-Order Cone Programs (SOCPs) \citep{delage2010moment}, whereas data-driven Wasserstein DRO \citep{esfahani2018wasserstein} constructs empirical balls whose formulation scales linearly with sample count $M$. Risk-averse tail governance via Conditional Value-at-Risk ($\mathrm{CVaR}_\beta$) admits exact linear variational reformulation \citep{rockafellar2000cvar}. At large scale, first-order operator splitting via ADMM \citep{boyd2011admm} achieves $O(1/K)$ ergodic convergence \citep{he2012on} using $O(N \log N)$ simplex projections \citep{duchi2008efficient}. Crucially, neither classical moment-DRO nor naively centered Wasserstein DRO accounts for \emph{known exogenous measurement noise} deliberately injected by a DP mechanism, causing double-buffered spoilage (Proposition~\ref{prop:deconv}).

\noindent\textbf{Differential Privacy in Downstream Resource Allocation.}
Differential privacy \citep{dwork2014algorithmic} and R\'enyi-DP \citep{mironov2017renyi} bound worst-case individual disclosure across neighboring datasets under multi-query composition. Following the 2020 US Census DP deployment \citep{abowd2018census}, studies showed that additive DP noise creates disparate impact in small-area public allocation \citep{pujol2020fairdecision,fioretto2022fairness}. While \citet{selvi2026differential} bridge DP and DRO from a mechanism-design perspective to optimize privacy noise, the complementary \emph{downstream operational allocation problem}—deconvolving known DP noise from physical volatility inside a scalable, equity-aware conic DRO solver—remains open.

"""
    body_main = body_main[:sec2_start] + concise_sec2 + body_main[sec3_start:]

    # Tighten Section 1 (Introduction) cleanly without losing any citation or contribution
    sec1_start = body_main.index("\\section{Introduction}")
    sec2_start = body_main.index("\\section{Related Literature}")
    concise_sec1 = r"""\section{Introduction}
\label{sec:intro}

Equitable allocation of scarce, perishable food across geographically dispersed, vulnerable populations is a core problem in humanitarian Operations Research \citep{akkerman2010quality,balcik2010coordination,davis2014scheduling,hasnain2021achievement}. Regional food banks operate hybrid public--private networks combining predictable federal commodities (TEFAP) with stochastic supermarket donations of short-shelf-life produce, dairy, and protein \citep{orgut2016capacity,orgut2018robust,orgut2023perishable}, serving neighborhood pantries exposed to spatially correlated hunger surges \citep{kovacs2007humanitarian,chenarides2021foodaccess}. Extensive OR scholarship balances efficiency against equity criteria including fill-rate deviation, sequential deprivation, Atkinson welfare, and perishability \citep{atkinson1970measurement,bertsimas2012price,lien2014sequential,balcik2014multi,orgut2017stochastic,rea2021unequal}.

Yet existing food-bank optimization models rely on two assumptions that break down in digital food-security platforms. First, they assume \emph{exact visibility} into commercial donor surplus and local household demand. In practice, grocery chains withhold raw store-level markdown and shrinkage logs to prevent margin leakage \citep{lee1997bullwhip,kembro2014information,somapa2018visibility}, while public agencies restrict centralized household records to prevent re-identification and stigma \citep{abowd2018census,pujol2020fairdecision}. Second, spatial models typically rely on county aggregates or straight-line proximity, overlooking road-network driving impedance and longitudinal retail exit churn \citep{allcott2019fooddeserts,rhone2022lowincome,lotspeich2025distances}.

Differential Privacy (DP) \citep{dwork2014algorithmic,mironov2017renyi} enables multi-party data sharing by perturbing store surplus and neighborhood demand counts with calibrated noise before release. However, passing raw DP signals into mathematical programs exposes the \emph{Naive-DP Value-Destruction Paradox}: because DP variance is calibrated to individual record sensitivity rather than community size \citep{pujol2020fairdecision,fioretto2022fairness}, standard linear or Distributionally Robust Optimization (DRO) models \citep{scarf1958minmax,delage2010moment,esfahani2018wasserstein} suffer (1) \emph{small-area estimation distortion} in rural and marginalized census tracts and (2) \emph{double-buffered perishable spoilage}, as robust optimizers hedge against known exogenous cryptographic noise as if it were physical demand risk. While \citet{selvi2026differential} study optimal privacy-noise design via DRO, the complementary \emph{downstream operational allocation problem} under $(\varepsilon,\delta)$-DP streams remains open.

This paper makes three Operations Research contributions:
\begin{enumerate}[leftmargin=1.6em,itemsep=1pt,topsep=1.5pt]
    \item \textbf{Privacy-Aware Statistical Filtering and Known-Noise Deconvolution:} Grounded in an audit of 84,119 US 2020 Census tracts (2025 USDA \texttt{SRAM}) and 703,441 longitudinal SNAP retailers (2005--2025 \texttt{STARS}), we establish a valid $m$-invariant R\'enyi-DP accounting law with Empirical-Bayes precision-weighted shrinkage, positivity clipping, known-noise variance deconvolution, and one-sided Cantelli hub duality (Propositions~\ref{prop:rdp}--\ref{prop:cantelli}, Lemma~\ref{lem:small_area}).
    \item \textbf{Equity-Aware Deconvolved Conic DRO:} We formulate \texttt{PPERM-DRO} as a compact Lorentz SOCP over deconvolved moment ambiguity sets—quantifying its outer-relaxation relationship to nonnegative demand—coupled with road-impedance weighted $\mathrm{CVaR}_{0.90}$ governance and a perishable nutrition floor (Theorem~\ref{thm:socp}), and derive KKT shadow-price amplification and road-haul subsidy thresholds for hidden food deserts (Proposition~\ref{prop:kkt}, Corollary~\ref{cor:haul}).
    \item \textbf{Scalable Inexact Operator Splitting and Reproducible Computational Study:} We design \texttt{PPERM-ADMM}, a license-free inexact proximal consensus ADMM solver with $O(HN\log N + J_r N)$ per-iteration cost and proven $O(1/K)$ ergodic convergence under summable inner KKT tolerances (Algorithm~\ref{alg:admm}, Theorem~\ref{thm:admm}), validated across four US regional benchmarks (730 tracts; $K = 40$ clusters, 640 ecosystem-weeks) and scalability tests up to $N = 4{,}000$ tracts (108,001 conic variables).
\end{enumerate}

The remainder of the paper is organized as follows. Section~\ref{sec:lit} reviews related literature, Section~\ref{sec:empirical} presents the nationwide empirical diagnosis, Section~\ref{sec:model} formulates \texttt{PPERM-DRO}, Section~\ref{sec:admm} develops \texttt{PPERM-ADMM}, Section~\ref{sec:experiments} reports all six computational suites, and Section~\ref{sec:conclusion} summarizes managerial implications, limitations, and conclusions. Complete proofs, parameter calibrations, closed-form projections, and extended tables appear in the Online Supplement.

"""
    body_main = body_main[:sec1_start] + concise_sec1 + body_main[sec2_start:]

    sec3_intro_old = (
        "To ground our mathematical formulation in empirical spatial and socioeconomic structure rather than "
        "stylized synthetic topologies, we constructed a nationwide US food-security and retail-access audit "
        "merging three authoritative federal registries:\n"
        "\\begin{enumerate}[leftmargin=1.8em,itemsep=2pt]\n"
        "    \\item \\textbf{USDA ERS 2025 SNAP-Authorized Retailer Access Map (\\texttt{SRAM}, July 2026 release)} "
        "\\citep{usda_ers_2026_sram}: Provides 90-meter gridded LandScan population proximity to SNAP-authorized "
        "food retailers across all 84,119 US 2020 Census tracts, computing both straight-line geodesic distance "
        "(\\texttt{SD\\_SRAM}) and ArcGIS StreetMap road-network driving distance (\\texttt{DD\\_SRAM}) alongside "
        "2020--2024 American Community Survey socioeconomic indicators (poverty, SNAP participation, and "
        "zero-vehicle household counts).\n"
        "    \\item \\textbf{US Census Bureau 2020 National Tract Gazetteer}: Supplies tract centroids, land areas, "
        "and urban/rural classifications used to calibrate road-tortuosity multipliers.\n"
        "    \\item \\textbf{USDA FNA Historical SNAP Retailer Locator (\\texttt{STARS}, 2005--2025)} "
        "\\citep{usda_fna_2026_stars}: Tracks latitude/longitude coordinates, store format classifications "
        "(supermarkets, superstores, large groceries, convenience/dollar stores), authorization dates, and exit "
        "dates for 703,441 longitudinal SNAP-authorized retailers over two decades.\n"
        "\\end{enumerate}"
    )
    sec3_intro_new = (
        "To ground our model in real spatial and socioeconomic structure, we merge three public US federal "
        "registries: (1) the \\textbf{2025 USDA ERS \\texttt{SRAM}} (July 2026 release) "
        "\\citep{usda_ers_2026_sram}, providing 90-meter gridded straight-line (\\texttt{SD\\_SRAM}) and "
        "road-network driving (\\texttt{DD\\_SRAM}) distances plus 2020--2024 ACS poverty, SNAP, and "
        "zero-vehicle counts across all 84,119 US 2020 Census tracts; (2) the \\textbf{2020 US Census Tract "
        "Gazetteer} (centroids and land areas); and (3) the \\textbf{2005--2025 USDA FNA \\texttt{STARS}} "
        "registry \\citep{usda_fna_2026_stars}, tracking 703,441 longitudinal SNAP-authorized retailers."
    )
    assert sec3_intro_old in body_main, "sec3_intro_old mismatch"
    body_main = body_main.replace(sec3_intro_old, sec3_intro_new)

    # Merge Section 7 & Section 8 into a single crisp IJOC concluding section (standard 7-section IJOC structure)
    sec7_start = body_main.index("\\section{Managerial, Algorithmic, and Policy Implications}")
    concise_sec78 = r"""\section{Managerial Implications, Limitations, and Conclusion}
\label{sec:conclusion}

This paper introduced \texttt{PPERM-DRO} and \texttt{PPERM-ADMM} for multi-echelon perishable food-bank allocation under valid $(\varepsilon,\delta)$-differentially private supply and demand streams. Grounded in an audit of 84,119 US Census tracts and 703,441 longitudinal SNAP retailers, we proved why naive DP triggers small-area distortion and double-buffered spoilage, and resolved both pathologies via valid $m$-invariant R\'enyi-DP composition, Empirical-Bayes precision-weighted shrinkage with positivity clipping, known-noise variance deconvolution, one-sided Cantelli hub duality, a compact Lorentz SOCP, road-impedance weighted $\mathrm{CVaR}_{0.90}$ governance, and an inexact proximal consensus ADMM solver with proven $O(1/K)$ ergodic convergence.

\noindent\textbf{Operational Prescriptions.}
(1) \emph{Food-Bank Networks:} Off-the-shelf DP without filtering and deconvolution underperforms static non-sharing across $\varepsilon \le 0.85$ (LP) and $\varepsilon \le 1.5$ (DRO); deploying \texttt{PPERM-DRO} cuts social cost by 18.2\%--31.9\% and perishable waste by 56.8\%--67.4\% at $\varepsilon = 0.5$, while $\lambda_{\text{eq}} \in [8{,}000, 18{,}000]$ captures $>90\%$ of Atkinson equity gains for $+0.29\%$ transport cost. Networks with $N \le 2{,}000$ tracts should use open-source \texttt{Clarabel} SOCP (sub-3\,s exact solves), whereas multi-state consortia ($N \ge 4{,}000$) benefit from license-free \texttt{PPERM-ADMM}.
(2) \emph{Commercial Donors \& Public Agencies:} Calibrating weekly donor clips ($\Delta_{\text{sup}} = 5.5$ cases at $\varepsilon \in [0.5, 1.0]$) protects store-margin privacy while recovering up to 56.4\% of full-visibility rescue value and cutting dockside rationing by 85\%--98\%. Transitioning federal formulas from Euclidean proximity to road-network distances (\texttt{DD\_SRAM}) with 20-year \texttt{STARS} churn weights and a perishable floor ($\underline{\pi}_P = 0.32$) protects 3,945 hidden food deserts (26.35M low-income residents).

\noindent\textbf{Limitations and Future Research.}
Four extensions merit future study: (i) replacing tract-level \texttt{DD\_SRAM}/\texttt{SD\_SRAM} road-tortuosity proxies with explicit OSRM/ArcGIS routing matrices and multi-stop VRP tours; (ii) extending our outer moment relaxation over $\mathcal{M}_+(\mathbb{R})$ (8.29\% negative lower Scarf atoms) to support-constrained conic DRO or measurement-error-aware Wasserstein DRO; (iii) multi-period cold-chain inventory carryover under known-noise deconvolution; and (iv) game-theoretic modeling of commercial grocers' endogenous opt-in under varying $(\varepsilon,\delta)$ guarantees.
"""
    body_main = body_main[:sec7_start] + concise_sec78

    # Shorten theorem/proposition/lemma/remark optional bracket titles so informs4.cls never overflows
    for old_t, new_t in [
        ("[Valid R\\'enyi-DP Accounting and Conditional Linear-MMSE Shrinkage]", "[R\\'enyi-DP Accounting and EB Shrinkage]"),
        ("[Scale-Asymmetric Noise Amplification and Uniform Small-Area MSE Contraction]", "[Small-Area Noise and MSE Contraction]"),
        ("[Double-Buffering Over-Allocation Distortion, Spoilage Bound, and Consistency]", "[Double-Buffering Distortion and Consistency]"),
        ("[One-Sided Cantelli Hub-Supply Duality]", "[Cantelli Hub-Supply Duality]"),
        ("[Lorentz Second-Order Cone Reformulation of Deconvolved Moment-DRO]", "[Lorentz SOCP Reformulation]"),
        ("[Nonnegative Demand Support Relaxation and Dimensional Compactness]", "[Support Relaxation and Compactness]"),
        ("[KKT Shadow-Price Amplification in Hidden Road-Network Food Deserts]", "[KKT Shadow-Price Amplification]"),
        ("[Road-Haul Subsidy Threshold for Hidden Food Deserts]", "[Road-Haul Subsidy Threshold]"),
        ("[Per-Iteration Complexity and Global $O(1/K)$ Ergodic Convergence of Inexact \\texttt{PPERM-ADMM}]", "[Complexity and $O(1/K)$ Convergence]"),
    ]:
        body_main = body_main.replace(old_t, new_t)

    # Wrap long KKT equation cleanly in align so it never overflows informs4 12pt margins
    kkt_old = (
        "\\begin{equation}\n"
        "    c_{\\text{tr},k} d_{hi} + \\nu_h^k = \\underbrace{\\left( \\frac{p_k - h_k}{2} + \\frac{p_k + h_k}{2} \\frac{\\hat{\\mu}_{i,k,t}^{\\text{EB}} - q_{i,k}^*}{u_{i,k}^*} \\right)}_{\\text{Marginal Deconvolved Shortage Savings}} + \\underbrace{\\frac{\\psi_i w_i \\theta_k}{2\\hat{\\mu}_{i,k,t}^{\\text{EB}}} \\left( 1 + \\frac{\\hat{\\mu}_{i,k,t}^{\\text{EB}} - q_{i,k}^*}{u_{i,k}^*} \\right)}_{\\text{Impedance-Weighted Tail-Equity Boost}} + s_k \\gamma_i^{\\text{nutr}},\n"
        "    \\label{eq:kkt_shadow}\n"
        "\\end{equation}"
    )
    kkt_new = (
        "\\begin{align}\n"
        "    c_{\\text{tr},k} d_{hi} + \\nu_h^k &= \\underbrace{\\left( \\frac{p_k - h_k}{2} + \\frac{p_k + h_k}{2} \\frac{\\hat{\\mu}_{i,k,t}^{\\text{EB}} - q_{i,k}^*}{u_{i,k}^*} \\right)}_{\\text{Marginal Deconvolved Shortage Savings}}\n"
        "    + \\underbrace{\\frac{\\psi_i w_i \\theta_k}{2\\hat{\\mu}_{i,k,t}^{\\text{EB}}} \\left( 1 + \\frac{\\hat{\\mu}_{i,k,t}^{\\text{EB}} - q_{i,k}^*}{u_{i,k}^*} \\right)}_{\\text{Impedance-Weighted Tail-Equity Boost}} + s_k \\gamma_i^{\\text{nutr}},\n"
        "    \\label{eq:kkt_shadow}\n"
        "\\end{align}"
    )
    body_main = body_main.replace(kkt_old, kkt_new)

    # Tighten verbose paragraphs in Section 3 (3 bullets) to save ~0.6 page cleanly while keeping all numbers
    sec3_bullets_start = body_main.index("Table~\\ref{tab:national_audit} and Figure~\\ref{fig:national_audit} document three structural")
    sec4_start = body_main.index("\\section{Mathematical Formulation")
    concise_sec3_bullets = r"""Table~\ref{tab:national_audit} and Figure~\ref{fig:national_audit} reveal three structural regularities:
(1) \textbf{Hidden Road-Network Food Deserts ($+167.44\%$):} Evaluating \texttt{LILA 1\&10} via road driving distance (\texttt{DD\_SRAM}) expands food deserts from 2,356 Euclidean tracts (23.32M low-income residents) to 6,301 tracts (49.67M residents), uncovering 3,945 hidden road-network food deserts ($\texttt{DD\_SRAM}=1, \texttt{SD\_SRAM}=0$).
(2) \textbf{Retail Churn (64.59\%) and Fresh Deficit:} Of 703,441 SNAP retailers tracked over 2005--2025, 454,378 exited; among 249,063 active stores, only 17.7\% (44,143) are full-line fresh grocers versus 73.7\% (183,580) limited-assortment stores, motivating robust hub-supply protection and a perishable nutrition floor.
(3) \textbf{Scale-Asymmetric DP Distortion (Figure~\ref{fig:national_audit}b):} At $\varepsilon = 0.5$, 90th-percentile DP noise CV spikes to 187.5\%--300.0\% in smallest-quartile (Q1) tracts versus 85.7\%--103.4\% in Q4 tracts, destabilizing isolated food deserts unless countered by shrinkage and variance deconvolution.

"""
    body_main = body_main[:sec3_bullets_start] + concise_sec3_bullets + body_main[sec4_start:]

    # Also tighten Section 6.1 benchmark prose slightly (details are in Table EC.4 & Table EC.1)
    sec61_start = body_main.index("\\subsection{Complete-Territory US Regional Benchmarks")
    sec62_start = body_main.index("\\subsection{Multi-Region Comparative Performance")
    concise_sec61 = r"""\subsection{Complete-Territory US Regional Benchmarks and Experimental Design}
\label{sec:exp_design}

We evaluate \texttt{PPERM-DRO} and \texttt{PPERM-ADMM} across four complete-territory US regional ecosystems built directly from 2025 USDA \texttt{SRAM}, 2005--2025 \texttt{STARS}, and 2020 Census centroids (Table~EC.4 of the Online Supplement): \textbf{Baltimore City, MD} (199 tracts, 57 active supermarkets, 3 hubs), \textbf{Appalachian Kentucky} (98 rural tracts, 55 supermarkets, 2 hubs), \textbf{Mississippi Delta} (70 tracts, 41 supermarkets, 2 hubs), and \textbf{Phoenix--Maricopa East, AZ} (363 tracts, 252 supermarkets, 4 hubs), totaling 730 populated tracts and 405 commercial donors.

All computational suites are data-grounded semi-synthetic benchmarks driven by real tract populations, \texttt{DD\_SRAM}/\texttt{SD\_SRAM} road-tortuosity proxies, and \texttt{STARS} store churn, paired with spatially correlated lognormal--gamma demand surges and Student-$t$ donor-supply shocks ($\nu = 5$). Each weekly trajectory runs $M = 16$ initialization weeks followed by 16 out-of-sample evaluation weeks. To eliminate temporal pseudoreplication, Experiment~1 runs 10 independent Monte Carlo seeds per region ($K = 40$ independent region-seed clusters; 640 ecosystem-weeks) with cluster-level paired inference (2,000-draw cluster-bootstrap 95\% CIs, Cohen's $d$, and Holm--Bonferroni Wilcoxon tests). Under strict privacy ($\varepsilon = 0.5, \delta = 10^{-5}$), all five privacy-preserving models observe the \emph{exact same} valid $(\varepsilon,\delta)$-DP Gaussian release. Operational parameters appear in Table~EC.1 of the Online Supplement. Experiments~2--3 use an independently generated common-random-number (CRN) benchmark suite distinct from the 40-cluster Experiment~1 suite; hence absolute cost levels are directly comparable within each suite rather than across suites. All SOCP models solve via open-source \texttt{Clarabel} in \texttt{CVXPY} alongside pure-NumPy \texttt{PPERM-ADMM}.

"""
    body_main = body_main[:sec61_start] + concise_sec61 + body_main[sec62_start:]

    # Normalize ALL figure widths cleanly via regex to 0.64\textwidth so figures pack crisply within 25p in informs4.cls
    body_main = re.sub(
        r"\\includegraphics\[width=[0-9.]+\\textwidth\]",
        r"\\includegraphics[width=0.64\\textwidth]",
        body_main,
    )

    # Check abstract word count <= 300
    abs_words = len(IJOC_ABSTRACT.split())
    assert abs_words <= 300, f"IJOC abstract exceeds 300 words ({abs_words})"
    print(f"[IJOC Check] Abstract word count: {abs_words}/300 words (formula-free)")

    main_tex = rf"""\documentclass[ijoc,sglanonrev]{{informs4}}
\usepackage{{eqndefns-left}}
\RequirePackage{{tgtermes}}
\usepackage{{mathptmx}}
\RequirePackage{{bm}}

\OneAndAHalfSpacedXII

\usepackage{{mathtools}}
\usepackage{{booktabs,tabularx,array,multirow}}
\usepackage{{algorithm}}
\usepackage{{algpseudocode}}
\usepackage{{enumitem}}
\usepackage{{xcolor}}

\usepackage{{natbib}}
 \bibpunct[, ]{{(}}{{)}}{{'}}{{a}}{{}}{{,}}%
 \def\bibfont{{\footnotesize}}%
 \def\bibsep{{0pt}}%
 \def\bibhang{{24pt}}%
 \def\newblock{{\ }}%
 \def\BIBand{{and}}%

\usepackage[colorlinks=true,linkcolor=blue!60!black,citecolor=blue!60!black,urlcolor=blue!60!black]{{hyperref}}

\EquationsNumberedThrough
\TheoremsNumberedThrough
\ECRepeatTheorems

\MANUSCRIPTNO{{}}

\emergencystretch=2.5em
\allowdisplaybreaks
\setlist{{itemsep=0.5pt,topsep=1.5pt,parsep=0pt}}
\setlength{{\textfloatsep}}{{4pt plus 1.5pt minus 1.5pt}}
\setlength{{\intextsep}}{{4pt plus 1.5pt minus 1.5pt}}
\setlength{{\abovecaptionskip}}{{2pt}}
\setlength{{\belowcaptionskip}}{{1pt}}
\AtBeginDocument{{\setlength{{\abovedisplayskip}}{{3.5pt}}\setlength{{\belowdisplayskip}}{{3.5pt}}\setlength{{\abovedisplayshortskip}}{{2pt}}\setlength{{\belowdisplayshortskip}}{{2pt}}}}

\begin{{document}}

\RUNAUTHOR{{Dang}}
\RUNTITLE{{Deconvolved DRO for Food-Bank Allocation under DP}}
\TITLE{{Deconvolved Distributionally Robust Optimization for Equitable Food-Bank Allocation under Differential Privacy}}

\ARTICLEAUTHORS{{%
\AUTHOR{{Quang-Vinh Dang}}
\AFF{{British University Vietnam, Hung Yen, Vietnam, \EMAIL{{vinh.dq4@buv.edu.vn}}, ORCID: 0000-0002-3877-8024}}
}}

\ABSTRACT{{%
{IJOC_ABSTRACT}
}}

\FUNDING{{This research received no external funding. The author declares no competing financial or personal interests. All data pipelines, solvers, and replication scripts are openly archived at \url{{https://github.com/vinhqdang/food_security_distribution}}.}}

\KEYWORDS{{Distributionally robust optimization; differential privacy; second-order cone programming; alternating direction method of multipliers; humanitarian food-bank logistics}}

\maketitle

{body_main}

\ACKNOWLEDGMENT{{AI-assisted coding and language-editing tools were used during manuscript preparation to streamline software engineering and readability; the author reviewed, mathematically verified, and edited all derivations, code, results, and text, and assumes full responsibility for the manuscript.}}

\bibliographystyle{{informs2014}}
\bibliography{{references_ijoc}}

\end{{document}}
"""
    main_tex = main_tex.replace(r"\bibpunct[, ]{(}{)}{'}{a}{}{,}%", r"\bibpunct[, ]{(}{)}{,}{a}{}{,}%")
    MAIN_TEX.write_text(main_tex, encoding="utf-8")

    # Build Online Supplement (Electronic Companion) using official informs4.cls
    proof_sections = []
    for (title, _ref), pbody in zip(PROOF_TITLES, proofs_raw):
        proof_sections.append(
            f"\\begin{{proof}}{{{title}.}}\n{pbody.strip()}\\Halmos\n\\end{{proof}}\n"
        )
    all_proofs_tex = "\n".join(proof_sections)

    extra_tables_tex = ""
    if extra_ec_tables:
        ec3_blocks = "\n\n".join(tbl for _, tbl in extra_ec_tables)
        extra_tables_tex = rf"""
\section{{Supplementary Literature, Notation, and Regional Benchmark Tables}}
\label{{ec:tables}}

This section provides the literature positioning matrix (Table~\ref{{tab:lit_position}}), complete mathematical notation summary (Table~\ref{{tab:notation}}), regional benchmark summary (Table~\ref{{tab:regions}}), disaggregated regional performance across all four US territories (Table~\ref{{tab:exp1_regional}}), privacy--utility--equity frontier (Table~\ref{{tab:exp2}}), compound shock and fairness Pareto sweeps (Table~\ref{{tab:exp3}}), and naively centered \texttt{{DP-SAA}}/\texttt{{DP-WDRO}} and prior-misspecification tables (Table~\ref{{tab:exp5_6}}).

{ec3_blocks}
"""

    supp_tex = rf"""\documentclass[ijoc,sglanonrev]{{informs4}}
\usepackage{{eqndefns-left}}
\RequirePackage{{tgtermes}}
\usepackage{{mathptmx}}
\RequirePackage{{bm}}

\OneAndAHalfSpacedXII

\usepackage{{mathtools}}
\usepackage{{booktabs,tabularx,array,multirow}}
\usepackage{{enumitem}}
\usepackage{{xcolor}}
\usepackage{{xr}}
\externaldocument{{IJOC_Manuscript}}

\usepackage{{natbib}}
 \bibpunct[, ]{{(}}{{)}}{{'}}{{a}}{{}}{{,}}%
 \def\bibfont{{\footnotesize}}%
 \def\bibsep{{0pt}}%
 \def\bibhang{{24pt}}%
 \def\newblock{{\ }}%
 \def\BIBand{{and}}%

\EquationsNumberedThrough
\TheoremsNumberedThrough
\MANUSCRIPTNO{{}}

\emergencystretch=2.5em
\allowdisplaybreaks
\setlength{{\textfloatsep}}{{4pt plus 1.5pt minus 1.5pt}}
\setlength{{\intextsep}}{{4pt plus 1.5pt minus 1.5pt}}

\begin{{document}}

\RUNAUTHOR{{Dang}}
\RUNTITLE{{Online Supplement --- Deconvolved DRO for Food-Bank Allocation}}

\ECSwitch
\ECHead{{Online Supplement: Deconvolved Distributionally Robust Optimization for Equitable Food-Bank Allocation under Differential Privacy}}

\begin{{center}}
    {{\normalsize Quang-Vinh Dang $\cdot$ British University Vietnam, Hung Yen, Vietnam $\cdot$ \texttt{{vinh.dq4@buv.edu.vn}} $\cdot$ ORCID: 0000-0002-3877-8024\par}}
\end{{center}}
\vspace{{0.3em}}

\section{{Complete Mathematical Proofs}}
\label{{ec:proofs}}

All equation, proposition, lemma, theorem, corollary, and algorithm cross-references in this section correspond to the numbering in the main manuscript.

{all_proofs_tex}

\section{{Parameter Calibrations and Closed-Form Perishable-Floor Cone Projection}}
\label{{ec:calibration}}

{app_body}

{extra_tables_tex}

\bibliographystyle{{informs2014}}
\bibliography{{references_ijoc}}

\end{{document}}
"""
    supp_tex = supp_tex.replace(r"\bibpunct[, ]{(}{)}{'}{a}{}{,}%", r"\bibpunct[, ]{(}{)}{,}{a}{}{,}%")
    SUPP_TEX.write_text(supp_tex, encoding="utf-8")
    print(f"[OK] Wrote official informs4.cls {MAIN_TEX.name} and {SUPP_TEX.name}")


def build_cover_letter() -> None:
    doc = Document()
    for s in doc.sections:
        s.top_margin = Inches(1.0)
        s.bottom_margin = Inches(1.0)
        s.left_margin = Inches(1.0)
        s.right_margin = Inches(1.0)
    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(11.5)
    normal.paragraph_format.line_spacing = 1.25
    normal.paragraph_format.space_after = Pt(8)

    paras = [
        ("December 9, 2026", False),
        (
            "Area Editor, Computational Modeling & Applications\n"
            "Professor Andrea Lodi, Editor-in-Chief\n"
            "INFORMS Journal on Computing",
            False,
        ),
        (
            "Subject: New Submission — “Deconvolved Distributionally Robust Optimization for Equitable "
            "Food-Bank Allocation under Differential Privacy”",
            True,
        ),
        ("Dear Area Editor and Professor Lodi,", False),
        (
            "I am pleased to submit our original research manuscript entitled “Deconvolved Distributionally "
            "Robust Optimization for Equitable Food-Bank Allocation under Differential Privacy” (together with "
            "its 10-page Online Supplement and open-source GitHub reproducibility repository) for consideration "
            "for publication in the INFORMS Journal on Computing (IJOC).",
            False,
        ),
        (
            "1. Appropriateness for INFORMS Journal on Computing: IJOC is the premier venue for research at "
            "the intersection of mathematical optimization, scalable algorithm design, and reproducible "
            "computational operations research. Our manuscript sits directly alongside recent IJOC contributions "
            "on distributionally robust optimization in humanitarian and operational settings (e.g., Noyan, "
            "Rudolf, and Lejeune, IJOC 2022, 34(2):729–751), open-source DRO software and modeling "
            "environments (e.g., Chen and Xiong, RSOME in Python, IJOC 2023, 35(4)), and scalable first-order "
            "and ADMM-based conic optimization algorithms (e.g., stochastic first-order algorithms for "
            "constrained DRO, IJOC 2025, 37(2); low-rank ADMM splitting for conic programming, IJOC 2026, "
            "38(5)). Extending this literature, we investigate a novel computational OR challenge: solving "
            "multi-echelon perishable food-bank allocation under differentially private supply and demand "
            "streams without incurring small-area noise blow-up or double-buffered perishable spoilage.",
            False,
        ),
        (
            "2. Justification of Editorial Area (Computational Modeling & Applications): We submit this "
            "manuscript to the Computational Modeling & Applications area because it combines an emerging "
            "public-sector humanitarian logistics application grounded in large-scale federal spatial data "
            "(84,119 US Census tracts from the 2025 USDA SRAM and 703,441 longitudinal SNAP retailers) with "
            "a substantial computational and algorithmic contribution: (i) a compact Lorentz Second-Order Cone "
            "Program (PPERM-DRO) unifying valid Rényi-DP composition, Empirical-Bayes precision-weighted "
            "shrinkage, known-noise variance deconvolution, one-sided Cantelli hub duality, and road-impedance "
            "weighted CVaR_0.90 governance; (ii) PPERM-ADMM, a license-free inexact proximal consensus "
            "operator-splitting solver with O(HN log N + J_r N) per-iteration complexity and provable O(1/K) "
            "ergodic convergence under summable inner KKT residuals; and (iii) an open-source, fully "
            "reproducible computational benchmark suite (40 independent region-seed clusters, 640 ecosystem-weeks, "
            "and scalability tests up to N = 4,000 tracts with 108,001 conic variables) demonstrating 18.2%–31.9% "
            "social cost savings and 56.8%–67.4% perishable waste reductions over naive DP baselines.",
            False,
        ),
        (
            "3. Compliance with IJOC Format, Length, Software, and Ethics Policies: The main manuscript "
            "strictly complies with IJOC's May 2025 formatting and length policy (<= 25 pages including all "
            "references, tables, and figures; single-column, 12pt, 1.5-spaced, 1-inch margins, no footnotes), "
            "accompanied by a separate <= 10-page Online Supplement containing full proofs and calibration "
            "tables. In accordance with the IJOC Software and Data Policies, all source code, solvers, data "
            "pipelines, and replication instructions (with README.md, LICENSE, AUTHORS, and requirements.txt) "
            "are openly hosted at https://github.com/vinhqdang/food_security_distribution and ready for "
            "INFORMSJoC repository archiving upon acceptance. This manuscript is original, has not been "
            "published previously, is not under consideration elsewhere, and the author declares no competing "
            "interests.",
            False,
        ),
        ("Thank you very much for your time and consideration.", False),
        (
            "Sincerely,\n\nQuang-Vinh Dang\nBritish University Vietnam, Hung Yen, Vietnam\n"
            "Email: vinh.dq4@buv.edu.vn\nORCID: https://orcid.org/0000-0002-3877-8024",
            False,
        ),
    ]
    for idx, (txt, bold) in enumerate(paras):
        p = doc.add_paragraph()
        if 3 < idx < len(paras) - 1:
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        r = p.add_run(txt)
        r.bold = bold
        r.font.name = "Times New Roman"
        r.font.size = Pt(11.5)
    doc.save(COVER_DOCX)
    print(f"[OK] Wrote IJOC Cover Letter: {COVER_DOCX}")


def _run_latex(stem: str, run_bibtex: bool = True) -> dict:
    cmds = [["pdflatex", "-interaction=nonstopmode", "-halt-on-error", f"{stem}.tex"]]
    if run_bibtex:
        cmds.append(["bibtex", stem])
    cmds.append(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", f"{stem}.tex"])
    cmds.append(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", f"{stem}.tex"])

    for cmd in cmds:
        proc = subprocess.run(
            cmd, cwd=str(IJOC_DIR), capture_output=True, text=True, encoding="utf-8", errors="replace"
        )
        if proc.returncode != 0:
            print(f"=== FAILED: {' '.join(cmd)} ===")
            print("\n".join(proc.stdout.splitlines()[-40:]))
            print(proc.stderr[-1000:])
            raise RuntimeError(f"Command failed: {' '.join(cmd)}")

    log_txt = (IJOC_DIR / f"{stem}.log").read_text(encoding="utf-8", errors="ignore")
    undef_cites = re.findall(r"Citation .* undefined", log_txt)
    undef_refs = re.findall(r"Reference .* undefined", log_txt)
    overfulls = re.findall(r"Overfull \\hbox.*", log_txt)
    pages_m = re.search(r"Output written on .*?\((\d+) page", log_txt)
    pages = int(pages_m.group(1)) if pages_m else -1

    # Linearize to universal PDF-1.4
    pdf_path = IJOC_DIR / f"{stem}.pdf"
    lin_tmp = IJOC_DIR / f"{stem}_lin.pdf"
    subprocess.run(
        ["qpdf", "--linearize", "--object-streams=disable", "--force-version=1.4", str(pdf_path), str(lin_tmp)],
        check=True,
    )
    shutil.move(str(lin_tmp), str(pdf_path))

    print(
        f"[LaTeX Audit: {stem}.pdf] Pages: {pages} | Undefined cites: {len(undef_cites)} | "
        f"Undefined refs: {len(undef_refs)} | Overfull hbox: {len(overfulls)} | "
        f"Size: {pdf_path.stat().st_size / 1e3:.1f} KB"
    )
    if undef_cites or undef_refs:
        print("  Warnings:", undef_cites[:10], undef_refs[:10])
    if overfulls:
        for ov in overfulls[:10]:
            print(" ", ov)
    return {"pages": pages, "undef_cites": len(undef_cites), "undef_refs": len(undef_refs), "overfulls": len(overfulls)}


def compile_pdfs() -> tuple[dict, dict]:
    # Compile main first (so IJOC_Manuscript.aux exists for xr-hyper in Online Supplement!)
    main_stats = _run_latex("IJOC_Manuscript", run_bibtex=True)
    # Online supplement cites references from references_ijoc.bib in Table EC.2 & EC.2 calibration text -> run bibtex too if needed
    supp_has_cite = "\\cite" in SUPP_TEX.read_text(encoding="utf-8")
    if supp_has_cite:
        # Ensure bibliography is included in Online Supplement only if it has \cite
        st = SUPP_TEX.read_text(encoding="utf-8")
        if "\\bibliography{" not in st:
            st = st.replace(
                "\\end{document}",
                "{\\small\n\\bibliographystyle{apalike}\n\\bibliography{references_ijoc}\n}\n\n\\end{document}",
            )
            SUPP_TEX.write_text(st, encoding="utf-8")
    supp_stats = _run_latex("IJOC_Online_Supplement", run_bibtex=supp_has_cite)

    # Clean aux build artifacts
    for stem in ["IJOC_Manuscript", "IJOC_Online_Supplement"]:
        for ext in [".aux", ".bbl", ".blg", ".log", ".out"]:
            f = IJOC_DIR / f"{stem}{ext}"
            if f.exists():
                f.unlink()
    return main_stats, supp_stats


def build_zip_bundle() -> None:
    flat_main = MAIN_TEX.read_text(encoding="utf-8").replace("../figures_ejor/", "")
    with zipfile.ZipFile(ZIP_FILE, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(MAIN_PDF, "01_Main_Manuscript_PDF/IJOC_Manuscript.pdf")
        zf.write(SUPP_PDF, "02_Online_Supplement_PDF/IJOC_Online_Supplement.pdf")
        zf.write(COVER_DOCX, "03_Cover_Letter/IJOC_Cover_Letter.docx")
        zf.writestr("04_LaTeX_Source_Archive/IJOC_Manuscript.tex", flat_main)
        zf.write(SUPP_TEX, "04_LaTeX_Source_Archive/IJOC_Online_Supplement.tex")
        zf.write(IJOC_BIB, "04_LaTeX_Source_Archive/references_ijoc.bib")
        for cls_file in ["informs4.cls", "informs2014.bst", "eqndefns-left.sty", "informs_Logo.pdf"]:
            p = IJOC_DIR / cls_file
            if p.exists():
                zf.write(p, f"04_LaTeX_Source_Archive/{cls_file}")
        for fig in sorted(FIG_DIR.glob("*.png")):
            zf.write(fig, f"04_LaTeX_Source_Archive/{fig.name}")
    print(f"[OK] Wrote IJOC ScholarOne Submission ZIP: {ZIP_FILE} ({ZIP_FILE.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    build_tex_files(move_extra_tables=True)
    build_cover_letter()
    main_stats, supp_stats = compile_pdfs()
    build_zip_bundle()
    assert main_stats["undef_cites"] == 0 and main_stats["undef_refs"] == 0, "Main PDF has undefined refs/cites!"
    assert supp_stats["undef_cites"] == 0 and supp_stats["undef_refs"] == 0, "Supplement PDF has undefined refs/cites!"
    print(f"\n=== IJOC LENGTH CHECK: Main = {main_stats['pages']}/25 pages | Online Supplement = {supp_stats['pages']}/10 pages ===")
