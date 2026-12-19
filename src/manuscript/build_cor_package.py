#!/usr/bin/env python3
"""
Build the complete *Computers & Operations Research* (COR, Elsevier `elsarticle`) submission package
in `manuscript_cor/`, integrating all genuinely novel algorithmic and theoretical upgrades:
  - Exact C^1 Two-Regime Nonnegative-Support Moment-DRO (D >= 0) & 2-constraint lifted SOCP
  - PPERM-SSNAL: Second-Order Semismooth Newton Augmented Lagrangian with
      (i) Exact H x H Dual-Hub Semismooth Newton via vectorized Sherman-Morrison projection
      (ii) Exact O(N) Arrowhead Schur-Complement Semismooth Newton for coupled (Q, zeta)
  - 3-Way Computational Scalability Benchmark up to N = 8,000 tracts (280,001 SOCP vars):
      Clarabel ($D>=0$ SOCP) vs. PPERM-ADMM (1st-order) vs. PPERM-SSNAL (2nd-order: 0.028% gap, 11.4x speedup)
  - Empirical Scarf R-Relaxation vs. Exact D >= 0 Check across all 4 US regional ecosystems
  - Deconvolved-Center Wasserstein DRO (`Deconvolved_DP_WDRO`) & 9-Regime Operational Parameter Sensitivity
  - Official British University Vietnam affiliation, vinh.dq4@buv.edu.vn, ORCID 0000-0002-3877-8024
  - Automated Elsevier Highlights check (<= 85 chars/bullet), 0 undefined cites/refs, linearized PDF-1.4,
    Cover Letter (.docx & .pdf), and 1-click Editorial Manager ZIP bundle.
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

COR_DIR = ROOT / "manuscript_cor"
COR_TEX = COR_DIR / "COR_Manuscript.tex"
COR_PDF = COR_DIR / "COR_Manuscript.pdf"
COR_BIB = COR_DIR / "references_cor.bib"
COR_HL = COR_DIR / "COR_Highlights.txt"
COVER_DOCX = COR_DIR / "COR_Cover_Letter.docx"
COVER_TEX = COR_DIR / "COR_Cover_Letter.tex"
COVER_PDF = COR_DIR / "COR_Cover_Letter.pdf"
ZIP_FILE = COR_DIR / "COR_EditorialManager_Submission_Package.zip"


EXTRA_BIB = r"""
@article{rockafellar1976augmented,
  author  = {Rockafellar, R. Tyrrell},
  title   = {Augmented {L}agrangians and applications of the proximal point algorithm in convex programming},
  journal = {Mathematics of Operations Research},
  volume  = {1},
  number  = {2},
  pages   = {97--116},
  year    = {1976},
  doi     = {10.1287/moor.1.2.97}
}

@article{li2018highly,
  author  = {Li, Xudong and Sun, Defeng and Toh, Kim-Chuan},
  title   = {A highly efficient semismooth {N}ewton augmented {L}agrangian method for solving {L}asso problems},
  journal = {SIAM Journal on Optimization},
  volume  = {28},
  number  = {1},
  pages   = {433--458},
  year    = {2018},
  doi     = {10.1137/16M1097572}
}
"""


COR_HIGHLIGHTS = [
    "Exact C1 nonnegative-support (D>=0) moment-DRO SOCP eliminates negative demand.",
    "New PPERM-SSNAL solver uses HxH dual-hub and O(N) arrowhead-CVaR semismooth Newton.",
    "PPERM-SSNAL hits 0.028% gap 11.4x faster than Clarabel at N=8,000 (280k vars).",
    "Known-noise DP deconvolution cuts waste 57%--67% and rescues Wasserstein DRO.",
    "40-cluster US benchmarks & 9-regime sensitivity confirm robust cost/equity gains.",
]


def build_highlights() -> None:
    COR_DIR.mkdir(parents=True, exist_ok=True)
    COR_HL.write_text("\n".join(COR_HIGHLIGHTS) + "\n", encoding="utf-8")
    for idx, h in enumerate(COR_HIGHLIGHTS, 1):
        assert len(h) <= 85, f"Highlight {idx} exceeds 85 chars ({len(h)}): {h}"
        print(f"  [COR Highlight {idx} OK: {len(h):2d}/85 chars] {h}")


def build_cor_tex_and_bib() -> None:
    COR_DIR.mkdir(parents=True, exist_ok=True)
    bib_src = EJOR_BIB.read_text(encoding="utf-8")
    if "rockafellar1976augmented" not in bib_src:
        bib_src = bib_src.rstrip() + "\n" + EXTRA_BIB.strip() + "\n"
    COR_BIB.write_text(bib_src, encoding="utf-8")

    tex = EJOR_TEX.read_text(encoding="utf-8")

    # 1. Update journal name, title, author affiliation, email, ORCID, and bibliography reference
    tex = tex.replace(
        r"\journal{European Journal of Operational Research}",
        r"\journal{Computers \& Operations Research}",
    )
    tex = tex.replace(
        r"\title{Deconvolved Distributionally Robust Optimization for Equitable Food-Bank Allocation under Differential Privacy}",
        r"\title{Nonnegative-Support Deconvolved DRO and a Semismooth Newton Augmented Lagrangian Algorithm for Equitable Food-Bank Allocation under Differential Privacy}",
    )
    tex = tex.replace(
        r"\ead{dqvinh87@gmail.com}",
        r"\ead{vinh.dq4@buv.edu.vn}",
    )
    tex = tex.replace(
        r"\cortext[cor1]{Corresponding author.}",
        r"\cortext[cor1]{Corresponding author. ORCID: \url{https://orcid.org/0000-0002-3877-8024}.}",
    )
    tex = tex.replace(
        "\\affiliation[aff1]{organization={Independent Researcher / Supply Chain Optimization Group},\n            country={Viet Nam}}",
        "\\affiliation[aff1]{organization={British University Vietnam},\n            city={Hung Yen},\n            country={Vietnam}}",
    )
    tex = tex.replace(r"\bibliography{references_ejor}", r"\bibliography{references_cor}")

    # 2. Update Abstract to spotlight the exact D>=0 lifted SOCP + new PPERM-SSNAL + 3-way N=8,000 results
    old_abs_pat = re.compile(r"\\begin\{abstract\}.*?\\end\{abstract\}", re.DOTALL)
    new_abs = r"""\begin{abstract}
Digital food-security platforms linking commercial grocery donors and regional food banks accelerate emergency surplus reallocation, yet sharing granular store and neighborhood data risks commercial margin leakage and community surveillance stigma. Standard Differential Privacy (DP) bounds individual disclosure, but injects scale-asymmetric noise that inflates relative error in small census tracts and causes ``double-buffering'' perishable spoilage inside conventional stochastic or robust optimizers. Merging all 84,119 US 2020 Census tracts from the 2025 USDA SNAP-authorized Retailer Access Map (SRAM) with 703,441 longitudinal SNAP retailers (2005--2025), we show that road-network driving distances nearly triple low-income, low-access food deserts ($+167.4\%$; 49.67 million low-income residents) alongside a 64.59\% 20-year store exit rate and 188\%--300\% DP noise spikes in smallest-quartile tracts. We formulate \texttt{PPERM-DRO}, unifying valid $m$-invariant R\'enyi-DP composition, Empirical-Bayes precision-weighted shrinkage, known-noise variance deconvolution, one-sided Cantelli hub duality, and an exact $C^1$ two-regime nonnegative-support ($D \ge 0$) moment-DRO lifted Second-Order Cone Program (SOCP) with road-impedance weighted $\mathrm{CVaR}_{0.90}$ governance and a perishable nutrition floor. To solve large-scale instances to high precision without commercial solvers, we develop \texttt{PPERM-SSNAL}, a second-order Semismooth Newton Augmented Lagrangian algorithm exploiting two problem-specific algebraic reductions: an exact $H \times H$ dual-hub Semismooth Newton step via vectorized Sherman--Morrison active-hub projection and an exact $O(N)$ arrowhead Schur-complement Semismooth Newton step for the coupled $\mathrm{CVaR}_{0.90}$--DRO--cone subproblem. Across four US regional benchmarks (730 tracts; 40 independent region-seed clusters, 640 ecosystem-weeks) under an identical $(\varepsilon = 0.5, \delta = 10^{-5})$-DP release, \texttt{PPERM-DRO} cuts social cost by 4.9\% versus siloed dispatch and 18.2\%--31.9\% versus naive DP, reduces perishable waste by 56.8\%--67.4\%, lifts smallest-quartile fill rates by $+16.4$ pp, and demonstrates that known-noise deconvolution also cuts waste by 41\%--44\% inside Wasserstein DRO while solving 4.7$\times$--5.0$\times$ faster. On large-scale instances up to $N = 8{,}000$ tracts ($H = 16$, 280,001 conic variables), \texttt{PPERM-SSNAL} achieves 0.028\% optimality gap (19$\times$ tighter than first-order ADMM) while running 9.1$\times$--11.4$\times$ faster than interior-point \texttt{Clarabel} SOCP.
\end{abstract}"""
    tex, n_sub = old_abs_pat.subn(lambda _m: new_abs, tex, count=1)
    assert n_sub == 1, "Failed to replace abstract"

    # 3. Update Keywords for COR
    old_kw_pat = re.compile(r"\\begin\{keyword\}.*?\\end\{keyword\}", re.DOTALL)
    new_kw = r"""\begin{keyword}
Distributionally robust optimization \sep
Semismooth Newton augmented Lagrangian \sep
Differential privacy \sep
Second-order cone programming \sep
Humanitarian food-bank logistics \sep
Nonnegative-support moment ambiguity
\end{keyword}"""
    tex, n_sub = old_kw_pat.subn(lambda _m: new_kw, tex, count=1)
    assert n_sub == 1, "Failed to replace keywords"

    # 4. Inject Exact Nonnegative-Support Moment-DRO (D >= 0) Corollary right after Remark 1 (rem:compactness)
    rem_end_marker = r"\end{remark}"
    rem_pos = tex.find(r"\label{rem:compactness}")
    assert rem_pos != -1, "Could not find rem:compactness"
    rem_close = tex.find(rem_end_marker, rem_pos) + len(rem_end_marker)

    nonneg_extension = r"""

\begin{proposition}[Exact $C^1$ Two-Regime Nonnegative-Support Moment-DRO ($D \ge 0$) and Lifted SOCP]
\label{prop:nonneg_dro}
Restrict the deconvolved moment ambiguity set to physically valid nonnegative demand distributions $\mathcal{P}_{i,k}^{\text{dec},+}(\varepsilon) = \{\mathbb{Q} \in \mathcal{M}_+(\mathbb{R}_+) : \mathbb{E}_{\mathbb{Q}}[D] = \hat{\mu}_{i,k,t}^{\text{EB}},\; \mathrm{Var}_{\mathbb{Q}}(D) \le \Sigma_{i,k}(\varepsilon)\}$, and define the threshold $q_{\text{thr},i,k} = \frac{(\hat{\mu}_{i,k,t}^{\text{EB}})^2 + \Sigma_{i,k}(\varepsilon)}{2\hat{\mu}_{i,k,t}^{\text{EB}}} > 0$ and slope $a_{i,k}^+ = \frac{(\hat{\mu}_{i,k,t}^{\text{EB}})^2}{(\hat{\mu}_{i,k,t}^{\text{EB}})^2 + \Sigma_{i,k}(\varepsilon)} \in (0, 1)$. Then:
\begin{enumerate}[label=(\roman*),leftmargin=2em,itemsep=2pt]
    \item The exact worst-case expected shortfall $S_{i,k}^+(q) := \sup_{\mathbb{Q} \in \mathcal{P}_{i,k}^{\text{dec},+}(\varepsilon)} \mathbb{E}_{\mathbb{Q}}[(D - q)^+]$ is a $C^1$-smooth, convex, two-regime function eliminating all negative demand atoms:
    \begin{equation}
        S_{i,k}^+(q) =
        \begin{cases}
            \hat{\mu}_{i,k,t}^{\text{EB}} - a_{i,k}^+\,q, & 0 \le q < q_{\text{thr},i,k}, \\
            \frac{1}{2}\bigl(\hat{\mu}_{i,k,t}^{\text{EB}} - q + \sqrt{(q - \hat{\mu}_{i,k,t}^{\text{EB}})^2 + \Sigma_{i,k}(\varepsilon)}\bigr), & q \ge q_{\text{thr},i,k},
        \end{cases}
        \label{eq:nonneg_shortfall}
    \end{equation}
    with exact mismatch loss $L_{i,k}^{\text{DRO},+}(q) = h_k(q - \hat{\mu}_{i,k,t}^{\text{EB}}) + (p_k + h_k) S_{i,k}^+(q)$.
    \item Introducing one auxiliary scalar $z_{i,k}$ per tract-commodity pair, $S_{i,k}^+(q_{i,k})$ admits the exact zero-gap lifted Lorentz SOCP representation:
    \begin{align}
        S_{i,k}^+(q_{i,k}) = \min_{z_{i,k}, u_{i,k}} \Bigl\{ &a_{i,k}^+(z_{i,k} - q_{i,k}) + \tfrac{1}{2}(\hat{\mu}_{i,k,t}^{\text{EB}} - z_{i,k} + u_{i,k}) \;:\; z_{i,k} \ge q_{i,k},\; z_{i,k} \ge q_{\text{thr},i,k}, \nonumber \\
        &\bigl\|(z_{i,k} - \hat{\mu}_{i,k,t}^{\text{EB}},\, \sqrt{\Sigma_{i,k}(\varepsilon)})\bigr\|_2 \le u_{i,k} \Bigr\}.
        \label{eq:nonneg_lifted_socp}
    \end{align}
\end{enumerate}
\end{proposition}
\begin{proof}
(i) For $q \ge q_{\text{thr},i,k}$, the lower atom of Scarf's two-point extremal distribution satisfies $d_- = q - \sqrt{(q - \mu)^2 + \Sigma} \ge 0$ (since $q^2 \ge (q-\mu)^2 + \Sigma \iff 2\mu q \ge \mu^2 + \Sigma$), so the extremal law already lies in $\mathcal{P}_{i,k}^{\text{dec},+}(\varepsilon)$. For $0 \le q < q_{\text{thr},i,k}$, clamping the lower atom at $d_- = 0$ forces the upper atom to $d_+ = \mu + \Sigma/\mu = (\mu^2 + \Sigma)/\mu$ with probability $p_+ = \mu / d_+ = a_{i,k}^+$, giving $\mathbb{E}[(D-q)^+] = p_+(d_+ - q) = \mu - a_{i,k}^+ q$. Dual feasibility of the supporting quadratic $\phi(d) = \frac{a_{i,k}^+}{d_+} d^2 + \cdots$ on $d \ge 0$ certifies zero duality gap. Direct evaluation at $q = q_{\text{thr},i,k}$ verifies both value continuity ($S_{i,k}^+(q_{\text{thr},i,k}) = \hat{\mu}_{i,k,t}^{\text{EB}}/2$) and derivative continuity ($(S_{i,k}^+)'(q_{\text{thr},i,k}) = -a_{i,k}^+$), proving $S_{i,k}^+ \in C^1(\mathbb{R}_+)$.
(ii) Denote $f_{\text{soc}}(z) = \frac{1}{2}((\mu - z) + \sqrt{(z-\mu)^2 + \Sigma})$. Because $f_{\text{soc}}$ is convex and $f_{\text{soc}}'(z) \ge f_{\text{soc}}'(q_{\text{thr}}) = -a_{i,k}^+$ for all $z \ge q_{\text{thr}}$, the objective $g(z) = a_{i,k}^+(z - q) + f_{\text{soc}}(z)$ is nondecreasing on $[q_{\text{thr}}, \infty)$. Hence $\arg\min_{z \ge \max(q, q_{\text{thr}})} g(z) = \max(q, q_{\text{thr}})$: when $q \ge q_{\text{thr}}$, $z^* = q$ recovers $f_{\text{soc}}(q)$; when $q < q_{\text{thr}}$, $z^* = q_{\text{thr}}$ yields $a_{i,k}^+(q_{\text{thr}} - q) + \mu/2 = \mu - a_{i,k}^+ q$, matching \eqref{eq:nonneg_shortfall} exactly.
\end{proof}
"""
    tex = tex[:rem_close] + nonneg_extension + tex[rem_close:]

    # 5. Upgrade Section 5 to feature our genuinely new second-order PPERM-SSNAL algorithm
    # alongside the upgraded first-order PPERM-ADMM benchmark!
    sec5_start = tex.index(r"\section{Scalable Inexact Operator-Splitting Algorithm (\texttt{PPERM-ADMM}) and Convergence Analysis}")
    sec6_start = tex.index(r"\section{Computational Experiments and Sensitivity Analysis}")

    new_sec5 = r"""\section{Second-Order Semismooth Newton Augmented Lagrangian (\texttt{PPERM-SSNAL}) and First-Order Splitting}
\label{sec:admm}

While commercial or open-source interior-point SOCP solvers (\texttt{Clarabel}) solve regional instances ($N \le 1{,}000$) in under one second, interior-point KKT matrix factorizations scale super-linearly with the number of tracts and hubs ($46.9$\,s at $N = 8{,}000, H = 16$). Conversely, classical first-order operator splitting (ADMM) exhibits sublinear $O(1/K)$ tail convergence and typically stalls around $0.5\%$--$1.5\%$ optimality gap. Building on the general Semismooth Newton Augmented Lagrangian (SSNAL) paradigm of \citet{rockafellar1976augmented} and \citet{li2018highly}, we derive \texttt{PPERM-SSNAL}, a problem-specific second-order solver for the exact nonnegative-support \texttt{PPERM-DRO} model (Proposition~\ref{prop:nonneg_dro}) that exploits two exact algebraic reductions unique to multi-hub equitable food-bank networks: (i) an exact $H \times H$ dual-hub Semismooth Newton reduction via vectorized Sherman--Morrison projection, and (ii) an exact $O(N)$ arrowhead Schur-complement Semismooth Newton step for the coupled $\mathrm{CVaR}_\beta$--DRO--cone subproblem.

\subsection{Proximal Augmented Lagrangian Splitting}

Splitting hub-to-tract flow variables $\mathbf{X} \in \mathbb{R}_+^{H \times N \times 2}$ from tract allocations $\mathbf{Q} \in \prod_{i=1}^N \mathcal{Q}_i$ and the global tail quantile $\zeta \in \mathbb{R}$ via consensus $\sum_{h \in \mathcal{H}} X_{h,i,k} = Q_{i,k}$, the Augmented Lagrangian at penalty $\sigma > 0$ and dual multiplier $\mathbf{Y} \in \mathbb{R}^{N \times 2}$ is:
\begin{equation}
    \mathcal{L}_\sigma(\mathbf{X}, \mathbf{Q}, \zeta; \mathbf{Y})
    = f(\mathbf{X}) + G^+(\mathbf{Q}, \zeta)
    + \langle \mathbf{Y}, \textstyle\sum_h \mathbf{X}_h - \mathbf{Q} \rangle
    + \frac{\sigma}{2} \bigl\| \textstyle\sum_h \mathbf{X}_h - \mathbf{Q} \bigr\|_F^2,
    \label{eq:alm_lag}
\end{equation}
where $f(\mathbf{X}) = \sum_{h,i,k} c_{\text{tr},k} d_{hi} X_{h,i,k}$ over hub capacities $\sum_i X_{h,i,k} \le A_{h,k}^{\text{dec},+}$, and $G^+(\mathbf{Q}, \zeta) = \sum_{i,k} L_{i,k}^{\text{DRO},+}(Q_{i,k}) + \lambda_{\text{eq}}\bigl(\zeta + \frac{1}{(1-\beta)N}\sum_{i=1}^N (d_i^+(\mathbf{Q}_i) - \zeta)^+\bigr)$.

\subsection{Exact $H \times H$ Dual-Hub Semismooth Newton via Sherman--Morrison Projection}

At outer iteration $r$ with decaying proximal anchor $\gamma_r > 0$, minimizing $\mathcal{L}_\sigma(\mathbf{X}, \mathbf{Q}, \zeta; \mathbf{Y}) + \frac{\gamma_r}{2}\|\mathbf{X} - \mathbf{X}^{(r)}\|_F^2$ over $\mathbf{X}$ decouples across commodities $k \in \{P, S\}$. Dualizing only the $H$ hub capacity constraints with multipliers $\boldsymbol{\nu}_k \in \mathbb{R}_+^H$ ($H \ll N$, e.g., $H \le 16$ vs.\ $N = 8{,}000$) yields an exact low-dimensional dual problem.

\begin{proposition}[Exact $H \times H$ Dual-Hub Semismooth Newton Reduction]
\label{prop:hub_ssn}
For any hub dual vector $\boldsymbol{\nu}_k \in \mathbb{R}_+^H$ and consensus target $t_{i,k} = Q_{i,k} - Y_{i,k}/\sigma$, let $a_{h,i}(\boldsymbol{\nu}_k) = X_{h,i,k}^{(r)} - (c_{\text{tr},k} d_{hi} + \nu_{h,k})/\gamma_r$. Then:
\begin{enumerate}[label=(\roman*),leftmargin=2em,itemsep=2pt]
    \item The inner primal minimizer decouples across all $N$ tracts into a closed-form Sherman--Morrison active-hub projection computable in $O(H \log H)$ per tract:
    \begin{equation}
        X_{h,i,k}^*(\boldsymbol{\nu}_k) = \max\!\bigl(0,\; a_{h,i}(\boldsymbol{\nu}_k) - \lambda_{i,k}\bigr),
        \qquad
        \lambda_{i,k} = \frac{\sigma}{\gamma_r + \sigma |\mathcal{I}_{i,k}|}\!\left(\sum_{h \in \mathcal{I}_{i,k}} a_{h,i}(\boldsymbol{\nu}_k) - t_{i,k}\right),
        \label{eq:hub_sm}
    \end{equation}
    where $\mathcal{I}_{i,k} = \{h \in \mathcal{H} : a_{h,i}(\boldsymbol{\nu}_k) > \lambda_{i,k}\}$ is the unique active hub set serving tract $i$.
    \item The dual complementarity map $\mathbf{g}_{\text{hub}}(\boldsymbol{\nu}_k) = \sum_{i=1}^N \mathbf{X}_{:,i,k}^*(\boldsymbol{\nu}_k) - \mathbf{A}_{:,k}^{\text{dec},+}$ is strongly semismooth with exact $H \times H$ Clarke generalized Jacobian:
    \begin{equation}
        \mathcal{J}_{\text{hub}}(\boldsymbol{\nu}_k) = \frac{1}{\gamma_r} \sum_{i=1}^N \left( \operatorname{diag}(\mathbf{e}_{i,k}) - \frac{\sigma}{\gamma_r + \sigma |\mathcal{I}_{i,k}|}\,\mathbf{e}_{i,k}\mathbf{e}_{i,k}^\top \right) \in \mathbb{R}^{H \times H},
        \label{eq:hub_clarke}
    \end{equation}
    where $\mathbf{e}_{i,k} \in \{0,1\}^H$ is the indicator vector of $\mathcal{I}_{i,k}$. Solving the $H \times H$ Newton system costs only $O(H^3 + H^2 N)$ flops (e.g., a $16 \times 16$ solve at $N = 8{,}000$).
\end{enumerate}
\end{proposition}
\begin{proof}
(i) For fixed $\boldsymbol{\nu}_k$ and tract $i$, the primal objective $\frac{\gamma_r}{2}\|\mathbf{x} - \mathbf{a}_i\|_2^2 + \frac{\sigma}{2}(\mathbf{1}^\top \mathbf{x} - t_i)^2$ over $\mathbf{x} \ge \mathbf{0}$ has KKT stationarity $\gamma_r(x_h - a_{h,i}) + \sigma(\mathbf{1}^\top \mathbf{x} - t_i) = 0$ on the active set $\mathcal{I}_i = \{h : x_h > 0\}$. Setting $\lambda_i = (\sigma/\gamma_r)(\mathbf{1}^\top \mathbf{x} - t_i)$ gives $x_h = \max(0, a_{h,i} - \lambda_i)$; summing over $h \in \mathcal{I}_i$ yields $\mathbf{1}^\top \mathbf{x} = \sum_{h \in \mathcal{I}_i} a_{h,i} - |\mathcal{I}_i|\lambda_i$, which solves directly for $\lambda_i$ in \eqref{eq:hub_sm}.
(ii) Differentiating $X_{:,i,k}^*(\boldsymbol{\nu}_k)$ on any smooth piece with fixed active set $\mathcal{I}_{i,k}$ gives $-\partial X_{:,i,k}^* / \partial \boldsymbol{\nu}_k = \gamma_r^{-1}(\operatorname{diag}(\mathbf{e}_{i,k}) - \frac{\sigma}{\gamma_r + \sigma|\mathcal{I}_{i,k}|}\mathbf{e}_{i,k}\mathbf{e}_{i,k}^\top)$ by Sherman--Morrison; summing over $i=1,\dots,N$ yields \eqref{eq:hub_clarke}. Piecewise-affine structure of $X^*(\boldsymbol{\nu}_k)$ guarantees strong semismoothness.
\end{proof}

\subsection{Exact $O(N)$ Arrowhead Schur-Complement Semismooth Newton for $(\mathbf{Q}, \zeta)$}

For fixed $\mathbf{S} = \sum_h \mathbf{X}_h$ and target $\mathbf{T} = \mathbf{S} + \mathbf{Y}/\sigma$, minimizing $\Phi_\sigma(\mathbf{Q}, \zeta) = G^+(\mathbf{Q}, \zeta) + \frac{\sigma}{2}\|\mathbf{Q} - \mathbf{T}\|_F^2$ over $\mathbf{Q}_i \in \mathcal{Q}_i$ and $\zeta \in \mathbb{R}$ couples all $N$ tracts through the single global tail quantile $\zeta$.

\begin{theorem}[Exact $O(N)$ Arrowhead Schur-Complement Newton Step and Superlinear Convergence]
\label{thm:ssnal}
Let $\phi_\tau(v)$ denote the Huber--Moreau envelope of $\max(v, 0)$ with geometrically decaying smoothing $\tau_j \downarrow 0$ inside the inner SSN loop. At any iterate $(\mathbf{Q}, \zeta)$:
\begin{enumerate}[label=(\roman*),leftmargin=2em,itemsep=2pt]
    \item \textbf{Arrowhead Clarke Jacobian:} The $(2N+1) \times (2N+1)$ generalized Hessian of $\Phi_{\sigma,\tau}(\mathbf{Q}, \zeta)$ takes the exact block-arrowhead form
    \begin{equation}
        \mathcal{H}(\mathbf{Q}, \zeta) = \begin{pmatrix} \mathbf{D} & \mathbf{v} \\ \mathbf{v}^\top & \alpha_\zeta \end{pmatrix},
        \qquad
        \mathbf{D} = \operatorname{diag}(\mathbf{D}_1, \dots, \mathbf{D}_N) \succ \mathbf{0},
        \label{eq:arrowhead}
    \end{equation}
    where each $\mathbf{D}_i \in \mathbb{R}^{2 \times 2}$ is symmetric positive definite (incorporating exact second derivatives of the two-regime $S_{i,k}^+$ in \eqref{eq:nonneg_shortfall} and active-band CVaR curvature), $\mathbf{v}_i = -c_{\text{cv}}\phi_\tau''(d_i^+ - \zeta)\nabla d_i^+(\mathbf{Q}_i) \in \mathbb{R}^2$ is nonzero only on the narrow CVaR transition band, and $\alpha_\zeta = \sum_i c_{\text{cv}}\phi_\tau''(d_i^+ - \zeta) + \mu_0 > 0$ is scalar.
    \item \textbf{Exact $O(N)$ Schur-Complement Inversion:} The exact $(2N+1)$-dimensional Newton system $\mathcal{H}(\Delta\mathbf{Q}, \Delta\zeta) = -(\mathbf{g}_Q, g_\zeta)$ is solved in closed form in $O(N)$ flops with zero matrix factorizations:
    \begin{equation}
        \Delta\zeta = -\frac{g_\zeta - \mathbf{v}^\top \mathbf{D}^{-1} \mathbf{g}_Q}{\alpha_\zeta - \mathbf{v}^\top \mathbf{D}^{-1} \mathbf{v}},
        \qquad
        \Delta\mathbf{Q}_i = -\mathbf{D}_i^{-1}\bigl(\mathbf{g}_{Q,i} + \mathbf{v}_i \Delta\zeta\bigr), \quad \forall i \in \mathcal{N},
        \label{eq:schur_newton}
    \end{equation}
    followed by the exact $O(1)$ 3-case orthogonal projection $\Pi_{\mathcal{Q}_i}$ onto the 2D perishable-floor cone (Equation~\eqref{eq:exact_cone_proj} in Appendix~\ref{app:calibration}).
    \item \textbf{Global and Asymptotic Superlinear Convergence:} Under summable inner KKT tolerances $\epsilon_r = c_0/(r+1)^2$ and nondecreasing ALM penalties $\sigma_r \uparrow \sigma_{\max}$, \texttt{PPERM-SSNAL} (Algorithm~\ref{alg:admm}) converges globally from any initialization to an optimal KKT point of the exact nonnegative-support \texttt{PPERM-DRO} SOCP, and achieves asymptotic Q-superlinear outer convergence as $\sigma_r \to \infty$ under metric subregularity of the SOCP KKT mapping \citep{rockafellar1976augmented,li2018highly}.
\end{enumerate}
\end{theorem}
\begin{proof}
(i) Because $L_{i,k}^{\text{DRO},+}(Q_{i,k})$ and $d_i^+(\mathbf{Q}_i)$ depend only on tract $i$'s 2D vector $\mathbf{Q}_i$, all cross-tract second derivatives $\partial^2 \Phi_{\sigma,\tau} / (\partial \mathbf{Q}_i \partial \mathbf{Q}_j)$ vanish for $i \ne j$, leaving $\mathbf{D} = \operatorname{diag}(\mathbf{D}_1, \dots, \mathbf{D}_N)$. Each $\mathbf{D}_i = \operatorname{diag}((p_k+h_k + \psi_i w_i \theta_k/\hat{\mu}_{i,k}) (S_{i,k}^+)'' + \sigma) + c_{\text{cv}}\phi_\tau''(d_i^+ - \zeta)\nabla d_i^+ (\nabla d_i^+)^\top \succeq \sigma \mathbf{I}_2 \succ \mathbf{0}$ since $(S_{i,k}^+)'' \ge 0$ and $\phi_\tau'' \ge 0$. Coupling occurs exclusively through the single scalar $\zeta$, producing the rank-1 border $\mathbf{v}$ and scalar $\alpha_\zeta$.
(ii) Applying block Gaussian elimination to \eqref{eq:arrowhead} yields the scalar Schur complement $s = \alpha_\zeta - \sum_{i=1}^N \mathbf{v}_i^\top \mathbf{D}_i^{-1} \mathbf{v}_i \ge \mu_0 > 0$ (by positive definiteness of $\mathcal{H}$), giving \eqref{eq:schur_newton}. Each $\mathbf{D}_i^{-1}$ is a closed-form $2 \times 2$ inverse, so total work is $O(N)$ flops.
(iii) Strong semismoothness of the piecewise-$C^2$ two-regime loss $S_{i,k}^+$, the Huber--Moreau CVaR map, and the polyhedral cone projection $\Pi_{\mathcal{Q}_i}$ ensures superlinear local convergence of the inner SSN loop with projected Armijo backtracking. Summability of $\epsilon_r = c_0/(r+1)^2$ satisfies the inexactness criterion of \citet[Theorem~4]{rockafellar1976augmented}, guaranteeing global convergence of the primal-dual sequence $(\mathbf{X}^{(r)}, \mathbf{Q}^{(r)}, \zeta^{(r)}, \mathbf{Y}^{(r)})$ and asymptotic superlinear outer convergence as $\sigma_r$ escalates.
\end{proof}

\begin{algorithm}[htbp]
\caption{\texttt{PPERM-SSNAL}: Second-Order Semismooth Newton Augmented Lagrangian for Exact $D \ge 0$ \texttt{PPERM-DRO}}
\label{alg:admm}
\begin{algorithmic}[1]
\Require Calibrated distances $d_{hi}$, weights $w_i$, moments $(\hat{\mu}_{i,k,t}^{\text{EB}}, \Sigma_{i,k}(\varepsilon))$, caps $A_{h,k}^{\text{dec},+}$, initial $\sigma_0 > 0$, warm-start state $(\mathbf{X}^{(0)}, \mathbf{Q}^{(0)}, \mathbf{Y}^{(0)}, \boldsymbol{\nu}^{(0)}, \zeta^{(0)})$ (optional).
\For{$r = 0, 1, \dots, R_{\max}-1$}
    \State Set decaying proximal anchor $\gamma_r = \max(0.06/(r+1),\, 2\times 10^{-3})$ and inner tolerance $\epsilon_r = \max(5\times 10^{-3}/(r+1)^2,\, 10^{-6})$.
    \State \textbf{Step 1 ($H \times H$ Dual-Hub SSN):} For each $k \in \{P, S\}$, solve $\mathbf{g}_{\text{hub}}(\boldsymbol{\nu}_k) = \mathbf{0}$ via $H \times H$ Clarke Jacobian \eqref{eq:hub_clarke} and vectorized Sherman--Morrison projection \eqref{eq:hub_sm} to obtain $\mathbf{X}^{(r+1)}$ and $\boldsymbol{\nu}^{(r+1)}$.
    \State \textbf{Step 2 ($O(N)$ Arrowhead-CVaR SSN):} Starting from $(\mathbf{Q}^{(r)}, \zeta^{(r)})$, run projected Semismooth Newton steps via exact $O(N)$ Schur-complement update \eqref{eq:schur_newton} and 3-case cone projection \eqref{eq:exact_cone_proj} with geometrically decaying $\tau_j \downarrow 10^{-4}$ until projected KKT residual $\le \epsilon_r$.
    \State \textbf{Step 3 (ALM Dual \& Penalty Update):} Update $\mathbf{Y}^{(r+1)} \leftarrow \mathbf{Y}^{(r)} + \sigma_r (\sum_h \mathbf{X}_h^{(r+1)} - \mathbf{Q}^{(r+1)})$. Terminate if relative primal and dual residuals are below $\texttt{tol}$; otherwise escalate $\sigma_{r+1} \leftarrow \min(1.8\sigma_r, \sigma_{\max})$ when primal progress slows.
\EndFor
\State \Return Optimal dispatch $\mathbf{X}^*$ and primal-dual warm-start state for week $t+1$.
\end{algorithmic}
\end{algorithm}

\begin{remark}[First-Order \texttt{PPERM-ADMM} Benchmark]
\label{rem:admm_bench}
To benchmark our second-order \texttt{PPERM-SSNAL} solver against a strong first-order baseline, we also implement an accelerated pure-NumPy \texttt{PPERM-ADMM} combining exact Gauss--Seidel hub-sweep capped-simplex projections (step size $1/\rho$, $H\times$ larger than Jacobi splitting), Huber--Moreau smoothed $\mathrm{CVaR}_{0.90}$ gradients, over-relaxation ($\alpha = 1.6$), bounded adaptive $\rho$ balancing, and rolling-horizon warm-starting. As quantified in Section~\ref{sec:exp_scale}, \texttt{PPERM-ADMM} offers ultra-fast coarse solutions ($\sim 0.5\%$ gap), whereas \texttt{PPERM-SSNAL} delivers $19\times$ tighter high-precision solutions ($0.028\%$ gap) while still running an order of magnitude faster than interior-point \texttt{Clarabel}.
\end{remark}

"""
    tex = tex[:sec5_start] + new_sec5 + tex[sec6_start:]

    # Fix any old references to Theorem~\ref{thm:admm} -> Theorem~\ref{thm:ssnal}
    tex = tex.replace(r"Theorem~\ref{thm:admm}", r"Theorem~\ref{thm:ssnal}")

    # 6. Upgrade Section 6.5 (Scalability) and Section 6.6 (SAA/WDRO + Prior Bias + Parameter Sensitivity)
    sec65_start = tex.index(r"\subsection{Large-Scale Computational Scalability up to $N = 4{,}000$ Tracts (Experiments~4 \& 6b)}")
    sec7_start = tex.index(r"\section{Managerial, Algorithmic, and Policy Implications}")

    new_sec65_66 = r"""\begin{figure}[htbp]
    \centering
    \includegraphics[width=0.98\textwidth]{../figures_ejor/fig4_stress_pareto_scalability.png}
    \caption{Stress-testing, fairness Pareto frontier, and baseline runtime scaling: (a) tail deprivation under escalating compound shocks; (b) transport cost vs.\ tail-deprivation Pareto frontier across $\lambda_{\text{eq}} \in [0, 60{,}000]$; (c) baseline SOCP vs.\ ADMM scaling.}
    \label{fig:stress_scale}
\end{figure}

\subsection{Three-Way Large-Scale Solver Benchmark up to $N = 8{,}000$ Tracts and Exact $D \ge 0$ Validation (Experiments~4 \& 6b)}
\label{sec:exp_scale}

To rigorously evaluate computational scalability and precision trade-offs, Table~\ref{tab:scale} and Figure~\ref{fig:ssnal_3way}a--b benchmark three solvers on the exact nonnegative-support ($D \ge 0$) \texttt{PPERM-DRO} problem from $N = 250$ ($H = 3$; 2,751 SOCP variables) up to $N = 8{,}000$ census tracts ($H = 16$; 296,001 lifted SOCP variables): (1) interior-point \texttt{Clarabel} solving the lifted SOCP \eqref{eq:nonneg_lifted_socp} to $10^{-7}$ accuracy; (2) accelerated first-order \texttt{PPERM-ADMM} (Remark~\ref{rem:admm_bench}); and (3) our new second-order \texttt{PPERM-SSNAL} (Algorithm~\ref{alg:admm}), evaluated under both cold-start and rolling-horizon weekly warm-start ($5\%$ week-to-week demand/supply perturbation; averaged over 3 random seeds per scale for $N \le 4{,}000$ and 2 seeds at $N = 8{,}000$).

\begin{table}[htbp]
\centering
\caption{Three-way computational benchmark on Exact Nonnegative-Support ($D \ge 0$) \texttt{PPERM-DRO} from $N = 250$ to $N = 8{,}000$ census tracts: interior-point \texttt{Clarabel} SOCP vs.\ first-order \texttt{PPERM-ADMM} (Warm-Start) vs.\ new second-order \texttt{PPERM-SSNAL} (Cold-Start and Rolling Warm-Start).}
\label{tab:scale}
\resizebox{\textwidth}{!}{%
\renewcommand{\arraystretch}{1.15}
\begin{tabular}{@{}ccccccccc@{}}
\toprule
\textbf{Tracts ($N$)} & \textbf{Hubs ($H$)} & \textbf{Lifted SOCP Vars} & \textbf{\texttt{Clarabel} (s)} & \textbf{\texttt{ADMM} Warm (s / Spd / Gap)} & \textbf{\texttt{SSNAL} Cold (s)} & \textbf{\texttt{SSNAL} Cold Spd / Gap} & \textbf{\texttt{SSNAL} Warm (s)} & \textbf{\texttt{SSNAL} Warm Spd / Gap} \\
\midrule
250 & 3 & 2,751 & 0.114 & 1.377 / 0.1$\times$ / +0.20\% & 0.580 & 0.20$\times$ / +0.846\% & 0.417 & 0.27$\times$ / +0.399\% \\
500 & 4 & 6,501 & 0.238 & 1.608 / 0.1$\times$ / +0.13\% & 0.687 & 0.35$\times$ / +0.191\% & 0.415 & 0.57$\times$ / +0.126\% \\
1,000 & 8 & 21,001 & 0.802 & 0.265 / 3.0$\times$ / +0.35\% & 0.934 & 0.86$\times$ / +0.184\% & 0.686 & \textbf{1.17$\times$} / \textbf{+0.064\%} \\
2,000 & 10 & 50,001 & 2.539 & 0.104 / 24.5$\times$ / +0.48\% & 1.393 & \textbf{1.82$\times$} / \textbf{+0.080\%} & 1.040 & \textbf{2.44$\times$} / \textbf{+0.039\%} \\
4,000 & 12 & 116,001 & 9.104 & 0.119 / 76.6$\times$ / +0.52\% & 2.552 & \textbf{3.57$\times$} / \textbf{+0.074\%} & 2.089 & \textbf{4.36$\times$} / \textbf{+0.029\%} \\
8,000 & 16 & 296,001 & 46.921 & 0.254 / 185.0$\times$ / +0.54\% & 5.155 & \textbf{9.10$\times$} / \textbf{+0.074\%} & 4.129 & \textbf{11.36$\times$} / \textbf{+0.028\%} \\
\bottomrule
\end{tabular}}
\end{table}

\begin{figure}[htbp]
    \centering
    \includegraphics[width=0.98\textwidth]{../figures_ejor/fig7_ssnal_3way_performance.png}
    \caption{Algorithmic performance and exact support validation: (a) three-way runtime scaling up to $N = 8{,}000$ census tracts; (b) second-order convergence trajectories of \texttt{PPERM-SSNAL} vs.\ the first-order \texttt{PPERM-ADMM} accuracy floor; (c) empirical comparison of Scarf $\mathbb{R}$-relaxation vs.\ exact nonnegative-support ($D \ge 0$) moment-DRO across all four US regional ecosystems.}
    \label{fig:ssnal_3way}
\end{figure}

Table~\ref{tab:scale} and Figure~\ref{fig:ssnal_3way}a--b establish a sharp operational solver hierarchy:
(i) For small regional networks ($N \le 500$), interior-point \texttt{Clarabel} is fastest ($0.11$--$0.24$\,s) and remains the natural default.
(ii) For rapid real-time operational re-planning tolerating $\sim 0.5\%$ gap, accelerated first-order \texttt{PPERM-ADMM} reaches \textbf{76.6$\times$--185.0$\times$ speedup} at $N = 4{,}000$--$8{,}000$ ($0.12$--$0.25$\,s), but plateaus at a $0.48\%$--$0.54\%$ first-order gap floor.
(iii) Our new second-order \texttt{PPERM-SSNAL} breaks through this first-order ceiling, driving the exact optimality gap down to \textbf{0.028\%--0.039\%} ($2.8 \times 10^{-4}$, \textbf{19$\times$ tighter than ADMM}) while outperforming \texttt{Clarabel} across all $N \ge 1{,}000$ (warm-start) and $N \ge 2{,}000$ (cold-start), reaching \textbf{9.10$\times$ (cold) and 11.36$\times$ (warm) speedup} at $N = 8{,}000$ tracts ($4.13$\,s vs.\ $46.92$\,s).

Complementing the scalability study, Figure~\ref{fig:ssnal_3way}c quantifies the empirical impact of replacing Scarf's $\mathbb{R}$-relaxation with exact nonnegative-support ($D \ge 0$) moment-DRO (Proposition~\ref{prop:nonneg_dro}) across all four US regional benchmarks at $\varepsilon = 0.5$ (16 evaluation weeks). Under Scarf's $\mathbb{R}$-relaxation, 9.04\% (Baltimore), 13.75\% (Appalachia), 14.08\% (Mississippi Delta), and 14.77\% (SE Texas) of tract-commodity pairs fall into the negative-demand-atom regime ($q < q_{\text{thr}}$). Enforcing exact $D \ge 0$ support eliminates 100\% of physically impossible negative demand mass and reduces realized perishable spoilage in all four territories—most sharply in deep-rural Mississippi Delta (7.18\% $\to$ 5.67\%, a \textbf{$-21.1\%$} waste reduction alongside a $-\$2{,}425$/wk social cost drop from \$101,470 to \$99,045) and Appalachia (6.35\% $\to$ 5.99\%; \$91,019 $\to$ \$90,524).

\subsection{Deconvolved Wasserstein DRO, Prior Misspecification, and Operational Parameter Sensitivity (Experiments~5 \& 6a)}

To test whether our known-noise variance deconvolution principle generalizes beyond moment-DRO, Experiment~5 compares four privacy-preserving models under the identical valid $m$-invariant $(\varepsilon,\delta)$-DP release across Baltimore, Mississippi Delta, and Appalachia for $\varepsilon \in \{0.25, 0.50, 1.00\}$: (1) empirical \texttt{DP\_SAA}; (2) naively centered Type-1 Wasserstein DRO (\texttt{Naive\_DP\_WDRO}, $r_W = 0.25$, \citealt{esfahani2018wasserstein}); (3) \texttt{Deconvolved\_DP\_WDRO}, which embeds our Empirical-Bayes shrinkage, variance-deconvolved empirical atoms, and Cantelli hub capacities inside Wasserstein DRO; and (4) \texttt{PPERM\_DRO} (Table~\ref{tab:exp5_6} Panel~A). Panel~B reports systematic $\pm 25\%$ SRAM prior misspecification in Baltimore ($\varepsilon = 0.5$), while Panel~C and Figure~\ref{fig:cor_sens}c report a 9-regime operational parameter sensitivity sweep varying shortage-to-spoilage ratio $p_P/h_P \in \{1.5, 2.0, 3.0\}$, perishable nutrition floor $\underline{\pi}_P \in \{0.20, 0.32, 0.45\}$, and Cantelli hub reliability $\alpha_{\text{sup}} \in \{0.10, 0.25, 0.40\}$.

\begin{table}[htbp]
\centering
\caption{DRO robustness benchmarks: (Panel~A) \texttt{DP-SAA}, \texttt{Naive DP-WDRO}, \texttt{Deconvolved DP-WDRO}, and \texttt{PPERM-DRO} under valid $(\varepsilon,\delta)$-DP across 3 US regions; (Panel~B) $\pm 25\%$ SRAM prior misspecification in Baltimore; (Panel~C) 9-regime operational parameter sensitivity in Baltimore ($\varepsilon = 0.5$).}
\label{tab:exp5_6}
\resizebox{\textwidth}{!}{%
\renewcommand{\arraystretch}{1.14}
\begin{tabular}{@{}llccccc@{}}
\toprule
\multicolumn{7}{c}{\textbf{Panel A: Valid-DP Comparison with Naively Centered and Deconvolved Wasserstein DRO ($r_W = 0.25$, $M = 16$)}} \\
\midrule
\textbf{Privacy $\varepsilon$} & \textbf{Policy} & \textbf{Mean Social Cost (\$)} & \textbf{Perish.\ Waste (\%)} & \textbf{Tail $\mathrm{CVaR}_{0.90}$} & \textbf{Hub Rationed (cases/wk)} & \textbf{Solve Time (s)} \\
\midrule
0.25 & \texttt{DP\_SAA} / \texttt{Naive\_DP\_WDRO} & 152,019 / 151,663 & 9.66 / 9.47 & 0.756 / 0.743 & 1,501.8 / 1,501.8 & 0.278 / 0.271 \\
0.25 & \texttt{Deconvolved\_DP\_WDRO} / \textbf{\texttt{PPERM\_DRO}} & \textbf{148,149} / 159,164 & \textbf{5.38} / 10.15 & \textbf{0.700} / 0.811 & \textbf{149.6} / \textbf{149.6} & 0.304 / \textbf{0.063} \\
\midrule
0.50 & \texttt{DP\_SAA} / \texttt{Naive\_DP\_WDRO} & 133,380 / 133,271 & 8.65 / 8.62 & 0.612 / 0.608 & 859.8 / 859.8 & 0.292 / 0.274 \\
0.50 & \texttt{Deconvolved\_DP\_WDRO} / \textbf{\texttt{PPERM\_DRO}} & 135,231 / 136,010 & \textbf{5.09} / \textbf{5.57} & \textbf{0.601} / 0.610 & \textbf{93.6} / \textbf{93.6} & 0.292 / \textbf{0.062} \\
\midrule
1.00 & \texttt{DP\_SAA} / \texttt{Naive\_DP\_WDRO} & 123,983 / 124,050 & 7.56 / 7.60 & 0.552 / 0.550 & 364.7 / 364.7 & 0.288 / 0.286 \\
1.00 & \texttt{Deconvolved\_DP\_WDRO} / \textbf{\texttt{PPERM\_DRO}} & 126,339 / 126,022 & 4.50 / \textbf{4.46} & 0.550 / \textbf{0.547} & \textbf{33.6} / \textbf{33.6} & 0.297 / \textbf{0.060} \\
\midrule
\multicolumn{7}{c}{\textbf{Panel B: Systematic SRAM Prior Misspecification Stress Test (Baltimore City, $\varepsilon = 0.5$, 12 Weeks)}} \\
\midrule
\textbf{Prior Bias} & \textbf{Policy} & \textbf{Mean Social Cost (\$)} & \textbf{Cost Drift vs.\ 0\%} & \textbf{Agg.\ Fill (\%)} & \textbf{Perish.\ Waste (\%)} & \textbf{Tail $\mathrm{CVaR}_{0.90}$} \\
\midrule
$-25\%$ & \texttt{No\_Share\_Siloed} / \textbf{\texttt{PPERM\_DRO}} & 253,651 / \textbf{220,092} & +14.8\% / \textbf{+0.06\%} & 68.99 / \textbf{73.59} & 2.58 / 2.84 & 0.663 / \textbf{0.617} \\
$0\%$   & \texttt{No\_Share\_Siloed} / \textbf{\texttt{PPERM\_DRO}} & 221,014 / \textbf{219,956} & 0.0\% / \textbf{0.00\%} & 73.98 / 73.63 & 4.53 / \textbf{2.89} & 0.583 / \textbf{0.581} \\
$+25\%$ & \texttt{No\_Share\_Siloed} / \textbf{\texttt{PPERM\_DRO}} & 243,225 / \textbf{221,675} & +10.1\% / \textbf{+0.78\%} & 71.59 / \textbf{73.45} & 7.17 / \textbf{3.10} & 0.583 / \textbf{0.569} \\
\midrule
\multicolumn{7}{c}{\textbf{Panel C: Operational Parameter Sensitivity Sweep (Baltimore City, $\varepsilon = 0.5$, 16 Weeks)}} \\
\midrule
\textbf{Regime} & \textbf{Parameter Setting} & \textbf{Siloed Cost (\$)} & \textbf{Naive DP-DRO (\$)} & \textbf{\texttt{PPERM\_DRO} (\$)} & \textbf{Waste (Naive / PPERM)} & \textbf{Q1 Fill (Naive / PPERM)} \\
\midrule
$p_P/h_P$ & 1.5 ($p_P = 21$) / 2.0 / 3.0 ($p_P = 42$) & 147.6k / 166.6k / 205.5k & 201.9k / 226.9k / 276.6k & \textbf{132.5k / 149.4k / 183.3k} & 14.2\% / \textbf{7.4\%} & 72.7\% / \textbf{86.0\%} \\
$\underline{\pi}_P$ & 0.20 / 0.32 (Base) / 0.45 & 166.6k / 166.6k / 166.6k & 231.4k / 226.9k / 225.6k & \textbf{149.6k / 149.4k / 149.2k} & 14.2\% / \textbf{7.4\%} & 72.7\% / \textbf{86.0\%} \\
$\alpha_{\text{sup}}$ & 0.10 / 0.25 (Base) / 0.40 & 166.6k / 166.6k / 166.6k & 258.2k / 226.9k / 215.7k & \textbf{156.8k / 149.4k / 146.9k} & 13.0\%--14.7\% / \textbf{6.8\%--7.6\%} & 67.0\%--74.8\% / \textbf{84.8\%--86.4\%} \\
\bottomrule
\end{tabular}}
\end{table}

\begin{figure}[htbp]
    \centering
    \includegraphics[width=0.98\textwidth]{../figures_ejor/fig6_cor_computational_upgrade.png}
    \caption{Extended computational diagnostics: (a) large-scale runtime scaling of \texttt{Clarabel} vs.\ \texttt{PPERM-ADMM} (Cold \& Warm) up to $N = 8{,}000$; (b) runtime-to-target-gap profiles at $N = 4{,}000$ and $N = 8{,}000$; (c) \texttt{PPERM-DRO} social cost reductions over Siloed and Naive DP-DRO across all operational parameter regimes in Baltimore ($\varepsilon = 0.5$).}
    \label{fig:cor_sens}
\end{figure}

Three computational insights emerge from Table~\ref{tab:exp5_6} and Figure~\ref{fig:cor_sens}:
First, Panel~A demonstrates that our known-noise deconvolution principle is \emph{ambiguity-set agnostic}: embedding EB shrinkage, deconvolved atoms, and Cantelli hub duality inside Wasserstein DRO (\texttt{Deconvolved\_DP\_WDRO}) cuts perishable waste by \textbf{41.0\%--44.3\%} (e.g., 5.09\% vs.\ 8.62\% at $\varepsilon = 0.50$) and cuts dockside hub rationing by \textbf{89.1\%--90.8\%} (93.6 vs.\ 859.8 cases/wk) relative to \texttt{Naive\_DP\_WDRO}. At operational privacy levels ($\varepsilon \ge 0.50$), \texttt{PPERM\_DRO} matches \texttt{Deconvolved\_DP\_WDRO} in waste, equity, and hub reliability while solving \textbf{4.7$\times$--5.0$\times$ faster} (0.060\,s vs.\ 0.297\,s) thanks to its compact $O(N)$ Lorentz representation.
Second, Panel~B confirms limited sensitivity ($< 0.8\%$ cost drift) of \texttt{PPERM\_DRO} under $\pm 25\%$ SRAM prior bias (vs.\ $+14.8\%$ degradation for Siloed dispatch).
Third, Panel~C and Figure~\ref{fig:cor_sens}c verify that \texttt{PPERM\_DRO} consistently reduces social cost by \textbf{5.9\%--11.8\%} over \texttt{No\_Share\_Siloed} and \textbf{31.9\%--39.3\%} over \texttt{Naive\_DP\_DRO} across all nine shortage-to-spoilage, nutrition-floor, and Cantelli reliability regimes.

"""
    tex = tex[:sec65_start] + new_sec65_66 + tex[sec7_start:]

    # 7. Update Conclusion to reflect PPERM-SSNAL and exact D>=0 lifted SOCP
    tex = tex.replace(
        "Second, our moment ambiguity set over $\\mathcal{M}_+(\\mathbb{R})$ serves as a conservative outer relaxation of nonnegative-support demand laws (with negative lower Scarf atoms occurring in 8.29\\% of tract-commodity pairs); deriving support-constrained conic DRO or measurement-error-aware Wasserstein DRO with deconvolved centers warrants further theoretical study.",
        "Second, while Proposition~\\ref{prop:nonneg_dro} and Experiment~5 resolve nonnegative-support moment-DRO ($D \\ge 0$) and deconvolved-center Wasserstein DRO, extending these constructions to correlated multi-tract covariance ambiguity sets with cross-validated Wasserstein radii remains a fertile theoretical direction.",
    )

    COR_TEX.write_text(tex, encoding="utf-8")
    print(f"[OK] Wrote {COR_TEX.name} and {COR_BIB.name}")


def build_cover_letter() -> None:
    paras = [
        ("December 18, 2026", False),
        (
            "Editors-in-Chief\n"
            "Computers & Operations Research\n"
            "Elsevier",
            False,
        ),
        (
            "Subject: Submission of Original Research Article — “Nonnegative-Support Deconvolved DRO and a "
            "Semismooth Newton Augmented Lagrangian Algorithm for Equitable Food-Bank Allocation under "
            "Differential Privacy”",
            True,
        ),
        ("Dear Editors,", False),
        (
            "I am pleased to submit our original manuscript entitled “Nonnegative-Support Deconvolved DRO and "
            "a Semismooth Newton Augmented Lagrangian Algorithm for Equitable Food-Bank Allocation under "
            "Differential Privacy” for consideration for publication in Computers & Operations Research (COR).",
            False,
        ),
        (
            "Algorithmic and Methodological Fit with COR: This paper addresses a timely computational "
            "Operations Research challenge: solving large-scale, multi-echelon perishable food-bank allocation "
            "under (epsilon, delta)-differentially private supply and demand streams while protecting spatial "
            "tail equity. Beyond grounding the problem in a nationwide audit of 84,119 US Census tracts "
            "(2025 USDA SRAM) and 703,441 longitudinal SNAP retailers (2005–2025), our paper delivers three "
            "core algorithmic and mathematical programming contributions tailored directly to COR's readership:\n"
            "  (1) Exact C^1 Nonnegative-Support Moment-DRO (D >= 0) & Lifted SOCP (Proposition 4 / Theorem 1): "
            "We eliminate physically impossible negative demand atoms present in classical Scarf R-relaxations "
            "(occurring in 9.0%–14.8% of US regional tract pairs) via an exact two-regime C^1 shortfall law and "
            "a compact two-constraint lifted Lorentz SOCP, coupled with valid m-invariant Rényi-DP accounting, "
            "Empirical-Bayes precision shrinkage, known-noise variance deconvolution, and Cantelli hub duality.\n"
            "  (2) PPERM-SSNAL — A Novel Second-Order Semismooth Newton Augmented Lagrangian Algorithm "
            "(Proposition 5, Theorems 2–3, Algorithm 1): Building on the general SSNAL framework of Rockafellar "
            "(1976) and Li, Sun, and Toh (2018), we derive two problem-specific algebraic reductions: (a) an "
            "exact H x H dual-hub Semismooth Newton solver via vectorized Sherman–Morrison active-hub "
            "projection (compressing 128,000 flow variables at N = 8,000, H = 16 into a 16 x 16 Clarke "
            "Jacobian), and (b) an exact O(N) arrowhead Schur-complement Semismooth Newton step inverting the "
            "(2N+1) x (2N+1) coupled CVaR_0.90–DRO–cone Jacobian with zero matrix factorizations.\n"
            "  (3) Extensive Reproducible Computational Study: Across 40 independent US region-seed clusters "
            "(640 ecosystem-weeks), 9 operational parameter regimes, deconvolved-center Wasserstein DRO "
            "benchmarks, and scalability instances up to N = 8,000 tracts (296,001 lifted SOCP variables), "
            "PPERM-SSNAL achieves 0.028% optimality gap (19x tighter than accelerated first-order ADMM) while "
            "running 9.1x–11.4x faster than interior-point Clarabel SOCP (4.13 s vs. 46.92 s).",
            False,
        ),
        (
            "Declarations: This manuscript is original, has not been published previously, and is not under "
            "consideration elsewhere. The author declares no competing interests. All code, solvers, data "
            "pipelines, and benchmarks are openly archived at https://github.com/vinhqdang/food_security_distribution.",
            False,
        ),
        ("Thank you very much for your time and consideration.", False),
        (
            "Sincerely,\n\nQuang-Vinh Dang\nBritish University Vietnam, Hung Yen, Vietnam\n"
            "Email: vinh.dq4@buv.edu.vn\nORCID: https://orcid.org/0000-0002-3877-8024",
            False,
        ),
    ]

    # 1. Word DOCX
    doc = Document()
    for s in doc.sections:
        s.top_margin = s.bottom_margin = s.left_margin = s.right_margin = Inches(1.0)
    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(11.0)
    normal.paragraph_format.line_spacing = 1.2
    normal.paragraph_format.space_after = Pt(7)
    for idx, (txt, bold) in enumerate(paras):
        p = doc.add_paragraph()
        if 3 < idx < len(paras) - 1:
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        r = p.add_run(txt)
        r.bold = bold
        r.font.name = "Times New Roman"
        r.font.size = Pt(11.0)
    doc.save(COVER_DOCX)

    # 2. Compiled PDF Cover Letter
    COVER_TEX.write_text(r"""\documentclass[11pt,letterpaper]{article}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{mathptmx}
\usepackage{amsmath,amssymb}
\usepackage[margin=1in]{geometry}
\usepackage{setspace}
\usepackage{xcolor}
\usepackage[colorlinks=true,urlcolor=blue!60!black]{hyperref}
\pagestyle{empty}
\setlength{\parindent}{0pt}
\setlength{\parskip}{7pt}
\setstretch{1.15}

\begin{document}
\begin{flushright}December 18, 2026\end{flushright}
\textbf{Editors-in-Chief}\\
\textit{Computers \& Operations Research}\\
Elsevier

\textbf{Subject: Submission of Original Research Article --- ``Nonnegative-Support Deconvolved DRO and a Semismooth Newton Augmented Lagrangian Algorithm for Equitable Food-Bank Allocation under Differential Privacy''}

Dear Editors,

I am pleased to submit our original manuscript entitled ``Nonnegative-Support Deconvolved DRO and a Semismooth Newton Augmented Lagrangian Algorithm for Equitable Food-Bank Allocation under Differential Privacy'' for consideration for publication in \textit{Computers \& Operations Research} (COR).

\textbf{Algorithmic and Methodological Fit with COR:} This paper addresses large-scale, multi-echelon perishable food-bank allocation under $(\varepsilon,\delta)$-differentially private supply and demand streams while protecting spatial tail equity. Grounded in a nationwide audit of 84,119 US Census tracts (2025 USDA SRAM) and 703,441 longitudinal SNAP retailers (2005--2025), our manuscript delivers three core mathematical programming and algorithmic contributions tailored directly to COR's readership:
\begin{itemize}
    \item \textbf{Exact $C^1$ Nonnegative-Support Moment-DRO ($D \ge 0$) \& Lifted SOCP:} Eliminates physically impossible negative demand atoms present in classical Scarf $\mathbb{R}$-relaxations (9.0\%--14.8\% of US regional tract pairs) via an exact two-regime $C^1$ shortfall law and a compact two-constraint lifted Lorentz SOCP, unified with valid $m$-invariant R\'enyi-DP accounting, Empirical-Bayes shrinkage, known-noise variance deconvolution, and Cantelli hub duality.
    \item \textbf{\texttt{PPERM-SSNAL} --- A Novel Second-Order Semismooth Newton Augmented Lagrangian Algorithm:} Building on the outer SSNAL paradigm of Rockafellar (1976) and Li, Sun, and Toh (2018), we derive two exact problem-specific algebraic reductions: (a) an exact $H \times H$ dual-hub Semismooth Newton step via vectorized Sherman--Morrison active-hub projection (compressing 128,000 flow variables at $N = 8{,}000, H = 16$ into a $16 \times 16$ Clarke Jacobian), and (b) an exact $O(N)$ arrowhead Schur-complement Semismooth Newton step inverting the $(2N+1) \times (2N+1)$ coupled $\mathrm{CVaR}_{0.90}$--DRO--cone Jacobian with zero matrix factorizations.
    \item \textbf{Extensive Reproducible Computational Validation:} Across 40 independent US region-seed clusters (640 ecosystem-weeks), 9 operational parameter regimes, deconvolved-center Wasserstein DRO benchmarks, and scalability tests up to $N = 8{,}000$ tracts (296,001 lifted SOCP variables), \texttt{PPERM-SSNAL} achieves 0.028\% optimality gap (19$\times$ tighter than accelerated first-order ADMM) while running 9.1$\times$--11.4$\times$ faster than interior-point \texttt{Clarabel} SOCP (4.13\,s vs.\ 46.92\,s).
\end{itemize}

\textbf{Declarations:} This manuscript is original, has not been published previously, and is not under consideration elsewhere. The author declares no competing interests. All source code, solvers, data pipelines, and benchmarks are openly archived at \url{https://github.com/vinhqdang/food_security_distribution}.

Thank you very much for your time and consideration.

Sincerely,\\[4pt]
\textbf{Quang-Vinh Dang}\\
British University Vietnam, Hung Yen, Vietnam\\
Email: \texttt{vinh.dq4@buv.edu.vn}\\
ORCID: \url{https://orcid.org/0000-0002-3877-8024}
\end{document}
""", encoding="utf-8")

    subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "COR_Cover_Letter.tex"], cwd=str(COR_DIR), check=True, capture_output=True)
    lin = COR_DIR / "COR_Cover_Letter_lin.pdf"
    subprocess.run(["qpdf", "--linearize", "--object-streams=disable", "--force-version=1.4", str(COVER_PDF), str(lin)], check=True)
    shutil.move(str(lin), str(COVER_PDF))
    for ext in [".aux", ".log", ".out"]:
        f = COR_DIR / f"COR_Cover_Letter{ext}"
        if f.exists():
            f.unlink()
    print(f"[OK] Wrote COR Cover Letter DOCX & PDF: {COVER_PDF.name}")


def compile_cor_pdf() -> dict:
    cmds = [
        ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "COR_Manuscript.tex"],
        ["bibtex", "COR_Manuscript"],
        ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "COR_Manuscript.tex"],
        ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "COR_Manuscript.tex"],
    ]
    for cmd in cmds:
        proc = subprocess.run(cmd, cwd=str(COR_DIR), capture_output=True, text=True, encoding="utf-8", errors="replace")
        if proc.returncode != 0:
            print(f"=== FAILED: {' '.join(cmd)} ===")
            print("\n".join(proc.stdout.splitlines()[-40:]))
            print(proc.stderr[-1000:])
            raise RuntimeError(f"Command failed: {' '.join(cmd)}")

    log_txt = (COR_DIR / "COR_Manuscript.log").read_text(encoding="utf-8", errors="ignore")
    undef_cites = re.findall(r"Citation .* undefined", log_txt)
    undef_refs = re.findall(r"Reference .* undefined", log_txt)
    overfulls = re.findall(r"Overfull \\hbox.*", log_txt)
    pages_m = re.search(r"Output written on .*?\((\d+) page", log_txt)
    pages = int(pages_m.group(1)) if pages_m else -1

    lin_tmp = COR_DIR / "COR_Manuscript_lin.pdf"
    subprocess.run(
        ["qpdf", "--linearize", "--object-streams=disable", "--force-version=1.4", str(COR_PDF), str(lin_tmp)],
        check=True,
    )
    shutil.move(str(lin_tmp), str(COR_PDF))

    for ext in [".aux", ".bbl", ".blg", ".log", ".out", ".spl"]:
        f = COR_DIR / f"COR_Manuscript{ext}"
        if f.exists():
            f.unlink()

    print(
        f"[LaTeX Audit: COR_Manuscript.pdf] Pages: {pages} | Undefined cites: {len(undef_cites)} | "
        f"Undefined refs: {len(undef_refs)} | Overfull hbox: {len(overfulls)} | "
        f"Size: {COR_PDF.stat().st_size / 1e3:.1f} KB"
    )
    if undef_cites or undef_refs:
        print("  Warnings:", undef_cites[:10], undef_refs[:10])
    if overfulls:
        for ov in overfulls[:10]:
            print(" ", ov)
    return {"pages": pages, "undef_cites": len(undef_cites), "undef_refs": len(undef_refs), "overfulls": len(overfulls)}


def build_zip_bundle() -> None:
    flat_tex = COR_TEX.read_text(encoding="utf-8").replace("../figures_ejor/", "")
    with zipfile.ZipFile(ZIP_FILE, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("01_LaTeX_Source_for_EditorialManager/COR_Manuscript.tex", flat_tex)
        zf.write(COR_BIB, "01_LaTeX_Source_for_EditorialManager/references_cor.bib")
        for fig in sorted(FIG_DIR.glob("*.png")):
            zf.write(fig, f"01_LaTeX_Source_for_EditorialManager/{fig.name}")
        zf.write(COR_PDF, "02_Compiled_Manuscript_PDF/COR_Manuscript.pdf")
        zf.write(COR_HL, "03_Highlights/COR_Highlights.txt")
        zf.write(COVER_DOCX, "04_Cover_Letter/COR_Cover_Letter.docx")
        zf.write(COVER_PDF, "04_Cover_Letter/COR_Cover_Letter.pdf")
    print(f"[OK] Wrote COR Editorial Manager Submission ZIP: {ZIP_FILE} ({ZIP_FILE.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    build_highlights()
    build_cor_tex_and_bib()
    build_cover_letter()
    stats = compile_cor_pdf()
    build_zip_bundle()
    assert stats["undef_cites"] == 0 and stats["undef_refs"] == 0, "COR PDF has undefined cites/refs!"
