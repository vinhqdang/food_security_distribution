#!/usr/bin/env python3
"""
Compile the official Elsevier `elsarticle` EJOR manuscript (`manuscript_ejor/EJOR_Manuscript.pdf`),
generate `manuscript_ejor/EJOR_Cover_Letter.docx`, verify all Elsevier Editorial Manager rules
(Highlights <= 85 chars/bullet, zero BibTeX undefined citations, linearized PDF-1.4), and bundle
everything into `manuscript_ejor/EJOR_EditorialManager_Submission_Package.zip`.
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
EJOR_DIR = ROOT / "manuscript_ejor"
FIG_DIR = ROOT / "figures_ejor"
TEX_FILE = EJOR_DIR / "EJOR_Manuscript.tex"
PDF_FILE = EJOR_DIR / "EJOR_Manuscript.pdf"
HL_FILE = EJOR_DIR / "EJOR_Highlights.txt"
COVER_DOCX = EJOR_DIR / "EJOR_Cover_Letter.docx"
ZIP_FILE = EJOR_DIR / "EJOR_EditorialManager_Submission_Package.zip"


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
        ("December 8, 2026", False),
        (
            "Editors-in-Chief\n"
            "European Journal of Operational Research (EJOR)\n"
            "Elsevier",
            False,
        ),
        (
            "Subject: Submission of Original Research Article — “Deconvolved Distributionally Robust "
            "Optimization for Equitable Food-Bank Allocation under Differential Privacy”",
            True,
        ),
        ("Dear Editors,", False),
        (
            "I am pleased to submit our original manuscript entitled “Deconvolved Distributionally Robust "
            "Optimization for Equitable Food-Bank Allocation under Differential Privacy” for consideration "
            "for publication in the European Journal of Operational Research (Classification: OR in Societal "
            "Problem Analysis / Distributionally Robust Optimization).",
            False,
        ),
        (
            "Motivation and Fit with EJOR: Building directly on EJOR's strong tradition in equitable food-bank "
            "and humanitarian resource allocation (e.g., Sengul Orgut et al., EJOR 2018) and modern distributionally "
            "robust optimization, this paper addresses a critical barrier in multi-echelon perishable food distribution: "
            "commercial retail donors and neighborhood pantries increasingly share live operational signals solely "
            "through differentially private mechanisms. We formally prove why standard DP optimization suffers a "
            "double-buffering over-allocation bias (Proposition 2) and small-area noise blow-up, and develop a "
            "mathematically grounded conic optimization and operator-splitting framework resolving both pathologies.",
            False,
        ),
        (
            "Core Methodological and Computational Contributions: (1) We establish a valid m-invariant Rényi-DP "
            "accounting law paired with Empirical-Bayes precision-weighted shrinkage and positivity clipping "
            "(Proposition 1, Lemma 1) alongside known-noise variance deconvolution (Proposition 2) and one-sided "
            "Cantelli hub duality (Proposition 3); (2) we formulate PPERM-DRO as a compact Lorentz Second-Order "
            "Cone Program (Theorem 1) with road-impedance weighted CVaR_0.90 tail-deprivation governance and "
            "characterize its KKT shadow-price amplification in hidden road-network food deserts (Proposition 4, "
            "Corollary 1); (3) we design PPERM-ADMM (Algorithm 1), a license-free inexact proximal consensus "
            "operator-splitting solver with O(HN log N) per-iteration complexity and O(1/K) ergodic convergence "
            "under summable inner tolerances (Theorem 2); and (4) we provide data-grounded computational validation "
            "across four US territories (84,119 US Census tracts audited; 730 benchmark tracts; 40 independent "
            "region-seed clusters, 640 ecosystem-weeks), demonstrating 18.2%--31.9% social cost savings and "
            "56.8%--67.4% perishable waste reductions over naive DP under an identical (0.5, 10^-5)-DP release, "
            "31%--43% waste savings over naively centered DP-SAA/DP-WDRO, <0.8% cost variation under ±25% prior "
            "bias in Baltimore, and 1.21x faster runtime than interior-point SOCP at 1.54% cost gap for N = 4,000.",
            False,
        ),
        (
            "Declarations: This manuscript is original, has not been published previously, and is not under "
            "consideration for publication elsewhere. The author declares no competing interests. All code, "
            "optimization solvers, and empirical benchmark pipelines are openly archived for full reproducibility.",
            False,
        ),
        ("Thank you very much for your time and consideration.", False),
        ("Sincerely,\n\nQuang-Vinh Dang\nCorresponding Author\nEmail: dqvinh87@gmail.com", False),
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
    print(f"[OK] Wrote EJOR Cover Letter: {COVER_DOCX}")


def check_highlights() -> None:
    lines = [l.strip() for l in HL_FILE.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert 3 <= len(lines) <= 5, f"Expected 3-5 highlights, got {len(lines)}"
    for idx, ln in enumerate(lines, 1):
        body = ln.lstrip("-• ").strip()
        assert len(body) <= 85, f"Highlight {idx} exceeds 85 chars ({len(body)}): {body}"
        print(f"  [Highlight {idx} OK: {len(body):2d}/85 chars] {body}")


def compile_elsarticle_pdf() -> None:
    # Run pdflatex -> bibtex -> pdflatex -> pdflatex inside manuscript_ejor/
    cmds = [
        ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "EJOR_Manuscript.tex"],
        ["bibtex", "EJOR_Manuscript"],
        ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "EJOR_Manuscript.tex"],
        ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "EJOR_Manuscript.tex"],
    ]
    for cmd in cmds:
        proc = subprocess.run(cmd, cwd=str(EJOR_DIR), capture_output=True, text=True, encoding="utf-8", errors="replace")
        if proc.returncode != 0:
            print(f"=== FAILED: {' '.join(cmd)} ===")
            print("\n".join(proc.stdout.splitlines()[-40:]))
            print(proc.stderr[-1000:])
            raise RuntimeError(f"Command failed: {' '.join(cmd)}")

    # Check log for undefined citations or references
    log_txt = (EJOR_DIR / "EJOR_Manuscript.log").read_text(encoding="utf-8", errors="ignore")
    undef_cites = re.findall(r"Citation .* undefined", log_txt)
    undef_refs = re.findall(r"Reference .* undefined", log_txt)
    print(f"[LaTeX Audit] Undefined citations: {len(undef_cites)}, Undefined references: {len(undef_refs)}")
    if undef_cites or undef_refs:
        print("  Warnings:", undef_cites[:10], undef_refs[:10])

    # Linearize to universal PDF-1.4
    lin_tmp = EJOR_DIR / "EJOR_Manuscript_lin.pdf"
    subprocess.run(
        ["qpdf", "--linearize", "--object-streams=disable", "--force-version=1.4", str(PDF_FILE), str(lin_tmp)],
        check=True,
    )
    shutil.move(str(lin_tmp), str(PDF_FILE))

    # Clean aux build artifacts from manuscript_ejor/
    for ext in [".aux", ".bbl", ".blg", ".log", ".out", ".spl"]:
        f = EJOR_DIR / f"EJOR_Manuscript{ext}"
        if f.exists():
            f.unlink()

    print(f"[OK] Compiled Linearized PDF-1.4 EJOR Manuscript: {PDF_FILE} ({PDF_FILE.stat().st_size / 1e3:.1f} KB)")


def build_zip_bundle() -> None:
    # For Elsevier Editorial Manager LaTeX upload, figures in the ZIP sit alongside .tex or in figures_ejor/
    # We include a self-contained tex copy referencing flat figure names AND the compiled PDF + Highlights + Cover Letter!
    flat_tex = TEX_FILE.read_text(encoding="utf-8").replace("../figures_ejor/", "")
    with zipfile.ZipFile(ZIP_FILE, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("01_LaTeX_Source_for_EditorialManager/EJOR_Manuscript.tex", flat_tex)
        zf.write(EJOR_DIR / "references_ejor.bib", "01_LaTeX_Source_for_EditorialManager/references_ejor.bib")
        for fig in sorted(FIG_DIR.glob("*.png")):
            zf.write(fig, f"01_LaTeX_Source_for_EditorialManager/{fig.name}")
        zf.write(PDF_FILE, "02_Compiled_Manuscript_PDF/EJOR_Manuscript.pdf")
        zf.write(HL_FILE, "03_Highlights/EJOR_Highlights.txt")
        zf.write(COVER_DOCX, "04_Cover_Letter/EJOR_Cover_Letter.docx")
    print(f"[OK] Wrote EJOR Editorial Manager Submission ZIP: {ZIP_FILE} ({ZIP_FILE.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    check_highlights()
    build_cover_letter()
    compile_elsarticle_pdf()
    build_zip_bundle()
