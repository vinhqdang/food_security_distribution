#!/usr/bin/env python3
"""
Generate the IJPDLM Cover Letter (`manuscript/IJPDLM_Cover_Letter.docx`) addressed to
Co-Editors-in-Chief Prof. Shashank Rao and Prof. Ivan Russo, and package all ScholarOne
submission files into a single 1-click archive (`manuscript/IJPDLM_ScholarOne_Submission_Package.zip`).
"""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt

ROOT = Path(__file__).resolve().parent.parent.parent
MANUSCRIPT_DIR = ROOT / "manuscript"
COVER_DOCX = MANUSCRIPT_DIR / "IJPDLM_Cover_Letter.docx"
BUNDLE_ZIP = MANUSCRIPT_DIR / "IJPDLM_ScholarOne_Submission_Package.zip"
AUDIT_JSON = MANUSCRIPT_DIR / "word_count_audit.json"


def build_cover_letter() -> None:
    audit = json.loads(AUDIT_JSON.read_text(encoding="utf-8"))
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

    paragraphs = [
        ("November 30, 2026", False),
        (
            "Professor Shashank Rao and Professor Ivan Russo\n"
            "Co-Editors-in-Chief\n"
            "International Journal of Physical Distribution & Logistics Management (IJPDLM)\n"
            "Emerald Publishing",
            False,
        ),
        (
            "Subject: Submission of Regular Research Paper — “Converting Protected Visibility into Equitable "
            "Responsiveness: A Design Science Approach to Privacy-Preserving Food Security Distribution”",
            True,
        ),
        ("Dear Professor Rao and Professor Russo,", False),
        (
            "I am pleased to submit our original manuscript entitled “Converting Protected Visibility into Equitable "
            "Responsiveness: A Design Science Approach to Privacy-Preserving Food Security Distribution” for "
            "consideration as a Regular Research Paper in the International Journal of Physical Distribution & "
            "Logistics Management.",
            False,
        ),
        (
            "Motivation and Theoretical Alignment with IJPDLM: Recent IJPDLM scholarship highlights both the "
            "transformative promise and the governance tensions of digital supply chain ecosystems, as well as the "
            "role of food insecurity as an endogenous source of supply chain risk. Grounded in the Responsiveness View "
            "(Richey et al., 2022) and Design Science Research (DSR) structured via Context–Intervention–Mechanism–"
            "Outcome (CIMO) logic (Denyer et al., 2008; Holmström et al., 2009; Gupta et al., 2024), our study "
            "identifies and resolves the Visibility–Vulnerability–Equity (VVE) Trilemma in multi-actor food-security "
            "distribution platforms.",
            False,
        ),
        (
            "Empirical Grounding and Core Findings: Merging all 84,119 US 2020 Census tracts from the July 2026 "
            "USDA SNAP-authorized Retailer Access Map (SRAM) with 703,441 longitudinal SNAP retailer records "
            "(2005–2025), we show that actual road-network driving distances nearly triple low-income, low-access "
            "(LILA 1&10) food deserts (+167.4%, affecting 49.67 million low-income residents) alongside a 64.59% "
            "20-year retailer exit rate. Evaluating our proposed Privacy-Preserving Equitable Responsiveness Mechanism "
            "via Deconvolved Distributionally Robust Optimization (PPERM-DRO) and license-free operator-splitting "
            "solver (PPERM-ADMM) across four complete-territory US regional ecosystems (730 populated tracts; 192 "
            "paired ecosystem-weeks), we uncover a striking Naive-DP Value-Destruction Paradox: at strict privacy "
            "(ε = 0.5), standard differential-privacy optimization performs worse than sharing no live data at all, "
            "whereas PPERM-DRO lowers weekly social cost by 11.6% versus siloed dispatch and 14.4%–26.9% versus "
            "naive DP (p < 10⁻³⁰), cuts perishable food spoilage by 43.0%–48.5%, and lifts smallest-quartile tract "
            "fill rates by +12.9 percentage points while scaling to 2,000 tracts in under one second.",
            False,
        ),
        (
            f"Compliance and Declarations: This manuscript has not been published previously and is not under "
            f"consideration elsewhere. All formatting strictly adheres to Emerald's Author Guidelines: the Structured "
            f"Abstract totals {audit['structured_abstract_total_incl_headings_keywords_type_words']} words (including "
            f"sub-headings, 6 keywords, and article classification; limit: 250 words), and the full manuscript totals "
            f"{audit['ijpdlm_effective_total_words']:,} effective words including the 280-word allowance for each of "
            f"the 5 figures and 4 Roman-numeral tables (limit: 10,000 words). Separate double-anonymous files are "
            f"provided for the main body, tables (Tables I–IV), high-resolution 300-DPI JPEG/TIFF figures, "
            f"acknowledgements/ethical declarations, and anonymized mathematical proofs (Supplementary Appendix S1). "
            f"The study involves no human participants and relies exclusively on publicly available federal datasets.",
            False,
        ),
        (
            "Thank you very much for your time, stewardship, and consideration of our manuscript.",
            False,
        ),
        (
            "Sincerely,\n\n"
            "Quang-Vinh Dang\n"
            "Corresponding Author\n"
            "Email: dqvinh87@gmail.com",
            False,
        ),
    ]

    for idx, (txt, is_bold) in enumerate(paragraphs):
        p = doc.add_paragraph()
        if 3 < idx < len(paragraphs) - 1:
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        r = p.add_run(txt)
        r.bold = is_bold
        r.font.name = "Times New Roman"
        r.font.size = Pt(11.5)

    doc.save(COVER_DOCX)
    print(f"[OK] Wrote Cover Letter: {COVER_DOCX}")


def build_zip_bundle() -> None:
    files_to_pack = [
        ("01_Cover_Letter/IJPDLM_Cover_Letter.docx", COVER_DOCX),
        ("02_Title_Page/IJPDLM_Title_Page.docx", MANUSCRIPT_DIR / "IJPDLM_Title_Page.docx"),
        ("03_Main_Document_Blinded/IJPDLM_Manuscript_Blinded.docx", MANUSCRIPT_DIR / "IJPDLM_Manuscript_Blinded.docx"),
        ("03_Main_Document_Blinded/IJPDLM_Manuscript_Blinded.pdf", MANUSCRIPT_DIR / "IJPDLM_Manuscript_Blinded.pdf"),
        ("04_Tables_Roman_I_to_IV/IJPDLM_Tables.docx", MANUSCRIPT_DIR / "IJPDLM_Tables.docx"),
        ("05_Figures_300DPI/IJPDLM_Figures.docx", MANUSCRIPT_DIR / "IJPDLM_Figures.docx"),
        ("06_Acknowledgements_Ethics_Bio/IJPDLM_Acknowledgements_and_Declarations.docx", MANUSCRIPT_DIR / "IJPDLM_Acknowledgements_and_Declarations.docx"),
        ("07_Supplementary_Material_Blinded/IJPDLM_Supplementary_Appendix_S1.docx", MANUSCRIPT_DIR / "IJPDLM_Supplementary_Appendix_S1.docx"),
        ("08_Author_Preprint_Reference_Only/IJPDLM_Manuscript_Preprint.pdf", MANUSCRIPT_DIR / "IJPDLM_Manuscript_Preprint.pdf"),
    ]
    for k in range(1, 6):
        files_to_pack.append((f"05_Figures_300DPI/TIFF/Figure_{k}.tif", MANUSCRIPT_DIR / "submission_figures" / f"Figure_{k}.tif"))
        files_to_pack.append((f"05_Figures_300DPI/JPEG/Figure_{k}.jpeg", MANUSCRIPT_DIR / "submission_figures" / f"Figure_{k}.jpeg"))

    with zipfile.ZipFile(BUNDLE_ZIP, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for arcname, src in files_to_pack:
            if not src.exists():
                raise FileNotFoundError(f"Missing required submission file: {src}")
            zf.write(src, arcname=arcname)

    print(f"[OK] Wrote Complete ScholarOne ZIP Package: {BUNDLE_ZIP} ({BUNDLE_ZIP.stat().st_size / 1e6:.2f} MB, {len(files_to_pack)} files)")


if __name__ == "__main__":
    build_cover_letter()
    build_zip_bundle()
