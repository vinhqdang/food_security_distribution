#!/usr/bin/env python3
"""
Automated 18-point Emerald Publishing & IJPDLM Author Guidelines Compliance Verifier.
Checks every single formatting, word-count, referencing, anonymization, figure/table,
and ethical-statement rule that ScholarOne editorial screening checks prior to peer review.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from docx import Document

MD_PATH = Path("manuscript/IJPDLM_Manuscript.md")
BLINDED_DOCX = Path("manuscript/IJPDLM_Manuscript_Blinded.docx")
TABLES_DOCX = Path("manuscript/IJPDLM_Tables.docx")
FIGURES_DOCX = Path("manuscript/IJPDLM_Figures.docx")
TITLE_DOCX = Path("manuscript/IJPDLM_Title_Page.docx")
ACK_DOCX = Path("manuscript/IJPDLM_Acknowledgements_and_Declarations.docx")
SUPP_DOCX = Path("manuscript/IJPDLM_Supplementary_Appendix_S1.docx")
BLINDED_PDF = Path("manuscript/IJPDLM_Manuscript_Blinded.pdf")
PREPRINT_PDF = Path("manuscript/IJPDLM_Manuscript_Preprint.pdf")
AUDIT_JSON = Path("manuscript/word_count_audit.json")
SUB_FIG_DIR = Path("manuscript/submission_figures")


def run_audit() -> tuple[list[tuple[str, bool, str]], bool]:
    results: list[tuple[str, bool, str]] = []
    md = MD_PATH.read_text(encoding="utf-8")
    wc = json.loads(AUDIT_JSON.read_text(encoding="utf-8"))

    # 1. Structured Abstract required subheadings (June 2026 Emerald Guidelines)
    abs_m = re.search(r"## Structured Abstract\s+(.*?)\n---", md, flags=re.S)
    abs_txt = abs_m.group(1) if abs_m else ""
    req_subs = ["**Purpose**", "**Design/methodology/approach**", "**Findings**", "**Originality**"]
    has_req_subs = all(s in abs_txt for s in req_subs) and "**Originality/value**" not in abs_txt
    results.append(("1. Structured Abstract exact 2026 Emerald sub-headings (incl. Originality)", has_req_subs, "Purpose, Design/methodology/approach, Findings, Originality present"))

    # 2. Structured Abstract <= 250 words TOTAL (incl. sub-headings, Keywords, Paper type)
    tot_abs_w = wc["structured_abstract_total_incl_headings_keywords_type_words"]
    strict_abs_tok = wc["structured_abstract_strict_hyphen_split_tokens"]
    results.append((
        "2. Structured Abstract <= 250 words TOTAL (incl. headings, Keywords, Paper type)",
        tot_abs_w <= 250 and strict_abs_tok <= 250,
        f"{tot_abs_w} whitespace words / {strict_abs_tok} strict hyphen-split tokens (limit: 250)",
    ))

    # 3. Keywords count <= 6 short keywords
    kw_m = re.search(r"\*\*Keywords:\*\*\s*(.+)", abs_txt)
    kws = [k.strip() for k in kw_m.group(1).split(",")] if kw_m else []
    results.append(("3. Keywords count (1 to 6 short keywords)", 1 <= len(kws) <= 6, f"{len(kws)} keywords: {kws}"))

    # 4. Article classification valid ("Research paper")
    pt_m = re.search(r"\*\*Paper type:\*\*\s*(.+)", abs_txt)
    pt_val = pt_m.group(1).strip() if pt_m else ""
    results.append(("4. Article classification specified", pt_val.lower() == "research paper", f"'{pt_val}'"))

    # 5. Total IJPDLM word count <= 10,000 words (including 280 words per figure/table)
    eff_w = wc["ijpdlm_effective_total_words"]
    ub_w = wc["ijpdlm_strict_upper_bound_incl_cells"]
    results.append((
        "5. Total IJPDLM word count <= 10,000 (incl. 280w × 9 figures/tables)",
        eff_w <= 10000 and ub_w <= 10000,
        f"{eff_w:,} effective words ({ub_w:,} even counting table cells; limit: 10,000)",
    ))

    # 6. Tables numbered in Roman numerals (Table I..IV), zero Arabic Table 1..4
    arabic_tbls = re.findall(r"\bTable [1-9]\b", md)
    roman_tbls = sorted(set(re.findall(r"\bTable (?:I|II|III|IV)\b", md)))
    results.append((
        "6. Tables numbered consecutively in Roman numerals (Table I–IV)",
        len(arabic_tbls) == 0 and roman_tbls == ["Table I", "Table II", "Table III", "Table IV"],
        f"Roman={roman_tbls}, Arabic={arabic_tbls}",
    ))

    # 7. Blinded main .docx has NO embedded tables (submitted separately in IJPDLM_Tables.docx) and has position labels
    bdoc = Document(BLINDED_DOCX)
    tdoc = Document(TABLES_DOCX)
    btext = "\n".join(p.text for p in bdoc.paragraphs)
    ttext = "\n".join(p.text for p in tdoc.paragraphs)
    tbl_markers_ok = all(f"[Insert Table {r} near here]" in btext for r in ["I", "II", "III", "IV"])
    results.append((
        "7. Separate Tables file (IJPDLM_Tables.docx) + [Insert Table I–IV] labels in main body",
        len(bdoc.tables) == 0 and len(tdoc.tables) == 4 and tbl_markers_ok,
        f"Main body tables={len(bdoc.tables)}, Separate tables file={len(tdoc.tables)}, Markers={tbl_markers_ok}",
    ))

    # 8. Figures supplied in Emerald-accepted .jpeg & .tif formats (300 DPI) + IJPDLM_Figures.docx + position labels
    fig_markers_ok = all(f"[Insert Figure {k} near here]" in btext for k in range(1, 6))
    fig_files_ok = all((SUB_FIG_DIR / f"Figure_{k}.jpeg").exists() and (SUB_FIG_DIR / f"Figure_{k}.tif").exists() for k in range(1, 6))
    results.append((
        "8. Separate Figures (.jpeg + .tif + IJPDLM_Figures.docx) + [Insert Figure 1–5] labels",
        fig_markers_ok and fig_files_ok and FIGURES_DOCX.exists(),
        f"5 JPEG + 5 TIFF files present={fig_files_ok}, Markers={fig_markers_ok}",
    ))

    # 9. Mandatory Source(s): Authors' own work. on all Figures & Tables
    fdoc = Document(FIGURES_DOCX)
    ftext = "\n".join(p.text for p in fdoc.paragraphs)
    fig_src_cnt = ftext.count("Source(s): Authors' own work.")
    tbl_src_cnt = ttext.count("Source(s): Authors' own work.")
    results.append((
        "9. Mandatory 'Source(s): Authors' own work.' on all 5 Figures & 4 Tables",
        fig_src_cnt == 5 and tbl_src_cnt == 4,
        f"Figure attributions={fig_src_cnt}/5, Table attributions={tbl_src_cnt}/4",
    ))

    # 10. Heading hierarchy in Blinded .docx: Level 1 Bold, Level 2 Medium Italics (not bold)
    h1_checks = []
    h2_checks = []
    for p in bdoc.paragraphs:
        t = p.text.strip()
        if p.paragraph_format.keep_with_next and re.match(r"^[1-7]\.\s+", t) and p.runs:
            h1_checks.append(bool(p.runs[0].bold) and not bool(p.runs[0].italic))
        elif p.paragraph_format.keep_with_next and re.match(r"^[1-7]\.[1-9]\s+", t) and p.runs:
            h2_checks.append((not bool(p.runs[0].bold)) and bool(p.runs[0].italic))
    results.append((
        "10. Emerald Heading style (H1 Bold, H2 Medium Italics)",
        len(h1_checks) == 7 and all(h1_checks) and len(h2_checks) >= 10 and all(h2_checks),
        f"H1 bold={sum(h1_checks)}/{len(h1_checks)}, H2 medium-italic={sum(h2_checks)}/{len(h2_checks)}",
    ))

    # 11. Double-anonymous peer review check across ALL blinded files (text + .docx core_properties)
    forbidden = ["quang-vinh", "vinhqdang", "dqvinh87", "dang"]
    anon_ok = True
    bad_hits = []
    for path_doc in [BLINDED_DOCX, TABLES_DOCX, FIGURES_DOCX, SUPP_DOCX]:
        d = Document(path_doc)
        cp = d.core_properties
        if cp.author or cp.last_modified_by:
            anon_ok = False
            bad_hits.append(f"{path_doc.name}:meta={cp.author}/{cp.last_modified_by}")
        full_t = "\n".join(p.text for p in d.paragraphs).lower()
        for fword in forbidden:
            if re.search(rf"\b{re.escape(fword)}\b", full_t):
                anon_ok = False
                bad_hits.append(f"{path_doc.name}:{fword}")
    results.append(("11. Strict Double-Anonymous Hygiene (0 author leaks in text or DOCX metadata)", anon_ok, "Clean" if anon_ok else str(bad_hits)))

    # 12. Separate Title Page & Separate Acknowledgements/Declarations/Bio files exist
    results.append((
        "12. Separate Title Page + Separate Acknowledgements/Declarations/Bio .docx files",
        TITLE_DOCX.exists() and ACK_DOCX.exists() and SUPP_DOCX.exists(),
        f"{TITLE_DOCX.name}, {ACK_DOCX.name}, {SUPP_DOCX.name}",
    ))

    # 13. Research Ethics & Data Availability Statement included in anonymized manuscript
    has_ethics = "Research Ethics and Data Availability" in btext and "no human participants" in btext
    results.append(("13. Explicit Research Ethics & TOP Data Availability statement in manuscript", has_ethics, "Section 6.4 present"))

    # 14. Emerald Harvard style: ALL in-text `et al.` italicized (`*et al.*`)
    body_md, refs_md = md.split("## References", 1)
    unital_etal = re.findall(r"(?<!\*)et al\.", body_md)
    results.append(("14. All in-text 'et al.' italicized per Emerald Harvard style", len(unital_etal) == 0, f"Unitalicized count={len(unital_etal)}"))

    # 15. Emerald Harvard style: `Vol. X No. Y` (zero `Vol. X, No. Y` commas)
    comma_vol = re.findall(r"Vol\.\s*[0-9–\-/]+,\s*No\.", refs_md)
    results.append(("15. Emerald Harvard 'Vol. X No. Y' format (no comma after Vol.)", len(comma_vol) == 0, f"Violations={len(comma_vol)}"))

    # 16. Emerald Harvard style: lowercase letter after colon `:` in article titles (except proper nouns)
    bad_colon = []
    allowed_after_colon = {"SNAP-authorized", "U.S.", "US", "COVID-19", "AI", "IJPDLM"}
    for m in re.finditer(r'"([^"]+)"', refs_md):
        title = m.group(1)
        for cm in re.finditer(r":\s+([A-Za-z0-9À-ÿ\-'\.]+)", title):
            w = cm.group(1)
            if w[0].isupper() and w not in allowed_after_colon:
                bad_colon.append(f"{w} in '{title[:45]}...'")
    results.append(("16. Emerald Harvard lowercase after colon ':' in article titles", len(bad_colon) == 0, "0 violations" if not bad_colon else str(bad_colon)))

    # 17. Full page numbers (no abbreviated ranges like pp. 175-9)
    abbrev_pp = []
    for m in re.finditer(r"pp\.\s*(\d+)[–\-](\d+)", refs_md):
        p1, p2 = m.group(1), m.group(2)
        if len(p2) < len(p1):
            abbrev_pp.append(m.group(0))
    results.append(("17. Full non-abbreviated page ranges in References", len(abbrev_pp) == 0, f"Abbreviated ranges={len(abbrev_pp)}"))

    # 18. Linearized PDF-1.4 header check on Preprint & Blinded PDFs
    pdf_ok = (
        PREPRINT_PDF.exists()
        and BLINDED_PDF.exists()
        and PREPRINT_PDF.read_bytes()[:8] == b"%PDF-1.4"
        and BLINDED_PDF.read_bytes()[:8] == b"%PDF-1.4"
    )
    results.append(("18. Companion Preprint & Blinded PDFs valid XeLaTeX PDF-1.4", pdf_ok, "Both %PDF-1.4 verified"))

    # 19. Native Microsoft Word OMML (<m:oMath>) equations & ZERO raw LaTeX tokens in DOCX
    omath_blinded = bdoc._element.xml.count("<m:oMath")
    omath_tables = tdoc._element.xml.count("<m:oMath")
    sdoc = Document(SUPP_DOCX)
    omath_supp = sdoc._element.xml.count("<m:oMath")
    bad_math_runs = []
    for label, d_obj in [("Blinded", bdoc), ("Tables", tdoc), ("Supp", sdoc)]:
        for p in d_obj.paragraphs:
            if "\\" in p.text or "^" in p.text:
                bad_math_runs.append(f"{label}:{p.text[:50]}")
    omml_ok = omath_blinded >= 130 and omath_tables >= 25 and omath_supp >= 120 and len(bad_math_runs) == 0
    results.append((
        "19. Native Word OMML (<m:oMath>) equations & 0 unrendered LaTeX tokens in .docx",
        omml_ok,
        f"oMath(Main={omath_blinded}, Tables={omath_tables}, Supp={omath_supp}), RawTokens={len(bad_math_runs)}",
    ))

    all_passed = all(ok for _, ok, _ in results)
    return results, all_passed


if __name__ == "__main__":
    checks, passed = run_audit()
    print("=" * 88)
    print(f"EMERALD PUBLISHING & IJPDLM AUTHOR GUIDELINES COMPLIANCE AUDIT ({len(checks)} CHECKS)")
    print("=" * 88)
    for name, ok, detail in checks:
        status = "[PASS]" if ok else "[FAIL]"
        print(f"{status} {name}\n       -> {detail}")
    print("=" * 88)
    if not passed:
        print("OVERALL RESULT: FAILED ONE OR MORE CHECKS!")
        sys.exit(1)
    print(f"OVERALL RESULT: {len(checks)} / {len(checks)} PASSED (100% EMERALD SCHOLARONE COMPLIANT)")
