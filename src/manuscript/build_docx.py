#!/usr/bin/env python3
"""
Build the complete Emerald IJPDLM ScholarOne submission package (.docx + 300-DPI .jpeg/.tif)
strictly conforming to the official Emerald Publishing Author Guidelines (June 2026) and
IJPDLM submission rules:

1. `manuscript/IJPDLM_Manuscript_Blinded.docx`
   - Double-anonymous main manuscript (sterile `.docx` metadata: author="", last_modified_by="")
   - Structured Abstract <= 250 words TOTAL (including sub-headings, Keywords, and Paper type)
   - First-level headings in Bold; second-level sub-headings in Medium Italics (not bold)
   - Clear `[Insert Table I near here]` and `[Insert Figure 1 near here]` position markers
   - Strict Emerald Harvard references (`Vol. X No. Y`, italicized `*et al.*`, sentence-case titles)
2. `manuscript/IJPDLM_Tables.docx`
   - Separate Tables file (`Table I`–`Table IV` in Roman numerals) with matching position labels,
     titles, footnotes, and mandatory `Source(s): Authors' own work.` attribution.
3. `manuscript/IJPDLM_Figures.docx` + `manuscript/submission_figures/Figure_1..5.{jpeg,tif}`
   - Separate Figures Word document + high-resolution 300-DPI `.jpeg` and `.tif` image files
     (Emerald-accepted formats: `.ai, .eps, .jpeg, .bmp, .tif`) with captions & `Source(s)`.
4. `manuscript/IJPDLM_Title_Page.docx`
   - Separate ScholarOne Title Page with author contact details and word-count breakdown.
5. `manuscript/IJPDLM_Acknowledgements_and_Declarations.docx`
   - Separate ScholarOne Acknowledgements, Funding, Research Ethics, Data/Code Availability,
     Editorial/AI Policy compliance, and Author Biography (<= 100 words) file.
6. `manuscript/IJPDLM_Supplementary_Appendix_S1.docx`
   - Anonymized Supplementary Appendix S1 containing complete mathematical proofs of
     Proposition 1, Theorem 1, and Proposition 2 (zero author/GitHub identifiers).
7. `manuscript/word_count_audit.json`
   - Automated verification of both the <= 250-word Structured Abstract rule and the
     <= 10,000-word IJPDLM total word budget (including 280 words per figure/table).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from PIL import Image
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

MANUSCRIPT_MD = Path("manuscript/IJPDLM_Manuscript.md")
PROOFS_MD = Path("docs/mathematical_proofs.md")
BLINDED_DOCX = Path("manuscript/IJPDLM_Manuscript_Blinded.docx")
TABLES_DOCX = Path("manuscript/IJPDLM_Tables.docx")
FIGURES_DOCX = Path("manuscript/IJPDLM_Figures.docx")
TITLE_DOCX = Path("manuscript/IJPDLM_Title_Page.docx")
ACK_DOCX = Path("manuscript/IJPDLM_Acknowledgements_and_Declarations.docx")
SUPP_DOCX = Path("manuscript/IJPDLM_Supplementary_Appendix_S1.docx")
SUB_FIG_DIR = Path("manuscript/submission_figures")
AUDIT_JSON = Path("manuscript/word_count_audit.json")

ROMAN = ["I", "II", "III", "IV", "V", "VI"]


def sterilize_docx_metadata(doc: Document, title: str = "") -> None:
    """Strip all author/user metadata from double-anonymous peer-review .docx files."""
    cp = doc.core_properties
    cp.author = ""
    cp.last_modified_by = ""
    cp.comments = ""
    cp.subject = ""
    cp.keywords = ""
    cp.category = ""
    cp.title = title


def set_cell_margins(cell, top=80, bottom=80, left=110, right=110) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for m, val in [("top", top), ("bottom", bottom), ("left", left), ("right", right)]:
        node = OxmlElement(f"w:{m}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def set_table_booktabs_borders(table) -> None:
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f"""
        <w:tblBorders {nsdecls("w")}>
            <w:top w:val="single" w:sz="12" w:space="0" w:color="102A43"/>
            <w:bottom w:val="single" w:sz="12" w:space="0" w:color="102A43"/>
            <w:insideH w:val="single" w:sz="4" w:space="0" w:color="D9E2EC"/>
            <w:left w:val="none"/>
            <w:right w:val="none"/>
            <w:insideV w:val="none"/>
        </w:tblBorders>
        """
    )
    tblPr.append(borders)


def shade_cell(cell, hex_color: str) -> None:
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def latex_to_readable_unicode(expr: str) -> str:
    """Convert inline/display LaTeX math tokens to clean scholarly Unicode for Word."""
    s = expr.strip()
    # Strip sizing macros FIRST so \left never partially matches \le!
    for mod in [r"\left", r"\right", r"\bigl", r"\bigr", r"\Bigl", r"\Bigr", r"\!"]:
        s = s.replace(mod, "")

    replacements = [
        (r"\\varepsilon", "ε"),
        (r"\\epsilon", "ϵ"),
        (r"\\delta", "δ"),
        (r"\\sigma", "σ"),
        (r"\\Sigma", "Σ"),
        (r"\\mu", "μ"),
        (r"\\theta", "θ"),
        (r"\\lambda", "λ"),
        (r"\\gamma", "γ"),
        (r"\\alpha", "α"),
        (r"\\beta", "β"),
        (r"\\tau", "τ"),
        (r"\\zeta", "ζ"),
        (r"\\xi", "ξ"),
        (r"\\psi", "ψ"),
        (r"\\nu", "ν"),
        (r"\\pi", "π"),
        (r"\\rho", "ρ"),
        (r"\\kappa", "κ"),
        (r"\\Omega", "Ω"),
        (r"\\Delta", "Δ"),
        (r"\\eta", "η"),
        (r"\\geq", "≥"),
        (r"\\leq", "≤"),
        (r"\\ge(?=[^A-Za-z]|$)", "≥"),
        (r"\\le(?=[^A-Za-z]|$)", "≤"),
        (r"\\neq", "≠"),
        (r"\\approx", "≈"),
        (r"\\propto", "∝"),
        (r"\\times", "×"),
        (r"\\cdot", "·"),
        (r"\\pm(?=[^A-Za-z]|$)", "±"),
        (r"\\infty", "∞"),
        (r"\\in(?=[^A-Za-z]|$)", "∈"),
        (r"\\forall", "∀"),
        (r"\\sum", "∑"),
        (r"\\min", "min"),
        (r"\\max", "max"),
        (r"\\sup", "sup"),
        (r"\\ln", "ln"),
        (r"\\log", "log"),
        (r"\\exp", "exp"),
        (r"\\gg", "≫"),
        (r"\\ll", "≪"),
        (r"\\to(?=[^A-Za-z]|$)", "→"),
        (r"\\rightarrow", "→"),
        (r"\\leftrightarrow", "↔"),
        (r"\\implies", "⇒"),
        (r"\\sim", "∼"),
        (r"\\top", "⊤"),
        (r"\\square", "□"),
        (r"\\\|", "‖"),
        (r"\\mathbb\{E\}", "E"),
        (r"\\mathbb\{Q\}", "Q"),
        (r"\\mathbb\{P\}", "P"),
        (r"\\mathbb\{R\}", "R"),
        (r"\\mathcal\{N\}", "N"),
        (r"\\mathcal\{H\}", "H"),
        (r"\\mathcal\{S\}", "S"),
        (r"\\mathcal\{K\}", "K"),
        (r"\\mathcal\{P\}", "P"),
        (r"\\mathcal\{M\}", "M"),
        (r"\\operatorname\{Var\}", "Var"),
        (r"\\operatorname\{CVaR\}", "CVaR"),
        (r"\\underbrace\{([^{}]*)\}_\{\\text\{([^}]*)\}\}", r"[\1 (\2)]"),
        (r"\\text\{([^}]*)\}", r"\1"),
        (r"\\mathrm\{([^}]*)\}", r"\1"),
        (r"\\mathbf\{([^}]*)\}", r"\1"),
        (r"\\boldsymbol\{([^}]*)\}", r"\1"),
        (r"\\hat\{([^}]*)\}", r"\1̂"),
        (r"\\tilde\{([^}]*)\}", r"\1̃"),
        (r"\\bar\{([^}]*)\}", r"\1̄"),
        (r"\\underline\{([^}]*)\}", r"\1_"),
        (r"\\sqrt\{([^}]*)\}", r"√(\1)"),
        (r"\\begin\{bmatrix\}(.*?)\\end\{bmatrix\}", r"[\1]"),
        (r"\\\\", ", "),
        (r"\\middle\|", "|"),
        (r"\\,", " "),
        (r"\\;", " "),
        (r"\\quad", "   "),
        (r"\\qquad", "     "),
        (r"\\tag\{([^}]*)\}", r"   (\1)"),
        (r"\\\$", "$"),
    ]
    for pat, rep in replacements:
        s = re.sub(pat, rep, s)
    for _ in range(3):
        s = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1)/(\2)", s)
    s = s.replace(r"\{", "{").replace(r"\}", "}")
    s = re.sub(r"(?<!\\)[{}]", "", s)
    return s


def add_formatted_runs(p, text: str, base_size: float = 11.5) -> None:
    """Parse **bold**, *italic*, `code`, and inline $math$ into formatted Word runs."""
    text = text.replace("\\$", "§DOLLAR§")
    text = re.sub(r"\$([^$]+)\$", lambda m: latex_to_readable_unicode(m.group(1)), text)
    text = text.replace("§DOLLAR§", "$")

    token_pattern = re.compile(r"(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)")
    pos = 0
    for m in token_pattern.finditer(text):
        if m.start() > pos:
            r = p.add_run(text[pos : m.start()])
            r.font.name = "Times New Roman"
            r.font.size = Pt(base_size)
        tok = m.group(0)
        if tok.startswith("**") and tok.endswith("**"):
            r = p.add_run(tok[2:-2])
            r.bold = True
            r.font.name = "Times New Roman"
            r.font.size = Pt(base_size)
        elif tok.startswith("*") and tok.endswith("*"):
            r = p.add_run(tok[1:-1])
            r.italic = True
            r.font.name = "Times New Roman"
            r.font.size = Pt(base_size)
        elif tok.startswith("`") and tok.endswith("`"):
            r = p.add_run(tok[1:-1])
            r.font.name = "Times New Roman"
            r.font.size = Pt(base_size)
        pos = m.end()
    if pos < len(text):
        r = p.add_run(text[pos:])
        r.font.name = "Times New Roman"
        r.font.size = Pt(base_size)


def configure_base_doc(blinded: bool = True, title: str = "") -> Document:
    doc = Document()
    if blinded:
        sterilize_docx_metadata(doc, title=title)
    for section in doc.sections:
        section.top_margin = Inches(1.0)
        section.bottom_margin = Inches(1.0)
        section.left_margin = Inches(1.0)
        section.right_margin = Inches(1.0)
    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(12.0)
    normal.paragraph_format.line_spacing = 1.5
    normal.paragraph_format.space_after = Pt(6)
    return doc


def render_table_to_doc(doc: Document, parsed_rows: list[list[str]]) -> None:
    if not parsed_rows:
        return
    n_cols = max(len(r) for r in parsed_rows)
    tbl = doc.add_table(rows=len(parsed_rows), cols=n_cols)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_booktabs_borders(tbl)
    for r_idx, row_vals in enumerate(parsed_rows):
        for c_idx in range(n_cols):
            val = row_vals[c_idx] if c_idx < len(row_vals) else ""
            cell = tbl.cell(r_idx, c_idx)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            set_cell_margins(cell, top=65, bottom=65, left=85, right=85)
            p_cell = cell.paragraphs[0]
            p_cell.paragraph_format.space_after = Pt(0)
            p_cell.paragraph_format.line_spacing = 1.15
            if r_idx == 0:
                shade_cell(cell, "EAF0F6")
                add_formatted_runs(p_cell, f"**{val}**", base_size=9.5)
            else:
                if r_idx % 2 == 1:
                    shade_cell(cell, "FAFCFE")
                add_formatted_runs(p_cell, val, base_size=9.2)


def export_emerald_figure_formats(png_path: Path, fig_num: int) -> tuple[Path, Path]:
    """Export 300-DPI .jpeg and .tif versions required by Emerald Author Guidelines."""
    SUB_FIG_DIR.mkdir(parents=True, exist_ok=True)
    jpeg_out = SUB_FIG_DIR / f"Figure_{fig_num}.jpeg"
    tif_out = SUB_FIG_DIR / f"Figure_{fig_num}.tif"
    with Image.open(png_path) as im:
        rgb = im.convert("RGB")
        rgb.save(jpeg_out, format="JPEG", quality=96, dpi=(300, 300))
        rgb.save(tif_out, format="TIFF", compression="tiff_deflate", dpi=(300, 300))
    return jpeg_out, tif_out


def count_words_in_markdown(md_text: str) -> dict[str, int | bool]:
    lines = md_text.splitlines()
    n_figures = 0
    n_tables = 0
    in_table = False
    prose_lines = []
    all_lines_incl_tables = []

    for ln in lines:
        stripped = ln.strip()
        if re.match(r"^!\[.*\]\(.*\)$", stripped):
            n_figures += 1
            continue
        if stripped.startswith("**Table ") or stripped.startswith("*Source(s):*") or stripped.startswith("*Note:* Holm–Bonferroni"):
            # Table metadata lives in the separate Table file (counted in 280w/table allowance),
            # though we include it in all_lines_incl_tables for strict upper-bound transparency.
            all_lines_incl_tables.append(re.sub(r"[*_`]", "", stripped))
            continue
        if stripped.startswith("|") and stripped.endswith("|"):
            if not in_table:
                n_tables += 1
                in_table = True
            if not re.match(r"^\|[\s:\-\|]+\|$", stripped):
                all_lines_incl_tables.append(re.sub(r"\|", " ", stripped))
            continue
        else:
            in_table = False

        if stripped.startswith("$$") and stripped.endswith("$$"):
            prose_lines.append(latex_to_readable_unicode(stripped[2:-2]))
            all_lines_incl_tables.append(latex_to_readable_unicode(stripped[2:-2]))
            continue

        clean_ln = re.sub(r"^#+\s*", "", stripped)
        clean_ln = re.sub(r"\$([^$]+)\$", lambda m: latex_to_readable_unicode(m.group(1)), clean_ln)
        clean_ln = re.sub(r"[*_`]", "", clean_ln)
        prose_lines.append(clean_ln)
        all_lines_incl_tables.append(clean_ln)

    # 1. Body-only Structured Abstract count
    abs_body_m = re.search(r"## Structured Abstract\s+(.*?)\n\*\*Keywords:", md_text, flags=re.S)
    abs_body = abs_body_m.group(1) if abs_body_m else ""
    abs_body = re.sub(r"\*\*[^*]+\*\*\s*[–\-]?\s*", "", abs_body)
    abs_body = re.sub(r"\$([^$]+)\$", lambda m: latex_to_readable_unicode(m.group(1)), abs_body)
    abs_body = re.sub(r"[*_`]", "", abs_body)
    abstract_body_words = len(abs_body.split())

    # 2. Strict Emerald June 2026 Total Structured Abstract count (INCLUDING sub-headings, Keywords, and Paper type)
    abs_full_m = re.search(r"## Structured Abstract\s+(.*?)\n---", md_text, flags=re.S)
    abs_full = abs_full_m.group(1) if abs_full_m else ""
    abs_full = re.sub(r"\$([^$]+)\$", lambda m: latex_to_readable_unicode(m.group(1)), abs_full)
    abs_full = re.sub(r"[*_`]", "", abs_full)
    abstract_total_incl_headings_keywords_words = len(abs_full.split())
    abstract_strict_hyphen_tokens = len(re.findall(r"[A-Za-z0-9ε⁻³⁰\.]+", abs_full))

    # Position placeholders added in main body (`[Insert Table I near here]`, etc. = 5 words * 9 = 45 words)
    placeholder_words = 5 * (n_figures + n_tables)
    prose_words = len("\n".join(prose_lines).split()) + placeholder_words
    all_text_words = len("\n".join(all_lines_incl_tables).split())
    fig_table_equiv = 280 * (n_figures + n_tables)

    return {
        "structured_abstract_body_only_words": abstract_body_words,
        "structured_abstract_total_incl_headings_keywords_type_words": abstract_total_incl_headings_keywords_words,
        "structured_abstract_strict_hyphen_split_tokens": abstract_strict_hyphen_tokens,
        "abstract_limit_250_compliant": bool(
            abstract_total_incl_headings_keywords_words <= 250 and abstract_strict_hyphen_tokens <= 250
        ),
        "prose_and_references_words": prose_words,
        "all_text_including_table_cells_words": all_text_words,
        "n_figures": n_figures,
        "n_tables": n_tables,
        "figure_table_word_equivalent_280_each": fig_table_equiv,
        "ijpdlm_effective_total_words": prose_words + fig_table_equiv,
        "ijpdlm_strict_upper_bound_incl_cells": all_text_words + 280 * n_figures,
        "ijpdlm_limit": 10000,
        "compliant_under_10000": bool(
            (prose_words + fig_table_equiv) <= 10000 and (all_text_words + 280 * n_figures) <= 10000
        ),
    }


def build_supplementary_appendix_docx() -> None:
    """Build anonymized `IJPDLM_Supplementary_Appendix_S1.docx` from `docs/mathematical_proofs.md`."""
    doc = configure_base_doc(blinded=True, title="Supplementary Appendix S1: Formal Mathematical Proofs")
    proofs_text = PROOFS_MD.read_text(encoding="utf-8")
    # Remove Scarf (1958) secondary citation so every citation matches the main reference list
    proofs_text = proofs_text.replace("(Scarf, 1958; Delage and Ye, 2010)", "(Delage and Ye, 2010)")

    p_hdr = doc.add_paragraph()
    p_hdr.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_h = p_hdr.add_run("Supplementary Appendix S1: Complete Mathematical Derivations and Proofs for PPERM-DRO")
    r_h.bold = True
    r_h.font.name = "Times New Roman"
    r_h.font.size = Pt(14.0)

    lines = proofs_text.splitlines()
    i = 0
    while i < len(lines):
        stripped = lines[i].strip()
        if not stripped or stripped == "---" or stripped.startswith("# "):
            i += 1
            continue
        if stripped.startswith("## "):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(12)
            p.paragraph_format.space_after = Pt(4)
            r = p.add_run(stripped[3:].strip().replace("`", ""))
            r.bold = True
            r.font.name = "Times New Roman"
            r.font.size = Pt(12.5)
            i += 1
            continue
        if stripped.startswith("### "):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(8)
            p.paragraph_format.space_after = Pt(3)
            r = p.add_run(stripped[4:].strip().replace("`", ""))
            r.bold = False
            r.italic = True
            r.font.name = "Times New Roman"
            r.font.size = Pt(12.0)
            i += 1
            continue
        if stripped.startswith("$$"):
            eq_lines = []
            if stripped.endswith("$$") and len(stripped) > 4:
                eq_lines.append(stripped[2:-2])
                i += 1
            else:
                i += 1
                while i < len(lines) and not lines[i].strip().endswith("$$"):
                    eq_lines.append(lines[i].strip())
                    i += 1
                if i < len(lines):
                    eq_lines.append(lines[i].strip()[:-2])
                    i += 1
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            r = p.add_run(latex_to_readable_unicode(" ".join(eq_lines)))
            r.font.name = "Cambria Math"
            r.font.size = Pt(11.0)
            continue
        if stripped.startswith("- "):
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Inches(0.28)
            p.paragraph_format.first_line_indent = Inches(-0.14)
            add_formatted_runs(p, "• " + stripped[2:].strip(), base_size=11.5)
            i += 1
            continue
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        add_formatted_runs(p, stripped, base_size=11.5)
        i += 1

    doc.save(SUPP_DOCX)


def build_manuscript_docx() -> dict[str, int | bool]:
    md_text = MANUSCRIPT_MD.read_text(encoding="utf-8")
    audit = count_words_in_markdown(md_text)
    AUDIT_JSON.write_text(json.dumps(audit, indent=2), encoding="utf-8")

    title_line = next((l[2:].strip() for l in md_text.splitlines() if l.strip().startswith("# ")), "Manuscript")

    # 1. Blinded Main Body Document (`IJPDLM_Manuscript_Blinded.docx`)
    doc = configure_base_doc(blinded=True, title=title_line)
    # 2. Separate Tables Document (`IJPDLM_Tables.docx`)
    tables_doc = configure_base_doc(blinded=True, title="Tables (Table I – Table IV)")
    p_th = tables_doc.add_paragraph()
    p_th.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_th = p_th.add_run(f"Tables for: {title_line}")
    r_th.bold = True
    r_th.font.name = "Times New Roman"
    r_th.font.size = Pt(13.5)

    # 3. Separate Figures Document (`IJPDLM_Figures.docx`)
    figs_doc = configure_base_doc(blinded=True, title="Figures (Figure 1 – Figure 5)")
    p_fh = figs_doc.add_paragraph()
    p_fh.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_fh = p_fh.add_run(f"Figures for: {title_line}")
    r_fh.bold = True
    r_fh.font.name = "Times New Roman"
    r_fh.font.size = Pt(13.5)

    lines = md_text.splitlines()
    in_references = False
    i = 0
    n_lines = len(lines)
    fig_counter = 0
    tbl_counter = 0
    pending_table_title = ""

    while i < n_lines:
        ln = lines[i].rstrip()
        stripped = ln.strip()

        if not stripped or stripped == "---":
            i += 1
            continue

        # Capture explicit **Table I.** title for separate Tables file
        if re.match(r"^\*\*Table (?:I|II|III|IV)\.\*\*", stripped):
            pending_table_title = stripped
            i += 1
            continue

        # Display equation block $$ ... $$
        if stripped.startswith("$$"):
            eq_lines = []
            if stripped.endswith("$$") and len(stripped) > 4:
                eq_lines.append(stripped[2:-2])
                i += 1
            else:
                i += 1
                while i < n_lines and not lines[i].strip().endswith("$$"):
                    eq_lines.append(lines[i].strip())
                    i += 1
                if i < n_lines:
                    last_eq = lines[i].strip()[:-2].strip()
                    if last_eq:
                        eq_lines.append(last_eq)
                    i += 1
            eq_str = latex_to_readable_unicode(" ".join(eq_lines))
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(4)
            p.paragraph_format.space_after = Pt(6)
            r = p.add_run(eq_str)
            r.font.name = "Cambria Math"
            r.font.size = Pt(11.0)
            continue

        # Image block ![caption](path) -> Marker in main body + Separate Figures file + .jpeg/.tif export
        img_m = re.match(r"^!\[(.*)\]\((.*)\)$", stripped)
        if img_m:
            fig_counter += 1
            cap_text, img_path_str = img_m.group(1).strip(), img_m.group(2).strip()
            img_path = Path(img_path_str)
            if not img_path.exists():
                img_path = MANUSCRIPT_MD.parent.parent / img_path_str

            # Insert clear position label in main blinded manuscript
            p_pos = doc.add_paragraph()
            p_pos.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p_pos.paragraph_format.space_before = Pt(8)
            p_pos.paragraph_format.space_after = Pt(8)
            add_formatted_runs(p_pos, f"**[Insert Figure {fig_counter} near here]**", base_size=11.5)

            # Export .jpeg and .tif and add to `IJPDLM_Figures.docx`
            if img_path.exists():
                jpeg_path, _ = export_emerald_figure_formats(img_path, fig_counter)
                pf_lbl = figs_doc.add_paragraph()
                pf_lbl.paragraph_format.space_before = Pt(12)
                add_formatted_runs(pf_lbl, f"**[Position label in main text: Insert Figure {fig_counter} near here]**", base_size=10.5)
                pf_img = figs_doc.add_paragraph()
                pf_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
                pf_img.add_run().add_picture(str(jpeg_path), width=Inches(6.2))
                pf_cap = figs_doc.add_paragraph()
                pf_cap.paragraph_format.space_after = Pt(14)
                add_formatted_runs(pf_cap, f"**{cap_text}**", base_size=10.5)

            i += 1
            continue

        # Markdown Table -> Marker in main body + Separate `IJPDLM_Tables.docx`
        if stripped.startswith("|") and stripped.endswith("|"):
            tbl_Roman = ROMAN[tbl_counter]
            tbl_counter += 1
            tbl_lines = []
            while i < n_lines and lines[i].strip().startswith("|") and lines[i].strip().endswith("|"):
                tbl_lines.append(lines[i].strip())
                i += 1

            # Also check if immediately followed by *Note:* or *Source(s):* lines
            footnotes = []
            while i < n_lines:
                peek = lines[i].strip()
                if not peek:
                    i += 1
                    continue
                if peek.startswith("*Note:*") or peek.startswith("*Source(s):*"):
                    footnotes.append(peek)
                    i += 1
                else:
                    break

            # Insert clear position marker in main blinded body per Emerald rule
            p_tpos = doc.add_paragraph()
            p_tpos.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p_tpos.paragraph_format.space_before = Pt(8)
            p_tpos.paragraph_format.space_after = Pt(8)
            add_formatted_runs(p_tpos, f"**[Insert Table {tbl_Roman} near here]**", base_size=11.5)

            # Render full table in separate `IJPDLM_Tables.docx`
            parsed_rows = []
            for tl in tbl_lines:
                if re.match(r"^\|[\s:\-\|]+\|$", tl):
                    continue
                parsed_rows.append([c.strip() for c in tl.strip("|").split("|")])

            pt_lbl = tables_doc.add_paragraph()
            pt_lbl.paragraph_format.space_before = Pt(14)
            pt_lbl.paragraph_format.space_after = Pt(3)
            add_formatted_runs(pt_lbl, f"**[Position label in main text: Insert Table {tbl_Roman} near here]**", base_size=10.0)

            pt_cap = tables_doc.add_paragraph()
            pt_cap.paragraph_format.space_after = Pt(4)
            title_to_use = pending_table_title or f"**Table {tbl_Roman}.**"
            add_formatted_runs(pt_cap, title_to_use, base_size=11.0)
            pending_table_title = ""

            render_table_to_doc(tables_doc, parsed_rows)

            if not any("Source(s):" in fn for fn in footnotes):
                footnotes.append("*Source(s):* Authors' own work.")
            for fn in footnotes:
                pt_fn = tables_doc.add_paragraph()
                pt_fn.paragraph_format.space_before = Pt(3)
                pt_fn.paragraph_format.space_after = Pt(6)
                add_formatted_runs(pt_fn, fn, base_size=9.5)
            continue

        # Article Title (# ...)
        if stripped.startswith("# "):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(4)
            p.paragraph_format.space_after = Pt(12)
            r = p.add_run(stripped[2:].strip())
            r.bold = True
            r.font.name = "Times New Roman"
            r.font.size = Pt(15.0)
            i += 1
            continue

        # First-level Headings (## ...) -> BOLD (Emerald preferred format)
        if stripped.startswith("## "):
            sec_title = stripped[3:].strip()
            in_references = sec_title.lower().startswith("references")
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(14)
            p.paragraph_format.space_after = Pt(6)
            p.paragraph_format.keep_with_next = True
            r = p.add_run(sec_title.replace("`", ""))
            r.bold = True
            r.italic = False
            r.font.name = "Times New Roman"
            r.font.size = Pt(13.0)
            i += 1
            continue

        # Subsequent Sub-headings (### ...) -> MEDIUM ITALICS, NOT BOLD (Emerald preferred format!)
        if stripped.startswith("### "):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(10)
            p.paragraph_format.space_after = Pt(4)
            p.paragraph_format.keep_with_next = True
            r = p.add_run(stripped[4:].strip().replace("`", ""))
            r.bold = False
            r.italic = True
            r.font.name = "Times New Roman"
            r.font.size = Pt(12.0)
            i += 1
            continue

        # Bullet list items
        if stripped.startswith("- ") or stripped.startswith("* "):
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Inches(0.28)
            p.paragraph_format.first_line_indent = Inches(-0.14)
            p.paragraph_format.space_after = Pt(4)
            add_formatted_runs(p, "• " + stripped[2:].strip(), base_size=12.0 if not in_references else 10.5)
            i += 1
            continue

        # Reference entries (hanging indent) vs Normal paragraphs
        p = doc.add_paragraph()
        if in_references:
            p.paragraph_format.left_indent = Inches(0.35)
            p.paragraph_format.first_line_indent = Inches(-0.35)
            p.paragraph_format.space_after = Pt(4)
            p.paragraph_format.line_spacing = 1.2
            add_formatted_runs(p, stripped, base_size=10.5)
        else:
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            add_formatted_runs(p, stripped, base_size=12.0)
        i += 1

    BLINDED_DOCX.parent.mkdir(parents=True, exist_ok=True)
    doc.save(BLINDED_DOCX)
    tables_doc.save(TABLES_DOCX)
    figs_doc.save(FIGURES_DOCX)

    # 4. Separate Title Page (`IJPDLM_Title_Page.docx`)
    tp = configure_base_doc(blinded=False, title=title_line)
    p_t = tp.add_paragraph()
    p_t.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_t.paragraph_format.space_before = Pt(18)
    p_t.paragraph_format.space_after = Pt(16)
    rt = p_t.add_run(title_line)
    rt.bold = True
    rt.font.name = "Times New Roman"
    rt.font.size = Pt(15.5)

    meta_items = [
        "**Target Journal:** *International Journal of Physical Distribution & Logistics Management* (Emerald Publishing)",
        "**Article Classification:** Research Paper",
        "**Author:** Quang-Vinh Dang",
        "**Corresponding Author Email:** dqvinh87@gmail.com",
        "**ORCID iD:** [Insert ORCID iD in ScholarOne upon submission]",
        f"**Structured Abstract Word Count:** {audit['structured_abstract_total_incl_headings_keywords_type_words']} words total including sub-headings, Keywords, and Paper type ({audit['structured_abstract_body_only_words']} body words; Emerald maximum: 250 words).",
        f"**Total Manuscript Word Count:** {audit['prose_and_references_words']:,} text & reference words + {audit['n_figures']} figures & {audit['n_tables']} tables × 280 words ({audit['figure_table_word_equivalent_280_each']:,} word-equivalents) = **{audit['ijpdlm_effective_total_words']:,} total words** (IJPDLM maximum: 10,000 words).",
        "**Accompanying Submission Files:** (1) `IJPDLM_Manuscript_Blinded.docx` (double-anonymous main body), (2) `IJPDLM_Tables.docx` (Tables I–IV), (3) `IJPDLM_Figures.docx` + 300-DPI `Figure_1..5.jpeg/.tif`, (4) `IJPDLM_Acknowledgements_and_Declarations.docx`, and (5) `IJPDLM_Supplementary_Appendix_S1.docx`.",
    ]
    for item in meta_items:
        pm = tp.add_paragraph()
        add_formatted_runs(pm, item, base_size=11.5)
    tp.save(TITLE_DOCX)

    # 5. Separate Acknowledgements, Funding, Ethics & Author Biography (`IJPDLM_Acknowledgements_and_Declarations.docx`)
    ack = configure_base_doc(blinded=False, title="Acknowledgements, Declarations, and Author Biography")
    p_ah = ack.add_paragraph()
    r_ah = p_ah.add_run("Acknowledgements, Ethical Declarations, and Author Biography (Separate File per Emerald Guidelines)")
    r_ah.bold = True
    r_ah.font.name = "Times New Roman"
    r_ah.font.size = Pt(13.5)

    ack_sections = [
        "**Research Funding:** This research received no specific grant from any external funding agency in the public, commercial, or not-for-profit sectors.",
        "**Competing Interests:** The author declares no competing financial or non-financial interests.",
        "**Research Ethics and Informed Consent Statement:** This research involves no human participants, interviews, animal subjects, or primary personally identifiable records. All empirical analyses were conducted exclusively on publicly available, de-identified aggregate government registries published by the US Department of Agriculture (USDA ERS 2025 SRAM; USDA FNA 2005–2025 STARS) and the US Census Bureau.",
        "**Data and Code Availability (TOP Guidelines):** In accordance with Emerald's Transparency and Openness Promotion (TOP) guidelines, all empirical benchmark pipelines, conic optimization solvers (`PPERM-DRO` and `PPERM-ADMM`), statistical evaluation scripts, and figure generators are openly available at https://github.com/vinhqdang/food_security_distribution.",
        "**Permitted Use of AI / Computational Tools Disclosure:** Computational coding and language polishing complied with Emerald Publishing's Research and Publishing Ethics and AI Policy; the author verified all mathematical derivations, empirical federal datasets, statistical outputs, and scholarly references and takes full responsibility for the integrity and originality of the manuscript.",
        "**Author Biography (<= 100 words):** Quang-Vinh Dang conducts research in supply chain management, physical distribution optimization, data-driven decision systems, and resilient logistics network design. Correspondence can be directed to dqvinh87@gmail.com.",
    ]
    for item in ack_sections:
        pa = ack.add_paragraph()
        add_formatted_runs(pa, item, base_size=11.5)
    ack.save(ACK_DOCX)

    # 6. Anonymized Supplementary Appendix S1 (`IJPDLM_Supplementary_Appendix_S1.docx`)
    build_supplementary_appendix_docx()

    return audit


if __name__ == "__main__":
    res = build_manuscript_docx()
    print(json.dumps(res, indent=2))
