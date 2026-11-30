#!/usr/bin/env python3
"""
Build Emerald IJPDLM submission-ready Microsoft Word (.docx) files from the Markdown
manuscript source and run an automated IJPDLM Word-Count Compliance Audit:

IJPDLM Official Word Count Rule:
- Regular Research Paper: up to 10,000 words total
- Includes all text (structured abstract, main body, equations, references) PLUS
  280 words for each figure or table.
- Outputs:
  1. `manuscript/IJPDLM_Manuscript_Blinded.docx` (double-anonymous peer review main file)
  2. `manuscript/IJPDLM_Title_Page.docx` (separate ScholarOne author title page)
  3. `manuscript/word_count_audit.json` (exact verification report)
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

MANUSCRIPT_MD = Path("manuscript/IJPDLM_Manuscript.md")
BLINDED_DOCX = Path("manuscript/IJPDLM_Manuscript_Blinded.docx")
TITLE_DOCX = Path("manuscript/IJPDLM_Title_Page.docx")
AUDIT_JSON = Path("manuscript/word_count_audit.json")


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
        (r"\\ge", "≥"),
        (r"\\geq", "≥"),
        (r"\\le", "≤"),
        (r"\\leq", "≤"),
        (r"\\neq", "≠"),
        (r"\\approx", "≈"),
        (r"\\propto", "∝"),
        (r"\\times", "×"),
        (r"\\cdot", "·"),
        (r"\\pm", "±"),
        (r"\\infty", "∞"),
        (r"\\in", "∈"),
        (r"\\forall", "∀"),
        (r"\\sum", "∑"),
        (r"\\min", "min"),
        (r"\\max", "max"),
        (r"\\sup", "sup"),
        (r"\\ln", "ln"),
        (r"\\log", "log"),
        (r"\\exp", "exp"),
        (r"\\to", "→"),
        (r"\\rightarrow", "→"),
        (r"\\leftrightarrow", "↔"),
        (r"\\implies", "⇒"),
        (r"\\square", "□"),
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
        (r"\\text\{([^}]*)\}", r"\1"),
        (r"\\mathrm\{([^}]*)\}", r"\1"),
        (r"\\mathbf\{([^}]*)\}", r"\1"),
        (r"\\boldsymbol\{([^}]*)\}", r"\1"),
        (r"\\hat\{([^}]*)\}", r"\1̂"),
        (r"\\tilde\{([^}]*)\}", r"\1̃"),
        (r"\\bar\{([^}]*)\}", r"\1̄"),
        (r"\\underline\{([^}]*)\}", r"\1_"),
        (r"\\sqrt\{([^}]*)\}", r"√(\1)"),
        (r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1)/(\2)"),
        (r"\\left", ""),
        (r"\\right", ""),
        (r"\\bigl", ""),
        (r"\\bigr", ""),
        (r"\\Bigl", ""),
        (r"\\Bigr", ""),
        (r"\\!", ""),
        (r"\\,", " "),
        (r"\\;", " "),
        (r"\\quad", "   "),
        (r"\\qquad", "     "),
        (r"\\tag\{([^}]*)\}", r"   (\1)"),
        (r"\\\$", "$"),
    ]
    for pat, rep in replacements:
        s = re.sub(pat, rep, s)
    # Second pass for nested fractions if any
    s = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1)/(\2)", s)
    s = re.sub(r"[{}]", "", s)
    return s


def add_formatted_runs(p, text: str, base_size: float = 11.5) -> None:
    """Parse **bold**, *italic*, `code`, and inline $math$ into formatted Word runs."""
    text = text.replace("\\$", "§DOLLAR§")
    # Convert inline $...$ math first
    text = re.sub(r"\$([^$]+)\$", lambda m: latex_to_readable_unicode(m.group(1)), text)
    text = text.replace("§DOLLAR§", "$")

    token_pattern = re.compile(r"(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)")
    pos = 0
    for m in token_pattern.finditer(text):
        if m.start() > pos:
            r = p.add_run(text[pos:m.start()])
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
            r.font.name = "Consolas"
            r.font.size = Pt(base_size - 1.0)
        pos = m.end()
    if pos < len(text):
        r = p.add_run(text[pos:])
        r.font.name = "Times New Roman"
        r.font.size = Pt(base_size)


def configure_base_doc() -> Document:
    doc = Document()
    for section in doc.sections:
        section.top_margin = Inches(1.0)
        section.bottom_margin = Inches(1.0)
        section.left_margin = Inches(1.0)
        section.right_margin = Inches(1.0)
    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(11.5)
    normal.paragraph_format.line_spacing = 1.35
    normal.paragraph_format.space_after = Pt(6)
    return doc


def count_words_in_markdown(md_text: str) -> dict[str, int]:
    """
    Exact IJPDLM word-count audit:
    Counts all prose, headings, structured abstract, captions, equations, and reference words,
    excluding Markdown table cells & image links (since IJPDLM assigns a flat 280 words per
    table or figure, and double-counting table cells on top of 280 would be inaccurate — though
    we report BOTH with and without table cell words for full transparency!).
    """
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

    # Count structured abstract body words (Purpose..Originality/value)
    abs_match = re.search(r"## Structured Abstract\s+(.*?)\n\*\*Keywords:", md_text, flags=re.S)
    abs_text = abs_match.group(1) if abs_match else ""
    abs_text = re.sub(r"\*\*[^*]+\*\*\s*[–\-]?\s*", "", abs_text)
    abs_text = re.sub(r"\$([^$]+)\$", lambda m: latex_to_readable_unicode(m.group(1)), abs_text)
    abstract_words = len(abs_text.split())

    prose_words = len("\n".join(prose_lines).split())
    all_text_words = len("\n".join(all_lines_incl_tables).split())
    fig_table_equiv = 280 * (n_figures + n_tables)

    return {
        "structured_abstract_body_words": abstract_words,
        "abstract_limit_250_compliant": bool(abstract_words <= 250),
        "prose_and_references_words": prose_words,
        "all_text_including_table_cells_words": all_text_words,
        "n_figures": n_figures,
        "n_tables": n_tables,
        "figure_table_word_equivalent_280_each": fig_table_equiv,
        "ijpdlm_effective_total_words": prose_words + fig_table_equiv,
        "ijpdlm_strict_upper_bound_incl_cells": all_text_words + 280 * n_figures,
        "ijpdlm_limit": 10000,
        "compliant_under_10000": bool((prose_words + fig_table_equiv) <= 10000 and (all_text_words + 280 * n_figures) <= 10000),
    }


def build_manuscript_docx() -> dict[str, int]:
    md_text = MANUSCRIPT_MD.read_text(encoding="utf-8")
    audit = count_words_in_markdown(md_text)
    AUDIT_JSON.write_text(json.dumps(audit, indent=2), encoding="utf-8")

    doc = configure_base_doc()
    lines = md_text.splitlines()
    in_references = False
    i = 0
    n_lines = len(lines)

    while i < n_lines:
        ln = lines[i].rstrip()
        stripped = ln.strip()

        if not stripped or stripped == "---":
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

        # Image block ![caption](path)
        img_m = re.match(r"^!\[(.*)\]\((.*)\)$", stripped)
        if img_m:
            cap_text, img_path_str = img_m.group(1), img_m.group(2)
            img_path = Path(img_path_str)
            if not img_path.exists():
                img_path = MANUSCRIPT_MD.parent.parent / img_path_str
            if img_path.exists():
                p_img = doc.add_paragraph()
                p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p_img.paragraph_format.space_before = Pt(8)
                p_img.paragraph_format.space_after = Pt(3)
                p_img.add_run().add_picture(str(img_path), width=Inches(6.25))
            if cap_text:
                p_cap = doc.add_paragraph()
                p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p_cap.paragraph_format.space_after = Pt(10)
                add_formatted_runs(p_cap, f"**{cap_text}**", base_size=10.0)
            i += 1
            continue

        # Markdown Table
        if stripped.startswith("|") and stripped.endswith("|"):
            tbl_lines = []
            while i < n_lines and lines[i].strip().startswith("|") and lines[i].strip().endswith("|"):
                tbl_lines.append(lines[i].strip())
                i += 1
            parsed_rows = []
            for tl in tbl_lines:
                if re.match(r"^\|[\s:\-\|]+\|$", tl):
                    continue
                cells = [c.strip() for c in tl.strip("|").split("|")]
                parsed_rows.append(cells)
            if parsed_rows:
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
                        p_cell.paragraph_format.line_spacing = 1.12
                        if r_idx == 0:
                            shade_cell(cell, "EAF0F6")
                            add_formatted_runs(p_cell, f"**{val}**", base_size=9.2)
                        else:
                            if r_idx % 2 == 1:
                                shade_cell(cell, "FAFCFE")
                            add_formatted_runs(p_cell, val, base_size=9.0)
                p_sp = doc.add_paragraph()
                p_sp.paragraph_format.space_after = Pt(4)
            continue

        # Headings
        if stripped.startswith("# "):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(4)
            p.paragraph_format.space_after = Pt(12)
            r = p.add_run(stripped[2:].strip())
            r.bold = True
            r.font.name = "Times New Roman"
            r.font.size = Pt(15.5)
            r.font.color.rgb = RGBColor(16, 42, 67)
            i += 1
            continue

        if stripped.startswith("## "):
            sec_title = stripped[3:].strip()
            in_references = sec_title.lower().startswith("references")
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(14)
            p.paragraph_format.space_after = Pt(6)
            p.paragraph_format.keep_with_next = True
            r = p.add_run(sec_title)
            r.bold = True
            r.font.name = "Times New Roman"
            r.font.size = Pt(13.0)
            r.font.color.rgb = RGBColor(16, 42, 67)
            i += 1
            continue

        if stripped.startswith("### "):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(10)
            p.paragraph_format.space_after = Pt(4)
            p.paragraph_format.keep_with_next = True
            r = p.add_run(stripped[4:].strip())
            r.bold = True
            r.italic = True
            r.font.name = "Times New Roman"
            r.font.size = Pt(11.8)
            r.font.color.rgb = RGBColor(36, 59, 83)
            i += 1
            continue

        # Bullet list items
        if stripped.startswith("- ") or stripped.startswith("* "):
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Inches(0.28)
            p.paragraph_format.first_line_indent = Inches(-0.14)
            p.paragraph_format.space_after = Pt(3)
            add_formatted_runs(p, "• " + stripped[2:].strip(), base_size=11.0 if not in_references else 10.2)
            i += 1
            continue

        # Reference entries (hanging indent) vs Normal paragraphs
        p = doc.add_paragraph()
        if in_references:
            p.paragraph_format.left_indent = Inches(0.35)
            p.paragraph_format.first_line_indent = Inches(-0.35)
            p.paragraph_format.space_after = Pt(4)
            p.paragraph_format.line_spacing = 1.18
            add_formatted_runs(p, stripped, base_size=10.2)
        else:
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            add_formatted_runs(p, stripped, base_size=11.5)
        i += 1

    BLINDED_DOCX.parent.mkdir(parents=True, exist_ok=True)
    doc.save(BLINDED_DOCX)

    # Separate Title Page for ScholarOne Double-Anonymous Submission
    tp = configure_base_doc()
    title_line = next((l[2:].strip() for l in lines if l.strip().startswith("# ")), "Manuscript Title")
    p_t = tp.add_paragraph()
    p_t.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_t.paragraph_format.space_before = Pt(24)
    p_t.paragraph_format.space_after = Pt(18)
    rt = p_t.add_run(title_line)
    rt.bold = True
    rt.font.name = "Times New Roman"
    rt.font.size = Pt(16)

    meta_items = [
        "**Target Journal:** *International Journal of Physical Distribution & Logistics Management* (Emerald Publishing)",
        "**Article Type:** Research Paper",
        "**Author:** Quang-Vinh Dang (Corresponding Author: dqvinh87@gmail.com)",
        f"**Word Count Audit:** {audit['prose_and_references_words']:,} text & reference words + {audit['n_figures']} figures & {audit['n_tables']} tables × 280 words ({audit['figure_table_word_equivalent_280_each']:,} word-equivalents) = **{audit['ijpdlm_effective_total_words']:,} total words** (IJPDLM limit: 10,000 words).",
        "**Data & Code Availability:** All empirical pipelines (USDA ERS 2025 SRAM, USDA FNA 2005–2025 STARS, US Census 2020 Gazetteer), optimization solvers (`PPERM-DRO` & `PPERM-ADMM`), statistical test scripts, and figures are openly archived at https://github.com/vinhqdang/food_security_distribution.",
    ]
    for item in meta_items:
        pm = tp.add_paragraph()
        add_formatted_runs(pm, item, base_size=11.5)
    tp.save(TITLE_DOCX)

    return audit


if __name__ == "__main__":
    res = build_manuscript_docx()
    print(json.dumps(res, indent=2))
