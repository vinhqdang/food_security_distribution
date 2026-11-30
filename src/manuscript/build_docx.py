#!/usr/bin/env python3
"""
Build the complete Emerald IJPDLM ScholarOne submission package (.docx + 300-DPI .jpeg/.tif)
with 100% NATIVE Microsoft Word Office MathML (`<m:oMath>` / `<m:oMathPara>`) equations,
strictly conforming to the official Emerald Publishing Author Guidelines (June 2026):

1. `manuscript/IJPDLM_Manuscript_Blinded.docx`
   - Double-anonymous main manuscript (sterile `.docx` metadata)
   - Every inline `$...$` and display `$$...$$` equation compiled into genuine Microsoft
     Word Equation Editor OMML (`<m:oMath>` / `<m:oMathPara>`) objects — zero raw `_`, `^`,
     or unrendered LaTeX macros!
   - Structured Abstract <= 250 words TOTAL (including sub-headings, Keywords, Paper type)
   - First-level headings in Bold; second-level sub-headings in Medium Italics (not bold)
   - Clear `[Insert Table I near here]` and `[Insert Figure 1 near here]` position markers
2. `manuscript/IJPDLM_Tables.docx`
   - Separate Tables file (`Table I`–`Table IV` in Roman numerals) with native OMML math
     inside cells and headers, footnotes, and `Source(s): Authors' own work.`
3. `manuscript/IJPDLM_Figures.docx` + `manuscript/submission_figures/Figure_1..5.{jpeg,tif}`
4. `manuscript/IJPDLM_Title_Page.docx`
5. `manuscript/IJPDLM_Acknowledgements_and_Declarations.docx`
6. `manuscript/IJPDLM_Supplementary_Appendix_S1.docx` (with native OMML math throughout)
7. `manuscript/word_count_audit.json`
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from copy import deepcopy
import subprocess
import tempfile
from PIL import Image
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt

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
_OMML_CACHE: dict[tuple[str, bool], object] = {}


def sterilize_docx_metadata(doc: Document, title: str = "") -> None:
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


def warm_pandoc_omml_cache(md_texts: list[str]) -> None:
    """
    Batch-compile every unique inline `$...$` and display `$$...$$` LaTeX formula
    across all input Markdown documents via a single `pandoc` invocation into genuine
    Microsoft Office MathML (`<m:oMath>` / `<m:oMathPara>`) XML nodes.
    """
    unique_exprs: list[tuple[str, bool]] = []
    seen: set[tuple[str, bool]] = set()

    for raw in md_texts:
        masked = raw.replace("\\$", "DOLLAR")
        for d in re.findall(r"\$\$(.*?)\$\$", masked, flags=re.S):
            key = (" ".join(d.strip().splitlines()).strip(), True)
            if key not in seen:
                seen.add(key)
                unique_exprs.append(key)
        no_disp = re.sub(r"\$\$(.*?)\$\$", "", masked, flags=re.S)
        for inl in re.findall(r"\$([^$\n]+)\$", no_disp):
            key = (inl.strip(), False)
            if key not in seen:
                seen.add(key)
                unique_exprs.append(key)

    if not unique_exprs:
        return

    chunks = []
    tags: dict[int, str | None] = {}
    for idx, (expr, is_disp) in enumerate(unique_exprs):
        tag_m = re.search(r"\\tag\{([^}]*)\}", expr)
        tags[idx] = tag_m.group(1).strip() if tag_m else None
        clean_expr = re.sub(r"\\tag\{[^}]*\}", "", expr).strip()
        if is_disp:
            chunks.append(f"@@EQMARK_{idx}@@\n\n$${clean_expr}$$")
        else:
            chunks.append(f"@@EQMARK_{idx}@@ ${clean_expr}$")

    batch_md = "\n\n".join(chunks) + "\n"
    with tempfile.TemporaryDirectory() as tmpd:
        in_md = Path(tmpd) / "batch.md"
        out_docx = Path(tmpd) / "batch.docx"
        in_md.write_text(batch_md, encoding="utf-8")
        subprocess.run(
            ["pandoc", str(in_md), "-f", "markdown+tex_math_dollars", "-t", "docx", "-o", str(out_docx)],
            check=True,
        )
        bdoc = Document(str(out_docx))
        paras = bdoc.paragraphs
        p_idx = 0
        m_ns = "{http://schemas.openxmlformats.org/officeDocument/2006/math}"
        while p_idx < len(paras):
            ptxt = paras[p_idx].text
            mm = re.search(r"@@EQMARK_(\d+)@@", ptxt)
            if mm:
                eq_id = int(mm.group(1))
                orig_key = unique_exprs[eq_id]
                _, is_disp = orig_key
                if is_disp:
                    nxt_p = paras[p_idx + 1]._p
                    omml_node = nxt_p.find(f"{m_ns}oMath")
                    if omml_node is None:
                        omml_para = nxt_p.find(f"{m_ns}oMathPara")
                        if omml_para is not None:
                            omml_node = omml_para.find(f"{m_ns}oMath")
                    _OMML_CACHE[orig_key] = (deepcopy(omml_node), tags[eq_id])
                    p_idx += 2
                    continue
                else:
                    omml_inline = paras[p_idx]._p.find(f"{m_ns}oMath")
                    if omml_inline is not None:
                        _OMML_CACHE[orig_key] = (deepcopy(omml_inline), None)
            p_idx += 1


def append_omml_to_paragraph(p, tex: str, display: bool = False) -> None:
    key = (" ".join(tex.strip().splitlines()).strip() if display else tex.strip(), display)
    if key not in _OMML_CACHE:
        warm_pandoc_omml_cache([f"$${key[0]}$$" if display else f"${key[0]}$"])
    omml_el, tag_str = _OMML_CACHE[key]
    p._p.append(deepcopy(omml_el))
    if display and tag_str:
        r_tag = p.add_run(f"      ({tag_str})")
        r_tag.font.name = "Times New Roman"
        r_tag.font.size = Pt(11.5)


def _add_styled_text_segment(p, seg: str, base_size: float, force_bold: bool = False, force_italic: bool = False) -> None:
    """Add non-math Markdown text (`**bold**`, `*italic*`, `` `code` ``) to paragraph p."""
    if not seg:
        return
    token_pattern = re.compile(r"(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)")
    pos = 0
    for m in token_pattern.finditer(seg):
        if m.start() > pos:
            r = p.add_run(seg[pos : m.start()])
            r.bold = force_bold
            r.italic = force_italic
            r.font.name = "Times New Roman"
            r.font.size = Pt(base_size)
        tok = m.group(0)
        if tok.startswith("**") and tok.endswith("**"):
            r = p.add_run(tok[2:-2])
            r.bold = True
            r.italic = force_italic
            r.font.name = "Times New Roman"
            r.font.size = Pt(base_size)
        elif tok.startswith("*") and tok.endswith("*"):
            r = p.add_run(tok[1:-1])
            r.bold = force_bold
            r.italic = True
            r.font.name = "Times New Roman"
            r.font.size = Pt(base_size)
        elif tok.startswith("`") and tok.endswith("`"):
            r = p.add_run(tok[1:-1])
            r.bold = force_bold
            r.italic = force_italic
            r.font.name = "Times New Roman"
            r.font.size = Pt(base_size)
        pos = m.end()
    if pos < len(seg):
        r = p.add_run(seg[pos:])
        r.bold = force_bold
        r.italic = force_italic
        r.font.name = "Times New Roman"
        r.font.size = Pt(base_size)


def add_formatted_runs(p, text: str, base_size: float = 12.0) -> None:
    """
    Parse inline `$math$`, `**bold**`, `*italic*`, and `` `code` `` cleanly,
    converting every `$math$` span into a native Microsoft Word `<m:oMath>` object!
    Also handles `$math$` wrapped inside `*...*` or `**...**` (such as Theorem/Proposition statements).
    """
    s = text.replace("\\$", "§DOLLAR§")

    # Detect if the entire sentence/clause or segments wrap $math$ inside *...* (e.g., Theorem statements)
    # Split s by inline $...$ FIRST so math tokens (`*`, `_`, `^`) are never mangled by Markdown!
    math_pattern = re.compile(r"\$([^$\n]+)\$")
    pos = 0
    # Track active outer *italic* / **bold** state across math boundaries!
    bold_open = False
    italic_open = False

    def update_markdown_state(chunk: str, b_state: bool, i_state: bool) -> tuple[str, bool, bool]:
        r"""
        Handle unbalanced ** or * markers that open before a $math$ span and close after it
        (e.g., `*For all $\varepsilon > 0$ and $\delta \in (0,1)$, ...*`).
        """
        # Temporarily mask balanced **...**, *...*, and `...` inside this chunk
        masked = re.sub(r"`[^`]+`", lambda m: "X" * len(m.group(0)), chunk)
        masked = re.sub(r"\*\*[^*]+\*\*", lambda m: "X" * len(m.group(0)), masked)
        masked = re.sub(r"\*[^*]+\*", lambda m: "X" * len(m.group(0)), masked)

        # Check remaining unmatched ** or * in chunk
        out_chars = list(chunk)
        idx = 0
        while idx < len(masked):
            if masked[idx : idx + 2] == "**":
                b_state = not b_state
                out_chars[idx] = ""
                out_chars[idx + 1] = ""
                idx += 2
            elif masked[idx] == "*":
                i_state = not i_state
                out_chars[idx] = ""
                idx += 1
            else:
                idx += 1
        return "".join(out_chars), b_state, i_state

    for m in math_pattern.finditer(s):
        before = s[pos : m.start()].replace("§DOLLAR§", "$")
        prev_b, prev_i = bold_open, italic_open
        cleaned_before, bold_open, italic_open = update_markdown_state(before, bold_open, italic_open)
        # If state toggled inside `before`, split at the toggle point or apply active style cleanly:
        # Specifically, if `before` starts with `*` (opening theorem italics), `prev_i` was False and `italic_open` became True -> render `cleaned_before` with `italic_open` if toggle was at start, or `prev_i` if toggle was at end!
        stripped_b = before.lstrip()
        toggled_at_start = stripped_b.startswith("*")
        seg_b = bold_open if toggled_at_start else prev_b
        seg_i = italic_open if toggled_at_start else prev_i
        _add_styled_text_segment(p, cleaned_before, base_size, force_bold=seg_b, force_italic=seg_i)

        # Append genuine Word <m:oMath> inline equation!
        append_omml_to_paragraph(p, m.group(1), display=False)
        pos = m.end()

    if pos < len(s):
        tail = s[pos:].replace("§DOLLAR§", "$")
        prev_b, prev_i = bold_open, italic_open
        cleaned_tail, bold_open, italic_open = update_markdown_state(tail, bold_open, italic_open)
        stripped_t = tail.lstrip()
        toggled_at_start = stripped_t.startswith("*")
        seg_b = bold_open if toggled_at_start else prev_b
        seg_i = italic_open if toggled_at_start else prev_i
        _add_styled_text_segment(p, cleaned_tail, base_size, force_bold=seg_b, force_italic=seg_i)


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
    SUB_FIG_DIR.mkdir(parents=True, exist_ok=True)
    jpeg_out = SUB_FIG_DIR / f"Figure_{fig_num}.jpeg"
    tif_out = SUB_FIG_DIR / f"Figure_{fig_num}.tif"
    with Image.open(png_path) as im:
        rgb = im.convert("RGB")
        rgb.save(jpeg_out, format="JPEG", quality=96, dpi=(300, 300))
        rgb.save(tif_out, format="TIFF", compression="tiff_deflate", dpi=(300, 300))
    return jpeg_out, tif_out


def _math_to_wordcount_tokens(expr: str) -> str:
    """Clean LaTeX commands purely for accurate word-count estimation."""
    s = re.sub(r"\\[A-Za-z]+", " ", expr)
    s = re.sub(r"[{}_^]", " ", s)
    return s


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
            toks = _math_to_wordcount_tokens(stripped[2:-2])
            prose_lines.append(toks)
            all_lines_incl_tables.append(toks)
            continue

        clean_ln = re.sub(r"^#+\s*", "", stripped)
        clean_ln = re.sub(r"\$([^$]+)\$", lambda m: _math_to_wordcount_tokens(m.group(1)), clean_ln)
        clean_ln = re.sub(r"[*_`]", "", clean_ln)
        prose_lines.append(clean_ln)
        all_lines_incl_tables.append(clean_ln)

    abs_body_m = re.search(r"## Structured Abstract\s+(.*?)\n\*\*Keywords:", md_text, flags=re.S)
    abs_body = abs_body_m.group(1) if abs_body_m else ""
    abs_body = re.sub(r"\*\*[^*]+\*\*\s*[–\-]?\s*", "", abs_body)
    abs_body = re.sub(r"\$([^$]+)\$", lambda m: _math_to_wordcount_tokens(m.group(1)), abs_body)
    abs_body = re.sub(r"[*_`]", "", abs_body)
    abstract_body_words = len(abs_body.split())

    abs_full_m = re.search(r"## Structured Abstract\s+(.*?)\n---", md_text, flags=re.S)
    abs_full = abs_full_m.group(1) if abs_full_m else ""
    abs_full = re.sub(r"\$([^$]+)\$", lambda m: _math_to_wordcount_tokens(m.group(1)), abs_full)
    abs_full = re.sub(r"[*_`]", "", abs_full)
    abstract_total_words = len(abs_full.split())
    abstract_strict_tokens = len(re.findall(r"[A-Za-z0-9\.]+", abs_full))

    placeholder_words = 5 * (n_figures + n_tables)
    prose_words = len("\n".join(prose_lines).split()) + placeholder_words
    all_text_words = len("\n".join(all_lines_incl_tables).split())
    fig_table_equiv = 280 * (n_figures + n_tables)

    return {
        "structured_abstract_body_only_words": abstract_body_words,
        "structured_abstract_total_incl_headings_keywords_type_words": abstract_total_words,
        "structured_abstract_strict_hyphen_split_tokens": abstract_strict_tokens,
        "abstract_limit_250_compliant": bool(abstract_total_words <= 250 and abstract_strict_tokens <= 250),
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
    doc = configure_base_doc(blinded=True, title="Supplementary Appendix S1: Formal Mathematical Proofs")
    proofs_text = PROOFS_MD.read_text(encoding="utf-8")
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
            p.paragraph_format.keep_with_next = True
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
            p.paragraph_format.keep_with_next = True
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
            p.paragraph_format.space_before = Pt(4)
            p.paragraph_format.space_after = Pt(6)
            append_omml_to_paragraph(p, " ".join(eq_lines), display=True)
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
    warm_pandoc_omml_cache([md_text, PROOFS_MD.read_text(encoding="utf-8")])
    audit = count_words_in_markdown(md_text)
    AUDIT_JSON.write_text(json.dumps(audit, indent=2), encoding="utf-8")

    title_line = next((l[2:].strip() for l in md_text.splitlines() if l.strip().startswith("# ")), "Manuscript")

    doc = configure_base_doc(blinded=True, title=title_line)
    tables_doc = configure_base_doc(blinded=True, title="Tables (Table I – Table IV)")
    p_th = tables_doc.add_paragraph()
    p_th.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_th = p_th.add_run(f"Tables for: {title_line}")
    r_th.bold = True
    r_th.font.name = "Times New Roman"
    r_th.font.size = Pt(13.5)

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

        if re.match(r"^\*\*Table (?:I|II|III|IV)\.\*\*", stripped):
            pending_table_title = stripped
            i += 1
            continue

        # Display equation block $$ ... $$ -> Native Word <m:oMath>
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
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(6)
            p.paragraph_format.space_after = Pt(8)
            append_omml_to_paragraph(p, " ".join(eq_lines), display=True)
            continue

        img_m = re.match(r"^!\[(.*)\]\((.*)\)$", stripped)
        if img_m:
            fig_counter += 1
            cap_text, img_path_str = img_m.group(1).strip(), img_m.group(2).strip()
            img_path = Path(img_path_str)
            if not img_path.exists():
                img_path = MANUSCRIPT_MD.parent.parent / img_path_str

            p_pos = doc.add_paragraph()
            p_pos.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p_pos.paragraph_format.space_before = Pt(8)
            p_pos.paragraph_format.space_after = Pt(8)
            add_formatted_runs(p_pos, f"**[Insert Figure {fig_counter} near here]**", base_size=12.0)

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

        if stripped.startswith("|") and stripped.endswith("|"):
            tbl_Roman = ROMAN[tbl_counter]
            tbl_counter += 1
            tbl_lines = []
            while i < n_lines and lines[i].strip().startswith("|") and lines[i].strip().endswith("|"):
                tbl_lines.append(lines[i].strip())
                i += 1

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

            p_tpos = doc.add_paragraph()
            p_tpos.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p_tpos.paragraph_format.space_before = Pt(8)
            p_tpos.paragraph_format.space_after = Pt(8)
            add_formatted_runs(p_tpos, f"**[Insert Table {tbl_Roman} near here]**", base_size=12.0)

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

        if stripped.startswith("- ") or stripped.startswith("* "):
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Inches(0.28)
            p.paragraph_format.first_line_indent = Inches(-0.14)
            p.paragraph_format.space_after = Pt(4)
            add_formatted_runs(p, "• " + stripped[2:].strip(), base_size=12.0 if not in_references else 10.5)
            i += 1
            continue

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

    # Separate Title Page (`IJPDLM_Title_Page.docx`)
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
        "**Accompanying Submission Files:** (1) `IJPDLM_Manuscript_Blinded.docx` (double-anonymous main body with native Word OMML equations), (2) `IJPDLM_Tables.docx` (Tables I–IV), (3) `IJPDLM_Figures.docx` + 300-DPI `Figure_1..5.jpeg/.tif`, (4) `IJPDLM_Acknowledgements_and_Declarations.docx`, and (5) `IJPDLM_Supplementary_Appendix_S1.docx`.",
    ]
    for item in meta_items:
        pm = tp.add_paragraph()
        add_formatted_runs(pm, item, base_size=11.5)
    tp.save(TITLE_DOCX)

    # Separate Acknowledgements, Funding, Ethics & Author Biography (`IJPDLM_Acknowledgements_and_Declarations.docx`)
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

    build_supplementary_appendix_docx()
    return audit


if __name__ == "__main__":
    res = build_manuscript_docx()
    print(json.dumps(res, indent=2))
