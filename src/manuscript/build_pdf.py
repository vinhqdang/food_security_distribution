#!/usr/bin/env python3
"""
Render publication-grade Emerald IJPDLM PDF manuscripts (`IJPDLM_Manuscript_Preprint.pdf`
and `IJPDLM_Manuscript_Blinded.pdf`) from `manuscript/IJPDLM_Manuscript.md` using WeasyPrint
with academic serif typography, balanced-brace LaTeX math rendering (stacked fractions,
radicals, subscripts/superscripts, equation numbers), booktabs tables, 300-DPI figures,
and running headers/footers.
"""

from __future__ import annotations

import html
import re
from pathlib import Path
import markdown
from weasyprint import HTML

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
MANUSCRIPT_MD = ROOT_DIR / "manuscript/IJPDLM_Manuscript.md"
PREPRINT_PDF = ROOT_DIR / "manuscript/IJPDLM_Manuscript_Preprint.pdf"
BLINDED_PDF = ROOT_DIR / "manuscript/IJPDLM_Manuscript_Blinded.pdf"


def _find_brace_group(s: str, open_idx: int) -> tuple[str, int] | None:
    """Given index of '{' in s, return (inner_content, index_after_matching_'}')."""
    if open_idx >= len(s) or s[open_idx] != "{":
        return None
    depth = 0
    for idx in range(open_idx, len(s)):
        if s[idx] == "{" and (idx == 0 or s[idx - 1] != "\\"):
            depth += 1
        elif s[idx] == "}" and (idx == 0 or s[idx - 1] != "\\"):
            depth -= 1
            if depth == 0:
                return s[open_idx + 1 : idx], idx + 1
    return None


def _replace_unary_cmd(s: str, cmd: str, formatter) -> str:
    r"""Replace balanced \cmd{...} recursively from inside out."""
    needle = "\\" + cmd + "{"
    while True:
        pos = s.find(needle)
        if pos == -1:
            break
        brace_start = pos + len(cmd) + 1
        grp = _find_brace_group(s, brace_start)
        if grp is None:
            break
        inner, end_idx = grp
        inner_rendered = _replace_unary_cmd(inner, cmd, formatter)
        s = s[:pos] + formatter(inner_rendered) + s[end_idx:]
    return s


def _replace_frac(s: str) -> str:
    """Replace balanced \frac{num}{den} recursively with stacked HTML fraction."""
    needle = r"\frac{"
    while True:
        pos = s.find(needle)
        if pos == -1:
            break
        grp1 = _find_brace_group(s, pos + 5)
        if grp1 is None:
            break
        num_str, pos2 = grp1
        while pos2 < len(s) and s[pos2].isspace():
            pos2 += 1
        grp2 = _find_brace_group(s, pos2)
        if grp2 is None:
            break
        den_str, end_idx = grp2
        num_r = _replace_frac(num_str)
        den_r = _replace_frac(den_str)
        frac_html = f"<span class='mfrac'><span class='mnum'>{num_r}</span><span class='mden'>{den_r}</span></span>"
        s = s[:pos] + frac_html + s[end_idx:]
    return s


def _replace_sub_sup(s: str) -> str:
    """Replace _{...} and ^{...} with balanced brace matching, then single-char _x and ^x."""
    for sym, tag in [("_", "sub"), ("^", "sup")]:
        i = 0
        out = []
        while i < len(s):
            if s[i] == sym and i + 1 < len(s) and s[i + 1] == "{":
                grp = _find_brace_group(s, i + 1)
                if grp is not None:
                    inner, nxt = grp
                    out.append(f"<{tag}>{_replace_sub_sup(inner)}</{tag}>")
                    i = nxt
                    continue
            out.append(s[i])
            i += 1
        s = "".join(out)

    s = re.sub(r"_([A-Za-z0-9α-ωΑ-Ω∞])", r"<sub>\1</sub>", s)
    s = re.sub(r"\^([A-Za-z0-9α-ωΑ-Ω\+\-\*⊤])", r"<sup>\1</sup>", s)
    return s


def latex_math_to_html(expr: str) -> str:
    """Convert inline or display LaTeX math into publication-grade HTML."""
    s = expr.strip()

    # Extract equation tag if present: \tag{1}
    tag_str = ""
    tag_m = re.search(r"\\tag\{([^}]*)\}", s)
    if tag_m:
        tag_str = tag_m.group(1)
        s = re.sub(r"\\tag\{[^}]*\}", "", s).strip()

    # Protect escaped braces \{ and \} and escaped \$
    s = s.replace(r"\{", "§LBRACE§").replace(r"\}", "§RBRACE§").replace(r"\$", "§DOLLAR§")

    # Strip sizing modifiers FIRST (before \le / \ge so \left never becomes ≤ft!)
    for mod in [r"\left", r"\right", r"\bigl", r"\bigr", r"\Bigl", r"\Bigr", r"\!"]:
        s = s.replace(mod, "")

    # Unary text/font macros with balanced braces
    for tcmd in ["text", "mathrm", "operatorname"]:
        s = _replace_unary_cmd(s, tcmd, lambda x: f"<span class='mrom'>{html.escape(x)}</span>")
    for bcmd in ["mathbf", "boldsymbol"]:
        s = _replace_unary_cmd(s, bcmd, lambda x: f"<b>{x}</b>")
    s = _replace_unary_cmd(s, "mathbb", lambda x: f"<b>{x}</b>")
    s = _replace_unary_cmd(s, "mathcal", lambda x: f"<i>{x}</i>")

    # Greek letters & multi-letter operators FIRST so \hat{\mu} sees single char 'μ'
    greek_ops = [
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
        (r"\\ldots", "…"),
        (r"\\cdots", "⋯"),
        (r"\\dots", "…"),
        (r"\\leftrightarrow", "↔"),
        (r"\\rightarrow", "→"),
        (r"\\implies", "⇒"),
        (r"\\approx", "≈"),
        (r"\\propto", "∝"),
        (r"\\times", "×"),
        (r"\\square", "□"),
        (r"\\infty", "∞"),
        (r"\\forall", "∀"),
        (r"\\geq", "≥"),
        (r"\\leq", "≤"),
        (r"\\neq", "≠"),
        (r"\\sim", "∼"),
        (r"\\top", "⊤"),
        (r"\\sum", "∑"),
        (r"\\sup", "<span class='mrom'>sup</span>"),
        (r"\\min", "<span class='mrom'>min</span>"),
        (r"\\max", "<span class='mrom'>max</span>"),
        (r"\\ln", "<span class='mrom'>ln</span>"),
        (r"\\log", "<span class='mrom'>log</span>"),
        (r"\\exp", "<span class='mrom'>exp</span>"),
        (r"\\gg", "≫"),
        (r"\\ll", "≪"),
        (r"\\ge(?=[^A-Za-z]|$)", "≥"),
        (r"\\le(?=[^A-Za-z]|$)", "≤"),
        (r"\\in(?=[^A-Za-z]|$)", "∈"),
        (r"\\to(?=[^A-Za-z]|$)", "→"),
        (r"\\pm(?=[^A-Za-z]|$)", "±"),
        (r"\\cdot", "·"),
        (r"\\\|", "‖"),
        (r"\\,", "&thinsp;"),
        (r"\\;", "&ensp;"),
        (r"\\quad", "&emsp;"),
        (r"\\qquad", "&emsp;&emsp;"),
    ]
    for pat, rep in greek_ops:
        s = re.sub(pat, rep, s)

    # Accents after Greek conversion so 'μ', 'v', '<b>Y</b>' render without extra parentheses
    def fmt_accent(x: str, comb: str) -> str:
        plain = re.sub(r"<[^>]+>", "", x).strip()
        if len(plain) == 1:
            if x.startswith("<b>") and x.endswith("</b>"):
                return f"<b>{plain}{comb}</b>"
            return f"{x}{comb}"
        return f"({x}){comb}"

    s = _replace_unary_cmd(s, "hat", lambda x: fmt_accent(x, "\u0302"))
    s = _replace_unary_cmd(s, "tilde", lambda x: fmt_accent(x, "\u0303"))
    s = _replace_unary_cmd(s, "bar", lambda x: f"<span class='mbar'>{x}</span>")
    s = _replace_unary_cmd(s, "underline", lambda x: f"<u>{x}</u>")
    s = _replace_unary_cmd(s, "sqrt", lambda x: f"√<span class='mrad'>({x})</span>")

    # Stacked fractions (handles nested braces cleanly!)
    s = _replace_frac(s)

    # Subscripts and superscripts (handles nested braces cleanly!)
    s = _replace_sub_sup(s)

    # Clean remaining grouping braces and restore literal braces/dollars
    s = s.replace("{", "").replace("}", "")
    s = s.replace("§LBRACE§", "{").replace("§RBRACE§", "}").replace("§DOLLAR§", "$")

    if tag_str:
        return f"<div class='eq-row'><span class='eq-expr'>{s}</span><span class='eq-tag'>({html.escape(tag_str)})</span></div>"
    return s


TABLE_CAPTIONS = [
    "Table I. Context–Intervention–Mechanism–Outcome (CIMO) design propositions instantiated in PPERM-DRO.",
    "Table II. Complete-territory regional food-security ecosystem benchmarks derived from 2025 USDA SRAM and 2005–2025 STARS.",
    "Table III. Pooled out-of-sample performance across 192 paired ecosystem-weeks under strict differential privacy (ε = 0.5, δ = 10⁻⁵).",
    "Table IV. State-wide algorithmic scalability comparing interior-point conic optimization (Clarabel) against PPERM-ADMM.",
]


def preprocess_markdown(md_text: str, include_author: bool) -> str:
    placeholders: dict[str, str] = {}
    counter = 0

    def save_ph(html_snippet: str) -> str:
        nonlocal counter
        key = f"@@MATHPH{counter}@@"
        counter += 1
        placeholders[key] = html_snippet
        return key

    # Display equations $$ ... $$
    def repl_display(m: re.Match) -> str:
        inner = m.group(1)
        rendered = latex_math_to_html(inner)
        if not rendered.startswith("<div class='eq-row'>"):
            rendered = f"<div class='eq-row'><span class='eq-expr'>{rendered}</span></div>"
        return "\n\n" + save_ph(rendered) + "\n\n"

    text = re.sub(r"\$\$(.*?)\$\$", repl_display, md_text, flags=re.S)

    # Protect escaped \$ before inline math
    text = text.replace(r"\$", "&#36;")

    # Inline math $ ... $
    def repl_inline(m: re.Match) -> str:
        return save_ph(f"<span class='math-inline'>{latex_math_to_html(m.group(1))}</span>")

    text = re.sub(r"\$([^$\n]+)\$", repl_inline, text)

    # Remove standalone **Table I.** lines in PDF preprocess since attach_table_caption styles them cleanly
    text = re.sub(r"^\*\*Table (?:I|II|III|IV)\.\*\*.*$", "", text, flags=re.M)

    # Convert ![caption](figures/...) into crisp <figure> blocks
    def repl_img(m: re.Match) -> str:
        cap = m.group(1).strip()
        rel_path = m.group(2).strip()
        abs_path = (ROOT_DIR / rel_path).resolve()
        fig_html = (
            f"<figure class='paper-fig'>"
            f"<img src='{abs_path.as_uri()}' alt='{html.escape(cap)}'/>"
            f"<figcaption>{html.escape(cap)}</figcaption>"
            f"</figure>"
        )
        return "\n\n" + save_ph(fig_html) + "\n\n"

    text = re.sub(r"^!\[(.*?)\]\((.*?)\)\s*$", repl_img, text, flags=re.M)

    # Extract Title and Structured Abstract
    title_m = re.search(r"^#\s+(.+)$", text, flags=re.M)
    title_str = title_m.group(1).strip() if title_m else "Manuscript"
    text = re.sub(r"^#\s+.+$", "", text, count=1, flags=re.M)

    abs_m = re.search(r"## Structured Abstract\s+(.*?)\n---\n", text, flags=re.S)
    if abs_m:
        abs_md = abs_m.group(1).strip()
        abs_inner = markdown.markdown(abs_md, extensions=["tables", "sane_lists"])
        abs_html = f"<div class='abstract-box'><div class='abstract-header'>Structured Abstract</div>{abs_inner}</div>"
        text = text[:abs_m.start()] + "\n\n" + save_ph(abs_html) + "\n\n" + text[abs_m.end():]

    if "## References" in text:
        before_ref, after_ref = text.split("## References", 1)
        ref_html = "<section class='references-sec'><h2>References</h2>" + markdown.markdown(after_ref, extensions=["sane_lists"]) + "</section>"
        body_html = markdown.markdown(before_ref, extensions=["tables", "sane_lists"]) + ref_html
    else:
        body_html = markdown.markdown(text, extensions=["tables", "sane_lists"])

    # Expand nested placeholders completely in reverse creation order
    for _ in range(3):
        for k, v in reversed(list(placeholders.items())):
            body_html = body_html.replace(f"<p>{k}</p>", v).replace(k, v)

    # Attach numbered Table captions above each <table>
    tbl_idx = 0

    def attach_table_caption(m: re.Match) -> str:
        nonlocal tbl_idx
        cap = TABLE_CAPTIONS[tbl_idx] if tbl_idx < len(TABLE_CAPTIONS) else f"Table {tbl_idx + 1}."
        tbl_idx += 1
        return f"<div class='table-wrap'><div class='table-cap'>{cap}</div>{m.group(0)}</div>"

    body_html = re.sub(r"<table>.*?</table>", attach_table_caption, body_html, flags=re.S)

    if include_author:
        author_block = """
        <div class="author-block">
            <div class="author-name">Quang-Vinh Dang</div>
            <div class="author-affil">Corresponding Author: <a href="mailto:dqvinh87@gmail.com">dqvinh87@gmail.com</a> &nbsp;|&nbsp; Code &amp; Data Repository: <a href="https://github.com/vinhqdang/food_security_distribution">github.com/vinhqdang/food_security_distribution</a></div>
        </div>
        """
    else:
        author_block = """
        <div class="author-block">
            <div class="author-affil"><i>Double-Anonymous Peer Review Manuscript — Author Identifying Details Omitted</i></div>
        </div>
        """

    header_html = f"""
    <div class="journal-banner">
        <span class="journal-name">International Journal of Physical Distribution &amp; Logistics Management</span>
        <span class="article-type">Research Paper</span>
    </div>
    <h1 class="paper-title">{title_str}</h1>
    {author_block}
    """

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<style>
@page {{
    size: A4;
    margin: 20mm 18mm 21mm 18mm;
    @top-left {{
        content: "IJPDLM Research Paper";
        font-family: "Liberation Sans", "DejaVu Sans", sans-serif;
        font-size: 8pt;
        color: #627D98;
    }}
    @top-right {{
        content: "Privacy-Preserving Food Security Distribution (PPERM-DRO)";
        font-family: "Liberation Sans", "DejaVu Sans", sans-serif;
        font-size: 8pt;
        color: #627D98;
    }}
    @bottom-center {{
        content: "Page " counter(page) " of " counter(pages);
        font-family: "Liberation Sans", "DejaVu Sans", sans-serif;
        font-size: 8.5pt;
        color: #486581;
    }}
}}
@page :first {{
    @top-left {{ content: none; }}
    @top-right {{ content: none; }}
}}
body {{
    font-family: "Liberation Serif", "DejaVu Serif", "Times New Roman", Georgia, serif;
    font-size: 10.3pt;
    line-height: 1.46;
    color: #102A43;
    text-align: justify;
    hyphens: auto;
}}
.journal-banner {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: 24px;
    border-bottom: 2px solid #004C8C;
    padding-bottom: 5px;
    margin-bottom: 12px;
    font-family: "Liberation Sans", "DejaVu Sans", sans-serif;
    font-size: 8.4pt;
    font-weight: bold;
    color: #004C8C;
    text-transform: uppercase;
    letter-spacing: 0.35px;
}}
.article-type {{
    white-space: nowrap;
    text-align: right;
    color: #0072B2;
}}
h1.paper-title {{
    font-family: "Liberation Sans", "DejaVu Sans", sans-serif;
    font-size: 16.2pt;
    line-height: 1.25;
    color: #102A43;
    text-align: left;
    margin: 6px 0 8px 0;
    font-weight: 700;
}}
.author-block {{
    margin-bottom: 14px;
    padding-bottom: 8px;
    border-bottom: 1px solid #BCCCDC;
    font-family: "Liberation Sans", "DejaVu Sans", sans-serif;
    text-align: left;
}}
.author-name {{
    font-size: 11pt;
    font-weight: bold;
    color: #102A43;
}}
.author-affil {{
    font-size: 8.8pt;
    color: #486581;
    margin-top: 2px;
}}
.author-affil a {{
    color: #0072B2;
    text-decoration: none;
}}
.abstract-box {{
    background-color: #F4F7FA;
    border-left: 4px solid #0072B2;
    border-top: 1px solid #D9E2EC;
    border-right: 1px solid #D9E2EC;
    border-bottom: 1px solid #D9E2EC;
    padding: 10px 14px;
    margin: 10px 0 16px 0;
    font-size: 9.4pt;
    line-height: 1.38;
    border-radius: 2px;
}}
.abstract-header {{
    font-family: "Liberation Sans", "DejaVu Sans", sans-serif;
    font-size: 10pt;
    font-weight: bold;
    color: #004C8C;
    text-transform: uppercase;
    margin-bottom: 6px;
    letter-spacing: 0.3px;
}}
.abstract-box p {{
    margin: 4px 0;
}}
h2 {{
    font-family: "Liberation Sans", "DejaVu Sans", sans-serif;
    font-size: 12.2pt;
    color: #004C8C;
    margin-top: 18px;
    margin-bottom: 6px;
    border-bottom: 1px solid #D9E2EC;
    padding-bottom: 3px;
    page-break-after: avoid;
    break-after: avoid;
    text-align: left;
}}
h3 {{
    font-family: "Liberation Sans", "DejaVu Sans", sans-serif;
    font-size: 10.6pt;
    color: #243B53;
    margin-top: 13px;
    margin-bottom: 4px;
    page-break-after: avoid;
    break-after: avoid;
    text-align: left;
}}
p {{
    margin: 0 0 7px 0;
}}
ul, ol {{
    margin: 4px 0 8px 0;
    padding-left: 20px;
}}
li {{
    margin-bottom: 4px;
}}
code {{
    font-family: "DejaVu Sans Mono", "Liberation Mono", monospace;
    font-size: 8.6pt;
    background-color: #F0F4F8;
    padding: 1px 3px;
    border-radius: 2px;
    color: #102A43;
}}
.math-inline {{
    font-family: "Liberation Serif", "DejaVu Serif", serif;
    font-style: italic;
}}
.mrom {{
    font-style: normal;
}}
.mbar {{
    text-decoration: overline;
}}
.mrad {{
    border-top: 0.7px solid #102A43;
    padding-top: 0.5px;
}}
.mfrac {{
    display: inline-block;
    vertical-align: middle;
    text-align: center;
    font-size: 88%;
    margin: 0 2px;
}}
.mfrac > .mnum {{
    display: block;
    border-bottom: 0.8px solid #102A43;
    padding: 0 3px 1px 3px;
    line-height: 1.08;
}}
.mfrac > .mden {{
    display: block;
    padding: 1px 3px 0 3px;
    line-height: 1.08;
}}
.eq-row {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin: 10px 0 10px 0;
    padding: 7px 12px;
    background-color: #FAFCFE;
    border: 1px solid #E6EEF6;
    border-radius: 3px;
    page-break-inside: avoid;
    break-inside: avoid;
}}
.eq-expr {{
    flex: 1;
    text-align: center;
    font-family: "Liberation Serif", "DejaVu Serif", serif;
    font-style: italic;
    font-size: 10.2pt;
}}
.eq-tag {{
    font-family: "Liberation Serif", "DejaVu Serif", serif;
    font-style: normal;
    font-size: 9.8pt;
    color: #334E68;
    margin-left: 12px;
}}
.table-wrap {{
    margin: 11px 0 13px 0;
    page-break-inside: avoid;
    break-inside: avoid;
}}
.table-cap {{
    font-family: "Liberation Sans", "DejaVu Sans", sans-serif;
    font-size: 8.6pt;
    font-weight: bold;
    color: #102A43;
    margin-bottom: 4px;
    text-align: left;
}}
table {{
    width: 100%;
    border-collapse: collapse;
    margin: 0;
    font-family: "Liberation Sans", "DejaVu Sans", sans-serif;
    font-size: 7.9pt;
    line-height: 1.25;
    border-top: 1.8px solid #102A43;
    border-bottom: 1.8px solid #102A43;
    text-align: left;
}}
thead th {{
    background-color: #EAF0F6;
    color: #102A43;
    font-weight: bold;
    padding: 5px 5px;
    border-bottom: 1.1px solid #486581;
}}
tbody td {{
    padding: 4.5px 5px;
    border-bottom: 0.5px solid #D9E2EC;
    vertical-align: top;
}}
tbody tr:nth-child(even) td {{
    background-color: #FAFCFE;
}}
figure.paper-fig {{
    margin: 12px 0 14px 0;
    text-align: center;
    page-break-inside: avoid;
    break-inside: avoid;
}}
figure.paper-fig img {{
    max-width: 100%;
    height: auto;
    border: 0.5px solid #D9E2EC;
    padding: 3px;
    background: #FFFFFF;
}}
figure.paper-fig figcaption {{
    font-family: "Liberation Sans", "DejaVu Sans", sans-serif;
    font-size: 8.5pt;
    font-weight: bold;
    color: #243B53;
    margin-top: 5px;
    text-align: left;
    line-height: 1.3;
}}
.references-sec p {{
    padding-left: 22px;
    text-indent: -22px;
    font-size: 9.1pt;
    line-height: 1.34;
    margin-bottom: 5px;
    text-align: left;
}}
hr {{
    border: none;
    border-top: 1px solid #D9E2EC;
    margin: 12px 0;
}}
</style>
</head>
<body>
{header_html}
{body_html}
</body>
</html>
"""


def sanitize_to_universal_pdf14(pdf_path: Path) -> None:
    """
    Convert WeasyPrint PDF-1.7 output into a universally compatible, linearized PDF-1.4
    with classic ASCII xref tables (no XRef streams, no non-ASCII header emoji) via Ghostscript + qpdf.
    """
    import subprocess
    gs_tmp = pdf_path.with_suffix(".gs.pdf")
    lin_tmp = pdf_path.with_suffix(".lin.pdf")
    subprocess.run(
        [
            "gs", "-sDEVICE=pdfwrite",
            "-dCompatibilityLevel=1.4",
            "-dNOPAUSE", "-dQUIET", "-dBATCH",
            "-dEmbedAllFonts=true",
            "-dSubsetFonts=true",
            "-dAutoRotatePages=/None",
            "-dDownsampleColorImages=true",
            "-dColorImageDownsampleType=/Bicubic",
            "-dColorImageResolution=220",
            f"-sOutputFile={gs_tmp}",
            str(pdf_path),
        ],
        check=True,
    )
    subprocess.run(
        [
            "qpdf",
            "--linearize",
            "--object-streams=disable",
            "--force-version=1.4",
            str(gs_tmp),
            str(lin_tmp),
        ],
        check=True,
    )
    gs_tmp.unlink(missing_ok=True)
    lin_tmp.replace(pdf_path)


def build_self_contained_reader_html(md_text: str) -> str:
    """Build a standalone single-file interactive HTML preprint reader with base64-embedded figures."""
    import base64
    raw_html = preprocess_markdown(md_text, include_author=True)

    def embed_uri(m: re.Match) -> str:
        uri = m.group(1)
        if uri.startswith("file://"):
            fpath = Path(uri.replace("file://", ""))
            if fpath.exists():
                b64 = base64.b64encode(fpath.read_bytes()).decode("ascii")
                return f"src='data:image/png;base64,{b64}'"
        return m.group(0)

    embedded = re.sub(r"src='(file://[^']+)'", embed_uri, raw_html)
    # Add clean centered screen reader container + 1-click PDF download bar
    screen_css = """
    @media screen {
        html { background: #E4E7EB; }
        body {
            max-width: 860px;
            margin: 24px auto;
            padding: 40px 52px;
            background: #FFFFFF;
            box-shadow: 0 4px 20px rgba(16, 42, 67, 0.12);
            border-radius: 6px;
        }
        .reader-toolbar {
            display: flex;
            justify-content: space-between;
            align-items: center;
            background: #102A43;
            color: #FFFFFF;
            padding: 10px 16px;
            border-radius: 5px;
            margin-bottom: 22px;
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
            font-size: 13px;
        }
        .reader-toolbar a, .reader-toolbar button {
            background: #0072B2;
            color: #FFFFFF;
            border: none;
            padding: 6px 12px;
            border-radius: 4px;
            text-decoration: none;
            font-weight: 600;
            font-size: 12.5px;
            cursor: pointer;
            margin-left: 8px;
        }
        .reader-toolbar a:hover, .reader-toolbar button:hover {
            background: #005A8D;
        }
    }
    @media print {
        .reader-toolbar { display: none !important; }
    }
    """
    toolbar_html = """
    <div class="reader-toolbar">
        <span><b>IJPDLM Working Preprint</b> — 16 pages · 8,941 / 10,000 words · 5 Figures · 4 Tables</span>
        <div>
            <a href="https://raw.githubusercontent.com/vinhqdang/food_security_distribution/main/manuscript/IJPDLM_Manuscript_Preprint.pdf" target="_blank" rel="noopener">⬇ Download PDF (1.4)</a>
            <button onclick="window.print()">🖨 Print / Save PDF</button>
        </div>
    </div>
    """
    embedded = embedded.replace("</style>", screen_css + "\n</style>", 1)
    embedded = embedded.replace("<body>", "<body>\n" + toolbar_html, 1)
    return embedded


def main() -> None:
    md_text = MANUSCRIPT_MD.read_text(encoding="utf-8")

    preprint_html = preprocess_markdown(md_text, include_author=True)
    HTML(string=preprint_html, base_url=str(ROOT_DIR)).write_pdf(str(PREPRINT_PDF))
    sanitize_to_universal_pdf14(PREPRINT_PDF)
    print(f"[OK] Wrote Linearized PDF-1.4 Preprint: {PREPRINT_PDF} ({PREPRINT_PDF.stat().st_size / 1e3:.1f} KB)")

    blinded_html = preprocess_markdown(md_text, include_author=False)
    HTML(string=blinded_html, base_url=str(ROOT_DIR)).write_pdf(str(BLINDED_PDF))
    sanitize_to_universal_pdf14(BLINDED_PDF)
    print(f"[OK] Wrote Linearized PDF-1.4 Blinded:  {BLINDED_PDF} ({BLINDED_PDF.stat().st_size / 1e3:.1f} KB)")

    reader_html = build_self_contained_reader_html(md_text)
    reader_out = ROOT_DIR / "manuscript/IJPDLM_Manuscript_Reader.html"
    reader_out.write_text(reader_html, encoding="utf-8")
    print(f"[OK] Wrote Self-Contained HTML Reader:  {reader_out} ({reader_out.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
