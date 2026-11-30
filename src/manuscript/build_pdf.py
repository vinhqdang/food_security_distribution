#!/usr/bin/env python3
"""
Compile publication-grade Emerald IJPDLM PDF manuscripts (`IJPDLM_Manuscript_Preprint.pdf`
and `IJPDLM_Manuscript_Blinded.pdf`) from `manuscript/IJPDLM_Manuscript.md` using genuine
XeLaTeX (`amsmath`, `amssymb`, `mathtools`, `bm`, `TeX Gyre Termes`, `booktabs`, `tabularx`,
`graphicx`, `fancyhdr`, `hyperref`) so 100% of inline and display mathematical formulas
render with native Knuth-grade TeX math, followed by `qpdf` linearization to universal `PDF-1.4`.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
MANUSCRIPT_MD = ROOT_DIR / "manuscript/IJPDLM_Manuscript.md"
PREPRINT_PDF = ROOT_DIR / "manuscript/IJPDLM_Manuscript_Preprint.pdf"
BLINDED_PDF = ROOT_DIR / "manuscript/IJPDLM_Manuscript_Blinded.pdf"

TABLE_CAPTIONS = [
    r"\textbf{Table I.} Context--Intervention--Mechanism--Outcome (CIMO) design propositions instantiated in \texttt{PPERM-DRO}.",
    r"\textbf{Table II.} Complete-territory regional food-security ecosystem benchmarks derived from 2025 USDA SRAM and 2005--2025 STARS.",
    r"\textbf{Table III.} Pooled out-of-sample performance across 192 paired ecosystem-weeks under strict differential privacy ($\varepsilon = 0.5, \delta = 10^{-5}$).",
    r"\textbf{Table IV.} State-wide algorithmic scalability comparing interior-point conic optimization (\texttt{Clarabel}) against \texttt{PPERM-ADMM}.",
]


def _escape_plain_latex(s: str) -> str:
    """Escape plain non-math text for XeLaTeX while preserving Unicode characters and curly quotes."""
    # Convert paired ASCII straight quotes to proper opening/closing curly quotes
    s = re.sub(r'"([^"]*)"', r"“\1”", s)
    s = s.replace("\\", r"\textbackslash{}")
    s = s.replace("&", r"\&")
    s = s.replace("%", r"\%")
    s = s.replace("$", r"\$")
    s = s.replace("#", r"\#")
    s = s.replace("_", r"\_")
    s = s.replace("{", r"\{")
    s = s.replace("}", r"\}")
    s = s.replace("~", r"\textasciitilde{}")
    s = s.replace("^", r"\textasciicircum{}")
    # Convert URLs in plain text (e.g., References) to breakable \url{...}
    s = re.sub(
        r"(https?://[A-Za-z0-9\-\._~:/\?#\[\]@!\$&'()*+,;=%\\]+)",
        lambda m: r"\url{" + m.group(1).replace(r"\_", "_").replace(r"\&", "&").replace(r"\%", "%").replace(r"\#", "#") + "}",
        s,
    )
    return s


def inline_md_to_latex(line: str) -> str:
    """
    Convert a single line/cell of Markdown (containing `$math$`, `` `code` ``,
    `**bold**`, `*italic*`, and escaped `\\$`) into clean XeLaTeX.
    """
    placeholders: dict[str, str] = {}
    ph_id = 0

    def save_ph(val: str) -> str:
        nonlocal ph_id
        k = f"@@LATEXPH{ph_id}@@"
        ph_id += 1
        placeholders[k] = val
        return k

    # 1. Protect escaped \$ first
    s = line.replace(r"\$", save_ph(r"\$"))

    # 2. Protect inline $...$ math verbatim for XeLaTeX!
    def repl_math(m: re.Match) -> str:
        expr = m.group(1).strip()
        return save_ph(f"${expr}$")

    s = re.sub(r"\$([^$\n]+)\$", repl_math, s)

    # 3. Protect `code` spans (escape special chars and allow break after underscore)
    def repl_code(m: re.Match) -> str:
        c = _escape_plain_latex(m.group(1)).replace(r"\_", r"\_\allowbreak{}")
        return save_ph(rf"\texttt{{{c}}}")

    s = re.sub(r"`([^`]+)`", repl_code, s)

    # 4. Handle balanced **bold** and *italic* (which may contain placeholders!)
    # First escape plain text outside ** and *, by splitting on ** and * tokens
    tokens = re.split(r"(\*\*|\*)", s)
    escaped_parts = []
    bold_open = False
    italic_open = False
    for tok in tokens:
        if tok == "**":
            escaped_parts.append(r"\textbf{" if not bold_open else "}")
            bold_open = not bold_open
        elif tok == "*":
            escaped_parts.append(r"\textit{" if not italic_open else "}")
            italic_open = not italic_open
        else:
            # Escape plain substrings while keeping @@LATEXPH...@@ intact
            sub_parts = re.split(r"(@@LATEXPH\d+@@)", tok)
            for sp in sub_parts:
                if sp.startswith("@@LATEXPH") and sp.endswith("@@"):
                    escaped_parts.append(sp)
                else:
                    escaped_parts.append(_escape_plain_latex(sp))
    if italic_open:
        escaped_parts.append("}")
    if bold_open:
        escaped_parts.append("}")

    res = "".join(escaped_parts)

    # 5. Expand placeholders in reverse order
    for _ in range(3):
        for k, v in reversed(list(placeholders.items())):
            res = res.replace(k, v)
    return res


def render_markdown_table_to_latex(tbl_idx: int, rows: list[list[str]], footnotes: list[str]) -> str:
    cap = TABLE_CAPTIONS[tbl_idx] if tbl_idx < len(TABLE_CAPTIONS) else rf"\textbf{{Table {tbl_idx + 1}.}}"
    n_cols = max(len(r) for r in rows)
    out = [r"\begin{table}[htbp]", r"\centering", rf"\caption*{{{cap}}}", r"\vspace{2pt}"]

    if tbl_idx == 0:
        # Table I: 5 text-rich CIMO columns -> tabularx with wrapping columns
        col_spec = (
            r"@{}>{\raggedright\arraybackslash}p{0.15\textwidth}"
            r">{\raggedright\arraybackslash}X"
            r">{\raggedright\arraybackslash}X"
            r">{\raggedright\arraybackslash}X"
            r">{\raggedright\arraybackslash}X@{}"
        )
        out.append(r"{\footnotesize\renewcommand{\arraystretch}{1.22}")
        out.append(rf"\begin{{tabularx}}{{\textwidth}}{{{col_spec}}}")
        out.append(r"\toprule")
        hdr = " & ".join(rf"\textbf{{{inline_md_to_latex(c)}}}" for c in rows[0])
        out.append(hdr + r" \\ \midrule")
        for r in rows[1:]:
            cells = [inline_md_to_latex(r[c] if c < len(r) else "") for c in range(n_cols)]
            out.append(" & ".join(cells) + r" \\[3pt]")
        out.append(r"\bottomrule")
        out.append(r"\end{tabularx}}")
    else:
        # Numeric benchmark/results tables -> crisp resizebox booktabs tabular
        if tbl_idx == 1:
            col_spec = "@{}llccccccc@{}"
        elif tbl_idx == 2:
            col_spec = "@{}lccccccc@{}"
        else:
            col_spec = "@{}ccccccc@{}"
        out.append(r"\resizebox{\textwidth}{!}{%")
        out.append(r"{\renewcommand{\arraystretch}{1.22}")
        out.append(rf"\begin{{tabular}}{{{col_spec}}}")
        out.append(r"\toprule")
        hdr = " & ".join(rf"\textbf{{{inline_md_to_latex(c)}}}" for c in rows[0])
        out.append(hdr + r" \\ \midrule")
        for r in rows[1:]:
            cells = [inline_md_to_latex(r[c] if c < len(r) else "") for c in range(n_cols)]
            out.append(" & ".join(cells) + r" \\")
        out.append(r"\bottomrule")
        out.append(r"\end{tabular}}}")

    if footnotes:
        fn_latex = " ".join(inline_md_to_latex(fn) for fn in footnotes)
        out.append(rf"\vspace{{3pt}}\begin{{flushleft}}\footnotesize {fn_latex}\end{{flushleft}}")

    out.append(r"\end{table}")
    return "\n".join(out)


def markdown_to_xelatex(md_text: str, include_author: bool) -> str:
    title_m = re.search(r"^#\s+(.+)$", md_text, flags=re.M)
    title_raw = title_m.group(1).strip() if title_m else "Manuscript"
    title_tex = inline_md_to_latex(title_raw)

    # Extract Structured Abstract block
    abs_m = re.search(r"## Structured Abstract\s+(.*?)\n---\n", md_text, flags=re.S)
    abs_raw = abs_m.group(1).strip() if abs_m else ""
    abs_lines_tex = []
    for aln in abs_raw.splitlines():
        if aln.strip():
            abs_lines_tex.append(inline_md_to_latex(aln.strip()))
    abs_body_tex = "\n\n\\vspace{3pt}\n".join(abs_lines_tex)

    # Body after Structured Abstract
    rest = md_text[abs_m.end() :] if abs_m else md_text
    lines = rest.splitlines()

    body_chunks: list[str] = []
    in_refs = False
    in_itemize = False
    in_enumerate = False
    tbl_counter = 0
    i = 0
    n = len(lines)

    def close_lists() -> None:
        nonlocal in_itemize, in_enumerate
        if in_itemize:
            body_chunks.append(r"\end{itemize}")
            in_itemize = False
        if in_enumerate:
            body_chunks.append(r"\end{enumerate}")
            in_enumerate = False

    while i < n:
        stripped = lines[i].strip()
        if not stripped or stripped == "---":
            close_lists()
            i += 1
            continue

        # Skip standalone **Table I.** lines (handled by table caption)
        if re.match(r"^\*\*Table (?:I|II|III|IV)\.\*\*", stripped):
            i += 1
            continue

        # Display equation $$ ... $$
        if stripped.startswith("$$"):
            close_lists()
            eq_lines = []
            if stripped.endswith("$$") and len(stripped) > 4:
                eq_lines.append(stripped[2:-2])
                i += 1
            else:
                i += 1
                while i < n and not lines[i].strip().endswith("$$"):
                    eq_lines.append(lines[i].strip())
                    i += 1
                if i < n:
                    eq_lines.append(lines[i].strip()[:-2])
                    i += 1
            eq_raw = " ".join(eq_lines).strip()
            body_chunks.append(f"\\begin{{equation}}\n{eq_raw}\n\\end{{equation}}")
            continue

        # Figure ![caption](path)
        img_m = re.match(r"^!\[(.*)\]\((.*)\)$", stripped)
        if img_m:
            close_lists()
            cap_raw, img_rel = img_m.group(1).strip(), img_m.group(2).strip()
            abs_img = (ROOT_DIR / img_rel).resolve()
            cap_tex = inline_md_to_latex(cap_raw)
            body_chunks.append(
                "\\begin{figure}[htbp]\n\\centering\n"
                f"\\includegraphics[width=0.96\\textwidth]{{{abs_img}}}\n"
                f"\\caption*{{\\footnotesize\\textbf{{{cap_tex.split('.', 1)[0]}.}}{cap_tex[len(cap_tex.split('.', 1)[0]) + 1:]}}}\n"
                "\\end{figure}"
            )
            i += 1
            continue

        # Table | ... |
        if stripped.startswith("|") and stripped.endswith("|"):
            close_lists()
            tbl_lines = []
            while i < n and lines[i].strip().startswith("|") and lines[i].strip().endswith("|"):
                tbl_lines.append(lines[i].strip())
                i += 1
            footnotes = []
            while i < n:
                pk = lines[i].strip()
                if not pk:
                    i += 1
                    continue
                if pk.startswith("*Note:*") or pk.startswith("*Source(s):*"):
                    footnotes.append(pk)
                    i += 1
                else:
                    break
            parsed_rows = []
            for tl in tbl_lines:
                if re.match(r"^\|[\s:\-\|]+\|$", tl):
                    continue
                parsed_rows.append([c.strip() for c in tl.strip("|").split("|")])
            body_chunks.append(render_markdown_table_to_latex(tbl_counter, parsed_rows, footnotes))
            tbl_counter += 1
            continue

        # Section Headings
        if stripped.startswith("## "):
            close_lists()
            sec_title = stripped[3:].strip()
            in_refs = sec_title.lower().startswith("references")
            body_chunks.append(rf"\section*{{{inline_md_to_latex(sec_title)}}}")
            i += 1
            continue

        if stripped.startswith("### "):
            close_lists()
            sub_title = stripped[4:].strip()
            body_chunks.append(rf"\subsection*{{{inline_md_to_latex(sub_title)}}}")
            i += 1
            continue

        # Unordered bullet item
        if stripped.startswith("- "):
            if in_enumerate:
                body_chunks.append(r"\end{enumerate}")
                in_enumerate = False
            if not in_itemize:
                body_chunks.append(r"\begin{itemize}[leftmargin=1.6em, itemsep=3pt, topsep=4pt]")
                in_itemize = True
            body_chunks.append(rf"\item {inline_md_to_latex(stripped[2:].strip())}")
            i += 1
            continue

        # Numbered list item (`1. **...**`)
        num_m = re.match(r"^(\d+)\.\s+(.+)$", stripped)
        if num_m and not in_refs:
            if in_itemize:
                body_chunks.append(r"\end{itemize}")
                in_itemize = False
            if not in_enumerate:
                body_chunks.append(r"\begin{enumerate}[leftmargin=1.8em, itemsep=4pt, topsep=4pt]")
                in_enumerate = True
            body_chunks.append(rf"\item {inline_md_to_latex(num_m.group(2).strip())}")
            i += 1
            continue

        close_lists()
        if in_refs:
            body_chunks.append(
                r"{\small\noindent\hangindent=1.8em\hangafter=1 " + inline_md_to_latex(stripped) + r"\par\vspace{3pt}}"
            )
        else:
            body_chunks.append(inline_md_to_latex(stripped) + "\n")
        i += 1

    close_lists()

    if include_author:
        author_tex = (
            r"\vspace{4pt}{\large\textbf{Quang-Vinh Dang}}\\[2pt]"
            r"{\small\textcolor{slate}{Corresponding Author: \href{mailto:dqvinh87@gmail.com}{dqvinh87@gmail.com} "
            r"\enspace|\enspace Code \& Data Repository: \href{https://github.com/vinhqdang/food_security_distribution}{github.com/vinhqdang/food\_security\_distribution}}}"
        )
    else:
        author_tex = (
            r"\vspace{4pt}{\normalsize\textit{\textcolor{slate}{Double-Anonymous Peer Review Manuscript "
            r"(Author Identity Blinded per IJPDLM Guidelines)}}}"
        )

    body_joined = "\n\n".join(body_chunks)

    return rf"""\documentclass[11pt,a4paper]{{article}}
\usepackage[top=22mm,bottom=22mm,left=20mm,right=20mm,headheight=14pt]{{geometry}}
\usepackage{{fontspec}}
\setmainfont{{TeX Gyre Termes}}
\setsansfont{{TeX Gyre Heros}}
\setmonofont[Scale=0.88]{{DejaVu Sans Mono}}
\usepackage{{amsmath,amssymb,mathtools,bm}}
\usepackage{{graphicx}}
\usepackage{{booktabs,tabularx,array}}
\usepackage[table]{{xcolor}}
\usepackage{{fancyhdr,lastpage}}
\usepackage{{titlesec}}
\usepackage{{enumitem}}
\usepackage[font=footnotesize,labelfont=bf]{{caption}}
\usepackage[colorlinks=true,linkcolor=emeraldnavy,citecolor=emeraldnavy,urlcolor=emeraldblue]{{hyperref}}

\definecolor{{emeraldnavy}}{{HTML}}{{102A43}}
\definecolor{{emeraldblue}}{{HTML}}{{005A8D}}
\definecolor{{slate}}{{HTML}}{{486581}}
\definecolor{{absbg}}{{HTML}}{{F6F9FC}}
\definecolor{{absborder}}{{HTML}}{{CBD5E1}}

\setlength{{\parindent}}{{0pt}}
\setlength{{\parskip}}{{5pt}}
\linespread{{1.14}}

\titleformat{{\section}}{{\large\bfseries\color{{emeraldnavy}}}}{{}}{{0em}}{{}}[\vspace{{1pt}}\titlerule]
\titlespacing*{{\section}}{{0pt}}{{13pt}}{{5pt}}
\titleformat{{\subsection}}{{\normalsize\itshape\color{{emeraldnavy}}}}{{}}{{0em}}{{}}
\titlespacing*{{\subsection}}{{0pt}}{{9pt}}{{3pt}}

\pagestyle{{fancy}}
\fancyhf{{}}
\fancyhead[L]{{\footnotesize\sffamily\textcolor{{slate}}{{IJPDLM Research Paper}}}}
\fancyhead[R]{{\footnotesize\sffamily\textcolor{{slate}}{{Privacy-Preserving Food Security Distribution (PPERM-DRO)}}}}
\fancyfoot[C]{{\footnotesize\sffamily\textcolor{{slate}}{{Page \thepage\ of \pageref*{{LastPage}}}}}}
\renewcommand{{\headrulewidth}}{{0.3pt}}

\begin{{document}}
\thispagestyle{{plain}}

{{\noindent\footnotesize\sffamily\bfseries\textcolor{{emeraldblue}}{{INTERNATIONAL JOURNAL OF PHYSICAL DISTRIBUTION \& LOGISTICS MANAGEMENT \hfill RESEARCH PAPER}}\par}}
\vspace{{-4pt}}
{{\color{{emeraldnavy}}\rule{{\textwidth}}{{1.4pt}}}}
\vspace{{4pt}}

{{\LARGE\bfseries\color{{emeraldnavy}} {title_tex}\par}}
{author_tex}

\vspace{{8pt}}
\noindent\fcolorbox{{absborder}}{{absbg}}{{%
  \begin{{minipage}}{{\dimexpr\textwidth-2\fboxsep-2\fboxrule\relax}}
    \vspace{{4pt}}
    {{\small\sffamily\bfseries\textcolor{{emeraldnavy}}{{STRUCTURED ABSTRACT}}\par\vspace{{4pt}}}}
    {{\small\linespread{{1.10}}\selectfont
    {abs_body_tex}
    \par}}
    \vspace{{4pt}}
  \end{{minipage}}%
}}
\vspace{{6pt}}

{body_joined}

\end{{document}}
"""


def compile_xelatex_to_pdf14(tex_source: str, out_pdf: Path) -> None:
    with tempfile.TemporaryDirectory() as tmpd:
        tmp_dir = Path(tmpd)
        tex_file = tmp_dir / "paper.tex"
        tex_file.write_text(tex_source, encoding="utf-8")
        for _ in range(2):
            proc = subprocess.run(
                ["xelatex", "-interaction=nonstopmode", "-halt-on-error", "paper.tex"],
                cwd=str(tmp_dir),
                capture_output=True,
                text=True,
            )
            if proc.returncode != 0:
                print("=== XELATEX ERROR LOG TAIL ===")
                print("\n".join(proc.stdout.splitlines()[-45:]))
                raise RuntimeError("XeLaTeX compilation failed")
        raw_pdf = tmp_dir / "paper.pdf"
        # Linearize to universal PDF-1.4 with uncompressed XRef table so all PDF viewers open cleanly
        lin_pdf = tmp_dir / "paper_pdf14.pdf"
        subprocess.run(
            ["qpdf", "--linearize", "--object-streams=disable", "--force-version=1.4", str(raw_pdf), str(lin_pdf)],
            check=True,
        )
        shutil.copyfile(lin_pdf, out_pdf)


def main() -> None:
    md_text = MANUSCRIPT_MD.read_text(encoding="utf-8")

    preprint_tex = markdown_to_xelatex(md_text, include_author=True)
    compile_xelatex_to_pdf14(preprint_tex, PREPRINT_PDF)
    print(f"[OK] Wrote XeLaTeX Linearized PDF-1.4 Preprint: {PREPRINT_PDF} ({PREPRINT_PDF.stat().st_size / 1e3:.1f} KB)")

    blinded_tex = markdown_to_xelatex(md_text, include_author=False)
    compile_xelatex_to_pdf14(blinded_tex, BLINDED_PDF)
    print(f"[OK] Wrote XeLaTeX Linearized PDF-1.4 Blinded:  {BLINDED_PDF} ({BLINDED_PDF.stat().st_size / 1e3:.1f} KB)")


if __name__ == "__main__":
    main()
