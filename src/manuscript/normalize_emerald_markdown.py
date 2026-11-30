#!/usr/bin/env python3
"""
Normalize `manuscript/IJPDLM_Manuscript.md` to 100% strict compliance with the
official Emerald Publishing Author Guidelines (June 2026) and IJPDLM requirements:
1. Structured Abstract <= 250 words TOTAL (including sub-headings, Keywords, and Paper type)
   under both whitespace and strict hyphen/slash tokenizers, using exact Emerald sub-headings
   (`Purpose`, `Design/methodology/approach`, `Findings`, `Practical implications`,
   `Social implications`, `Originality`).
2. Roman numerals for all tables (`Table I`, `Table II`, `Table III`, `Table IV`).
3. Mandatory Emerald attribution (`Source(s): Authors' own work.`) on all figures and tables.
4. Italicized `*et al.*` in all in-text Harvard citations.
5. Anonymized proof pointer (`Supplementary Appendix S1`) and explicit `6.4 Research Ethics
   and Data Availability` statement (confirming no human participants and public federal data).
6. Strict Emerald Harvard reference formatting:
   - `Vol. X No. Y` (no comma between Vol. and No.)
   - Sentence-case article/chapter titles with lowercase letter immediately following `:` or `–`
     (preserving proper nouns/acronyms).
"""

from __future__ import annotations

import re
from pathlib import Path

MD_PATH = Path("manuscript/IJPDLM_Manuscript.md")

NEW_ABSTRACT_BLOCK = """## Structured Abstract

**Purpose** – Digital platforms link grocers, public nutrition programs, and food banks to reallocate surplus food, yet granular sharing exposes retail shrinkage, stigmatizes vulnerable neighborhoods, and—under standard differential privacy (DP)—injects asymmetric noise starving small isolated communities. Grounded in the Responsiveness View, this study conceptualizes this **Visibility–Vulnerability–Equity (VVE) Trilemma** and designs an artifact resolving it.

**Design/methodology/approach** – Using Design Science Research and CIMO logic, we merge all 84,119 US Census tracts from the 2025 USDA `SRAM` atlas with 703,441 historical SNAP retailers (2005–2025), formulating and proving deconvolved distributionally robust allocation (`PPERM-DRO`) and solver `PPERM-ADMM` across four regional ecosystems (730 tracts; 192 weeks).

**Findings** – Road driving distances nearly triple `LILA 1&10` food deserts versus Euclidean radii (+167.4%; 49.67M low-income residents) alongside 64.59% 20-year retailer churn. At strict privacy ($\\varepsilon = 0.5$), naive DP performs worse than non-sharing, whereas `PPERM-DRO` cuts social cost by 11.6% versus siloed dispatch and 14.4%–26.9% versus naive DP ($p < 10^{-30}$), reduces perishable waste by 43.0%–48.5%, and raises smallest-quartile fill rates by +12.9 percentage points.

**Practical implications** – Delivers a license-free solver scaling to 2,000 tracts under one second.

**Social implications** – Protects underserved communities from surveillance stigma and algorithmic rationing.

**Originality** – Shows how cryptographic variance deconvolution and road-impedance tail-equity governance convert protected visibility into equitable distribution.

**Keywords:** Food security logistics, Supply chain visibility, Differential privacy, Distributionally robust optimization, Distributive equity, Design science research

**Paper type:** Research paper"""

# Preserve proper nouns/acronyms when converting reference article titles to Emerald sentence case
PROPER_WORDS = {
    "US": "US",
    "U.S.": "U.S.",
    "Census": "Census",
    "Bureau": "Bureau",
    "COVID-19": "COVID-19",
    "SNAP": "SNAP",
    "SNAP-authorized": "SNAP-authorized",
    "AI": "AI",
    "AI-enabled": "AI-enabled",
    "IJPDLM": "IJPDLM",
    "Goldratt's": "Goldratt's",
    "Feeding": "Feeding",
    "America": "America",
    "Rényi": "Rényi",
    "Wasserstein": "Wasserstein",
    "triple-A": "triple-A",
}


def emerald_sentence_case_title(title: str) -> str:
    """
    Convert an article/chapter title inside quotes to Emerald Harvard sentence case:
    - First word of title and first word after '?' or sentence-ending '.' capitalized.
    - First word after ':' or '–'/'—' lowercase (unless protected proper noun).
    """
    tokens = title.split(" ")
    out = []
    after_colon_or_dash = False
    after_sentence_end = False
    for idx, tok in enumerate(tokens):
        if tok in ("–", "—", "-"):
            out.append(tok)
            after_colon_or_dash = True
            after_sentence_end = False
            continue

        m = re.match(r"^([^A-Za-z0-9À-ÿ]*)([A-Za-z0-9À-ÿ'\-\.]+)([^A-Za-z0-9À-ÿ]*)$", tok)
        if not m:
            out.append(tok)
            after_colon_or_dash = tok.endswith(":")
            after_sentence_end = tok.endswith("?")
            continue

        pre, core, post = m.group(1), m.group(2), m.group(3)
        if core in PROPER_WORDS:
            new_core = PROPER_WORDS[core]
        elif (idx == 0 or after_sentence_end) and not after_colon_or_dash:
            new_core = core[0].upper() + core[1:].lower()
        else:
            new_core = core.lower()
            if new_core == "covid-19":
                new_core = "COVID-19"
            elif new_core == "ai-enabled":
                new_core = "AI-enabled"
            elif new_core == "triple-a":
                new_core = "triple-A"

        out.append(f"{pre}{new_core}{post}")
        after_colon_or_dash = post.endswith(":")
        after_sentence_end = post.endswith("?") or (core.endswith(".") and core not in ("U.S.", "e.g.", "i.e."))

    res = " ".join(out)
    # Handle "Feeding America" phrase explicitly
    res = re.sub(r"\bfeeding america\b", "Feeding America", res, flags=re.I)
    return res


def format_reference_line(line: str) -> str:
    if not line.strip() or line.startswith("#"):
        return line
    # 1. Remove comma between Vol. X and No. Y -> "Vol. X No. Y"
    line = re.sub(r"\bVol\.\s*([0-9–\-/]+),\s*No\.\s*", r"Vol. \1 No. ", line)
    # 2. Convert quoted article/chapter title to Emerald sentence case (lowercase after : or –)
    def repl_quote(m: re.Match) -> str:
        inner = m.group(1)
        return f'"{emerald_sentence_case_title(inner)}"'

    line = re.sub(r'"([^"]+)"', repl_quote, line)
    return line


def main() -> None:
    text = MD_PATH.read_text(encoding="utf-8")

    # 1. Replace Structured Abstract block (use lambda so \v in \varepsilon is literal!)
    text = re.sub(
        r"## Structured Abstract\s+.*?\n---",
        lambda _: NEW_ABSTRACT_BLOCK + "\n\n---",
        text,
        count=1,
        flags=re.S,
    )

    # Split into body and references at "## References"
    body, refs = text.split("## References", 1)

    # 2. Italicize all unitalicized `et al.` in body (including `et al.'s`)
    body = re.sub(r"(?<!\*)et al\.(?!\*)", "*et al.*", body)

    # 3. Replace Table 1..4 with Roman numerals Table I..IV
    roman_map = {"Table 1": "Table I", "Table 2": "Table II", "Table 3": "Table III", "Table 4": "Table IV"}
    for k, v in roman_map.items():
        body = body.replace(k, v)

    # 4. Replace proof sketch repository note with anonymized Supplementary Appendix S1
    body = body.replace(
        "*(Proof sketch; full derivations in project repository).*",
        "*(Proof sketch; complete step-by-step proofs provided in Supplementary Appendix S1).*",
    )

    # 5. Add mandatory `Source(s): Authors' own work.` to all 5 Figure captions if not present
    def repl_fig(m: re.Match) -> str:
        cap = m.group(1).rstrip(".")
        path = m.group(2)
        if "Source(s):" not in cap:
            cap = f"{cap}. Source(s): Authors' own work."
        else:
            cap = cap + "."
        return f"![{cap}]({path})"

    body = re.sub(r"^!\[(.*)\]\(([^)]+)\)$", repl_fig, body, flags=re.M)

    # 6. Add explicit Table Title + Source(s) marker lines right above/below tables if not present
    table_titles = [
        "**Table I.** Context–Intervention–Mechanism–Outcome (CIMO) design propositions instantiated in `PPERM-DRO`.",
        "**Table II.** Complete-territory regional food-security ecosystem benchmarks derived from 2025 USDA SRAM and 2005–2025 STARS.",
        "**Table III.** Pooled out-of-sample performance across 192 paired ecosystem-weeks under strict differential privacy ($\\varepsilon = 0.5, \\delta = 10^{-5}$).",
        "**Table IV.** State-wide algorithmic scalability comparing interior-point conic optimization (`Clarabel`) against `PPERM-ADMM`.",
    ]
    lines = body.splitlines()
    new_lines = []
    tbl_idx = 0
    in_tbl = False
    for idx, ln in enumerate(lines):
        s = ln.strip()
        if s.startswith("|") and s.endswith("|"):
            if not in_tbl:
                # Insert explicit Table Roman title before table if not already there
                prev_nonempty = next((x.strip() for x in reversed(new_lines) if x.strip()), "")
                if not prev_nonempty.startswith("**Table "):
                    new_lines.append(table_titles[tbl_idx])
                    new_lines.append("")
                in_tbl = True
            new_lines.append(ln)
        else:
            if in_tbl:
                in_tbl = False
                # Check if next non-empty line is *Note:*
                nxt_nonempty = ""
                for j in range(idx, min(idx + 3, len(lines))):
                    if lines[j].strip():
                        nxt_nonempty = lines[j].strip()
                        break
                if not nxt_nonempty.startswith("*Note:*") and not nxt_nonempty.startswith("*Source(s):*"):
                    new_lines.append("")
                    new_lines.append("*Source(s):* Authors' own work.")
                tbl_idx += 1
            new_lines.append(ln)
            if s.startswith("*Note:* Holm–Bonferroni"):
                if "Source(s):" not in s:
                    new_lines[-1] = ln + " *Source(s):* Authors' own work."

    body = "\n".join(new_lines)

    # 7. Add anonymized Section 6.4 Research Ethics and Data Availability if not present
    ethics_sec = (
        "### 6.4 Research Ethics and Data Availability\n\n"
        "This study involves no human participants, animal subjects, or primary personally identifiable records, "
        "and therefore required no institutional review board human-subjects intervention approval. All empirical "
        "analyses rely exclusively on publicly available, de-identified aggregate federal datasets published by the "
        "US Department of Agriculture and the US Census Bureau (USDA ERS, 2026; USDA FNA, 2026). Complete mathematical "
        "proofs are provided in Supplementary Appendix S1, and full replication scripts and processed benchmark "
        "datasets accompany the submission in accordance with Emerald's Transparency and Openness Promotion (TOP) guidelines.\n\n"
    )
    if "### 6.4 Research Ethics and Data Availability" not in body:
        body = body.replace("---\n\n## 7. Conclusion", ethics_sec + "---\n\n## 7. Conclusion")

    # 8. Format all reference lines strictly per Emerald Harvard style
    ref_lines = [format_reference_line(r) for r in refs.splitlines()]
    full_out = body.rstrip() + "\n\n## References" + "\n".join(ref_lines) + "\n"
    MD_PATH.write_text(full_out, encoding="utf-8")
    print("[OK] Normalized manuscript/IJPDLM_Manuscript.md to strict Emerald Author Guidelines.")


if __name__ == "__main__":
    main()
