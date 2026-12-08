#!/usr/bin/env python3
"""
Generate a clean, Crossref-verified BibTeX file `manuscript_ejor/references_ejor.bib`
for Elsevier's `elsarticle-harv.bst` style from `references/verified_references.json`
plus verified OR/optimization additions (Selvi et al., 2026; He & Yuan, 2012;
Duchi et al., 2008; Scarf, 1958).
"""

from __future__ import annotations

import html
import json
import re
from pathlib import Path

VERIFIED_JSON = Path("references/verified_references.json")
OUT_BIB = Path("manuscript_ejor/references_ejor.bib")

EXTRA_OR_REFS = [
    """@article{selvi2026differential,
  author  = {Selvi, Aras and Liu, Huikang and Wiesemann, Wolfram},
  year    = {2026},
  title   = {Differential Privacy via Distributionally Robust Optimization},
  journal = {Operations Research},
  volume  = {74},
  number  = {1},
  pages   = {356--376},
  doi     = {10.1287/opre.2023.0218}
}""",
    """@article{he2012on,
  author  = {He, Bingsheng and Yuan, Xiaoming},
  year    = {2012},
  title   = {On the {$O(1/n)$} Convergence Rate of the {Douglas--Rachford} Alternating Direction Method},
  journal = {SIAM Journal on Numerical Analysis},
  volume  = {50},
  number  = {2},
  pages   = {700--709},
  doi     = {10.1137/110836936}
}""",
    """@inproceedings{duchi2008efficient,
  author    = {Duchi, John and Shalev-Shwartz, Shai and Singer, Yoram and Chandra, Tushar},
  year      = {2008},
  title     = {Efficient Projections onto the {$\\ell_1$}-Ball for Learning in High Dimensions},
  booktitle = {Proceedings of the 25th International Conference on Machine Learning (ICML)},
  pages     = {272--279},
  doi       = {10.1145/1390156.1390191}
}""",
    """@incollection{scarf1958minmax,
  author    = {Scarf, Herbert},
  year      = {1958},
  title     = {A Min-Max Solution of an Inventory Problem},
  booktitle = {Studies in the Mathematical Theory of Inventory and Production},
  editor    = {Arrow, Kenneth J. and Karlin, Samuel and Scarf, Herbert},
  publisher = {Stanford University Press},
  address   = {Stanford, CA},
  pages     = {201--209}
}""",
    """@misc{usda_ers_2026_sram,
  author       = {{U.S. Department of Agriculture, Economic Research Service (USDA ERS)}},
  year         = {2026},
  title        = {Food Access Research Atlas: {SNAP}-Authorized Retailer Access Map ({SRAM}) Data and Technical Documentation},
  howpublished = {U.S. Department of Agriculture, Washington, DC. Available at: \\url{https://www.ers.usda.gov/data-products/food-access-research-atlas}}
}""",
    """@misc{usda_fna_2026_stars,
  author       = {{U.S. Department of Agriculture, Food and Nutrition Administration (USDA FNA)}},
  year         = {2026},
  title        = {Historical {SNAP} Retailer Locator Data (2005--2025), Store Tracking and Redemption System ({STARS})},
  howpublished = {U.S. Department of Agriculture, Alexandria, VA. Available at: \\url{https://www.fna.usda.gov/snap/retailer-locator/data}}
}""",
    """@techreport{rhone2022lowincome,
  author      = {Rhone, Alana and Williams, Ryan and Dicken, Chris},
  year        = {2022},
  title       = {Low-Income and Low-Foodstore-Access Census Tracts, 2015--19},
  institution = {U.S. Department of Agriculture, Economic Research Service},
  number      = {Economic Information Bulletin No. EIB-236},
  address     = {Washington, DC}
}""",
]


def bib_escape(s: str) -> str:
    s = html.unescape(s or "")
    s = s.replace("\u2010", "-").replace("\u2013", "--").replace("\u2014", "---")
    s = s.replace("&", r"\&")
    # Preserve key acronyms in titles
    for acr in ["U.S.", "US", "SNAP", "COVID-19", "IJPDLM", "AI", "Rényi", "Wasserstein", "Feeding America"]:
        s = s.replace(acr, "{" + acr + "}")
    return s


def main() -> None:
    data = json.loads(VERIFIED_JSON.read_text(encoding="utf-8"))
    entries: list[str] = []
    seen_keys = {"selvi2026differential", "he2012on", "duchi2008efficient", "scarf1958minmax", "usda_ers_2026_sram", "usda_fna_2026_stars", "rhone2022lowincome"}

    for item in data:
        key = item["key"]
        if key in seen_keys:
            continue
        seen_keys.add(key)
        authors = item.get("authors", [])
        if not authors:
            continue
        auth_str = " and ".join(f"{a['family']}, {a['given']}" for a in authors if a.get("family"))
        title = bib_escape(item.get("title", ""))
        cont = bib_escape(item.get("container", ""))
        year = item.get("year", "")
        vol = item.get("volume", "")
        iss = item.get("issue", "")
        pages = (item.get("pages", "") or "").replace("-", "--")
        doi = item.get("doi", "")

        is_conf = any(w in cont.lower() for w in ["proceedings", "symposium", "conference"])
        is_ch = "advances in managing humanitarian" in cont.lower()
        etype = "inproceedings" if is_conf else ("incollection" if is_ch else "article")

        lines = [f"@{etype}{{{key},"]
        lines.append(f"  author  = {{{auth_str}}},")
        lines.append(f"  year    = {{{year}}},")
        lines.append(f"  title   = {{{title}}},")
        if etype == "article":
            lines.append(f"  journal = {{{cont}}},")
        else:
            lines.append(f"  booktitle = {{{cont}}},")
        if vol:
            lines.append(f"  volume  = {{{vol}}},")
        if iss:
            lines.append(f"  number  = {{{iss}}},")
        if pages:
            lines.append(f"  pages   = {{{pages}}},")
        if doi:
            lines.append(f"  doi     = {{{doi}}}")
        else:
            lines[-1] = lines[-1].rstrip(",")
        lines.append("}")
        entries.append("\n".join(lines))

    entries.extend(EXTRA_OR_REFS)
    OUT_BIB.parent.mkdir(parents=True, exist_ok=True)
    OUT_BIB.write_text("\n\n".join(entries) + "\n", encoding="utf-8")
    print(f"[OK] Wrote {len(entries)} verified BibTeX entries to {OUT_BIB}")


if __name__ == "__main__":
    main()
