# Manuscript for International Transactions in Operational Research

`paper.tex` and `paper.bib` are the source, `paper.pdf` the compiled version. `python make_tables.py` rebuilds `tables/` and
`figures/` from `../results` (needs numpy and matplotlib).

To compile, put `itor.cls` and `itor.bst` from the journal's LaTeX template in this folder (they are not kept here), then run
`pdflatex paper`, `bibtex paper` and `pdflatex paper` twice.
