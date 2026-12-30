# Manuscript for International Transactions in Operational Research

`food_itor.tex` and `food_itor.bib` are the source, `food_itor.pdf` the compiled version. `python make_tables.py` rebuilds `tables/` and
`figures/tradeoff.pdf`, and `python make_maps.py` the other figures, from `../results` (both need numpy and matplotlib). The
daily states behind the maps are written by `../src/run_trace.py`.

To compile, put `itor.cls` and `itor.bst` from the journal's LaTeX template in this folder (they are not kept here), then run
`pdflatex food_itor`, `bibtex food_itor` and `pdflatex food_itor` twice.
