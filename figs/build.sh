#!/usr/bin/env bash
# Build every figure in this directory.
#   TikZ:       pdflatex -> pdf -> PyMuPDF (svg, png)   [see figs/README.md]
#   matplotlib: mlp_mpl.py -> svg + png
set -euo pipefail
cd "$(dirname "$0")"

echo "[1/2] tikz"
pdflatex -interaction=nonstopmode -halt-on-error mlp_tikz.tex >/dev/null
rm -f mlp_tikz.aux mlp_tikz.log
../.venv/bin/python pdf2svg.py mlp_tikz.pdf

echo "[2/2] matplotlib"
MPLCONFIGDIR="$PWD/../.tools/mplcache" ../.venv/bin/python mlp_mpl.py

echo "built: mlp_tikz.{pdf,svg,png}  mlp_mpl.{svg,png}"
