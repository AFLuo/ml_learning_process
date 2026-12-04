#!/usr/bin/env bash
# Build this day's figures (PDF only).
#   mlp_tikz.tex -> mlp_tikz.pdf   (pdflatex)
#   mlp_mpl.py   -> mlp_mpl.pdf    (matplotlib + usetex)
set -euo pipefail
cd "$(dirname "$0")"

echo "[1/2] tikz"
pdflatex -interaction=nonstopmode -halt-on-error mlp_tikz.tex >/dev/null
rm -f mlp_tikz.aux mlp_tikz.log

echo "[2/2] matplotlib"
MPLCONFIGDIR="$PWD/../../.tools/mplcache" ../../.venv/bin/python mlp_mpl.py

echo "built: mlp_tikz.pdf  mlp_mpl.pdf"
