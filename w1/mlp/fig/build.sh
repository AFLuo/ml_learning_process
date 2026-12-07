#!/usr/bin/env bash
# Build the Day 3 figure (PDF only).
set -euo pipefail
cd "$(dirname "$0")"
pdflatex -interaction=nonstopmode -halt-on-error mlp_tikz.tex >/dev/null
rm -f mlp_tikz.aux mlp_tikz.log
echo "built: fig/mlp_tikz.pdf"
