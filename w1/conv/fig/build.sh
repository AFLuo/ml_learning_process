#!/usr/bin/env bash
# Build this figure (PDF only).
set -euo pipefail
cd "$(dirname "$0")"
MPLCONFIGDIR="$PWD/../../../.tools/mplcache" ../../../.venv/Scripts/python.exe im2col_mpl.py
