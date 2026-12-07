#!/usr/bin/env bash
# Build the Day 5 architecture figure (PDF only).
set -euo pipefail
cd "$(dirname "$0")"
MPLCONFIGDIR="$PWD/../../../.tools/mplcache" ../../../.venv/Scripts/python.exe models_mpl.py
