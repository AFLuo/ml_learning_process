#!/usr/bin/env bash
# Build the Day 3 figure (PDF only).
set -euo pipefail
cd "$(dirname "$0")"
MPLCONFIGDIR="$PWD/../../../.tools/mplcache" ../../../.venv/Scripts/python.exe mlp_mpl.py
