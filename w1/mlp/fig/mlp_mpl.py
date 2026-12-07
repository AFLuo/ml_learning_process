"""The Day 3 MLP picture: 2 inputs -> 16 relu units -> 1 logit, fully connected.

Replaces the TikZ version (mlp_tikz.tex) so the figure can be built from the same
Python environment as the other days.

    bash build.sh                    # PDF only
    python mlp_mpl.py                # same, if you are already in this directory

Text goes through LaTeX when `latex` is on PATH, and falls back to matplotlib's
built-in mathtext otherwise (e.g. before TeX Live is installed). The geometry is
in centimetres, mirroring the TikZ coordinates: dx = 2.4, gap = 0.40.
"""

import pathlib
import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patches import Circle

HERE = pathlib.Path(__file__).resolve().parent

HAS_LATEX = shutil.which("latex") is not None
plt.rcParams.update({
    "text.usetex": HAS_LATEX,
    "text.latex.preamble": r"\usepackage{amsmath,amssymb}",
    "font.family": "serif",
    "font.size": 9,
})
if not HAS_LATEX:
    plt.rcParams["mathtext.fontset"] = "cm"
    print("note: latex not found -> mathtext fallback (install TeX Live for identical fonts)")

# ------------------------------------------------------------------ geometry
DX, GAP = 2.4, 0.40
R = 0.165                       # neuron radius: TikZ minimum size 3.3 mm
N_HIDDEN = 16

hidden = [(DX, j * GAP) for j in range(N_HIDDEN)]
inputs = [(0.0, 2.80), (0.0, 3.20)]
output = (2 * DX, 3.00)

fig = plt.figure(figsize=(5.9 / 2.54, 7.7 / 2.54))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_aspect("equal")
ax.axis("off")
ax.set_xlim(-0.55, 5.35)
ax.set_ylim(-0.85, 6.90)

# --------------------------------------------------------------- connections
segments = [[a, b] for a in inputs for b in hidden] + [[h, output] for h in hidden]
ax.add_collection(LineCollection(segments, colors="#a6a6a6", linewidths=0.22, zorder=1))

# ---------------------------------------------------------------- neurons
for (x, y) in hidden:
    ax.add_patch(Circle((x, y), R, facecolor="#eaf1fb", edgecolor="#4d4d4d",
                        linewidth=0.5, zorder=2))
for (x, y) in inputs:
    ax.add_patch(Circle((x, y), R, facecolor="#eaf1fb", edgecolor="#4d4d4d",
                        linewidth=0.5, zorder=2))
ax.add_patch(Circle(output, R, facecolor="#fde6cf", edgecolor="#4d4d4d",
                    linewidth=0.5, zorder=2))

# ------------------------------------------------------------------- labels
ax.text(0.0, 3.20 + R + 0.20, r"$x\in\mathbb{R}^{2}$",
        ha="center", va="bottom", fontsize=9, zorder=3)
ax.text(DX, 6.45, "16 units, " + r"$\mathrm{relu}$",
        ha="center", va="center", fontsize=9, zorder=3)
ax.text(output[0], output[1] + R + 0.20, r"$z\in\mathbb{R}$",
        ha="center", va="bottom", fontsize=9, zorder=3)

ax.text(0.0, 2.80 - R - 0.10, "input", ha="center", va="top",
        fontsize=8, color="#4d4d4d", zorder=3)
ax.text(DX, -0.45, "hidden", ha="center", va="center",
        fontsize=8, color="#4d4d4d", zorder=3)
ax.text(output[0], output[1] - R - 0.10, "logit", ha="center", va="top",
        fontsize=8, color="#4d4d4d", zorder=3)

# weight tags sit on white patches so the fan behind them is masked
ax.text(DX / 2, 3.0, r"$W_1,\,b_1$", ha="center", va="center", fontsize=8,
        zorder=4, bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
ax.text(1.5 * DX, 3.0, r"$W_2,\,b_2$", ha="center", va="center", fontsize=8,
        zorder=4, bbox=dict(facecolor="white", edgecolor="none", pad=1.5))

fig.savefig(HERE / "mlp_mpl.pdf", bbox_inches="tight", pad_inches=0.04)
print("wrote mlp_mpl.pdf")
