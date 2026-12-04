"""MLP figure, matplotlib + usetex.

    .venv/bin/python figs/mlp_mpl.py

Writes mlp_mpl.svg and mlp_mpl.png next to this file.
"""

import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

HERE = pathlib.Path(__file__).resolve().parent

# LaTeX text so the figure and the docs share typography.
plt.rcParams.update({
    "text.usetex": True,
    "text.latex.preamble": r"\usepackage{amsmath,amssymb}",
    "font.family": "serif",
    "font.size": 10,
})

N_HIDDEN = 16
GAP = 0.40
R = 0.085
X_IN, X_HID, X_OUT = 0.0, 2.4, 4.8

fig, ax = plt.subplots(figsize=(3.4, 4.3))

hidden = [(X_HID, (j - (N_HIDDEN - 1) / 2) * GAP) for j in range(N_HIDDEN)]
inputs = [(X_IN, -0.20), (X_IN, 0.20)]
outputs = [(X_OUT, 0.0)]

for (x0, y0) in inputs:
    for (x1, y1) in hidden:
        ax.plot([x0, x1], [y0, y1], color="0.45", lw=0.4, alpha=0.45, zorder=1)
for (x0, y0) in hidden:
    for (x1, y1) in outputs:
        ax.plot([x0, x1], [y0, y1], color="0.45", lw=0.4, alpha=0.45, zorder=1)

for (x, y) in hidden + inputs:
    ax.add_patch(Circle((x, y), R, facecolor="#dbe6f5", edgecolor="0.35", lw=0.6, zorder=2))
for (x, y) in outputs:
    ax.add_patch(Circle((x, y), R, facecolor="#fbd9a5", edgecolor="0.35", lw=0.6, zorder=2))

ax.text(X_IN, 0.52, r"$x\in\mathbb{R}^{2}$", ha="center", va="bottom", fontsize=9)
ax.text(X_HID, 3.34, r"$16$ units, $\mathrm{relu}$", ha="center", va="bottom", fontsize=9)
ax.text(X_OUT, 0.34, r"$z\in\mathbb{R}$", ha="center", va="bottom", fontsize=9)

ax.text(X_IN, -0.62, "input", ha="center", va="top", fontsize=7.5, color="0.35")
ax.text(X_HID, -3.42, "hidden", ha="center", va="top", fontsize=7.5, color="0.35")
ax.text(X_OUT, -0.62, "logit", ha="center", va="top", fontsize=7.5, color="0.35")

# weight tags on a white patch so the fan behind them is masked
for x, s in ((X_HID / 2, r"$W_1,\, b_1$"), (1.5 * X_HID, r"$W_2,\, b_2$")):
    ax.text(x, 0.0, s, ha="center", va="center", fontsize=7.5, color="0.35",
            bbox=dict(facecolor="white", edgecolor="none", pad=1.5), zorder=3)

ax.set_xlim(-0.45, 5.25)
ax.set_ylim(-3.75, 3.75)
ax.set_aspect("equal")
ax.axis("off")

fig.tight_layout(pad=0.05)
for ext in ("svg", "png"):
    fig.savefig(HERE / f"mlp_mpl.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.02)
print("wrote mlp_mpl.svg and mlp_mpl.png")
