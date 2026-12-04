"""How convolution becomes a matmul: 5x5 image, 3x3 kernel, stride 1.

Writes im2col_mpl.pdf next to this file, and a PNG to /tmp for quick viewing.

    MPLCONFIGDIR=../../.tools/mplcache ../../.venv/bin/python im2col_mpl.py
"""

import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, Rectangle

HERE = pathlib.Path(__file__).resolve().parent

plt.rcParams.update({
    "text.usetex": True,
    "text.latex.preamble": r"\usepackage{amsmath,amssymb}",
    "font.family": "serif",
    "font.size": 9,
})

N = 1
C = 1
H = W = 5
K = 3
S = 1
OH = (H - K) // S + 1
OW = (W - K) // S + 1
n_patches = OH * OW
patch_size = K * K


def im2col(x, k, s=1):
    oh = (x.shape[0] - k) // s + 1
    ow = (x.shape[1] - k) // s + 1
    cols = np.zeros((oh * ow, k * k))
    for i in range(oh):
        for j in range(ow):
            patch = x[i * s:i * s + k, j * s:j * s + k]
            cols[i * ow + j] = patch.reshape(-1)
    return cols


x = np.arange(1, H * W + 1, dtype=float).reshape(H, W)
cols = im2col(x, K, S)

fig, axes = plt.subplots(
    1, 3, figsize=(12.4, 4.3), gridspec_kw={"width_ratios": [1.0, 1.15, 1.25]}
)

# ---------------------------------------------------------------- panel A
ax = axes[0]
ax.imshow(x, cmap="Blues", vmin=0, vmax=x.max() + 2)
for i in range(H):
    for j in range(W):
        ax.text(j, i, int(x[i, j]), ha="center", va="center", fontsize=8)

colors = ["#d62728", "#2ca02c", "#1f77b4"]
positions = [(0, 0), (1, 1), (2, 2)]
for (pi, pj), col in zip(positions, colors):
    ax.add_patch(Rectangle((pj - 0.5, pi - 0.5), K, K, fill=False, lw=2.0, ec=col))

ax.set_xticks(range(W))
ax.set_yticks(range(H))
ax.set_title(
    r"input $x$: $(N,C,H,W)=(1,1,5,5)$" + "\n"
    + rf"$k=3$, $s=1$ $\rightarrow$ ${n_patches}$ patches"
    + "\n"
    + r"(red, green, blue) $=$ patches $(0,0),(1,1),(2,2)$",
    fontsize=8,
)
ax.tick_params(labelsize=7)

# ---------------------------------------------------------------- panel B
ax = axes[1]
im = ax.imshow(cols, cmap="Greens", aspect="auto")
for r in range(n_patches):
    for c in range(patch_size):
        ax.text(c, r, int(cols[r, c]), ha="center", va="center", fontsize=6)

rows = [0, 1, 2, 3]
labels = []
for r in range(n_patches):
    i, j = divmod(r, OW)
    labels.append(rf"$({i},{j})$")
ax.set_yticks(range(n_patches))
ax.set_yticklabels(labels, fontsize=7)
ax.set_xticks(range(patch_size))
ax.set_xlabel(r"flattened patch: $c$ then $k_h$ then $k_w$", fontsize=8)
ax.set_title(rf"cols: ${n_patches} \times {patch_size}$" + "\n" + "each row is one patch", fontsize=8)
for r, col in zip([0, 4, 8], colors):
    ax.add_patch(Rectangle((-0.5, r - 0.5), patch_size, 1, fill=False, lw=1.8, ec=col))

# ---------------------------------------------------------------- panel C
ax = axes[2]
ax.set_xlim(0, 10)
ax.set_ylim(0, 3.4)
ax.axis("off")


def box(x0, y0, w, h, text, color):
    ax.add_patch(Rectangle((x0, y0), w, h, fc=color, ec="black", lw=0.8, alpha=0.55))
    ax.text(x0 + w / 2, y0 + h / 2, text, ha="center", va="center", fontsize=7.5)


box(0.3, 1.0, 2.9, 1.6, rf"cols" + "\n" + rf"${n_patches}\times{patch_size}$", "#c7e9c0")
box(4.4, 1.0, 1.5, 1.6, r"$w_{\mathrm{flat}}$" + "\n" + rf"${patch_size}\times O$", "#fdae6b")
box(7.2, 1.0, 2.0, 1.6, r"$y_{\mathrm{flat}}$" + "\n" + rf"${n_patches}\times O$", "#9ecae1")

ax.text(3.6, 1.8, r"$@$", ha="center", va="center", fontsize=16)
ax.text(6.55, 1.8, r"$=$", ha="center", va="center", fontsize=16)
ax.text(
    5.0,
    2.65,
    r"$y = \mathrm{reshape}(N,O_H,O_W,O)$" + "\n" + r"$\mathrm{transpose}(0,3,1,2)$",
    ha="center",
    va="bottom",
    fontsize=8,
)
ax.text(
    5.0,
    0.35,
    "one row of $y$ = one patch's scores for all $O$ filters",
    ha="center",
    va="top",
    fontsize=7.5,
)
ax.set_title("the whole convolution is one matmul", fontsize=8)

fig.tight_layout(pad=0.6)
fig.savefig(HERE / "im2col_mpl.pdf", bbox_inches="tight", pad_inches=0.03)
import os
if os.environ.get("IM2COL_PNG"):          # optional raster for quick viewing
    fig.savefig("/tmp/im2col.png", dpi=170, bbox_inches="tight", pad_inches=0.03)
    print("wrote im2col_mpl.pdf and /tmp/im2col.png")
else:
    print("wrote im2col_mpl.pdf")
