"""How convolution becomes a matmul.

Top row:  stride 1 on a 5x5 image -> 9 patches -> cols (9, 9).
Bottom:   stride 2 on a 6x6 image -> 4 patches -> cols (4, 9), and the last
          row/column are never visited, which is why the output size uses floor.

    bash build.sh                    # PDF only
    IM2COL_PNG=1 bash build.sh       # also /tmp/im2col.png for quick viewing
"""

import os
import pathlib
import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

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


def im2col(x, k, s=1):
    oh = (x.shape[0] - k) // s + 1
    ow = (x.shape[1] - k) // s + 1
    cols = np.zeros((oh * ow, k * k))
    for i in range(oh):
        for j in range(ow):
            cols[i * ow + j] = x[i * s:i * s + k, j * s:j * s + k].reshape(-1)
    return cols, oh, ow


# ------------------------------------------------------------------ inputs
x1 = np.arange(1, 26, dtype=float).reshape(5, 5)
cols1, oh1, ow1 = im2col(x1, 3, 1)

x2 = np.arange(1, 37, dtype=float).reshape(6, 6)
cols2, oh2, ow2 = im2col(x2, 3, 2)

fig = plt.figure(figsize=(12.4, 8.9))
gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.05], hspace=0.42, wspace=0.28)

# ------------------------------------------------------------ panel A: s=1
ax = fig.add_subplot(gs[0, 0])
ax.imshow(x1, cmap="Blues", vmin=0, vmax=x1.max() + 2)
for i in range(5):
    for j in range(5):
        ax.text(j, i, int(x1[i, j]), ha="center", va="center", fontsize=8)

colors = ["#d62728", "#2ca02c", "#1f77b4"]
for (pi, pj), col in zip([(0, 0), (1, 1), (2, 2)], colors):
    ax.add_patch(Rectangle((pj - 0.5, pi - 0.5), 3, 3, fill=False, lw=2.0, ec=col))

ax.set_xticks(range(5))
ax.set_yticks(range(5))
ax.tick_params(labelsize=7)
ax.set_title(
    r"$s=1$ on $(1,1,5,5)$, $k=3$" + "\n" + r"$\rightarrow$ $9$ patches"
    + "\n" + r"(red, green, blue) $=$ patches $(0,0),(1,1),(2,2)$",
    fontsize=8,
)

# ------------------------------------------------------ panel B: cols for s=1
ax = fig.add_subplot(gs[0, 1])
ax.imshow(cols1, cmap="Greens", aspect="auto")
for r in range(cols1.shape[0]):
    for c in range(cols1.shape[1]):
        ax.text(c, r, int(cols1[r, c]), ha="center", va="center", fontsize=6)

ax.set_yticks(range(cols1.shape[0]))
ax.set_yticklabels([rf"$({r // ow1},{r % ow1})$" for r in range(cols1.shape[0])], fontsize=6.5)
ax.set_xticks(range(9))
ax.tick_params(axis="x", labelsize=7)
ax.set_xlabel(r"$c$ then $k_h$ then $k_w$", fontsize=8)
ax.set_title(rf"cols: ${cols1.shape[0]} \times {cols1.shape[1]}$" + "\n" + "one row per patch", fontsize=8)
for r, col in zip([0, 4, 8], colors):
    ax.add_patch(Rectangle((-0.5, r - 0.5), 9, 1, fill=False, lw=1.8, ec=col))

# ------------------------------------------------- panel C: the matmul picture
ax = fig.add_subplot(gs[0, 2])
ax.set_xlim(0, 10)
ax.set_ylim(0, 3.2)
ax.axis("off")


def box(x0, y0, w, h, text, color):
    ax.add_patch(Rectangle((x0, y0), w, h, fc=color, ec="black", lw=0.8, alpha=0.55))
    ax.text(x0 + w / 2, y0 + h / 2, text, ha="center", va="center", fontsize=7.5)


box(0.2, 0.9, 3.0, 1.7, "cols" + "\n" + r"$M\times K$", "#c7e9c0")
box(4.4, 0.9, 1.5, 1.7, r"$w_{\mathrm{flat}}$" + "\n" + r"$K\times O$", "#fdae6b")
box(7.3, 0.9, 2.0, 1.7, r"$y_{\mathrm{flat}}$" + "\n" + r"$M\times O$", "#9ecae1")
ax.text(3.75, 1.75, r"$@$", ha="center", va="center", fontsize=16)
ax.text(6.75, 1.75, r"$=$", ha="center", va="center", fontsize=16)
ax.text(5.0, 2.75, r"$M = N\,O_H\,O_W$,  $K = C\,k_h k_w$", ha="center", fontsize=8)
ax.text(5.0, 0.55, r"$y$: $\mathrm{reshape}(N,O_H,O_W,O)$ then transpose", ha="center", fontsize=7.5)
ax.set_title("the whole convolution is one matmul", fontsize=8)

# -------------------------------------------------- panel D: s=2, dropped strip
ax = fig.add_subplot(gs[1, 0])
ax.imshow(x2, cmap="Oranges", vmin=0, vmax=x2.max() + 2)
for i in range(6):
    for j in range(6):
        ax.text(j, i, int(x2[i, j]), ha="center", va="center", fontsize=8)

for (pi, pj), col in zip([(0, 0), (0, 2), (2, 0), (2, 2)], ["#d62728", "#2ca02c", "#1f77b4", "#9467bd"]):
    ax.add_patch(Rectangle((pj - 0.5, pi - 0.5), 3, 3, fill=False, lw=2.0, ec=col))

# the strip the stride never reaches
ax.add_patch(Rectangle((4.5, -0.5), 1, 6, facecolor="0.55", alpha=0.35, ec="0.35", hatch="///", lw=0.8))
ax.add_patch(Rectangle((-0.5, 4.5), 6, 1, facecolor="0.55", alpha=0.35, ec="0.35", hatch="///", lw=0.8))

ax.set_xticks(range(6))
ax.set_yticks(range(6))
ax.tick_params(labelsize=7)
ax.set_title(
    r"$s=2$ on $(1,1,6,6)$, $k=3$" + "\n" + r"$\rightarrow$ $4$ patches; row $5$ and column $5$ never visited",
    fontsize=8,
)

# ------------------------------------------------- panel E: cols for s=2 + the count
ax = fig.add_subplot(gs[1, 1])
ax.imshow(cols2, cmap="Purples", aspect="auto")
for r in range(cols2.shape[0]):
    for c in range(cols2.shape[1]):
        ax.text(c, r, int(cols2[r, c]), ha="center", va="center", fontsize=6.5)

ax.set_yticks(range(cols2.shape[0]))
ax.set_yticklabels([rf"$({r // ow2},{r % ow2})$" for r in range(cols2.shape[0])], fontsize=7)
ax.set_xticks(range(9))
ax.tick_params(axis="x", labelsize=7)
ax.set_xlabel(r"$c$ then $k_h$ then $k_w$", fontsize=8)
ax.set_title(rf"cols: ${cols2.shape[0]} \times {cols2.shape[1]}$", fontsize=8)

# ---------------------------------------------------------- panel F: why floor
ax = fig.add_subplot(gs[1, 2])
ax.axis("off")
ax.set_xlim(0, 10)
ax.set_ylim(0, 3.2)
text = (
    r"start positions: $0,\, s,\, 2s,\dots$ while $t+k\leq H+2p$"
    "\n\n"
    r"$s=2$, $k=3$, $H=6$:  starts $0,\,2$"
    "\n"
    r"$4+3=7>6$, so $4$ is rejected"
    "\n\n"
    r"$O_H=\left\lfloor\dfrac{6+0-3}{2}\right\rfloor+1=2$"
    "\n\n"
    r"the leftover strip is dropped, not padded:"
    "\n"
    r"that is why the formula uses floor, not ceil"
)
ax.text(0.0, 3.0, text, ha="left", va="top", fontsize=8.5, linespacing=1.5)
ax.set_title("floor, not ceil", fontsize=8)

fig.savefig(HERE / "im2col_mpl.pdf", bbox_inches="tight", pad_inches=0.04)
if os.environ.get("IM2COL_PNG"):
    fig.savefig("/tmp/im2col.png", dpi=160, bbox_inches="tight", pad_inches=0.04)
    print("wrote im2col_mpl.pdf and /tmp/im2col.png")
else:
    print("wrote im2col_mpl.pdf")
