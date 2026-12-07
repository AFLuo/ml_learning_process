"""Day 5 architecture map: LeNet-5 and SmallVGG on 32x32 CIFAR-10 input.

The layer order, kernel sizes, channel counts and parameter counts come from
`w1/cnn/models.py` with `bn=False, dropout=0.0`; the script rebuilds both models
and asserts that its own per-layer numbers add up to the real totals.

    bash build.sh          # PDF only

Text is typeset by LaTeX when `latex` is on PATH and by mathtext otherwise, so the
figure builds before TeX Live is installed and switches over automatically later.
"""

import pathlib
import shutil
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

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
    print("note: latex not found -> mathtext fallback (install TeX Live for LaTeX fonts)")

# --------------------------------------------------------------------- palette
STYLE = {
    "input": ("#e8f5e9", "#2e7d32"),
    "conv":  ("#e3f2fd", "#1565c0"),
    "pool":  ("#eceff1", "#546e7a"),
    "flat":  ("#f3e5f5", "#6a1b9a"),
    "dense": ("#fff3e0", "#ef6c00"),
}

POOL = r"max-pool $2\times2$"

# (kind, operation, output shape, params)
LENET = [
    ("input", "input",                       r"$3\times32\times32$",  None),
    ("conv",  r"conv $5\times5$, 6 filters",  r"$6\times28\times28$",  456),
    ("pool",  POOL,                           r"$6\times14\times14$",  None),
    ("conv",  r"conv $5\times5$, 16 filters", r"$16\times10\times10$", 2416),
    ("pool",  POOL,                           r"$16\times5\times5$",   None),
    ("flat",  "flatten",                      r"$400$",                None),
    ("dense", "fc, 120",                      r"$120$",                48120),
    ("dense", "fc, 84",                       r"$84$",                 10164),
    ("dense", "fc, 10 (logits)",              r"$10$",                 850),
]

VGG = [
    ("input", "input",                        r"$3\times32\times32$",  None),
    ("conv",  r"conv $3\times3$, 32 filters",  r"$32\times32\times32$", 896),
    ("conv",  r"conv $3\times3$, 32 filters",  r"$32\times32\times32$", 9248),
    ("pool",  POOL,                            r"$32\times16\times16$", None),
    ("conv",  r"conv $3\times3$, 64 filters",  r"$64\times16\times16$", 18496),
    ("conv",  r"conv $3\times3$, 64 filters",  r"$64\times16\times16$", 36928),
    ("pool",  POOL,                            r"$64\times8\times8$",   None),
    ("conv",  r"conv $3\times3$, 128 filters", r"$128\times8\times8$",  73856),
    ("conv",  r"conv $3\times3$, 128 filters", r"$128\times8\times8$",  147584),
    ("pool",  POOL,                            r"$128\times4\times4$",  None),
    ("flat",  "global avg-pool",               r"$128$",                None),
    ("dense", "fc, 10 (logits)",               r"$10$",                 1290),
]

# ------------------------------------------------- verify against the real models
sys.path.insert(0, str(HERE.parent))
from models import build  # noqa: E402

TOTALS = {}
for name, rows in (("lenet", LENET), ("vgg", VGG)):
    model = build(name, bn=False, dropout=0.0)
    real = sum(p.numel() for p in model.parameters())
    claimed = sum(r[3] or 0 for r in rows)
    assert real == claimed, f"{name}: figure says {claimed}, model has {real}"
    TOTALS[name] = real

# ---------------------------------------------------------------------- layout
BOX_W = 2.25
BOX_H = 0.50
SHAPE_X = 2.42
PARAM_X = 4.31
PITCH = 0.66
ROW_TOP = 7.00
COL_X = {"lenet": 0.0, "vgg": 5.45}

fig = plt.figure(figsize=(9.6, 8.9))
ax = fig.add_axes([0, 0, 1, 1])
ax.axis("off")
ax.set_xlim(-0.95, 9.90)
ax.set_ylim(-1.55, 8.60)


def draw_model(rows, x0, title, n_params, note):
    for i, (kind, op, shape, params) in enumerate(rows):
        y = ROW_TOP - i * PITCH
        face, edge = STYLE[kind]
        ax.add_patch(FancyBboxPatch(
            (x0, y - BOX_H / 2), BOX_W, BOX_H,
            boxstyle="round,pad=0.0,rounding_size=0.09",
            facecolor=face, edgecolor=edge, linewidth=0.9, zorder=2))
        ax.text(x0 + BOX_W / 2, y, op, ha="center", va="center", fontsize=8, zorder=3)
        ax.text(x0 + SHAPE_X, y, shape, ha="left", va="center", fontsize=8, zorder=3)
        if params is not None:
            ax.text(x0 + PARAM_X, y, f"{params:,}", ha="right", va="center",
                    fontsize=7, color="#6b6b6b", zorder=3)
        if i < len(rows) - 1:
            ax.annotate("", xy=(x0 + BOX_W / 2, y - PITCH + BOX_H / 2 + 0.01),
                        xytext=(x0 + BOX_W / 2, y - BOX_H / 2 - 0.01),
                        arrowprops=dict(arrowstyle="-|>", color="#9e9e9e",
                                        linewidth=0.8, shrinkA=0, shrinkB=0),
                        zorder=1)

    ax.text(x0, ROW_TOP + 1.05, title, ha="left", va="center",
            fontsize=11, fontweight="bold")
    ax.text(x0, ROW_TOP + 0.72, f"{n_params:,} parameters", ha="left", va="center",
            fontsize=8.5, color="#424242")
    ax.text(x0 + SHAPE_X - 0.04, ROW_TOP + 0.42, "output shape", ha="left",
            va="center", fontsize=7, color="#757575")
    ax.text(x0 + PARAM_X, ROW_TOP + 0.42, "params", ha="right",
            va="center", fontsize=7, color="#757575")

    bottom = ROW_TOP - (len(rows) - 1) * PITCH
    ax.text(x0, bottom - 0.52, note, ha="left", va="center",
            fontsize=7.5, color="#616161", style="italic")


draw_model(LENET, COL_X["lenet"], "LeNet-5", TOTALS["lenet"],
           "two conv+pool stages, then three dense layers")
draw_model(VGG, COL_X["vgg"], "SmallVGG", TOTALS["vgg"],
           "three stages of two $3\\times3$ convs, then global average pooling")

ax.text(-0.95, 8.35, "Day 5 — the two CIFAR-10 models", ha="left", va="center",
        fontsize=12, fontweight="bold")
ax.text(-0.95, -1.30,
        "Input is $32\\times32$ RGB. Batch norm and dropout are optional switches on",
        ha="left", va="center", fontsize=7.5, color="#616161")
ax.text(-0.95, -1.47,
        "both models; the counts above are for the plain versions ($bn=\\mathrm{False}$).",
        ha="left", va="center", fontsize=7.5, color="#616161")

fig.savefig(HERE / "models_mpl.pdf", bbox_inches="tight", pad_inches=0.06)
print(f"wrote models_mpl.pdf  (LeNet {TOTALS['lenet']:,}, SmallVGG {TOTALS['vgg']:,})")
