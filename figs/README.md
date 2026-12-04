# Figures

Both renderings of the same Day 3 model — the $2 \to 16 \to 1$ MLP — kept side by
side. **Output is PDF only.**

```bash
bash figs/build.sh
# -> figs/mlp_tikz.pdf    figs/mlp_mpl.pdf
```

| | `mlp_tikz.tex` | `mlp_mpl.py` |
|---|---|---|
| source | ~60 lines of TikZ, manual coordinates | ~90 lines of Python, loops over `N_HIDDEN` |
| output | `mlp_tikz.pdf` 60 KB, 183×225 pt | `mlp_mpl.pdf` 262 KB, 237×311 pt |
| text in PDF | real text, selectable | real text, selectable (`usetex`) |
| typography | LaTeX, Computer Modern | LaTeX via `usetex`, same font |
| placement | exact, to the millimetre | data coordinates, visual tuning |
| parameterising | `\foreach` | change `N_HIDDEN`, re-run |
| dependencies | TeX Live only | matplotlib + TeX + `dvipng` + `gs` |

## PDF only — what that implies

PDF cannot be inlined by Markdown previews (VS Code, GitHub, DSH show nothing for
`![](figs/x.pdf)`), so reference it as a link, or include it from LaTeX:

```markdown
see [the MLP figure](figs/mlp_mpl.pdf)
```

```latex
\includegraphics[width=0.6\textwidth]{figs/mlp_mpl.pdf}
```

The upside is that PDF keeps text as text, which the SVG route did not: both
`usetex` and the TikZ toolchain here flattened labels into outlines.

## Build notes for this machine

- `lualatex` fails (font cache outside the sandbox); `pdflatex` works.
- matplotlib needs `MPLCONFIGDIR` pointing at a writable directory; `build.sh`
  sets it.
- No `libgs` is installed, so DVI→SVG via `dvisvgm` drops every line and circle.
  That is another reason the PDF path is the right one here.

## Choosing

- **TikZ** — tighter line weights, exact placement, one language for text and figure.
  Cost: coordinates are hand-edited.
- **matplotlib** — layout is code, so changing the architecture and re-running is one
  variable; better for families of figures (LeNet, VGG, Transformer widths).

Both are maintained; new figures may use either.
