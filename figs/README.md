# Figures

Two renderings of the same Day 3 model — the $2 \to 16 \to 1$ MLP — so the
toolchain choice can be made from real output rather than from documentation.

```bash
bash figs/build.sh
```

| | `mlp_tikz.tex` | `mlp_mpl.py` |
|---|---|---|
| source | ~60 lines of TikZ, manual coordinates | ~90 lines of Python, loops over `N_HIDDEN` |
| output | `mlp_tikz.pdf`, `.svg` 59 KB, `.png` 300 dpi | `mlp_mpl.svg` 46 KB, `.png` 300 dpi |
| text in SVG | outlines | outlines (`usetex`) |
| typography | LaTeX, Computer Modern | LaTeX via `usetex`, same font |
| placement | exact, to the millimetre | data coordinates, visual tuning |
| parameterising | `\foreach`, also fine | trivial: change `N_HIDDEN` and re-run |
| dependencies | TeX Live + PyMuPDF | matplotlib + TeX + `dvipng` + `gs` + PyMuPDF |

## Build notes — what actually works on this machine

- **`lualatex` fails**: its font cache lives outside the sandbox. `pdflatex` works.
- **`dvisvgm` from the DVI is not usable**: it needs `libgs` to process PostScript
  specials, which is not installed; it silently drops every circle and line and
  leaves only text.
- **`dvisvgm --pdf` also fails**: PDF input needs Ghostscript support it can link
  against, which is absent.
- So the TikZ figure goes **`pdflatex` → PDF → PyMuPDF**, see `pdf2svg.py`.
- **PyMuPDF's text mode is lossy here** — inter-word spacing collapses and labels
  clip at the page edge. `text_as_path=True` fixes both, at the cost of labels
  becoming outlines (not selectable).
- matplotlib needs `MPLCONFIGDIR` pointing at a writable directory in this sandbox;
  `build.sh` sets it.

## Choosing

- **TikZ** — better line weights, exact placement, one source of truth with the
  prose, no Python dependency. Cost: editing means editing LaTeX coordinates.
- **matplotlib** — same fonts, but layout is code, so changing `N_HIDDEN` and
  re-running is trivial; easier to prototype and to generate families of figures.
  Cost: an extra dependency chain, and the same outline-only text.

Both embed in Markdown as `![...](figs/mlp_tikz.svg)` and render in VS Code, GitHub,
and DSH.
