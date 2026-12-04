"""pdf2svg.py — convert a PDF figure to SVG + PNG with PyMuPDF.

    .venv/bin/python figs/pdf2svg.py figs/mlp_tikz.pdf

Text is converted to outlines (`text_as_path=True`). PyMuPDF's text mode loses
inter-word spacing and clips labels on TeX output here, so outlines are the
reliable choice; the cost is that SVG labels are not selectable.
"""

import pathlib
import sys

import fitz


def convert(pdf_path):
    doc = fitz.open(pdf_path)
    stem = pathlib.Path(pdf_path).with_suffix("")
    out = []
    for i, page in enumerate(doc):
        suffix = f"-{i + 1}" if len(doc) > 1 else ""
        svg_path = pathlib.Path(f"{stem}{suffix}.svg")
        png_path = pathlib.Path(f"{stem}{suffix}.png")
        svg_path.write_text(page.get_svg_image(text_as_path=True), encoding="utf-8")
        page.get_pixmap(dpi=300).save(png_path)
        out.append((svg_path, png_path))
    return out


if __name__ == "__main__":
    for pdf in sys.argv[1:]:
        for svg_path, png_path in convert(pdf):
            print(f"wrote {svg_path.name} and {png_path.name}")
