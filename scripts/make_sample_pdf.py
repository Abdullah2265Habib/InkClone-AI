"""Generate a small handwriting-like PDF for local smoke tests.

The real InkClone workflow uses scanned handwritten PDFs. This helper only
exists so automated tests and first-run demos can exercise the pipeline without
shipping personal data. It uses an installed handwriting-style font when one is
available and falls back to an italic serif face.

Usage:
    python scripts/make_sample_pdf.py [output.pdf]
"""

from __future__ import annotations

import sys
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

FONT_CANDIDATES = [
    Path("C:/Windows/Fonts/Inkfree.ttf"),
    Path("C:/Windows/Fonts/segoesc.ttf"),
    Path("C:/Windows/Fonts/comic.ttf"),
    Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
]

LINES = [
    "The quick brown fox jumps over the lazy dog.",
    "Handwriting samples help InkClone learn letter shapes.",
    "Practice pages should be clear and evenly lit.",
    "Numbers 0123456789 and punctuation ,.;:!? are useful.",
    "Each page adds more observed variants for generation.",
]


def pick_font() -> tuple[str, str]:
    for candidate in FONT_CANDIDATES:
        if candidate.exists():
            return "InkCloneSample", str(candidate)
    return "Times-Italic", ""


def build_pdf(output: Path) -> Path:
    output.parent.mkdir(parents=True, exist_ok=True)
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont

    font_name, font_path = pick_font()
    if font_path:
        pdfmetrics.registerFont(TTFont(font_name, font_path))
    c = canvas.Canvas(str(output), pagesize=A4)
    width, height = A4
    for page_index in range(2):
        c.setFillColorRGB(0.10, 0.16, 0.32)
        c.setFont(font_name, 20)
        y = height - 90
        for line_index, line in enumerate(LINES):
            text = f"{line}" if page_index == 0 else f"{line} Page {page_index + 1}."
            c.drawString(64, y, text)
            y -= 34
            if line_index == 2:
                # A subtle ruled line the preprocessing should remove.
                c.setStrokeColorRGB(0.55, 0.62, 0.75)
                c.setLineWidth(0.6)
                c.line(60, y + 22, width - 60, y + 22)
                c.setFillColorRGB(0.10, 0.16, 0.32)
        c.showPage()
    c.save()
    return output


if __name__ == "__main__":
    target = (
        Path(sys.argv[1])
        if len(sys.argv) > 1
        else Path("storage/tmp/sample-handwriting.pdf")
    )
    print(build_pdf(target))
