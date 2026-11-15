"""Print-ready PDF export.

The same vector page model is re-emitted directly with ReportLab, avoiding a
fragile SVG-to-PDF conversion step. Pages use exact A4/Letter dimensions and
ReportLab's even-odd fill mode preserves counters in letters.
"""

from __future__ import annotations

from pathlib import Path

from reportlab.lib.colors import HexColor
from reportlab.pdfgen import canvas as rl_canvas

from app.core.errors import ProcessingError
from app.rendering.model import DocumentModel, GlyphPlacement, PageModel


def _draw_glyph(c: rl_canvas.Canvas, glyph: GlyphPlacement, page: PageModel) -> None:
    c.saveState()
    c.translate(glyph.x, page.height - glyph.y)
    c.scale(glyph.scale, -glyph.scale)
    path = c.beginPath()
    for subpath in glyph.subpaths:
        if len(subpath) < 3:
            continue
        path.moveTo(subpath[0][0], subpath[0][1])
        for x, y in subpath[1:]:
            path.lineTo(x, y)
        path.close()
    c.setFillColor(HexColor(page.ink_color))
    c.drawPath(path, stroke=0, fill=1)
    c.restoreState()


def _draw_placeholder(c: rl_canvas.Canvas, glyph: GlyphPlacement, page: PageModel) -> None:
    width = max(4.0, glyph.placeholder_width * glyph.scale)
    height = max(4.0, glyph.placeholder_height * glyph.scale)
    x = glyph.x
    y = page.height - glyph.y
    c.saveState()
    c.setStrokeColor(HexColor(page.ink_color))
    c.setLineWidth(0.6)
    c.setDash(2, 2)
    c.rect(x, y, width, height, stroke=1, fill=0)
    c.restoreState()


def render_pdf(document: DocumentModel, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not document.pages:
        raise ProcessingError("The generated document contains no pages.")
    first = document.pages[0]
    try:
        c = rl_canvas.Canvas(
            str(path),
            pagesize=(first.width, first.height),
            pageCompression=1,
        )
        c.setTitle("InkClone generated handwriting")
        c.setAuthor("InkClone")
        c.setSubject(
            "Synthetic handwriting generated from a user-supplied handwriting profile."
        )
        for page in document.pages:
            c.setPageSize((page.width, page.height))
            c.setFillColor(HexColor(page.background))
            c.rect(0, 0, page.width, page.height, stroke=0, fill=1)

            for rule in page.rules:
                c.saveState()
                if rule.kind == "line" and len(rule.points) >= 2:
                    (x1, y1), (x2, y2) = rule.points[0], rule.points[1]
                    c.setStrokeColor(HexColor(rule.color))
                    c.setLineWidth(rule.width)
                    c.line(x1, page.height - y1, x2, page.height - y2)
                elif rule.kind == "dot" and rule.points:
                    x, y = rule.points[0]
                    c.setFillColor(HexColor(rule.color))
                    c.circle(x, page.height - y, rule.radius, stroke=0, fill=1)
                c.restoreState()

            for glyph in page.glyphs:
                if glyph.placeholder:
                    _draw_placeholder(c, glyph, page)
                else:
                    _draw_glyph(c, glyph, page)
            c.showPage()
        c.save()
    except Exception as exc:
        raise ProcessingError("The PDF could not be rendered.") from exc
    return path
