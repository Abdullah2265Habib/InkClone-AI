"""SVG export with vector `<use>` definitions and strict structure."""

from __future__ import annotations

import re
from pathlib import Path

from app.rendering.model import DocumentModel, PageModel

_SAFE_ID = re.compile(r"[^A-Za-z0-9_-]")


def _fmt(value: float) -> str:
    text = f"{value:.3f}".rstrip("0").rstrip(".")
    return text if text else "0"


def subpaths_to_d(subpaths: list[list[tuple[float, float]]]) -> str:
    parts: list[str] = []
    for subpath in subpaths:
        if len(subpath) < 3:
            continue
        first = subpath[0]
        parts.append(f"M{_fmt(first[0])} {_fmt(first[1])}")
        for x, y in subpath[1:]:
            parts.append(f"L{_fmt(x)} {_fmt(y)}")
        parts.append("Z")
    return "".join(parts)


def safe_id(key: str) -> str:
    cleaned = _SAFE_ID.sub("_", key)
    if not cleaned or not (cleaned[0].isalpha() or cleaned[0] == "_"):
        cleaned = f"id_{cleaned}"
    return cleaned[:80]


def render_page_svg(document: DocumentModel, page: PageModel) -> str:
    """Render one page as a standalone, print-sized SVG document."""
    defs: dict[str, str] = {}
    for glyph in page.glyphs:
        if glyph.placeholder:
            continue
        ident = safe_id(glyph.key)
        if ident not in defs:
            defs[ident] = subpaths_to_d(glyph.subpaths)

    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" version="1.1" '
            f'width="{_fmt(page.width)}pt" height="{_fmt(page.height)}pt" '
            f'viewBox="0 0 {_fmt(page.width)} {_fmt(page.height)}" '
            f'role="img" aria-label="InkClone generated handwriting, page {page.index + 1}">'
        ),
        f"<title>InkClone handwriting page {page.index + 1}</title>",
        (
            f'<rect x="0" y="0" width="{_fmt(page.width)}" '
            f'height="{_fmt(page.height)}" fill="{page.background}"/>'
        ),
    ]
    if defs:
        lines.append("<defs>")
        for ident, data in defs.items():
            lines.append(
                f'<path id="{ident}" d="{data}" fill-rule="evenodd" clip-rule="evenodd"/>'
            )
        lines.append("</defs>")

    if page.rules:
        lines.append('<g fill="none" stroke-linecap="round">')
        for rule in page.rules:
            if rule.kind == "line" and len(rule.points) >= 2:
                (x1, y1), (x2, y2) = rule.points[0], rule.points[1]
                lines.append(
                    f'<line x1="{_fmt(x1)}" y1="{_fmt(y1)}" x2="{_fmt(x2)}" y2="{_fmt(y2)}" '
                    f'stroke="{rule.color}" stroke-width="{_fmt(rule.width)}"/>'
                )
            elif rule.kind == "dot" and rule.points:
                x, y = rule.points[0]
                lines.append(
                    f'<circle cx="{_fmt(x)}" cy="{_fmt(y)}" r="{_fmt(rule.radius)}" '
                    f'fill="{rule.color}" stroke="none"/>'
                )
        lines.append("</g>")

    lines.append(f'<g fill="{page.ink_color}" stroke="none">')
    for glyph in page.glyphs:
        if glyph.placeholder:
            width = max(4.0, glyph.placeholder_width * glyph.scale)
            height = max(4.0, glyph.placeholder_height * glyph.scale)
            lines.append(
                f'<rect x="{_fmt(glyph.x)}" y="{_fmt(glyph.y - height * 0.8)}" '
                f'width="{_fmt(width)}" height="{_fmt(height)}" fill="none" '
                f'stroke="{page.ink_color}" stroke-width="0.6" stroke-dasharray="2 2"/>'
            )
            continue
        ident = safe_id(glyph.key)
        lines.append(
            f'<use href="#{ident}" '
            f'transform="translate({_fmt(glyph.x)} {_fmt(glyph.y)}) scale({_fmt(glyph.scale)})"/>'
        )
    lines.append("</g>")
    lines.append("</svg>")
    return "\n".join(lines)


def write_svgs(document: DocumentModel, directory: Path) -> list[Path]:
    """Write one SVG per page; multi-page download bundles these files."""
    directory.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for page in document.pages:
        path = directory / f"page-{page.index + 1:02d}.svg"
        path.write_text(render_page_svg(document, page), encoding="utf-8")
        paths.append(path)
    return paths


def render_sample_svg(
    subpaths: list[list[tuple[float, float]]],
    *,
    ink_color: str,
    height_pt: float = 64.0,
    background: str = "#ffffff",
) -> str:
    """Small standalone SVG used by the sample gallery."""
    xs = [x for path in subpaths for x, _ in path]
    ys = [y for path in subpaths for _, y in path]
    if not xs or not ys:
        raise ValueError("empty sample")
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    width_units = max(0.2, max_x - min_x)
    height_units = max(0.2, max_y - min_y)
    scale = height_pt / height_units
    width_pt = max(12.0, width_units * scale)
    padding = 6.0
    d = subpaths_to_d(subpaths)
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width_pt + 2 * padding:.2f}" '
        f'height="{height_pt + 2 * padding:.2f}" '
        f'viewBox="0 0 {width_pt + 2 * padding:.2f} {height_pt + 2 * padding:.2f}">'
        f'<rect width="100%" height="100%" fill="{background}"/>'
        f'<g transform="translate({padding - min_x * scale:.2f} {padding - min_y * scale:.2f}) '
        f'scale({scale:.3f})">'
        f'<path d="{d}" fill="{ink_color}" fill-rule="evenodd"/></g></svg>'
    )
