"""Find rows of separate glyphs on an alphabet sheet.

The alphabet sheet is not prose: every row holds isolated characters, and a
row may consist only of tiny marks (a row of ``.`` or ``-``). The general line
clustering in :mod:`app.pdf_processing.layout` treats such marks as specks and
attaches them to the nearest real line, so the sheet uses its own, simpler
detector:

1. **Rows** – horizontal bands of ink separated by blank space. Bands closer
   than ~0.6 letter heights, or much closer than the page's typical row gap,
   are joined, so i-dots, colons and ``=`` stay with their row. A band much taller than the others (two rows written without a
   gap) is split with the general line clustering as a fallback.
2. **Glyphs** – inside a row, components that overlap horizontally or sit
   very close together form one glyph (``i``, ``%``, ``"``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from app.pdf_processing.layout import (
    Component,
    estimate_text_height,
    extract_components,
    group_lines,
)

# Join bands separated by less than this many letter heights (i-dots, ``:``)…
ROW_MERGE_GAP = 0.6
# …or by less than this fraction of the typical gap between rows on the page.
ROW_MERGE_GAP_SHARE = 0.4
# Components closer than this (in letter heights) belong to one glyph.
GLYPH_JOIN_GAP = 0.3
MIN_GLYPH_PIXELS = 6


@dataclass
class GlyphBox:
    x: int
    y: int
    w: int
    h: int
    ink: np.ndarray  # uint8 tight crop, 255 = ink
    pixels: int

    @property
    def x1(self) -> int:
        return self.x + self.w

    @property
    def y1(self) -> int:
        return self.y + self.h


@dataclass
class GlyphRow:
    glyphs: list[GlyphBox]

    def bbox(self) -> tuple[int, int, int, int]:
        x0 = min(g.x for g in self.glyphs)
        y0 = min(g.y for g in self.glyphs)
        x1 = max(g.x1 for g in self.glyphs)
        y1 = max(g.y1 for g in self.glyphs)
        return x0, y0, x1 - x0, y1 - y0


def _bands(comps: list[Component], height: int, th: float) -> list[list[Component]]:
    occupied = np.zeros(height + 1, dtype=np.int32)
    for comp in comps:
        occupied[comp.y] += 1
        occupied[comp.y1] -= 1
    filled = np.cumsum(occupied)[:height] > 0
    raw: list[list[int]] = []
    y = 0
    while y < height:
        if not filled[y]:
            y += 1
            continue
        start = y
        while y < height and filled[y]:
            y += 1
        raw.append([start, y])
    gaps = [b[0] - a[1] for a, b in zip(raw, raw[1:], strict=False)]
    merge_gap = ROW_MERGE_GAP * th
    # Rows are written at a fairly even pitch; a gap far below the typical
    # one is inside a row (the two dots of ":"), whatever the letter size.
    wide = [g for g in gaps if g >= merge_gap]
    if len(wide) >= 3:
        merge_gap = max(merge_gap, ROW_MERGE_GAP_SHARE * float(np.median(wide)))
    runs: list[list[int]] = []
    for start, end in raw:
        if runs and start - runs[-1][1] < merge_gap:
            runs[-1][1] = end
        else:
            runs.append([start, end])
    bands: list[list[Component]] = [[] for _ in runs]
    starts = np.array([r[0] for r in runs])
    for comp in comps:
        index = int(np.searchsorted(starts, comp.y, side="right")) - 1
        bands[max(0, index)].append(comp)
    return [band for band in bands if band]


def _band_height(band: list[Component]) -> int:
    return max(c.y1 for c in band) - min(c.y for c in band)


def _split_tall(
    bands: list[list[Component]], th: float, page_width: int
) -> list[list[Component]]:
    """Two rows written without a blank gap form one tall band: split it."""
    if len(bands) < 3:
        typical = 2.2 * th
    else:
        typical = float(np.median([_band_height(b) for b in bands]))
    out: list[list[Component]] = []
    for band in bands:
        if _band_height(band) <= max(2.6 * typical, 3.2 * th) or len(band) < 4:
            out.append(band)
            continue
        lines = group_lines(list(band), th, page_width)
        if len(lines) <= 1:
            out.append(band)
            continue
        kept = {c.label for line in lines for c in line.components}
        pieces = [list(line.components) for line in lines]
        # Anything the line clustering left out joins its nearest piece.
        for comp in band:
            if comp.label in kept:
                continue
            nearest = min(
                pieces,
                key=lambda piece: min(abs(comp.cy - c.cy) for c in piece),
            )
            nearest.append(comp)
        out.extend(sorted(pieces, key=lambda piece: float(np.median([c.cy for c in piece]))))
    return out


def _glyphs(band: list[Component], labels: np.ndarray, join_gap: float) -> list[GlyphBox]:
    comps = sorted(band, key=lambda c: c.x)
    clusters: list[list[Component]] = []
    right = -(10**9)
    for comp in comps:
        if clusters and comp.x <= right + join_gap:
            clusters[-1].append(comp)
            right = max(right, comp.x1)
        else:
            clusters.append([comp])
            right = comp.x1
    glyphs: list[GlyphBox] = []
    for cluster in clusters:
        x0 = min(c.x for c in cluster)
        y0 = min(c.y for c in cluster)
        x1 = max(c.x1 for c in cluster)
        y1 = max(c.y1 for c in cluster)
        region = labels[y0:y1, x0:x1]
        ink = np.isin(region, [c.label for c in cluster]).astype(np.uint8) * 255
        pixels = int(np.count_nonzero(ink))
        if pixels < MIN_GLYPH_PIXELS:
            continue
        glyphs.append(GlyphBox(x0, y0, x1 - x0, y1 - y0, ink, pixels))
    return glyphs


def segment_glyph_rows(
    mask: np.ndarray, letter_height: float | None = None
) -> tuple[list[GlyphRow], float]:
    """Rows of glyphs on one page, top to bottom, plus the letter height.

    ``letter_height`` overrides the page's own estimate; a page holding only
    special characters has no letters to measure, so the sheet passes the
    letter height of its other pages.
    """
    binary = (mask > 0).astype(np.uint8) * 255
    labels, comps = extract_components(binary)
    if not comps:
        return [], float(letter_height or 20.0)
    th = max(6.0, float(letter_height or estimate_text_height(comps)))
    height, width = binary.shape
    # Page borders, long rules and drawings are not glyphs.
    comps = [
        c
        for c in comps
        if c.area >= 2 and c.h <= 6.0 * th and c.w <= 10.0 * th
    ]
    if not comps:
        return [], th
    bands = _bands(comps, height, th)
    bands = _split_tall(bands, th, width)

    rows: list[GlyphRow] = []
    for band in bands:
        glyphs = _glyphs(band, labels, GLYPH_JOIN_GAP * th)
        if not glyphs:
            continue
        # A lone, tiny mark on its own row is a stray dot, not a row of ".".
        if len(glyphs) == 1 and glyphs[0].pixels < 0.05 * th * th:
            continue
        rows.append(GlyphRow(glyphs))
    rows.sort(key=lambda row: row.bbox()[1] + row.bbox()[3] / 2)
    return rows, th
