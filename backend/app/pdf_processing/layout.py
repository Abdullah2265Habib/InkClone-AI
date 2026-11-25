"""Robust page layout analysis: ink cleanup, text lines and words.

The original projection-based detector merged neighbouring lines whenever
ascenders and descenders overlapped, and treated show-through from the back
of the sheet as handwriting. This module replaces it with:

* **Hysteresis ink filtering** – a connected component survives only if it
  contains genuinely dark "core" pixels. Faint bleed-through, paper texture
  and pencil guide lines are dropped.
* **Component clustering into lines** – components are visited left to right
  and attached to the text line whose running centre line is closest. This
  follows gently sloping or curving lines and never merges two lines just
  because their ink touches vertically.
* **Per-line word grouping** – horizontal gaps inside a line are split into
  intra-word and inter-word gaps with a 1-D two-cluster threshold.
* **Clean word crops** – each word keeps the labels of its own components so
  crops never include ascenders/descenders from neighbouring lines.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class Component:
    label: int
    x: int
    y: int
    w: int
    h: int
    area: int
    cy: float  # vertical centre of mass

    @property
    def x1(self) -> int:
        return self.x + self.w

    @property
    def y1(self) -> int:
        return self.y + self.h

    @property
    def cx(self) -> float:
        return self.x + self.w / 2.0


@dataclass
class TextLine:
    components: list[Component] = field(default_factory=list)
    # Running estimate of the line centre (y) at the right-most point.
    centre_y: float = 0.0
    last_x: int = 0

    def bbox(self) -> tuple[int, int, int, int]:
        x0 = min(c.x for c in self.components)
        y0 = min(c.y for c in self.components)
        x1 = max(c.x1 for c in self.components)
        y1 = max(c.y1 for c in self.components)
        return x0, y0, x1 - x0, y1 - y0

    @property
    def ink(self) -> int:
        return sum(c.area for c in self.components)


@dataclass
class WordGroup:
    components: list[Component]

    def bbox(self) -> tuple[int, int, int, int]:
        x0 = min(c.x for c in self.components)
        y0 = min(c.y for c in self.components)
        x1 = max(c.x1 for c in self.components)
        y1 = max(c.y1 for c in self.components)
        return x0, y0, x1 - x0, y1 - y0

    @property
    def labels(self) -> list[int]:
        return [c.label for c in self.components]


# ---------------------------------------------------------------------------
# Ink cleanup
# ---------------------------------------------------------------------------
def hysteresis_filter(
    mask: np.ndarray,
    normalized_gray: np.ndarray,
    *,
    min_core_pixels: int = 6,
) -> np.ndarray:
    """Keep only components that contain clearly dark ink.

    ``normalized_gray`` is the illumination-flattened page (paper ≈ 255).
    The "strong ink" threshold adapts to the page: it is placed between the
    darkest ink and the paper, so dark blue/black pens and lighter scans both
    work. Faint show-through has no strong pixels and is removed whole.
    """
    if not mask.any():
        return mask
    ink_values = normalized_gray[mask > 0]
    dark_ref = float(np.percentile(ink_values, 8))
    # Strong ink must be well below paper. Clamp to sensible bounds.
    strong_threshold = float(np.clip(dark_ref + 0.42 * (235.0 - dark_ref), 95.0, 175.0))
    strong = (normalized_gray < strong_threshold) & (mask > 0)

    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if count <= 1:
        return mask
    strong_counts = np.bincount(labels[strong].ravel(), minlength=count)
    keep = strong_counts >= min_core_pixels
    # A component also needs a meaningful fraction of strong pixels, so that
    # a big faint blob touching one dark speck is still discarded.
    areas = stats[:, cv2.CC_STAT_AREA].astype(np.float64)
    keep &= strong_counts >= 0.06 * areas
    keep[0] = False
    return (keep[labels].astype(np.uint8)) * 255


# ---------------------------------------------------------------------------
# Components
# ---------------------------------------------------------------------------
def extract_components(mask: np.ndarray) -> tuple[np.ndarray, list[Component]]:
    count, labels, stats, _centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if count <= 1:
        return labels, []
    # Vertical centre of mass per label (robust to long descender tails).
    ys = np.arange(mask.shape[0], dtype=np.float64)
    row_sums = np.zeros(count, dtype=np.float64)
    weighted = np.zeros(count, dtype=np.float64)
    nz_y, nz_x = np.nonzero(labels)
    lab = labels[nz_y, nz_x]
    np.add.at(row_sums, lab, 1.0)
    np.add.at(weighted, lab, ys[nz_y])
    comps: list[Component] = []
    for idx in range(1, count):
        x, y, w, h, area = (int(v) for v in stats[idx])
        if area <= 0:
            continue
        cy = weighted[idx] / max(1.0, row_sums[idx])
        comps.append(Component(idx, x, y, w, h, area, float(cy)))
    return labels, comps


def estimate_text_height(components: list[Component]) -> float:
    """Typical height of a lower-case letter body (pixels)."""
    sizable = [c.h for c in components if c.area >= 25 and c.h >= 6]
    if not sizable:
        return 20.0
    heights = np.array(sizable, dtype=np.float64)
    # Medium-sized components are letters/word-parts; trim extremes.
    lo, hi = np.percentile(heights, [25, 75])
    core = heights[(heights >= lo) & (heights <= hi)]
    return float(np.median(core if len(core) else heights))


# ---------------------------------------------------------------------------
# Lines
# ---------------------------------------------------------------------------
def group_lines(components: list[Component], text_height: float, page_width: int) -> list[TextLine]:
    """Cluster components into text lines (left-to-right tracking)."""
    th = max(6.0, text_height)
    noise_area = max(4, int(0.012 * th * th))
    big: list[Component] = []
    small: list[Component] = []
    for comp in components:
        if is_graphic(comp, th):
            continue  # page borders, vertical rules, brackets, diagrams
        (big if comp.area >= noise_area and comp.h >= 0.28 * th else small).append(comp)
    if len(small) > 6000:  # extremely noisy page: ignore specks entirely
        small = []
    big.sort(key=lambda c: c.x)

    lines: list[TextLine] = []
    max_gap = max(6.0 * th, 0.18 * page_width)
    tolerance = 0.62 * th
    for comp in big:
        # Very tall components (brackets, merged lines) are anchored by their
        # centre of mass rather than bbox centre.
        best: TextLine | None = None
        best_dist = 1e9
        for line in lines:
            if comp.x - line.last_x > max_gap:
                continue
            dist = abs(line.centre_y - comp.cy)
            if dist < best_dist:
                best, best_dist = line, dist
        # Tall letters (f, g, loops) get a little extra room, but bounded so
        # one component can never pull several lines together.
        extra = 0.25 * min(th, max(0.0, comp.h - th))
        if best is not None and best_dist <= tolerance + extra:
            best.components.append(comp)
            weight = min(1.0, comp.area / (0.8 * th * th))
            alpha = 0.35 * weight
            best.centre_y = (1 - alpha) * best.centre_y + alpha * comp.cy
            best.last_x = max(best.last_x, comp.x1)
        else:
            lines.append(TextLine([comp], centre_y=comp.cy, last_x=comp.x1))

    lines = _merge_collinear(lines, th)
    # Attach dots, commas and i-dots to the nearest line.
    for comp in small:
        target = _nearest_line(lines, comp, th)
        if target is not None:
            target.components.append(comp)
    # Drop lines made only of specks.
    lines = [line for line in lines if line.ink >= 0.6 * th * th]
    lines.sort(key=lambda line: (line.bbox()[1] + line.bbox()[3] / 2))
    return _order_reading(lines)


def is_graphic(comp: Component, th: float) -> bool:
    """Non-text ink: much taller than any letter, or a big wide frame."""
    if comp.h > 3.2 * th:
        return True
    return comp.h > 2.2 * th and comp.w > 8 * th and comp.area < 0.12 * comp.w * comp.h


def _line_centre_at(line: TextLine, x: float) -> float:
    comps = sorted(line.components, key=lambda c: abs(c.cx - x))[:4]
    if not comps:
        return line.centre_y
    weights = np.array([c.area for c in comps], dtype=np.float64)
    return float(np.average([c.cy for c in comps], weights=weights))


def _merge_collinear(lines: list[TextLine], th: float) -> list[TextLine]:
    """Join fragments of one physical line split by large gaps."""
    changed = True
    while changed:
        changed = False
        lines.sort(key=lambda line: line.bbox()[0])
        for i, a in enumerate(lines):
            ax, ay, aw, ah = a.bbox()
            for j in range(i + 1, len(lines)):
                b = lines[j]
                bx, by, bw, bh = b.bbox()
                overlap_x = min(ax + aw, bx + bw) - max(ax, bx)
                if overlap_x > 0.5 * th:
                    continue  # horizontally overlapping: different lines
                ca = _line_centre_at(a, bx)
                cb = _line_centre_at(b, ax + aw)
                if abs(ca - cb) <= 0.5 * th:
                    a.components.extend(b.components)
                    a.last_x = max(a.last_x, b.last_x)
                    del lines[j]
                    changed = True
                    break
            if changed:
                break
    return lines


def _nearest_line(lines: list[TextLine], comp: Component, th: float) -> TextLine | None:
    best = None
    best_dist = 1e9
    for line in lines:
        x0, y0, w, h = line.bbox()
        if comp.x1 < x0 - 2.5 * th or comp.x > x0 + w + 2.5 * th:
            continue
        centre = _line_centre_at(line, comp.cx)
        dist = abs(centre - comp.cy)
        if dist < best_dist:
            best, best_dist = line, dist
    if best is not None and best_dist <= 1.6 * th:
        return best
    return None


def _order_reading(lines: list[TextLine]) -> list[TextLine]:
    """Top-to-bottom order; side-by-side columns are kept left-to-right."""
    return sorted(
        lines,
        key=lambda line: (round((line.bbox()[1] + line.bbox()[3] / 2) / 4), line.bbox()[0]),
    )


# ---------------------------------------------------------------------------
# Words
# ---------------------------------------------------------------------------
def group_words(
    line: TextLine, text_height: float, word_gap_ratio: float | None = None
) -> list[WordGroup]:
    comps = sorted(line.components, key=lambda c: c.x)
    if not comps:
        return []
    # Merge horizontally overlapping components first (i-dots, t-bars).
    clusters: list[list[Component]] = []
    right = -(10**9)
    for comp in comps:
        if clusters and comp.x <= right - 0.05 * text_height:
            clusters[-1].append(comp)
            right = max(right, comp.x1)
        else:
            clusters.append([comp])
            right = comp.x1
    if len(clusters) == 1:
        return [WordGroup(clusters[0])]
    gaps = []
    for left, right_c in zip(clusters, clusters[1:], strict=False):
        gaps.append(min(c.x for c in right_c) - max(c.x1 for c in left))
    if word_gap_ratio is not None:
        threshold = max(2.0, word_gap_ratio * text_height)
    else:
        threshold = _word_gap_threshold(np.array(gaps, dtype=np.float64), text_height)
    words: list[WordGroup] = [WordGroup(list(clusters[0]))]
    for gap, cluster in zip(gaps, clusters[1:], strict=False):
        if gap > threshold:
            words.append(WordGroup(list(cluster)))
        else:
            words[-1].components.extend(cluster)
    return words


def _word_gap_threshold(gaps: np.ndarray, th: float) -> float:
    """Split gaps into letter gaps vs word gaps (1-D two-means, bounded)."""
    lo_bound, hi_bound = 0.40 * th, 0.80 * th
    if len(gaps) < 3:
        return 0.7 * th
    values = np.sort(gaps)
    best_t, best_score = 0.7 * th, -1.0
    for t in np.unique(values)[:-1]:
        a = values[values <= t]
        b = values[values > t]
        if len(a) == 0 or len(b) == 0:
            continue
        score = len(a) * len(b) * (b.mean() - a.mean()) ** 2
        if score > best_score:
            best_score, best_t = score, float(t)
    # Threshold sits just above the largest intra-word gap.
    return float(np.clip(best_t + 0.5, lo_bound, hi_bound))


def word_crop(
    labels: np.ndarray, word: WordGroup, pad: int = 4
) -> tuple[np.ndarray, tuple[int, int]]:
    """Binary crop (ink=255) containing only this word's own components."""
    x, y, w, h = word.bbox()
    y0, x0 = max(0, y - pad), max(0, x - pad)
    y1 = min(labels.shape[0], y + h + pad)
    x1 = min(labels.shape[1], x + w + pad)
    region = labels[y0:y1, x0:x1]
    crop = np.isin(region, word.labels).astype(np.uint8) * 255
    return crop, (x0, y0)


def estimate_baseline(line: TextLine) -> float:
    """Baseline ≈ lower edge of the dense letter bodies on this line."""
    bottoms = [c.y1 for c in line.components if c.area > 20]
    if not bottoms:
        x, y, w, h = line.bbox()
        return float(y + h)
    return float(np.percentile(bottoms, 60))


def estimate_line_x_height(line: TextLine, text_height: float) -> float:
    hs = [c.h for c in line.components if c.area > 20]
    if not hs:
        return text_height * 0.75
    return float(np.clip(np.median(hs) * 0.72, 0.45 * text_height, 1.6 * text_height))


# ---------------------------------------------------------------------------
# Page analysis entry point
# ---------------------------------------------------------------------------
def word_metrics(crop: np.ndarray) -> tuple[float, float]:
    """(baseline_y, x_height) of a single word crop via its dense core band."""
    rows = (crop > 0).sum(axis=1).astype(np.float64)
    if rows.max() <= 0:
        return float(crop.shape[0]), float(max(1, crop.shape[0]))
    smooth = np.convolve(rows, np.ones(3) / 3.0, mode="same")
    core = np.nonzero(smooth >= 0.45 * smooth.max())[0]
    top, bottom = int(core.min()), int(core.max()) + 1
    return float(bottom), float(max(2, bottom - top))


LAYOUT_VERSION = 3


def _inside(comp: Component, box: list[int] | tuple[int, ...]) -> bool:
    x, y, w, h = (int(v) for v in box)
    return x <= comp.cx <= x + w and y <= comp.cy <= y + h


def analyze_layout(
    mask: np.ndarray,
    forced_lines: list[list[int]] | None = None,
    *,
    word_gap_ratio: float | None = None,
) -> tuple[list[dict], np.ndarray, float]:
    """Detect lines and words on a cleaned ink mask.

    Returns ``(lines, word_map, text_height)`` where ``word_map`` is a uint16
    image holding ``word_id + 1`` on every ink pixel that belongs to a word
    (``word_id`` is the running index across the page, also stored on each
    word record as ``wid``).
    """
    labels, comps = extract_components(mask)
    word_map = np.zeros(mask.shape, dtype=np.uint16)
    if not comps:
        return [], word_map, 20.0
    th = estimate_text_height(comps)
    # User-drawn line boxes: every component centred inside a box belongs to
    # that line, whatever the automatic clustering would say.
    forced: list[TextLine] = []
    for box in forced_lines or []:
        members = [c for c in comps if _inside(c, box)]
        if members:
            forced.append(TextLine(members, centre_y=float(np.mean([c.cy for c in members]))))
    taken = {c.label for line in forced for c in line.components}
    auto = group_lines([c for c in comps if c.label not in taken], th, mask.shape[1])
    lines = sorted(
        forced + auto,
        key=lambda line: (round((line.bbox()[1] + line.bbox()[3] / 2) / 4), line.bbox()[0]),
    )
    forced_ids = {id(line) for line in forced}
    out: list[dict] = []
    wid = 0
    for line in lines:
        words = group_words(line, th, word_gap_ratio)
        if not words:
            continue
        line_baseline = estimate_baseline(line)
        line_xh = estimate_line_x_height(line, th)
        word_records = []
        for word in words:
            x, y, w, h = word.bbox()
            if word_map.max() >= 65000:
                break
            region = labels[y : y + h, x : x + w]
            sel = np.isin(region, word.labels)
            word_map[y : y + h, x : x + w][sel] = wid + 1
            crop = sel.astype(np.uint8)
            base_local, xh_local = word_metrics(crop)
            # Trust the word's own core band unless it is implausible.
            if not (0.45 * line_xh <= xh_local <= 1.9 * line_xh):
                xh_local = line_xh
                base_local = float(np.clip(line_baseline - y, 0, h))
            word_records.append(
                {
                    "wid": wid,
                    "bbox": [int(x), int(y), int(w), int(h)],
                    "baseline": round(float(y + base_local), 2),
                    "x_height": round(float(xh_local), 2),
                    "text": "",
                    "confidence": 0.0,
                    "source": "none",
                }
            )
            wid += 1
        if not word_records:
            continue
        lx, ly, lw, lh = line.bbox()
        out.append(
            {
                "index": len(out),
                "bbox": [int(lx), int(ly), int(lw), int(lh)],
                "baseline": round(float(line_baseline), 2),
                "x_height": round(float(line_xh), 2),
                "text": "",
                "confidence": 0.0,
                "source": "none",
                "user_box": id(line) in forced_ids,
                "words": word_records,
            }
        )
    return out, word_map, th
