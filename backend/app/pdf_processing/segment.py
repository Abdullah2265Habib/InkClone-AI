"""Handwriting line/word/character segmentation.

Segmentation is intentionally evidence-first:

* Lines and words are geometric detections from the ink mask.
* Characters are only proposed when a label exists and a projection-based
  partition looks plausible. Connected cursive therefore stays word-level
  rather than being silently cut into wrong letters.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from app.handwriting.widths import char_width_prior


@dataclass
class WordBox:
    bbox: tuple[int, int, int, int]  # x, y, w, h (page pixels)
    text: str = ""
    confidence: float = 0.0
    source: str = "none"  # none | ocr | manual
    chars: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class LineBox:
    bbox: tuple[int, int, int, int]
    baseline: float
    x_height: float
    words: list[WordBox] = field(default_factory=list)
    text: str = ""
    confidence: float = 0.0
    source: str = "none"

    def to_dict(self, index: int) -> dict[str, Any]:
        return {
            "index": index,
            "bbox": list(self.bbox),
            "baseline": round(self.baseline, 2),
            "x_height": round(self.x_height, 2),
            "text": self.text,
            "confidence": round(self.confidence, 3),
            "source": self.source,
            "words": [
                {
                    "bbox": list(word.bbox),
                    "text": word.text,
                    "confidence": round(word.confidence, 3),
                    "source": word.source,
                }
                for word in self.words
            ],
        }


def _component_boxes(mask: np.ndarray) -> list[tuple[int, int, int, int]]:
    count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    boxes = []
    for idx in range(1, count):
        x, y, w, h, area = (int(v) for v in stats[idx])
        if area > 0:
            boxes.append((x, y, w, h))
    return boxes


def _merge_row_fragments(
    boxes: list[tuple[int, int, int, int]], max_gap_ratio: float = 2.8
) -> list[tuple[int, int, int, int]]:
    """Merge boxes that sit on the same visual row (equations, short lines)."""
    if len(boxes) < 2:
        return boxes
    heights = [b[3] for b in boxes]
    median_h = float(np.median(heights)) or 1.0
    boxes = sorted(boxes, key=lambda b: (b[1], b[0]))
    merged: list[tuple[int, int, int, int]] = []
    for box in boxes:
        x, y, w, h = box
        placed = False
        for i, (mx, my, mw, mh) in enumerate(merged):
            same_row = abs((y + h / 2) - (my + mh / 2)) < 0.45 * max(median_h, mh)
            gap = max(0, max(x, mx) - min(x + w, mx + mw))
            if same_row and gap < max_gap_ratio * median_h:
                nx, ny = min(x, mx), min(y, my)
                nx2, ny2 = max(x + w, mx + mw), max(y + h, my + mh)
                merged[i] = (nx, ny, nx2 - nx, ny2 - ny)
                placed = True
                break
        if not placed:
            merged.append(box)
    return merged


def _split_tall_line(
    mask: np.ndarray, box: tuple[int, int, int, int], target_height: float
) -> list[tuple[int, int, int, int]]:
    """Split vertically merged lines at low-ink rows."""
    x, y, w, h = box
    if h <= target_height * 1.9:
        return [box]
    crop = mask[y : y + h, x : x + w]
    projection = (crop > 0).sum(axis=1).astype(np.float64)
    smooth = np.convolve(projection, np.ones(5) / 5, mode="same")
    mid_lo, mid_hi = int(h * 0.3), int(h * 0.7)
    if mid_hi <= mid_lo:
        return [box]
    cut = mid_lo + int(np.argmin(smooth[mid_lo:mid_hi]))
    if smooth[cut] > 0.25 * smooth.max():
        return [box]
    top = (x, y, w, cut)
    bottom = (x, y + cut, w, h - cut)
    pieces: list[tuple[int, int, int, int]] = []
    for piece in (top, bottom):
        if piece[3] > 4:
            pieces.extend(_split_tall_line(mask, piece, target_height))
    return pieces


def _estimate_x_height(
    mask: np.ndarray, bbox: tuple[int, int, int, int], baseline: float
) -> float:
    """Estimate x-height from the core ink band above the baseline.

    Connected cursive forms one tall component, so component heights alone are
    unreliable. The fallback walks up from the baseline until row density drops
    out of the core band. The result is a style normalization scale, not a
    claim of glyph identity.
    """
    x, y, w, h = bbox
    crop = mask[y : y + h, x : x + w]
    boxes = _component_boxes(crop)
    heights = [bh for (_bx, _by, bw, bh) in boxes if bh > 3 and bw >= 2]
    comp_est: float | None = None
    if len(heights) >= 3:
        arr = np.array(heights, dtype=np.float64)
        core = arr[(arr > 0.16 * h) & (arr < 0.7 * h)]
        if len(core) >= 2:
            comp_est = float(np.percentile(core, 55))

    projection = (crop > 0).sum(axis=1).astype(np.float64)
    if projection.sum() <= 0:
        return max(8.0, 0.45 * h)
    smooth = np.convolve(projection, np.ones(3) / 3, mode="same")
    base_row = int(np.clip(round(baseline - y), 2, h - 1))
    max_density = float(smooth[: base_row + 1].max()) or 1.0
    # Walk upward from the baseline while rows still carry core-letter ink.
    last_dense = base_row
    quiet = 0
    for row in range(base_row - 1, -1, -1):
        if smooth[row] >= 0.20 * max_density:
            last_dense = row
            quiet = 0
        else:
            quiet += 1
            if quiet >= 2:
                break
    band_est = float(base_row - last_dense)
    # Large connected components (cursive) make the band estimate the most
    # trustworthy signal; otherwise combine with component heights.
    largest_area = max(
        (bw * bh for (_bx, _by, bw, bh) in boxes), default=0
    )
    ink_area = float((crop > 0).sum()) or 1.0
    cursive = largest_area > 0.5 * ink_area
    if cursive:
        estimate = band_est
    elif comp_est is not None:
        estimate = 0.65 * comp_est + 0.35 * band_est
    else:
        estimate = band_est
    return float(np.clip(estimate, 0.22 * h, 0.62 * h))


def _estimate_baseline(mask: np.ndarray, bbox: tuple[int, int, int, int]) -> float:
    x, y, w, h = bbox
    crop = mask[y : y + h, x : x + w]
    projection = (crop > 0).sum(axis=1).astype(np.float64)
    if projection.sum() == 0:
        return float(y + h * 0.8)
    # Ignore rows dominated by an underline or ruled line: their ink is one
    # very long horizontal run and would otherwise pull the baseline down.
    for row in range(h):
        cols = np.nonzero(crop[row])[0]
        if len(cols) == 0:
            continue
        if len(cols) > 0.35 * w:
            breaks = np.nonzero(np.diff(cols) > 1)[0]
            starts = np.concatenate([[0], breaks + 1])
            ends = np.concatenate([breaks, [len(cols) - 1]])
            longest = int((cols[ends] - cols[starts] + 1).max())
            if longest > 0.45 * w:
                projection[row] = 0.0
    smooth = np.convolve(projection, np.ones(3) / 3, mode="same")
    lo = int(h * 0.35)
    hi = max(lo + 1, int(h * 0.92))
    baseline_row = lo + int(np.argmax(smooth[lo:hi]))
    return float(y + baseline_row)


def detect_lines(mask: np.ndarray, sensitivity: float = 0.5) -> list[LineBox]:
    """Detect handwriting lines as horizontally connected ink regions."""
    h, w = mask.shape
    if not mask.any():
        return []
    kernel_w = max(9, int(w * (0.018 + 0.012 * min(max(sensitivity, 0.0), 1.0))))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_w, 3))
    connected = cv2.dilate(mask, kernel, iterations=1)
    connected = cv2.morphologyEx(connected, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))

    boxes = [
        box
        for box in _component_boxes(connected)
        if box[3] >= max(4, int(h * 0.006))
        and box[2] >= max(6, int(w * 0.004))
        and not (box[2] > 0.94 * w and box[3] < 0.01 * h)
    ]
    boxes = _merge_row_fragments(boxes)
    if not boxes:
        return []
    median_h = float(np.median([b[3] for b in boxes]))
    split: list[tuple[int, int, int, int]] = []
    for box in boxes:
        split.extend(_split_tall_line(mask, box, median_h))

    lines: list[LineBox] = []
    for x, y, bw, bh in split:
        # Tighten to actual ink before estimating baseline.
        crop = mask[y : y + bh, x : x + bw]
        ys, xs = np.nonzero(crop)
        if len(xs) < 8:
            continue
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        tight = (x + x0, y + y0, max(1, x1 - x0), max(1, y1 - y0))
        baseline = _estimate_baseline(mask, tight)
        x_height = _estimate_x_height(mask, tight, baseline)
        lines.append(
            LineBox(
                bbox=tight,
                baseline=baseline,
                x_height=max(8.0, x_height),
                words=detect_words(mask, tight, max(8.0, x_height)),
            )
        )

    # Reading order: row band first, then horizontal position.
    lines.sort(key=lambda line: (round(line.bbox[1] / max(12.0, line.x_height)), line.bbox[0]))
    for line in lines:
        for word in line.words:
            word.source = "none"
    return lines


def detect_words(
    mask: np.ndarray, bbox: tuple[int, int, int, int], x_height: float
) -> list[WordBox]:
    """Split a line into words using gaps relative to the learned x-height."""
    x, y, w, h = bbox
    pad = 2
    x0 = max(0, x - pad)
    y0 = max(0, y - pad)
    crop = mask[y0 : min(mask.shape[0], y + h + pad), x0 : min(mask.shape[1], x + w + pad)]
    if not crop.any():
        return []
    gap_px = max(2, int(x_height * 0.55))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (gap_px, 3))
    grouped = cv2.dilate(crop, kernel, iterations=1)
    boxes = [
        b
        for b in _component_boxes(grouped)
        if b[2] >= 2 and b[3] >= 3
    ]
    boxes.sort(key=lambda b: b[0])
    words: list[WordBox] = []
    for bx, by, bw, bh in boxes:
        # Tighten inside the grouped box.
        sub = crop[by : by + bh, bx : bx + bw]
        ys, xs = np.nonzero(sub)
        if len(xs) < 4:
            continue
        tx, ty = int(xs.min()), int(ys.min())
        tw, th = int(xs.max()) - tx + 1, int(ys.max()) - ty + 1
        # Drop isolated dots/noise; they are re-attached to nearby words later.
        if th < 0.12 * x_height and tw < 0.2 * x_height:
            continue
        words.append(WordBox(bbox=(x0 + bx + tx, y0 + by + ty, tw, th)))
    return _merge_tiny_fragments(words, x_height)


def _merge_tiny_fragments(words: list[WordBox], x_height: float) -> list[WordBox]:
    if not words:
        return words
    merged: list[WordBox] = []
    for word in words:
        if merged:
            prev = merged[-1]
            gap = word.bbox[0] - (prev.bbox[0] + prev.bbox[2])
            same_row = abs(
                (word.bbox[1] + word.bbox[3] / 2) - (prev.bbox[1] + prev.bbox[3] / 2)
            ) < 0.6 * x_height
            if gap < 0.12 * x_height and same_row:
                px, py, pw, ph = prev.bbox
                wx, wy, ww, wh = word.bbox
                nx, ny = min(px, wx), min(py, wy)
                nx2, ny2 = max(px + pw, wx + ww), max(py + ph, wy + wh)
                prev.bbox = (nx, ny, nx2 - nx, ny2 - ny)
                continue
        merged.append(word)
    return merged


def _snap_to_valley(projection: np.ndarray, target: int, radius: int) -> int:
    lo = max(0, target - radius)
    hi = min(len(projection), target + radius + 1)
    if hi <= lo:
        return target
    return lo + int(np.argmin(projection[lo:hi]))


def segment_word_chars(
    word_mask: np.ndarray,
    label: str,
    x_height: float,
    *,
    min_quality: float = 0.42,
) -> list[dict[str, Any]]:
    """Partition a labelled word into character crops using width priors.

    This is a *proposal* stage. Each crop carries a quality score derived from
    ink touching its left/right cut edges; low-quality crops are discarded so
    connected cursive does not pollute the character bank with wrong labels.
    """
    label = label.strip()
    if not label or not word_mask.any() or len(label) > 24:
        return []
    h, w = word_mask.shape
    if w < len(label) * 3 or h < 6:
        return []

    priors = np.array([max(0.08, char_width_prior(ch)) for ch in label], dtype=np.float64)
    total_prior = float(priors.sum()) or 1.0
    expected = priors / total_prior * max(1.0, w - 2)
    projection = (word_mask > 0).sum(axis=0).astype(np.float64)
    max_ink = float(projection.max()) or 1.0

    # Dynamic program over cut positions; cost balances expected width and
    # avoiding cuts through dense ink (projection peaks).
    n = len(label)
    inf = 1e12
    dp = np.full((n + 1, w + 1), inf, dtype=np.float64)
    prev = np.full((n + 1, w + 1), -1, dtype=np.int32)
    dp[0, 0] = 0.0
    cum = np.concatenate([[0.0], np.cumsum(expected)])
    for k in range(1, n + 1):
        exp_w = max(2.0, cum[k] - cum[k - 1])
        sigma = max(2.0, exp_w * 0.42)
        for j in range(1, w + 1):
            # Only search a window around the expected boundary.
            lo = max(k - 1, int(cum[k - 1] - 2.5 * exp_w))
            hi = min(j - 1, int(cum[k - 1] + 2.5 * exp_w))
            lo = max(lo, 0)
            if hi < lo:
                continue
            best_cost = inf
            best_i = -1
            for i in range(lo, hi + 1):
                if dp[k - 1, i] >= inf:
                    continue
                seg_w = j - i
                if seg_w < 2:
                    continue
                cut_penalty = 1.4 * (projection[min(i, w - 1)] / max_ink)
                end_penalty = 1.4 * (projection[min(j, w - 1)] / max_ink) if j < w else 0.0
                cost = (
                    dp[k - 1, i]
                    + ((seg_w - exp_w) ** 2) / (2 * sigma * sigma)
                    + cut_penalty
                    + end_penalty
                )
                if cost < best_cost:
                    best_cost = cost
                    best_i = i
            dp[k, j] = best_cost
            prev[k, j] = best_i

    if dp[n, w] >= inf:
        return []
    boundaries = [w]
    j = w
    for k in range(n, 0, -1):
        j = int(prev[k, j])
        if j < 0:
            return []
        boundaries.append(j)
    boundaries = list(reversed(boundaries))

    # Snap interior boundaries to local projection minima.
    snapped = [0]
    for k in range(1, n):
        radius = max(2, int(expected[k] * 0.18))
        snapped.append(_snap_to_valley(projection, boundaries[k], radius))
    snapped.append(w)
    for k in range(1, len(snapped)):
        snapped[k] = max(snapped[k], snapped[k - 1] + 1)
    snapped[-1] = w

    results: list[dict[str, Any]] = []
    for idx, ch in enumerate(label):
        left, right = snapped[idx], snapped[idx + 1]
        sub = word_mask[:, left:right]
        if not sub.any():
            continue
        ys, xs = np.nonzero(sub)
        tx, ty = int(xs.min()), int(ys.min())
        tw, th = int(xs.max()) - tx + 1, int(ys.max()) - ty + 1
        if tw < 2 or th < 3:
            continue
        edge_cols = [left, max(left, right - 1)]
        edge_ink = max(
            (word_mask[:, col] > 0).sum() / max(1, h) for col in edge_cols if col < w
        )
        width_error = abs((right - left) - expected[idx]) / max(4.0, expected[idx])
        quality = 1.0 - 0.55 * min(1.0, edge_ink * 2.2) - 0.25 * min(1.0, width_error)
        quality = float(np.clip(quality, 0.0, 1.0))
        if quality < min_quality:
            continue
        if th > 3.2 * x_height or tw > 2.6 * x_height:
            continue
        results.append(
            {
                "char": ch,
                "bbox": (left + tx, ty, tw, th),
                "quality": round(quality, 3),
                "edge_ink": round(float(edge_ink), 3),
            }
        )
    return results
