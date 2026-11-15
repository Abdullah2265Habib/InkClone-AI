"""Style measurement from observed handwriting.

These measurements are descriptive statistics of the supplied samples. They
are used to shape fallback glyphs and layout, not presented as a trained
identity model.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import asdict, dataclass
from typing import Any

import cv2
import numpy as np


@dataclass
class StyleMetrics:
    slant_deg: float = 6.0
    stroke_width_xh: float = 0.12
    x_height_px: float = 30.0
    line_spacing_xh: float = 3.0
    char_spacing_xh: float = 0.10
    word_spacing_xh: float = 0.65
    baseline_jitter_xh: float = 0.06
    size_variation: float = 0.12
    aspect_ratio: float = 0.75
    ascender_xh: float = 1.35
    descender_xh: float = 0.55
    ink_color: str = "#1f3a6e"
    ink_darkness: float = 60.0
    analyzed_lines: int = 0
    analyzed_words: int = 0
    source_pages: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            key: round(value, 4) if isinstance(value, float) else value
            for key, value in asdict(self).items()
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> StyleMetrics:
        if not data:
            return cls()
        allowed = {field for field in cls.__dataclass_fields__}
        return cls(**{key: value for key, value in data.items() if key in allowed})


def _median(values: Iterable[float], default: float) -> float:
    cleaned = [float(v) for v in values if np.isfinite(v)]
    return float(np.median(cleaned)) if cleaned else default


def _percentile(values: Iterable[float], q: float, default: float) -> float:
    cleaned = [float(v) for v in values if np.isfinite(v)]
    return float(np.percentile(cleaned, q)) if cleaned else default


def estimate_slant(mask: np.ndarray, baseline: float, x_height: float) -> float | None:
    """Estimate rightward lean by maximizing vertical stroke alignment."""
    if mask is None or not mask.any() or x_height <= 2:
        return None
    h, w = mask.shape
    scale = min(1.0, 110.0 / max(h, 1))
    if scale < 1.0:
        small = cv2.resize(
            mask,
            (max(1, int(w * scale)), max(1, int(h * scale))),
            interpolation=cv2.INTER_AREA,
        )
        baseline *= scale
    else:
        small = mask
    small = (small > 0).astype(np.uint8)
    base_row = float(np.clip(baseline, 1, small.shape[0] - 1))
    best_angle = 0.0
    best_score = -1.0
    for angle in np.arange(-28.0, 28.01, 2.0):
        k = np.tan(np.deg2rad(float(angle)))
        matrix = np.array(
            [[1.0, k, -k * base_row], [0.0, 1.0, 0.0]], dtype=np.float64
        )
        sheared = cv2.warpAffine(
            small,
            matrix,
            (small.shape[1] + int(abs(k) * small.shape[0]) + 2, small.shape[0]),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        projection = sheared.sum(axis=0, dtype=np.float64)
        if projection.sum() <= 0:
            continue
        score = float(np.var(projection) / max(1.0, projection.mean()))
        if score > best_score:
            best_score = score
            best_angle = float(angle)
    return best_angle


def estimate_stroke_width(mask: np.ndarray, x_height: float) -> float | None:
    """Median stroke thickness via skeleton distance transform, in xh units."""
    if mask is None or not mask.any() or x_height <= 2:
        return None
    binary = (mask > 0).astype(np.uint8)
    try:
        from skimage.morphology import skeletonize

        skeleton = skeletonize(binary.astype(bool))
    except Exception:  # pragma: no cover - optional dependency guard
        return None
    if not skeleton.any():
        return None
    distance = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
    values = distance[skeleton]
    values = values[values > 0]
    if len(values) < 10:
        return None
    width_px = float(np.median(values)) * 2.0
    return width_px / x_height


def measure_style(
    *,
    slant_samples: list[float],
    stroke_samples: list[float],
    x_heights: list[float],
    line_spacings: list[float],
    char_spacings: list[float],
    word_spacings: list[float],
    baseline_jitters: list[float],
    char_widths: list[float],
    char_heights: list[float],
    char_sizes: list[tuple[float, float]],
    ascenders: list[float],
    descenders: list[float],
    ink_colors: list[tuple[int, int, int]],
    ink_darkness: list[float],
    analyzed_lines: int,
    analyzed_words: int,
    source_pages: int,
) -> StyleMetrics:
    """Aggregate per-page observations into stable profile metrics."""
    slant = _median(slant_samples, 5.0)
    stroke = _median(stroke_samples, 0.12)
    xh = _median(x_heights, 30.0)
    char_spacing = _median(char_spacings, 0.10)
    paired = [(w, h) for w, h in char_sizes if 0.1 < w < 2.5 and 0.2 < h < 2.5]
    aspect = _median([w / h for w, h in paired], 0.75)
    heights = [h for h in char_heights if 0.2 < h < 2.5]
    if heights:
        size_variation = float(np.std(heights) / max(0.01, float(np.mean(heights))))
    else:
        size_variation = 0.12

    color = (31, 58, 110)
    if ink_colors:
        arr = np.array(ink_colors, dtype=np.float64)
        median = np.median(arr, axis=0)
        color = (int(median[0]), int(median[1]), int(median[2]))

    return StyleMetrics(
        slant_deg=float(np.clip(slant, -25, 30)),
        stroke_width_xh=float(np.clip(stroke, 0.03, 0.35)),
        x_height_px=float(np.clip(xh, 8, 200)),
        line_spacing_xh=float(np.clip(_median(line_spacings, 3.0), 1.8, 5.5)),
        char_spacing_xh=float(np.clip(char_spacing, -0.18, 0.65)),
        word_spacing_xh=float(np.clip(_median(word_spacings, 0.65), 0.25, 2.5)),
        baseline_jitter_xh=float(np.clip(_median(baseline_jitters, 0.06), 0.0, 0.45)),
        size_variation=float(np.clip(size_variation, 0.0, 0.6)),
        aspect_ratio=float(np.clip(aspect, 0.35, 1.6)),
        ascender_xh=float(np.clip(_percentile(ascenders, 75, 1.35), 0.8, 2.6)),
        descender_xh=float(np.clip(_percentile(descenders, 75, 0.55), 0.0, 1.5)),
        ink_color=f"#{color[0]:02x}{color[1]:02x}{color[2]:02x}",
        ink_darkness=float(np.clip(_median(ink_darkness, 60.0), 0, 255)),
        analyzed_lines=analyzed_lines,
        analyzed_words=analyzed_words,
        source_pages=source_pages,
    )
