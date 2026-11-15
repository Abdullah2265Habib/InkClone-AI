"""Generic fallback glyphs for characters absent from a profile.

The fallback is deliberately *not* presented as the writer's letterform. It
rasterizes OpenCV's public-domain Hershey Simplex skeleton, applies the learned
slant and stroke thickness, then vectorizes the result. Every use is counted
and reported in the generated document warnings.
"""

from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np

from app.handwriting.widths import char_width_prior
from app.pdf_processing.vectorize import VectorShape, mask_to_shape

_FONT = cv2.FONT_HERSHEY_SIMPLEX
_FONT_SCALE = 4.0
_BASELINE = 190
_CANVAS = 280


@lru_cache(maxsize=8)
def _reference_x_height() -> float:
    mask = _render_character_mask("o", 1, 0.0)
    ys, _xs = np.nonzero(mask)
    return float(max(8, ys.max() - ys.min() + 1)) if len(ys) else 45.0


def _render_character_mask(char: str, thickness: int, slant_deg: float) -> np.ndarray:
    canvas = np.full((_CANVAS, _CANVAS), 255, dtype=np.uint8)
    try:
        cv2.putText(
            canvas,
            char,
            (40, _BASELINE),
            _FONT,
            _FONT_SCALE,
            0,
            max(1, thickness),
            cv2.LINE_AA,
        )
    except Exception:
        return np.zeros_like(canvas)
    ink = (canvas < 200).astype(np.uint8) * 255
    if not ink.any():
        return ink
    if abs(slant_deg) > 0.1:
        k = np.tan(np.deg2rad(float(np.clip(slant_deg, -30, 30))))
        matrix = np.array(
            [[1.0, -k, k * _BASELINE], [0.0, 1.0, 0.0]], dtype=np.float64
        )
        ink = cv2.warpAffine(
            ink,
            matrix,
            (_CANVAS, _CANVAS),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
    return ink


@lru_cache(maxsize=512)
def fallback_glyph(char: str, slant_deg: float, stroke_width_xh: float) -> VectorShape | None:
    """Return a normalized fallback outline for one printable character."""
    if len(char) != 1 or char.isspace():
        return None
    xh = _reference_x_height()
    thickness = int(round(max(1.0, stroke_width_xh * xh)))
    mask = _render_character_mask(char, thickness, slant_deg)
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    crop = mask[y0:y1, x0:x1]
    shape = mask_to_shape(
        crop, baseline_y=float(_BASELINE - y0), x_height=xh
    )
    if shape is None:
        return None
    # Keep fallback advances in a plausible range for the character class.
    minimum = 0.35 if char in ".,;:'\"!|" else 0.42
    if shape.width < minimum:
        # Re-vectorize with a transparent one-pixel pad would not widen ink;
        # instead widen the advance in the layout, leaving the ink truthful.
        pass
    return shape


def fallback_advance(char: str, shape: VectorShape | None, spacing: float) -> float:
    if shape is None:
        return max(0.35, char_width_prior(char) * 0.8)
    return max(shape.width + spacing, 0.18)
