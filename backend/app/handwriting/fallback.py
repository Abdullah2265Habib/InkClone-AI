"""Fallback glyphs for characters absent from a profile.

Preferred source is the locally installed *Palace Script* font (the writer's
hand resembles it): the glyph is re-slanted from Palace Script's strong
italic to the writer's measured slant, thinned to a skeleton and re-inked at
the writer's stroke width, then vectorized. If the font is not installed,
OpenCV's public-domain Hershey Simplex font is used instead. Every use is
counted and reported in the generated document warnings.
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


_PALACE_SIZE = 200
_PALACE_CANVAS = (520, 640)  # h, w
_PALACE_BASELINE = 360


@lru_cache(maxsize=1)
def _palace_font():
    try:
        from PIL import ImageFont

        from app.ml.synth import discover_fonts

        for spec in discover_fonts():
            if "palscri" in spec.path.lower():
                return ImageFont.truetype(spec.path, _PALACE_SIZE)
    except Exception:  # pragma: no cover - font/PIL availability
        return None
    return None


def _palace_mask(text: str) -> np.ndarray | None:
    font = _palace_font()
    if font is None:
        return None
    from PIL import Image, ImageDraw

    h, w = _PALACE_CANVAS
    image = Image.new("L", (w, h), 0)
    ImageDraw.Draw(image).text((120, _PALACE_BASELINE), text, font=font, fill=255, anchor="ls")
    return (np.asarray(image) > 110).astype(np.uint8) * 255


@lru_cache(maxsize=1)
def _palace_metrics() -> tuple[float, float] | None:
    """(x_height_px, slant_deg) of Palace Script at the render size."""
    mask = _palace_mask("x")
    if mask is None:
        return None
    ys, _ = np.nonzero(mask)
    xh = float(ys.max() - ys.min() + 1) if len(ys) else 60.0
    from app.handwriting.style import estimate_slant

    sample = _palace_mask("nmuil")
    slant = estimate_slant(sample, float(_PALACE_BASELINE), xh) if sample is not None else None
    return xh, float(slant if slant is not None else 27.0)


def palace_glyph(char: str, slant_deg: float, stroke_width_xh: float) -> VectorShape | None:
    metrics = _palace_metrics()
    mask = _palace_mask(char)
    if metrics is None or mask is None or not mask.any():
        return None
    xh, font_slant = metrics
    # Shear from the font's italic angle to the writer's angle.
    k = np.tan(np.deg2rad(float(np.clip(slant_deg, -25, 30)))) - np.tan(np.deg2rad(font_slant))
    h, w = mask.shape
    matrix = np.array([[1.0, -k, k * _PALACE_BASELINE], [0.0, 1.0, 0.0]], dtype=np.float64)
    mask = cv2.warpAffine(mask, matrix, (w, h), flags=cv2.INTER_LINEAR, borderValue=0)
    mask = (mask > 110).astype(np.uint8) * 255
    from skimage.morphology import skeletonize

    skeleton = skeletonize(mask > 0).astype(np.uint8) * 255
    radius = max(1, int(round(0.5 * float(np.clip(stroke_width_xh, 0.05, 0.3)) * xh)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    inked = cv2.dilate(skeleton, kernel)
    ys, xs = np.nonzero(inked)
    if len(xs) == 0:
        return None
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    return mask_to_shape(inked[y0:y1, x0:x1], baseline_y=float(_PALACE_BASELINE - y0), x_height=xh)


def fallback_source() -> str:
    return "palace-script" if _palace_font() is not None else "hershey"


@lru_cache(maxsize=512)
def fallback_glyph(char: str, slant_deg: float, stroke_width_xh: float) -> VectorShape | None:
    """Return a normalized fallback outline for one printable character."""
    if len(char) != 1 or char.isspace():
        return None
    if char.isalnum() or char in "&?!":
        shape = palace_glyph(char, slant_deg, stroke_width_xh)
        if shape is not None:
            return shape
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
