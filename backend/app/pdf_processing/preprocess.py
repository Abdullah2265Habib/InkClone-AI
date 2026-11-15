"""Image preprocessing for handwriting analysis.

The pipeline is deliberately conservative: ink must survive thresholding even
when scans contain shadows, colored pen strokes, or ruled paper. All steps are
deterministic and inspectable so failures can be diagnosed from stored masks.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from app.pdf_processing.layout import hysteresis_filter


@dataclass
class PreprocessResult:
    mask: np.ndarray
    gray: np.ndarray
    skew_degrees: float
    ink_ratio: float
    quality: dict[str, float | str | bool] = field(default_factory=dict)
    ink_rgb: tuple[int, int, int] = (31, 58, 110)
    blank: bool = False


def _illumination_normalize(gray: np.ndarray) -> np.ndarray:
    """Flatten scanner shadows and page gradients without erasing thin strokes."""
    h, w = gray.shape
    kernel = max(15, int(min(h, w) * 0.035)) | 1
    background = cv2.morphologyEx(
        gray, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel, kernel))
    )
    background = cv2.GaussianBlur(background, (0, 0), sigmaX=max(3, kernel / 6))
    normalized = cv2.divide(gray, np.maximum(background, 1), scale=255)
    return normalized


def _estimate_skew(mask: np.ndarray, max_angle: float) -> float:
    """Estimate page skew by maximizing horizontal projection sharpness.

    Handwriting has strong horizontal baselines; rotating the ink so those
    baselines collapse into narrow rows maximizes the projection variance.
    """
    if max_angle <= 0:
        return 0.0
    small = mask
    scale = 1.0
    max_dim = max(mask.shape)
    if max_dim > 900:
        scale = 900 / max_dim
        small = cv2.resize(mask, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    h, w = small.shape
    center = (w / 2, h / 2)
    best_angle = 0.0
    best_score = -1.0
    for angle in np.arange(-max_angle, max_angle + 0.001, 0.5):
        matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(
            small,
            matrix,
            (w, h),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        projection = rotated.sum(axis=1, dtype=np.float64)
        score = float(np.var(projection))
        if score > best_score:
            best_score = score
            best_angle = float(angle)
    return best_angle


def _remove_border_artifacts(mask: np.ndarray) -> np.ndarray:
    """Remove scan borders and dust while keeping handwriting near page edges."""
    h, w = mask.shape
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if count <= 1:
        return mask
    cleaned = mask.copy()
    page_area = float(h * w)
    for idx in range(1, count):
        x, y, cw, ch, area = stats[idx]
        touches_edge = x <= 1 or y <= 1 or x + cw >= w - 1 or y + ch >= h - 1
        # Long thin border rules, ruled paper, underlines and scanner edges.
        is_rule = (cw > 0.6 * w and ch < 0.015 * h) or (ch > 0.6 * h and cw < 0.015 * w)
        is_underline = (
            cw >= max(20, 0.03 * w)
            and ch <= max(3, 0.008 * h)
            and cw / max(1, ch) >= 9
        )
        is_speck = area < max(6, page_area * 1e-6)
        if is_speck or is_underline or (touches_edge and is_rule):
            cleaned[labels == idx] = 0
    return cleaned


def preprocess_page(
    gray: np.ndarray,
    rgb: np.ndarray | None = None,
    *,
    deskew_max_degrees: float = 7.0,
) -> PreprocessResult:
    """Convert a rendered page into a clean binary ink mask.

    Steps: illumination flattening -> adaptive threshold -> speck/border cleanup
    -> skew correction. Returns quality metrics used to warn users about scans
    that are unlikely to produce good samples.
    """
    if gray.ndim != 2:
        raise ValueError("preprocess_page expects a 2D grayscale image")

    normalized = _illumination_normalize(gray)
    # Light denoise preserves thin pen strokes better than median blur.
    denoised = cv2.GaussianBlur(normalized, (3, 3), 0)

    block = max(21, (min(gray.shape) // 40) | 1)
    binary = cv2.adaptiveThreshold(
        denoised,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        block,
        12,
    )
    # Also accept globally dark pixels (faint but clearly ink).
    _, global_mask = cv2.threshold(denoised, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    ink = cv2.bitwise_or(binary, global_mask)
    ink = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    ink = _remove_border_artifacts(ink)
    # Drop show-through from the back of the sheet and faint paper texture:
    # real strokes always contain some clearly dark pixels.
    ink = hysteresis_filter(ink, denoised)

    ink_ratio = float(np.count_nonzero(ink)) / float(ink.size)
    blank = ink_ratio < 0.0002

    skew = _estimate_skew(ink, deskew_max_degrees) if not blank else 0.0
    if abs(skew) >= 0.4:
        h, w = ink.shape
        matrix = cv2.getRotationMatrix2D((w / 2, h / 2), skew, 1.0)
        ink = cv2.warpAffine(
            ink,
            matrix,
            (w, h),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        normalized = cv2.warpAffine(
            normalized,
            matrix,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )

    # Estimate the dominant ink colour from the strongest ink pixels.
    ink_rgb = (31, 58, 110)
    if rgb is not None and rgb.ndim == 3 and np.count_nonzero(ink) > 50:
        ys, xs = np.nonzero(ink)
        samples = rgb[ys, xs].astype(np.int16)
        dark = samples[samples.mean(axis=1) < np.percentile(samples.mean(axis=1), 40)]
        if len(dark) > 10:
            median = np.median(dark, axis=0).astype(int)
            ink_rgb = (int(median[0]), int(median[1]), int(median[2]))

    sharpness = float(cv2.Laplacian(normalized, cv2.CV_64F).var())
    contrast = float(np.percentile(normalized, 95) - np.percentile(normalized, 5))
    quality: dict[str, float | str | bool] = {
        "ink_ratio": round(ink_ratio, 5),
        "sharpness": round(sharpness, 1),
        "contrast": round(contrast, 1),
        "skew_degrees": round(skew, 2),
        "blank": blank,
        "low_contrast": contrast < 90,
        "blurry": sharpness < 40,
    }

    return PreprocessResult(
        mask=ink,
        gray=normalized,
        skew_degrees=skew,
        ink_ratio=ink_ratio,
        quality=quality,
        ink_rgb=ink_rgb,
        blank=blank,
    )
