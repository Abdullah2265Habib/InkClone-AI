"""Word-image normalization shared by synthetic and real samples.

Both sources go through the exact same path – binary ink crop (ink=255) →
tight crop → resize to a fixed height → float image with ink≈1 – so the
model sees one consistent domain.
"""

from __future__ import annotations

import cv2
import numpy as np

INPUT_HEIGHT = 40
MAX_WIDTH = 640
MIN_WIDTH = 16
WIDTH_STRIDE = 4  # total horizontal downsampling of the CNN


def tight_crop(ink: np.ndarray) -> np.ndarray | None:
    ys, xs = np.nonzero(ink > 32)
    if len(xs) == 0:
        return None
    return ink[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]


def normalize_ink(ink: np.ndarray, *, pad_x: int = 4, pad_y: int = 3) -> np.ndarray | None:
    """Binary/grey ink crop (ink bright) → float32 [INPUT_HEIGHT, W] in [0, 1]."""
    if ink.ndim == 3:
        ink = cv2.cvtColor(ink, cv2.COLOR_BGR2GRAY)
    crop = tight_crop(ink)
    if crop is None:
        return None
    h, w = crop.shape
    target_h = INPUT_HEIGHT - 2 * pad_y
    scale = target_h / max(1, h)
    new_w = max(1, int(round(w * scale)))
    max_inner = MAX_WIDTH - 2 * pad_x
    if new_w > max_inner:
        new_w = max_inner
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    resized = cv2.resize(crop, (new_w, target_h), interpolation=interp)
    out_w = max(MIN_WIDTH, new_w + 2 * pad_x)
    out_w = int(np.ceil(out_w / WIDTH_STRIDE) * WIDTH_STRIDE)
    canvas = np.zeros((INPUT_HEIGHT, out_w), dtype=np.float32)
    canvas[pad_y : pad_y + target_h, pad_x : pad_x + new_w] = resized.astype(np.float32) / 255.0
    return canvas


def normalize_with_geometry(
    ink: np.ndarray, *, pad_x: int = 4, pad_y: int = 3
) -> tuple[np.ndarray, dict[str, float]] | None:
    """Like :func:`normalize_ink` but also returns the mapping back to ``ink``.

    ``x_in = ox + (x_norm - pad_x) / sx`` maps a normalized column to a column
    of the original crop.
    """
    ys, xs = np.nonzero(ink > 32)
    if len(xs) == 0:
        return None
    image = normalize_ink(ink, pad_x=pad_x, pad_y=pad_y)
    if image is None:
        return None
    w = int(xs.max() - xs.min() + 1)
    h = int(ys.max() - ys.min() + 1)
    target_h = INPUT_HEIGHT - 2 * pad_y
    new_w = min(max(1, int(round(w * target_h / max(1, h)))), MAX_WIDTH - 2 * pad_x)
    geometry = {
        "ox": float(xs.min()),
        "oy": float(ys.min()),
        "sx": new_w / float(max(1, w)),
        "sy": target_h / float(max(1, h)),
        "pad_x": float(pad_x),
    }
    return image, geometry


def frames_to_crop_x(frame: float, geometry: dict[str, float]) -> float:
    x_norm = frame * WIDTH_STRIDE
    return geometry["ox"] + (x_norm - geometry["pad_x"]) / geometry["sx"]


def collate(images: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Pad a list of [H, W] images into a batch [B, 1, H, Wmax] + widths."""
    widths = np.array([img.shape[1] for img in images], dtype=np.int64)
    max_w = int(widths.max()) if len(widths) else MIN_WIDTH
    batch = np.zeros((len(images), 1, INPUT_HEIGHT, max_w), dtype=np.float32)
    for i, img in enumerate(images):
        batch[i, 0, :, : img.shape[1]] = img
    return batch, widths
