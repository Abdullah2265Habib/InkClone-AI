"""Convert ink masks into normalized vector outlines.

Every glyph stored in a handwriting profile is a true vector path: a list of
closed subpaths with holes, expressed in x-height units relative to the
baseline. SVG and PDF exporters both consume this representation, so exports
stay vector-sharp and do not embed the original scan.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

Point = tuple[float, float]


@dataclass
class VectorShape:
    subpaths: list[list[Point]]
    width: float
    height: float
    min_x: float
    min_y: float
    max_x: float
    max_y: float
    points: int

    def to_dict(self) -> dict:
        return {
            "subpaths": [[[round(x, 3), round(y, 3)] for x, y in path] for path in self.subpaths],
            "width": round(self.width, 3),
            "height": round(self.height, 3),
            "points": self.points,
        }


def _chaikin(points: np.ndarray, iterations: int = 1) -> np.ndarray:
    """Corner-cutting smoothing for pixel-stair-step contours."""
    pts = points.astype(np.float64)
    for _ in range(iterations):
        if len(pts) < 4:
            break
        closed = np.vstack([pts, pts[:1]])
        q = 0.75 * closed[:-1] + 0.25 * closed[1:]
        r = 0.25 * closed[:-1] + 0.75 * closed[1:]
        pts = np.empty((q.shape[0] * 2, 2), dtype=np.float64)
        pts[0::2] = q
        pts[1::2] = r
    return pts


def _signed_area(points: np.ndarray) -> float:
    if len(points) < 3:
        return 0.0
    x = points[:, 0]
    y = points[:, 1]
    return float(0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def mask_to_shape(
    mask: np.ndarray,
    *,
    baseline_y: float,
    x_height: float,
    max_points: int = 6000,
) -> VectorShape | None:
    """Vectorize a binary ink crop.

    Coordinates are normalized into x-height units relative to the crop's own
    left edge and the supplied baseline, which must be expressed in the crop's
    local pixel coordinates. Contours are oriented so outer boundaries and
    holes fill correctly in both SVG and PDF.
    """
    if x_height <= 0:
        raise ValueError("x_height must be positive")
    if mask.dtype != np.uint8:
        mask = mask.astype(np.uint8)
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if not contours or hierarchy is None:
        return None

    subpaths: list[list[Point]] = []
    total_points = 0
    for idx, contour in enumerate(contours):
        if len(contour) < 3:
            continue
        area = abs(cv2.contourArea(contour))
        if area < 1.0:
            continue
        approx = cv2.approxPolyDP(contour, 0.55, True).reshape(-1, 2)
        if len(approx) < 3:
            continue
        smooth = _chaikin(approx, iterations=1)
        # Drop the duplicated final point if any.
        if len(smooth) > 3 and np.allclose(smooth[0], smooth[-1]):
            smooth = smooth[:-1]
        if len(smooth) < 3:
            continue
        # Ensure outer contours and holes wind in opposite directions.
        parent = hierarchy[0][idx][3]
        signed = _signed_area(smooth)
        is_hole = parent != -1
        if (is_hole and signed > 0) or (not is_hole and signed < 0):
            smooth = smooth[::-1]
        normalized = [
            (float(px / x_height), float((py - baseline_y) / x_height))
            for px, py in smooth
        ]
        total_points += len(normalized)
        subpaths.append(normalized)
        if total_points > max_points:
            break

    if not subpaths:
        return None

    all_points = np.array([p for path in subpaths for p in path], dtype=np.float64)
    min_x, min_y = all_points.min(axis=0)
    max_x, max_y = all_points.max(axis=0)
    return VectorShape(
        subpaths=subpaths,
        width=float(max_x - min_x),
        height=float(max_y - min_y),
        min_x=float(min_x),
        min_y=float(min_y),
        max_x=float(max_x),
        max_y=float(max_y),
        points=total_points,
    )


def crop_from_bbox(
    mask: np.ndarray, bbox: tuple[int, int, int, int], pad: int = 0
) -> tuple[np.ndarray, int, int]:
    x, y, w, h = bbox
    h_img, w_img = mask.shape
    x0 = max(0, x - pad)
    y0 = max(0, y - pad)
    x1 = min(w_img, x + w + pad)
    y1 = min(h_img, y + h + pad)
    return mask[y0:y1, x0:x1], x0, y0


def tight_ink_bbox(
    mask: np.ndarray, bbox: tuple[int, int, int, int]
) -> tuple[int, int, int, int] | None:
    x, y, w, h = bbox
    h_img, w_img = mask.shape
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(w_img, x + w), min(h_img, y + h)
    crop = mask[y0:y1, x0:x1]
    ys, xs = np.nonzero(crop)
    if len(xs) == 0:
        return None
    return (
        x0 + int(xs.min()),
        y0 + int(ys.min()),
        int(xs.max()) - int(xs.min()) + 1,
        int(ys.max()) - int(ys.min()) + 1,
    )
