"""Collect real word images from processed reference pages."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from app.ml.charset import normalize_label
from app.ml.images import normalize_with_geometry


@dataclass
class RealWord:
    key: str  # "<page_id>:<wid>"
    page_id: str
    document_id: str
    page_index: int
    line_index: int
    word_index: int
    wid: int
    bbox: tuple[int, int, int, int]
    baseline: float
    x_height: float
    image: np.ndarray  # uint8 [40, W]
    geometry: dict[str, float]
    label: str = ""
    label_source: str = "none"  # manual | ocr | none
    extra: dict[str, Any] = field(default_factory=dict)


def usable_pages(pages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        page
        for page in pages
        if page.get("include", True)
        and page.get("status") == "processed"
        and page.get("words_relpath")
        and page.get("lines")
    ]


def is_word_candidate(word: dict[str, Any], line_xh: float, text_height: float = 0.0) -> bool:
    x, y, w, h = word["bbox"]
    xh = max(4.0, float(word.get("x_height") or line_xh))
    if w < 0.45 * xh and h < 0.9 * xh:
        return False  # dots, commas, specks
    if text_height and h < 0.55 * text_height and w < 1.5 * text_height:
        return False  # small fragments that would be blown up to full size
    # Drawings, brackets spanning lines and scribbles are not words.
    return not (w > 32 * xh or h > 5.0 * xh)


def load_word_map(root: Path, page: dict[str, Any]) -> np.ndarray | None:
    path = root / page["words_relpath"]
    word_map = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    return word_map


def word_ink(word_map: np.ndarray, word: dict[str, Any]) -> np.ndarray:
    x, y, w, h = (int(v) for v in word["bbox"])
    region = word_map[y : y + h, x : x + w]
    return (region == int(word["wid"]) + 1).astype(np.uint8) * 255


def iter_page_words(
    root: Path, page: dict[str, Any]
) -> Iterator[tuple[dict[str, Any], int, int, np.ndarray]]:
    """Yield (word_record, line_index, word_index, binary_crop) for a page."""
    word_map = load_word_map(root, page)
    if word_map is None:
        return
    text_height = float(page.get("text_height") or 0.0)
    for li, line in enumerate(page.get("lines") or []):
        if line.get("excluded"):
            continue  # the user dropped this line
        line_xh = float(line.get("x_height") or 20)
        for wi, word in enumerate(line.get("words") or []):
            if word.get("excluded"):
                continue
            if "wid" not in word or not is_word_candidate(word, line_xh, text_height):
                continue
            crop = word_ink(word_map, word)
            if not crop.any() or not looks_like_writing(crop):
                continue
            yield word, li, wi, crop


def looks_like_writing(crop: np.ndarray) -> bool:
    """Reject solid blobs (scribbled-out words, logos) and hairline noise."""
    ys, xs = np.nonzero(crop)
    if len(xs) < 12:
        return False
    box = (ys.max() - ys.min() + 1) * (xs.max() - xs.min() + 1)
    density = len(xs) / float(box)
    if density > 0.48:
        return False
    # Thick filled shapes have a large distance-to-background at their core.
    dist = cv2.distanceTransform((crop > 0).astype(np.uint8), cv2.DIST_L2, 3)
    stroke = float(np.median(dist[dist > 0])) * 2
    return float(dist.max()) <= max(4.0, 3.2 * stroke)


def collect_words(
    root: Path,
    pages: list[dict[str, Any]],
    *,
    progress=None,
) -> list[RealWord]:
    words: list[RealWord] = []
    pages = usable_pages(pages)
    for n, page in enumerate(pages):
        for word, li, wi, crop in iter_page_words(root, page):
            normalized = normalize_with_geometry(crop)
            if normalized is None:
                continue
            image, geometry = normalized
            label = ""
            source = "none"
            if word.get("source") == "manual" and word.get("text"):
                label, source = normalize_label(word["text"]), "manual"
            elif word.get("source") == "ocr" and word.get("text"):
                label, source = normalize_label(word["text"]), "ocr"
            words.append(
                RealWord(
                    key=f"{page['id']}:{word['wid']}",
                    page_id=page["id"],
                    document_id=page.get("document_id", ""),
                    page_index=int(page.get("page_index", 0)),
                    line_index=li,
                    word_index=wi,
                    wid=int(word["wid"]),
                    bbox=tuple(int(v) for v in word["bbox"]),
                    baseline=float(word.get("baseline") or 0.0),
                    x_height=float(word.get("x_height") or 20.0),
                    image=(image * 255).astype(np.uint8),
                    geometry=geometry,
                    label=label,
                    label_source=source,
                )
            )
        if progress:
            progress((n + 1) / max(1, len(pages)))
    return words
