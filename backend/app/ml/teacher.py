"""TrOCR "teacher" labels for a budgeted subset of clean text lines.

TrOCR is a large generic handwriting recognizer: ~4 s per line on a laptop
CPU and prone to inventing fluent text, so it is only used to *propose*
labels for some lines. Each proposed word label is later cross-checked by the
personal model and the lexicon before it is trained on. Results are cached
in the page records, so retraining from scratch never repeats this step.

Lines are cropped from the per-page word map, so neighbouring lines and
bleed-through never reach TrOCR.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from app.core.logging import get_logger

logger = get_logger(__name__)

TEACHER_VERSION = 1


def clean_line_image(word_map: np.ndarray, line: dict[str, Any], pad: int = 14) -> np.ndarray:
    ids = [
        int(w["wid"]) + 1
        for w in line.get("words") or []
        if "wid" in w and not w.get("excluded")
    ]
    x, y, w, h = (int(v) for v in line["bbox"])
    y0, x0 = max(0, y - pad), max(0, x - pad)
    region = word_map[y0 : y + h + pad, x0 : x + w + pad]
    ink = np.isin(region, ids)
    image = np.where(ink, 30, 255).astype(np.uint8)
    return cv2.GaussianBlur(image, (3, 3), 0)


def _line_score(line: dict[str, Any]) -> float:
    words = line.get("words") or []
    return len(words) + 0.001 * float(line["bbox"][2])


def label_pages(
    root: Path,
    pages: list[dict[str, Any]],
    *,
    engine,
    budget_lines: int,
    save_page: Callable[[dict[str, Any]], Any],
    progress: Callable[[float, str], None] | None = None,
) -> int:
    """Run the teacher on up to ``budget_lines`` new lines. Returns lines read."""
    from app.handwriting.builder import align_line_text

    todo = [p for p in pages if int(p.get("teacher_version") or 0) < TEACHER_VERSION]
    if not todo or budget_lines <= 0:
        return 0
    per_page = max(1, math.ceil(budget_lines / len(todo)))
    done = 0
    for n, page in enumerate(todo):
        if done >= budget_lines:
            break
        word_map = cv2.imread(str(root / page["words_relpath"]), cv2.IMREAD_UNCHANGED)
        if word_map is None:
            continue
        lines = page.get("lines") or []
        candidates = sorted(
            (
                line
                for line in lines
                if len(line.get("words") or []) >= 2
                and not line.get("excluded")
                and line.get("source") not in {"manual", "ocr"}
            ),
            key=_line_score,
            reverse=True,
        )[: min(per_page, budget_lines - done)]
        images = [clean_line_image(word_map, line) for line in candidates]
        results = engine.recognize_batch(images) if images else []
        for line, result in zip(candidates, results, strict=False):
            done += 1
            if result.error or not result.text:
                continue
            line["text"] = result.text
            line["confidence"] = round(float(result.confidence), 3)
            line["source"] = "ocr"
            for assignment in align_line_text(
                result.text, line["words"], float(line.get("x_height") or 20)
            ):
                if len(assignment["indices"]) != 1:
                    continue
                word = line["words"][assignment["indices"][0]]
                if word.get("source") == "manual":
                    continue
                word["text"] = assignment["token"]
                word["confidence"] = round(float(result.confidence) * assignment["factor"], 3)
                word["source"] = "ocr"
        page["teacher_version"] = TEACHER_VERSION
        save_page(page)
        if progress:
            progress(
                (n + 1) / len(todo),
                f"Teacher pass: {done}/{budget_lines} lines read (cached for future trainings)",
            )
    return done
