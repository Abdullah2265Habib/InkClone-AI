"""Re-run page layout from the stored ink mask, with user corrections.

Users can redraw a line's box, draw a missing line, or exclude lines/words
that are badly detected. Edits are stored on the page record:

* ``user_lines`` – boxes that are always treated as exactly one text line;
* ``excluded`` flags on lines and words – never used for training or letters.

Labels (typed text, teacher readings) and exclusions are carried over to the
new boxes by overlap, so re-running the layout never loses work.
"""

from __future__ import annotations

from typing import Any

import cv2

from app.context import AppContext
from app.core.errors import NotFoundError, ProcessingError, ValidationError
from app.pdf_processing.layout import LAYOUT_VERSION, analyze_layout
from app.store.local_store import utcnow_iso


def _iou(a: list[int], b: list[int]) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def _best(target: list[int], candidates: list[dict[str, Any]], threshold: float):
    best, best_iou = None, threshold
    for cand in candidates:
        score = _iou(target, cand["bbox"])
        if score >= best_iou:
            best, best_iou = cand, score
    return best


def relayout_page(ctx: AppContext, page: dict[str, Any]) -> dict[str, Any]:
    if page.get("status") != "processed" or not page.get("mask_relpath"):
        return page
    mask = cv2.imread(str(ctx.store.root / page["mask_relpath"]), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise ProcessingError("The page's ink mask is missing; re-add the PDF.")
    old_lines = page.get("lines") or []
    old_words = [w for line in old_lines for w in line.get("words") or []]
    lines, word_map, text_height = analyze_layout(mask, page.get("user_lines") or [])

    for line in lines:
        prev = _best(line["bbox"], old_lines, 0.5)
        if prev is not None:
            line["excluded"] = bool(prev.get("excluded"))
            if prev.get("source") in {"manual", "ocr"} and _iou(line["bbox"], prev["bbox"]) >= 0.8:
                line["text"] = prev.get("text", "")
                line["source"] = prev.get("source")
                line["confidence"] = prev.get("confidence", 0.0)
        for word in line["words"]:
            prev_word = _best(word["bbox"], old_words, 0.5)
            if prev_word is None:
                continue
            word["excluded"] = bool(prev_word.get("excluded"))
            if prev_word.get("source") in {"manual", "ocr"} and prev_word.get("text"):
                word["text"] = prev_word["text"]
                word["source"] = prev_word["source"]
                word["confidence"] = prev_word.get("confidence", 0.0)

    words_rel = page.get("words_relpath")
    if not words_rel:
        words_rel = page["mask_relpath"].replace("_mask.png", "_words.png")
    if not cv2.imwrite(str(ctx.store.root / words_rel), word_map):
        raise ProcessingError("The word map could not be saved.")
    page["words_relpath"] = words_rel
    page["lines"] = lines
    page["text_height"] = round(float(text_height), 2)
    page["layout_version"] = LAYOUT_VERSION
    page["updated_at"] = utcnow_iso()
    ctx.store.save_page(page)
    return page


def edit_layout(
    ctx: AppContext, profile_id: str, page_id: str, op: dict[str, Any]
) -> dict[str, Any]:
    page = ctx.store.get_page(profile_id, page_id)
    if page.get("status") != "processed":
        raise ValidationError("Only processed pages can be edited.")
    lines = page.get("lines") or []
    kind = op.get("op")
    user_lines: list[list[int]] = [list(b) for b in page.get("user_lines") or []]

    def line_at(index: Any) -> dict[str, Any]:
        if not isinstance(index, int) or not 0 <= index < len(lines):
            raise NotFoundError("Line not found on this page.")
        return lines[index]

    def clean_box(box: Any) -> list[int]:
        if not isinstance(box, list | tuple) or len(box) != 4:
            raise ValidationError("A box must be [x, y, width, height].")
        x, y, w, h = (int(round(float(v))) for v in box)
        width, height = int(page.get("width_px") or 0), int(page.get("height_px") or 0)
        x, y = max(0, x), max(0, y)
        w = min(w, width - x) if width else w
        h = min(h, height - y) if height else h
        if w < 8 or h < 8:
            raise ValidationError("The box is too small.")
        return [x, y, w, h]

    relayout = False
    if kind == "set_line_box":
        old = line_at(op.get("index"))
        user_lines = [b for b in user_lines if _iou(b, old["bbox"]) < 0.3]
        user_lines.append(clean_box(op.get("bbox")))
        relayout = True
    elif kind == "add_line":
        user_lines.append(clean_box(op.get("bbox")))
        relayout = True
    elif kind == "reset_line":
        old = line_at(op.get("index"))
        user_lines = [b for b in user_lines if _iou(b, old["bbox"]) < 0.3]
        relayout = True
    elif kind == "reset_all":
        user_lines = []
        relayout = True
    elif kind == "exclude_line":
        line_at(op.get("index"))["excluded"] = bool(op.get("value", True))
    elif kind == "exclude_word":
        line = line_at(op.get("line"))
        words = line.get("words") or []
        index = op.get("word")
        if not isinstance(index, int) or not 0 <= index < len(words):
            raise NotFoundError("Word not found on this line.")
        words[index]["excluded"] = bool(op.get("value", True))
    else:
        raise ValidationError("Unknown layout operation.")

    if relayout:
        page["user_lines"] = user_lines
        page = relayout_page(ctx, page)
    else:
        page["updated_at"] = utcnow_iso()
        ctx.store.save_page(page)

    profile = ctx.store.get_profile(profile_id)
    profile["needs_retrain"] = True
    ctx.store.save_profile(profile)
    return page
