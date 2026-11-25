"""Build the generation glyph bank from the personal model's readings.

Unlike the original builder (generic OCR labels + projection guesses), every
sample here comes from a word the personal recognizer read confidently, or
that the user verified. Letter boundaries come from CTC forced alignment of
that reading, refined to the lightest ink column nearby, so each stored
glyph really is the letter it is labelled as.
"""

from __future__ import annotations

import hashlib
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from app.core.config import Settings
from app.core.constants import BANK_SCHEMA_VERSION, COVERAGE_CHARS
from app.handwriting.style import estimate_slant, estimate_stroke_width, measure_style
from app.ml.dataset import load_word_map, usable_pages, word_ink
from app.pdf_processing.vectorize import mask_to_shape
from app.store.local_store import utcnow_iso

MIN_WORD_CONFIDENCE = 0.80


def _sid(*parts: Any) -> str:
    digest = hashlib.sha1("|".join(str(p) for p in parts).encode("utf-8")).hexdigest()
    return f"sm_{digest[:18]}"


def _snap_cut(column_ink: np.ndarray, target: float, radius: int) -> int:
    lo = max(1, int(round(target)) - radius)
    hi = min(len(column_ink) - 1, int(round(target)) + radius)
    if hi <= lo:
        return int(np.clip(round(target), 1, len(column_ink) - 1))
    window = column_ink[lo : hi + 1].astype(np.float64)
    # Prefer light columns, mildly prefer staying near the aligned boundary.
    distance = np.abs(np.arange(lo, hi + 1) - target) / max(1, radius)
    cost = window / max(1.0, column_ink.max()) + 0.25 * distance
    return int(lo + int(np.argmin(cost)))


def split_letters(
    crop: np.ndarray, ranges: list[list[float]], x_height: float
) -> list[tuple[int, int]] | None:
    """Turn aligned letter ranges into ink-aware column cuts."""
    if not ranges:
        return None
    w = crop.shape[1]
    column_ink = (crop > 0).sum(axis=0)
    cuts = [0]
    radius = max(2, int(round(0.18 * x_height)))
    for left, right in zip(ranges, ranges[1:], strict=False):
        boundary = (float(left[1]) + float(right[0])) / 2.0
        cut = _snap_cut(column_ink, boundary, radius)
        cut = max(cut, cuts[-1] + 1)
        cuts.append(min(cut, w - 1))
    cuts.append(w)
    pieces = [(cuts[i], cuts[i + 1]) for i in range(len(ranges))]
    if any(b - a < 2 for a, b in pieces):
        return None
    return pieces


def _clean_piece(piece: np.ndarray) -> np.ndarray:
    """Drop slivers of neighbouring letters left at the cut edges."""
    import cv2

    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        (piece > 0).astype(np.uint8), connectivity=8
    )
    if count <= 2:
        return piece
    total = float(stats[1:, cv2.CC_STAT_AREA].sum())
    keep = np.zeros(count, dtype=bool)
    for i in range(1, count):
        area = stats[i, cv2.CC_STAT_AREA]
        touches_edge = stats[i, cv2.CC_STAT_LEFT] == 0 or (
            stats[i, cv2.CC_STAT_LEFT] + stats[i, cv2.CC_STAT_WIDTH] >= piece.shape[1]
        )
        keep[i] = area >= 0.06 * total or (not touches_edge and area >= 4)
    return (keep[labels] * 255).astype(np.uint8)


def cap_samples(samples: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    """Keep the best ``limit`` glyphs, rejecting shape outliers first.

    Verified samples rank above guessed ones, then quality and finally id so
    the choice is deterministic across runs. Shared with the alphabet sheet so
    both sources cap glyph banks the same way.
    """
    ordered = sorted(
        samples, key=lambda s: (not s.get("verified"), -float(s["quality"]), s["id"])
    )
    if len(ordered) <= limit:
        return ordered
    widths = np.array([s["width"] for s in ordered])
    heights = np.array([s["height"] for s in ordered])
    mw, mh = np.median(widths), np.median(heights)
    sane = [
        s
        for s in ordered
        if 0.55 * mw <= s["width"] <= 1.7 * mw and 0.6 * mh <= s["height"] <= 1.6 * mh
    ]
    return (sane or ordered)[:limit]


def build_bank(
    root: Path,
    profile: dict[str, Any],
    pages: list[dict[str, Any]],
    predictions: list[dict[str, Any]],
    settings: Settings,
    *,
    model_version: str = "",
    progress=None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    pages = usable_pages(pages)
    by_page: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for pred in predictions:
        by_page[pred["page_id"]].append(pred)

    chars: dict[str, list[dict[str, Any]]] = defaultdict(list)
    words: dict[str, list[dict[str, Any]]] = defaultdict(list)
    slants: list[float] = []
    strokes: list[float] = []
    x_heights: list[float] = []
    char_spacings: list[float] = []
    word_spacings: list[float] = []
    line_spacings: list[float] = []
    ascenders: list[float] = []
    descenders: list[float] = []
    jitters: list[float] = []
    char_sizes: list[tuple[float, float]] = []
    ink_colors: list[tuple[int, int, int]] = []
    ink_dark: list[float] = []
    analyzed_words = 0
    analyzed_lines = 0

    for n, page in enumerate(pages):
        word_map = load_word_map(root, page)
        if word_map is None:
            continue
        if page.get("ink_rgb"):
            ink_colors.append(tuple(int(v) for v in page["ink_rgb"]))
        if page.get("ink_darkness") is not None:
            ink_dark.append(float(page["ink_darkness"]))
        lines = page.get("lines") or []
        analyzed_lines += len(lines)
        baselines = sorted(float(ln["baseline"]) for ln in lines if ln.get("baseline"))
        page_xh = float(np.median([ln["x_height"] for ln in lines])) if lines else 20.0
        for a, b in zip(baselines, baselines[1:], strict=False):
            ratio = (b - a) / max(1.0, page_xh)
            if 1.6 <= ratio <= 6.0:
                line_spacings.append(ratio)
        for line in lines:
            ws = line.get("words") or []
            lxh = float(line.get("x_height") or page_xh)
            for left, right in zip(ws, ws[1:], strict=False):
                gap = right["bbox"][0] - (left["bbox"][0] + left["bbox"][2])
                if gap > 0.25 * lxh:
                    word_spacings.append(gap / lxh)

        for pred in by_page.get(page["id"], []):
            label = pred.get("label") or ""
            verified = bool(label)
            text = label or pred.get("prediction") or ""
            if not text:
                continue
            if not verified and not (
                pred.get("confident") and float(pred.get("confidence", 0)) >= MIN_WORD_CONFIDENCE
            ):
                continue
            if verified and pred.get("prediction") != label:
                # The model disagrees with the verified label, so its letter
                # alignment (computed for its own reading) cannot be reused.
                ranges = []
            else:
                ranges = pred.get("chars") or []
            word = {"wid": pred["wid"], "bbox": pred["bbox"]}
            crop = word_ink(word_map, word)
            ys, xs = np.nonzero(crop)
            if len(xs) == 0:
                continue
            x, y, w, h = (int(v) for v in pred["bbox"])
            xh = float(pred.get("x_height") or page_xh)
            baseline_local = float(pred.get("baseline") or (y + h)) - y
            if xh < 6:
                continue
            analyzed_words += 1
            x_heights.append(xh)
            top = float(ys.min())
            bottom = float(ys.max() + 1)
            ascenders.append(max(0.0, (baseline_local - top) / xh))
            descenders.append(max(0.0, (bottom - baseline_local) / xh))
            jitters.append(
                abs(float(pred.get("baseline") or 0) - float(_line_baseline(lines, pred))) / xh
            )
            if len(slants) < 800:
                s = estimate_slant(crop, baseline_local, xh)
                if s is not None:
                    slants.append(s)
                sw = estimate_stroke_width(crop, xh)
                if sw is not None:
                    strokes.append(sw)
            quality = float(pred.get("confidence") or 0.0)
            if verified:
                quality = max(quality, 0.98)
            context = {
                "prev": "",
                "next": "",
                "position": "only",
            }
            shape = mask_to_shape(crop, baseline_y=baseline_local, x_height=xh)
            if shape is not None and len(text) <= 32 and " " not in text:
                words[text].append(
                    {
                        "id": _sid(page["id"], "word", pred["wid"]),
                        "kind": "word",
                        "label": text,
                        "advance": round(shape.width + 0.4, 3),
                        "width": round(shape.width, 3),
                        "height": round(shape.height, 3),
                        "vector": shape.to_dict(),
                        "context": context,
                        "quality": round(quality, 3),
                        "confidence": round(quality, 3),
                        "verified": verified,
                        "source": {
                            "page_id": page["id"],
                            "document_id": page.get("document_id"),
                            "page_index": page.get("page_index"),
                            "line_index": pred.get("line_index"),
                            "bbox": [x, y, w, h],
                            "key": pred["key"],
                        },
                    }
                )
            if " " in text or len(ranges) != len(text):
                continue
            pieces = split_letters(crop, ranges, xh)
            if not pieces:
                continue
            prev_right = None
            for index, ((a, b), ch, rng) in enumerate(zip(pieces, text, ranges, strict=False)):
                if ch not in COVERAGE_CHARS:
                    prev_right = b
                    continue
                piece = _clean_piece(crop[:, a:b])
                pys, pxs = np.nonzero(piece)
                if len(pxs) < 6:
                    prev_right = b
                    continue
                shape = mask_to_shape(piece, baseline_y=baseline_local, x_height=xh)
                if shape is None:
                    prev_right = b
                    continue
                if not (0.06 <= shape.width <= 3.0 and 0.1 <= shape.height <= 4.0):
                    prev_right = b
                    continue
                left_ink = a + int(pxs.min())
                if prev_right is not None:
                    char_spacings.append((left_ink - prev_right) / xh)
                prev_right = a + int(pxs.max()) + 1
                char_sizes.append((shape.width, shape.height))
                char_conf = float(rng[2]) if len(rng) > 2 else 0.8
                position = "start" if index == 0 else "end" if index == len(text) - 1 else "middle"
                # Re-anchor the glyph so x=0 is its own left ink edge.
                min_x = shape.min_x
                subpaths = [[(px - min_x, py) for px, py in path] for path in shape.subpaths]
                chars[ch].append(
                    {
                        "id": _sid(page["id"], "char", pred["wid"], index),
                        "kind": "char",
                        "label": ch,
                        "advance": round(shape.width + 0.1, 3),
                        "width": round(shape.width, 3),
                        "height": round(shape.height, 3),
                        "vector": {
                            "subpaths": [
                                [[round(px, 3), round(py, 3)] for px, py in path]
                                for path in subpaths
                            ],
                            "width": round(shape.width, 3),
                            "height": round(shape.height, 3),
                            "points": shape.points,
                        },
                        "context": {
                            "prev": text[index - 1] if index > 0 else "",
                            "next": text[index + 1] if index + 1 < len(text) else "",
                            "position": position,
                        },
                        "quality": round(float(np.clip(0.5 * quality + 0.5 * char_conf, 0, 1)), 3),
                        "confidence": round(char_conf, 3),
                        "verified": verified,
                        "source": {
                            "page_id": page["id"],
                            "document_id": page.get("document_id"),
                            "page_index": page.get("page_index"),
                            "line_index": pred.get("line_index"),
                            "bbox": [x + a, y, b - a, h],
                            "key": pred["key"],
                            "index": index,
                        },
                    }
                )
        if progress:
            progress((n + 1) / max(1, len(pages)))

    chars_out = {
        ch: cap_samples(s, settings.max_samples_per_char) for ch, s in sorted(chars.items())
    }
    words_out: dict[str, list[dict[str, Any]]] = {}
    total = 0
    for word, samples in sorted(words.items(), key=lambda item: -len(item[1])):
        if total >= settings.max_word_samples:
            break
        keep = cap_samples(
            samples, min(settings.max_samples_per_word, settings.max_word_samples - total)
        )
        words_out[word] = keep
        total += len(keep)

    counts = {ch: len(chars_out.get(ch, [])) for ch in COVERAGE_CHARS}
    present = [ch for ch in COVERAGE_CHARS if counts[ch] > 0]
    missing = [ch for ch in COVERAGE_CHARS if counts[ch] == 0]
    coverage_percent = round(100.0 * len(present) / len(COVERAGE_CHARS), 1)

    style = measure_style(
        slant_samples=slants,
        stroke_samples=strokes,
        x_heights=x_heights,
        line_spacings=line_spacings,
        char_spacings=char_spacings,
        word_spacings=word_spacings,
        baseline_jitters=jitters,
        char_widths=[s[0] for s in char_sizes],
        char_heights=[s[1] for s in char_sizes],
        char_sizes=char_sizes,
        ascenders=ascenders,
        descenders=descenders,
        ink_colors=ink_colors,
        ink_darkness=ink_dark,
        analyzed_lines=analyzed_lines,
        analyzed_words=analyzed_words,
        source_pages=len(pages),
    )

    warnings: list[dict[str, Any]] = []
    letters_missing = [ch for ch in missing if ch.isalnum()]
    if letters_missing:
        warnings.append(
            {
                "code": "missing_characters",
                "severity": "warning" if any(ch.islower() for ch in letters_missing) else "info",
                "message": (
                    f"{len(letters_missing)} letters/digits were never read confidently in your "
                    "pages. They are drawn from Palace Script, de-slanted and inked to match "
                    "your pen, until you add pages that contain them."
                ),
                "details": {
                    "lowercase": [c for c in missing if c.islower()],
                    "uppercase": [c for c in missing if c.isupper()],
                    "digits": [c for c in missing if c.isdigit()],
                    "punctuation": [c for c in missing if not c.isalnum()],
                },
            }
        )
    char_count = sum(len(v) for v in chars_out.values())
    word_count = sum(len(v) for v in words_out.values())
    if not char_count and not word_count:
        warnings.append(
            {
                "code": "no_labelled_samples",
                "severity": "error",
                "message": (
                    "The model could not read any word confidently yet. Verify a few words on "
                    "the Model check page, or add clearer pages, then retrain."
                ),
            }
        )

    sample_groups: dict[str, Any] = {"characters": [], "words": []}
    for ch in COVERAGE_CHARS:
        if chars_out.get(ch):
            sample_groups["characters"].append(
                {
                    "label": ch,
                    "count": len(chars_out[ch]),
                    "kind": "char",
                    "sample_ids": [s["id"] for s in chars_out[ch][:4]],
                }
            )
    for word, samples in sorted(words_out.items(), key=lambda kv: (-len(kv[1]), kv[0]))[:80]:
        sample_groups["words"].append(
            {
                "label": word,
                "count": len(samples),
                "kind": "word",
                "sample_ids": [s["id"] for s in samples[:3]],
            }
        )

    bank = {
        "schema_version": BANK_SCHEMA_VERSION,
        "profile_id": profile["id"],
        "created_at": utcnow_iso(),
        "engine": "personal-crnn",
        "model_version": model_version,
        "style": style.to_dict(),
        "chars": chars_out,
        "words": words_out,
        "coverage": {
            "counts": counts,
            "present": present,
            "missing": missing,
            "percent": coverage_percent,
        },
        "stats": {
            "char_samples": char_count,
            "word_samples": word_count,
            "vocabulary": len(words_out),
            "included_pages": len(pages),
            "analyzed_lines": analyzed_lines,
            "analyzed_words": analyzed_words,
        },
        "warnings": warnings,
        "sample_groups": sample_groups,
    }
    metadata = {
        "page_count": len(pages),
        "sample_count": char_count + word_count,
        "char_sample_count": char_count,
        "word_sample_count": word_count,
        "coverage_percent": coverage_percent,
        "style": style.to_dict(),
        "coverage": bank["coverage"],
        "warnings": warnings,
        "sample_groups": sample_groups,
        "model_status": "trained" if (char_count or word_count) else "insufficient",
        "ocr_engine": "personal-crnn",
        "error": None,
    }
    return bank, metadata


def _line_baseline(lines: list[dict[str, Any]], pred: dict[str, Any]) -> float:
    index = int(pred.get("line_index") or 0)
    if 0 <= index < len(lines):
        return float(lines[index].get("baseline") or pred.get("baseline") or 0)
    return float(pred.get("baseline") or 0)
