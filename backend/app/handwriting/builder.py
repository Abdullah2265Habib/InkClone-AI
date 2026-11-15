"""Build a reusable handwriting profile from processed reference pages.

The bank contains *observed* vector samples (words and characters), their
labels and context, and measured style statistics. Nothing in this module
claims that a neural model was trained; model_status is ``baseline`` and the
generator composes/selects from observed samples with a documented fallback.
"""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from typing import Any

import cv2
import numpy as np

from app.core.config import Settings
from app.core.constants import (
    BANK_SCHEMA_VERSION,
    COVERAGE_CHARS,
)
from app.core.logging import get_logger
from app.handwriting.style import (
    estimate_slant,
    estimate_stroke_width,
    measure_style,
)
from app.handwriting.widths import word_width_prior
from app.pdf_processing.segment import segment_word_chars
from app.pdf_processing.vectorize import mask_to_shape, tight_ink_bbox
from app.store.local_store import LocalStore, utcnow_iso

logger = get_logger(__name__)

ALLOWED_SAMPLE_CHARS = re.compile(r"^[A-Za-z0-9 .,;:!?'\"()&/@+\-–—%$#*=<>]+$")
WORD_CLEAN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9'’.,;:!?()&/@+\-–—%$#*=<>]*$")


def _sample_id(*parts: Any) -> str:
    digest = hashlib.sha1("|".join(str(part) for part in parts).encode("utf-8")).hexdigest()
    return f"sm_{digest[:18]}"


def _tokenize(text: str) -> list[str]:
    return [token for token in re.split(r"\s+", text.strip()) if token]


def align_line_text(
    text: str, words: list[dict[str, Any]], x_height: float
) -> list[dict[str, Any]]:
    """Align recognized/typed tokens to detected word boxes.

    OCR may merge or split words. A small dynamic program assigns tokens to one
    or more boxes, penalizing width mismatches. If the alignment is poor, no
    labels are returned rather than mislabelling ink.
    """
    tokens = _tokenize(text)
    if not tokens or not words:
        return []
    if len(tokens) == len(words):
        assignments = [
            {
                "token": token,
                "indices": [idx],
                "bbox": tuple(words[idx]["bbox"]),
                "factor": 1.0,
            }
            for idx, token in enumerate(tokens)
        ]
        for index, assignment in enumerate(assignments):
            assignment["prev"] = assignments[index - 1]["token"] if index > 0 else ""
            assignment["next"] = (
                assignments[index + 1]["token"] if index + 1 < len(assignments) else ""
            )
        return assignments

    n_tokens, n_words = len(tokens), len(words)
    if n_tokens > n_words * 2 + 2:
        return []

    inf = 1e9
    dp = np.full((n_tokens + 1, n_words + 1), inf, dtype=np.float64)
    choice = [[None] * (n_words + 1) for _ in range(n_tokens + 1)]
    dp[0][0] = 0.0
    for j in range(n_tokens + 1):
        for i in range(n_words + 1):
            if dp[j][i] >= inf:
                continue
            # Skip a detected word (decorative ink, split fragment, equation).
            if i < n_words and dp[j][i] + 0.42 < dp[j][i + 1]:
                dp[j][i + 1] = dp[j][i] + 0.42
                choice[j][i + 1] = (j, i, "skip")
            if j >= n_tokens:
                continue
            prior = max(0.25, word_width_prior(tokens[j]))
            for span in (1, 2, 3):
                if i + span > n_words:
                    break
                boxes = words[i : i + span]
                x0 = min(int(box["bbox"][0]) for box in boxes)
                x1 = max(int(box["bbox"][0]) + int(box["bbox"][2]) for box in boxes)
                actual = max(0.2, (x1 - x0) / max(4.0, x_height))
                mismatch = abs(np.log((actual + 0.25) / (prior + 0.25)))
                char_density = len(tokens[j]) / max(0.5, actual)
                density_penalty = 0.10 * max(0.0, abs(char_density - 1.6) - 1.2)
                cost = mismatch + 0.30 * (span - 1) + density_penalty + 0.08
                if mismatch > 2.0:
                    continue
                if dp[j][i] + cost < dp[j + 1][i + span]:
                    dp[j + 1][i + span] = dp[j][i] + cost
                    choice[j + 1][i + span] = (j, i, "assign")

    if dp[n_tokens][n_words] >= inf:
        # Try ending with skipped trailing boxes.
        best_i, best_cost = -1, inf
        for i in range(n_words + 1):
            if dp[n_tokens][i] < best_cost:
                best_cost, best_i = dp[n_tokens][i], i
        if best_i < 0:
            return []
        end_i = best_i
    else:
        end_i = n_words

    assignments: list[dict[str, Any]] = []
    j, i = n_tokens, end_i
    while j > 0 and i > 0:
        step = choice[j][i]
        if step is None:
            break
        pj, pi, kind = step
        if kind == "assign":
            boxes = words[pi:i]
            x0 = min(int(box["bbox"][0]) for box in boxes)
            y0 = min(int(box["bbox"][1]) for box in boxes)
            x1 = max(int(box["bbox"][0]) + int(box["bbox"][2]) for box in boxes)
            y1 = max(int(box["bbox"][1]) + int(box["bbox"][3]) for box in boxes)
            assignments.append(
                {
                    "token": tokens[pj],
                    "indices": list(range(pi, i)),
                    "bbox": (x0, y0, x1 - x0, y1 - y0),
                    "factor": 1.0 if i - pi == 1 else 0.78,
                }
            )
        j, i = pj, pi
    assignments.reverse()
    for index, assignment in enumerate(assignments):
        assignment["prev"] = assignments[index - 1]["token"] if index > 0 else ""
        assignment["next"] = (
            assignments[index + 1]["token"] if index + 1 < len(assignments) else ""
        )

    covered = sum(len(item["indices"]) for item in assignments)
    if covered < max(1, int(0.6 * n_words)):
        return []
    return assignments


def _edge_quality(mask: np.ndarray, x_height: float) -> float:
    if mask.size == 0 or x_height <= 1:
        return 0.5
    cols = max(1, int(round(x_height * 0.05)))
    h = mask.shape[0]
    left = float((mask[:, :cols] > 0).any(axis=1).sum()) / max(1, h)
    right = float((mask[:, -cols:] > 0).any(axis=1).sum()) / max(1, h)
    return float(np.clip(1.0 - 0.55 * max(left, right), 0.0, 1.0))


def _crop(mask: np.ndarray, bbox: tuple[int, int, int, int]) -> np.ndarray:
    x, y, w, h = bbox
    return mask[max(0, y) : max(0, y) + h, max(0, x) : max(0, x) + w]


def _valid_label(label: str) -> bool:
    return bool(label) and len(label) <= 32 and ALLOWED_SAMPLE_CHARS.match(label) is not None


def build_handwriting_bank(
    store: LocalStore,
    profile: dict[str, Any],
    pages: list[dict[str, Any]],
    settings: Settings,
    *,
    progress: Any = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Create the profile bank and updated profile metadata.

    ``pages`` are processed page records with ``lines``, ``mask_relpath`` and
    quality metrics. Excluded/blank pages are ignored.
    """
    included = [
        page
        for page in pages
        if page.get("include", True)
        and page.get("status") == "processed"
        and page.get("mask_relpath")
        and page.get("lines")
    ]
    included = included[: settings.max_profile_pages]

    chars: dict[str, list[dict[str, Any]]] = defaultdict(list)
    words: dict[str, list[dict[str, Any]]] = defaultdict(list)
    warnings: list[dict[str, Any]] = []
    char_spacings: list[float] = []
    word_spacings: list[float] = []
    line_spacings: list[float] = []
    baseline_jitters: list[float] = []
    x_heights: list[float] = []
    ascenders: list[float] = []
    descenders: list[float] = []
    slant_samples: list[float] = []
    stroke_samples: list[float] = []
    ink_colors: list[tuple[int, int, int]] = []
    ink_darkness: list[float] = []
    char_sizes: list[tuple[float, float]] = []
    analyzed_lines = 0
    analyzed_words = 0
    low_quality_pages = 0
    unlabelled_lines = 0
    total_lines = 0

    for page_number, page in enumerate(included):
        mask_path = store.root / page["mask_relpath"]
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            warnings.append(
                {
                    "code": "page_mask_missing",
                    "severity": "warning",
                    "message": (
                        f"Page {page.get('page_index', 0) + 1} could not be "
                        "re-read and was skipped."
                    ),
                }
            )
            continue
        lines = page.get("lines") or []
        x_heights.extend(float(line["x_height"]) for line in lines if line.get("x_height"))
        quality = page.get("quality") or {}
        if quality.get("blurry") or quality.get("low_contrast"):
            low_quality_pages += 1
        ink_rgb = page.get("ink_rgb")
        if ink_rgb and len(ink_rgb) == 3:
            ink_colors.append(tuple(int(v) for v in ink_rgb))
        if page.get("ink_darkness") is not None:
            ink_darkness.append(float(page["ink_darkness"]))

        # Line-level spacing and baseline observations.
        baselines: list[float] = []
        for line in lines:
            xh = float(line.get("x_height") or 1)
            baselines.append(float(line.get("baseline") or 0))
            bbox = line.get("bbox") or [0, 0, 0, 0]
            baseline = float(line.get("baseline") or 0)
            ascenders.append(max(0.0, (baseline - float(bbox[1])) / max(1.0, xh)))
            descenders.append(
                max(0.0, (float(bbox[1]) + float(bbox[3]) - baseline) / max(1.0, xh))
            )
            word_boxes = line.get("words") or []
            for left, right in zip(word_boxes, word_boxes[1:], strict=False):
                gap = float(right["bbox"][0]) - (
                    float(left["bbox"][0]) + float(left["bbox"][2])
                )
                if gap > 0.12 * xh:
                    word_spacings.append(gap / xh)
            for word in word_boxes:
                wx, wy, ww, wh = (float(v) for v in word["bbox"])
                if wh < 1.15 * xh:
                    baseline_jitters.append(abs((wy + wh) - baseline) / max(1.0, xh))
            total_lines += 1
            if not (line.get("text") or "").strip():
                unlabelled_lines += 1
        baselines = sorted(value for value in baselines if value > 0)
        for prev, curr in zip(baselines, baselines[1:], strict=False):
            gap = curr - prev
            if gap > 0:
                # Normalize by the median x-height on this page.
                page_xh = float(
                    np.median(
                        [line["x_height"] for line in lines if line.get("x_height")]
                        or [1]
                    )
                )
                ratio = gap / max(1.0, page_xh)
                if 1.6 <= ratio <= 6.0:
                    line_spacings.append(ratio)

        # Vectorize labelled words and propose character crops.
        for line_index, line in enumerate(lines):
            xh = float(line.get("x_height") or 0)
            baseline = float(line.get("baseline") or 0)
            if xh < 6 or baseline <= 0:
                continue
            word_boxes = line.get("words") or []
            if not word_boxes:
                continue
            line_text = (line.get("text") or "").strip()
            assignments = align_line_text(line_text, word_boxes, xh) if line_text else []
            for assignment in assignments:
                token = assignment["token"]
                confidence = float(line.get("confidence") or 0.0) * float(assignment["factor"])
                if confidence < settings.min_word_confidence:
                    continue
                if not _valid_label(token) or not WORD_CLEAN.match(token):
                    continue
                bbox = tight_ink_bbox(mask, assignment["bbox"])
                if bbox is None:
                    continue
                bx, by, bw, bh = bbox
                if bw < 0.25 * xh or bh < 0.2 * xh or bw > 26 * xh or bh > 4.0 * xh:
                    continue
                crop = _crop(mask, bbox)
                shape = mask_to_shape(
                    crop, baseline_y=baseline - by, x_height=xh
                )
                if shape is None:
                    continue
                edge_q = _edge_quality(crop, xh)
                quality = float(np.clip(0.55 * confidence + 0.45 * edge_q, 0, 1))
                sample = {
                    "id": _sample_id(profile["id"], page["id"], "word", token, bbox),
                    "kind": "word",
                    "label": token,
                    "advance": round(shape.width + 0.4, 3),
                    "width": round(shape.width, 3),
                    "height": round(shape.height, 3),
                    "vector": shape.to_dict(),
                    "context": {
                        "prev": assignment.get("prev", ""),
                        "next": assignment.get("next", ""),
                        "position": "only",
                    },
                    "quality": round(quality, 3),
                    "confidence": round(confidence, 3),
                    "source": {
                        "page_id": page["id"],
                        "document_id": page.get("document_id"),
                        "page_index": page.get("page_index"),
                        "line_index": line_index,
                        "bbox": [int(v) for v in bbox],
                    },
                }
                words[token].append(sample)
                analyzed_words += 1

                # Character proposals only when the whole word is confidently
                # labelled and the crop is wide enough for a partition.
                if len(token) <= 18 and token.isprintable() and " " not in token:
                    proposals = segment_word_chars(crop, token, xh, min_quality=0.42)
                    for index, proposal in enumerate(proposals):
                        ch = proposal["char"]
                        if ch not in COVERAGE_CHARS:
                            continue
                        cb = (
                            bx + int(proposal["bbox"][0]),
                            by + int(proposal["bbox"][1]),
                            int(proposal["bbox"][2]),
                            int(proposal["bbox"][3]),
                        )
                        char_crop = _crop(mask, cb)
                        char_shape = mask_to_shape(
                            char_crop, baseline_y=baseline - cb[1], x_height=xh
                        )
                        if char_shape is None:
                            continue
                        char_quality = float(
                            np.clip(
                                0.45 * confidence
                                + 0.40 * float(proposal["quality"])
                                + 0.15 * edge_q,
                                0,
                                1,
                            )
                        )
                        prev_ch = token[index - 1] if index > 0 else ""
                        next_ch = token[index + 1] if index + 1 < len(token) else ""
                        if index == 0:
                            position = "start"
                        elif index == len(token) - 1:
                            position = "end"
                        else:
                            position = "middle"
                        chars[ch].append(
                            {
                                "id": _sample_id(
                                    profile["id"], page["id"], "char", ch, cb
                                ),
                                "kind": "char",
                                "label": ch,
                                "advance": round(char_shape.width + 0.10, 3),
                                "width": round(char_shape.width, 3),
                                "height": round(char_shape.height, 3),
                                "vector": char_shape.to_dict(),
                                "context": {
                                    "prev": prev_ch,
                                    "next": next_ch,
                                    "position": position,
                                },
                                "quality": round(char_quality, 3),
                                "confidence": round(confidence, 3),
                                "source": {
                                    "page_id": page["id"],
                                    "document_id": page.get("document_id"),
                                    "page_index": page.get("page_index"),
                                    "line_index": line_index,
                                    "bbox": [int(v) for v in cb],
                                },
                            }
                        )
                        char_sizes.append((char_shape.width, char_shape.height))
                        if index > 0:
                            prev_cb = proposals[index - 1]["bbox"]
                            gap = cb[0] - (bx + int(prev_cb[0]) + int(prev_cb[2]))
                            char_spacings.append(gap / xh)
            analyzed_lines += 1

            # Sample slant/stroke from a subset of word crops.
            if word_boxes and len(slant_samples) < 500:
                for word in word_boxes[:: max(1, len(word_boxes) // 2)]:
                    wb = tight_ink_bbox(mask, tuple(word["bbox"]))
                    if not wb:
                        continue
                    wc = _crop(mask, wb)
                    if wc.shape[0] < 6 or wc.shape[1] < 6:
                        continue
                    slant = estimate_slant(wc, baseline - wb[1], xh)
                    if slant is not None:
                        slant_samples.append(slant)
                    stroke = estimate_stroke_width(wc, xh)
                    if stroke is not None:
                        stroke_samples.append(stroke)

        if progress:
            progress(
                0.15 + 0.75 * (page_number + 1) / max(1, len(included)),
                f"Learning from page {page_number + 1} of {len(included)}",
            )

    # --- caps / diversity -------------------------------------------------
    def cap_samples(samples: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
        if len(samples) <= limit:
            return samples
        ordered = sorted(samples, key=lambda s: (-float(s["quality"]), s["id"]))
        # Greedy width-bin diversity so repeated letters keep several shapes.
        bins: dict[int, int] = defaultdict(int)
        chosen: list[dict[str, Any]] = []
        for sample in ordered:
            bucket = int(round(float(sample["width"]) / 0.18))
            if bins[bucket] >= max(3, limit // 6):
                continue
            bins[bucket] += 1
            chosen.append(sample)
            if len(chosen) >= limit:
                break
        if len(chosen) < limit:
            chosen_ids = {s["id"] for s in chosen}
            for sample in ordered:
                if sample["id"] not in chosen_ids:
                    chosen.append(sample)
                    if len(chosen) >= limit:
                        break
        return chosen

    chars = {
        ch: cap_samples(samples, settings.max_samples_per_char)
        for ch, samples in sorted(chars.items())
    }
    total_word_samples = 0
    capped_words: dict[str, list[dict[str, Any]]] = {}
    for word, samples in sorted(words.items(), key=lambda item: -len(item[1])):
        if total_word_samples >= settings.max_word_samples:
            break
        allowed = min(settings.max_samples_per_word, settings.max_word_samples - total_word_samples)
        selected = cap_samples(samples, allowed)
        if selected:
            capped_words[word] = selected
            total_word_samples += len(selected)
    words = capped_words

    # --- coverage ---------------------------------------------------------
    counts = {ch: len(chars.get(ch, [])) for ch in COVERAGE_CHARS}
    present = [ch for ch in COVERAGE_CHARS if counts[ch] > 0]
    missing = [ch for ch in COVERAGE_CHARS if counts[ch] == 0]
    coverage_percent = round(100.0 * len(present) / len(COVERAGE_CHARS), 1)
    lowercase_missing = [ch for ch in missing if ch.islower()]
    uppercase_missing = [ch for ch in missing if ch.isupper()]
    digit_missing = [ch for ch in missing if ch.isdigit()]

    style = measure_style(
        slant_samples=slant_samples,
        stroke_samples=stroke_samples,
        x_heights=x_heights,
        line_spacings=line_spacings,
        char_spacings=char_spacings,
        word_spacings=word_spacings,
        baseline_jitters=baseline_jitters,
        char_widths=[size[0] for size in char_sizes],
        char_heights=[size[1] for size in char_sizes],
        char_sizes=char_sizes,
        ascenders=ascenders,
        descenders=descenders,
        ink_colors=ink_colors,
        ink_darkness=ink_darkness,
        analyzed_lines=analyzed_lines,
        analyzed_words=analyzed_words,
        source_pages=len(included),
    )

    char_count = sum(len(samples) for samples in chars.values())
    word_count = sum(len(samples) for samples in words.values())
    if char_count == 0 and word_count == 0:
        warnings.append(
            {
                "code": "no_labelled_samples",
                "severity": "error",
                "message": (
                    "No labelled handwriting samples were found. Add line transcriptions "
                    "in the review step, then rebuild the profile."
                ),
            }
        )
    if unlabelled_lines:
        warnings.append(
            {
                "code": "unlabelled_lines",
                "severity": "warning",
                "message": (
                    f"{unlabelled_lines} of {total_lines} detected lines have no transcription. "
                    "Those lines contribute style statistics only."
                ),
            }
        )
    if missing:
        warnings.append(
            {
                "code": "missing_characters",
                "severity": "warning",
                "message": (
                    f"{len(missing)} of {len(COVERAGE_CHARS)} tracked characters have no "
                    "observed sample. Unseen characters use the documented fallback."
                ),
                "details": {
                    "lowercase": lowercase_missing,
                    "uppercase": uppercase_missing,
                    "digits": digit_missing,
                    "punctuation": [ch for ch in missing if not ch.isalnum()],
                },
            }
        )
    if coverage_percent < 60:
        warnings.append(
            {
                "code": "low_coverage",
                "severity": "warning",
                "message": (
                    f"Character coverage is {coverage_percent}%. Add more varied reference "
                    "pages or correct transcriptions for better unseen-word results."
                ),
            }
        )
    if low_quality_pages:
        warnings.append(
            {
                "code": "low_quality_pages",
                "severity": "warning",
                "message": (
                    f"{low_quality_pages} included page(s) look blurry or low-contrast. "
                    "Exclude them if samples look poor."
                ),
            }
        )
    if char_count and word_count:
        warnings.append(
            {
                "code": "segmentation_policy",
                "severity": "info",
                "message": (
                    "Characters are only stored when the cut looks clean. Connected cursive "
                    "is preserved as word samples; unseen words are composed from characters "
                    "plus a clearly reported fallback for missing letters."
                ),
            }
        )

    sample_groups: dict[str, Any] = {"characters": [], "words": []}
    for ch in COVERAGE_CHARS:
        samples = chars.get(ch)
        if samples:
            sample_groups["characters"].append(
                {
                    "label": ch,
                    "count": len(samples),
                    "kind": "char",
                    "sample_ids": [sample["id"] for sample in samples[:4]],
                }
            )
    for word, samples in sorted(words.items(), key=lambda item: (-len(item[1]), item[0]))[:80]:
        sample_groups["words"].append(
            {
                "label": word,
                "count": len(samples),
                "kind": "word",
                "sample_ids": [sample["id"] for sample in samples[:3]],
            }
        )

    bank = {
        "schema_version": BANK_SCHEMA_VERSION,
        "profile_id": profile["id"],
        "created_at": utcnow_iso(),
        "ocr_engine": profile.get("ocr_engine") or "none",
        "style": style.to_dict(),
        "chars": chars,
        "words": words,
        "coverage": {
            "counts": counts,
            "present": present,
            "missing": missing,
            "percent": coverage_percent,
        },
        "stats": {
            "char_samples": char_count,
            "word_samples": word_count,
            "vocabulary": len(words),
            "included_pages": len(included),
            "analyzed_lines": analyzed_lines,
            "analyzed_words": analyzed_words,
            "total_lines": total_lines,
            "unlabelled_lines": unlabelled_lines,
            "avg_chars_per_word": round(
                sum(len(samples) for samples in words.values()) / max(1, len(words)), 2
            ),
        },
        "warnings": warnings,
        "sample_groups": sample_groups,
    }

    metadata = {
        "page_count": len(included),
        "sample_count": char_count + word_count,
        "char_sample_count": char_count,
        "word_sample_count": word_count,
        "coverage_percent": coverage_percent,
        "style": style.to_dict(),
        "coverage": bank["coverage"],
        "warnings": warnings,
        "sample_groups": sample_groups,
        "model_status": "baseline" if (char_count or word_count) else "insufficient",
        "ocr_engine": profile.get("ocr_engine") or "none",
        "error": None,
    }
    return bank, metadata
