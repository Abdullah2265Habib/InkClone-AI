"""Alphabet sheet: extract one glyph per character and label it by order.

The writer uploads a PDF where every character is a separate word, in the
order ``a…z A…Z 0…9``. Glyphs are extracted with the same layout analysis used
for normal pages, aligned against the known sequence, and stored as reviewable
samples. Confirmed samples become high-weight letter supervision for the
recognizer and verified glyphs for handwriting generation.
"""

from __future__ import annotations

import hashlib
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import fitz
import numpy as np
from fastapi import UploadFile

from app.context import AppContext
from app.core.constants import (
    ALPHABET_GROUPS,
    ALPHABET_SCHEMA_VERSION,
    ALPHABET_SEQUENCE,
    COVERAGE_CHARS,
)
from app.core.errors import ConflictError, NotFoundError, ProcessingError, ValidationError
from app.core.logging import get_logger
from app.handwriting.style import estimate_slant, estimate_stroke_width, measure_style
from app.ml.alphabet import GlyphCandidate, RealLetter, align_glyphs
from app.ml.charset import CHAR_TO_INDEX, normalize_label
from app.ml.dataset import is_word_candidate, word_ink
from app.ml.images import normalize_with_geometry
from app.pdf_processing.layout import analyze_layout
from app.pdf_processing.preprocess import preprocess_page
from app.pdf_processing.render import render_page, validate_pdf_bytes
from app.pdf_processing.vectorize import mask_to_shape
from app.store.local_store import utcnow_iso

logger = get_logger(__name__)

# A dedicated alphabet sheet separates characters with clear spaces, so a much
# smaller gap than normal prose should end a "word".
ALPHABET_WORD_GAP_RATIO = 0.22
MAX_SUSPICIOUS_WIDTH_XH = 3.2
MAX_SUSPICIOUS_HEIGHT_XH = 4.2
# A lone letter fills its tight box far more than a word does: "a" can be ~0.55
# dense and a vertical stroke like "l" is ~0.99. The general writing filter's
# 0.48 ceiling would drop most of a genuine sheet, so glyphs get their own rule.
MAX_GLYPH_DENSITY = 0.72
MAX_BAR_ASPECT = 0.4


def _looks_like_glyph(crop: np.ndarray) -> bool:
    """Accept a single handwritten character but still reject solid blobs.

    Density alone cannot separate a dense letter from a filled shape, so high
    density is only allowed for bar-like glyphs (``l``, ``i``, ``1``, ``I``),
    whose box is much taller than it is wide. Everything else keeps the
    distance-transform check that rejects thick filled shapes.
    """
    ys, xs = np.nonzero(crop)
    if len(xs) < 12:
        return False
    height = float(ys.max() - ys.min() + 1)
    width = float(xs.max() - xs.min() + 1)
    density = len(xs) / (height * width)
    if density > MAX_GLYPH_DENSITY:
        thin_bar = min(width, height) / max(width, height) < MAX_BAR_ASPECT
        if not thin_bar:
            return False
    dist = cv2.distanceTransform((crop > 0).astype(np.uint8), cv2.DIST_L2, 3)
    stroke = float(np.median(dist[dist > 0])) * 2
    return float(dist.max()) <= max(4.0, 3.2 * stroke)


@dataclass
class _ExtractedGlyph:
    index: int
    page_index: int
    line_index: int
    line_key: str
    wid: int
    bbox: tuple[int, int, int, int]
    tight_bbox: tuple[int, int, int, int]
    baseline: float
    x_height: float
    width_xh: float
    height_xh: float
    ink: np.ndarray  # uint8, 255 = ink
    sample_id: str
    crop_name: str


def _sid(profile_id: str, page_index: int, line_index: int, wid: int) -> str:
    digest = hashlib.sha1(
        f"{profile_id}|{page_index}|{line_index}|{wid}".encode()
    ).hexdigest()
    return f"ags_{digest[:18]}"


def _extract_glyphs(
    profile_id: str,
    source_path: Path,
    *,
    render_dpi: int,
    max_page_pixels: int,
    deskew_max_degrees: float,
) -> list[_ExtractedGlyph]:
    """Render the sheet and return every detected character crop in order."""
    try:
        doc = fitz.open(source_path)
    except Exception as exc:  # noqa: BLE001 - corrupted upload
        raise ProcessingError("The alphabet PDF could not be opened.") from exc

    glyphs: list[_ExtractedGlyph] = []
    try:
        if doc.needs_pass or doc.is_encrypted:
            raise ValidationError("The alphabet PDF is password protected.")
        for page_index in range(doc.page_count):
            rendered = render_page(doc, page_index, render_dpi, max_page_pixels)
            pre = preprocess_page(
                rendered.gray,
                rendered.rgb,
                deskew_max_degrees=deskew_max_degrees,
            )
            if pre.blank or not pre.mask.any():
                continue
            lines, word_map, text_height = analyze_layout(
                pre.mask, word_gap_ratio=ALPHABET_WORD_GAP_RATIO
            )
            for line_index, line in enumerate(lines):
                line_xh = float(line.get("x_height") or text_height)
                for word in line.get("words") or []:
                    if not is_word_candidate(word, line_xh, float(text_height)):
                        continue
                    ink = word_ink(word_map, word)
                    if not ink.any() or not _looks_like_glyph(ink):
                        continue
                    ys, xs = np.nonzero(ink > 0)
                    if len(xs) < 12:
                        continue
                    tight = ink[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
                    xh = max(6.0, float(word.get("x_height") or line_xh))
                    width_xh = tight.shape[1] / xh
                    height_xh = tight.shape[0] / xh
                    # A letter is never this wide/tall. Keep clearly ill-formed
                    # detections out of the sequence; large graphics are noise.
                    if width_xh > 6.0 or height_xh > 5.5:
                        continue
                    x, y, _w, _h = (int(v) for v in word["bbox"])
                    tight_bbox = (
                        x + int(xs.min()),
                        y + int(ys.min()),
                        int(tight.shape[1]),
                        int(tight.shape[0]),
                    )
                    wid = int(word["wid"])
                    sample_id = _sid(profile_id, page_index, line_index, wid)
                    glyphs.append(
                        _ExtractedGlyph(
                            index=len(glyphs),
                            page_index=page_index,
                            line_index=line_index,
                            line_key=f"{page_index}:{line_index}",
                            wid=wid,
                            bbox=(x, y, int(word["bbox"][2]), int(word["bbox"][3])),
                            tight_bbox=tight_bbox,
                            baseline=float(word.get("baseline") or line.get("baseline") or 0.0),
                            x_height=xh,
                            width_xh=round(width_xh, 3),
                            height_xh=round(height_xh, 3),
                            ink=tight.astype(np.uint8),
                            sample_id=sample_id,
                            crop_name=f"{sample_id}.png",
                        )
                    )
    finally:
        doc.close()
    return glyphs


def _sample_record(
    profile_id: str,
    glyph: _ExtractedGlyph,
    *,
    char: str,
    auto_char: str,
    expected_char: str,
    confirmed: bool,
    confidence: float,
    reason: str,
    group: str,
    image_relpath: str,
) -> dict[str, Any]:
    return {
        "id": glyph.sample_id,
        "order": glyph.index,
        "char": char,
        "auto_char": auto_char,
        "expected_char": expected_char,
        "confirmed": bool(confirmed),
        "confidence": round(float(confidence), 3),
        "reason": reason,
        "group": group,
        "suspicious": (
            glyph.width_xh > MAX_SUSPICIOUS_WIDTH_XH
            or glyph.height_xh > MAX_SUSPICIOUS_HEIGHT_XH
        ),
        "page_index": glyph.page_index,
        "line_index": glyph.line_index,
        "line_key": glyph.line_key,
        "wid": glyph.wid,
        "bbox": list(glyph.bbox),
        "tight_bbox": list(glyph.tight_bbox),
        "baseline": round(glyph.baseline, 2),
        "x_height": round(glyph.x_height, 2),
        "width_xh": glyph.width_xh,
        "height_xh": glyph.height_xh,
        "image_relpath": image_relpath,
        "created_at": utcnow_iso(),
    }


async def upload_alphabet(ctx: AppContext, profile_id: str, upload: UploadFile) -> dict[str, Any]:
    """Validate, extract and store an alphabet sheet for one profile."""
    from app.services.profile_service import read_upload_limited

    ctx.store.get_profile(profile_id)
    if _has_active_job(ctx, profile_id):
        raise ConflictError("Wait for the current job to finish before uploading the alphabet.")

    original = (upload.filename or "alphabet.pdf").strip()[:255] or "alphabet.pdf"
    data = await read_upload_limited(upload, ctx.settings.max_upload_bytes)
    validate_pdf_bytes(
        data,
        original,
        ctx.settings.max_upload_bytes,
        ctx.settings.max_pages_per_document,
    )

    alphabet_dir = ctx.storage.alphabet_dir(profile_id)
    token = ctx.storage.new_token()
    tmp_dir = alphabet_dir / f".tmp-{token}"
    tmp_crops = tmp_dir / "crops"
    tmp_crops.mkdir(parents=True)
    tmp_pdf = tmp_dir / "source.pdf"
    try:
        tmp_pdf.write_bytes(data)
        glyphs = _extract_glyphs(
            profile_id,
            tmp_pdf,
            render_dpi=ctx.settings.render_dpi,
            max_page_pixels=ctx.settings.max_page_pixels,
            deskew_max_degrees=ctx.settings.deskew_max_degrees,
        )
        if not glyphs:
            raise ValidationError(
                "No characters were found on the alphabet sheet. Write each character as a "
                "separate word with clear spaces, in the order a–z, A–Z, 0–9."
            )

        alignment = align_glyphs(
            [
                GlyphCandidate(index=g.index, line_key=g.line_key)
                for g in glyphs
            ]
        )
        final_crops = ctx.storage.alphabet_crops_dir(profile_id)
        samples: list[dict[str, Any]] = []
        for assignment in alignment.assignments:
            if assignment.glyph_index is None:
                continue
            glyph = glyphs[assignment.glyph_index]
            clean = normalize_label(assignment.char)
            if len(clean) != 1 or clean not in CHAR_TO_INDEX or clean == " ":
                continue
            image_relpath = ctx.storage.relative(final_crops / glyph.crop_name)
            samples.append(
                _sample_record(
                    profile_id,
                    glyph,
                    char=clean,
                    auto_char=clean,
                    expected_char=clean,
                    confirmed=assignment.reason == "exact",
                    confidence=assignment.confidence,
                    reason=assignment.reason,
                    group=assignment.group,
                    image_relpath=image_relpath,
                )
            )
        for glyph_index in alignment.extra_glyph_indices:
            glyph = glyphs[glyph_index]
            image_relpath = ctx.storage.relative(final_crops / glyph.crop_name)
            samples.append(
                _sample_record(
                    profile_id,
                    glyph,
                    char="",
                    auto_char="",
                    expected_char="",
                    confirmed=False,
                    confidence=0.0,
                    reason="extra",
                    group="extra",
                    image_relpath=image_relpath,
                )
            )

        for glyph in glyphs:
            cv2.imwrite(str(tmp_crops / glyph.crop_name), glyph.ink)

        # Read the page count while the temporary source still exists.
        page_count = doc_page_count(tmp_pdf, 1)

        # Replace the previous sheet only after extraction succeeded.
        if final_crops.exists():
            shutil.rmtree(final_crops, ignore_errors=True)
        tmp_crops.replace(final_crops)
        ctx.storage.alphabet_source_path(profile_id).parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(tmp_pdf), str(ctx.storage.alphabet_source_path(profile_id)))

        record = {
            "schema_version": ALPHABET_SCHEMA_VERSION,
            "profile_id": profile_id,
            "expected": ALPHABET_SEQUENCE,
            "source": {
                "filename": original,
                "page_count": page_count,
                "size_bytes": len(data),
                "uploaded_at": utcnow_iso(),
            },
            "samples": samples,
            "used_line_groups": alignment.used_line_groups,
            "created_at": utcnow_iso(),
        }
        ctx.store.write_alphabet(profile_id, record)
        _mark_needs_retrain(ctx, profile_id)
        logger.info(
            "alphabet sheet stored for %s: %s glyphs, %s assigned",
            profile_id,
            len(glyphs),
            len(samples),
        )
    except Exception:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    return overview(ctx, profile_id)


def doc_page_count(path: Path, fallback: int) -> int:
    """Small helper kept separate so a broken PDF never masks the upload."""
    try:
        with fitz.open(path) as doc:
            return int(doc.page_count)
    except Exception:  # noqa: BLE001 - metadata only
        return fallback


def _has_active_job(ctx: AppContext, profile_id: str) -> bool:
    return any(
        job.get("profile_id") == profile_id and job.get("status") in {"queued", "running"}
        for job in ctx.store.active_jobs()
    )


def _mark_needs_retrain(ctx: AppContext, profile_id: str) -> None:
    profile = ctx.store.get_profile(profile_id)
    profile["needs_retrain"] = True
    profile["error"] = None
    ctx.store.save_profile(profile)


def _record(ctx: AppContext, profile_id: str) -> dict[str, Any] | None:
    ctx.store.get_profile(profile_id)
    return ctx.store.read_alphabet(profile_id)


def _sample_out(profile_id: str, sample: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": sample["id"],
        "char": sample.get("char") or "",
        "auto_char": sample.get("auto_char") or "",
        "expected_char": sample.get("expected_char") or "",
        "confirmed": bool(sample.get("confirmed")),
        "confidence": float(sample.get("confidence") or 0.0),
        "reason": sample.get("reason") or "",
        "group": sample.get("group") or "",
        "suspicious": bool(sample.get("suspicious")),
        "page_index": int(sample.get("page_index") or 0),
        "line_index": int(sample.get("line_index") or 0),
        "bbox": sample.get("bbox") or [],
        "image_url": f"/api/profiles/{profile_id}/alphabet/samples/{sample['id']}/image",
    }


def overview(ctx: AppContext, profile_id: str) -> dict[str, Any]:
    record = _record(ctx, profile_id)
    samples = (record or {}).get("samples") or []
    by_char: dict[str, list[dict[str, Any]]] = {}
    extras: list[dict[str, Any]] = []
    for sample in samples:
        char = sample.get("char") or ""
        if len(char) == 1 and char in ALPHABET_SEQUENCE:
            by_char.setdefault(char, []).append(sample)
        else:
            extras.append(sample)

    for items in by_char.values():
        items.sort(key=lambda s: (not s.get("confirmed"), -float(s.get("confidence") or 0.0)))

    groups: list[dict[str, Any]] = []
    missing: list[str] = []
    confirmed_chars = 0
    for key, label, chars in ALPHABET_GROUPS:
        letters = []
        for char in chars:
            candidates = by_char.get(char) or []
            sample = candidates[0] if candidates else None
            if sample is None:
                missing.append(char)
            elif sample.get("confirmed"):
                confirmed_chars += 1
            letters.append(
                {
                    "char": char,
                    "sample": _sample_out(profile_id, sample) if sample else None,
                    "duplicates": max(0, len(candidates) - 1),
                }
            )
        groups.append({"key": key, "label": label, "letters": letters})

    assigned = sum(
        1
        for s in samples
        if s.get("char") in ALPHABET_SEQUENCE and len(s.get("char") or "") == 1
    )
    confirmed_samples = sum(
        1
        for s in samples
        if s.get("confirmed")
        and len(s.get("char") or "") == 1
        and s.get("char") in ALPHABET_SEQUENCE
    )
    needs_review = bool(
        record
        and (
            assigned != len(ALPHABET_SEQUENCE)
            or confirmed_samples < len(ALPHABET_SEQUENCE)
            or extras
            or any(not s.get("confirmed") for s in samples if s.get("char"))
        )
    )
    status = "empty" if not record or not samples else ("review" if needs_review else "ready")
    return {
        "status": status,
        "expected": ALPHABET_SEQUENCE,
        "source": (record or {}).get("source"),
        "groups": groups,
        "extras": [_sample_out(profile_id, sample) for sample in extras],
        "missing": missing,
        "counts": {
            "detected": assigned,
            "confirmed": confirmed_samples,
            "confirmed_chars": confirmed_chars,
            "missing": len(missing),
            "extras": len(extras),
            "total": len(ALPHABET_SEQUENCE),
        },
        "used_line_groups": bool((record or {}).get("used_line_groups")),
        "updated_at": (record or {}).get("updated_at"),
    }


def summary(ctx: AppContext, profile_id: str) -> dict[str, Any]:
    record = _record(ctx, profile_id)
    if not record:
        return {
            "status": "empty",
            "detected": 0,
            "confirmed": 0,
            "missing": len(ALPHABET_SEQUENCE),
            "total": len(ALPHABET_SEQUENCE),
            "has_source": False,
        }
    samples = record.get("samples") or []
    assigned = {
        s.get("char")
        for s in samples
        if len(s.get("char") or "") == 1 and s.get("char") in ALPHABET_SEQUENCE
    }
    confirmed = {
        s.get("char")
        for s in samples
        if s.get("confirmed")
        and len(s.get("char") or "") == 1
        and s.get("char") in ALPHABET_SEQUENCE
    }
    missing = len(ALPHABET_SEQUENCE) - len(assigned)
    status = "ready" if len(confirmed) == len(ALPHABET_SEQUENCE) else "review"
    return {
        "status": status,
        "detected": len(assigned),
        "confirmed": len(confirmed),
        "missing": missing,
        "total": len(ALPHABET_SEQUENCE),
        "has_source": True,
    }


def update_sample(
    ctx: AppContext,
    profile_id: str,
    sample_id: str,
    *,
    char: str | None = None,
    confirmed: bool | None = None,
) -> dict[str, Any]:
    record = _record(ctx, profile_id)
    if not record:
        raise NotFoundError("This profile has no alphabet sheet.")
    sample = _find_sample(record, sample_id)
    if char is not None:
        cleaned = normalize_label(char or "")
        if len(cleaned) != 1 or cleaned not in CHAR_TO_INDEX or cleaned == " ":
            raise ValidationError("Choose exactly one letter, digit or supported symbol.")
        sample["char"] = cleaned
        # Typing a correction is an explicit confirmation unless the caller
        # says otherwise.
        sample["confirmed"] = True if confirmed is None else bool(confirmed)
        sample["reason"] = "manual"
    if confirmed is not None:
        if not sample.get("char"):
            raise ValidationError("Assign a character before confirming this glyph.")
        sample["confirmed"] = bool(confirmed)
    ctx.store.write_alphabet(profile_id, record)
    _mark_needs_retrain(ctx, profile_id)
    return _sample_out(profile_id, sample)


def delete_sample(ctx: AppContext, profile_id: str, sample_id: str) -> dict[str, Any]:
    record = _record(ctx, profile_id)
    if not record:
        raise NotFoundError("This profile has no alphabet sheet.")
    sample = _find_sample(record, sample_id)
    record["samples"] = [s for s in record.get("samples") or [] if s.get("id") != sample_id]
    ctx.store.write_alphabet(profile_id, record)
    _delete_crop(ctx, profile_id, sample)
    _mark_needs_retrain(ctx, profile_id)
    return overview(ctx, profile_id)


def confirm_all(ctx: AppContext, profile_id: str) -> dict[str, Any]:
    record = _record(ctx, profile_id)
    if not record:
        raise NotFoundError("This profile has no alphabet sheet.")
    for sample in record.get("samples") or []:
        if sample.get("char"):
            sample["confirmed"] = True
    ctx.store.write_alphabet(profile_id, record)
    _mark_needs_retrain(ctx, profile_id)
    return overview(ctx, profile_id)


def delete_sheet(ctx: AppContext, profile_id: str) -> dict[str, Any]:
    ctx.store.get_profile(profile_id)
    ctx.store.delete_alphabet(profile_id)
    shutil.rmtree(ctx.storage.alphabet_dir(profile_id), ignore_errors=True)
    _mark_needs_retrain(ctx, profile_id)
    return {"deleted": True}


def sample_image(ctx: AppContext, profile_id: str, sample_id: str) -> bytes:
    record = _record(ctx, profile_id)
    if not record:
        raise NotFoundError("This profile has no alphabet sheet.")
    sample = _find_sample(record, sample_id)
    path = _crop_path(ctx, profile_id, sample)
    ink = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if ink is None:
        raise NotFoundError("This alphabet glyph image is missing. Upload the sheet again.")
    # Stored crops use ink=255 on black; show the reviewer black ink on paper.
    natural = 255 - ink
    ok, encoded = cv2.imencode(".png", natural)
    if not ok:
        raise ProcessingError("The alphabet glyph could not be encoded.")
    return encoded.tobytes()


def has_confirmed(ctx: AppContext, profile_id: str) -> bool:
    record = _record(ctx, profile_id)
    if not record:
        return False
    return any(
        s.get("confirmed")
        and len(s.get("char") or "") == 1
        and s.get("char") in CHAR_TO_INDEX
        and s.get("char") != " "
        for s in record.get("samples") or []
    )


def letter_samples(ctx: AppContext, profile_id: str) -> list[RealLetter]:
    """Confirmed alphabet glyphs as high-weight recognizer training samples."""
    record = _record(ctx, profile_id)
    if not record:
        return []
    letters: list[RealLetter] = []
    for sample in record.get("samples") or []:
        char = sample.get("char") or ""
        if (
            not sample.get("confirmed")
            or len(char) != 1
            or char not in CHAR_TO_INDEX
            or char == " "
        ):
            continue
        path = _crop_path(ctx, profile_id, sample)
        ink = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if ink is None:
            continue
        normalized = normalize_with_geometry(ink)
        if normalized is None:
            continue
        image, _geometry = normalized
        letters.append(
            RealLetter(
                key=sample["id"],
                char=char,
                image=(image * 255).astype(np.uint8),
                weight=6.0,
            )
        )
    return letters


def letter_bank(
    ctx: AppContext, profile_id: str
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any] | None]:
    """Verified alphabet glyphs in the generation bank's sample format."""
    record = _record(ctx, profile_id)
    if not record:
        return {}, None
    chars: dict[str, list[dict[str, Any]]] = {}
    slants: list[float] = []
    strokes: list[float] = []
    x_heights: list[float] = []
    char_sizes: list[tuple[float, float]] = []
    ascenders: list[float] = []
    descenders: list[float] = []
    pages: set[int] = set()
    lines: set[str] = set()

    for sample in record.get("samples") or []:
        char = sample.get("char") or ""
        if not sample.get("confirmed") or len(char) != 1 or char not in COVERAGE_CHARS:
            continue
        path = _crop_path(ctx, profile_id, sample)
        ink = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if ink is None or not ink.any():
            continue
        xh = float(sample.get("x_height") or 20.0)
        if xh <= 2:
            continue
        tight_bbox = sample.get("tight_bbox") or [0, 0, 0, 0]
        baseline_local = float(sample.get("baseline") or 0.0) - float(tight_bbox[1])
        shape = mask_to_shape(ink, baseline_y=baseline_local, x_height=xh)
        if shape is None:
            continue
        min_x = shape.min_x
        subpaths = [[(px - min_x, py) for px, py in path_points] for path_points in shape.subpaths]
        chars.setdefault(char, []).append(
            {
                "id": sample["id"],
                "kind": "char",
                "label": char,
                "advance": round(shape.width + 0.1, 3),
                "width": round(shape.width, 3),
                "height": round(shape.height, 3),
                "vector": {
                    "subpaths": [
                        [[round(px, 3), round(py, 3)] for px, py in points]
                        for points in subpaths
                    ],
                    "width": round(shape.width, 3),
                    "height": round(shape.height, 3),
                    "points": shape.points,
                },
                # Written alone on the sheet, so it carries no word context.
                "context": {"prev": "", "next": "", "position": "only"},
                "quality": 0.99,
                "confidence": 0.99,
                "verified": True,
                "source": {
                    "alphabet": True,
                    "sample_id": sample["id"],
                    "page_index": sample.get("page_index"),
                    "line_index": sample.get("line_index"),
                    "bbox": sample.get("bbox"),
                },
            }
        )
        slant = estimate_slant(ink, baseline_local, xh)
        if slant is not None:
            slants.append(slant)
        stroke = estimate_stroke_width(ink, xh)
        if stroke is not None:
            strokes.append(stroke)
        x_heights.append(xh)
        char_sizes.append((shape.width, shape.height))
        ascenders.append(max(0.0, -shape.min_y))
        descenders.append(max(0.0, shape.max_y))
        pages.add(int(sample.get("page_index") or 0))
        lines.add(str(sample.get("line_key") or ""))

    style: dict[str, Any] | None = None
    if chars:
        style = measure_style(
            slant_samples=slants,
            stroke_samples=strokes,
            x_heights=x_heights,
            line_spacings=[],
            char_spacings=[],
            word_spacings=[],
            baseline_jitters=[],
            char_widths=[size[0] for size in char_sizes],
            char_heights=[size[1] for size in char_sizes],
            char_sizes=char_sizes,
            ascenders=ascenders,
            descenders=descenders,
            ink_colors=[],
            ink_darkness=[],
            analyzed_lines=len(lines),
            analyzed_words=len(char_sizes),
            source_pages=len(pages),
        ).to_dict()
    return chars, style


def merge_letters_into_bank(
    bank: dict[str, Any],
    metadata: dict[str, Any],
    letter_chars: dict[str, list[dict[str, Any]]],
    letter_style: dict[str, Any] | None,
    *,
    max_samples_per_char: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Add alphabet glyphs to a bank built from whole words and refresh coverage."""
    from app.handwriting.bank import cap_samples

    chars = bank.setdefault("chars", {})
    for char, samples in letter_chars.items():
        existing = list(chars.get(char) or [])
        existing.extend(samples)
        chars[char] = cap_samples(existing, max_samples_per_char)
    bank["chars"] = {ch: chars[ch] for ch in sorted(chars)}

    counts = {ch: len(bank["chars"].get(ch, [])) for ch in COVERAGE_CHARS}
    present = [ch for ch in COVERAGE_CHARS if counts[ch] > 0]
    missing = [ch for ch in COVERAGE_CHARS if counts[ch] == 0]
    coverage_percent = round(100.0 * len(present) / len(COVERAGE_CHARS), 1)
    coverage = {
        "counts": counts,
        "present": present,
        "missing": missing,
        "percent": coverage_percent,
    }
    bank["coverage"] = coverage

    char_count = sum(len(samples) for samples in bank["chars"].values())
    word_count = sum(len(samples) for samples in (bank.get("words") or {}).values())
    stats = bank.setdefault("stats", {})
    stats["char_samples"] = char_count
    stats["word_samples"] = word_count
    stats["alphabet_samples"] = sum(len(samples) for samples in letter_chars.values())

    sample_groups = bank.setdefault("sample_groups", {"characters": [], "words": []})
    sample_groups["characters"] = [
        {
            "label": ch,
            "count": len(bank["chars"][ch]),
            "kind": "char",
            "sample_ids": [s["id"] for s in bank["chars"][ch][:4]],
        }
        for ch in COVERAGE_CHARS
        if bank["chars"].get(ch)
    ]

    warnings = [
        warning
        for warning in (bank.get("warnings") or [])
        if warning.get("code") not in {"missing_characters", "no_labelled_samples", "low_coverage"}
    ]
    letters_missing = [ch for ch in missing if ch.isalnum()]
    if letters_missing:
        warnings.append(
            {
                "code": "missing_characters",
                "severity": "warning" if any(ch.islower() for ch in letters_missing) else "info",
                "message": (
                    f"{len(letters_missing)} letters/digits still have no sample. Add them to the "
                    "alphabet sheet or write them on a reference page."
                ),
                "details": {
                    "lowercase": [c for c in missing if c.islower()],
                    "uppercase": [c for c in missing if c.isupper()],
                    "digits": [c for c in missing if c.isdigit()],
                    "punctuation": [c for c in missing if not c.isalnum()],
                },
            }
        )
    if coverage_percent < 60:
        warnings.append(
            {
                "code": "low_coverage",
                "severity": "warning",
                "message": (
                    f"Character coverage is {coverage_percent}%. Add an alphabet sheet or more "
                    "varied reference pages for better unseen-word results."
                ),
            }
        )
    if char_count == 0 and word_count == 0:
        warnings.append(
            {
                "code": "no_labelled_samples",
                "severity": "error",
                "message": (
                    "No labelled handwriting samples were found. Add an alphabet sheet or verify "
                    "words on the Model check page, then retrain."
                ),
            }
        )
    bank["warnings"] = warnings

    if not metadata.get("page_count") and letter_style:
        bank["style"] = letter_style

    metadata.update(
        {
            "char_sample_count": char_count,
            "word_sample_count": word_count,
            "sample_count": char_count + word_count,
            "coverage_percent": coverage_percent,
            "coverage": coverage,
            "warnings": warnings,
            "sample_groups": sample_groups,
            "model_status": "trained" if (char_count or word_count) else "insufficient",
            "alphabet_samples": stats["alphabet_samples"],
        }
    )
    if letter_style:
        metadata["style"] = bank.get("style")
    return bank, metadata


def _find_sample(record: dict[str, Any], sample_id: str) -> dict[str, Any]:
    for sample in record.get("samples") or []:
        if sample.get("id") == sample_id:
            return sample
    raise NotFoundError("Alphabet glyph not found.")


def _crop_path(ctx: AppContext, profile_id: str, sample: dict[str, Any]) -> Path:
    relpath = sample.get("image_relpath")
    if relpath:
        return ctx.storage.absolute(relpath)
    return ctx.storage.alphabet_crop_path(profile_id, sample["id"])


def _delete_crop(ctx: AppContext, profile_id: str, sample: dict[str, Any]) -> None:
    try:
        _crop_path(ctx, profile_id, sample).unlink(missing_ok=True)
    except Exception:  # noqa: BLE001 - best effort cleanup
        logger.warning("could not delete alphabet crop %s", sample.get("id"))
