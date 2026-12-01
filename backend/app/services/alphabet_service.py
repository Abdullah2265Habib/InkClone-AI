"""Alphabet sheet: labelled samples of every character in the writer's hand.

The current sheet has **one row per character**, in the order of
``ALPHABET_SEQUENCE`` (a–z, A–Z, 0–9, then special characters), each row
holding about ``ALPHABET_SAMPLES_PER_CHAR`` samples of that character. Rows are
found with a dedicated detector (:mod:`app.pdf_processing.glyph_rows`) that
keeps rows of tiny marks such as ``.`` or ``-``, and each row is labelled by
its position. The older layout (a–z A–Z 0–9 once each, as separate words) is
still recognised.

Confirmed samples become recognizer supervision – as lone letters and as
words composed from them (:mod:`app.ml.compose`) – and verified glyphs for
handwriting generation.
"""

from __future__ import annotations

import hashlib
import shutil
from collections import Counter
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
    ALPHABET_LEGACY_SEQUENCE,
    ALPHABET_SAMPLES_PER_CHAR,
    ALPHABET_SCHEMA_VERSION,
    ALPHABET_SEQUENCE,
    COVERAGE_CHARS,
)
from app.core.errors import ConflictError, NotFoundError, ProcessingError, ValidationError
from app.core.logging import get_logger
from app.handwriting.style import estimate_slant, estimate_stroke_width, measure_style
from app.ml.alphabet import (
    GlyphCandidate,
    RealLetter,
    align_glyphs,
    assign_rows,
    char_group,
    relabel_rows,
)
from app.ml.charset import CHAR_TO_INDEX, normalize_label
from app.ml.compose import WriterMetrics, baseline_offset
from app.ml.images import normalize_with_geometry
from app.pdf_processing.glyph_rows import GlyphRow, segment_glyph_rows
from app.pdf_processing.preprocess import preprocess_page
from app.pdf_processing.render import render_page, validate_pdf_bytes
from app.pdf_processing.vectorize import mask_to_shape
from app.services.storage import safe_pdf_name
from app.store.local_store import utcnow_iso

logger = get_logger(__name__)

MAX_SUSPICIOUS_WIDTH_XH = 3.2
MAX_SUSPICIOUS_HEIGHT_XH = 4.2
# A lone letter fills its tight box far more than a word does: "a" can be ~0.55
# dense and a vertical stroke like "l" is ~0.99. The general writing filter's
# 0.48 ceiling would drop most of a genuine sheet, so glyphs get their own rule.
MAX_GLYPH_DENSITY = 0.72
MAX_BAR_ASPECT = 0.4
# A glyph this much wider than the others in its row is probably two samples
# written too close together.
MERGED_WIDTH_RATIO = 1.9
# The legacy sheet has a few long rows of different characters.
LEGACY_MAX_ROWS = 6
LEGACY_MIN_GLYPHS_PER_ROW = 14


def _looks_like_glyph(crop: np.ndarray, letter_height: float) -> bool:
    """Accept a single handwritten character but still reject solid blobs.

    Small marks (``.``, ``,``, ``'``, ``-``) are always accepted: they are
    dense by nature and are exactly what the special-character rows contain.
    For larger glyphs, density alone cannot separate a dense letter from a
    filled shape, so high density is only allowed for bar-like glyphs (``l``,
    ``i``, ``1``, ``I``). Everything else keeps the distance-transform check
    that rejects thick filled shapes.
    """
    ys, xs = np.nonzero(crop)
    if len(xs) < 6:
        return False
    height = float(ys.max() - ys.min() + 1)
    width = float(xs.max() - xs.min() + 1)
    if max(height, width) <= 0.55 * letter_height:
        return True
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
    line_index: int  # row on its page
    row_index: int  # row across the whole sheet
    line_key: str
    wid: int
    bbox: tuple[int, int, int, int]
    x_height: float
    width_xh: float
    height_xh: float
    ink: np.ndarray  # uint8, 255 = ink
    sample_id: str
    crop_name: str
    merged: bool = False


def _sid(profile_id: str, page_index: int, line_index: int, wid: int) -> str:
    digest = hashlib.sha1(
        f"{profile_id}|{page_index}|{line_index}|{wid}".encode()
    ).hexdigest()
    return f"ags_{digest[:18]}"


def _extract_rows(
    profile_id: str,
    source_path: Path,
    *,
    render_dpi: int,
    max_page_pixels: int,
    deskew_max_degrees: float,
) -> list[list[_ExtractedGlyph]]:
    """Render the sheet and return its rows of glyph crops, in reading order."""
    try:
        doc = fitz.open(source_path)
    except Exception as exc:  # noqa: BLE001 - corrupted upload
        raise ProcessingError("The alphabet PDF could not be opened.") from exc

    pages: list[tuple[int, np.ndarray, list[GlyphRow], float]] = []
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
            page_rows, letter_height = segment_glyph_rows(pre.mask)
            pages.append((page_index, pre.mask, page_rows, letter_height))
    finally:
        doc.close()

    # A page of only special characters has no letters to measure: segment it
    # again with the letter height of the rest of the sheet.
    if len(pages) >= 2:
        sheet_height = float(np.median([page[3] for page in pages]))
        for i, (page_index, mask, _page_rows, letter_height) in enumerate(pages):
            if abs(letter_height - sheet_height) > 0.25 * sheet_height:
                page_rows, _ = segment_glyph_rows(mask, sheet_height)
                pages[i] = (page_index, mask, page_rows, sheet_height)

    rows: list[list[_ExtractedGlyph]] = []
    count = 0
    for page_index, _mask, page_rows, letter_height in pages:
        xh = max(6.0, float(letter_height))
        for line_index, page_row in enumerate(page_rows):
            kept: list[_ExtractedGlyph] = []
            widths = [g.w for g in page_row.glyphs]
            median_width = float(np.median(widths)) if widths else 0.0
            for wid, box in enumerate(page_row.glyphs):
                if not _looks_like_glyph(box.ink, xh):
                    continue
                width_xh = box.w / xh
                height_xh = box.h / xh
                # A letter is never this wide/tall: large graphics are noise.
                if width_xh > 6.0 or height_xh > 5.5:
                    continue
                sample_id = _sid(profile_id, page_index, line_index, wid)
                kept.append(
                    _ExtractedGlyph(
                        index=count,
                        page_index=page_index,
                        line_index=line_index,
                        row_index=len(rows),
                        line_key=f"{page_index}:{line_index}",
                        wid=wid,
                        bbox=(box.x, box.y, box.w, box.h),
                        x_height=xh,
                        width_xh=round(width_xh, 3),
                        height_xh=round(height_xh, 3),
                        ink=box.ink,
                        sample_id=sample_id,
                        crop_name=f"{sample_id}.png",
                        merged=(
                            len(widths) >= 3
                            and box.w > MERGED_WIDTH_RATIO * median_width
                            and box.w > 0.8 * xh
                        ),
                    )
                )
                count += 1
            if kept:
                rows.append(kept)
    return rows


def _is_legacy_layout(rows: list[list[_ExtractedGlyph]]) -> bool:
    if not rows or len(rows) > LEGACY_MAX_ROWS:
        return False
    return float(np.median([len(row) for row in rows])) >= LEGACY_MIN_GLYPHS_PER_ROW


def _sample_record(
    glyph: _ExtractedGlyph,
    *,
    char: str,
    expected_char: str,
    confirmed: bool,
    confidence: float,
    reason: str,
    group: str,
    image_relpath: str,
    row_index: int | None,
) -> dict[str, Any]:
    return {
        "id": glyph.sample_id,
        "order": glyph.index,
        "char": char,
        "auto_char": char,
        "expected_char": expected_char,
        "confirmed": bool(confirmed),
        "confidence": round(float(confidence), 3),
        "reason": reason,
        "group": group,
        "suspicious": bool(
            glyph.merged
            or glyph.width_xh > MAX_SUSPICIOUS_WIDTH_XH
            or glyph.height_xh > MAX_SUSPICIOUS_HEIGHT_XH
        ),
        "page_index": glyph.page_index,
        "line_index": glyph.line_index,
        "line_key": glyph.line_key,
        "row_index": row_index,
        "wid": glyph.wid,
        "bbox": list(glyph.bbox),
        "tight_bbox": list(glyph.bbox),
        "x_height": round(glyph.x_height, 2),
        "width_xh": glyph.width_xh,
        "height_xh": glyph.height_xh,
        "image_relpath": image_relpath,
        "created_at": utcnow_iso(),
    }


def _legacy_samples(
    ctx: AppContext, profile_id: str, glyphs: list[_ExtractedGlyph]
) -> tuple[list[dict[str, Any]], bool]:
    """One character per glyph, aligned to a–z A–Z 0–9 (the first layout)."""
    alignment = align_glyphs(
        [GlyphCandidate(index=g.index, line_key=g.line_key) for g in glyphs]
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
        samples.append(
            _sample_record(
                glyph,
                char=clean,
                expected_char=clean,
                confirmed=assignment.reason == "exact" and not glyph.merged,
                confidence=assignment.confidence,
                reason=assignment.reason,
                group=assignment.group,
                image_relpath=ctx.storage.relative(final_crops / glyph.crop_name),
                row_index=None,
            )
        )
    for glyph_index in alignment.extra_glyph_indices:
        glyph = glyphs[glyph_index]
        samples.append(
            _sample_record(
                glyph,
                char="",
                expected_char="",
                confirmed=False,
                confidence=0.0,
                reason="extra",
                group="extra",
                image_relpath=ctx.storage.relative(final_crops / glyph.crop_name),
                row_index=None,
            )
        )
    return samples, alignment.used_line_groups


def _row_samples(
    ctx: AppContext, profile_id: str, rows: list[list[_ExtractedGlyph]]
) -> list[dict[str, Any]]:
    """Every glyph in row ``i`` is a sample of ``ALPHABET_SEQUENCE[i]``."""
    final_crops = ctx.storage.alphabet_crops_dir(profile_id)
    samples: list[dict[str, Any]] = []
    for assignment, row in zip(assign_rows(len(rows)), rows, strict=False):
        trusted = assignment.reason in {"exact", "prefix"}
        for glyph in row:
            samples.append(
                _sample_record(
                    glyph,
                    char=assignment.char,
                    expected_char=assignment.char,
                    confirmed=trusted and bool(assignment.char) and not glyph.merged,
                    confidence=assignment.confidence if not glyph.merged else 0.4,
                    reason=assignment.reason,
                    group=assignment.group,
                    image_relpath=ctx.storage.relative(final_crops / glyph.crop_name),
                    row_index=assignment.row_index,
                )
            )
    return samples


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
        rows = _extract_rows(
            profile_id,
            tmp_pdf,
            render_dpi=ctx.settings.render_dpi,
            max_page_pixels=ctx.settings.max_page_pixels,
            deskew_max_degrees=ctx.settings.deskew_max_degrees,
        )
        glyphs = [glyph for row in rows for glyph in row]
        if not glyphs:
            raise ValidationError(
                "No characters were found on the alphabet sheet. Write one row per character "
                "with clear space between the samples and a blank line between rows."
            )

        if _is_legacy_layout(rows):
            layout = "legacy"
            expected = ALPHABET_LEGACY_SEQUENCE
            samples, used_line_groups = _legacy_samples(ctx, profile_id, glyphs)
        else:
            layout = "rows"
            expected = ALPHABET_SEQUENCE
            samples = _row_samples(ctx, profile_id, rows)
            used_line_groups = True

        for glyph in glyphs:
            cv2.imwrite(str(tmp_crops / glyph.crop_name), glyph.ink)

        # Read the page count while the temporary source still exists.
        page_count = doc_page_count(tmp_pdf, 1)

        # Replace the previous sheet only after extraction succeeded.
        final_crops = ctx.storage.alphabet_crops_dir(profile_id)
        if final_crops.exists():
            shutil.rmtree(final_crops, ignore_errors=True)
        tmp_crops.replace(final_crops)
        # The PDF itself lives with the profile's other PDFs, in its own
        # dataset/<folder>/alphabet/ subfolder; it replaces the previous sheet.
        _delete_source_pdf(ctx, profile_id, ctx.store.read_alphabet(profile_id))
        source_path = _alphabet_pdf_target(ctx, profile_id, original)
        shutil.move(str(tmp_pdf), str(source_path))

        record = {
            "schema_version": ALPHABET_SCHEMA_VERSION,
            "profile_id": profile_id,
            "layout": layout,
            "expected": expected,
            "row_count": len(rows),
            "source": {
                "filename": original,
                "dataset_relpath": ctx.storage.dataset_relative(source_path),
                "page_count": page_count,
                "size_bytes": len(data),
                "uploaded_at": utcnow_iso(),
            },
            "samples": samples,
            "used_line_groups": used_line_groups,
            "created_at": utcnow_iso(),
        }
        ctx.store.write_alphabet(profile_id, record)
        _mark_needs_retrain(ctx, profile_id)
        logger.info(
            "alphabet sheet stored for %s: layout=%s rows=%s glyphs=%s",
            profile_id,
            layout,
            len(rows),
            len(glyphs),
        )
    except Exception:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    return overview(ctx, profile_id)


def _alphabet_folder(ctx: AppContext, profile_id: str) -> Path:
    from app.services.training_service import ensure_dataset_folder

    folder = ensure_dataset_folder(ctx, ctx.store.get_profile(profile_id))
    return ctx.storage.alphabet_dataset_folder(folder)


def _alphabet_pdf_target(ctx: AppContext, profile_id: str, original: str) -> Path:
    folder = _alphabet_folder(ctx, profile_id)
    name = safe_pdf_name(original)
    candidate = folder / name
    counter = 2
    while candidate.exists():
        candidate = folder / f"{Path(name).stem} ({counter}).pdf"
        counter += 1
    return candidate


def source_pdf_path(
    ctx: AppContext, profile_id: str, record: dict[str, Any] | None
) -> Path | None:
    """Where the sheet's PDF is: the dataset folder, or older app storage."""
    relpath = ((record or {}).get("source") or {}).get("dataset_relpath")
    if relpath:
        try:
            return ctx.storage.dataset_absolute(relpath)
        except Exception:  # noqa: BLE001 - malformed path in an old record
            return None
    legacy = ctx.storage.alphabet_source_path(profile_id)
    return legacy if legacy.exists() else None


def _delete_source_pdf(ctx: AppContext, profile_id: str, record: dict[str, Any] | None) -> None:
    path = source_pdf_path(ctx, profile_id, record)
    if path is None:
        return
    try:
        path.unlink(missing_ok=True)
    except OSError:
        logger.warning("could not delete the previous alphabet PDF %s", path)


def migrate_alphabet_source(ctx: AppContext, profile_id: str) -> bool:
    """Move a sheet PDF kept in app storage by older versions into
    ``dataset/<folder>/alphabet/``. Returns True when a file was moved."""
    record = ctx.store.read_alphabet(profile_id)
    legacy = ctx.storage.alphabet_source_path(profile_id)
    if not record or not legacy.exists():
        return False
    source = record.setdefault("source", {})
    if source.get("dataset_relpath"):
        return False
    target = _alphabet_pdf_target(ctx, profile_id, source.get("filename") or "alphabet.pdf")
    shutil.move(str(legacy), str(target))
    source["dataset_relpath"] = ctx.storage.dataset_relative(target)
    ctx.store.write_alphabet(profile_id, record)
    logger.info("moved the alphabet PDF of %s into %s", profile_id, target.parent)
    return True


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


def _expected(record: dict[str, Any] | None) -> str:
    expected = (record or {}).get("expected")
    return expected if isinstance(expected, str) and expected else ALPHABET_SEQUENCE


def _is_labelled(sample: dict[str, Any]) -> bool:
    char = sample.get("char") or ""
    return len(char) == 1 and char in CHAR_TO_INDEX and char != " "


def _sample_out(profile_id: str, sample: dict[str, Any]) -> dict[str, Any]:
    row_index = sample.get("row_index")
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
        "row_index": int(row_index) if row_index is not None else None,
        "bbox": sample.get("bbox") or [],
        "image_url": f"/api/profiles/{profile_id}/alphabet/samples/{sample['id']}/image",
    }


def _row_chars(samples: list[dict[str, Any]]) -> dict[int, str]:
    """The character each row is labelled with (its most common label)."""
    by_row: dict[int, Counter[str]] = {}
    for sample in samples:
        row = sample.get("row_index")
        if row is None:
            continue
        by_row.setdefault(int(row), Counter())[sample.get("char") or ""] += 1
    return {row: counts.most_common(1)[0][0] for row, counts in by_row.items()}


def overview(ctx: AppContext, profile_id: str) -> dict[str, Any]:
    record = _record(ctx, profile_id)
    expected = _expected(record)
    samples = (record or {}).get("samples") or []
    by_char: dict[str, list[dict[str, Any]]] = {}
    extras: list[dict[str, Any]] = []
    for sample in samples:
        char = sample.get("char") or ""
        if _is_labelled(sample):
            by_char.setdefault(char, []).append(sample)
        else:
            extras.append(sample)

    def sort_key(sample: dict[str, Any]) -> tuple[Any, ...]:
        return (
            sample.get("row_index") if sample.get("row_index") is not None else -1,
            int(sample.get("order") or 0),
        )

    groups: list[dict[str, Any]] = []
    missing: list[str] = []
    confirmed_chars = 0
    listed: set[str] = set()
    for key, label, chars in ALPHABET_GROUPS:
        letters = []
        for char in chars:
            candidates = sorted(by_char.get(char) or [], key=sort_key)
            if char not in expected and not candidates:
                continue
            listed.add(char)
            confirmed_count = sum(1 for s in candidates if s.get("confirmed"))
            if not candidates:
                missing.append(char)
            elif confirmed_count:
                confirmed_chars += 1
            best = sorted(
                candidates,
                key=lambda s: (not s.get("confirmed"), -float(s.get("confidence") or 0.0)),
            )
            rows = sorted(
                {int(s["row_index"]) for s in candidates if s.get("row_index") is not None}
            )
            letters.append(
                {
                    "char": char,
                    "sample": _sample_out(profile_id, best[0]) if best else None,
                    "samples": [_sample_out(profile_id, s) for s in candidates],
                    "count": len(candidates),
                    "confirmed": confirmed_count,
                    "rows": rows,
                    "duplicates": max(0, len(candidates) - 1),
                }
            )
        if letters:
            groups.append({"key": key, "label": label, "letters": letters})
    # Characters typed in by the writer that are not part of the sheet order.
    others = sorted(char for char in by_char if char not in listed)
    if others:
        letters = []
        for char in others:
            candidates = sorted(by_char[char], key=sort_key)
            confirmed_count = sum(1 for s in candidates if s.get("confirmed"))
            confirmed_chars += 1 if confirmed_count else 0
            letters.append(
                {
                    "char": char,
                    "sample": _sample_out(profile_id, candidates[0]),
                    "samples": [_sample_out(profile_id, s) for s in candidates],
                    "count": len(candidates),
                    "confirmed": confirmed_count,
                    "rows": sorted(
                        {int(s["row_index"]) for s in candidates if s.get("row_index") is not None}
                    ),
                    "duplicates": max(0, len(candidates) - 1),
                }
            )
        groups.append({"key": "other", "label": "Other characters", "letters": letters})

    labelled = [s for s in samples if _is_labelled(s)]
    confirmed_samples = sum(1 for s in labelled if s.get("confirmed"))
    expected_confirmed = sum(
        1 for char in expected if any(s.get("confirmed") for s in by_char.get(char) or [])
    )
    needs_review = bool(
        record
        and (
            expected_confirmed < len(expected)
            or extras
            or any(not s.get("confirmed") for s in labelled)
        )
    )
    status = "empty" if not record or not samples else ("review" if needs_review else "ready")
    layout = (record or {}).get("layout") or ("legacy" if record else "rows")
    row_count = int((record or {}).get("row_count") or 0)
    return {
        "status": status,
        "layout": layout,
        "expected": expected,
        "samples_per_char": ALPHABET_SAMPLES_PER_CHAR,
        "source": (record or {}).get("source"),
        "groups": groups,
        "extras": [_sample_out(profile_id, sample) for sample in sorted(extras, key=sort_key)],
        "missing": missing,
        "counts": {
            "detected": sum(1 for char in expected if by_char.get(char)),
            "confirmed": confirmed_samples,
            "confirmed_chars": confirmed_chars,
            "missing": len(missing),
            "extras": len(extras),
            "total": len(expected),
            "samples": len(labelled),
            "rows": row_count,
            "expected_rows": len(expected) if layout == "rows" else 0,
        },
        "used_line_groups": bool((record or {}).get("used_line_groups")),
        "updated_at": (record or {}).get("updated_at"),
    }


def summary(ctx: AppContext, profile_id: str) -> dict[str, Any]:
    record = _record(ctx, profile_id)
    expected = _expected(record)
    if not record:
        return {
            "status": "empty",
            "detected": 0,
            "confirmed": 0,
            "missing": len(expected),
            "total": len(expected),
            "samples": 0,
            "has_source": False,
        }
    samples = record.get("samples") or []
    assigned = {s.get("char") for s in samples if _is_labelled(s) and s.get("char") in expected}
    confirmed = {
        s.get("char")
        for s in samples
        if s.get("confirmed") and _is_labelled(s) and s.get("char") in expected
    }
    status = "ready" if len(confirmed) == len(expected) else "review"
    return {
        "status": status,
        "detected": len(assigned),
        "confirmed": len(confirmed),
        "missing": len(expected) - len(assigned),
        "total": len(expected),
        "samples": sum(1 for s in samples if s.get("confirmed") and _is_labelled(s)),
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
        cleaned = _clean_char(char)
        sample["char"] = cleaned
        sample["group"] = char_group(cleaned)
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


def _clean_char(char: str) -> str:
    cleaned = normalize_label(char or "")
    if len(cleaned) != 1 or cleaned not in CHAR_TO_INDEX or cleaned == " ":
        raise ValidationError("Choose exactly one letter, digit or supported symbol.")
    return cleaned


def update_row(
    ctx: AppContext,
    profile_id: str,
    row_index: int,
    *,
    char: str | None = None,
    shift_following: bool = False,
    confirmed: bool | None = None,
) -> dict[str, Any]:
    """Relabel and/or confirm every glyph of one sheet row.

    ``shift_following`` continues the character sequence from this row on, so
    a missed, split or merged row is fixed with one correction.
    """
    record = _record(ctx, profile_id)
    if not record:
        raise NotFoundError("This profile has no alphabet sheet.")
    samples = record.get("samples") or []
    row_chars = _row_chars(samples)
    if row_index not in row_chars:
        raise NotFoundError("This row is not on the alphabet sheet.")
    expected = _expected(record)

    if char is not None:
        cleaned = _clean_char(char) if char else ""
        updated = relabel_rows(
            row_chars, row_index, cleaned, shift_following=shift_following, expected=expected
        )
        for sample in samples:
            row = sample.get("row_index")
            if row is None or int(row) not in updated or updated[int(row)] == row_chars[int(row)]:
                continue
            new_char = updated[int(row)]
            sample["char"] = new_char
            sample["group"] = char_group(new_char) if new_char else "extra"
            sample["reason"] = "manual" if int(row) == row_index else "shifted"
            sample["confidence"] = 0.95 if int(row) == row_index else 0.7
            # The writer looked at this row; shifted rows still wait for a check.
            sample["confirmed"] = bool(new_char) and int(row) == row_index
        if cleaned:
            for sample in samples:
                if sample.get("row_index") == row_index and sample.get("char"):
                    sample["confirmed"] = True if confirmed is None else bool(confirmed)
    if confirmed is not None:
        for sample in samples:
            if sample.get("row_index") == row_index and sample.get("char"):
                sample["confirmed"] = bool(confirmed)
    ctx.store.write_alphabet(profile_id, record)
    _mark_needs_retrain(ctx, profile_id)
    return overview(ctx, profile_id)


def delete_row(
    ctx: AppContext, profile_id: str, row_index: int, *, shift_following: bool = False
) -> dict[str, Any]:
    """Drop one detected row (a stray mark or half of a split row).

    With ``shift_following`` every later row takes the label of the row above
    it, i.e. the labels move up one row and the deleted row's character goes
    to the next row. Earlier corrections further down are kept.
    """
    record = _record(ctx, profile_id)
    if not record:
        raise NotFoundError("This profile has no alphabet sheet.")
    samples = record.get("samples") or []
    row_chars = _row_chars(samples)
    if row_index not in row_chars:
        raise NotFoundError("This row is not on the alphabet sheet.")
    removed = [s for s in samples if s.get("row_index") == row_index]
    samples = [s for s in samples if s.get("row_index") != row_index]
    record["samples"] = samples
    for sample in removed:
        _delete_crop(ctx, profile_id, sample)

    if shift_following:
        ordered = sorted(row_chars)
        later = [row for row in ordered if row > row_index]
        previous = [row_index, *later[:-1]]
        new_chars = {row: row_chars[prev] for row, prev in zip(later, previous, strict=True)}
        for sample in samples:
            row = sample.get("row_index")
            if row is None or int(row) not in new_chars:
                continue
            new_char = new_chars[int(row)]
            if new_char == sample.get("char"):
                continue
            sample["char"] = new_char
            sample["group"] = char_group(new_char) if new_char else "extra"
            sample["reason"] = "shifted"
            sample["confidence"] = 0.7
            sample["confirmed"] = False
    ctx.store.write_alphabet(profile_id, record)
    _mark_needs_retrain(ctx, profile_id)
    return overview(ctx, profile_id)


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
    _delete_source_pdf(ctx, profile_id, ctx.store.read_alphabet(profile_id))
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
    return any(s.get("confirmed") and _is_labelled(s) for s in record.get("samples") or [])


def _confirmed_inks(
    ctx: AppContext, profile_id: str, record: dict[str, Any]
) -> list[tuple[dict[str, Any], np.ndarray]]:
    out: list[tuple[dict[str, Any], np.ndarray]] = []
    for sample in record.get("samples") or []:
        if not sample.get("confirmed") or not _is_labelled(sample):
            continue
        ink = cv2.imread(str(_crop_path(ctx, profile_id, sample)), cv2.IMREAD_GRAYSCALE)
        if ink is None or not ink.any():
            continue
        ys, xs = np.nonzero(ink > 32)
        out.append((sample, ink[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]))
    return out


def letter_samples(ctx: AppContext, profile_id: str) -> list[RealLetter]:
    """Confirmed alphabet glyphs as recognizer training samples.

    Each carries both the normalized image (a lone-letter training sample) and
    the original-size ink, from which the trainer composes whole words.
    """
    record = _record(ctx, profile_id)
    if not record:
        return []
    confirmed = _confirmed_inks(ctx, profile_id, record)
    per_char = Counter(sample["char"] for sample, _ink in confirmed)
    letters: list[RealLetter] = []
    for sample, ink in confirmed:
        normalized = normalize_with_geometry(ink)
        if normalized is None:
            continue
        image, _geometry = normalized
        # One glyph per character gets a high weight; with ten samples each
        # the total supervision per character stays similar.
        weight = float(np.clip(6.0 / np.sqrt(per_char[sample["char"]]), 2.0, 6.0))
        letters.append(
            RealLetter(
                key=sample["id"],
                char=sample["char"],
                image=(image * 255).astype(np.uint8),
                weight=weight,
                ink=ink,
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
    confirmed = [
        (sample, ink)
        for sample, ink in _confirmed_inks(ctx, profile_id, record)
        if sample["char"] in COVERAGE_CHARS
    ]
    if not confirmed:
        return {}, None
    # Vertical placement comes from the character class and the writer's own
    # x-height, cap height and descender depth, measured over all glyphs.
    metrics = WriterMetrics.from_glyphs([(sample["char"], ink) for sample, ink in confirmed])
    xh = metrics.x_height
    chars: dict[str, list[dict[str, Any]]] = {}
    slants: list[float] = []
    strokes: list[float] = []
    x_heights: list[float] = []
    char_sizes: list[tuple[float, float]] = []
    ascenders: list[float] = []
    descenders: list[float] = []
    pages: set[int] = set()
    lines: set[str] = set()

    for sample, ink in confirmed:
        char = sample["char"]
        baseline_local = baseline_offset(char, float(ink.shape[0]), metrics)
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
        if char.isalpha():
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
