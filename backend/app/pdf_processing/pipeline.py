"""PDF-to-pages processing pipeline.

Responsibilities:
  * render pages at a bounded resolution
  * clean/deskew and store masks and page images
  * detect lines/words and estimate baseline/x-height
  * optionally transcribe lines with the local handwriting OCR engine
  * persist reviewable page records

OCR never invents a transcription: low-confidence text is stored with its
score so the review UI can flag it, and unlabelled lines remain unlabelled.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import cv2
import fitz
import numpy as np

from app.core.config import Settings
from app.core.errors import ProcessingError, ValidationError
from app.core.logging import get_logger
from app.pdf_processing.ocr import OcrEngine, get_ocr_engine
from app.pdf_processing.preprocess import preprocess_page
from app.pdf_processing.render import render_page
from app.pdf_processing.segment import LineBox, detect_lines, detect_words
from app.services.storage import Storage
from app.store.local_store import LocalStore, _new_id, utcnow_iso

logger = get_logger(__name__)


@dataclass
class DocumentProcessResult:
    pages: list[dict[str, Any]]
    total_lines: int
    ocr_lines: int
    failed_pages: int
    blank_pages: int


def _write_jpeg(path, image_bgr: np.ndarray, quality: int = 88) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(path), image_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise ProcessingError("A processed page image could not be saved.")


def _write_mask(path, mask: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), mask):
        raise ProcessingError("A processed page mask could not be saved.")


def _rotate_rgb(rgb: np.ndarray, angle: float) -> np.ndarray:
    if abs(angle) < 0.01:
        return rgb
    h, w = rgb.shape[:2]
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(
        rgb,
        matrix,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )


def _stabilize_lines(mask: np.ndarray, lines: list[LineBox]) -> list[LineBox]:
    """Clamp per-line x-height to the page distribution and re-split words."""
    usable = [line for line in lines if line.words]
    if not usable:
        return []
    page_xh = float(np.median([line.x_height for line in usable]))
    stabilized: list[LineBox] = []
    for line in usable:
        xh = float(np.clip(line.x_height, 0.55 * page_xh, 1.75 * page_xh))
        line.x_height = xh
        line.words = detect_words(mask, line.bbox, xh)
        if line.words:
            stabilized.append(line)
    return stabilized


def _line_crop(
    rgb: np.ndarray, line: LineBox, pad_ratio: float = 0.28
) -> np.ndarray | None:
    x, y, w, h = line.bbox
    pad = max(3, int(round(line.x_height * pad_ratio)))
    h_img, w_img = rgb.shape[:2]
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(w_img, x + w + pad), min(h_img, y + h + pad)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None
    return rgb[y0:y1, x0:x1]


def _apply_ocr(
    rgb: np.ndarray,
    lines: list[LineBox],
    engine: OcrEngine,
    settings: Settings,
    budget: dict[str, int],
) -> int:
    """Transcribe lines within the job-wide OCR budget. Returns line count."""
    candidates: list[tuple[LineBox, np.ndarray]] = []
    for line in lines:
        if budget.get("remaining", 0) <= 0:
            break
        if line.x_height < 7 or not line.words:
            continue
        crop = _line_crop(rgb, line)
        if crop is None or crop.shape[0] < 10 or crop.shape[1] < 12:
            continue
        # White padding improves TrOCR's line framing.
        crop = cv2.copyMakeBorder(
            crop, 12, 12, 12, 12, cv2.BORDER_CONSTANT, value=(255, 255, 255)
        )
        candidates.append((line, crop))
        if len(candidates) >= min(
            settings.ocr_max_lines_per_page, budget["remaining"]
        ):
            break

    if not candidates:
        return 0
    started = time.perf_counter()
    results = engine.recognize_batch([crop for _line, crop in candidates])
    elapsed = time.perf_counter() - started
    processed = 0
    for (line, _crop), result in zip(candidates, results, strict=False):
        budget["remaining"] = max(0, budget.get("remaining", 0) - 1)
        processed += 1
        if result.error or not result.text:
            continue
        line.text = result.text
        line.confidence = float(result.confidence)
        line.source = "ocr"
        # Align tokens to detected word boxes. Only single-box assignments get
        # a word label; merged boxes stay labelled at line level.
        from app.handwriting.builder import align_line_text

        for assignment in align_line_text(
            result.text, [w.__dict__ for w in line.words], line.x_height
        ):
            indices = assignment["indices"]
            if len(indices) == 1:
                word = line.words[indices[0]]
                word.text = assignment["token"]
                word.confidence = float(result.confidence) * float(assignment["factor"])
                word.source = "ocr"
    logger.info(
        "OCR batch complete",
        extra={"stage": "ocr", "duration_ms": int(elapsed * 1000)},
    )
    return processed


def process_document(
    *,
    store: LocalStore,
    storage: Storage,
    settings: Settings,
    profile: dict[str, Any],
    document: dict[str, Any],
    progress: Callable[[float, str], None],
    ocr_budget: dict[str, int],
    page_progress_base: float = 0.0,
    page_progress_span: float = 1.0,
) -> DocumentProcessResult:
    """Process one uploaded reference PDF into reviewable page records."""
    source_path = storage.absolute(document["stored_relpath"])
    if not source_path.exists():
        raise ProcessingError("The uploaded PDF is missing from local storage.")

    try:
        doc = fitz.open(source_path)
    except Exception as exc:
        raise ProcessingError("The stored PDF could not be opened.") from exc

    if doc.needs_pass or doc.is_encrypted:
        doc.close()
        raise ValidationError("The stored PDF is password protected.")
    if doc.page_count > settings.max_pages_per_document:
        doc.close()
        raise ValidationError(
            f"This PDF has {doc.page_count} pages; the limit is {settings.max_pages_per_document}."
        )

    engine = get_ocr_engine(settings)
    ocr_available = engine.available or engine.name == "trocr"
    page_records: list[dict[str, Any]] = []
    total_lines = 0
    ocr_lines = 0
    failed_pages = 0
    blank_pages = 0
    try:
        for page_index in range(doc.page_count):
            progress(
                page_progress_base
                + page_progress_span * (page_index / max(1, doc.page_count)),
                f"Analyzing page {page_index + 1} of {doc.page_count}",
            )
            page_id = _new_id("pg")
            try:
                rendered = render_page(
                    doc, page_index, settings.render_dpi, settings.max_page_pixels
                )
                pre = preprocess_page(
                    rendered.gray,
                    rendered.rgb,
                    deskew_max_degrees=settings.deskew_max_degrees,
                )
                rgb = _rotate_rgb(rendered.rgb, pre.skew_degrees)
                image_path = storage.reference_page_path(
                    profile["id"], document["id"], page_id, "_page.jpg"
                )
                preview_path = storage.reference_page_path(
                    profile["id"], document["id"], page_id, "_preview.jpg"
                )
                mask_path = storage.reference_page_path(
                    profile["id"], document["id"], page_id, "_mask.png"
                )
                _write_jpeg(image_path, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), 90)
                preview_scale = min(1.0, settings.preview_width_px / max(1, rgb.shape[1]))
                preview = cv2.resize(
                    rgb,
                    (
                        max(1, int(rgb.shape[1] * preview_scale)),
                        max(1, int(rgb.shape[0] * preview_scale)),
                    ),
                    interpolation=cv2.INTER_AREA,
                )
                _write_jpeg(preview_path, cv2.cvtColor(preview, cv2.COLOR_RGB2BGR), 84)
                _write_mask(mask_path, pre.mask)

                ink_darkness = None
                if pre.mask.any():
                    ink_darkness = round(float(pre.gray[pre.mask > 0].mean()), 1)

                if pre.blank:
                    blank_pages += 1
                    record = {
                        "id": page_id,
                        "profile_id": profile["id"],
                        "document_id": document["id"],
                        "page_index": page_index,
                        "width_px": int(rendered.gray.shape[1]),
                        "height_px": int(rendered.gray.shape[0]),
                        "dpi": rendered.dpi,
                        "skew_degrees": round(pre.skew_degrees, 2),
                        "include": False,
                        "status": "blank",
                        "preview_relpath": storage.relative(preview_path),
                        "mask_relpath": storage.relative(mask_path),
                        "image_relpath": storage.relative(image_path),
                        "lines": [],
                        "transcription": None,
                        "quality": {**pre.quality, "blank": True},
                        "ink_rgb": list(pre.ink_rgb),
                        "ink_darkness": ink_darkness,
                        "error": None,
                        "created_at": utcnow_iso(),
                    }
                    store.create_page(profile["id"], document["id"], record)
                    page_records.append(record)
                    continue

                lines = _stabilize_lines(
                    pre.mask,
                    detect_lines(pre.mask, settings.line_detection_sensitivity),
                )
                if ocr_available and ocr_budget.get("remaining", 0) > 0:
                    ocr_lines += _apply_ocr(rgb, lines, engine, settings, ocr_budget)
                total_lines += len(lines)
                line_dicts = [line.to_dict(index) for index, line in enumerate(lines)]
                record = {
                    "id": page_id,
                    "profile_id": profile["id"],
                    "document_id": document["id"],
                    "page_index": page_index,
                    "width_px": int(rendered.gray.shape[1]),
                    "height_px": int(rendered.gray.shape[0]),
                    "dpi": rendered.dpi,
                    "skew_degrees": round(pre.skew_degrees, 2),
                    "include": True,
                    "status": "processed",
                    "preview_relpath": storage.relative(preview_path),
                    "mask_relpath": storage.relative(mask_path),
                    "image_relpath": storage.relative(image_path),
                    "lines": line_dicts,
                    "transcription": None,
                    "quality": pre.quality,
                    "ink_rgb": list(pre.ink_rgb),
                    "ink_darkness": ink_darkness,
                    "error": None,
                    "created_at": utcnow_iso(),
                }
                store.create_page(profile["id"], document["id"], record)
                page_records.append(record)
            except Exception:  # noqa: BLE001 - per-page isolation
                failed_pages += 1
                logger.exception("page processing failed", extra={"document_id": document["id"]})
                record = {
                    "id": page_id,
                    "profile_id": profile["id"],
                    "document_id": document["id"],
                    "page_index": page_index,
                    "width_px": 0,
                    "height_px": 0,
                    "dpi": settings.render_dpi,
                    "skew_degrees": 0.0,
                    "include": False,
                    "status": "failed",
                    "preview_relpath": None,
                    "mask_relpath": None,
                    "image_relpath": None,
                    "lines": [],
                    "transcription": None,
                    "quality": {},
                    "error": "This page could not be processed. It may be damaged or unsupported.",
                    "created_at": utcnow_iso(),
                }
                store.create_page(profile["id"], document["id"], record)
                page_records.append(record)
    finally:
        doc.close()

    document["status"] = "processed" if page_records else "failed"
    document["error"] = (
        f"{failed_pages} page(s) could not be processed." if failed_pages else None
    )
    store.save_reference_document(document)

    progress(
        page_progress_base + page_progress_span,
        f"Processed {len(page_records)} page(s)",
    )
    return DocumentProcessResult(
        pages=page_records,
        total_lines=total_lines,
        ocr_lines=ocr_lines,
        failed_pages=failed_pages,
        blank_pages=blank_pages,
    )
