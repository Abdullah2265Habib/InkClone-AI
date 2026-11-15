"""PDF inspection, validation and page rendering."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import fitz  # PyMuPDF
import numpy as np

from app.core.errors import ProcessingError, UnsupportedMediaError, ValidationError


@dataclass(frozen=True)
class PdfInfo:
    page_count: int
    encrypted: bool
    title: str | None
    producer: str | None
    file_size: int
    page_sizes: list[tuple[float, float]]


@dataclass(frozen=True)
class RenderedPage:
    index: int
    gray: np.ndarray
    rgb: np.ndarray
    width_pt: float
    height_pt: float
    dpi: int


def validate_pdf_bytes(data: bytes, filename: str, max_bytes: int, max_pages: int) -> None:
    """Validate magic bytes, size and container integrity before storing."""
    if not data:
        raise ValidationError("The uploaded file is empty.")
    if len(data) > max_bytes:
        raise PayloadTooLarge(filename, max_bytes)
    if b"%PDF-" not in data[:1024]:
        raise UnsupportedMediaError(
            f"'{filename}' is not a PDF file. Export your notes as a PDF and try again."
        )
    try:
        doc = fitz.open(stream=data, filetype="pdf")
    except Exception as exc:
        raise UnsupportedMediaError(
            f"'{filename}' could not be opened as a PDF. It may be corrupted. "
            "Try re-exporting or re-scanning the document."
        ) from exc
    try:
        if doc.needs_pass or doc.is_encrypted:
            raise UnsupportedMediaError(
                f"'{filename}' is password protected. Remove the password and upload it again."
            )
        if doc.page_count < 1:
            raise ValidationError(f"'{filename}' contains no pages.")
        if doc.page_count > max_pages:
            raise ValidationError(
                f"'{filename}' has {doc.page_count} pages; the limit is {max_pages} per file. "
                "Split the document or raise INKCLONE_MAX_PAGES_PER_DOCUMENT."
            )
    finally:
        doc.close()


def PayloadTooLarge(filename: str, max_bytes: int) -> Exception:  # noqa: N802 - readable factory
    from app.core.errors import PayloadTooLargeError

    return PayloadTooLargeError(
        f"'{filename}' is larger than the {max_bytes // (1024 * 1024)} MB upload limit."
    )


def inspect_pdf(path: Path, max_pages: int | None = None) -> PdfInfo:
    """Read PDF metadata and reject unusable documents."""
    try:
        doc = fitz.open(path)
    except Exception as exc:
        raise UnsupportedMediaError(
            "The PDF could not be opened. It may be corrupted or unsupported."
        ) from exc
    try:
        if doc.needs_pass or doc.is_encrypted:
            raise UnsupportedMediaError(
                "This PDF is password protected. Remove the password before uploading."
            )
        if doc.page_count == 0:
            raise ValidationError("This PDF has no pages.")
        if max_pages is not None and doc.page_count > max_pages:
            raise ValidationError(
                f"This PDF has {doc.page_count} pages; the limit is {max_pages}."
            )
        sizes = [(float(page.rect.width), float(page.rect.height)) for page in doc]
        metadata = doc.metadata or {}
        return PdfInfo(
            page_count=doc.page_count,
            encrypted=False,
            title=metadata.get("title") or None,
            producer=metadata.get("producer") or None,
            file_size=path.stat().st_size,
            page_sizes=sizes,
        )
    finally:
        doc.close()


def render_page(doc: fitz.Document, index: int, dpi: int, max_pixels: int) -> RenderedPage:
    """Render one PDF page to grayscale and RGB numpy arrays at a fixed DPI."""
    page = doc[index]
    width_pt = float(page.rect.width)
    height_pt = float(page.rect.height)
    estimated = (width_pt / 72 * dpi) * (height_pt / 72 * dpi)
    if estimated > max_pixels:
        scale = (max_pixels / estimated) ** 0.5
        effective_dpi = max(72, int(dpi * scale))
    else:
        effective_dpi = dpi

    try:
        pix_gray = page.get_pixmap(dpi=effective_dpi, colorspace=fitz.csGRAY, alpha=False)
        gray = np.frombuffer(pix_gray.samples, dtype=np.uint8).reshape(
            pix_gray.height, pix_gray.width
        )
        pix_rgb = page.get_pixmap(dpi=effective_dpi, colorspace=fitz.csRGB, alpha=False)
        rgb = np.frombuffer(pix_rgb.samples, dtype=np.uint8).reshape(
            pix_rgb.height, pix_rgb.width, 3
        )
    except Exception as exc:
        raise ProcessingError(
            f"Page {index + 1} could not be rendered. It may contain unsupported content."
        ) from exc

    return RenderedPage(
        index=index,
        gray=gray,
        rgb=rgb,
        width_pt=width_pt,
        height_pt=height_pt,
        dpi=effective_dpi,
    )


def render_pdf_pages(path: Path, dpi: int, max_pixels: int, max_pages: int) -> list[RenderedPage]:
    """Render every page of a stored PDF, enforcing a page-count cap."""
    try:
        doc = fitz.open(path)
    except Exception as exc:
        raise UnsupportedMediaError("The stored PDF could not be opened.") from exc
    try:
        if doc.needs_pass or doc.is_encrypted:
            raise UnsupportedMediaError("The stored PDF is password protected.")
        if doc.page_count > max_pages:
            raise ValidationError(f"The PDF exceeds the {max_pages}-page limit.")
        return [render_page(doc, i, dpi, max_pixels) for i in range(doc.page_count)]
    finally:
        doc.close()


def pdf_page_count(path: Path) -> int:
    with fitz.open(path) as doc:
        return doc.page_count
