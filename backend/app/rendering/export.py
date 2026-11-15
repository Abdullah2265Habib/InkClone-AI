"""Artifact export: SVG, ZIP bundle, PDF, previews and validation."""

from __future__ import annotations

import zipfile
from pathlib import Path

import fitz

from app.core.errors import ProcessingError
from app.rendering.model import DocumentModel
from app.rendering.pdf import render_pdf
from app.rendering.svg import write_svgs
from app.rendering.validate import validate_pdf_file, validate_svg_file


def export_document(
    document: DocumentModel,
    output_dir: Path,
    storage_root: Path,
) -> dict:
    """Write and validate all downloadable artifacts.

    Returns relative paths (to storage root) plus validation summaries.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    svg_paths = write_svgs(document, output_dir)
    if not svg_paths:
        raise ProcessingError("No SVG pages were generated.")

    svg_validation = [
        validate_svg_file(path, page.width, page.height)
        for path, page in zip(svg_paths, document.pages, strict=False)
    ]

    pdf_path = output_dir / "document.pdf"
    render_pdf(document, pdf_path)
    first = document.pages[0]
    pdf_validation = validate_pdf_file(
        pdf_path, len(document.pages), first.width, first.height
    )

    zip_path: Path | None = None
    if len(svg_paths) > 1:
        zip_path = output_dir / "document-svg.zip"
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for path in svg_paths:
                archive.write(path, arcname=path.name)

    preview_paths: list[Path] = []
    try:
        pdf = fitz.open(pdf_path)
        try:
            for index, page in enumerate(pdf):
                pix = page.get_pixmap(dpi=110, colorspace=fitz.csRGB, alpha=False)
                preview = output_dir / f"preview-{index + 1:02d}.png"
                pix.save(preview)
                preview_paths.append(preview)
        finally:
            pdf.close()
    except Exception as exc:
        raise ProcessingError("Preview images could not be rendered from the PDF.") from exc

    def rel(path: Path) -> str:
        return path.resolve().relative_to(storage_root.resolve()).as_posix()

    return {
        "svg_relpaths": [rel(path) for path in svg_paths],
        "zip_relpath": rel(zip_path) if zip_path else None,
        "pdf_relpath": rel(pdf_path),
        "preview_relpaths": [rel(path) for path in preview_paths],
        "svg_validation": svg_validation,
        "pdf_validation": pdf_validation,
    }
