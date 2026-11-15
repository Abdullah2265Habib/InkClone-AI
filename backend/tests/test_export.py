"""Vector export: SVG, PDF, ZIP and validation."""

from __future__ import annotations

import zipfile
from pathlib import Path

import fitz

from app.rendering.export import export_document
from app.rendering.model import DocumentModel, GlyphPlacement, PageModel


def _glyph(x: float, y: float, key: str = "g1") -> GlyphPlacement:
    return GlyphPlacement(
        key=key,
        subpaths=[[(0.0, 0.0), (0.6, 0.0), (0.6, -1.0), (0.0, -1.0)]],
        x=x,
        y=y,
        scale=10.0,
        label="a",
        source="observed-char",
    )


def _document(pages: int = 1) -> DocumentModel:
    page_models = []
    for index in range(pages):
        page = PageModel(
            index=index,
            width=595.276,
            height=841.89,
            background="#fbf8f1",
            ink_color="#1f3a6e",
        )
        page.glyphs.append(_glyph(70.0, 100.0, f"g{index}a"))
        page.glyphs.append(_glyph(90.0, 100.0, f"g{index}b"))
        page_models.append(page)
    return DocumentModel(
        pages=page_models,
        settings={},
        warnings=[],
        stats={},
        style={},
        title="Test",
    )


def test_single_page_export_is_valid(tmp_path: Path) -> None:
    output = tmp_path / "storage" / "documents" / "gdoc_test"
    artifacts = export_document(_document(1), output, tmp_path / "storage")
    assert (output / "page-01.svg").exists()
    assert (output / "document.pdf").exists()
    assert artifacts["zip_relpath"] is None
    assert artifacts["svg_validation"][0]["valid"]
    assert artifacts["pdf_validation"]["valid"]
    assert artifacts["pdf_validation"]["pages"] == 1

    svg = (output / "page-01.svg").read_text(encoding="utf-8")
    assert "<use" in svg
    assert "<image" not in svg
    assert "script" not in svg.lower()

    pdf = fitz.open(output / "document.pdf")
    try:
        assert pdf.page_count == 1
        assert abs(pdf[0].rect.width - 595.276) < 0.5
    finally:
        pdf.close()


def test_multi_page_export_bundles_svg_zip(tmp_path: Path) -> None:
    output = tmp_path / "storage" / "documents" / "gdoc_multi"
    artifacts = export_document(_document(3), output, tmp_path / "storage")
    assert len(artifacts["svg_relpaths"]) == 3
    assert artifacts["zip_relpath"] is not None
    assert len(artifacts["preview_relpaths"]) == 3
    with zipfile.ZipFile(output / "document-svg.zip") as archive:
        assert sorted(archive.namelist()) == [
            "page-01.svg",
            "page-02.svg",
            "page-03.svg",
        ]


def test_placeholder_is_drawn_not_dropped(tmp_path: Path) -> None:
    document = _document(1)
    document.pages[0].glyphs.append(
        GlyphPlacement(
            key="placeholder_2192",
            subpaths=[],
            x=120.0,
            y=100.0,
            scale=10.0,
            label="\u2192",
            source="placeholder",
            placeholder=True,
            placeholder_width=0.8,
            placeholder_height=1.1,
        )
    )
    output = tmp_path / "storage" / "documents" / "gdoc_placeholder"
    artifacts = export_document(document, output, tmp_path / "storage")
    assert artifacts["pdf_validation"]["valid"]
    svg = (output / "page-01.svg").read_text(encoding="utf-8")
    assert "stroke-dasharray" in svg
