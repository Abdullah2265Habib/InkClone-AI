"""Validation of generated SVG and PDF artifacts.

Generation is only reported successful after these checks pass. PDF pages are
rendered back to images to detect blank pages and content touching the page
edge (a sign of clipping).
"""

from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import fitz
import numpy as np

from app.core.errors import ProcessingError

_SVG_NS = "{http://www.w3.org/2000/svg}"
_FORBIDDEN = {"script", "foreignObject", "iframe", "object", "embed"}
_NUM_RE = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")


def validate_svg_file(path: Path, expected_width: float, expected_height: float) -> dict:
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ProcessingError("The generated SVG could not be read.") from exc
    if "<!DOCTYPE" in raw or "<!ENTITY" in raw:
        raise ProcessingError("The generated SVG failed security validation.")
    try:
        root = ET.fromstring(raw)
    except ET.ParseError as exc:
        raise ProcessingError("The generated SVG is not valid XML.") from exc
    tag = root.tag.replace(_SVG_NS, "")
    if tag != "svg":
        raise ProcessingError("The generated file is not an SVG document.")
    view_box = root.attrib.get("viewBox", "").split()
    if len(view_box) != 4:
        raise ProcessingError("The generated SVG has no valid viewBox.")
    try:
        vb = [float(value) for value in view_box]
    except ValueError as exc:
        raise ProcessingError("The generated SVG has an invalid viewBox.") from exc
    if not (
        math.isclose(vb[2], expected_width, abs_tol=0.5)
        and math.isclose(vb[3], expected_height, abs_tol=0.5)
    ):
        raise ProcessingError("The generated SVG dimensions do not match the page size.")

    path_count = 0
    use_count = 0
    for element in root.iter():
        local = element.tag.replace(_SVG_NS, "")
        if local in _FORBIDDEN:
            raise ProcessingError("The generated SVG contains unsafe content.")
        for attr in element.attrib:
            if attr.lower().startswith("on"):
                raise ProcessingError("The generated SVG contains unsafe event handlers.")
            href = element.attrib[attr]
            if attr.lower().endswith("href") and href and not href.startswith("#"):
                raise ProcessingError("The generated SVG references external content.")
        if local == "path":
            path_count += 1
            data = element.attrib.get("d", "")
            for number in _NUM_RE.findall(data):
                if not math.isfinite(float(number)):
                    raise ProcessingError("The generated SVG contains invalid coordinates.")
        elif local == "use":
            use_count += 1
    if path_count == 0:
        raise ProcessingError("The generated SVG contains no vector paths.")
    return {
        "valid": True,
        "paths": path_count,
        "uses": use_count,
        "width_pt": round(vb[2], 2),
        "height_pt": round(vb[3], 2),
    }


def validate_pdf_file(
    path: Path,
    expected_pages: int,
    expected_width: float,
    expected_height: float,
) -> dict:
    try:
        doc = fitz.open(path)
    except Exception as exc:
        raise ProcessingError("The generated PDF could not be opened.") from exc
    try:
        if doc.page_count != expected_pages:
            raise ProcessingError(
                f"The PDF has {doc.page_count} pages but {expected_pages} were expected."
            )
        blank_pages = 0
        clipped_pages = 0
        min_bbox: list[float] | None = None
        for page in doc:
            if not (
                math.isclose(page.rect.width, expected_width, abs_tol=0.6)
                and math.isclose(page.rect.height, expected_height, abs_tol=0.6)
            ):
                raise ProcessingError("The generated PDF page size is incorrect.")
            pix = page.get_pixmap(dpi=72, colorspace=fitz.csRGB, alpha=False)
            image = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
                pix.height, pix.width, 3
            )
            corner = image[0, 0].astype(np.int16)
            diff = np.abs(image.astype(np.int16) - corner).sum(axis=2)
            ink = diff > 45
            if not ink.any():
                blank_pages += 1
                continue
            ys, xs = np.nonzero(ink)
            bbox = [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]
            if (
                bbox[0] <= 1
                or bbox[1] <= 1
                or bbox[2] >= pix.width - 2
                or bbox[3] >= pix.height - 2
            ):
                clipped_pages += 1
            if min_bbox is None:
                min_bbox = bbox
        if blank_pages == expected_pages:
            raise ProcessingError("Every generated PDF page is blank.")
        if clipped_pages:
            raise ProcessingError(
                "Generated content touches the page edge, indicating clipping. "
                "Reduce handwriting scale or margins and regenerate."
            )
        return {
            "valid": True,
            "pages": doc.page_count,
            "blank_pages": blank_pages,
            "clipped_pages": clipped_pages,
            "ink_bbox_pt": [round(value, 1) for value in (min_bbox or [])],
            "page_width_pt": round(doc[0].rect.width, 2),
            "page_height_pt": round(doc[0].rect.height, 2),
        }
    finally:
        doc.close()
