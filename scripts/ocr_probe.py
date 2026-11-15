"""Probe handwriting OCR quality on one page of a dataset PDF.

Usage:
    $env:PYTHONPATH='backend'
    .\\venv\\Scripts\\python.exe scripts\\ocr_probe.py "dataset/23F-3061 PDC assignment 3.pdf" 0 8
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(ROOT / "storage" / "models"))
sys.path.insert(0, str(ROOT / "backend"))

import cv2  # noqa: E402
import fitz  # noqa: E402

from app.core.config import get_settings  # noqa: E402
from app.pdf_processing.ocr import get_ocr_engine  # noqa: E402
from app.pdf_processing.pipeline import _line_crop, _stabilize_lines  # noqa: E402
from app.pdf_processing.preprocess import preprocess_page  # noqa: E402
from app.pdf_processing.render import render_page  # noqa: E402
from app.pdf_processing.segment import detect_lines  # noqa: E402


def main() -> int:
    pdf = Path(sys.argv[1])
    page_index = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    limit = int(sys.argv[3]) if len(sys.argv) > 3 else 6
    offset = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    settings = get_settings()
    out_dir = ROOT / "storage" / "tmp" / "ocr-probe"
    out_dir.mkdir(parents=True, exist_ok=True)

    doc = fitz.open(pdf)
    rendered = render_page(doc, page_index, settings.render_dpi, settings.max_page_pixels)
    doc.close()
    pre = preprocess_page(rendered.gray, rendered.rgb)
    lines = _stabilize_lines(
        pre.mask, detect_lines(pre.mask, settings.line_detection_sensitivity)
    )
    print(f"{pdf.name} page {page_index + 1}: {len(lines)} lines, ink={pre.ink_ratio:.4f}")

    crops = []
    picked = []
    for line in lines[offset : offset + limit]:
        crop = _line_crop(rendered.rgb, line)
        if crop is None:
            continue
        padded = cv2.copyMakeBorder(
            crop, 12, 12, 12, 12, cv2.BORDER_CONSTANT, value=(255, 255, 255)
        )
        crops.append(padded)
        picked.append(line)

    engine = get_ocr_engine(settings)
    print(f"engine={engine.name} available={engine.available}")
    started = time.perf_counter()
    results = engine.recognize_batch(crops)
    print(f"ocr took {time.perf_counter() - started:.1f}s for {len(crops)} lines")
    for index, (line, result) in enumerate(zip(picked, results, strict=False)):
        x, y, w, h = line.bbox
        crop = rendered.rgb[max(0, y - 10) : y + h + 10, max(0, x - 10) : x + w + 10]
        path = out_dir / f"line-{index:02d}.png"
        cv2.imwrite(str(path), cv2.cvtColor(crop, cv2.COLOR_RGB2BGR))
        print(
            f"[{index}] conf={result.confidence:.3f} err={result.error} "
            f"text={result.text!r} -> {path.name}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
