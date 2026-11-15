"""Seed a real handwriting profile from the scanned PDFs in ``dataset/``.

The repository's ``dataset/`` folder holds image-only scans, so labels come from
the optional TrOCR engine. OCR is a *draft*: this script keeps only lines whose
confidence and token shape look trustworthy, and it never invents text. Any
remaining mistakes can be fixed in the review screen of the app.

The script is idempotent: it reuses an existing profile with the same name
unless ``--force`` is passed. It talks to the app through the same HTTP API the
browser uses, so it exercises the production code path.

Usage:
    $env:PYTHONPATH='backend'
    .\\venv\\Scripts\\python.exe scripts\\build_dataset_profile.py
    .\\venv\\Scripts\\python.exe scripts\\build_dataset_profile.py --pages 3 --force
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(ROOT / "storage" / "models"))
os.environ.setdefault("INKCLONE_OCR_ENGINE", "auto")
os.environ.setdefault("INKCLONE_OCR_MIN_CONFIDENCE", "0.6")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "backend"))

import fitz  # noqa: E402

PROFILE_NAME = "Dataset sample (OCR draft)"

# Pages picked after visually inspecting the contact sheet and probing OCR:
# they are text-heavy, upright, and produce usable body-line transcriptions.
DEFAULT_PAGES: list[tuple[str, int]] = [
    ("CamScanner10-27-202600.49.pdf", 0),
    ("CNassignment.pdf", 0),
    ("CamScanner10-17-202615.46.pdf", 0),
    ("23F-3061 PDC assignment 3.pdf", 0),
]

DEMO_TEXT = (
    "The quick brown fox jumps over the lazy dog. "
    "Handwriting profiles are learned from scanned pages, and every page "
    "adds more observed variants of the letters you actually write. "
    "Numbers 0123456789 and punctuation ,.;:!? are useful too."
)

WORD_RE = re.compile(r"^[A-Za-z][A-Za-z'’-]*$")


def clean_text(text: str) -> str:
    return " ".join((text or "").split())


def looks_like_text(text: str, confidence: float, min_confidence: float) -> bool:
    """Conservative filter: drop OCR noise, headers and degenerate output."""
    if confidence < min_confidence:
        return False
    text = clean_text(text)
    if len(text) < 4 or len(text) > 220:
        return False
    tokens = text.split()
    if len(tokens) < 2:
        return False
    alnum = sum(ch.isalnum() or ch in ".,;:!?'\"-()&/@" for ch in text)
    if alnum / len(text) < 0.85:
        return False
    if any(len(token) > 24 for token in tokens):
        return False
    # TrOCR sometimes loops on a single token ("ever ever ever ...").
    for token in tokens:
        if re.fullmatch(r"(.)\1{3,}", token):
            return False
    if len(tokens) >= 4 and len({token.lower() for token in tokens}) <= 2:
        return False
    words = [token for token in tokens if WORD_RE.match(token)]
    if words:
        mean_len = sum(len(word) for word in words) / len(words)
        if not 1.5 <= mean_len <= 14:
            return False
    return True


def extract_pages(pairs: list[tuple[str, int]], output_dir: Path) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    created: list[Path] = []
    for pdf_name, page_index in pairs:
        source = ROOT / "dataset" / pdf_name
        if not source.exists():
            raise SystemExit(f"missing dataset PDF: {source}")
        doc = fitz.open(source)
        try:
            if page_index >= doc.page_count:
                raise SystemExit(f"{pdf_name} has no page {page_index + 1}")
            single = fitz.open()
            single.insert_pdf(doc, from_page=page_index, to_page=page_index)
            target = output_dir / f"{source.stem}-p{page_index + 1}.pdf"
            single.save(target)
            single.close()
        finally:
            doc.close()
        created.append(target)
        print(f"  extracted {source.name} page {page_index + 1} -> {target.name}")
    return created


def wait_job(client, job_id: str, timeout: float = 3600.0) -> dict:
    deadline = time.time() + timeout
    last = ""
    while time.time() < deadline:
        job = client.get(f"/api/jobs/{job_id}").json()
        stage = f"{job['status']} {job['progress']:.0%} {job['stage']}"
        if stage != last:
            print(f"    {stage}")
            last = stage
        if job["status"] in {"succeeded", "failed", "cancelled"}:
            return job
        time.sleep(0.5)
    raise SystemExit(f"job {job_id} timed out")


def find_profile(client, name: str) -> dict | None:
    for summary in client.get("/api/profiles").json()["profiles"]:
        if summary["name"] == name:
            return summary
    return None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pages", type=int, default=len(DEFAULT_PAGES))
    parser.add_argument("--min-confidence", type=float, default=0.78)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--skip-demo", action="store_true")
    args = parser.parse_args()

    from fastapi.testclient import TestClient

    from app.context import reset_context
    from app.main import create_app

    reset_context()
    app = create_app()
    with TestClient(app) as client:
        health = client.get("/api/health").json()
        print(f"ocr: {health['ocr']['engine']} available={health['ocr']['available']}")
        if not health["ocr"]["available"]:
            raise SystemExit(
                "TrOCR is not available. Install the optional ML extra or use the app's "
                "manual review flow instead."
            )

        existing = find_profile(client, PROFILE_NAME)
        if existing and not args.force:
            print(f"reusing profile {existing['id']} ({existing['status']})")
            profile_id = existing["id"]
            if existing["status"] != "ready":
                print("profile exists but is not ready; re-run with --force to rebuild")
                return 1
        else:
            if existing:
                client.delete(f"/api/profiles/{existing['id']}")
            created = client.post("/api/profiles", json={"name": PROFILE_NAME})
            created.raise_for_status()
            profile_id = created.json()["id"]
            print(f"created profile {profile_id}")

            work_dir = ROOT / "storage" / "tmp" / "dataset-pages"
            pairs = DEFAULT_PAGES[: max(1, args.pages)]
            pdfs = extract_pages(pairs, work_dir)

            print("uploading extracted pages")
            for pdf in pdfs:
                with pdf.open("rb") as handle:
                    response = client.post(
                        f"/api/profiles/{profile_id}/documents",
                        files={"files": (pdf.name, handle, "application/pdf")},
                    )
                response.raise_for_status()

            print("processing pages with OCR (this is the slow step)")
            started = client.post(f"/api/profiles/{profile_id}/process", json={})
            started.raise_for_status()
            job = wait_job(client, started.json()["job"]["id"])
            if job["status"] != "succeeded":
                raise SystemExit(f"processing failed: {job.get('error')}")
            print(f"  {job['result']}")

            print("filtering OCR labels")
            detail = client.get(f"/api/profiles/{profile_id}").json()
            kept = dropped = 0
            for document in detail["documents"]:
                for page_meta in document["pages"]:
                    if page_meta["status"] != "processed":
                        continue
                    page = client.get(
                        f"/api/profiles/{profile_id}/pages/{page_meta['id']}"
                    ).json()
                    texts: dict[str, str] = {}
                    for line in page["lines"]:
                        text = clean_text(line.get("text") or "")
                        confidence = float(line.get("confidence") or 0.0)
                        if looks_like_text(text, confidence, args.min_confidence):
                            texts[str(line["index"])] = text
                            kept += 1
                        elif text:
                            texts[str(line["index"])] = ""
                            dropped += 1
                    updated = client.patch(
                        f"/api/profiles/{profile_id}/pages/{page_meta['id']}",
                        json={"line_texts": texts},
                    )
                    updated.raise_for_status()
            print(f"  kept {kept} line(s), cleared {dropped} noisy line(s)")

            print("building handwriting bank")
            started = client.post(f"/api/profiles/{profile_id}/build")
            started.raise_for_status()
            job = wait_job(client, started.json()["job"]["id"])
            if job["status"] != "succeeded":
                raise SystemExit(f"build failed: {job.get('error')}")

        detail = client.get(f"/api/profiles/{profile_id}").json()
        print(
            f"profile: status={detail['status']} model={detail['model_status']} "
            f"chars={detail['char_sample_count']} words={detail['word_sample_count']} "
            f"coverage={detail['coverage_percent']}%"
        )
        for warning in detail["warnings"][:6]:
            print(f"  warning: {warning.get('code')}: {warning.get('message')}")

        if args.skip_demo:
            return 0

        print("generating demo document")
        created = client.post(
            "/api/documents",
            json={
                "profile_id": profile_id,
                "name": "Dataset demo",
                "text": DEMO_TEXT,
                "settings": {"paper_style": "ruled", "seed": 11},
            },
        )
        created.raise_for_status()
        document_id = created.json()["document"]["id"]
        job = wait_job(client, created.json()["job"]["id"])
        if job["status"] != "succeeded":
            raise SystemExit(f"generation failed: {job.get('error')}")

        document = client.get(f"/api/documents/{document_id}").json()
        print(
            f"document {document_id}: pages={document['page_count']} "
            f"glyphs={document['stats']['glyphs']} "
            f"observed_words={document['stats']['observed_words']} "
            f"fallback={document['stats']['fallback_glyphs']} "
            f"warnings={len(document['warnings'])}"
        )
        for warning in document["warnings"]:
            print(f"  warning: {warning.get('code')}: {warning.get('message')}")

        preview = client.get(f"/api/documents/{document_id}/preview/1")
        preview.raise_for_status()
        out = ROOT / "storage" / "tmp" / "dataset-preview.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(preview.content)
        print(f"preview written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
