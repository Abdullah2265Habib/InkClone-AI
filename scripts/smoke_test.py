"""End-to-end smoke test against the local filesystem store.

Runs the real FastAPI app with a temporary storage directory:

    profile -> upload PDF -> process -> review lines -> build bank
    -> generate document -> validate SVG/PDF/preview -> delete

Run with:
    $env:PYTHONPATH='backend'; .\\venv\\Scripts\\python.exe scripts\\smoke_test.py
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "backend"))

TMP = Path(tempfile.mkdtemp(prefix="inkclone-smoke-"))
os.environ["INKCLONE_STORAGE_DIR"] = str(TMP)
os.environ["INKCLONE_ENVIRONMENT"] = "test"
os.environ["INKCLONE_OCR_ENGINE"] = "none"
os.environ["INKCLONE_LOG_LEVEL"] = "WARNING"

from fastapi.testclient import TestClient  # noqa: E402
from scripts.make_sample_pdf import LINES, build_pdf  # noqa: E402

from app.main import create_app  # noqa: E402

WORDS = [
    "the",
    "quick",
    "brown",
    "fox",
    "jumps",
    "over",
    "lazy",
    "dog",
    "handwriting",
    "samples",
    "help",
    "inkclone",
    "learn",
    "letter",
    "shapes",
    "practice",
    "pages",
    "should",
    "be",
    "clear",
    "and",
    "evenly",
    "lit",
]


def check(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)
    print(f"  ok  {message}")


def wait_job(client: TestClient, job_id: str, timeout: float = 240.0) -> dict:
    deadline = time.time() + timeout
    last = ""
    while time.time() < deadline:
        response = client.get(f"/api/jobs/{job_id}")
        check_status = response.status_code == 200
        if not check_status:
            raise AssertionError(f"job poll failed: {response.status_code} {response.text}")
        job = response.json()
        stage = f"{job['status']} {job['progress']:.0%} {job['stage']}"
        if stage != last:
            print(f"      job {stage}")
            last = stage
        if job["status"] in {"succeeded", "failed", "cancelled"}:
            return job
        time.sleep(0.2)
    raise AssertionError(f"job {job_id} timed out")


def line_text_for(page_index: int, line_index: int, word_count: int) -> str:
    """Return the true transcription for the synthetic sample PDF."""
    if 0 <= line_index < len(LINES):
        suffix = "" if page_index == 0 else f" Page {page_index + 1}."
        return f"{LINES[line_index]}{suffix}"
    if word_count <= 0:
        return ""
    start = (line_index * 3) % len(WORDS)
    words = [WORDS[(start + offset) % len(WORDS)] for offset in range(word_count)]
    return " ".join(words)


def main() -> int:
    pdf_path = build_pdf(TMP / "sample.pdf")
    print(f"storage: {TMP}")
    print(f"sample pdf: {pdf_path} ({pdf_path.stat().st_size} bytes)")

    app = create_app()
    with TestClient(app) as client:
        print("health")
        health = client.get("/api/health")
        check(health.status_code == 200, "health endpoint returns 200")
        body = health.json()
        check(body["status"] == "ok", "storage is writable")
        check(body["ocr"]["engine"] in {"none", "trocr"}, "OCR status is reported")

        print("create profile")
        created = client.post("/api/profiles", json={"name": "Smoke Profile"})
        check(created.status_code == 201, "profile created")
        profile_id = created.json()["id"]

        print("upload reference pdf")
        with pdf_path.open("rb") as handle:
            upload = client.post(
                f"/api/profiles/{profile_id}/documents",
                files={"files": (pdf_path.name, handle, "application/pdf")},
            )
        check(upload.status_code == 201, "PDF uploaded")
        documents = upload.json()["documents"]
        check(len(documents) == 1, "one reference document stored")
        check(documents[0]["page_count"] == 2, "PDF page count detected")

        print("process pages")
        started = client.post(f"/api/profiles/{profile_id}/process", json={})
        check(started.status_code == 202, "processing accepted")
        job = wait_job(client, started.json()["job"]["id"])
        check(job["status"] == "succeeded", f"processing succeeded ({job.get('error')})")
        result = job["result"] or {}
        check(result.get("pages", 0) == 2, f"processed {result.get('pages')} page(s)")
        check(result.get("lines", 0) >= 4, f"detected {result.get('lines')} line(s)")

        detail = client.get(f"/api/profiles/{profile_id}").json()
        check(detail["status"] == "review", "profile moved to review")
        pages = [page for doc in detail["documents"] for page in doc["pages"]]
        check(len(pages) == 2, "page records listed")

        print("review transcription")
        labelled = 0
        for page_meta in pages:
            if not page_meta["include"]:
                continue
            page = client.get(
                f"/api/profiles/{profile_id}/pages/{page_meta['id']}"
            ).json()
            texts: dict[str, str] = {}
            for line in page["lines"]:
                words = line.get("words") or []
                text = line_text_for(
                    page_meta["page_index"], line["index"], len(words)
                )
                if text:
                    texts[str(line["index"])] = text
                    labelled += 1
            updated = client.patch(
                f"/api/profiles/{profile_id}/pages/{page_meta['id']}",
                json={"line_texts": texts},
            )
            check(updated.status_code == 200, "page transcription saved")
            check(
                updated.json()["labelled_line_count"] == len(texts),
                "line labels persisted",
            )
        check(labelled >= 4, f"labelled {labelled} line(s)")

        print("build profile")
        started = client.post(f"/api/profiles/{profile_id}/build")
        check(started.status_code == 202, "build accepted")
        job = wait_job(client, started.json()["job"]["id"])
        check(job["status"] == "succeeded", f"build succeeded ({job.get('error')})")
        detail = client.get(f"/api/profiles/{profile_id}").json()
        check(detail["status"] == "ready", f"profile ready ({detail['status']})")
        check(detail["model_status"] == "baseline", "honest baseline model status")
        check(detail["sample_count"] > 0, f"{detail['sample_count']} samples learned")
        check(detail["word_sample_count"] > 0, "word samples learned")
        print(
            f"      chars={detail['char_sample_count']} words={detail['word_sample_count']}"
            f" coverage={detail['coverage_percent']}%"
        )

        bank_path = TMP / "profiles" / profile_id / "handwriting_bank.json"
        check(bank_path.exists(), "handwriting bank persisted as JSON")
        bank = json.loads(bank_path.read_text(encoding="utf-8"))
        sample_id = None
        for group in bank["chars"].values():
            if group:
                sample_id = group[0]["id"]
                break
        check(sample_id is not None, "character samples exist")
        sample_svg = client.get(f"/api/profiles/{profile_id}/samples/{sample_id}/svg")
        check(sample_svg.status_code == 200, "sample SVG preview renders")
        check(b"<svg" in sample_svg.content, "sample preview is SVG")

        print("generate document")
        text = (
            "The quick brown fox jumps over the lazy dog. "
            "Handwriting samples help InkClone learn letter shapes. "
            "Numbers 0123456789 and punctuation ,.;:!? are useful."
        )
        created_doc = client.post(
            "/api/documents",
            json={
                "profile_id": profile_id,
                "name": "Smoke Document",
                "text": text,
                "settings": {"paper_style": "ruled", "seed": 7},
            },
        )
        check(created_doc.status_code == 202, "generation accepted")
        doc_id = created_doc.json()["document"]["id"]
        job = wait_job(client, created_doc.json()["job"]["id"])
        check(job["status"] == "succeeded", f"generation succeeded ({job.get('error')})")

        document = client.get(f"/api/documents/{doc_id}")
        check(document.status_code == 200, "document detail available")
        doc = document.json()
        check(doc["status"] == "ready", "document ready")
        check(doc["page_count"] >= 1, f"{doc['page_count']} page(s) generated")
        check(doc["validation"] is not None, "validation summary present")
        check(doc["stats"]["svg_validation"][0]["valid"], "SVG validation passed")
        check(doc["stats"]["pdf_validation"]["valid"], "PDF validation passed")
        check(doc["stats"]["glyphs"] > 0, f"{doc['stats']['glyphs']} glyphs placed")
        print(
            f"      observed_words={doc['stats']['observed_words']}"
            f" composed_words={doc['stats']['composed_words']}"
            f" fallback_glyphs={doc['stats']['fallback_glyphs']}"
            f" warnings={len(doc['warnings'])}"
        )

        svg = client.get(f"/api/documents/{doc_id}/svg/pages/1")
        check(svg.status_code == 200, "inline SVG page served")
        check(b"<use" in svg.content or b"<path" in svg.content, "SVG has vector content")
        check(b"<image" not in svg.content, "SVG does not embed raster scans")

        pdf = client.get(f"/api/documents/{doc_id}/pdf")
        check(pdf.status_code == 200, "PDF download served")
        check(pdf.content[:4] == b"%PDF", "PDF signature valid")

        preview = client.get(f"/api/documents/{doc_id}/preview/1")
        check(preview.status_code == 200, "preview PNG served")
        check(preview.content[:8] == b"\x89PNG\r\n\x1a\n", "preview is PNG")

        print("settings")
        settings = client.get("/api/settings")
        check(settings.status_code == 200, "settings endpoint works")
        patched = client.patch(
            "/api/settings", json={"default_paper_style": "grid", "default_seed": 42}
        )
        check(patched.status_code == 200, "settings update works")
        check(patched.json()["settings"]["default_seed"] == 42, "setting persisted")

        print("persistence across restart")
        app2 = create_app()
        with TestClient(app2) as client2:
            again = client2.get(f"/api/profiles/{profile_id}")
            check(again.status_code == 200, "profile survives app restart")
            check(again.json()["status"] == "ready", "profile status survives restart")
            again_doc = client2.get(f"/api/documents/{doc_id}")
            check(again_doc.status_code == 200, "document survives app restart")
            check(
                client2.get("/api/settings").json()["settings"]["default_seed"] == 42,
                "settings survive restart",
            )

        print("cleanup")
        keep = os.environ.get("INKCLONE_SMOKE_KEEP") == "1"
        if keep:
            out = ROOT / "storage" / "tmp" / "smoke-preview.png"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(preview.content)
            print(f"      kept preview at {out}")
            print(f"      kept storage at {TMP}")
            return 0
        check(client.delete(f"/api/documents/{doc_id}").status_code == 204, "document deleted")
        check(
            client.get(f"/api/documents/{doc_id}").status_code == 404,
            "deleted document is gone",
        )
        check(
            client.delete(f"/api/profiles/{profile_id}").status_code == 204,
            "profile deleted",
        )
        check(
            client.get(f"/api/profiles/{profile_id}").status_code == 404,
            "deleted profile is gone",
        )

    print(f"\nSMOKE TEST PASSED (artifacts left in {TMP})")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:  # noqa: BLE001 - script entry point
        print(f"\nSMOKE TEST FAILED: {exc}", file=sys.stderr)
        raise
