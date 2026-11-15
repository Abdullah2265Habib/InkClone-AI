"""HTTP API integration test over the real local pipeline."""

from __future__ import annotations

import time
from pathlib import Path

from fastapi.testclient import TestClient
from scripts.make_sample_pdf import LINES


def _wait_job(client: TestClient, job_id: str, timeout: float = 180.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        response = client.get(f"/api/jobs/{job_id}")
        assert response.status_code == 200, response.text
        job = response.json()
        if job["status"] in {"succeeded", "failed", "cancelled"}:
            return job
        time.sleep(0.1)
    raise AssertionError(f"job {job_id} did not finish in time")


def test_full_workflow(client: TestClient, sample_pdf: Path) -> None:
    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    created = client.post("/api/profiles", json={"name": "API Test Profile"})
    assert created.status_code == 201, created.text
    profile_id = created.json()["id"]

    with sample_pdf.open("rb") as handle:
        upload = client.post(
            f"/api/profiles/{profile_id}/documents",
            files={"files": (sample_pdf.name, handle, "application/pdf")},
        )
    assert upload.status_code == 201, upload.text
    assert upload.json()["documents"][0]["page_count"] == 2

    started = client.post(f"/api/profiles/{profile_id}/process", json={})
    assert started.status_code == 202, started.text
    job = _wait_job(client, started.json()["job"]["id"])
    assert job["status"] == "succeeded", job.get("error")
    assert job["result"]["pages"] == 2

    detail = client.get(f"/api/profiles/{profile_id}").json()
    assert detail["status"] == "review"

    for document in detail["documents"]:
        for page_meta in document["pages"]:
            if not page_meta["include"]:
                continue
            page = client.get(
                f"/api/profiles/{profile_id}/pages/{page_meta['id']}"
            ).json()
            texts = {}
            for line in page["lines"]:
                if line["index"] < len(LINES):
                    suffix = (
                        "" if page_meta["page_index"] == 0
                        else f" Page {page_meta['page_index'] + 1}."
                    )
                    texts[str(line["index"])] = f"{LINES[line['index']]}{suffix}"
            assert texts
            updated = client.patch(
                f"/api/profiles/{profile_id}/pages/{page_meta['id']}",
                json={"line_texts": texts},
            )
            assert updated.status_code == 200, updated.text

    started = client.post(f"/api/profiles/{profile_id}/build")
    assert started.status_code == 202, started.text
    job = _wait_job(client, started.json()["job"]["id"])
    assert job["status"] == "succeeded", job.get("error")

    detail = client.get(f"/api/profiles/{profile_id}").json()
    assert detail["status"] == "ready"
    assert detail["model_status"] == "baseline"
    assert detail["sample_count"] > 0
    assert detail["coverage_percent"] > 0

    created_doc = client.post(
        "/api/documents",
        json={
            "profile_id": profile_id,
            "name": "API Test Document",
            "text": "The quick brown fox jumps over the lazy dog.",
            "settings": {"paper_style": "ruled", "seed": 5},
        },
    )
    assert created_doc.status_code == 202, created_doc.text
    document_id = created_doc.json()["document"]["id"]
    job = _wait_job(client, created_doc.json()["job"]["id"])
    assert job["status"] == "succeeded", job.get("error")

    document = client.get(f"/api/documents/{document_id}")
    assert document.status_code == 200
    payload = document.json()
    assert payload["status"] == "ready"
    assert payload["page_count"] >= 1
    assert payload["stats"]["pdf_validation"]["valid"]
    assert payload["stats"]["svg_validation"][0]["valid"]

    svg = client.get(f"/api/documents/{document_id}/svg/pages/1")
    assert svg.status_code == 200
    assert b"<svg" in svg.content
    assert b"<image" not in svg.content

    pdf = client.get(f"/api/documents/{document_id}/pdf")
    assert pdf.status_code == 200
    assert pdf.content[:4] == b"%PDF"

    preview = client.get(f"/api/documents/{document_id}/preview/1")
    assert preview.status_code == 200
    assert preview.content[:8] == b"\x89PNG\r\n\x1a\n"

    # Settings round trip.
    patched = client.patch("/api/settings", json={"default_seed": 77})
    assert patched.status_code == 200
    assert patched.json()["settings"]["default_seed"] == 77

    # Deletion removes artifacts and records.
    assert client.delete(f"/api/documents/{document_id}").status_code == 204
    assert client.get(f"/api/documents/{document_id}").status_code == 404
    assert client.delete(f"/api/profiles/{profile_id}").status_code == 204
    assert client.get(f"/api/profiles/{profile_id}").status_code == 404


def test_validation_errors_are_structured(client: TestClient) -> None:
    response = client.post("/api/profiles", json={"name": ""})
    assert response.status_code == 422
    body = response.json()
    assert body["error"]["code"] == "validation_error"
    assert body["error"]["details"]["fields"]


def test_missing_profile_returns_404(client: TestClient) -> None:
    response = client.get("/api/profiles/prf_doesnotexist")
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "not_found"


def test_unsupported_upload_is_rejected(client: TestClient) -> None:
    created = client.post("/api/profiles", json={"name": "Bad Upload"})
    profile_id = created.json()["id"]
    response = client.post(
        f"/api/profiles/{profile_id}/documents",
        files={"files": ("notes.txt", b"not a pdf", "text/plain")},
    )
    assert response.status_code == 415
    assert response.json()["error"]["code"] == "unsupported_media_type"
    client.delete(f"/api/profiles/{profile_id}")
