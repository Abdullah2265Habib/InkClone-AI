"""Serialization helpers shared by API routes."""

from __future__ import annotations

from typing import Any

from app.core.constants import DISCLOSURE_TEXT
from app.store.local_store import LocalStore


def job_out(job: dict[str, Any] | None) -> dict[str, Any] | None:
    if not job:
        return None
    return {
        "id": job["id"],
        "kind": job["kind"],
        "status": job["status"],
        "progress": job.get("progress", 0.0),
        "stage": job.get("stage", ""),
        "error": job.get("error"),
        "result": job.get("result"),
        "profile_id": job.get("profile_id"),
        "document_id": job.get("document_id"),
        "created_at": job.get("created_at"),
        "started_at": job.get("started_at"),
        "finished_at": job.get("finished_at"),
    }


def profile_summary(profile: dict[str, Any]) -> dict[str, Any]:
    warnings = profile.get("warnings") or []
    return {
        "id": profile["id"],
        "name": profile["name"],
        "status": profile.get("status", "draft"),
        "model_status": profile.get("model_status", "untrained"),
        "page_count": int(profile.get("page_count") or 0),
        "sample_count": int(profile.get("sample_count") or 0),
        "char_sample_count": int(profile.get("char_sample_count") or 0),
        "word_sample_count": int(profile.get("word_sample_count") or 0),
        "coverage_percent": float(profile.get("coverage_percent") or 0.0),
        "style": profile.get("style"),
        "warnings": warnings,
        "error": profile.get("error"),
        "ocr_engine": profile.get("ocr_engine"),
        "version": profile.get("version", 1),
        "dataset_folder": profile.get("dataset_folder"),
        "model": profile.get("model"),
        "needs_retrain": bool(profile.get("needs_retrain")),
        "created_at": profile.get("created_at"),
        "updated_at": profile.get("updated_at"),
    }


def active_job_for(
    store: LocalStore, *, profile_id: str | None = None, document_id: str | None = None
) -> dict[str, Any] | None:
    for job in store.active_jobs():
        if profile_id and job.get("profile_id") != profile_id:
            continue
        if document_id and job.get("document_id") != document_id:
            continue
        return job
    return None


def page_out(page: dict[str, Any], profile_id: str, include_lines: bool = False) -> dict[str, Any]:
    lines = page.get("lines") or []
    payload = {
        "id": page["id"],
        "document_id": page.get("document_id"),
        "page_index": page.get("page_index", 0),
        "status": page.get("status"),
        "include": bool(page.get("include")),
        "width_px": page.get("width_px", 0),
        "height_px": page.get("height_px", 0),
        "line_count": len(lines),
        "labelled_line_count": sum(1 for line in lines if (line.get("text") or "").strip()),
        "quality": page.get("quality") or {},
        "error": page.get("error"),
        "preview_url": f"/api/profiles/{profile_id}/pages/{page['id']}/preview",
        "created_at": page.get("created_at"),
    }
    if include_lines:
        payload["lines"] = lines
        payload["image_url"] = (
            f"/api/profiles/{profile_id}/pages/{page['id']}/image"
            if page.get("image_relpath")
            else None
        )
    return payload


def document_out(
    document: dict[str, Any], *, include_text: bool = False
) -> dict[str, Any]:
    document_id = document["id"]
    ready = document.get("status") == "ready"
    page_count = int(document.get("page_count") or 0)
    previews = (
        [
            f"/api/documents/{document_id}/preview/{index + 1}"
            for index in range(page_count)
        ]
        if ready
        else []
    )
    text = document.get("text") or ""
    payload = {
        "id": document_id,
        "profile_id": document["profile_id"],
        "profile_name": document.get("profile_name"),
        "name": document["name"],
        "status": document.get("status", "queued"),
        "page_count": page_count,
        "settings": document.get("settings") or {},
        "seed": document.get("seed", 1337),
        "warnings": document.get("warnings") or [],
        "stats": document.get("stats"),
        "validation": document.get("validation"),
        "error": document.get("error"),
        "created_at": document.get("created_at"),
        "updated_at": document.get("updated_at"),
        "text_preview": text[:280] + ("…" if len(text) > 280 else ""),
        "preview_urls": previews,
        "svg_url": f"/api/documents/{document_id}/svg" if ready else None,
        "pdf_url": f"/api/documents/{document_id}/pdf" if ready else None,
        "zip_url": f"/api/documents/{document_id}/svg" if ready and page_count > 1 else None,
    }
    if include_text:
        payload["text"] = text
    return payload


def limits_payload(settings) -> dict[str, Any]:
    return {
        "max_upload_mb": settings.max_upload_mb,
        "max_pages_per_document": settings.max_pages_per_document,
        "max_profile_pages": settings.max_profile_pages,
        "max_documents_per_profile": settings.max_documents_per_profile,
        "max_document_chars": settings.max_document_chars,
        "max_document_pages": settings.max_document_pages,
        "render_dpi": settings.render_dpi,
        "ocr_max_lines_per_job": settings.ocr_max_lines_per_job,
        "generation_timeout_seconds": settings.generation_timeout_seconds,
    }


def disclosure() -> str:
    return DISCLOSURE_TEXT
