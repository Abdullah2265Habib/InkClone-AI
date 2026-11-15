"""Profile lifecycle: upload, processing, review, learning and deletion."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import UploadFile

from app.context import AppContext
from app.core.errors import (
    ConflictError,
    NotFoundError,
    PayloadTooLargeError,
    ProcessingError,
    ValidationError,
)
from app.core.logging import get_logger
from app.handwriting.builder import align_line_text, build_handwriting_bank
from app.pdf_processing.ocr import get_ocr_engine
from app.pdf_processing.pipeline import process_document
from app.pdf_processing.render import inspect_pdf, validate_pdf_bytes
from app.store.local_store import utcnow_iso

logger = get_logger(__name__)


async def read_upload_limited(upload: UploadFile, max_bytes: int) -> bytes:
    """Read an upload while enforcing the byte limit (never trusts headers)."""
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await upload.read(1024 * 1024)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise PayloadTooLargeError(
                f"'{upload.filename or 'file'}' exceeds the "
                f"{max_bytes // (1024 * 1024)} MB upload limit."
            )
        chunks.append(chunk)
    return b"".join(chunks)


def create_profile(ctx: AppContext, name: str) -> dict[str, Any]:
    from app.services.training_service import ensure_dataset_folder

    profile = ctx.store.create_profile(name)
    ensure_dataset_folder(ctx, profile)
    return ctx.store.get_profile(profile["id"])


def list_profiles(ctx: AppContext) -> list[dict[str, Any]]:
    return ctx.store.list_profiles()


def get_profile(ctx: AppContext, profile_id: str) -> dict[str, Any]:
    return ctx.store.get_profile(profile_id)


def rename_profile(ctx: AppContext, profile_id: str, name: str) -> dict[str, Any]:
    profile = ctx.store.get_profile(profile_id)
    name = name.strip()
    if not 1 <= len(name) <= 120:
        raise ValidationError("Profile name must be between 1 and 120 characters.")
    profile["name"] = name
    return ctx.store.save_profile(profile)


def delete_profile(ctx: AppContext, profile_id: str) -> None:
    ctx.store.delete_profile(profile_id)
    ctx.storage.delete_profile(profile_id)


def _has_active_job(ctx: AppContext, profile_id: str) -> bool:
    return any(
        job.get("profile_id") == profile_id and job.get("status") in {"queued", "running"}
        for job in ctx.store.active_jobs()
    )


async def upload_documents(
    ctx: AppContext, profile_id: str, uploads: list[UploadFile]
) -> list[dict[str, Any]]:
    profile = ctx.store.get_profile(profile_id)
    if _has_active_job(ctx, profile_id):
        raise ConflictError("This profile is busy processing. Wait for the current job to finish.")
    if not uploads:
        raise ValidationError("Choose at least one PDF file.")
    existing = ctx.store.list_reference_documents(profile_id)
    if len(existing) + len(uploads) > ctx.settings.max_documents_per_profile:
        raise ValidationError(
            f"A profile can reference at most {ctx.settings.max_documents_per_profile} PDFs."
        )

    from app.services.training_service import ensure_dataset_folder

    folder = ensure_dataset_folder(ctx, profile)
    created: list[dict[str, Any]] = []
    for upload in uploads:
        original = (upload.filename or "notes.pdf").strip()[:255] or "notes.pdf"
        data = await read_upload_limited(upload, ctx.settings.max_upload_bytes)
        validate_pdf_bytes(
            data,
            original,
            ctx.settings.max_upload_bytes,
            ctx.settings.max_pages_per_document,
        )
        # PDFs live in dataset/<profile folder>/ (created automatically).
        stored_path = ctx.storage.unique_dataset_path(folder, original)
        try:
            stored_path.write_bytes(data)
            info = inspect_pdf(stored_path, ctx.settings.max_pages_per_document)
        except Exception:
            stored_path.unlink(missing_ok=True)
            raise
        document = ctx.store.create_reference_document(
            profile_id,
            original_filename=original,
            dataset_relpath=ctx.storage.dataset_relative(stored_path),
            page_count=info.page_count,
            size_bytes=len(data),
        )
        created.append(document)

    if created:
        profile = ctx.store.get_profile(profile_id)
        if profile.get("status") in {"draft", "failed"}:
            profile["status"] = "uploading"
        profile["error"] = None
        profile["needs_retrain"] = True
        ctx.store.save_profile(profile)
    return created


def upload_and_train(ctx: AppContext, profile_id: str, documents: list[dict[str, Any]]):
    """After an upload: retrain from scratch when auto-training is enabled."""
    from app.services.training_service import start_training

    if not documents or not ctx.settings.auto_train_on_upload:
        return None
    job, _profile = start_training(ctx, profile_id)
    return job


def delete_reference_document(ctx: AppContext, profile_id: str, document_id: str) -> None:
    if _has_active_job(ctx, profile_id):
        raise ConflictError("Wait for the current job to finish before deleting a reference PDF.")
    document = ctx.store.get_reference_document(profile_id, document_id)
    ctx.store.delete_reference_document(profile_id, document_id)
    if document.get("dataset_relpath"):
        # Removing a document from the profile removes its PDF from the
        # dataset folder too, otherwise "sync" would re-add it.
        try:
            ctx.storage.document_source_path(document).unlink(missing_ok=True)
        except Exception:  # noqa: BLE001 - best effort
            logger.warning("could not delete dataset PDF for %s", document_id)
    _refresh_profile_counts(ctx, profile_id)
    profile = ctx.store.get_profile(profile_id)
    profile["needs_retrain"] = True
    ctx.store.save_profile(profile)


def _refresh_profile_counts(ctx: AppContext, profile_id: str) -> None:
    profile = ctx.store.get_profile(profile_id)
    pages = ctx.store.list_pages(profile_id)
    included = [
        page for page in pages if page.get("include") and page.get("status") == "processed"
    ]
    profile["page_count"] = len(included)
    if profile.get("status") == "ready":
        profile["status"] = "review"
    ctx.store.save_profile(profile)


def start_processing(
    ctx: AppContext, profile_id: str, document_ids: list[str] | None = None
) -> tuple[dict[str, Any], dict[str, Any]]:
    profile = ctx.store.get_profile(profile_id)
    if _has_active_job(ctx, profile_id):
        raise ConflictError("A processing job is already running for this profile.")
    documents = ctx.store.list_reference_documents(profile_id)
    if document_ids:
        wanted = set(document_ids)
        documents = [doc for doc in documents if doc["id"] in wanted]
        if len(documents) != len(wanted):
            raise NotFoundError("One or more selected reference PDFs no longer exist.")
    if not documents:
        raise ValidationError("Upload at least one PDF before processing.")

    profile["status"] = "processing"
    profile["error"] = None
    profile["ocr_engine"] = get_ocr_engine(ctx.settings).name
    ctx.store.save_profile(profile)

    job = ctx.store.create_job(kind="preprocess", profile_id=profile_id)
    doc_ids = [doc["id"] for doc in documents]

    def work(progress):
        # Re-read records inside the worker to avoid stale snapshots.
        profile_local = ctx.store.get_profile(profile_id)
        docs_local = [ctx.store.get_reference_document(profile_id, doc_id) for doc_id in doc_ids]
        budget = {"remaining": int(ctx.settings.ocr_max_lines_per_job)}
        summary = {
            "pages": 0,
            "lines": 0,
            "ocr_lines": 0,
            "failed_pages": 0,
            "blank_pages": 0,
            "documents": 0,
        }
        for index, document in enumerate(docs_local):
            base = 0.02 + 0.94 * (index / max(1, len(docs_local)))
            span = 0.94 / max(1, len(docs_local))
            # Clear stale pages/artifacts before reprocessing this PDF.
            ctx.store.delete_pages(profile_id, document["id"])
            document["status"] = "processing"
            ctx.store.save_reference_document(document)
            result = process_document(
                store=ctx.store,
                storage=ctx.storage,
                settings=ctx.settings,
                profile=profile_local,
                document=document,
                progress=progress,
                ocr_budget=budget,
                page_progress_base=base,
                page_progress_span=span,
            )
            summary["pages"] += len(result.pages)
            summary["lines"] += result.total_lines
            summary["ocr_lines"] += result.ocr_lines
            summary["failed_pages"] += result.failed_pages
            summary["blank_pages"] += result.blank_pages
            summary["documents"] += 1

        profile_local = ctx.store.get_profile(profile_id)
        pages = ctx.store.list_pages(profile_id)
        usable = [
            page
            for page in pages
            if page.get("include") and page.get("status") == "processed"
        ]
        if not usable:
            raise ProcessingError(
                "No usable handwriting pages were detected. Try a clearer scan with "
                "visible ink on a plain background."
            )
        profile_local["page_count"] = len(usable)
        profile_local["status"] = "review"
        profile_local["model_status"] = "untrained"
        profile_local["error"] = None
        profile_local["ocr_engine"] = get_ocr_engine(ctx.settings).name
        ctx.store.save_profile(profile_local)

        engine_status = get_ocr_engine(ctx.settings).status()
        summary["ocr_available"] = bool(engine_status.get("available"))
        summary["ocr_detail"] = engine_status.get("detail")
        if not summary["ocr_lines"]:
            summary["next_step"] = (
                "No lines were transcribed automatically. Review the pages and type the "
                "text for lines you want to use as labelled samples."
            )
        else:
            summary["next_step"] = (
                "Review detected pages and correct any uncertain transcriptions, then "
                "build the handwriting profile."
            )
        return summary

    ctx.jobs.submit(job["id"], work)
    return job, ctx.store.get_profile(profile_id)


def update_page(
    ctx: AppContext,
    profile_id: str,
    page_id: str,
    *,
    include: bool | None = None,
    line_texts: dict[str, str] | None = None,
) -> dict[str, Any]:
    page = ctx.store.get_page(profile_id, page_id)
    if include is not None:
        if page.get("status") != "processed":
            raise ValidationError("Only successfully processed pages can be included.")
        page["include"] = bool(include)
    if line_texts:
        lines = page.get("lines") or []
        by_index = {str(line.get("index")): line for line in lines}
        for key, text in line_texts.items():
            line = by_index.get(str(key))
            if line is None:
                continue
            cleaned = " ".join(str(text).split())[:1000]
            line["text"] = cleaned
            line["source"] = "manual" if cleaned else "none"
            line["confidence"] = 1.0 if cleaned else 0.0
            words = line.get("words") or []
            for word in words:
                word["text"] = ""
                word["confidence"] = 0.0
                word["source"] = "none"
            if cleaned and words:
                assignments = align_line_text(
                    cleaned, words, float(line.get("x_height") or 20)
                )
                for assignment in assignments:
                    indices = assignment["indices"]
                    if len(indices) == 1:
                        word = words[indices[0]]
                        word["text"] = assignment["token"]
                        word["confidence"] = 1.0
                        word["source"] = "manual"
        page["lines"] = lines
        page["transcription"] = "\n".join(
            line.get("text", "") for line in lines if line.get("text")
        )
    page["updated_at"] = utcnow_iso()
    ctx.store.save_page(page)

    profile = ctx.store.get_profile(profile_id)
    if profile.get("status") == "ready":
        profile["status"] = "review"
        profile["error"] = None
        ctx.store.save_profile(profile)
    return page


def start_build(ctx: AppContext, profile_id: str) -> tuple[dict[str, Any], dict[str, Any]]:
    profile = ctx.store.get_profile(profile_id)
    if _has_active_job(ctx, profile_id):
        raise ConflictError("A job is already running for this profile.")
    pages = ctx.store.list_pages(profile_id)
    usable = [page for page in pages if page.get("include") and page.get("status") == "processed"]
    if not usable:
        raise ValidationError(
            "No included pages are available. Upload a PDF, process it, and include at least "
            "one page before building the profile."
        )

    profile["status"] = "processing"
    profile["error"] = None
    ctx.store.save_profile(profile)
    job = ctx.store.create_job(kind="build", profile_id=profile_id)

    def work(progress):
        progress(0.08, "Collecting observed samples")
        profile_local = ctx.store.get_profile(profile_id)
        pages_local = ctx.store.list_pages(profile_id)
        bank, metadata = build_handwriting_bank(
            ctx.store,
            profile_local,
            pages_local,
            ctx.settings,
            progress=progress,
        )
        progress(0.93, "Saving profile")
        ctx.store.write_bank(profile_id, bank)
        profile_local = ctx.store.get_profile(profile_id)
        profile_local.update(metadata)
        profile_local["status"] = (
            "ready" if metadata["model_status"] != "insufficient" else "review"
        )
        if metadata["model_status"] == "insufficient":
            profile_local["error"] = (
                "The profile has no labelled samples. Correct line transcriptions and rebuild."
            )
        profile_local["version"] = int(profile_local.get("version", 1)) + 1
        ctx.store.save_profile(profile_local)
        return {
            "sample_count": metadata["sample_count"],
            "char_sample_count": metadata["char_sample_count"],
            "word_sample_count": metadata["word_sample_count"],
            "coverage_percent": metadata["coverage_percent"],
            "model_status": metadata["model_status"],
            "profile_status": profile_local["status"],
            "warnings": metadata["warnings"],
        }

    ctx.jobs.submit(job["id"], work)
    return job, ctx.store.get_profile(profile_id)


def get_page_crop(ctx: AppContext, profile_id: str, page_id: str, line_index: int) -> Path:
    page = ctx.store.get_page(profile_id, page_id)
    if not page.get("image_relpath"):
        raise NotFoundError("This page has no stored image.")
    lines = page.get("lines") or []
    if line_index < 0 or line_index >= len(lines):
        raise NotFoundError("Line not found on this page.")
    line = lines[line_index]
    image_path = ctx.store.root / page["image_relpath"]
    if not image_path.exists():
        raise NotFoundError("The page image is missing.")
    return image_path, line


def find_sample(ctx: AppContext, profile_id: str, sample_id: str) -> dict[str, Any]:
    bank = ctx.store.read_bank(profile_id)
    if not bank:
        raise NotFoundError("This profile has no learned sample bank yet.")
    for group in (bank.get("chars") or {}).values():
        for sample in group:
            if sample.get("id") == sample_id:
                return sample
    for group in (bank.get("words") or {}).values():
        for sample in group:
            if sample.get("id") == sample_id:
                return sample
    raise NotFoundError("Sample not found in this profile.")


def page_summary(page: dict[str, Any], profile_id: str) -> dict[str, Any]:
    return {
        "id": page["id"],
        "document_id": page.get("document_id"),
        "page_index": page.get("page_index", 0),
        "status": page.get("status"),
        "include": bool(page.get("include")),
        "width_px": page.get("width_px", 0),
        "height_px": page.get("height_px", 0),
        "line_count": len(page.get("lines") or []),
        "labelled_line_count": sum(
            1 for line in (page.get("lines") or []) if (line.get("text") or "").strip()
        ),
        "quality": page.get("quality") or {},
        "error": page.get("error"),
        "preview_url": f"/api/profiles/{profile_id}/pages/{page['id']}/preview",
        "created_at": page.get("created_at"),
    }
