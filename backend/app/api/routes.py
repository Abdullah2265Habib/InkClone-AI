"""HTTP API routes."""

from __future__ import annotations

from typing import Any

import cv2
from fastapi import APIRouter, Body, Depends, File, Query, Response, UploadFile, status
from fastapi.responses import FileResponse

from app.context import AppContext, get_context
from app.core.constants import DISCLOSURE_TEXT, PAGE_SIZES_MM
from app.core.errors import NotFoundError, ValidationError
from app.core.security import safe_download_name
from app.pdf_processing.ocr import get_ocr_engine
from app.rendering.svg import render_sample_svg
from app.schemas.api import (
    AlphabetRowUpdate,
    AlphabetSampleUpdate,
    DocumentCreate,
    DocumentOut,
    JobOut,
    PageUpdate,
    ProcessRequest,
    ProfileCreate,
    ProfileDetail,
    ProfileList,
    ProfileUpdate,
    SettingsOut,
    SettingsUpdate,
)
from app.services import (
    alphabet_service,
    document_service,
    profile_service,
    training_service,
)
from app.services.serializers import (
    active_job_for,
    document_out,
    job_out,
    limits_payload,
    page_out,
    profile_summary,
)

router = APIRouter()


def _ctx() -> AppContext:
    return get_context()


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------
@router.get("/health")
def health(ctx: AppContext = Depends(_ctx)) -> dict[str, Any]:
    storage = ctx.store.healthcheck()
    return {
        "status": "ok" if storage.get("writable") else "degraded",
        "version": ctx.settings.app_version,
        "storage": {
            **storage,
            **ctx.storage.usage_bytes(),
        },
        "ocr": get_ocr_engine(ctx.settings).status(),
        "compute": _compute_status(ctx),
        "limits": limits_payload(ctx.settings),
        "disclosure": DISCLOSURE_TEXT,
    }


def _compute_status(ctx: AppContext) -> dict[str, Any]:
    from app.ml.device import select_device

    return select_device(ctx.settings.training_device, ctx.settings.training_threads).describe()


# ---------------------------------------------------------------------------
# Profiles
# ---------------------------------------------------------------------------
def _profile_detail(ctx: AppContext, profile: dict[str, Any]) -> dict[str, Any]:
    documents = ctx.store.list_reference_documents(profile["id"])
    docs_payload = []
    for document in documents:
        pages = ctx.store.list_pages(profile["id"], document["id"])
        docs_payload.append(
            {
                "id": document["id"],
                "original_filename": document["original_filename"],
                "page_count": document["page_count"],
                "size_bytes": document["size_bytes"],
                "status": document["status"],
                "error": document.get("error"),
                "created_at": document.get("created_at"),
                "pages": [page_out(page, profile["id"]) for page in pages],
            }
        )
    payload = profile_summary(profile)
    payload.update(
        {
            "coverage": profile.get("coverage"),
            "sample_groups": profile.get("sample_groups") or {},
            "alphabet": alphabet_service.summary(ctx, profile["id"]),
            "documents": docs_payload,
            "active_job": job_out(active_job_for(ctx.store, profile_id=profile["id"])),
            "limits": limits_payload(ctx.settings),
            "disclosure": DISCLOSURE_TEXT,
        }
    )
    return payload


@router.post("/profiles", response_model=ProfileDetail, status_code=status.HTTP_201_CREATED)
def create_profile(payload: ProfileCreate, ctx: AppContext = Depends(_ctx)):
    profile = profile_service.create_profile(ctx, payload.name)
    return _profile_detail(ctx, profile)


@router.get("/profiles", response_model=ProfileList)
def list_profiles(ctx: AppContext = Depends(_ctx)):
    return {"profiles": [profile_summary(profile) for profile in ctx.store.list_profiles()]}


@router.get("/profiles/{profile_id}", response_model=ProfileDetail)
def get_profile(profile_id: str, ctx: AppContext = Depends(_ctx)):
    return _profile_detail(ctx, ctx.store.get_profile(profile_id))


@router.patch("/profiles/{profile_id}", response_model=ProfileDetail)
def update_profile(profile_id: str, payload: ProfileUpdate, ctx: AppContext = Depends(_ctx)):
    profile = profile_service.rename_profile(ctx, profile_id, payload.name)
    return _profile_detail(ctx, profile)


@router.delete("/profiles/{profile_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_profile(profile_id: str, ctx: AppContext = Depends(_ctx)):
    profile_service.delete_profile(ctx, profile_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post(
    "/profiles/{profile_id}/documents",
    status_code=status.HTTP_201_CREATED,
)
async def upload_documents(
    profile_id: str,
    files: list[UploadFile] = File(...),
    ctx: AppContext = Depends(_ctx),
):
    documents = await profile_service.upload_documents(ctx, profile_id, files)
    job = profile_service.upload_and_train(ctx, profile_id, documents)
    return {
        "job": job_out(job) if job else None,
        "dataset_folder": ctx.store.get_profile(profile_id).get("dataset_folder"),
        "documents": [
            {
                "id": document["id"],
                "original_filename": document["original_filename"],
                "page_count": document["page_count"],
                "size_bytes": document["size_bytes"],
                "status": document["status"],
                "created_at": document.get("created_at"),
            }
            for document in documents
        ],
    }


@router.post(
    "/profiles/{profile_id}/samples",
    status_code=status.HTTP_201_CREATED,
    include_in_schema=False,
)
async def upload_samples(
    profile_id: str,
    files: list[UploadFile] = File(...),
    ctx: AppContext = Depends(_ctx),
):
    """Alias for adding reference PDFs to an existing profile."""
    documents = await profile_service.upload_documents(ctx, profile_id, files)
    return {"documents": documents}


@router.delete(
    "/profiles/{profile_id}/documents/{document_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
def delete_reference_document(profile_id: str, document_id: str, ctx: AppContext = Depends(_ctx)):
    profile_service.delete_reference_document(ctx, profile_id, document_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post("/profiles/{profile_id}/process", status_code=status.HTTP_202_ACCEPTED)
def process_profile(
    profile_id: str,
    payload: ProcessRequest | None = Body(default=None),
    ctx: AppContext = Depends(_ctx),
):
    job, profile = profile_service.start_processing(
        ctx, profile_id, payload.document_ids if payload else None
    )
    return {"job": job_out(job), "profile": profile_summary(profile)}


@router.post("/profiles/{profile_id}/build", status_code=status.HTTP_202_ACCEPTED)
def build_profile(profile_id: str, ctx: AppContext = Depends(_ctx)):
    job, profile = profile_service.start_build(ctx, profile_id)
    return {"job": job_out(job), "profile": profile_summary(profile)}


# ---------------------------------------------------------------------------
# Alphabet sheet: verified samples of every character, one row per character
# ---------------------------------------------------------------------------
@router.get("/profiles/{profile_id}/alphabet")
def get_alphabet(profile_id: str, ctx: AppContext = Depends(_ctx)):
    return alphabet_service.overview(ctx, profile_id)


@router.post("/profiles/{profile_id}/alphabet", status_code=status.HTTP_201_CREATED)
async def upload_alphabet_sheet(
    profile_id: str,
    file: UploadFile = File(...),
    ctx: AppContext = Depends(_ctx),
):
    return await alphabet_service.upload_alphabet(ctx, profile_id, file)


@router.patch("/profiles/{profile_id}/alphabet/samples/{sample_id}")
def update_alphabet_sample(
    profile_id: str,
    sample_id: str,
    payload: AlphabetSampleUpdate,
    ctx: AppContext = Depends(_ctx),
):
    return alphabet_service.update_sample(
        ctx,
        profile_id,
        sample_id,
        char=payload.char,
        confirmed=payload.confirmed,
    )


@router.delete("/profiles/{profile_id}/alphabet/samples/{sample_id}")
def delete_alphabet_sample(
    profile_id: str, sample_id: str, ctx: AppContext = Depends(_ctx)
):
    return alphabet_service.delete_sample(ctx, profile_id, sample_id)


@router.patch("/profiles/{profile_id}/alphabet/rows/{row_index}")
def update_alphabet_row(
    profile_id: str,
    row_index: int,
    payload: AlphabetRowUpdate,
    ctx: AppContext = Depends(_ctx),
):
    return alphabet_service.update_row(
        ctx,
        profile_id,
        row_index,
        char=payload.char,
        shift_following=payload.shift_following,
        confirmed=payload.confirmed,
    )


@router.delete("/profiles/{profile_id}/alphabet/rows/{row_index}")
def delete_alphabet_row(
    profile_id: str,
    row_index: int,
    shift_following: bool = False,
    ctx: AppContext = Depends(_ctx),
):
    return alphabet_service.delete_row(
        ctx, profile_id, row_index, shift_following=shift_following
    )


@router.get("/profiles/{profile_id}/alphabet/samples/{sample_id}/image")
def alphabet_sample_image(
    profile_id: str, sample_id: str, ctx: AppContext = Depends(_ctx)
):
    data = alphabet_service.sample_image(ctx, profile_id, sample_id)
    return Response(content=data, media_type="image/png", headers=_IMAGE_CACHE)


@router.post("/profiles/{profile_id}/alphabet/confirm")
def confirm_alphabet_samples(profile_id: str, ctx: AppContext = Depends(_ctx)):
    return alphabet_service.confirm_all(ctx, profile_id)


@router.delete("/profiles/{profile_id}/alphabet")
def delete_alphabet_sheet(profile_id: str, ctx: AppContext = Depends(_ctx)):
    return alphabet_service.delete_sheet(ctx, profile_id)


# ---------------------------------------------------------------------------
# Personal model: training, dataset folder and model check
# ---------------------------------------------------------------------------
@router.post("/profiles/{profile_id}/train", status_code=status.HTTP_202_ACCEPTED)
def train_profile(
    profile_id: str,
    payload: dict[str, Any] | None = Body(default=None),
    ctx: AppContext = Depends(_ctx),
):
    preset = (payload or {}).get("preset")
    job, profile = training_service.start_training(ctx, profile_id, preset=preset)
    return {"job": job_out(job), "profile": profile_summary(profile)}


@router.post("/profiles/{profile_id}/dataset/sync")
def sync_dataset(
    profile_id: str,
    payload: dict[str, Any] | None = Body(default=None),
    ctx: AppContext = Depends(_ctx),
):
    created = training_service.sync_dataset_folder(ctx, profile_id)
    job = None
    if created and (payload or {}).get("train", True) and ctx.settings.auto_train_on_upload:
        job, _profile = training_service.start_training(ctx, profile_id)
    profile = ctx.store.get_profile(profile_id)
    return {
        "added": [doc["original_filename"] for doc in created],
        "dataset_folder": profile.get("dataset_folder"),
        "dataset_path": str(ctx.storage.dataset_folder(profile["dataset_folder"])),
        "job": job_out(job) if job else None,
    }


_IMAGE_CACHE = {"Cache-Control": "private, max-age=600"}


@router.get("/profiles/{profile_id}/model")
def model_overview(profile_id: str, ctx: AppContext = Depends(_ctx)):
    return training_service.model_overview(ctx, profile_id)


@router.get("/profiles/{profile_id}/model/words")
def model_words(
    profile_id: str,
    view: str = Query(default="all", pattern="^(all|confident|uncertain|verified|wrong|test)$"),
    q: str = Query(default="", max_length=64),
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=60, ge=1, le=200),
    ctx: AppContext = Depends(_ctx),
):
    return training_service.list_predictions(
        ctx, profile_id, view=view, query=q, offset=offset, limit=limit
    )


@router.get("/profiles/{profile_id}/model/letters")
def model_letters(profile_id: str, ctx: AppContext = Depends(_ctx)):
    return training_service.letters_overview(ctx, profile_id)


@router.get("/profiles/{profile_id}/pages/{page_id}/words/{wid}/image")
def word_image(profile_id: str, page_id: str, wid: int, ctx: AppContext = Depends(_ctx)):
    data = training_service.word_image(ctx, profile_id, page_id, wid)
    return Response(content=data, media_type="image/png", headers=_IMAGE_CACHE)


@router.get("/profiles/{profile_id}/pages/{page_id}/words/{wid}/chars/{index}/image")
def word_char_image(
    profile_id: str, page_id: str, wid: int, index: int, ctx: AppContext = Depends(_ctx)
):
    data = training_service.word_image(ctx, profile_id, page_id, wid, char_index=index)
    return Response(content=data, media_type="image/png", headers=_IMAGE_CACHE)


@router.put("/profiles/{profile_id}/pages/{page_id}/words/{wid}/label")
def set_word_label(
    profile_id: str,
    page_id: str,
    wid: int,
    payload: dict[str, Any] = Body(...),
    ctx: AppContext = Depends(_ctx),
):
    text = payload.get("text")
    if not isinstance(text, str):
        raise ValidationError('Send the correct word as {"text": "..."}.')
    return training_service.set_word_label(ctx, profile_id, page_id, wid, text)


@router.get("/profiles/{profile_id}/pages/{page_id}")
def get_page(profile_id: str, page_id: str, ctx: AppContext = Depends(_ctx)):
    page = ctx.store.get_page(profile_id, page_id)
    payload = page_out(page, profile_id, include_lines=True)
    payload["line_crop_url_template"] = (
        f"/api/profiles/{profile_id}/pages/{page_id}/lines/{{index}}/crop"
    )
    return payload


@router.patch("/profiles/{profile_id}/pages/{page_id}")
def update_page(
    profile_id: str, page_id: str, payload: PageUpdate, ctx: AppContext = Depends(_ctx)
):
    page = profile_service.update_page(
        ctx,
        profile_id,
        page_id,
        include=payload.include,
        line_texts=payload.line_texts,
    )
    return page_out(page, profile_id, include_lines=True)


@router.patch("/profiles/{profile_id}/pages/{page_id}/layout")
def edit_page_layout(
    profile_id: str,
    page_id: str,
    payload: dict[str, Any] = Body(...),
    ctx: AppContext = Depends(_ctx),
):
    """Redraw/add line boxes or exclude lines/words (see layout_service)."""
    from app.services.layout_service import edit_layout

    page = edit_layout(ctx, profile_id, page_id, payload)
    return page_out(page, profile_id, include_lines=True)


@router.get("/profiles/{profile_id}/pages/{page_id}/preview")
def page_preview(profile_id: str, page_id: str, ctx: AppContext = Depends(_ctx)):
    page = ctx.store.get_page(profile_id, page_id)
    rel = page.get("preview_relpath")
    if not rel:
        raise NotFoundError("This page has no preview image.")
    path = ctx.store.root / rel
    if not path.exists():
        raise NotFoundError("The page preview file is missing.")
    return FileResponse(
        path,
        media_type="image/jpeg",
        headers={"Cache-Control": "private, max-age=120"},
    )


@router.get("/profiles/{profile_id}/pages/{page_id}/image")
def page_image(profile_id: str, page_id: str, ctx: AppContext = Depends(_ctx)):
    page = ctx.store.get_page(profile_id, page_id)
    rel = page.get("image_relpath")
    if not rel:
        raise NotFoundError("This page has no stored image.")
    path = ctx.store.root / rel
    if not path.exists():
        raise NotFoundError("The page image file is missing.")
    return FileResponse(
        path,
        media_type="image/jpeg",
        headers={"Cache-Control": "private, max-age=120"},
    )


@router.get("/profiles/{profile_id}/pages/{page_id}/lines/{line_index}/crop")
def line_crop(profile_id: str, page_id: str, line_index: int, ctx: AppContext = Depends(_ctx)):
    page = ctx.store.get_page(profile_id, page_id)
    lines = page.get("lines") or []
    if line_index < 0 or line_index >= len(lines):
        raise NotFoundError("Line not found on this page.")
    image_path = ctx.store.root / (page.get("image_relpath") or "")
    if not page.get("image_relpath") or not image_path.exists():
        raise NotFoundError("The page image is missing.")
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise NotFoundError("The page image could not be read.")
    line = lines[line_index]
    x, y, w, h = (int(v) for v in line.get("bbox") or [0, 0, 1, 1])
    pad = max(4, int(float(line.get("x_height") or 20) * 0.35))
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1 = min(image.shape[1], x + w + pad)
    y1 = min(image.shape[0], y + h + pad)
    crop = image[y0:y1, x0:x1]
    ok, encoded = cv2.imencode(".png", crop)
    if not ok:
        raise NotFoundError("The line crop could not be rendered.")
    return Response(
        content=encoded.tobytes(),
        media_type="image/png",
        headers={"Cache-Control": "private, max-age=300"},
    )


@router.get("/profiles/{profile_id}/samples/{sample_id}/svg")
def sample_preview(profile_id: str, sample_id: str, ctx: AppContext = Depends(_ctx)):
    profile = ctx.store.get_profile(profile_id)
    sample = profile_service.find_sample(ctx, profile_id, sample_id)
    style = profile.get("style") or {}
    svg = render_sample_svg(
        sample["vector"]["subpaths"],
        ink_color=style.get("ink_color", "#1f3a6e"),
    )
    return Response(content=svg, media_type="image/svg+xml")


# ---------------------------------------------------------------------------
# Jobs
# ---------------------------------------------------------------------------
@router.get("/jobs", response_model=dict)
def list_jobs(
    active: bool = Query(default=False),
    profile_id: str | None = None,
    document_id: str | None = None,
    limit: int = Query(default=50, ge=1, le=200),
    ctx: AppContext = Depends(_ctx),
):
    jobs = ctx.store.active_jobs() if active else ctx.store.list_jobs()
    if profile_id:
        jobs = [job for job in jobs if job.get("profile_id") == profile_id]
    if document_id:
        jobs = [job for job in jobs if job.get("document_id") == document_id]
    return {"jobs": [job_out(job) for job in jobs[:limit]]}


@router.get("/jobs/{job_id}", response_model=JobOut)
def get_job(job_id: str, ctx: AppContext = Depends(_ctx)):
    return job_out(ctx.store.get_job(job_id))


# ---------------------------------------------------------------------------
# Documents
# ---------------------------------------------------------------------------
@router.post("/documents", status_code=status.HTTP_202_ACCEPTED)
def create_document(payload: DocumentCreate, ctx: AppContext = Depends(_ctx)):
    settings = payload.settings.model_dump(exclude_none=True) if payload.settings else None
    document, job = document_service.create_document(
        ctx,
        profile_id=payload.profile_id,
        name=payload.name,
        text=payload.text,
        settings=settings,
    )
    return {"document": document_out(document), "job": job_out(job)}


@router.get("/documents")
def list_documents(ctx: AppContext = Depends(_ctx)):
    documents = document_service.list_documents(ctx)
    return {"documents": [document_out(document) for document in documents]}


@router.get("/documents/{document_id}", response_model=DocumentOut)
def get_document(document_id: str, ctx: AppContext = Depends(_ctx)):
    return document_out(document_service.get_document(ctx, document_id), include_text=True)


@router.delete("/documents/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_document(document_id: str, ctx: AppContext = Depends(_ctx)):
    document_service.delete_document(ctx, document_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/documents/{document_id}/svg")
def download_svg(
    document_id: str,
    page: int | None = Query(default=None, ge=1),
    ctx: AppContext = Depends(_ctx),
):
    document = document_service.get_document(ctx, document_id)
    if page is not None:
        path = document_service.artifact_path(ctx, document_id, "svg", page)
        return FileResponse(
            path,
            media_type="image/svg+xml",
            filename=safe_download_name(f"{document['name']}-page-{page}", ".svg"),
        )
    page_count = int(document.get("page_count") or 0)
    if page_count > 1:
        path = document_service.artifact_path(ctx, document_id, "zip")
        return FileResponse(
            path,
            media_type="application/zip",
            filename=safe_download_name(f"{document['name']}-svg", ".zip"),
        )
    path = document_service.artifact_path(ctx, document_id, "svg", 1)
    return FileResponse(
        path,
        media_type="image/svg+xml",
        filename=safe_download_name(document["name"], ".svg"),
    )


@router.get("/documents/{document_id}/pdf")
def download_pdf(document_id: str, ctx: AppContext = Depends(_ctx)):
    document = document_service.get_document(ctx, document_id)
    path = document_service.artifact_path(ctx, document_id, "pdf")
    return FileResponse(
        path,
        media_type="application/pdf",
        filename=safe_download_name(document["name"], ".pdf"),
    )


@router.get("/documents/{document_id}/preview/{page}")
def document_preview(document_id: str, page: int, ctx: AppContext = Depends(_ctx)):
    path = document_service.artifact_path(ctx, document_id, "preview", page)
    return FileResponse(
        path,
        media_type="image/png",
        headers={"Cache-Control": "private, max-age=300"},
    )


@router.get("/documents/{document_id}/svg/pages/{page}")
def document_page_svg(document_id: str, page: int, ctx: AppContext = Depends(_ctx)):
    """Inline SVG for the preview pane (no attachment disposition)."""
    path = document_service.artifact_path(ctx, document_id, "svg", page)
    return FileResponse(path, media_type="image/svg+xml")


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
def _settings_payload(ctx: AppContext) -> dict[str, Any]:
    return {
        "settings": ctx.store.get_settings_doc(),
        "limits": limits_payload(ctx.settings),
        "storage": ctx.storage.usage_bytes(),
        "ocr": get_ocr_engine(ctx.settings).status(),
        "page_sizes": {
            key: {"width_mm": value[0], "height_mm": value[1]}
            for key, value in PAGE_SIZES_MM.items()
        },
        "disclosure": DISCLOSURE_TEXT,
        "version": ctx.settings.app_version,
    }


@router.get("/settings", response_model=SettingsOut)
def get_settings_route(ctx: AppContext = Depends(_ctx)):
    return _settings_payload(ctx)


@router.patch("/settings", response_model=SettingsOut)
def update_settings_route(payload: SettingsUpdate, ctx: AppContext = Depends(_ctx)):
    values = payload.model_dump(exclude_none=True)
    if values:
        ctx.store.save_settings_doc(values)
    return _settings_payload(ctx)


@router.delete("/settings/generated-documents")
def clear_generated_documents(ctx: AppContext = Depends(_ctx)):
    documents = ctx.store.list_generated()
    for document in documents:
        document_service.delete_document(ctx, document["id"])
    return {"deleted": len(documents)}


@router.delete("/settings/all-data")
def purge_local_data(
    confirm: str = Query(default=""),
    ctx: AppContext = Depends(_ctx),
):
    if confirm != "DELETE":
        raise ValidationError("Type DELETE in the confirm field to erase all local InkClone data.")
    ctx.store.purge_all()
    return {"deleted": True, "message": "All profiles, documents, jobs and settings were removed."}
