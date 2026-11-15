"""Generated document lifecycle and background generation."""

from __future__ import annotations

from typing import Any

from app.context import AppContext
from app.core.errors import ConflictError, NotFoundError, ProcessingError, ValidationError
from app.handwriting.synthesize import normalize_text, synthesize_document
from app.rendering.export import export_document
from app.store.local_store import _new_id

DEFAULT_SETTINGS = {
    "page_size": "A4",
    "margin_mm": 20.0,
    "line_spacing": 1.0,
    "handwriting_scale": 8.5,
    "ink_color": "#1f3a6e",
    "paper_style": "plain",
    "seed": 1337,
}


def _resolve_settings(ctx: AppContext, overrides: dict[str, Any] | None) -> dict[str, Any]:
    stored = ctx.store.get_settings_doc()
    values = {
        "page_size": stored.get("default_page_size", ctx.settings.default_page_size),
        "margin_mm": stored.get("default_margin_mm", ctx.settings.default_margin_mm),
        "line_spacing": stored.get(
            "default_line_spacing", ctx.settings.default_line_spacing
        ),
        "handwriting_scale": stored.get(
            "default_handwriting_scale", ctx.settings.default_handwriting_scale
        ),
        "ink_color": stored.get("default_ink_color", ctx.settings.default_ink_color),
        "paper_style": stored.get("default_paper_style", ctx.settings.default_paper_style),
        "seed": stored.get("default_seed", ctx.settings.default_seed),
    }
    if overrides:
        for key, value in overrides.items():
            if value is not None:
                values[key] = value
    values["max_pages"] = ctx.settings.max_document_pages
    values["timeout_seconds"] = ctx.settings.generation_timeout_seconds
    return values


def create_document(
    ctx: AppContext,
    *,
    profile_id: str,
    name: str,
    text: str,
    settings: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    profile = ctx.store.get_profile(profile_id)
    if profile.get("status") != "ready":
        raise ConflictError(
            "This handwriting profile is not ready. Finish processing and build it first."
        )
    bank = ctx.store.read_bank(profile_id)
    if not bank:
        raise ProcessingError("This profile has no saved handwriting bank. Rebuild the profile.")
    cleaned = normalize_text(text)
    if not cleaned.strip():
        raise ValidationError("Enter some text to generate.")
    if len(cleaned) > ctx.settings.max_document_chars:
        raise ValidationError(
            f"Text is too long ({len(cleaned)} characters). The limit is "
            f"{ctx.settings.max_document_chars}."
        )
    name = (name or "").strip()[:160] or "Untitled handwriting"
    resolved = _resolve_settings(ctx, settings)
    seed = int(resolved.get("seed", ctx.settings.default_seed))
    if not 0 <= seed <= 2_147_483_647:
        raise ValidationError("Seed must be between 0 and 2147483647.")

    document_id = _new_id("gdoc")
    record = ctx.store.create_generated(
        {
            "id": document_id,
            "profile_id": profile_id,
            "name": name,
            "text": cleaned,
            "settings": resolved,
            "seed": seed,
            "status": "queued",
            "page_count": 0,
            "output_relpath": None,
            "svg_relpaths": [],
            "zip_relpath": None,
            "pdf_relpath": None,
            "preview_relpaths": [],
            "warnings": [],
            "stats": None,
            "validation": None,
            "error": None,
        }
    )
    job = ctx.store.create_job(kind="generate", profile_id=profile_id, document_id=document_id)

    def work(progress):
        progress(0.04, "Loading handwriting profile")
        profile_local = ctx.store.get_profile(profile_id)
        if profile_local.get("status") != "ready":
            raise ProcessingError("The profile changed while generating. Rebuild it and retry.")
        bank_local = ctx.store.read_bank(profile_id)
        if not bank_local:
            raise ProcessingError("The handwriting bank is missing. Rebuild the profile.")
        progress(0.12, "Composing handwriting")
        model = synthesize_document(
            text=record["text"],
            bank=bank_local,
            settings=resolved,
            profile_name=profile_local.get("name", ""),
        )
        progress(0.62, f"Rendering {len(model.pages)} page(s)")
        output_dir = ctx.storage.document_dir(document_id)
        artifacts = export_document(model, output_dir, ctx.storage.root)
        progress(0.94, "Validating exported files")
        updated = ctx.store.get_generated(document_id)
        updated.update(
            {
                "status": "ready",
                "page_count": len(model.pages),
                "output_relpath": ctx.storage.relative(output_dir),
                "svg_relpaths": artifacts["svg_relpaths"],
                "zip_relpath": artifacts["zip_relpath"],
                "pdf_relpath": artifacts["pdf_relpath"],
                "preview_relpaths": artifacts["preview_relpaths"],
                "warnings": model.warnings,
                "stats": {
                    **model.stats,
                    "svg_validation": artifacts["svg_validation"],
                    "pdf_validation": artifacts["pdf_validation"],
                },
                "validation": {
                    "svg": artifacts["svg_validation"],
                    "pdf": artifacts["pdf_validation"],
                },
                "error": None,
            }
        )
        ctx.store.save_generated(updated)
        return {
            "document_id": document_id,
            "pages": len(model.pages),
            "fallback_glyphs": model.stats.get("fallback_glyphs", 0),
            "warnings": len(model.warnings),
        }

    ctx.jobs.submit(job["id"], work)
    return record, job


def list_documents(ctx: AppContext) -> list[dict[str, Any]]:
    documents = ctx.store.list_generated()
    profiles = {profile["id"]: profile.get("name", "") for profile in ctx.store.list_profiles()}
    for document in documents:
        document["profile_name"] = profiles.get(document.get("profile_id"), "Deleted profile")
    return documents


def get_document(ctx: AppContext, document_id: str) -> dict[str, Any]:
    document = ctx.store.get_generated(document_id)
    try:
        profile = ctx.store.get_profile(document["profile_id"])
        document["profile_name"] = profile.get("name", "")
    except NotFoundError:
        document["profile_name"] = "Deleted profile"
    return document


def delete_document(ctx: AppContext, document_id: str) -> None:
    ctx.store.delete_generated(document_id)
    ctx.storage.delete_document(document_id)


def artifact_path(ctx: AppContext, document_id: str, kind: str, page: int | None = None):
    document = ctx.store.get_generated(document_id)
    if document.get("status") != "ready":
        raise ConflictError("This document is not ready for download.")
    if kind == "pdf":
        rel = document.get("pdf_relpath")
    elif kind == "zip":
        rel = document.get("zip_relpath")
    elif kind == "svg":
        rels = document.get("svg_relpaths") or []
        if not rels:
            raise NotFoundError("No SVG output is available for this document.")
        index = (page or 1) - 1
        if index < 0 or index >= len(rels):
            raise NotFoundError("That page does not exist in this document.")
        rel = rels[index]
    elif kind == "preview":
        rels = document.get("preview_relpaths") or []
        index = (page or 1) - 1
        if index < 0 or index >= len(rels):
            raise NotFoundError("That preview page does not exist.")
        rel = rels[index]
    else:
        raise NotFoundError("Unknown artifact type.")
    if not rel:
        raise NotFoundError("That artifact is not available for this document.")
    path = ctx.store.root / rel
    if not path.exists():
        raise NotFoundError("The requested file is missing from local storage.")
    return path
