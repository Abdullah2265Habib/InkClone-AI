"""Personal model lifecycle: dataset folder, training jobs, model checking."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from app.context import AppContext
from app.core.errors import ConflictError, NotFoundError, ProcessingError, ValidationError
from app.core.logging import get_logger
from app.handwriting.bank import build_bank
from app.ml.charset import normalize_label
from app.pdf_processing.pipeline import process_document
from app.pdf_processing.render import inspect_pdf
from app.services.storage import slugify
from app.store.local_store import utcnow_iso

logger = get_logger(__name__)

# Training saturates the CPU; never run two at once.
_TRAIN_LOCK = threading.Lock()


# ---------------------------------------------------------------------------
# Dataset folder
# ---------------------------------------------------------------------------
def ensure_dataset_folder(ctx: AppContext, profile: dict[str, Any]) -> str:
    folder = profile.get("dataset_folder")
    if folder:
        ctx.storage.dataset_folder(folder)
        return folder
    base = slugify(profile.get("name") or "handwriting")
    taken = {p.get("dataset_folder") for p in ctx.store.list_profiles() if p["id"] != profile["id"]}
    folder = base
    counter = 2
    while folder in taken:
        folder = f"{base}-{counter}"
        counter += 1
    ctx.storage.dataset_folder(folder)
    profile["dataset_folder"] = folder
    ctx.store.save_profile(profile)
    return folder


def migrate_legacy_documents(ctx: AppContext, profile_id: str) -> int:
    """Move PDFs stored by older versions (storage/.../sources) into the
    profile's ``dataset/<folder>/`` so all handwriting PDFs live in one place."""
    profile = ctx.store.get_profile(profile_id)
    folder = ensure_dataset_folder(ctx, profile)
    moved = 0
    for document in ctx.store.list_reference_documents(profile_id):
        if document.get("dataset_relpath") or not document.get("stored_relpath"):
            continue
        try:
            source = ctx.storage.absolute(document["stored_relpath"])
        except Exception:  # noqa: BLE001 - malformed legacy path
            continue
        if not source.exists():
            continue
        target = ctx.storage.unique_dataset_path(
            folder, document.get("original_filename") or source.name
        )
        source.replace(target)
        document["dataset_relpath"] = ctx.storage.dataset_relative(target)
        document["stored_relpath"] = ""
        ctx.store.save_reference_document(document)
        moved += 1
    if moved:
        logger.info("moved %s legacy PDF(s) into dataset/%s", moved, folder)
    return moved


def migrate_all_profiles(ctx: AppContext) -> None:
    from app.services.alphabet_service import migrate_alphabet_source

    for profile in ctx.store.list_profiles():
        try:
            migrate_legacy_documents(ctx, profile["id"])
            migrate_alphabet_source(ctx, profile["id"])
        except Exception:  # noqa: BLE001 - never block startup
            logger.exception("dataset migration failed for %s", profile.get("id"))


def sync_dataset_folder(ctx: AppContext, profile_id: str) -> list[dict[str, Any]]:
    """Register PDFs that were copied into the profile's dataset folder."""
    profile = ctx.store.get_profile(profile_id)
    folder = ensure_dataset_folder(ctx, profile)
    folder_path = ctx.storage.dataset_folder(folder)
    known = {
        doc.get("dataset_relpath")
        for doc in ctx.store.list_reference_documents(profile_id)
        if doc.get("dataset_relpath")
    }
    created = []
    for pdf in sorted(folder_path.glob("*.pdf")) + sorted(folder_path.glob("*.PDF")):
        rel = ctx.storage.dataset_relative(pdf)
        if rel in known:
            continue
        try:
            info = inspect_pdf(pdf, ctx.settings.max_pages_per_document)
        except Exception as exc:  # noqa: BLE001 - report and skip unreadable files
            logger.warning("skipping unreadable dataset PDF %s: %s", pdf.name, exc)
            continue
        created.append(
            ctx.store.create_reference_document(
                profile_id,
                original_filename=pdf.name,
                dataset_relpath=rel,
                page_count=info.page_count,
                size_bytes=pdf.stat().st_size,
            )
        )
        known.add(rel)
    if created:
        profile = ctx.store.get_profile(profile_id)
        profile["needs_retrain"] = True
        ctx.store.save_profile(profile)
    return created


# ---------------------------------------------------------------------------
# Training job
# ---------------------------------------------------------------------------
def _has_active_job(ctx: AppContext, profile_id: str) -> bool:
    return any(
        job.get("profile_id") == profile_id and job.get("status") in {"queued", "running"}
        for job in ctx.store.active_jobs()
    )


def _needs_processing(ctx: AppContext, profile_id: str, document: dict[str, Any]) -> bool:
    if document.get("status") != "processed":
        return True
    pages = ctx.store.list_pages(profile_id, document["id"])
    if not pages:
        return True
    return any(
        page.get("status") == "processed" and int(page.get("layout_version") or 1) < 2
        for page in pages
    )


def start_training(
    ctx: AppContext, profile_id: str, *, preset: str | None = None
) -> tuple[dict[str, Any], dict[str, Any]]:
    from app.services import alphabet_service

    profile = ctx.store.get_profile(profile_id)
    if _has_active_job(ctx, profile_id):
        raise ConflictError("A job is already running for this profile.")
    documents = ctx.store.list_reference_documents(profile_id)
    if not documents and not alphabet_service.has_confirmed(ctx, profile_id):
        raise ValidationError(
            "Add at least one handwritten PDF, or upload a confirmed alphabet sheet, "
            "before training."
        )
    preset = preset or ctx.settings.training_preset
    if preset not in {"fast", "balanced", "best"}:
        raise ValidationError("Training preset must be fast, balanced or best.")

    profile["status"] = "processing"
    profile["error"] = None
    ctx.store.save_profile(profile)
    job = ctx.store.create_job(kind="train", profile_id=profile_id)

    def work(progress):
        with _TRAIN_LOCK:
            return _train_job(ctx, profile_id, preset, progress)

    ctx.jobs.submit(job["id"], work)
    return job, ctx.store.get_profile(profile_id)


def process_pending_documents(ctx: AppContext, profile_id: str, progress) -> int:
    """Render + segment PDFs that are new or used the old layout analysis."""
    documents = ctx.store.list_reference_documents(profile_id)
    pending = [d for d in documents if _needs_processing(ctx, profile_id, d)]
    profile = ctx.store.get_profile(profile_id)
    budget = {"remaining": int(ctx.settings.ocr_max_lines_per_job)}
    for index, document in enumerate(pending):
        ctx.store.delete_pages(profile_id, document["id"])
        document["status"] = "processing"
        ctx.store.save_reference_document(document)
        process_document(
            store=ctx.store,
            storage=ctx.storage,
            settings=ctx.settings,
            profile=profile,
            document=document,
            progress=lambda value, stage, i=index, n=len(pending): progress(
                value, f"Reading PDF {i + 1}/{n}: {stage}"
            ),
            ocr_budget=budget,
            page_progress_base=index / max(1, len(pending)),
            page_progress_span=1.0 / max(1, len(pending)),
        )
    # Pages analysed by an older layout version: re-run layout from the
    # stored mask (fast), keeping labels and user edits.
    from app.pdf_processing.layout import LAYOUT_VERSION
    from app.services.layout_service import relayout_page

    stale = [
        page
        for page in ctx.store.list_pages(profile_id)
        if page.get("status") == "processed"
        and int(page.get("layout_version") or 1) < LAYOUT_VERSION
    ]
    for n, page in enumerate(stale):
        relayout_page(ctx, page)
        progress((n + 1) / len(stale), f"Updating line detection ({n + 1}/{len(stale)} pages)")
    return len(pending) + len(stale)


def run_teacher(ctx: AppContext, pages: list[dict[str, Any]], progress) -> int:
    """Budgeted TrOCR pass over new pages (skipped if TrOCR is unavailable)."""
    from app.ml.dataset import usable_pages
    from app.ml.teacher import label_pages
    from app.pdf_processing.ocr import TrOcrEngine

    budget = int(ctx.settings.teacher_lines_budget)
    if budget <= 0 or not pages:
        return 0
    engine = TrOcrEngine(ctx.settings)
    if not engine._imports_ok:
        logger.info("TrOCR teacher unavailable; training with self-labels only")
        return 0
    from app.ml.device import select_device

    if select_device(ctx.settings.training_device).kind in {"cuda", "mps"}:
        budget *= 4  # ~20x faster on a GPU: read many more lines in less time
    return label_pages(
        ctx.store.root,
        usable_pages(pages),
        engine=engine,
        budget_lines=budget,
        save_page=ctx.store.save_page,
        progress=progress,
    )


def _train_job(ctx: AppContext, profile_id: str, preset: str, progress) -> dict[str, Any]:
    from app.ml.dataset import collect_words
    from app.ml.trainer import (
        current_version_dir,
        next_version_dir,
        publish_version,
        train_personal_model,
    )
    from app.services import alphabet_service

    # 1) Analyze new or outdated PDFs (cached afterwards; the model itself is
    #    always trained from scratch).
    process_pending_documents(ctx, profile_id, lambda f, s: progress(0.05 * f, s))

    pages = ctx.store.list_pages(profile_id)
    run_teacher(ctx, pages, lambda f, s: progress(0.05 + 0.07 * f, s))
    pages = ctx.store.list_pages(profile_id)
    progress(0.12, "Collecting word images from your pages")
    words = collect_words(
        ctx.store.root,
        pages,
        progress=lambda f: progress(0.12 + 0.03 * f, "Collecting word images"),
    )
    letters = alphabet_service.letter_samples(ctx, profile_id)
    if len(words) < 20 and not letters:
        raise ProcessingError(
            "Too little handwriting was detected to train a model. Add more pages with "
            "clear dark ink on plain paper, or upload an alphabet sheet."
        )

    models_dir = ctx.storage.models_dir(profile_id)
    new_dir = next_version_dir(models_dir)
    previous = current_version_dir(models_dir)
    try:
        metrics = train_personal_model(
            words=words,
            letters=letters,
            out_dir=new_dir,
            preset=preset,
            min_pseudo_confidence=ctx.settings.min_pseudo_label_confidence,
            threads=ctx.settings.training_threads,
            device=ctx.settings.training_device,
            progress=lambda f, s: progress(0.15 + 0.78 * f, s),
        )
    except Exception:
        import shutil

        shutil.rmtree(new_dir, ignore_errors=True)
        raise

    # 2) Rebuild the glyph bank from the new model's readings, then add the
    #    alphabet glyphs. They are verified by the writer, so they fill letters
    #    that no confidently-read word happened to contain.
    progress(0.94, "Extracting your letters for handwriting generation")
    predictions = json.loads((new_dir / "predictions.json").read_text(encoding="utf-8"))
    profile = ctx.store.get_profile(profile_id)
    bank, metadata = build_bank(
        ctx.store.root,
        profile,
        pages,
        predictions,
        ctx.settings,
        model_version=new_dir.name,
        progress=lambda f: progress(0.94 + 0.04 * f, "Extracting your letters"),
    )
    letter_chars, letter_style = alphabet_service.letter_bank(ctx, profile_id)
    if letter_chars:
        bank, metadata = alphabet_service.merge_letters_into_bank(
            bank,
            metadata,
            letter_chars,
            letter_style,
            max_samples_per_char=ctx.settings.max_samples_per_char,
        )
    ctx.store.write_bank(profile_id, bank)
    apply_model_drafts(ctx, profile_id, predictions)

    # 3) Publish: the new version becomes current, older versions are deleted.
    removed = publish_version(models_dir, new_dir)
    profile = ctx.store.get_profile(profile_id)
    profile.update(metadata)
    profile["status"] = "ready" if metadata["model_status"] == "trained" else "review"
    profile["needs_retrain"] = False
    profile["error"] = (
        None
        if metadata["model_status"] == "trained"
        else ("The model could not read your pages confidently. Verify some words and retrain.")
    )
    profile["version"] = int(profile.get("version", 1)) + 1
    profile["model"] = {
        "version": new_dir.name,
        "trained_at": utcnow_iso(),
        "preset": preset,
        "replaced": removed,
        "previous": previous.name if previous else None,
        "metrics": _metrics_summary(metrics),
    }
    ctx.store.save_profile(profile)
    return {
        "model_version": new_dir.name,
        "deleted_versions": removed,
        "words": metrics["words_total"],
        "confident_words": metrics["confident_words"],
        "verified_words": metrics["verified_words"],
        "test": metrics["test"],
        "char_sample_count": metadata["char_sample_count"],
        "word_sample_count": metadata["word_sample_count"],
        "coverage_percent": metadata["coverage_percent"],
        "alphabet_samples": metadata.get("alphabet_samples", 0),
        "seconds": metrics["trained_seconds"],
    }


def apply_model_drafts(
    ctx: AppContext, profile_id: str, predictions: list[dict[str, Any]]
) -> None:
    """Show the model's reading as a draft on every line of the review page.

    Drafts are stored with ``source="model"`` and never count as verified
    labels; only text the user saves (or confirms) becomes ``manual``.
    """
    by_page: dict[str, dict[int, dict[str, Any]]] = {}
    for pred in predictions:
        by_page.setdefault(pred["page_id"], {})[int(pred["wid"])] = pred
    for page in ctx.store.list_pages(profile_id):
        preds = by_page.get(page["id"])
        if not preds:
            continue
        for line in page.get("lines") or []:
            texts: list[str] = []
            confs: list[float] = []
            for word in line.get("words") or []:
                pred = preds.get(int(word.get("wid", -1)))
                if pred is None:
                    word.pop("model_text", None)
                    continue
                word["model_text"] = pred.get("prediction") or ""
                word["model_confidence"] = round(float(pred.get("confidence") or 0.0), 3)
                if word.get("excluded") or not word["model_text"]:
                    continue
                texts.append(word["model_text"])
                confs.append(word["model_confidence"])
            if line.get("source") in {"manual", "ocr"} and line.get("text"):
                continue
            line["text"] = " ".join(texts)
            line["source"] = "model" if texts else "none"
            line["confidence"] = round(float(np.mean(confs)), 3) if confs else 0.0
        ctx.store.save_page(page)


def _metrics_summary(metrics: dict[str, Any]) -> dict[str, Any]:
    keys = [
        "preset",
        "trained_seconds",
        "parameters",
        "words_total",
        "verified_words",
        "verified_test_words",
        "confident_words",
        "confident_ratio",
        "test",
        "synthetic_accuracy",
        "palace_script",
        "pseudo_labels_per_round",
        "alphabet_letters",
        "alphabet_characters",
        "composed_words",
    ]
    return {key: metrics.get(key) for key in keys}


# ---------------------------------------------------------------------------
# Model check (verification) queries
# ---------------------------------------------------------------------------
def _version_dir(ctx: AppContext, profile_id: str) -> Path:
    from app.ml.trainer import current_version_dir

    path = current_version_dir(ctx.storage.models_dir(profile_id))
    if path is None:
        raise NotFoundError("This profile has no trained model yet. Train it first.")
    return path


_PRED_CACHE: dict[str, tuple[float, list[dict[str, Any]]]] = {}


def load_predictions(ctx: AppContext, profile_id: str) -> tuple[Path, list[dict[str, Any]]]:
    version = _version_dir(ctx, profile_id)
    path = version / "predictions.json"
    if not path.exists():
        raise NotFoundError("Model predictions are missing; retrain the profile.")
    mtime = path.stat().st_mtime
    cached = _PRED_CACHE.get(str(path))
    if cached and cached[0] == mtime:
        return version, cached[1]
    data = json.loads(path.read_text(encoding="utf-8"))
    _PRED_CACHE[str(path)] = (mtime, data)
    return version, data


def model_overview(ctx: AppContext, profile_id: str) -> dict[str, Any]:
    profile = ctx.store.get_profile(profile_id)
    version, predictions = load_predictions(ctx, profile_id)
    metrics = json.loads((version / "metrics.json").read_text(encoding="utf-8"))
    verified = [p for p in predictions if p.get("label")]
    agree = sum(1 for p in verified if p["prediction"] == p["label"])
    return {
        "version": version.name,
        "trained_at": (profile.get("model") or {}).get("trained_at"),
        "metrics": metrics,
        "counts": {
            "words": len(predictions),
            "confident": sum(1 for p in predictions if p.get("confident")),
            "uncertain": sum(1 for p in predictions if not p.get("confident")),
            "verified": len(verified),
            "verified_correct": agree,
            "verified_wrong": len(verified) - agree,
        },
        "needs_retrain": bool(profile.get("needs_retrain")),
    }


def list_predictions(
    ctx: AppContext,
    profile_id: str,
    *,
    view: str = "all",
    query: str = "",
    offset: int = 0,
    limit: int = 60,
) -> dict[str, Any]:
    _version, predictions = load_predictions(ctx, profile_id)
    current = _current_word_boxes(ctx, profile_id)
    items = [p for p in predictions if current.get(p["key"]) == list(p["bbox"])]
    stale = len(predictions) - len(items)
    if view == "confident":
        items = [p for p in items if p.get("confident")]
    elif view == "uncertain":
        items = [p for p in items if not p.get("confident")]
    elif view == "verified":
        items = [p for p in items if p.get("label")]
    elif view == "wrong":
        items = [p for p in items if p.get("label") and p["label"] != p["prediction"]]
    elif view == "test":
        items = [p for p in items if p.get("label") and p.get("split") == "test"]
    if query:
        q = query.lower()
        items = [
            p
            for p in items
            if q in (p.get("prediction") or "").lower() or q in (p.get("label") or "").lower()
        ]
    if view == "uncertain":
        items = sorted(items, key=lambda p: -float(p.get("confidence") or 0))
    total = len(items)
    page = items[offset : offset + limit]
    return {
        "total": total,
        "stale": stale,
        "offset": offset,
        "limit": limit,
        "items": [_prediction_out(profile_id, p) for p in page],
    }


def _prediction_out(profile_id: str, p: dict[str, Any]) -> dict[str, Any]:
    base = f"/api/profiles/{profile_id}/pages/{p['page_id']}/words/{p['wid']}"
    label = p.get("label") or ""
    return {
        "key": p["key"],
        "page_id": p["page_id"],
        "wid": p["wid"],
        "page_index": p.get("page_index"),
        "line_index": p.get("line_index"),
        "prediction": p.get("prediction") or "",
        "raw": p.get("raw") or "",
        "confidence": p.get("confidence") or 0.0,
        "confident": bool(p.get("confident")),
        "in_lexicon": bool(p.get("in_lexicon")),
        "label": label,
        "correct": (label == p.get("prediction")) if label else None,
        "split": p.get("split"),
        "image_url": f"{base}/image",
        "chars": [
            {
                "char": ch,
                "confidence": c[2] if len(c) > 2 else None,
                "image_url": f"{base}/chars/{i}/image",
            }
            for i, (ch, c) in enumerate(
                zip(p.get("prediction") or "", p.get("chars") or [], strict=False)
            )
        ],
    }


def _find_prediction(ctx: AppContext, profile_id: str, page_id: str, wid: int) -> dict[str, Any]:
    _version, predictions = load_predictions(ctx, profile_id)
    key = f"{page_id}:{wid}"
    for p in predictions:
        if p["key"] == key:
            return p
    raise NotFoundError("Word not found in the current model's results.")


def _current_word_boxes(ctx: AppContext, profile_id: str) -> dict[str, list[int]]:
    """``page_id:wid`` → bbox for the pages' current layout.

    After a line box is edited the page's words are renumbered, so results
    from the previous training no longer match until the model is retrained.
    """
    boxes: dict[str, list[int]] = {}
    for page in ctx.store.list_pages(profile_id):
        for line in page.get("lines") or []:
            for word in line.get("words") or []:
                if "wid" in word:
                    boxes[f"{page['id']}:{word['wid']}"] = [int(v) for v in word["bbox"]]
    return boxes


def _page_word(ctx: AppContext, profile_id: str, page_id: str, wid: int) -> tuple[dict, dict]:
    page = ctx.store.get_page(profile_id, page_id)
    for line in page.get("lines") or []:
        for word in line.get("words") or []:
            if int(word.get("wid", -1)) == wid:
                return page, word
    raise NotFoundError("Word not found on this page.")


def word_image(
    ctx: AppContext, profile_id: str, page_id: str, wid: int, char_index: int | None = None
) -> bytes:
    """PNG crop of the original page photo for a word (or one of its letters)."""
    page, word = _page_word(ctx, profile_id, page_id, wid)
    image_path = ctx.store.root / (page.get("image_relpath") or "")
    if not page.get("image_relpath") or not image_path.exists():
        raise NotFoundError("The page image is missing.")
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise NotFoundError("The page image could not be read.")
    x, y, w, h = (int(v) for v in word["bbox"])
    pad = max(4, int(float(word.get("x_height") or 20) * 0.25))
    if char_index is not None:
        pred = _find_prediction(ctx, profile_id, page_id, wid)
        chars = pred.get("chars") or []
        if char_index < 0 or char_index >= len(chars):
            raise NotFoundError("Letter not found for this word.")
        x0c, x1c = float(chars[char_index][0]), float(chars[char_index][1])
        x, w = x + int(np.floor(x0c)), max(2, int(np.ceil(x1c - x0c)))
        pad = max(2, pad // 2)
    y0, x0 = max(0, y - pad), max(0, x - pad)
    y1, x1 = min(image.shape[0], y + h + pad), min(image.shape[1], x + w + pad)
    crop = image[y0:y1, x0:x1]
    if crop.size == 0:
        raise NotFoundError("Empty crop.")
    ok, buf = cv2.imencode(".png", crop)
    if not ok:
        raise ProcessingError("Could not encode the crop.")
    return buf.tobytes()


def set_word_label(
    ctx: AppContext, profile_id: str, page_id: str, wid: int, text: str
) -> dict[str, Any]:
    """Store the user's correct reading for a word (used in the next training)."""
    cleaned = normalize_label(text or "")
    if len(cleaned) > 64:
        raise ValidationError("A word label can be at most 64 characters.")
    page, word = _page_word(ctx, profile_id, page_id, wid)
    word["text"] = cleaned
    word["source"] = "manual" if cleaned else "none"
    word["confidence"] = 1.0 if cleaned else 0.0
    page["updated_at"] = utcnow_iso()
    ctx.store.save_page(page)

    # Reflect immediately in the current results (no retraining needed to view).
    try:
        version, predictions = load_predictions(ctx, profile_id)
        key = f"{page_id}:{wid}"
        for p in predictions:
            if p["key"] == key:
                p["label"] = cleaned
                p["label_source"] = "manual" if cleaned else "none"
                result = _prediction_out(profile_id, p)
                break
        else:
            result = None
        (version / "predictions.json").write_text(json.dumps(predictions), encoding="utf-8")
        _PRED_CACHE.pop(str(version / "predictions.json"), None)
    except NotFoundError:
        result = None
    profile = ctx.store.get_profile(profile_id)
    profile["needs_retrain"] = True
    ctx.store.save_profile(profile)
    return {"word": result, "label": cleaned}


def letters_overview(ctx: AppContext, profile_id: str) -> dict[str, Any]:
    """Per-letter glyph samples the generator will use, with source crops."""
    from app.core.constants import COVERAGE_CHARS

    bank = ctx.store.read_bank(profile_id) or {}
    chars = bank.get("chars") or {}
    out = []
    for ch in COVERAGE_CHARS:
        samples = chars.get(ch) or []
        out.append(
            {
                "char": ch,
                "count": len(samples),
                "samples": [
                    {
                        "id": s["id"],
                        "quality": s.get("quality"),
                        "verified": bool(s.get("verified")),
                        "svg_url": f"/api/profiles/{profile_id}/samples/{s['id']}/svg",
                        "context": s.get("context"),
                    }
                    for s in samples[:10]
                ],
            }
        )
    return {
        "letters": out,
        "coverage": bank.get("coverage"),
        "model_version": bank.get("model_version"),
    }
