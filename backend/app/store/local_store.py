"""Filesystem-backed persistence for InkClone.

Everything lives under the configured storage directory:

    storage/
      settings.json
      profiles/<profile_id>/profile.json
      profiles/<profile_id>/handwriting_bank.json
      profiles/<profile_id>/sources/<document_id>.pdf
      profiles/<profile_id>/documents/<document_id>/document.json
      profiles/<profile_id>/documents/<document_id>/pages/<page_id>.json
      profiles/<profile_id>/documents/<document_id>/pages/<page_id>.jpg
      documents/<document_id>/document.json
      documents/<document_id>/page-01.svg
      documents/<document_id>/document.pdf
      jobs/<job_id>.json

Writes are atomic (temp file + ``os.replace``) and serialized with a process
lock. The app is a single-process local server; if it is ever scaled out, the
lock should be replaced with an OS file lock.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import threading
import time
import uuid
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.core.config import get_settings
from app.core.constants import (
    DOCUMENT_SCHEMA_VERSION,
    PROFILE_SCHEMA_VERSION,
    SETTINGS_SCHEMA_VERSION,
)
from app.core.errors import ConflictError, NotFoundError, StorageError

_LOCK = threading.RLock()
_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{4,64}$")


def utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:20]}"


def _check_id(value: str, label: str = "identifier") -> str:
    if not isinstance(value, str) or not _ID_RE.match(value):
        raise NotFoundError(f"Invalid {label}.")
    return value


class LocalStore:
    """JSON record store with artifact directories."""

    def __init__(self, root: Path | None = None) -> None:
        self.root = (root or get_settings().storage_dir).resolve()
        self.profiles_root = self.root / "profiles"
        self.documents_root = self.root / "documents"
        self.jobs_root = self.root / "jobs"
        for folder in (self.root, self.profiles_root, self.documents_root, self.jobs_root):
            folder.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Low-level helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _read_json(path: Path, default: Any = None) -> Any:
        """Read a JSON record, retrying across Windows replace windows.

        ``os.replace`` is atomic at the filesystem level, but Windows can still
        briefly fail an ``open`` with a sharing violation while another thread
        swaps the file. UI polling and background jobs read the same job record
        concurrently, so a short retry avoids spurious 500s.
        """
        if not path.exists():
            return default
        last_error: Exception | None = None
        for attempt in range(8):
            try:
                with path.open("r", encoding="utf-8") as handle:
                    return json.load(handle)
            except (OSError, json.JSONDecodeError) as exc:
                last_error = exc
                if attempt < 7:
                    time.sleep(0.01 * (attempt + 1))
        raise StorageError(
            "A local InkClone record could not be read. It may be corrupted."
        ) from last_error

    @staticmethod
    def _write_json(path: Path, payload: Any) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
        try:
            with tmp.open("w", encoding="utf-8", newline="\n") as handle:
                json.dump(payload, handle, ensure_ascii=False, indent=2)
                handle.flush()
                os.fsync(handle.fileno())
            last_error: OSError | None = None
            for attempt in range(10):
                try:
                    os.replace(tmp, path)
                    return
                except OSError as exc:
                    last_error = exc
                    time.sleep(0.02 * (attempt + 1))
            raise last_error or OSError("replace failed")
        except OSError as exc:
            tmp.unlink(missing_ok=True)
            raise StorageError("InkClone could not write a local record.") from exc

    def _profile_dir(self, profile_id: str) -> Path:
        return self.profiles_root / _check_id(profile_id, "profile id")

    def _profile_path(self, profile_id: str) -> Path:
        return self._profile_dir(profile_id) / "profile.json"

    def _doc_dir(self, profile_id: str, document_id: str) -> Path:
        return (
            self._profile_dir(profile_id)
            / "documents"
            / _check_id(document_id, "document id")
        )

    def _doc_path(self, profile_id: str, document_id: str) -> Path:
        return self._doc_dir(profile_id, document_id) / "document.json"

    def _page_path(self, profile_id: str, document_id: str, page_id: str) -> Path:
        return (
            self._doc_dir(profile_id, document_id)
            / "pages"
            / f"{_check_id(page_id, 'page id')}.json"
        )

    def _generated_dir(self, document_id: str) -> Path:
        return self.documents_root / _check_id(document_id, "document id")

    def _generated_path(self, document_id: str) -> Path:
        return self._generated_dir(document_id) / "document.json"

    def _job_path(self, job_id: str) -> Path:
        return self.jobs_root / f"{_check_id(job_id, 'job id')}.json"

    # ------------------------------------------------------------------
    # Profiles
    # ------------------------------------------------------------------
    def create_profile(self, name: str) -> dict[str, Any]:
        name = name.strip()
        if not 1 <= len(name) <= 120:
            raise ConflictError("Profile name must be between 1 and 120 characters.")
        profile_id = _new_id("prf")
        now = utcnow_iso()
        record: dict[str, Any] = {
            "schema_version": PROFILE_SCHEMA_VERSION,
            "id": profile_id,
            "name": name,
            "status": "draft",
            "model_status": "untrained",
            "version": 1,
            "page_count": 0,
            "sample_count": 0,
            "word_sample_count": 0,
            "char_sample_count": 0,
            "coverage_percent": 0.0,
            "style": None,
            "coverage": None,
            "warnings": [],
            "sample_groups": {},
            "ocr_engine": None,
            "error": None,
            "created_at": now,
            "updated_at": now,
        }
        with _LOCK:
            self._profile_dir(profile_id).mkdir(parents=True, exist_ok=True)
            (self._profile_dir(profile_id) / "documents").mkdir(exist_ok=True)
            (self._profile_dir(profile_id) / "sources").mkdir(exist_ok=True)
            self._write_json(self._profile_path(profile_id), record)
        return record

    def get_profile(self, profile_id: str) -> dict[str, Any]:
        record = self._read_json(self._profile_path(profile_id))
        if not record:
            raise NotFoundError("Handwriting profile not found.")
        return record

    def list_profiles(self) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        if not self.profiles_root.exists():
            return records
        for folder in self.profiles_root.iterdir():
            if not folder.is_dir():
                continue
            record = self._read_json(folder / "profile.json")
            if record:
                records.append(record)
        records.sort(key=lambda item: item.get("created_at", ""), reverse=True)
        return records

    def save_profile(self, profile: dict[str, Any]) -> dict[str, Any]:
        profile = dict(profile)
        profile["updated_at"] = utcnow_iso()
        with _LOCK:
            self._write_json(self._profile_path(profile["id"]), profile)
        return profile

    def delete_profile(self, profile_id: str) -> None:
        profile = self.get_profile(profile_id)
        with _LOCK:
            self._delete_profile_jobs(profile["id"])
            shutil.rmtree(self._profile_dir(profile_id), ignore_errors=True)

    def _delete_profile_jobs(self, profile_id: str) -> None:
        for job in self.list_jobs():
            if job.get("profile_id") == profile_id:
                self._job_path(job["id"]).unlink(missing_ok=True)

    def bank_path(self, profile_id: str) -> Path:
        return self._profile_dir(profile_id) / "handwriting_bank.json"

    def read_bank(self, profile_id: str) -> dict[str, Any] | None:
        return self._read_json(self.bank_path(profile_id))

    def write_bank(self, profile_id: str, bank: dict[str, Any]) -> None:
        with _LOCK:
            self._write_json(self.bank_path(profile_id), bank)

    # ------------------------------------------------------------------
    # Alphabet sheet
    # ------------------------------------------------------------------
    def alphabet_path(self, profile_id: str) -> Path:
        return self._profile_dir(profile_id) / "alphabet.json"

    def read_alphabet(self, profile_id: str) -> dict[str, Any] | None:
        return self._read_json(self.alphabet_path(profile_id))

    def write_alphabet(self, profile_id: str, record: dict[str, Any]) -> dict[str, Any]:
        record = dict(record)
        record["updated_at"] = utcnow_iso()
        with _LOCK:
            self._write_json(self.alphabet_path(profile_id), record)
        return record

    def delete_alphabet(self, profile_id: str) -> None:
        with _LOCK:
            self.alphabet_path(profile_id).unlink(missing_ok=True)

    # ------------------------------------------------------------------
    # Reference documents and pages
    # ------------------------------------------------------------------
    def create_reference_document(
        self,
        profile_id: str,
        *,
        original_filename: str,
        stored_relpath: str = "",
        dataset_relpath: str = "",
        page_count: int,
        size_bytes: int,
    ) -> dict[str, Any]:
        profile = self.get_profile(profile_id)
        document_id = _new_id("src")
        record: dict[str, Any] = {
            "schema_version": DOCUMENT_SCHEMA_VERSION,
            "id": document_id,
            "profile_id": profile["id"],
            "original_filename": original_filename[:255],
            "stored_relpath": stored_relpath,
            "dataset_relpath": dataset_relpath,
            "page_count": page_count,
            "size_bytes": size_bytes,
            "status": "uploaded",
            "error": None,
            "created_at": utcnow_iso(),
        }
        with _LOCK:
            self._doc_dir(profile_id, document_id).mkdir(parents=True, exist_ok=True)
            (self._doc_dir(profile_id, document_id) / "pages").mkdir(exist_ok=True)
            self._write_json(self._doc_path(profile_id, document_id), record)
        return record

    def list_reference_documents(self, profile_id: str) -> list[dict[str, Any]]:
        folder = self._profile_dir(profile_id) / "documents"
        records: list[dict[str, Any]] = []
        if not folder.exists():
            return records
        for doc_dir in folder.iterdir():
            record = self._read_json(doc_dir / "document.json")
            if record:
                records.append(record)
        records.sort(key=lambda item: item.get("created_at", ""))
        return records

    def get_reference_document(self, profile_id: str, document_id: str) -> dict[str, Any]:
        record = self._read_json(self._doc_path(profile_id, document_id))
        if not record:
            raise NotFoundError("Reference document not found.")
        return record

    def save_reference_document(self, document: dict[str, Any]) -> dict[str, Any]:
        with _LOCK:
            self._write_json(
                self._doc_path(document["profile_id"], document["id"]), document
            )
        return document

    def delete_reference_document(self, profile_id: str, document_id: str) -> None:
        document = self.get_reference_document(profile_id, document_id)
        with _LOCK:
            shutil.rmtree(self._doc_dir(profile_id, document_id), ignore_errors=True)
        source = self.root / document.get("stored_relpath", "")
        if document.get("stored_relpath"):
            with contextlib.suppress(OSError):
                source.unlink(missing_ok=True)

    def create_page(
        self, profile_id: str, document_id: str, page: dict[str, Any]
    ) -> dict[str, Any]:
        page_id = page.get("id") or _new_id("pg")
        record = {
            "schema_version": DOCUMENT_SCHEMA_VERSION,
            "profile_id": profile_id,
            "document_id": document_id,
            "created_at": utcnow_iso(),
            **page,
            "id": page_id,
        }
        with _LOCK:
            self._write_json(self._page_path(profile_id, document_id, page_id), record)
        return record

    def list_pages(
        self, profile_id: str, document_id: str | None = None
    ) -> list[dict[str, Any]]:
        pages: list[dict[str, Any]] = []
        if document_id:
            doc_ids: Iterable[str] = [document_id]
        else:
            doc_ids = [doc["id"] for doc in self.list_reference_documents(profile_id)]
        for doc_id in doc_ids:
            folder = self._doc_dir(profile_id, doc_id) / "pages"
            if not folder.exists():
                continue
            for file in folder.glob("*.json"):
                record = self._read_json(file)
                if record:
                    pages.append(record)
        pages.sort(key=lambda item: (item.get("document_id", ""), item.get("page_index", 0)))
        return pages

    def get_page(self, profile_id: str, page_id: str) -> dict[str, Any]:
        _check_id(page_id, "page id")
        for document in self.list_reference_documents(profile_id):
            path = self._page_path(profile_id, document["id"], page_id)
            record = self._read_json(path)
            if record:
                return record
        raise NotFoundError("Reference page not found.")

    def save_page(self, page: dict[str, Any]) -> dict[str, Any]:
        with _LOCK:
            # A long job may finish a page after the user removed its PDF;
            # never resurrect a deleted document folder.
            if not self._doc_path(page["profile_id"], page["document_id"]).exists():
                raise NotFoundError("This page's document was removed.")
            self._write_json(
                self._page_path(page["profile_id"], page["document_id"], page["id"]), page
            )
        return page

    def delete_pages(self, profile_id: str, document_id: str) -> None:
        folder = self._doc_dir(profile_id, document_id) / "pages"
        if folder.exists():
            for item in folder.iterdir():
                try:
                    if item.is_dir():
                        shutil.rmtree(item, ignore_errors=True)
                    else:
                        item.unlink(missing_ok=True)
                except OSError:
                    pass

    def purge_all(self) -> None:
        """Delete profiles, generated documents, jobs and settings (models kept)."""
        with _LOCK:
            for folder in (self.profiles_root, self.documents_root, self.jobs_root):
                if folder.exists():
                    shutil.rmtree(folder, ignore_errors=True)
                folder.mkdir(parents=True, exist_ok=True)
            (self.root / "settings.json").unlink(missing_ok=True)

    # ------------------------------------------------------------------
    # Jobs
    # ------------------------------------------------------------------
    def create_job(
        self,
        *,
        kind: str,
        profile_id: str | None = None,
        document_id: str | None = None,
    ) -> dict[str, Any]:
        job_id = _new_id("job")
        record = {
            "id": job_id,
            "kind": kind,
            "status": "queued",
            "progress": 0.0,
            "stage": "Queued",
            "profile_id": profile_id,
            "document_id": document_id,
            "error": None,
            "result": None,
            "created_at": utcnow_iso(),
            "started_at": None,
            "finished_at": None,
        }
        with _LOCK:
            self._write_json(self._job_path(job_id), record)
        self.prune_jobs()
        return record

    def get_job(self, job_id: str) -> dict[str, Any]:
        record = self._read_json(self._job_path(job_id))
        if not record:
            raise NotFoundError("Processing job not found.")
        return record

    def save_job(self, job: dict[str, Any]) -> dict[str, Any]:
        with _LOCK:
            self._write_json(self._job_path(job["id"]), job)
        return job

    def list_jobs(self) -> list[dict[str, Any]]:
        jobs: list[dict[str, Any]] = []
        if not self.jobs_root.exists():
            return jobs
        for file in self.jobs_root.glob("*.json"):
            record = self._read_json(file)
            if record:
                jobs.append(record)
        jobs.sort(key=lambda item: item.get("created_at", ""), reverse=True)
        return jobs

    def active_jobs(self) -> list[dict[str, Any]]:
        return [
            job
            for job in self.list_jobs()
            if job.get("status") in {"queued", "running"}
        ]

    def prune_jobs(self, keep: int = 120) -> None:
        jobs = self.list_jobs()
        finished = [job for job in jobs if job.get("status") not in {"queued", "running"}]
        for job in finished[keep:]:
            self._job_path(job["id"]).unlink(missing_ok=True)

    def recover_interrupted_jobs(self) -> int:
        """Mark jobs left running by a crash/restart as failed."""
        count = 0
        for job in self.list_jobs():
            if job.get("status") in {"queued", "running"}:
                job["status"] = "failed"
                job["stage"] = "Interrupted"
                job["error"] = (
                    "The app stopped before this job finished. Retry processing; "
                    "no partial profile was saved."
                )
                job["finished_at"] = utcnow_iso()
                self.save_job(job)
                count += 1
                if job.get("profile_id"):
                    try:
                        profile = self.get_profile(job["profile_id"])
                        if profile.get("status") in {"processing", "uploading"}:
                            profile["status"] = "failed"
                            profile["error"] = job["error"]
                            self.save_profile(profile)
                    except NotFoundError:
                        pass
                if job.get("document_id"):
                    try:
                        doc = self.get_generated(job["document_id"])
                        if doc.get("status") in {"queued", "generating"}:
                            doc["status"] = "failed"
                            doc["error"] = job["error"]
                            self.save_generated(doc)
                    except NotFoundError:
                        pass
        return count

    # ------------------------------------------------------------------
    # Generated documents
    # ------------------------------------------------------------------
    def create_generated(self, record: dict[str, Any]) -> dict[str, Any]:
        now = utcnow_iso()
        payload = {
            "schema_version": DOCUMENT_SCHEMA_VERSION,
            **record,
            "created_at": now,
            "updated_at": now,
        }
        with _LOCK:
            self._generated_dir(payload["id"]).mkdir(parents=True, exist_ok=True)
            self._write_json(self._generated_path(payload["id"]), payload)
        return payload

    def get_generated(self, document_id: str) -> dict[str, Any]:
        record = self._read_json(self._generated_path(document_id))
        if not record:
            raise NotFoundError("Generated document not found.")
        return record

    def save_generated(self, document: dict[str, Any]) -> dict[str, Any]:
        document = dict(document)
        document["updated_at"] = utcnow_iso()
        with _LOCK:
            self._write_json(self._generated_path(document["id"]), document)
        return document

    def list_generated(self) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        if not self.documents_root.exists():
            return records
        for folder in self.documents_root.iterdir():
            if not folder.is_dir():
                continue
            record = self._read_json(folder / "document.json")
            if record:
                records.append(record)
        records.sort(key=lambda item: item.get("created_at", ""), reverse=True)
        return records

    def delete_generated(self, document_id: str) -> None:
        self.get_generated(document_id)
        with _LOCK:
            shutil.rmtree(self._generated_dir(document_id), ignore_errors=True)
        for job in self.list_jobs():
            if job.get("document_id") == document_id:
                self._job_path(job["id"]).unlink(missing_ok=True)

    # ------------------------------------------------------------------
    # Settings
    # ------------------------------------------------------------------
    def get_settings_doc(self) -> dict[str, Any]:
        path = self.root / "settings.json"
        record = self._read_json(path)
        if not record:
            record = {
                "schema_version": SETTINGS_SCHEMA_VERSION,
                "default_page_size": get_settings().default_page_size,
                "default_margin_mm": get_settings().default_margin_mm,
                "default_line_spacing": get_settings().default_line_spacing,
                "default_handwriting_scale": get_settings().default_handwriting_scale,
                "default_ink_color": get_settings().default_ink_color,
                "default_paper_style": get_settings().default_paper_style,
                "default_seed": get_settings().default_seed,
                "disclosure_acknowledged": False,
                "updated_at": utcnow_iso(),
            }
            self._write_json(path, record)
        return record

    def save_settings_doc(self, values: dict[str, Any]) -> dict[str, Any]:
        record = self.get_settings_doc()
        record.update(values)
        record["schema_version"] = SETTINGS_SCHEMA_VERSION
        record["updated_at"] = utcnow_iso()
        with _LOCK:
            self._write_json(self.root / "settings.json", record)
        return record

    # ------------------------------------------------------------------
    # Health
    # ------------------------------------------------------------------
    def healthcheck(self) -> dict[str, Any]:
        probe = self.root / ".health-probe"
        try:
            probe.write_text("ok", encoding="utf-8")
            probe.unlink(missing_ok=True)
            return {"ok": True, "writable": True}
        except OSError:
            return {"ok": False, "writable": False}
