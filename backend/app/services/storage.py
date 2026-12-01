"""Filesystem storage with strict path containment.

Uploaded notes are personal data. Files live outside any public/static
directory, are named with generated IDs, and are only reachable through
authenticated-by-design service methods (single-user local mode today).
"""

from __future__ import annotations

import re
import shutil
import unicodedata
import uuid
from pathlib import Path
from typing import Any

from app.core.config import get_settings
from app.core.errors import StorageError


def slugify(value: str, fallback: str = "handwriting") -> str:
    text = unicodedata.normalize("NFKD", value).encode("ascii", "ignore").decode("ascii")
    text = re.sub(r"[^A-Za-z0-9]+", "-", text).strip("-").lower()
    return text[:60] or fallback


def safe_pdf_name(original: str) -> str:
    stem = Path(original).stem or "notes"
    text = unicodedata.normalize("NFKD", stem).encode("ascii", "ignore").decode("ascii")
    text = re.sub(r"[^A-Za-z0-9 ._()-]+", "_", text).strip(" ._") or "notes"
    return f"{text[:120]}.pdf"


class Storage:
    def __init__(self, root: Path | None = None, dataset_root: Path | None = None) -> None:
        settings = get_settings()
        self.root = (root or settings.storage_dir).resolve()
        if dataset_root is None:
            # Tests point storage at a temp dir; keep their dataset beside it.
            dataset_root = (
                settings.dataset_dir if root is None or root == settings.storage_dir
                else self.root.parent / f"{self.root.name}-dataset"
            )
        self.dataset_root = Path(dataset_root).resolve()
        self.ensure_layout()

    # --- dataset (uploaded PDFs) -----------------------------------------
    def dataset_folder(self, folder_name: str) -> Path:
        """``dataset/<folder>`` for one profile; created on demand."""
        if not folder_name or "/" in folder_name or "\\" in folder_name or ".." in folder_name:
            raise StorageError("Invalid dataset folder name.")
        path = self.dataset_root / folder_name
        path.mkdir(parents=True, exist_ok=True)
        return path

    def alphabet_dataset_folder(self, folder_name: str) -> Path:
        """``dataset/<folder>/alphabet`` – the profile's alphabet-sheet PDF.

        Kept apart from the writing PDFs: "Sync folder" only reads PDFs directly
        inside ``dataset/<folder>``, so the sheet is never mistaken for notes.
        """
        path = self.dataset_folder(folder_name) / "alphabet"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def unique_dataset_path(self, folder_name: str, original: str) -> Path:
        folder = self.dataset_folder(folder_name)
        name = safe_pdf_name(original)
        candidate = folder / name
        counter = 2
        while candidate.exists():
            candidate = folder / f"{Path(name).stem} ({counter}).pdf"
            counter += 1
        return candidate

    def dataset_relative(self, path: Path) -> str:
        try:
            return path.resolve().relative_to(self.dataset_root).as_posix()
        except ValueError as exc:
            raise StorageError("Refusing to store a PDF outside the dataset folder.") from exc

    def dataset_absolute(self, relpath: str) -> Path:
        candidate = (self.dataset_root / relpath).resolve()
        if self.dataset_root not in candidate.parents:
            raise StorageError("Refusing to access a file outside the dataset folder.")
        return candidate

    def document_source_path(self, document: dict[str, Any]) -> Path:
        """Location of a reference PDF (dataset folder, or legacy storage)."""
        if document.get("dataset_relpath"):
            return self.dataset_absolute(document["dataset_relpath"])
        return self.absolute(document["stored_relpath"])

    # --- personal models --------------------------------------------------
    def models_dir(self, profile_id: str) -> Path:
        path = self.root / "models" / "personal" / self._safe_id(profile_id)
        path.mkdir(parents=True, exist_ok=True)
        return path

    # --- layout -----------------------------------------------------------
    def ensure_layout(self) -> None:
        for sub in ("profiles", "documents", "tmp"):
            (self.root / sub).mkdir(parents=True, exist_ok=True)

    def profile_dir(self, profile_id: str) -> Path:
        path = self.root / "profiles" / self._safe_id(profile_id)
        path.mkdir(parents=True, exist_ok=True)
        return path

    def document_dir(self, document_id: str) -> Path:
        path = self.root / "documents" / self._safe_id(document_id)
        path.mkdir(parents=True, exist_ok=True)
        return path

    def sources_dir(self, profile_id: str) -> Path:
        path = self.profile_dir(profile_id) / "sources"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def pages_dir(self, profile_id: str) -> Path:
        path = self.profile_dir(profile_id) / "pages"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def tmp_dir(self) -> Path:
        path = self.root / "tmp"
        path.mkdir(parents=True, exist_ok=True)
        return path

    # --- ids / paths ------------------------------------------------------
    @staticmethod
    def _safe_id(value: str) -> str:
        allowed = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-")
        if not value or any(ch not in allowed for ch in value):
            raise StorageError("Invalid storage identifier.")
        return value

    @staticmethod
    def new_token() -> str:
        return uuid.uuid4().hex

    def relative(self, path: Path) -> str:
        try:
            return path.resolve().relative_to(self.root).as_posix()
        except ValueError as exc:  # pragma: no cover - defensive
            raise StorageError("Refusing to store a file outside the storage root.") from exc

    def absolute(self, relpath: str) -> Path:
        """Resolve a stored relative path, rejecting traversal attempts."""
        candidate = (self.root / relpath).resolve()
        if candidate != self.root and self.root not in candidate.parents:
            raise StorageError("Refusing to access a file outside the storage root.")
        return candidate

    def source_path(self, profile_id: str, document_id: str) -> Path:
        return self.sources_dir(profile_id) / f"{self._safe_id(document_id)}.pdf"

    def bank_path(self, profile_id: str) -> Path:
        return self.profile_dir(profile_id) / "handwriting_bank.json"

    # --- alphabet sheet ---------------------------------------------------
    def alphabet_dir(self, profile_id: str) -> Path:
        path = self.profile_dir(profile_id) / "alphabet"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def alphabet_source_path(self, profile_id: str) -> Path:
        return self.alphabet_dir(profile_id) / "source.pdf"

    def alphabet_crops_dir(self, profile_id: str) -> Path:
        path = self.alphabet_dir(profile_id) / "crops"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def alphabet_crop_path(self, profile_id: str, sample_id: str) -> Path:
        return self.alphabet_crops_dir(profile_id) / f"{self._safe_id(sample_id)}.png"

    def page_preview_path(self, profile_id: str, page_id: str) -> Path:
        return self.pages_dir(profile_id) / f"{self._safe_id(page_id)}_preview.jpg"

    def page_mask_path(self, profile_id: str, page_id: str) -> Path:
        return self.pages_dir(profile_id) / f"{self._safe_id(page_id)}_mask.png"

    def page_image_path(self, profile_id: str, page_id: str) -> Path:
        return self.pages_dir(profile_id) / f"{self._safe_id(page_id)}_page.jpg"

    def reference_page_dir(self, profile_id: str, document_id: str) -> Path:
        path = self.profile_dir(profile_id) / "documents" / self._safe_id(document_id) / "pages"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def reference_page_path(
        self, profile_id: str, document_id: str, page_id: str, suffix: str
    ) -> Path:
        return (
            self.reference_page_dir(profile_id, document_id)
            / f"{self._safe_id(page_id)}{suffix}"
        )

    # --- lifecycle --------------------------------------------------------
    def delete_profile(self, profile_id: str) -> None:
        path = self.root / "profiles" / self._safe_id(profile_id)
        if path.exists():
            shutil.rmtree(path, ignore_errors=True)
        models = self.root / "models" / "personal" / self._safe_id(profile_id)
        if models.exists():
            shutil.rmtree(models, ignore_errors=True)

    def delete_document(self, document_id: str) -> None:
        path = self.root / "documents" / self._safe_id(document_id)
        if path.exists():
            shutil.rmtree(path, ignore_errors=True)

    def usage_bytes(self) -> dict[str, int]:
        def size_of(folder: Path) -> int:
            total = 0
            if folder.exists():
                for file in folder.rglob("*"):
                    if file.is_file():
                        total += file.stat().st_size
            return total

        profiles = size_of(self.root / "profiles")
        documents = size_of(self.root / "documents")
        models = size_of(self.root / "models")
        return {
            "profiles_bytes": profiles,
            "documents_bytes": documents,
            "models_bytes": models,
            "total_bytes": profiles + documents,
            "free_bytes": shutil.disk_usage(self.root).free,
        }
