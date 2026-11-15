"""Filesystem storage with strict path containment.

Uploaded notes are personal data. Files live outside any public/static
directory, are named with generated IDs, and are only reachable through
authenticated-by-design service methods (single-user local mode today).
"""

from __future__ import annotations

import shutil
import uuid
from pathlib import Path

from app.core.config import get_settings
from app.core.errors import StorageError


class Storage:
    def __init__(self, root: Path | None = None) -> None:
        self.root = (root or get_settings().storage_dir).resolve()
        self.ensure_layout()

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
