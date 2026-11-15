"""Application configuration.

All runtime configuration is environment-driven so the application can run
locally with sensible defaults and be deployed without code changes.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_STORAGE_DIR = PROJECT_ROOT / "storage"
DEFAULT_DATASET_DIR = PROJECT_ROOT / "dataset"


class Settings(BaseSettings):
    """InkClone runtime settings (prefix: ``INKCLONE_``)."""

    model_config = SettingsConfigDict(
        env_prefix="INKCLONE_",
        env_file=(PROJECT_ROOT / ".env", PROJECT_ROOT / "backend" / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "InkClone"
    app_version: str = "1.0.0"
    environment: Literal["development", "test", "production"] = "development"
    api_prefix: str = "/api"
    log_level: str = "INFO"
    log_json: bool = False

    # --- Storage ------------------------------------------------------------
    storage_dir: Path = DEFAULT_STORAGE_DIR
    # Uploaded handwriting PDFs are kept here, one sub-folder per profile.
    # Local-only: the folder is git-ignored.
    dataset_dir: Path = DEFAULT_DATASET_DIR

    # --- Upload limits ------------------------------------------------------
    max_upload_mb: int = Field(default=40, ge=1, le=500)
    max_pages_per_document: int = Field(default=40, ge=1, le=500)
    max_profile_pages: int = Field(default=120, ge=1, le=1000)
    max_documents_per_profile: int = Field(default=25, ge=1, le=100)

    # --- PDF rendering / analysis ------------------------------------------
    render_dpi: int = Field(default=220, ge=100, le=600)
    preview_width_px: int = Field(default=1100, ge=400, le=2400)
    max_page_pixels: int = Field(default=40_000_000, ge=1_000_000)
    min_ink_ratio: float = Field(default=0.0004, ge=0.0, le=1.0)
    deskew_max_degrees: float = Field(default=7.0, ge=0.0, le=20.0)
    line_detection_sensitivity: float = Field(default=0.5, ge=0.0, le=1.0)

    # --- OCR ----------------------------------------------------------------
    # Optional TrOCR teacher. It is ~4 s/line on a laptop CPU and invents
    # fluent but wrong English on personal handwriting, so the personal
    # recognizer (see "Personal model") is used instead by default.
    ocr_engine: Literal["auto", "trocr", "none"] = "none"
    ocr_model: str = "microsoft/trocr-base-handwritten"
    ocr_max_lines_per_page: int = Field(default=40, ge=0, le=500)
    ocr_max_lines_per_job: int = Field(default=260, ge=0, le=5000)
    ocr_batch_size: int = Field(default=8, ge=1, le=64)
    ocr_min_confidence: float = Field(default=0.35, ge=0.0, le=1.0)
    ocr_local_files_only: bool = False

    # --- Profile learning ---------------------------------------------------
    profile_schema_version: int = 1
    max_samples_per_char: int = Field(default=80, ge=1, le=500)
    max_word_samples: int = Field(default=2500, ge=0, le=20000)
    max_samples_per_word: int = Field(default=12, ge=1, le=100)
    min_word_confidence: float = Field(default=0.45, ge=0.0, le=1.0)

    # --- Personal model -----------------------------------------------------
    # Retrain automatically (from scratch) whenever documents are added.
    auto_train_on_upload: bool = True
    # fast ≈ 10 min, balanced ≈ 25 min, best ≈ 45 min on a 4-core laptop CPU.
    training_preset: Literal["fast", "balanced", "best"] = "balanced"
    training_threads: int = Field(default=0, ge=0, le=64)  # 0 = all logical cores
    # auto: NVIDIA (CUDA) / AMD (ROCm) GPU, then DirectML GPU on Windows,
    # then Apple MPS, else CPU.
    training_device: Literal["auto", "cpu", "cuda", "directml", "mps"] = "auto"
    min_pseudo_label_confidence: float = Field(default=0.80, ge=0.0, le=1.0)
    # Lines read once by the TrOCR teacher (≈4 s each on CPU, cached in the
    # page records). Its word labels are cross-checked before training.
    # ~3 s/line on a laptop CPU (240 lines ≈ 12 min, once); x4 on a GPU.
    teacher_lines_budget: int = Field(default=240, ge=0, le=20000)

    # --- Document generation ------------------------------------------------
    max_document_chars: int = Field(default=12_000, ge=100, le=100_000)
    max_document_pages: int = Field(default=30, ge=1, le=200)
    generation_timeout_seconds: int = Field(default=180, ge=10, le=900)
    default_page_size: Literal["A4", "LETTER"] = "A4"
    default_margin_mm: float = Field(default=20.0, ge=5.0, le=60.0)
    default_line_spacing: float = Field(default=1.0, ge=0.7, le=2.5)
    default_handwriting_scale: float = Field(default=8.5, ge=4.0, le=24.0)
    default_ink_color: str = "#1f3a6e"
    default_paper_style: Literal["plain", "ruled", "grid", "dotted"] = "plain"
    default_seed: int = 1337

    # --- Background jobs ----------------------------------------------------
    job_workers: int = Field(default=2, ge=1, le=8)

    # --- Web ----------------------------------------------------------------
    cors_origins: list[str] = Field(
        default_factory=lambda: [
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:8000",
            "http://127.0.0.1:8000",
        ]
    )
    serve_frontend: bool = True

    @field_validator("storage_dir", "dataset_dir", mode="before")
    @classmethod
    def _expand_storage_dir(cls, value: str | Path) -> Path:
        path = Path(value).expanduser()
        if not path.is_absolute():
            path = (PROJECT_ROOT / path).resolve()
        return path

    @field_validator("cors_origins", mode="before")
    @classmethod
    def _split_origins(cls, value: str | list[str]) -> list[str]:
        if isinstance(value, str):
            return [item.strip() for item in value.split(",") if item.strip()]
        return value

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    @property
    def frontend_dist(self) -> Path:
        return PROJECT_ROOT / "frontend" / "dist"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide settings singleton."""
    return Settings()
