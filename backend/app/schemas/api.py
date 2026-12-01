"""Pydantic request/response schemas for the HTTP API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ApiModel(BaseModel):
    model_config = ConfigDict(extra="allow")


# --- Requests -------------------------------------------------------------
class ProfileCreate(BaseModel):
    name: str = Field(min_length=1, max_length=120)


class ProfileUpdate(BaseModel):
    name: str = Field(min_length=1, max_length=120)


class ProcessRequest(BaseModel):
    document_ids: list[str] | None = None


class PageUpdate(BaseModel):
    include: bool | None = None
    line_texts: dict[str, str] | None = None


class AlphabetSampleUpdate(BaseModel):
    """Correct or confirm one extracted alphabet glyph."""

    char: str | None = Field(default=None, max_length=8)
    confirmed: bool | None = None


class AlphabetRowUpdate(BaseModel):
    """Relabel and/or confirm every glyph of one alphabet-sheet row.

    ``char`` may be an empty string to unassign the row. ``shift_following``
    continues the character sequence from this row on.
    """

    char: str | None = Field(default=None, max_length=8)
    shift_following: bool = False
    confirmed: bool | None = None


class DocumentSettings(BaseModel):
    page_size: str | None = Field(default=None, max_length=12)
    margin_mm: float | None = Field(default=None, ge=5, le=60)
    line_spacing: float | None = Field(default=None, ge=0.7, le=2.5)
    handwriting_scale: float | None = Field(default=None, ge=4, le=24)
    ink_color: str | None = Field(default=None, pattern=r"^#[0-9a-fA-F]{6}$")
    paper_style: Literal["plain", "ruled", "grid", "dotted"] | None = None
    seed: int | None = Field(default=None, ge=0, le=2_147_483_647)

    @field_validator("page_size")
    @classmethod
    def _normalize_page_size(cls, value: str | None) -> str | None:
        if value is None:
            return None
        normalized = value.upper()
        if normalized not in {"A4", "LETTER"}:
            raise ValueError("page_size must be A4 or LETTER")
        return normalized


class DocumentCreate(BaseModel):
    profile_id: str = Field(min_length=4, max_length=40)
    name: str = Field(default="Untitled handwriting", max_length=160)
    text: str = Field(min_length=1, max_length=100_000)
    settings: DocumentSettings | None = None


class SettingsUpdate(BaseModel):
    default_page_size: Literal["A4", "LETTER"] | None = None
    default_margin_mm: float | None = Field(default=None, ge=5, le=60)
    default_line_spacing: float | None = Field(default=None, ge=0.7, le=2.5)
    default_handwriting_scale: float | None = Field(default=None, ge=4, le=24)
    default_ink_color: str | None = Field(default=None, pattern=r"^#[0-9a-fA-F]{6}$")
    default_paper_style: Literal["plain", "ruled", "grid", "dotted"] | None = None
    default_seed: int | None = Field(default=None, ge=0, le=2_147_483_647)
    disclosure_acknowledged: bool | None = None


# --- Responses ------------------------------------------------------------
class HealthResponse(ApiModel):
    status: str
    version: str
    storage: dict[str, Any]
    ocr: dict[str, Any]
    limits: dict[str, Any]
    disclosure: str


class JobOut(ApiModel):
    id: str
    kind: str
    status: str
    progress: float
    stage: str
    error: str | None = None
    result: dict[str, Any] | None = None
    profile_id: str | None = None
    document_id: str | None = None
    created_at: str | None = None
    started_at: str | None = None
    finished_at: str | None = None


class ProfileSummary(ApiModel):
    id: str
    name: str
    status: str
    model_status: str
    page_count: int
    sample_count: int
    char_sample_count: int
    word_sample_count: int
    coverage_percent: float
    style: dict[str, Any] | None = None
    warnings: list[dict[str, Any]] = Field(default_factory=list)
    error: str | None = None
    ocr_engine: str | None = None
    created_at: str | None = None
    updated_at: str | None = None


class PageOut(ApiModel):
    id: str
    document_id: str | None = None
    page_index: int
    status: str | None = None
    include: bool = False
    line_count: int = 0
    labelled_line_count: int = 0
    quality: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None
    preview_url: str | None = None
    lines: list[dict[str, Any]] | None = None


class ReferenceDocumentOut(ApiModel):
    id: str
    original_filename: str
    page_count: int
    size_bytes: int
    status: str
    error: str | None = None
    created_at: str | None = None
    pages: list[PageOut] = Field(default_factory=list)


class ProfileDetail(ProfileSummary):
    coverage: dict[str, Any] | None = None
    sample_groups: dict[str, Any] = Field(default_factory=dict)
    documents: list[ReferenceDocumentOut] = Field(default_factory=list)
    active_job: JobOut | None = None
    disclosure: str | None = None
    limits: dict[str, Any] = Field(default_factory=dict)


class DocumentOut(ApiModel):
    id: str
    profile_id: str
    profile_name: str | None = None
    name: str
    status: str
    page_count: int
    settings: dict[str, Any]
    seed: int
    warnings: list[dict[str, Any]] = Field(default_factory=list)
    stats: dict[str, Any] | None = None
    validation: dict[str, Any] | None = None
    error: str | None = None
    created_at: str | None = None
    updated_at: str | None = None
    text: str | None = None
    text_preview: str | None = None
    preview_urls: list[str] = Field(default_factory=list)
    svg_url: str | None = None
    pdf_url: str | None = None
    zip_url: str | None = None


class DocumentList(ApiModel):
    documents: list[DocumentOut]


class ProfileList(ApiModel):
    profiles: list[ProfileSummary]


class JobList(ApiModel):
    jobs: list[JobOut]


class SettingsOut(ApiModel):
    settings: dict[str, Any]
    limits: dict[str, Any]
    storage: dict[str, Any]
    ocr: dict[str, Any]
    page_sizes: dict[str, Any]
    disclosure: str
    version: str
