"""Shared domain constants.

Status values are plain strings in the on-disk JSON records so a future
migration to another persistence layer does not require code changes.
"""

from __future__ import annotations

PROFILE_SCHEMA_VERSION = 1
DOCUMENT_SCHEMA_VERSION = 1
BANK_SCHEMA_VERSION = 1
SETTINGS_SCHEMA_VERSION = 1

PROFILE_STATUSES = {"draft", "uploading", "processing", "review", "ready", "failed"}
PROFILE_MODEL_STATUSES = {"untrained", "baseline", "trained", "insufficient", "unavailable"}

JOB_STATUSES = {"queued", "running", "succeeded", "failed", "cancelled"}
JOB_KINDS = {"preprocess", "build", "train", "generate"}

GENERATED_STATUSES = {"queued", "generating", "ready", "failed"}

PAGE_SIZES_MM: dict[str, tuple[float, float]] = {
    "A4": (210.0, 297.0),
    "LETTER": (215.9, 279.4),
}

PAGE_SIZES_PT: dict[str, tuple[float, float]] = {
    "A4": (595.276, 841.890),
    "LETTER": (612.0, 792.0),
}

PAPER_STYLES = {"plain", "ruled", "grid", "dotted"}

INK_COLOR_DEFAULT = "#1f3a6e"
PAPER_COLOR_DEFAULT = "#fbf8f1"

# Characters considered when reporting profile coverage. Missing punctuation
# is normal; missing letters materially reduce generation quality.
COVERAGE_CHARS = (
    "abcdefghijklmnopqrstuvwxyz"
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    "0123456789"
    ".,;:!?'\"-()&/@"
)

DISCLOSURE_TEXT = (
    "InkClone recreates a writing style from samples you provide. Use generated "
    "documents only where you have the right to do so, and follow your school, "
    "workplace, and academic-integrity rules. Generated pages can be mistaken for "
    "original handwriting; disclose synthetic documents when required."
)
