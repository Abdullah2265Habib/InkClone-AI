"""Small security helpers (filenames, headers)."""

from __future__ import annotations

import re

_UNSAFE = re.compile(r"[^A-Za-z0-9 ._-]+")


def safe_download_name(name: str, suffix: str) -> str:
    cleaned = _UNSAFE.sub("_", (name or "inkclone").strip()).strip(" ._")[:80]
    if not cleaned:
        cleaned = "inkclone"
    if not suffix.startswith("."):
        suffix = f".{suffix}"
    return f"{cleaned}{suffix}"
