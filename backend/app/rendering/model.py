"""Vector page model shared by SVG and PDF exporters."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

Point = tuple[float, float]


@dataclass
class GlyphPlacement:
    key: str
    subpaths: list[list[Point]]
    x: float
    y: float
    scale: float
    label: str
    source: str  # observed-word | observed-char | fallback | placeholder
    placeholder: bool = False
    placeholder_width: float = 0.0
    placeholder_height: float = 1.0


@dataclass
class PaperRule:
    kind: str  # line | dot | rect
    points: list[Point]
    color: str
    width: float = 0.6
    radius: float = 1.0


@dataclass
class PageModel:
    index: int
    width: float
    height: float
    background: str
    ink_color: str
    glyphs: list[GlyphPlacement] = field(default_factory=list)
    rules: list[PaperRule] = field(default_factory=list)


@dataclass
class DocumentModel:
    pages: list[PageModel]
    settings: dict[str, Any]
    warnings: list[dict[str, Any]]
    stats: dict[str, Any]
    style: dict[str, Any]
    title: str = "InkClone document"
