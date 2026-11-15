"""Factories for synthetic handwriting banks and page models."""

from __future__ import annotations

from typing import Any


def shape(
    subpaths: list[list[tuple[float, float]]],
    *,
    width: float | None = None,
    height: float | None = None,
) -> dict[str, Any]:
    xs = [x for path in subpaths for x, _ in path]
    ys = [y for path in subpaths for _, y in path]
    return {
        "subpaths": subpaths,
        "width": round(width if width is not None else max(xs) - min(xs), 3),
        "height": round(height if height is not None else max(ys) - min(ys), 3),
        "points": sum(len(path) for path in subpaths),
    }


def char_sample(char: str, variant: str, width: float = 0.6) -> dict[str, Any]:
    return {
        "id": f"sm_char_{char}_{variant}",
        "kind": "char",
        "label": char,
        "advance": round(width + 0.1, 3),
        "width": width,
        "height": 1.0,
        "vector": shape([[(0, 0), (width, 0), (width, -1), (0, -1)]]),
        "context": {"prev": "", "next": "", "position": "middle"},
        "quality": 0.9,
        "confidence": 0.95,
    }


def word_sample(word: str, width: float = 2.4) -> dict[str, Any]:
    return {
        "id": f"sm_word_{word}",
        "kind": "word",
        "label": word,
        "advance": round(width + 0.4, 3),
        "width": width,
        "height": 1.2,
        "vector": shape([[(0, 0), (width, 0), (width, -1.2), (0, -1.2)]]),
        "context": {"prev": "", "next": "", "position": "only"},
        "quality": 0.9,
        "confidence": 0.95,
    }


def make_bank() -> dict[str, Any]:
    chars: dict[str, list[dict[str, Any]]] = {
        "a": [char_sample("a", "1", 0.6), char_sample("a", "2", 0.52)],
        "b": [char_sample("b", "1", 0.58)],
        "c": [char_sample("c", "1", 0.5)],
        "e": [char_sample("e", "1", 0.55)],
        "h": [char_sample("h", "1", 0.6)],
        "l": [char_sample("l", "1", 0.3)],
        "o": [char_sample("o", "1", 0.6)],
    }
    words = {"hello": [word_sample("hello", 2.6)]}
    return {
        "schema_version": 1,
        "profile_id": "prf_test",
        "style": {
            "slant_deg": 8.0,
            "stroke_width_xh": 0.12,
            "x_height_px": 30.0,
            "line_spacing_xh": 3.2,
            "char_spacing_xh": 0.08,
            "word_spacing_xh": 0.7,
            "baseline_jitter_xh": 0.05,
            "size_variation": 0.1,
            "aspect_ratio": 0.75,
            "ascender_xh": 1.3,
            "descender_xh": 0.5,
            "ink_color": "#1f3a6e",
        },
        "chars": chars,
        "words": words,
        "coverage": {"percent": 20.0, "missing": ["z"], "present": list(chars)},
        "warnings": [],
    }
