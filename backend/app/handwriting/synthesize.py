"""Baseline handwriting synthesis and page layout.

Strategy (documented in README):
  1. Whole-word samples observed in the profile are reused when available.
  2. Otherwise words are composed from observed character samples, choosing
     variants using neighbouring characters and word position.
  3. Missing characters use a generic Hershey-based fallback shaped by the
     learned slant and stroke width, and every use is reported.
  4. Non-renderable characters become visible placeholders, never silently
     dropped or replaced with unrelated letters.

Variation is seeded, bounded by measured style variance, and never random
rotation/distortion per glyph.
"""

from __future__ import annotations

import hashlib
import random
import re
import time
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from app.core.constants import PAGE_SIZES_PT
from app.core.errors import ProcessingError, ValidationError
from app.handwriting.fallback import fallback_advance, fallback_glyph
from app.handwriting.style import StyleMetrics
from app.handwriting.widths import char_width_prior
from app.pdf_processing.vectorize import VectorShape
from app.rendering.model import (
    DocumentModel,
    GlyphPlacement,
    PageModel,
    PaperRule,
)

LEADING_PUNCT = "([{\"'“‘"
TRAILING_PUNCT = ".,;:!?)]}\"'”’"
SPACE_RE = re.compile(r"\s+")
HEX_RE = re.compile(r"^#[0-9a-fA-F]{6}$")
SUPPORTED_FALLBACK = set(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
    ".,;:!?'\"-()&/@+%$#*=<>[]{}|~_"
)


@dataclass
class Atom:
    key: str
    subpaths: list[list[tuple[float, float]]]
    offset: float
    width: float
    source: str
    label: str
    placeholder: bool = False
    placeholder_height: float = 1.0


@dataclass
class WordLayout:
    atoms: list[Atom]
    width: float
    source: str  # observed-word | composed | placeholder
    label: str


@dataclass
class SynthesisState:
    rng: random.Random
    warnings: list[dict[str, Any]] = field(default_factory=list)
    fallback_chars: Counter = field(default_factory=Counter)
    unsupported_chars: set[str] = field(default_factory=set)
    recent_variants: dict[str, str] = field(default_factory=dict)
    stats: dict[str, Any] = field(default_factory=dict)
    glyphs: int = 0
    observed_glyphs: int = 0
    fallback_glyphs: int = 0
    placeholders: int = 0
    observed_words: int = 0
    composed_words: int = 0
    split_words: int = 0
    max_generation_seconds: float = 180.0
    started: float = field(default_factory=time.perf_counter)


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFC", text.replace("\r\n", "\n").replace("\r", "\n"))
    text = text.replace("\t", " ")
    lines = [SPACE_RE.sub(" ", line).strip() for line in text.split("\n")]
    # Preserve paragraph breaks but trim leading/trailing empty lines.
    while lines and not lines[0]:
        lines.pop(0)
    while lines and not lines[-1]:
        lines.pop()
    return "\n".join(lines)


def _sample_score(
    sample: dict[str, Any],
    prev: str,
    nxt: str,
    position: str,
) -> float:
    score = float(sample.get("quality") or 0.5)
    context = sample.get("context") or {}
    if prev and context.get("prev") == prev:
        score += 0.22
    if nxt and context.get("next") == nxt:
        score += 0.22
    if context.get("position") == position:
        score += 0.08
    return score


def _choose_sample(
    candidates: list[dict[str, Any]],
    state: SynthesisState,
    prev: str,
    nxt: str,
    position: str,
    variant_key: str,
) -> dict[str, Any]:
    if len(candidates) == 1:
        return candidates[0]
    scored = sorted(
        candidates,
        key=lambda sample: _sample_score(sample, prev, nxt, position),
        reverse=True,
    )[:6]
    recent = state.recent_variants.get(variant_key)
    pool = [sample for sample in scored if sample.get("id") != recent] or scored
    scores = [_sample_score(sample, prev, nxt, position) for sample in pool]
    min_score = min(scores)
    weights = [max(0.04, (score - min_score) + 0.15) ** 1.6 for score in scores]
    chosen = state.rng.choices(pool, weights=weights, k=1)[0]
    state.recent_variants[variant_key] = chosen.get("id", "")
    return chosen


def _split_punctuation(token: str) -> tuple[str, str, str]:
    leading = ""
    trailing = ""
    core = token
    while core and core[0] in LEADING_PUNCT:
        leading += core[0]
        core = core[1:]
    while core and core[-1] in TRAILING_PUNCT:
        trailing = core[-1] + trailing
        core = core[:-1]
    return leading, core, trailing


def _placeholder_atom(char: str, spacing: float) -> Atom:
    return Atom(
        key=f"placeholder_{ord(char):x}",
        subpaths=[],
        offset=0.0,
        width=max(0.55, char_width_prior(char)),
        source="placeholder",
        label=char,
        placeholder=True,
        placeholder_height=1.1,
    )


def _char_atom(
    char: str,
    bank: dict[str, Any],
    style: StyleMetrics,
    state: SynthesisState,
    prev_ch: str,
    next_ch: str,
    position: str,
) -> Atom:
    candidates = (bank.get("chars") or {}).get(char) or []
    spacing = max(-0.05, min(0.45, style.char_spacing_xh))
    if candidates:
        sample = _choose_sample(candidates, state, prev_ch, next_ch, position, f"char:{char}")
        width = float(sample.get("width") or 0.5)
        return Atom(
            key=sample["id"],
            subpaths=sample["vector"]["subpaths"],
            offset=0.0,
            width=max(0.12, width + spacing),
            source="observed-char",
            label=char,
        )
    shape: VectorShape | None = None
    if char in SUPPORTED_FALLBACK:
        shape = fallback_glyph(
            char, round(style.slant_deg, 1), round(style.stroke_width_xh, 3)
        )
    if shape is not None:
        state.fallback_chars[char] += 1
        style_key = hashlib.sha1(
            f"{round(style.slant_deg, 1)}|{round(style.stroke_width_xh, 3)}".encode()
        ).hexdigest()[:8]
        return Atom(
            key=f"fb_{ord(char):x}_{style_key}",
            subpaths=shape.subpaths,
            offset=0.0,
            width=fallback_advance(char, shape, spacing),
            source="fallback",
            label=char,
        )
    state.unsupported_chars.add(char)
    return _placeholder_atom(char, spacing)


def _compose_word(
    token: str,
    bank: dict[str, Any],
    style: StyleMetrics,
    state: SynthesisState,
    prev_word: str,
    next_word: str,
) -> WordLayout:
    """Compose a token from observed characters, with fallback for gaps."""
    atoms: list[Atom] = []
    offset = 0.0
    for index, char in enumerate(token):
        if char.isspace():
            offset += max(0.3, style.word_spacing_xh)
            continue
        prev_ch = token[index - 1] if index > 0 else ""
        next_ch = token[index + 1] if index + 1 < len(token) else ""
        if index == 0:
            position = "start"
        elif index == len(token) - 1:
            position = "end"
        else:
            position = "middle"
        atom = _char_atom(char, bank, style, state, prev_ch, next_ch, position)
        atom.offset = offset
        offset += atom.width
        atoms.append(atom)
    state.composed_words += 1
    return WordLayout(atoms=atoms, width=max(0.1, offset), source="composed", label=token)


def _word_layout(
    token: str,
    bank: dict[str, Any],
    style: StyleMetrics,
    state: SynthesisState,
    prev_word: str,
    next_word: str,
) -> WordLayout:
    """Prefer an observed whole-word sample; otherwise compose characters."""
    leading, core, trailing = _split_punctuation(token)
    words_bank = bank.get("words") or {}
    candidates = words_bank.get(core) or []
    if candidates:
        sample = _choose_sample(
            candidates, state, prev_word, next_word, "only", f"word:{core}"
        )
        atoms: list[Atom] = []
        offset = 0.0
        for char in leading:
            atom = _char_atom(char, bank, style, state, "", core[:1], "start")
            atom.offset = offset
            offset += atom.width
            atoms.append(atom)
        word_width = float(sample.get("width") or 1.0)
        atoms.append(
            Atom(
                key=sample["id"],
                subpaths=sample["vector"]["subpaths"],
                offset=offset,
                width=word_width,
                source="observed-word",
                label=core,
            )
        )
        offset += word_width
        for char in trailing:
            atom = _char_atom(
                char, bank, style, state, core[-1:] if core else "", "", "end"
            )
            atom.offset = offset
            offset += atom.width
            atoms.append(atom)
        state.observed_words += 1
        return WordLayout(
            atoms=atoms,
            width=max(0.1, offset),
            source="observed-word",
            label=token,
        )

    # A core word sample plus punctuation is still preferable to composing
    # every letter when the token is a plain word.
    return _compose_word(token, bank, style, state, prev_word, next_word)


def _paper_rules(
    style: PaperMetricsLike, page: PageModel, baselines: list[float], margin: float
) -> None:
    width = page.width
    height = page.height
    right = width - margin
    if style.paper_style == "ruled":
        for baseline in baselines:
            y = baseline + style.x_height_pt * 0.42
            page.rules.append(
                PaperRule(
                    kind="line",
                    points=[(margin, y), (right, y)],
                    color="#dbe4ef",
                    width=0.7,
                )
            )
        page.rules.append(
            PaperRule(
                kind="line",
                points=[(margin - 6, margin), (margin - 6, height - margin)],
                color="#e9c9c0",
                width=0.7,
            )
        )
    elif style.paper_style == "grid":
        step = style.line_height_pt
        y = margin
        while y <= height - margin + 0.1:
            page.rules.append(
                PaperRule(
                    kind="line",
                    points=[(margin, y), (right, y)],
                    color="#e9e3d6",
                    width=0.55,
                )
            )
            y += step
        x = margin
        while x <= right + 0.1:
            page.rules.append(
                PaperRule(
                    kind="line",
                    points=[(x, margin), (x, height - margin)],
                    color="#e9e3d6",
                    width=0.55,
                )
            )
            x += step
    elif style.paper_style == "dotted":
        step = style.line_height_pt
        y = margin + step / 2
        while y <= height - margin:
            x = margin + step / 2
            while x <= right:
                page.rules.append(
                    PaperRule(kind="dot", points=[(x, y)], color="#d8cfbf", radius=0.9)
                )
                x += step
            y += step


@dataclass
class PaperMetricsLike:
    paper_style: str
    x_height_pt: float
    line_height_pt: float


def synthesize_document(
    *,
    text: str,
    bank: dict[str, Any],
    settings: dict[str, Any],
    profile_name: str = "",
) -> DocumentModel:
    """Lay out text into vector pages using a saved handwriting profile."""
    if not bank or not (bank.get("chars") or bank.get("words")):
        raise ProcessingError(
            "This profile has no usable handwriting samples yet. Add transcriptions and rebuild it."
        )
    cleaned = normalize_text(text)
    if not cleaned.strip():
        raise ValidationError("Enter some text to generate.")

    page_size = str(settings.get("page_size", "A4")).upper()
    if page_size not in PAGE_SIZES_PT:
        raise ValidationError("Unsupported page size. Choose A4 or Letter.")
    page_w, page_h = PAGE_SIZES_PT[page_size]
    margin_mm = float(settings.get("margin_mm", 20))
    if not 5 <= margin_mm <= 60:
        raise ValidationError("Margins must be between 5 and 60 mm.")
    margin = margin_mm * 72.0 / 25.4
    xh = float(settings.get("handwriting_scale", 8.5))
    if not 4 <= xh <= 24:
        raise ValidationError("Handwriting scale must be between 4 and 24 pt (x-height).")
    line_spacing_mult = float(settings.get("line_spacing", 1.0))
    if not 0.7 <= line_spacing_mult <= 2.5:
        raise ValidationError("Line spacing must be between 0.7 and 2.5.")
    ink_color = str(settings.get("ink_color") or "#1f3a6e")
    if not HEX_RE.match(ink_color):
        raise ValidationError("Ink colour must be a hex value such as #1f3a6e.")
    paper_style = str(settings.get("paper_style", "plain")).lower()
    if paper_style not in {"plain", "ruled", "grid", "dotted"}:
        raise ValidationError("Unsupported paper style.")
    seed = int(settings.get("seed", 1337))
    max_pages = int(settings.get("max_pages", 30))

    style = StyleMetrics.from_dict(bank.get("style"))
    state = SynthesisState(
        rng=random.Random(seed),
        max_generation_seconds=float(settings.get("timeout_seconds", 180)),
    )
    content_w = page_w - 2 * margin
    if content_w < 60:
        raise ValidationError("Margins leave too little writing width for this page size.")
    line_height = max(
        xh * (style.ascender_xh + style.descender_xh + 0.18),
        xh * style.line_spacing_xh * line_spacing_mult,
    )
    if line_height > page_h - 2 * margin:
        raise ValidationError(
            "These page settings leave no room for text. Reduce handwriting scale or margins."
        )
    first_baseline = margin + xh * max(0.9, style.ascender_xh)
    bottom_limit = page_h - margin
    background = "#fbf8f1" if paper_style == "plain" else "#fdfbf4"
    space_units = max(0.25, min(2.0, style.word_spacing_xh))

    pages: list[PageModel] = []
    page_baselines: list[list[float]] = []

    def new_page() -> PageModel:
        page = PageModel(
            index=len(pages),
            width=page_w,
            height=page_h,
            background=background,
            ink_color=ink_color,
        )
        pages.append(page)
        page_baselines.append([])
        return page

    page = new_page()
    y = first_baseline
    x = margin
    words_in_line = 0

    def mark_baseline() -> None:
        baselines = page_baselines[-1]
        if not baselines or abs(baselines[-1] - y) > 0.5:
            baselines.append(y)

    def ensure_space(required_height: float) -> None:
        nonlocal page, y
        if y + required_height <= bottom_limit:
            return
        page = new_page()
        y = first_baseline

    def start_new_line() -> None:
        nonlocal y, x, words_in_line
        y += line_height
        x = margin
        words_in_line = 0
        ensure_space(xh * style.descender_xh + 1)

    paragraphs = cleaned.split("\n")
    for p_index, paragraph in enumerate(paragraphs):
        if not paragraph:
            y += line_height * 0.65
            x = margin
            words_in_line = 0
            ensure_space(xh * style.descender_xh)
            continue
        tokens = [token for token in paragraph.split(" ") if token]
        prev_word = ""
        for t_index, token in enumerate(tokens):
            if time.perf_counter() - state.started > state.max_generation_seconds:
                raise ProcessingError(
                    "Generation took too long and was stopped. Reduce the text length or "
                    "increase INKCLONE_GENERATION_TIMEOUT_SECONDS."
                )
            next_word = tokens[t_index + 1] if t_index + 1 < len(tokens) else ""
            word = _word_layout(token, bank, style, state, prev_word, next_word)
            word_width_pt = word.width * xh
            space_pt = space_units * xh
            if word_width_pt > content_w and word.source == "observed-word":
                # A whole-word sample too wide for the page: compose its
                # letters instead so the line can wrap without clipping.
                word = _compose_word(token, bank, style, state, prev_word, next_word)
                word_width_pt = word.width * xh

            if word_width_pt > content_w:
                # Break an overlong word at character boundaries without
                # dropping or substituting any content.
                state.split_words += 1
                for atom in word.atoms:
                    atom_w = atom.width * xh
                    if x > margin and x + atom_w > page_w - margin:
                        start_new_line()
                    _place_atom(page, atom, x, y, xh, state)
                    x += atom_w
                    mark_baseline()
                    words_in_line += 1
                x += space_pt
                prev_word = token
                continue

            if x + word_width_pt > page_w - margin and words_in_line > 0:
                start_new_line()
            if x + word_width_pt > page_w - margin:
                # A single word still wider than the content area after a fresh
                # line: this should have been handled above, but stay safe.
                start_new_line()

            for atom in word.atoms:
                _place_atom(page, atom, x, y, xh, state)
                x += atom.width * xh
            mark_baseline()
            x += space_pt
            words_in_line += 1
            prev_word = token

        if p_index < len(paragraphs) - 1:
            start_new_line()

    if len(pages) > max_pages:
        raise ValidationError(
            f"This text needs {len(pages)} pages at the selected settings; the limit is "
            f"{max_pages}. Shorten the text, reduce handwriting scale, or reduce margins."
        )

    # Attach paper rules after glyph placement so ruled lines align with text.
    for page_model, baselines in zip(pages, page_baselines, strict=False):
        unique_baselines = sorted({round(value, 2) for value in baselines})
        _paper_rules(
            PaperMetricsLike(
                paper_style=paper_style,
                x_height_pt=xh,
                line_height_pt=line_height,
            ),
            page_model,
            unique_baselines,
            margin,
        )

    if state.fallback_chars:
        chars = ", ".join(sorted(state.fallback_chars))
        state.warnings.append(
            {
                "code": "fallback_glyphs",
                "severity": "warning",
                "message": (
                    f"{sum(state.fallback_chars.values())} character(s) had no observed sample "
                    f"and used the generic fallback shaped to this profile's slant and stroke "
                    f"width ({chars}). These are approximations, not reproductions."
                ),
            }
        )
    if state.unsupported_chars:
        chars = ", ".join(sorted(state.unsupported_chars))
        state.warnings.append(
            {
                "code": "unsupported_characters",
                "severity": "warning",
                "message": (
                    f"These characters are not supported by the fallback and appear as visible "
                    f"placeholder boxes: {chars}"
                ),
            }
        )
    if state.split_words:
        state.warnings.append(
            {
                "code": "long_words_split",
                "severity": "info",
                "message": (
                    f"{state.split_words} word(s) were wider than the writing area and were "
                    "split across lines. Reduce handwriting scale or margins to avoid splits."
                ),
            }
        )
    if not (bank.get("words") or {}):
        state.warnings.append(
            {
                "code": "no_word_samples",
                "severity": "info",
                "message": (
                    "This profile has no whole-word samples. Every word was composed from "
                    "observed characters and any reported fallback glyphs."
                ),
            }
        )
    coverage = float((bank.get("coverage") or {}).get("percent") or 0.0)
    if coverage and coverage < 80:
        state.warnings.append(
            {
                "code": "profile_coverage",
                "severity": "warning",
                "message": (
                    f"Profile character coverage is {coverage:.1f}%. Text containing uncommon "
                    "characters is more likely to use fallback letterforms."
                ),
            }
        )

    elapsed_ms = int((time.perf_counter() - state.started) * 1000)
    stats = {
        "pages": len(pages),
        "glyphs": state.glyphs,
        "observed_glyphs": state.observed_glyphs,
        "fallback_glyphs": state.fallback_glyphs,
        "placeholders": state.placeholders,
        "observed_words": state.observed_words,
        "composed_words": state.composed_words,
        "split_words": state.split_words,
        "characters": len(cleaned.replace("\n", "")),
        "words": len(re.findall(r"\S+", cleaned)),
        "fallback_characters": dict(state.fallback_chars),
        "coverage_percent": coverage,
        "seed": seed,
        "generation_ms": elapsed_ms,
        "engine": "baseline-vector-composition",
        "profile_name": profile_name,
    }
    return DocumentModel(
        pages=pages,
        settings={
            "page_size": page_size,
            "margin_mm": margin_mm,
            "line_spacing": line_spacing_mult,
            "handwriting_scale": xh,
            "ink_color": ink_color,
            "paper_style": paper_style,
            "seed": seed,
        },
        warnings=state.warnings,
        stats=stats,
        style=style.to_dict(),
        title=profile_name or "InkClone document",
    )


def _place_atom(
    page: PageModel,
    atom: Atom,
    x: float,
    y: float,
    xh: float,
    state: SynthesisState,
) -> None:
    """Place one atom with bounded, seeded variation."""
    jitter_scale = 1.0 + state.rng.uniform(-0.012, 0.012)
    jitter_y = state.rng.uniform(-0.018, 0.018) * xh
    scale = xh * jitter_scale
    if atom.source == "observed-word":
        scale = xh * (1.0 + state.rng.uniform(-0.006, 0.006))
    page.glyphs.append(
        GlyphPlacement(
            key=atom.key,
            subpaths=atom.subpaths,
            x=x,
            y=y + jitter_y,
            scale=scale,
            label=atom.label,
            source=atom.source,
            placeholder=atom.placeholder,
            placeholder_width=atom.width,
            placeholder_height=atom.placeholder_height,
        )
    )
    state.glyphs += 1
    if atom.source in {"observed-word", "observed-char"}:
        state.observed_glyphs += 1
    elif atom.source == "fallback":
        state.fallback_glyphs += 1
    else:
        state.placeholders += 1
