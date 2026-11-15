"""Generation, composition, fallback and pagination."""

from __future__ import annotations

import pytest

from app.core.errors import ProcessingError, ValidationError
from app.handwriting.synthesize import normalize_text, synthesize_document
from tests.factories import make_bank

BASE_SETTINGS = {
    "page_size": "A4",
    "margin_mm": 20,
    "line_spacing": 1.0,
    "handwriting_scale": 8.5,
    "ink_color": "#1f3a6e",
    "paper_style": "plain",
    "seed": 1337,
    "max_pages": 30,
    "timeout_seconds": 60,
}


def _settings(**overrides) -> dict:
    return {**BASE_SETTINGS, **overrides}


def test_normalize_text_collapses_and_trims() -> None:
    assert normalize_text("\r\n  hello   world \r\n\r\n") == "hello world"


def test_observed_word_is_reused() -> None:
    model = synthesize_document(text="hello", bank=make_bank(), settings=_settings())
    assert model.stats["observed_words"] == 1
    assert model.stats["composed_words"] == 0
    assert model.pages[0].glyphs[0].source == "observed-word"


def test_unseen_word_is_composed_from_characters() -> None:
    model = synthesize_document(text="cab", bank=make_bank(), settings=_settings())
    assert model.stats["composed_words"] == 1
    assert all(g.source == "observed-char" for g in model.pages[0].glyphs)
    assert model.stats["fallback_glyphs"] == 0


def test_missing_character_uses_fallback_and_reports_it() -> None:
    model = synthesize_document(text="zebra", bank=make_bank(), settings=_settings())
    assert model.stats["fallback_glyphs"] >= 1
    codes = {warning["code"] for warning in model.warnings}
    assert "fallback_glyphs" in codes
    message = next(w["message"] for w in model.warnings if w["code"] == "fallback_glyphs")
    assert "not reproductions" in message


def test_unsupported_character_becomes_placeholder() -> None:
    model = synthesize_document(text="a\u2192b", bank=make_bank(), settings=_settings())
    placeholders = [g for g in model.pages[0].glyphs if g.placeholder]
    assert placeholders, "unsupported characters must stay visible"
    assert "unsupported_characters" in {w["code"] for w in model.warnings}


def test_pagination_and_page_indices() -> None:
    text = "hello " * 400
    model = synthesize_document(
        text=text,
        bank=make_bank(),
        settings=_settings(handwriting_scale=18.0, max_pages=40),
    )
    assert len(model.pages) > 1
    assert [page.index for page in model.pages] == list(range(len(model.pages)))
    for page in model.pages:
        for glyph in page.glyphs:
            assert 0 <= glyph.x <= page.width
            assert -2 <= glyph.y <= page.height + 2


def test_page_limit_is_enforced() -> None:
    with pytest.raises(ValidationError):
        synthesize_document(
            text="hello " * 2000,
            bank=make_bank(),
            settings=_settings(handwriting_scale=20.0, max_pages=1),
        )


def test_empty_text_rejected() -> None:
    with pytest.raises(ValidationError):
        synthesize_document(text="   \n  ", bank=make_bank(), settings=_settings())


def test_bank_without_samples_rejected() -> None:
    bank = make_bank()
    bank["chars"] = {}
    bank["words"] = {}
    with pytest.raises(ProcessingError):
        synthesize_document(text="hello", bank=bank, settings=_settings())


def test_invalid_ink_color_rejected() -> None:
    with pytest.raises(ValidationError):
        synthesize_document(
            text="hello", bank=make_bank(), settings=_settings(ink_color="blue")
        )


def test_seed_makes_output_deterministic() -> None:
    first = synthesize_document(text="cab cab", bank=make_bank(), settings=_settings())
    second = synthesize_document(text="cab cab", bank=make_bank(), settings=_settings())
    first_keys = [(g.key, round(g.x, 3), round(g.y, 3)) for g in first.pages[0].glyphs]
    second_keys = [(g.key, round(g.x, 3), round(g.y, 3)) for g in second.pages[0].glyphs]
    assert first_keys == second_keys


def test_paper_styles_add_rules() -> None:
    for style in ("ruled", "grid", "dotted"):
        model = synthesize_document(
            text="hello world", bank=make_bank(), settings=_settings(paper_style=style)
        )
        assert model.pages[0].rules, f"{style} should draw paper rules"
