"""Alphabet sheet: sequence alignment, extraction and API round trip."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from fastapi.testclient import TestClient

from app.ml.alphabet import GlyphCandidate, align_glyphs

EXPECTED = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"


def _line_glyphs(line_key: str, start: int, count: int) -> list[GlyphCandidate]:
    return [
        GlyphCandidate(index=start + offset, line_key=line_key)
        for offset in range(count)
    ]


def test_exact_sequence_is_trusted() -> None:
    glyphs = [GlyphCandidate(index=i, line_key="0:0") for i in range(len(EXPECTED))]
    alignment = align_glyphs(glyphs)
    assert alignment.matched == len(EXPECTED)
    assert alignment.missing == []
    assert {item.reason for item in alignment.assignments} == {"exact"}
    assert [item.char for item in alignment.assignments] == list(EXPECTED)
    assert [item.group for item in alignment.assignments[:26]] == ["lower"] * 26


def test_three_rows_do_not_shift_each_other() -> None:
    # The lowercase row lost one glyph; uppercase and digits are complete.
    glyphs = (
        _line_glyphs("0:0", 0, 25)
        + _line_glyphs("1:1", 25, 26)
        + _line_glyphs("2:2", 51, 10)
    )
    alignment = align_glyphs(glyphs)
    assert alignment.used_line_groups is True
    by_char = {item.char: item for item in alignment.assignments}
    lower_missing = [
        item for item in alignment.assignments if item.group == "lower" and item.glyph_index is None
    ]
    assert len(lower_missing) == 1
    # A lost lowercase glyph must not drag the other two rows with it.
    assert by_char["A"].glyph_index == 25 and by_char["A"].reason == "exact"
    assert by_char["0"].glyph_index == 51 and by_char["0"].reason == "exact"


def test_global_fallback_aligns_one_row() -> None:
    glyphs = [GlyphCandidate(index=i, line_key="0:0") for i in range(len(EXPECTED))]
    glyphs.pop(5)  # remove one glyph, then renumber
    glyphs = [
        GlyphCandidate(index=index, line_key=glyph.line_key)
        for index, glyph in enumerate(glyphs)
    ]
    alignment = align_glyphs(glyphs)
    assert alignment.used_line_groups is False
    assert len(alignment.missing) == 1
    assert all(item.reason in {"aligned", "missing"} for item in alignment.assignments)
    assert alignment.matched == len(EXPECTED) - 1


def test_extra_glyph_is_reported_not_labelled() -> None:
    glyphs = [GlyphCandidate(index=i, line_key="0:0") for i in range(len(EXPECTED) + 1)]
    alignment = align_glyphs(glyphs)
    assert len(alignment.extra_glyph_indices) == 1
    assert len(alignment.assignments) == len(EXPECTED)


def build_alphabet_pdf(
    path: Path,
    *,
    rows: Iterable[int] = (26, 26, 10),
    skip: str | None = None,
) -> Path:
    """Three rows of one character per word, in the required order."""
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas

    path.parent.mkdir(parents=True, exist_ok=True)
    page_width, page_height = A4
    pdf = canvas.Canvas(str(path), pagesize=A4)
    pdf.setFillColorRGB(0.08, 0.12, 0.25)
    font_size = 16.0
    pdf.setFont("Helvetica", font_size)
    cursor = 0
    y = page_height - 90
    for count in rows:
        chars = EXPECTED[cursor : cursor + count]
        # Per-character advance keeps narrow letters from being merged while
        # still fitting a full row on A4. The gap is far above the sheet's word
        # split threshold, so every character becomes its own "word".
        widths = [pdf.stringWidth(char, "Helvetica", font_size) for char in chars]
        total = sum(widths) + 8.0 * max(0, len(chars) - 1)
        gap = 8.0
        if total > page_width - 80.0:
            gap = max(4.0, (page_width - 80.0 - sum(widths)) / max(1, len(chars) - 1))
        x = 40.0
        for char, width in zip(chars, widths, strict=False):
            if char != skip:
                pdf.drawString(x, y, char)
            x += width + gap
        cursor += count
        y -= 80
    pdf.showPage()
    pdf.save()
    return path


def test_alphabet_upload_labels_every_character(
    client: TestClient, tmp_path: Path
) -> None:
    from app.context import get_context
    from app.services import alphabet_service

    created = client.post("/api/profiles", json={"name": "Alphabet API"})
    assert created.status_code == 201, created.text
    profile_id = created.json()["id"]
    assert created.json()["alphabet"]["status"] == "empty"

    sheet = build_alphabet_pdf(tmp_path / "alphabet.pdf")
    with sheet.open("rb") as handle:
        uploaded = client.post(
            f"/api/profiles/{profile_id}/alphabet",
            files={"file": (sheet.name, handle, "application/pdf")},
        )
    assert uploaded.status_code == 201, uploaded.text
    data = uploaded.json()
    assert data["counts"]["detected"] == len(EXPECTED), data["counts"]
    assert data["counts"]["confirmed_chars"] == len(EXPECTED)
    assert data["status"] == "ready"
    assert data["source"]["page_count"] == 1

    detail = client.get(f"/api/profiles/{profile_id}").json()
    assert detail["alphabet"]["confirmed"] == len(EXPECTED)
    assert detail["alphabet"]["has_source"] is True

    sample = data["groups"][0]["letters"][0]["sample"]
    image = client.get(sample["image_url"])
    assert image.status_code == 200
    assert image.content[:8] == b"\x89PNG\r\n\x1a\n"

    confirmed_letters = alphabet_service.letter_samples(get_context(), profile_id)
    assert len(confirmed_letters) == len(EXPECTED)
    assert {letter.weight for letter in confirmed_letters} == {6.0}

    bank_chars, bank_style = alphabet_service.letter_bank(get_context(), profile_id)
    assert len(bank_chars) == len(EXPECTED)
    assert bank_style is not None and bank_style["analyzed_words"] == len(EXPECTED)
    assert all(sample["verified"] for group in bank_chars.values() for sample in group)

    patched = client.patch(
        f"/api/profiles/{profile_id}/alphabet/samples/{sample['id']}",
        json={"confirmed": False},
    )
    assert patched.status_code == 200, patched.text
    assert patched.json()["confirmed"] is False

    confirmed = client.post(f"/api/profiles/{profile_id}/alphabet/confirm")
    assert confirmed.status_code == 200, confirmed.text
    assert confirmed.json()["counts"]["confirmed_chars"] == len(EXPECTED)

    removed = client.delete(f"/api/profiles/{profile_id}/alphabet")
    assert removed.status_code == 200
    assert removed.json()["deleted"] is True
    empty = client.get(f"/api/profiles/{profile_id}").json()["alphabet"]
    assert empty["status"] == "empty" and empty["has_source"] is False

    client.delete(f"/api/profiles/{profile_id}")


def test_training_requires_pdf_or_confirmed_alphabet(client: TestClient) -> None:
    created = client.post("/api/profiles", json={"name": "No samples yet"}).json()
    response = client.post(f"/api/profiles/{created['id']}/train", json={})
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_error"
    client.delete(f"/api/profiles/{created['id']}")
