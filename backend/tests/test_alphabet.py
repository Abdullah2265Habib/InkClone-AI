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


# ---------------------------------------------------------------------------
# Row layout: one row per character, ten samples each
# ---------------------------------------------------------------------------
def test_assign_rows_trusts_only_a_matching_count() -> None:
    from app.core.constants import ALPHABET_SEQUENCE
    from app.ml.alphabet import assign_rows

    full = assign_rows(len(ALPHABET_SEQUENCE))
    assert [a.char for a in full] == list(ALPHABET_SEQUENCE)
    assert {a.reason for a in full} == {"exact"}

    letters_and_digits = assign_rows(len(EXPECTED))
    assert {a.reason for a in letters_and_digits} == {"prefix"}

    off_by_one = assign_rows(len(ALPHABET_SEQUENCE) - 1)
    assert {a.reason for a in off_by_one} == {"order"}
    assert all(a.confidence < 0.9 for a in off_by_one)

    too_many = assign_rows(len(ALPHABET_SEQUENCE) + 2)
    assert [a.reason for a in too_many[-2:]] == ["extra", "extra"]
    assert too_many[-1].char == ""


def test_relabel_rows_shifts_the_rest_of_the_sequence() -> None:
    from app.ml.alphabet import relabel_rows

    # The writer skipped "c": row 2 holds "d", row 3 holds "e", ...
    rows = {0: "a", 1: "b", 2: "c", 3: "d", 4: "e"}
    shifted = relabel_rows(rows, 2, "d", shift_following=True, expected="abcdef")
    assert shifted == {0: "a", 1: "b", 2: "d", 3: "e", 4: "f"}
    single = relabel_rows(rows, 2, "d", shift_following=False, expected="abcdef")
    assert single == {0: "a", 1: "b", 2: "d", 3: "d", 4: "e"}
    past_end = relabel_rows(rows, 3, "f", shift_following=True, expected="abcdef")
    assert past_end[4] == ""


def build_row_sheet_pdf(
    path: Path,
    chars: str,
    *,
    per_row: int = 10,
    skip: str | None = None,
) -> Path:
    """One row per character, ``per_row`` samples each, over several pages."""
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas

    path.parent.mkdir(parents=True, exist_ok=True)
    _width, page_height = A4
    pdf = canvas.Canvas(str(path), pagesize=A4)
    font_size = 18.0
    pdf.setFont("Helvetica", font_size)
    y = page_height - 70
    for char in chars:
        if char == skip:
            continue
        if y < 60:
            pdf.showPage()
            pdf.setFont("Helvetica", font_size)
            y = page_height - 70
        x = 50.0
        for _ in range(per_row):
            pdf.drawString(x, y, char)
            x += pdf.stringWidth(char, "Helvetica", font_size) + 22
        y -= 46
    pdf.showPage()
    pdf.save()
    return path


def _upload(client: TestClient, profile_id: str, sheet: Path) -> dict:
    with sheet.open("rb") as handle:
        uploaded = client.post(
            f"/api/profiles/{profile_id}/alphabet",
            files={"file": (sheet.name, handle, "application/pdf")},
        )
    assert uploaded.status_code == 201, uploaded.text
    return uploaded.json()


def _row_chars(data: dict) -> dict[int, str]:
    rows: dict[int, str] = {}
    for group in data["groups"]:
        for letter in group["letters"]:
            for sample in letter["samples"]:
                rows[sample["row_index"]] = sample["char"]
    for sample in data["extras"]:
        rows[sample["row_index"]] = ""
    return rows


def test_row_sheet_labels_every_character_with_ten_samples(
    client: TestClient, tmp_path: Path
) -> None:
    from app.context import get_context
    from app.core.constants import ALPHABET_SEQUENCE
    from app.services import alphabet_service

    profile_id = client.post("/api/profiles", json={"name": "Rows"}).json()["id"]
    sheet = build_row_sheet_pdf(tmp_path / "rows.pdf", ALPHABET_SEQUENCE)
    data = _upload(client, profile_id, sheet)

    assert data["layout"] == "rows"
    assert data["counts"]["rows"] == len(ALPHABET_SEQUENCE)
    assert data["counts"]["confirmed_chars"] == len(ALPHABET_SEQUENCE), data["missing"]
    assert data["status"] == "ready"
    letters = {letter["char"]: letter for g in data["groups"] for letter in g["letters"]}
    # Tiny marks keep their own row instead of joining a neighbouring one.
    for char in ".,'-_:;\"":
        assert letters[char]["count"] == 10, (char, letters[char]["count"])
    assert all(letter["count"] == 10 for letter in letters.values())

    learned = alphabet_service.letter_samples(get_context(), profile_id)
    assert len(learned) == 10 * len(ALPHABET_SEQUENCE)
    assert all(item.ink is not None and item.ink.any() for item in learned)
    assert {round(item.weight, 2) for item in learned} == {2.0}

    bank, style = alphabet_service.letter_bank(get_context(), profile_id)
    assert "o" in bank and "." in bank and style is not None
    # Position on the line comes from the character class: a period sits on
    # the baseline, an apostrophe high above it.
    period = bank["."][0]["vector"]
    apostrophe = bank["'"][0]["vector"]
    lowest = max(point[1] for path in period["subpaths"] for point in path)
    highest = max(point[1] for path in apostrophe["subpaths"] for point in path)
    assert lowest > highest

    client.delete(f"/api/profiles/{profile_id}")


def test_a_missed_row_is_fixed_with_one_shift(client: TestClient, tmp_path: Path) -> None:
    from app.core.constants import ALPHABET_SEQUENCE

    profile_id = client.post("/api/profiles", json={"name": "Missed row"}).json()["id"]
    # The writer forgot the "c" row: every later row is one character off.
    sheet = build_row_sheet_pdf(tmp_path / "missed.pdf", ALPHABET_SEQUENCE, skip="c")
    data = _upload(client, profile_id, sheet)
    assert data["counts"]["rows"] == len(ALPHABET_SEQUENCE) - 1
    assert data["status"] == "review"
    assert data["counts"]["confirmed"] == 0  # nothing is trusted on a mismatch

    fixed = client.patch(
        f"/api/profiles/{profile_id}/alphabet/rows/2",
        json={"char": "d", "shift_following": True},
    )
    assert fixed.status_code == 200, fixed.text
    rows = _row_chars(fixed.json())
    expected = ALPHABET_SEQUENCE.replace("c", "")
    assert [rows[i] for i in range(len(expected))] == list(expected)
    assert fixed.json()["missing"] == ["c"]

    confirmed = client.post(f"/api/profiles/{profile_id}/alphabet/confirm").json()
    assert confirmed["counts"]["confirmed_chars"] == len(ALPHABET_SEQUENCE) - 1

    # A stray row (here: "a") deleted with a shift moves every row up one.
    shifted = client.delete(
        f"/api/profiles/{profile_id}/alphabet/rows/0", params={"shift_following": True}
    )
    assert shifted.status_code == 200, shifted.text
    rows = _row_chars(shifted.json())
    assert rows[1] == "a" and rows[2] == "b" and rows[3] == "d"

    missing_row = client.patch(
        f"/api/profiles/{profile_id}/alphabet/rows/999", json={"confirmed": True}
    )
    assert missing_row.status_code == 404
    client.delete(f"/api/profiles/{profile_id}")


def test_composer_places_glyphs_by_character_class() -> None:
    import numpy as np

    from app.ml.compose import GlyphComposer, WriterMetrics, glyph_top
    from app.ml.images import INPUT_HEIGHT

    def block(h: int, w: int) -> np.ndarray:
        ink = np.zeros((h, w), np.uint8)
        ink[:, :] = 255
        ink[2:-2, 2:-2] = 0
        return ink

    glyphs = [(c, block(20, 14)) for c in "acemnorsuvwxz"]
    glyphs += [(c, block(32, 14)) for c in "bdhklt" + "ABCDEFGHIKLMNOPRSTUVWXYZ"]
    glyphs += [(c, block(30, 14)) for c in "gpqy"]
    glyphs += [(".", block(5, 5)), (",", block(9, 5)), ("'", block(9, 4))]
    metrics = WriterMetrics.from_glyphs(glyphs)
    assert metrics.x_height == 20 and metrics.cap_height == 32
    assert glyph_top("a", 20, metrics) == -20  # on the baseline
    assert glyph_top("g", 30, metrics) == -20  # hangs below it
    assert glyph_top("'", 9, metrics) == -32  # at cap height
    # A comma reaches below the baseline; a period does not.
    assert glyph_top(",", 9, metrics) + 9 > 0
    assert glyph_top(".", 5, metrics) + 5 == 0

    composer = GlyphComposer(glyphs, seed=1)
    samples = composer.generate(40)
    assert len(samples) == 40
    for image, label in samples:
        assert image.shape[0] == INPUT_HEIGHT and image.dtype == np.uint8
        assert label and all(ch == " " or ch in composer.by_char for ch in label)

    # Too few letters to build words: nothing is generated.
    assert GlyphComposer([("a", block(20, 14))]).generate(5) == []


def test_alphabet_pdf_lives_in_its_own_dataset_subfolder(
    client: TestClient, tmp_path: Path
) -> None:
    import shutil

    from app.context import get_context
    from app.services import alphabet_service

    ctx = get_context()
    profile_id = client.post("/api/profiles", json={"name": "Sheet folder"}).json()["id"]
    sheet = build_alphabet_pdf(tmp_path / "My letters.pdf")
    data = _upload(client, profile_id, sheet)

    folder = ctx.store.get_profile(profile_id)["dataset_folder"]
    alphabet_folder = ctx.storage.dataset_root / folder / "alphabet"
    assert data["source"]["dataset_relpath"] == f"{folder}/alphabet/My letters.pdf"
    assert (alphabet_folder / "My letters.pdf").exists()
    assert not ctx.storage.alphabet_source_path(profile_id).exists()

    # "Sync folder" only reads the writing PDFs, never the alphabet sheet.
    synced = client.post(f"/api/profiles/{profile_id}/dataset/sync")
    assert synced.status_code == 200, synced.text
    assert ctx.store.list_reference_documents(profile_id) == []

    # A new upload replaces the previous sheet's PDF.
    _upload(client, profile_id, build_alphabet_pdf(tmp_path / "second.pdf"))
    assert sorted(p.name for p in alphabet_folder.iterdir()) == ["second.pdf"]

    # Sheets stored by older versions are moved on startup.
    record = ctx.store.read_alphabet(profile_id)
    legacy = ctx.storage.alphabet_source_path(profile_id)
    legacy.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(alphabet_folder / "second.pdf"), str(legacy))
    del record["source"]["dataset_relpath"]
    ctx.store.write_alphabet(profile_id, record)
    assert alphabet_service.migrate_alphabet_source(ctx, profile_id) is True
    assert (alphabet_folder / "second.pdf").exists() and not legacy.exists()

    removed = client.delete(f"/api/profiles/{profile_id}/alphabet")
    assert removed.status_code == 200
    assert list(alphabet_folder.iterdir()) == []
    client.delete(f"/api/profiles/{profile_id}")
