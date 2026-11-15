"""Tests for layout analysis, CTC helpers, lexicon decoding and dataset folders."""

from __future__ import annotations

import cv2
import numpy as np
import torch

from app.ml.charset import BLANK, CHAR_TO_INDEX, NUM_CLASSES, normalize_label
from app.ml.ctc import char_boundaries, edit_distance, forced_align, greedy_decode
from app.ml.images import INPUT_HEIGHT, frames_to_crop_x, normalize_with_geometry
from app.ml.lexicon import Lexicon, apply_case, match_word, split_punct
from app.ml.model import CRNN, output_lengths
from app.pdf_processing.layout import analyze_layout, hysteresis_filter


def _page_with_lines(lines: int = 3, words_per_line: int = 4) -> np.ndarray:
    mask = np.zeros((120 * lines + 60, 900), dtype=np.uint8)
    for li in range(lines):
        y = 60 + li * 120
        x = 40
        for _ in range(words_per_line):
            # A "word" = three touching letter bodies plus an ascender.
            cv2.rectangle(mask, (x, y), (x + 90, y + 28), 255, 3)
            cv2.line(mask, (x + 10, y - 22), (x + 10, y + 28), 255, 3)
            x += 90 + 45
    return mask


def test_layout_separates_lines_and_words():
    lines, word_map, th = analyze_layout(_page_with_lines())
    assert len(lines) == 3
    assert all(len(line["words"]) == 4 for line in lines)
    wids = [w["wid"] for line in lines for w in line["words"]]
    assert sorted(wids) == list(range(12))
    assert int(word_map.max()) == 12
    assert th > 0


def test_hysteresis_drops_faint_show_through():
    mask = np.zeros((100, 200), dtype=np.uint8)
    gray = np.full((100, 200), 250, dtype=np.uint8)
    cv2.rectangle(mask, (10, 10), (60, 40), 255, -1)
    gray[10:41, 10:61] = 40  # real dark ink
    cv2.rectangle(mask, (100, 10), (150, 40), 255, -1)
    gray[10:41, 100:151] = 215  # faint bleed-through
    cleaned = hysteresis_filter(mask, gray)
    assert cleaned[25, 30] == 255
    assert cleaned[25, 120] == 0


def _peaky(text: str, frames_per_char: int = 3) -> np.ndarray:
    seq = []
    for ch in text:
        seq += [CHAR_TO_INDEX[ch]] + [BLANK] * (frames_per_char - 1)
    probs = np.full((len(seq), NUM_CLASSES), 1e-4)
    for t, k in enumerate(seq):
        probs[t, k] = 1.0
    probs /= probs.sum(axis=1, keepdims=True)
    return np.log(probs)


def test_greedy_and_forced_alignment_agree():
    lp = _peaky("hello")
    decoded = greedy_decode(lp)
    assert decoded.text == "hello"  # blanks separate the double l
    spans = forced_align(_peaky("helo"), "helo")
    assert spans is not None and [s.char for s in spans] == list("helo")
    bounds = char_boundaries(spans, lp.shape[0])
    assert bounds[0][0] == 0 and all(a < b for a, b in bounds)


def test_lexicon_prefers_dictionary_word_supported_by_ink():
    lexicon = Lexicon(["network", "networks", "net", "work"])
    assert "network" in lexicon
    assert lexicon.candidates("netwrk")[0] == "network"
    log_probs = torch.from_numpy(_peaky("network")).float()
    match = match_word(log_probs, "network", lexicon)
    assert match.text == "network" and match.in_lexicon


def test_text_helpers():
    assert split_punct("(hello),") == ("(", "hello", "),")
    assert apply_case("hello", "Helo") == "Hello"
    assert apply_case("tcp", "TCP") == "TCP"
    assert normalize_label("it’s — ok") == "it's - ok"
    assert edit_distance("kitten", "sitting") == 3


def test_model_shapes_and_geometry():
    ink = np.zeros((60, 200), dtype=np.uint8)
    ink[10:50, 20:180] = 255
    image, geometry = normalize_with_geometry(ink)
    assert image.shape[0] == INPUT_HEIGHT
    assert abs(frames_to_crop_x(1, geometry) - (20 + (4 - 4) / geometry["sx"])) < 1e-6
    model = CRNN()
    x = torch.zeros(2, 1, INPUT_HEIGHT, 128)
    out = model(x)
    assert out.shape == (32, 2, NUM_CLASSES)
    assert output_lengths(torch.tensor([128, 64])).tolist() == [32, 16]


def test_dataset_folder_and_sync(client, sample_pdf):
    from app.context import get_context
    from app.services.training_service import sync_dataset_folder

    created = client.post("/api/profiles", json={"name": "Folder Test"}).json()
    ctx = get_context()
    profile = ctx.store.get_profile(created["id"])
    folder = ctx.storage.dataset_folder(profile["dataset_folder"])
    assert folder.exists() and folder.is_relative_to(ctx.storage.dataset_root)

    with open(sample_pdf, "rb") as handle:
        response = client.post(
            f"/api/profiles/{created['id']}/documents",
            files=[("files", ("my notes.pdf", handle, "application/pdf"))],
        )
    assert response.status_code == 201, response.text
    assert (folder / "my notes.pdf").exists()
    assert response.json()["job"] is None  # auto-train disabled in tests

    (folder / "copied.pdf").write_bytes(sample_pdf.read_bytes())
    added = sync_dataset_folder(ctx, created["id"])
    assert [doc["original_filename"] for doc in added] == ["copied.pdf"]
    assert sync_dataset_folder(ctx, created["id"]) == []

    document = added[0]
    client.delete(f"/api/profiles/{created['id']}/documents/{document['id']}")
    assert not (folder / "copied.pdf").exists()


def test_model_endpoints_require_training(client):
    created = client.post("/api/profiles", json={"name": "Untrained"}).json()
    response = client.get(f"/api/profiles/{created['id']}/model")
    assert response.status_code == 404


def test_tall_graphics_do_not_merge_lines():
    mask = _page_with_lines()
    cv2.line(mask, (20, 20), (20, mask.shape[0] - 20), 255, 4)  # margin rule
    lines, _map, _th = analyze_layout(mask)
    assert len(lines) == 3


def test_user_line_box_forces_one_line():
    mask = _page_with_lines()
    # A box covering the first two lines' left halves becomes a single line.
    lines, _map, _th = analyze_layout(mask, forced_lines=[[30, 20, 300, 230]])
    forced = [line for line in lines if line["user_box"]]
    assert len(forced) == 1
    assert len(lines) == 4  # forced + rest of line 1 + rest of line 2 + line 3
