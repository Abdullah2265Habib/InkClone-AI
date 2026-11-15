"""OCR token to word-box alignment."""

from __future__ import annotations

from app.handwriting.builder import align_line_text


def _box(x: int, y: int, w: int, h: int) -> dict:
    return {"bbox": [x, y, w, h], "text": "", "confidence": 0.0, "source": "none"}


def test_equal_token_and_box_counts() -> None:
    words = [_box(0, 0, 60, 20), _box(80, 0, 60, 20)]
    assignments = align_line_text("hello world", words, 20.0)
    assert [item["token"] for item in assignments] == ["hello", "world"]
    assert [item["indices"] for item in assignments] == [[0], [1]]
    assert assignments[0]["prev"] == ""
    assert assignments[0]["next"] == "world"
    assert assignments[1]["next"] == ""


def test_hopeless_alignment_returns_nothing() -> None:
    words = [_box(0, 0, 40, 20)]
    assignments = align_line_text("one two three four five six", words, 20.0)
    assert assignments == []


def test_empty_inputs_return_nothing() -> None:
    assert align_line_text("", [_box(0, 0, 10, 10)], 20.0) == []
    assert align_line_text("hello", [], 20.0) == []


def test_extra_boxes_can_be_skipped() -> None:
    words = [
        _box(0, 0, 60, 20),
        _box(70, 0, 10, 20),
        _box(90, 0, 60, 20),
    ]
    assignments = align_line_text("hello world", words, 20.0)
    assert [item["token"] for item in assignments] == ["hello", "world"]
    assert sum(len(item["indices"]) for item in assignments) >= 2
