"""Character vocabulary for the recognizer (index 0 is the CTC blank)."""

from __future__ import annotations

CHARS = (
    " "
    "abcdefghijklmnopqrstuvwxyz"
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    "0123456789"
    ".,;:!?'\"-()&/@+%=*<>[]#$_"
)
BLANK = 0
CHAR_TO_INDEX = {ch: i + 1 for i, ch in enumerate(CHARS)}
NUM_CLASSES = len(CHARS) + 1

# Characters that look the same in handwriting regardless of case. Used only
# for reporting a case-insensitive accuracy next to the strict one.
CASE_AMBIGUOUS = set("cosuvwxzCOSUVWXZ")


def encode(text: str) -> list[int]:
    return [CHAR_TO_INDEX[ch] for ch in text if ch in CHAR_TO_INDEX]


def decode_indices(indices: list[int]) -> str:
    return "".join(CHARS[i - 1] for i in indices if 0 < i <= len(CHARS))


def normalize_label(text: str) -> str:
    """Map typographic variants to the charset and drop unsupported chars."""
    replacements = {
        "‘": "'",
        "’": "'",
        "“": '"',
        "”": '"',
        "–": "-",
        "—": "-",
        " ": " ",
    }
    out = "".join(replacements.get(ch, ch) for ch in text)
    out = " ".join(out.split())
    return "".join(ch for ch in out if ch in CHAR_TO_INDEX)
