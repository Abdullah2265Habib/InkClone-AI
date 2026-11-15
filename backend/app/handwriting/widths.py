"""Approximate character advance widths (in x-height units).

Used only to propose character boundaries inside a *labelled* word and to
predict word widths when aligning OCR tokens to detected word boxes. These are
generic Latin proportions, not claims about the writer's hand.
"""

from __future__ import annotations

WIDTHS: dict[str, float] = {
    "i": 0.30, "l": 0.32, "j": 0.36, "t": 0.42, "f": 0.46, "r": 0.50,
    "I": 0.36, "J": 0.42, "1": 0.44, "!": 0.32, "'": 0.22, "’": 0.22,
    "m": 1.15, "w": 1.05, "M": 1.20, "W": 1.18, "N": 0.95, "H": 0.95,
    "u": 0.62, "n": 0.62, "o": 0.62, "a": 0.60, "c": 0.56, "e": 0.58,
    "s": 0.52, "z": 0.54, "x": 0.58, "v": 0.58, "y": 0.60, "k": 0.60,
    "h": 0.64, "b": 0.64, "d": 0.64, "g": 0.62, "q": 0.62, "p": 0.64,
    "A": 0.78, "B": 0.72, "C": 0.72, "D": 0.78, "E": 0.66, "F": 0.64,
    "G": 0.80, "K": 0.76, "L": 0.62, "O": 0.82, "P": 0.70, "Q": 0.82,
    "R": 0.74, "S": 0.66, "T": 0.68, "U": 0.78, "V": 0.76, "X": 0.74,
    "Y": 0.72, "Z": 0.66,
    "0": 0.62, "2": 0.60, "3": 0.60, "4": 0.64, "5": 0.60, "6": 0.62,
    "7": 0.58, "8": 0.64, "9": 0.62,
    ".": 0.24, ",": 0.24, ";": 0.26, ":": 0.24, "?": 0.52, '"': 0.40,
    "-": 0.40, "–": 0.60, "(": 0.36, ")": 0.36, "&": 0.72, "/": 0.42,
    "@": 0.96, "+": 0.56, "=": 0.56, "%": 0.80, "#": 0.70, "$": 0.66,
}


def char_width_prior(char: str) -> float:
    """Return a relative advance width for a character."""
    if char in WIDTHS:
        return WIDTHS[char]
    if char.isspace():
        return 0.55
    if char.isupper():
        return 0.75
    if char.isdigit():
        return 0.62
    return 0.58


def word_width_prior(word: str) -> float:
    """Approximate word width in x-height units (excluding inter-word space)."""
    return sum(char_width_prior(ch) for ch in word)
