"""Compose training words from the writer's own alphabet-sheet glyphs.

A lone glyph normalized to the model's input height loses everything that
tells characters apart by *size and position*: ``o``/``O``, ``c``/``C``,
``.``/``o``, ``,``/``'``, ``-``/``_``. Training on lone glyphs therefore
transfers poorly to words. Here glyphs keep their scan size and are placed on
a shared baseline by character class (x-height letters, ascenders,
descenders, capitals, raised and centred marks), then joined into words and
symbol strings. The model sees thousands of exactly-labelled "words" in the
writer's own hand before it ever has to read their pages.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

import cv2
import numpy as np

from app.ml.charset import CHAR_TO_INDEX
from app.ml.images import normalize_ink

X_ONLY = set("acemnorsuvwxz")
ASCENDERS = set("bdhklt")
DESCENDERS = set("gpqy")
RAISED = set("'\"*")
CENTRED = set("-=+<>~")
BRACKETS = set("()[]{}")


@dataclass(frozen=True)
class WriterMetrics:
    """Vertical metrics of the writer's hand, in scan pixels."""

    x_height: float
    cap_height: float
    ascender: float
    descender: float  # depth below the baseline

    @classmethod
    def from_glyphs(cls, glyphs: list[tuple[str, np.ndarray]]) -> WriterMetrics:
        def median_height(chars: set[str]) -> float | None:
            values = [ink.shape[0] for char, ink in glyphs if char in chars]
            return float(np.median(values)) if values else None

        x_height = median_height(X_ONLY)
        cap = median_height(set("ABCDEFGHIKLMNOPRSTUVWXYZ0123456789"))
        if x_height is None:
            x_height = 0.6 * cap if cap else float(
                np.median([ink.shape[0] for _c, ink in glyphs]) if glyphs else 20.0
            )
        cap = cap or 1.6 * x_height
        ascender = median_height(ASCENDERS) or max(cap, 1.6 * x_height)
        tails = median_height(DESCENDERS)
        descender = max(0.3 * x_height, tails - x_height) if tails else 0.6 * x_height
        return cls(
            x_height=max(4.0, x_height),
            cap_height=max(4.0, cap),
            ascender=max(4.0, ascender),
            descender=descender,
        )


def glyph_top(char: str, height: float, m: WriterMetrics) -> float:
    """Top edge of a glyph relative to the baseline (negative = above it)."""
    xh = m.x_height
    if char in DESCENDERS and height > 1.15 * xh:
        return -xh
    if char == "j":
        return m.descender - height
    if char == "f" and height > 1.25 * m.ascender:
        return -m.ascender  # an f that descends
    if char == ",":
        return -0.35 * height
    if char == ";":
        return 0.25 * xh - height
    if char in RAISED:
        return -m.cap_height
    if char in CENTRED:
        return -0.5 * xh - height / 2
    if char == "_":
        return 0.12 * xh
    if char in BRACKETS:
        centre = (-m.cap_height + 0.6 * m.descender) / 2
        return centre - height / 2
    if char == "$":
        return -m.cap_height / 2 - height / 2
    if char == "/":
        return 0.15 * xh - height
    return -height  # sits on the baseline


def baseline_offset(char: str, height: float, m: WriterMetrics) -> float:
    """Distance from a glyph's top edge down to the baseline."""
    return -glyph_top(char, height, m)


_EXTRA_TEMPLATES = [
    "#{n}",
    "${n}",
    "{n}%",
    "{n}+{n}",
    "{a}={n}",
    "{w}*",
    "<{w}>",
    "[{n}]",
    "[{a}]",
    "{w}_{w}",
    "{a}@{w}",
    "{w}&{w}",
    "{w}/{w}",
    "{w};",
    "{w}!",
    "{w}?",
    "'{w}'",
]


class GlyphComposer:
    """Builds normalized word images (uint8 [40, W]) from verified glyphs."""

    def __init__(self, glyphs: list[tuple[str, np.ndarray]], seed: int = 0) -> None:
        by_char: dict[str, list[np.ndarray]] = {}
        for char, ink in glyphs:
            if len(char) != 1 or char not in CHAR_TO_INDEX or char == " ":
                continue
            if ink is None or ink.ndim != 2 or not ink.any():
                continue
            by_char.setdefault(char, []).append(ink)
        self.by_char = by_char
        self.chars = "".join(sorted(by_char))
        self.metrics = WriterMetrics.from_glyphs(
            [(char, ink) for char, inks in by_char.items() for ink in inks]
        )
        self.rng = random.Random(seed)
        self._words = None
        letters = sum(1 for c in self.chars if c.isalpha())
        self.usable = letters >= 10

    # ----------------------------------------------------------------- text
    def _text_source(self):
        if self._words is None:
            from app.ml.synth import SyntheticWords

            self._words = SyntheticWords(self.rng.randint(0, 2**31 - 1))
        return self._words

    def _covered(self, text: str) -> bool:
        return bool(text) and all(ch == " " or ch in self.by_char for ch in text)

    def _fill(self, template: str) -> str:
        return self._text_source()._fill(template)

    def text(self) -> str:
        source = self._text_source()
        for _ in range(12):
            r = self.rng.random()
            if r < 0.72:
                candidate = source.text()
            elif r < 0.84:
                candidate = self._fill(self.rng.choice(_EXTRA_TEMPLATES))
            else:
                # Random strings give rare letters, capitals and marks as
                # much practice as common ones.
                length = self.rng.randint(1, 6)
                candidate = "".join(self.rng.choice(self.chars) for _ in range(length))
            if self._covered(candidate):
                return candidate
        length = self.rng.randint(1, 6)
        return "".join(self.rng.choice(self.chars) for _ in range(length))

    # --------------------------------------------------------------- render
    def render(self, text: str) -> np.ndarray | None:
        m = self.metrics
        rng = self.rng
        xh = m.x_height
        word_scale = rng.uniform(0.9, 1.1)
        placed: list[tuple[np.ndarray, float, float]] = []  # ink, x, top
        x = 0.0
        prev = ""
        for ch in text:
            if ch == " ":
                x += rng.uniform(0.9, 1.5) * xh * word_scale
                prev = " "
                continue
            ink = rng.choice(self.by_char[ch])
            scale = word_scale * rng.uniform(0.94, 1.06)
            h = max(1, int(round(ink.shape[0] * scale)))
            w = max(1, int(round(ink.shape[1] * scale)))
            if (h, w) != ink.shape:
                ink = cv2.resize(ink, (w, h), interpolation=cv2.INTER_AREA)
                ink = np.where(ink > 96, 255, 0).astype(np.uint8)
            scaled_metrics = WriterMetrics(
                m.x_height * scale, m.cap_height * scale, m.ascender * scale, m.descender * scale
            )
            top = glyph_top(ch, h, scaled_metrics) + rng.gauss(0.0, 0.04 * xh)
            if prev and prev != " ":
                # Letters in a word nearly touch; marks keep a little room.
                tight = prev.isalnum() and ch.isalnum()
                gap = rng.uniform(-0.06, 0.18) if tight else rng.uniform(0.05, 0.3)
                x += gap * xh * word_scale
            placed.append((ink, x, top))
            x += w
            prev = ch
        if not placed:
            return None
        min_top = min(top for _ink, _x, top in placed)
        max_bottom = max(top + ink.shape[0] for ink, _x, top in placed)
        pad = 4
        canvas_h = int(np.ceil(max_bottom - min_top)) + 2 * pad
        canvas_w = int(np.ceil(x)) + 2 * pad + 2
        canvas = np.zeros((canvas_h, canvas_w), dtype=np.uint8)
        for ink, gx, top in placed:
            y0 = int(round(top - min_top)) + pad
            x0 = max(0, int(round(gx)) + pad)
            h, w = ink.shape
            region = canvas[y0 : y0 + h, x0 : x0 + w]
            np.maximum(region, ink[: region.shape[0], : region.shape[1]], out=region)
        # Writers vary their slant from word to word.
        shear = rng.uniform(-0.12, 0.12)
        if abs(shear) > 0.02:
            h, w = canvas.shape
            extra = int(abs(shear) * h) + 1
            matrix = np.array([[1, shear, extra - shear * h / 2], [0, 1, 0]], dtype=np.float32)
            canvas = cv2.warpAffine(canvas, matrix, (w + 2 * extra, h), borderValue=0)
        image = normalize_ink(canvas)
        if image is None:
            return None
        return (image * 255).astype(np.uint8)

    def sample(self) -> tuple[np.ndarray, str] | None:
        for _ in range(4):
            text = self.text()
            image = self.render(text)
            if image is not None:
                return image, text
        return None

    def generate(self, count: int) -> list[tuple[np.ndarray, str]]:
        out: list[tuple[np.ndarray, str]] = []
        if not self.usable:
            return out
        for _ in range(count):
            item = self.sample()
            if item is not None:
                out.append(item)
        return out
