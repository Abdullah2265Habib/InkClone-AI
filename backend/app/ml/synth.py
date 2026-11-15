"""Synthetic handwriting word images for recognizer pre-training.

The writer's hand resembles *Palace Script* with much less italic slant, so
Palace Script is the primary font. Each render is:

1. drawn letter by letter with jittered spacing/baseline (the writer's
   letters are only partly joined),
2. sheared to remove most of the font's italic slant,
3. optionally thinned to a skeleton and re-inked with a round pen of random
   width (turning calligraphic thick/thin strokes into ballpoint strokes),
4. elastically warped, then normalized exactly like a real word crop.

Other installed handwriting fonts are mixed in with lower weight so the model
also handles the writer's print-like words (e.g. acronyms). When no TrueType
fonts are available (e.g. a bare Linux box), OpenCV's Hershey fonts are used.
"""

from __future__ import annotations

import os
import random
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from app.ml.charset import CHAR_TO_INDEX
from app.ml.images import normalize_ink

RESOURCES = Path(__file__).resolve().parent / "resources"

# (file name, weight, kind). kind "palace" gets strong de-slanting.
FONT_CANDIDATES: list[tuple[str, float, str]] = [
    ("PALSCRI.TTF", 0.42, "palace"),
    ("segoepr.ttf", 0.06, "print"),
    ("segoeprb.ttf", 0.03, "print"),
    ("Inkfree.ttf", 0.07, "print"),
    ("comic.ttf", 0.03, "print"),
    ("mvboli.ttf", 0.03, "print"),
    ("ITCKRIST.TTF", 0.03, "print"),
    ("TEMPSITC.TTF", 0.02, "print"),
    ("BRADHITC.TTF", 0.04, "script"),
    ("segoesc.ttf", 0.05, "script"),
    ("LHANDW.TTF", 0.05, "script"),
    ("MTCORSVA.TTF", 0.03, "script"),
    ("FRSCRIPT.TTF", 0.03, "palace"),
    ("BRUSHSCI.TTF", 0.03, "palace"),
    ("PRISTINA.TTF", 0.03, "script"),
    ("VIVALDII.TTF", 0.02, "palace"),
    ("Gabriola.ttf", 0.02, "script"),
]

FONT_DIRS = [
    Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts",
    Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "Windows" / "Fonts",
    Path("/usr/share/fonts"),
    Path("/usr/local/share/fonts"),
    Path.home() / ".fonts",
    Path("/Library/Fonts"),
    Path.home() / "Library" / "Fonts",
    RESOURCES / "fonts",
]


@dataclass(frozen=True)
class FontSpec:
    path: str
    weight: float
    kind: str


@lru_cache(maxsize=1)
def discover_fonts() -> tuple[FontSpec, ...]:
    found: dict[str, Path] = {}
    for directory in FONT_DIRS:
        if not directory or not directory.exists():
            continue
        try:
            for path in directory.rglob("*"):
                if path.suffix.lower() in {".ttf", ".otf"}:
                    found.setdefault(path.name.lower(), path)
        except OSError:
            continue
    specs = [
        FontSpec(str(found[name.lower()]), weight, kind)
        for name, weight, kind in FONT_CANDIDATES
        if name.lower() in found
    ]
    return tuple(specs)


def has_palace_script() -> bool:
    return any(
        spec.kind == "palace" and "palscri" in spec.path.lower() for spec in discover_fonts()
    )


@lru_cache(maxsize=1)
def load_lexicon() -> tuple[str, ...]:
    path = RESOURCES / "english_words.txt"
    words = [w.strip() for w in path.read_text(encoding="utf-8").splitlines() if w.strip()]
    return tuple(words)


_SYMBOL_TEMPLATES = [
    "{n}",
    "{n}.",
    "({n})",
    "{n}%",
    "{d}.{d2}",
    "{A}{A}{A}",
    "{A}{A}{A}-{d}{A}",
    "{d}{d}{A}-{d}{d}{d}{d}",
    "{a}{d}",
    "{A}({a})",
    "O({a}^{d})",
    "{A}_{a}",
    "{a}={n}",
    "{n}/{n}",
    "Q{d}:",
    "{a})",
    "({a})",
    "{A}{A}{A}s",
    "{w}:",
    "{w},",
    "{w}.",
    "({w})",
    '"{w}"',
    "{w}'s",
    "{w}-{w}",
    "{W}:",
]


class SyntheticWords:
    """Generator of (image, label) pairs. Not thread-safe; one per worker."""

    def __init__(self, seed: int = 0, extra_vocabulary: list[str] | None = None) -> None:
        from PIL import ImageFont  # local import keeps module import light

        self.rng = random.Random(seed)
        self.np_rng = np.random.default_rng(seed)
        self.fonts = list(discover_fonts())
        self._ImageFont = ImageFont
        self._font_cache: dict[tuple[str, int], object] = {}
        self.lexicon = load_lexicon()
        self.extra = [w for w in (extra_vocabulary or []) if 0 < len(w) <= 24]
        self.weights = [spec.weight for spec in self.fonts]

    # ----------------------------------------------------------------- text
    def _word(self) -> str:
        if self.extra and self.rng.random() < 0.25:
            return self.rng.choice(self.extra)
        # Zipf-like bias toward common words, but keep the long tail.
        n = len(self.lexicon)
        idx = int(n * (self.rng.random() ** 2.2))
        return self.lexicon[min(idx, n - 1)]

    def _case(self, word: str) -> str:
        r = self.rng.random()
        if r < 0.68:
            return word
        if r < 0.92:
            return word[:1].upper() + word[1:]
        return word.upper()

    def text(self) -> str:
        r = self.rng.random()
        if r < 0.55:
            return self._case(self._word())
        if r < 0.65:
            return f"{self._case(self._word())} {self._word()}"
        if r < 0.80:
            template = self.rng.choice(_SYMBOL_TEMPLATES)
            return self._fill(template)
        if r < 0.90:
            # Random strings guarantee coverage of rare letters/capitals.
            pool = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
            length = self.rng.randint(1, 7)
            return "".join(self.rng.choice(pool) for _ in range(length))
        punct = self.rng.choice([",", ".", ":", ";", "?", "!", ")", "-"])
        return self._case(self._word()) + punct

    def _fill(self, template: str) -> str:
        out = template
        while "{" in out:
            start = out.index("{")
            end = out.index("}", start)
            key = out[start + 1 : end]
            value = {
                "n": lambda: str(
                    self.rng.choice([self.rng.randint(0, 9), self.rng.randint(10, 999)])
                ),
                "d": lambda: str(self.rng.randint(0, 9)),
                "d2": lambda: str(self.rng.randint(0, 99)),
                "a": lambda: self.rng.choice("abcdefghijklmnopqrstuvwxyz"),
                "A": lambda: self.rng.choice("ABCDEFGHIJKLMNOPQRSTUVWXYZ"),
                "w": lambda: self._word(),
                "W": lambda: self._word().capitalize(),
            }[key]()
            out = out[:start] + value + out[end + 1 :]
        return "".join(ch for ch in out if ch in CHAR_TO_INDEX and ch != "^") or "a"

    # -------------------------------------------------------------- render
    def _font(self, path: str, size: int):
        key = (path, size)
        font = self._font_cache.get(key)
        if font is None:
            font = self._ImageFont.truetype(path, size)
            self._font_cache[key] = font
        return font

    def _render_ttf(self, text: str, spec: FontSpec) -> np.ndarray:
        from PIL import Image, ImageDraw

        size = self.rng.randint(54, 74)
        font = self._font(spec.path, size)
        width = int(size * (1.2 + 0.9 * len(text))) + 40
        height = int(size * 2.4)
        image = Image.new("L", (width, height), 0)
        draw = ImageDraw.Draw(image)
        baseline_y = int(size * 1.5)
        x = 20.0
        joined = spec.kind in {"palace", "script"} and self.rng.random() < 0.35
        if joined:
            draw.text((x, baseline_y), text, font=font, fill=255, anchor="ls")
        else:
            spacing_bias = self.rng.uniform(-0.02, 0.16) * size
            for ch in text:
                dy = self.rng.gauss(0, 0.025 * size)
                draw.text((x, baseline_y + dy), ch, font=font, fill=255, anchor="ls")
                advance = font.getlength(ch)
                x += advance + spacing_bias + self.rng.gauss(0, 0.03 * size)
        ink = np.asarray(image, dtype=np.uint8)
        # Remove italics: Palace Script leans ~25-30°, the writer much less.
        if spec.kind == "palace":
            shear = self.rng.uniform(-0.55, -0.20)
        else:
            shear = self.rng.uniform(-0.12, 0.14)
        shear += self.rng.gauss(0, 0.04)
        return _shear(ink, shear, baseline_y)

    def _render_hershey(self, text: str) -> np.ndarray:
        fonts = [
            cv2.FONT_HERSHEY_SCRIPT_SIMPLEX,
            cv2.FONT_HERSHEY_SCRIPT_COMPLEX,
            cv2.FONT_HERSHEY_SIMPLEX,
            cv2.FONT_HERSHEY_COMPLEX,
        ]
        font = self.rng.choice(fonts)
        scale = 2.0
        thickness = self.rng.randint(2, 5)
        (tw, th), base = cv2.getTextSize(text, font, scale, thickness)
        canvas = np.zeros((th + base + 40, tw + 40), dtype=np.uint8)
        cv2.putText(canvas, text, (20, th + 20), font, scale, 255, thickness, cv2.LINE_AA)
        return _shear(canvas, self.rng.uniform(-0.15, 0.2), th + 20)

    def render(self, text: str) -> np.ndarray | None:
        if self.fonts:
            spec = self.rng.choices(self.fonts, weights=self.weights, k=1)[0]
            ink = self._render_ttf(text, spec)
        else:
            ink = self._render_hershey(text)
        ink = (ink > 110).astype(np.uint8) * 255
        if not ink.any():
            return None
        ink = self._pen(ink)
        ink = self._warp(ink)
        if self.rng.random() < 0.25:
            ink = _add_specks(ink, self.np_rng)
        return normalize_ink(ink, pad_x=self.rng.randint(2, 6), pad_y=self.rng.randint(1, 4))

    def _pen(self, ink: np.ndarray) -> np.ndarray:
        """Re-ink strokes with a round ballpoint-like pen."""
        crop_h = max(1, int(np.count_nonzero(ink.any(axis=1))))
        if self.rng.random() < 0.75:
            from skimage.morphology import skeletonize

            skeleton = skeletonize(ink > 0).astype(np.uint8) * 255
            radius = max(1, int(round(crop_h * self.rng.uniform(0.012, 0.030))))
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
            return cv2.dilate(skeleton, kernel)
        radius = self.rng.choice([0, 0, 1, 1, 2])
        if radius:
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
            return cv2.dilate(ink, kernel)
        return ink

    def _warp(self, ink: np.ndarray) -> np.ndarray:
        h, w = ink.shape
        # Smooth random displacement field (elastic distortion).
        alpha = self.rng.uniform(0.0, 0.035) * h
        if alpha > 0.5:
            gh, gw = max(2, h // 24), max(2, w // 24)
            dx = cv2.resize(self.np_rng.normal(0, 1, (gh, gw)).astype(np.float32), (w, h))
            dy = cv2.resize(self.np_rng.normal(0, 1, (gh, gw)).astype(np.float32), (w, h))
            gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
            ink = cv2.remap(ink, gx + alpha * dx, gy + alpha * dy, cv2.INTER_LINEAR, borderValue=0)
        # Small rotation and horizontal stretch.
        angle = self.rng.gauss(0, 1.5)
        sx = self.rng.uniform(0.82, 1.18)
        matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        matrix[0, :] *= sx
        out_w = int(w * sx) + 4
        return cv2.warpAffine(ink, matrix, (out_w, h), flags=cv2.INTER_LINEAR, borderValue=0)

    def sample(self) -> tuple[np.ndarray, str]:
        for _ in range(8):
            text = self.text().strip()
            if not text:
                continue
            image = self.render(text)
            if image is not None:
                return image, text
        image = self.render("a")
        assert image is not None
        return image, "a"


def _shear(ink: np.ndarray, k: float, baseline_y: float) -> np.ndarray:
    h, w = ink.shape
    pad = int(abs(k) * h) + 2
    matrix = np.array([[1.0, k, pad - k * baseline_y], [0.0, 1.0, 0.0]], dtype=np.float64)
    return cv2.warpAffine(ink, matrix, (w + 2 * pad, h), flags=cv2.INTER_LINEAR, borderValue=0)


def _add_specks(ink: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    out = ink.copy()
    h, w = out.shape
    ys, xs = np.nonzero(out)
    if len(xs) == 0:
        return out
    y0, y1, x0, x1 = int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())
    for _ in range(int(rng.integers(1, 4))):
        # Keep specks inside the word box so they never change its scale.
        y, x = int(rng.integers(y0, y1 + 1)), int(rng.integers(x0, x1 + 1))
        r = int(rng.integers(1, 3))
        cv2.circle(out, (x, y), r, 255, -1)
    return out
