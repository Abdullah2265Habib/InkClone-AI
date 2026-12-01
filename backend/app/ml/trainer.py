"""Train a personal handwriting recognizer from scratch for one profile.

Pipeline
--------
1. **Collect** every detected word image from the profile's included pages.
2. **Letters first** – when the writer uploaded an alphabet sheet, the model
   first learns their own glyphs: lone letters plus thousands of words
   composed from those glyphs at their true size and baseline position
   (:mod:`app.ml.compose`).
3. **Synthetic pre-training** on Palace-Script-like renders (de-slanted,
   ballpoint-inked) plus any words the user has verified and the composed
   words.
4. **Self-training rounds** – the model reads the user's real words; a
   reading becomes a pseudo-label only when the exact CTC likelihood supports
   a dictionary word with a clear margin (or the model is very confident on a
   non-dictionary token like ``23F-3061``). The model is then fine-tuned on
   pseudo-labels + verified words + a slice of synthetic data.
5. **Evaluate** on held-out verified words (true accuracy) and report how many
   real words the model can read confidently.
6. **Publish** – the new version is written next to the old one, and the old
   version is deleted only after the new one is saved.

Everything runs on CPU. Presets trade time for accuracy.
"""

from __future__ import annotations

import json
import random
import shutil
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from app.core.logging import get_logger
from app.ml.alphabet import RealLetter
from app.ml.charset import CASE_AMBIGUOUS, CHARS, NUM_CLASSES
from app.ml.compose import GlyphComposer
from app.ml.ctc import char_boundaries, edit_distance, forced_align, greedy_decode
from app.ml.dataset import RealWord
from app.ml.device import select_device
from app.ml.images import frames_to_crop_x
from app.ml.lexicon import Lexicon, ctc_nll, match_word, split_punct
from app.ml.model import CRNN, count_parameters
from app.ml.synth import discover_fonts, has_palace_script, load_lexicon
from app.ml.train_core import (
    Sample,
    generate_synthetic,
    predict_log_probs,
    prepare_model,
    train_epochs,
)

logger = get_logger(__name__)

MODEL_FORMAT = 1

PRESETS: dict[str, dict[str, Any]] = {
    "fast": {
        "synthetic": 12000,
        "synth_epochs": 3.0,
        "rounds": 1,
        "real_epochs": 2.0,
        "composed": 4000,
        "letter_epochs": 1.0,
    },
    "balanced": {
        "synthetic": 30000,
        "synth_epochs": 3.0,
        "rounds": 2,
        "real_epochs": 3.0,
        "composed": 8000,
        "letter_epochs": 1.5,
    },
    "best": {
        "synthetic": 50000,
        "synth_epochs": 4.0,
        "rounds": 3,
        "real_epochs": 4.0,
        "composed": 14000,
        "letter_epochs": 2.0,
    },
}

Progress = Callable[[float, str], None]


class TrainingCancelledError(Exception):
    pass


@dataclass
class Prediction:
    key: str
    text: str  # lexicon-checked reading
    raw: str  # best-path reading
    confidence: float
    in_lexicon: bool
    nll_per_char: float
    margin: float
    char_ranges: list[tuple[float, float, float]]  # (x0, x1, conf) in crop pixels


def cer(pred: str, truth: str) -> float:
    return edit_distance(pred, truth) / max(1, len(truth))


def _case_fold(text: str) -> str:
    return "".join(ch.lower() if ch in CASE_AMBIGUOUS else ch for ch in text)


def _read_one(
    key: str,
    arr: np.ndarray,
    geometry: dict[str, float],
    lexicon: Lexicon,
    align: bool,
    temperature: float,
) -> Prediction:
    """Greedy read + lexicon check (+ letter alignment) of one word."""
    lp = torch.from_numpy(arr)
    greedy = greedy_decode(arr)
    soft = torch.log_softmax(lp / temperature, dim=-1)
    match = match_word(soft, greedy.text, lexicon) if greedy.text else None
    text = match.text if match else ""
    raw_nll = ctc_nll(lp, [text])[0] if text else float("inf")
    nll = (raw_nll / max(1, len(text))) if text and np.isfinite(raw_nll) else 99.0
    confidence = float(np.exp(-nll)) if text else 0.0
    ranges: list[tuple[float, float, float]] = []
    if align and text:
        spans = forced_align(arr, text)
        if spans:
            for (f0, f1), span in zip(char_boundaries(spans, arr.shape[0]), spans, strict=False):
                ranges.append(
                    (
                        round(frames_to_crop_x(f0, geometry), 1),
                        round(frames_to_crop_x(f1, geometry), 1),
                        round(span.confidence, 3),
                    )
                )
    return Prediction(
        key=key,
        text=text,
        raw=greedy.text,
        confidence=round(confidence, 4),
        in_lexicon=bool(match.in_lexicon) if match else False,
        nll_per_char=round(nll, 4),
        margin=round(match.margin, 3) if match else 0.0,
        char_ranges=ranges,
    )


# --- process pool: lexicon matching is pure Python, so use every core -------
_WORKER_LEXICON: Lexicon | None = None


def _init_reader(extra: list[str]) -> None:
    global _WORKER_LEXICON
    torch.set_num_threads(1)
    _WORKER_LEXICON = Lexicon(load_lexicon(), extra=extra)


def _read_chunk(
    items: list[tuple[str, np.ndarray, dict[str, float]]], align: bool, temperature: float
) -> list[Prediction]:
    assert _WORKER_LEXICON is not None
    return [_read_one(k, a, g, _WORKER_LEXICON, align, temperature) for k, a, g in items]


class WordReader:
    """Reads many words in parallel worker processes (falls back to serial)."""

    def __init__(self, lexicon: Lexicon, extra: list[str], workers: int = 0) -> None:
        import os
        from concurrent.futures import ProcessPoolExecutor

        self.lexicon = lexicon
        self.pool = None
        workers = workers or max(1, (os.cpu_count() or 2) - 1)
        if workers > 1:
            try:
                self.pool = ProcessPoolExecutor(
                    max_workers=workers, initializer=_init_reader, initargs=(extra,)
                )
            except Exception:  # noqa: BLE001 - platform without process support
                self.pool = None

    def close(self) -> None:
        if self.pool is not None:
            self.pool.shutdown(wait=True, cancel_futures=True)
            self.pool = None

    def __enter__(self) -> WordReader:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def read(
        self,
        items: list[tuple[str, np.ndarray, dict[str, float]]],
        *,
        align: bool,
        temperature: float,
    ) -> list[Prediction]:
        if self.pool is not None:
            try:
                size = max(32, len(items) // 64)
                chunks = [items[i : i + size] for i in range(0, len(items), size)]
                futures = [
                    self.pool.submit(_read_chunk, chunk, align, temperature) for chunk in chunks
                ]
                out: list[Prediction] = []
                for future in futures:
                    out.extend(future.result())
                return out
            except Exception:  # noqa: BLE001 - broken pool: finish serially
                logger.warning("parallel word reading failed; continuing on one core")
                self.close()
        return [_read_one(k, a, g, self.lexicon, align, temperature) for k, a, g in items]


def decode_words(
    model: CRNN,
    words: list[RealWord],
    lexicon: Lexicon,
    *,
    align: bool = False,
    temperature: float = 3.0,
    reader: WordReader | None = None,
    progress: Callable[[float], None] | None = None,
) -> list[Prediction]:
    """Read words. Lexicon matching uses temperature-softened probabilities
    (the model is over-confident on real ink); confidence uses the raw ones."""
    out: list[Prediction] = []
    chunk = 2048
    for start in range(0, len(words), chunk):
        batch = words[start : start + chunk]
        lps = predict_log_probs(model, [w.image for w in batch])
        items = [(w.key, lp.numpy(), w.geometry) for w, lp in zip(batch, lps, strict=False)]
        if reader is not None:
            out.extend(reader.read(items, align=align, temperature=temperature))
        else:
            out.extend(_read_one(k, a, g, lexicon, align, temperature) for k, a, g in items)
        if progress:
            progress(min(1.0, (start + len(batch)) / max(1, len(words))))
    return out


def accept_pseudo(pred: Prediction, min_conf: float) -> bool:
    """Is this reading reliable enough to train on (and to cut letters from)?"""
    if not pred.text or len(pred.text) > 24:
        return False
    if pred.in_lexicon and pred.text == pred.raw:
        return pred.confidence >= min_conf
    if pred.in_lexicon:
        # A dictionary correction of the raw reading: only small, clear fixes.
        letters = sum(ch.isalpha() for ch in pred.text)
        return (
            letters >= 4
            and edit_distance(pred.text, pred.raw) <= 1
            and pred.margin >= 1.0
            and pred.confidence >= 0.5 * min_conf
        )
    # Numbers, codes and acronyms: require a confident, unambiguous read.
    # A lone letter is too ambiguous to self-label (is it "a", "Q" or "9"?).
    if len(pred.text) == 1 and not pred.text.isdigit():
        return False
    return pred.confidence >= max(min_conf, 0.9) and pred.text == pred.raw


def teacher_agrees(label: str, pred: Prediction, lexicon: Lexicon) -> bool:
    """Cross-check a TrOCR word label against the personal model's reading."""
    if not label or len(label) > 24:
        return False
    _lead, core, _trail = split_punct(label)
    plausible = (
        core.lower() in lexicon
        or (core.isupper() and 2 <= len(core) <= 6)
        or any(ch.isdigit() for ch in core)
    )
    if not plausible:
        return False
    readings = {pred.raw, pred.text}
    budget = max(1, int(0.45 * len(label)))
    return any(edit_distance(_case_fold(r), _case_fold(label)) <= budget for r in readings)


def evaluate(preds: list[Prediction], truths: list[str]) -> dict[str, Any]:
    if not truths:
        return {"count": 0}
    exact = sum(p.text == t for p, t in zip(preds, truths, strict=False))
    exact_ci = sum(_case_fold(p.text) == _case_fold(t) for p, t in zip(preds, truths, strict=False))
    char_errors = sum(edit_distance(p.text, t) for p, t in zip(preds, truths, strict=False))
    chars = sum(len(t) for t in truths)
    return {
        "count": len(truths),
        "word_accuracy": round(exact / len(truths), 4),
        "word_accuracy_case_insensitive": round(exact_ci / len(truths), 4),
        "character_accuracy": round(max(0.0, 1 - char_errors / max(1, chars)), 4),
    }


def _synthetic_eval(model: CRNN, samples: list[Sample]) -> float:
    lps = predict_log_probs(model, [s.image for s in samples])
    hits = sum(
        greedy_decode(lp.numpy()).text == s.label for lp, s in zip(lps, samples, strict=False)
    )
    return round(hits / max(1, len(samples)), 4)


def train_personal_model(
    *,
    words: list[RealWord],
    out_dir: Path,
    preset: str = "balanced",
    min_pseudo_confidence: float = 0.8,
    threads: int = 0,
    device: str = "auto",
    seed: int = 1234,
    progress: Progress | None = None,
    should_stop: Callable[[], bool] | None = None,
    letters: list[RealLetter] | None = None,
) -> dict[str, Any]:
    """Train from scratch and write ``model.pt``, ``metrics.json`` and
    ``predictions.json`` into ``out_dir``. Returns the metrics dict.

    ``letters`` are verified single-character images from the alphabet sheet.
    They are the writer's own glyphs with an exact label, so they receive a
    high loss weight and are repeated in every training mix: whole-word
    self-training cannot reliably supervise rare or short letters on its own.
    """
    cfg = PRESETS.get(preset, PRESETS["balanced"])
    started = time.perf_counter()
    report = progress or (lambda _p, _s: None)
    compute = select_device(device, threads)
    report(0.01, f"Training on {compute.name}")
    torch.manual_seed(seed)
    rng = random.Random(seed)

    def check_stop() -> None:
        if should_stop and should_stop():
            raise TrainingCancelledError()

    letter_samples = [
        Sample(item.image, item.char, weight=max(1.0, float(item.weight)), source="verified")
        for item in (letters or [])
        if item.char and item.image is not None
    ]
    # Words built from the writer's own glyphs (exact labels, true letter
    # sizes). This is what lets letter knowledge carry over to whole words.
    composed: list[Sample] = []
    letter_inks = [(item.char, item.ink) for item in (letters or []) if item.ink is not None]
    if letter_inks:
        report(0.01, "Composing practice words from your letters")
        composer = GlyphComposer(letter_inks, seed=seed + 5)
        composed = [
            Sample(image, label, weight=1.5, source="composed")
            for image, label in composer.generate(int(cfg["composed"]))
        ]

    # --- labels -----------------------------------------------------------
    verified = [w for w in words if w.label_source == "manual" and w.label]
    rng.shuffle(verified)
    n_test = int(round(len(verified) * 0.25)) if len(verified) >= 12 else 0
    test_words = verified[:n_test]
    train_verified = verified[n_test:]
    test_keys = {w.key for w in test_words}
    vocab = sorted({w.label for w in verified if w.label.isalpha()})
    lexicon = Lexicon(load_lexicon(), extra=[v.lower() for v in vocab])

    # --- synthetic pre-training --------------------------------------------
    report(0.02, "Rendering Palace-Script-style training words")
    synthetic = generate_synthetic(
        int(cfg["synthetic"]),
        seed=seed,
        extra_vocabulary=vocab,
        progress=lambda f: report(0.02 + 0.08 * f, "Rendering Palace-Script-style training words"),
    )
    synth_val = generate_synthetic(400, seed=seed + 77, workers=1)
    check_stop()

    model = prepare_model(CRNN(), compute)
    verified_samples = [
        Sample(w.image, w.label, weight=3.0, source="verified") for w in train_verified
    ]
    # Keep the writer's alphabet glyphs a stable share of each epoch instead of
    # letting tens of thousands of synthetic words drown the real letters.
    letter_repeats = (
        max(3, min(24, len(synthetic) // (12 * len(letter_samples))))
        if letter_samples
        else 0
    )
    stage_start = 0.10
    if letter_samples or composed:
        # Letters first: the writer's own characters, alone and composed into
        # words, before the model sees any font or any of their pages.
        letter_span = 0.08
        report(
            stage_start,
            f"Learning your {len(letter_samples)} letters and symbols "
            f"({len(composed)} practice words)",
        )
        train_epochs(
            model,
            composed + letter_samples * 2,
            epochs=float(cfg["letter_epochs"]),
            lr=2e-3,
            seed=seed + 11,
            progress=lambda f, s: report(
                stage_start + letter_span * f, f"Learning your letters: {s}"
            ),
            should_stop=should_stop,
        )
        check_stop()
        stage_start += letter_span
    stage_span = 0.50 - stage_start
    if letter_samples:
        report(stage_start, "Learning letter shapes (your letters + synthetic words)")
    else:
        report(stage_start, "Learning letter shapes (synthetic pre-training)")
    train_epochs(
        model,
        synthetic + composed + verified_samples * 3 + letter_samples * letter_repeats,
        epochs=float(cfg["synth_epochs"]),
        lr=2e-3,
        seed=seed,
        progress=lambda f, s: report(stage_start + stage_span * f, f"Pre-training: {s}"),
        should_stop=should_stop,
    )
    check_stop()
    synth_acc_pre = _synthetic_eval(model, synth_val)

    reader = WordReader(lexicon, [v.lower() for v in vocab])
    try:
        # --- self-training on the writer's own pages ----------------------------
        rounds = int(cfg["rounds"])
        pool = [w for w in words if w.key not in test_keys]
        pseudo_counts: list[int] = []
        teacher_counts: list[int] = []
        base = 0.50
        per_round = 0.38 / max(1, rounds)
        for r in range(rounds):
            check_stop()
            label = f"Reading your pages (round {r + 1}/{rounds})"
            preds = decode_words(
                model,
                pool,
                lexicon,
                reader=reader,
                progress=lambda f, label=label, r=r: report(
                    base + per_round * r + 0.25 * per_round * f, label
                ),
            )
            pseudo: list[Sample] = []
            teacher_used = 0
            for word, pred in zip(pool, preds, strict=False):
                if word.label_source == "manual":
                    continue
                if word.label_source == "ocr" and teacher_agrees(word.label, pred, lexicon):
                    # Two independent readers roughly agree: trust the teacher's
                    # full transcription (it fixes the personal model's errors).
                    teacher_used += 1
                    pseudo.append(Sample(word.image, word.label, weight=1.0, source="pseudo"))
                elif accept_pseudo(pred, min_pseudo_confidence):
                    weight = 0.5 + 0.5 * pred.confidence
                    pseudo.append(Sample(word.image, pred.text, weight=weight, source="pseudo"))
            pseudo_counts.append(len(pseudo))
            teacher_counts.append(teacher_used)
            check_stop()
            synth_slice = rng.sample(synthetic, min(len(synthetic), max(4000, len(pseudo))))
            composed_slice = rng.sample(
                composed, min(len(composed), max(2000, len(pseudo) // 2))
            )
            mix = pseudo + verified_samples * 3 + letter_samples * 3 + synth_slice + composed_slice
            train_epochs(
                model,
                mix,
                epochs=float(cfg["real_epochs"]),
                lr=8e-4,
                seed=seed + r + 1,
                progress=lambda f, s, r=r: report(
                    base + per_round * r + per_round * (0.25 + 0.75 * f),
                    f"Adapting to your handwriting (round {r + 1}/{rounds}): {s}",
                ),
                should_stop=should_stop,
            )

        # --- final read of every word (with letter alignment) -------------------
        check_stop()
        report(0.89, "Checking every word with the new model")
        final = decode_words(
            model,
            words,
            lexicon,
            reader=reader,
            align=True,
            progress=lambda f: report(0.89 + 0.07 * f, "Checking every word with the new model"),
        )
    finally:
        reader.close()

    by_key = {p.key: p for p in final}
    test_preds = [by_key[w.key] for w in test_words]
    test_metrics = evaluate(test_preds, [w.label for w in test_words])
    train_metrics = evaluate(
        [by_key[w.key] for w in train_verified], [w.label for w in train_verified]
    )
    confident = sum(1 for p in final if accept_pseudo(p, min_pseudo_confidence))
    char_hist = Counter(
        ch for p in final if accept_pseudo(p, min_pseudo_confidence) for ch in p.text
    )
    synth_acc = _synthetic_eval(model, synth_val)

    # --- write artifacts ----------------------------------------------------
    report(0.97, "Saving the new model version")
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format": MODEL_FORMAT,
            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "arch": model.arch,
            "charset": CHARS,
            "num_classes": NUM_CLASSES,
        },
        out_dir / "model.pt",
    )
    word_lookup = {w.key: w for w in words}
    predictions = []
    for p in final:
        w = word_lookup[p.key]
        predictions.append(
            {
                "key": p.key,
                "page_id": w.page_id,
                "document_id": w.document_id,
                "page_index": w.page_index,
                "line_index": w.line_index,
                "word_index": w.word_index,
                "wid": w.wid,
                "bbox": list(w.bbox),
                "baseline": w.baseline,
                "x_height": w.x_height,
                "prediction": p.text,
                "raw": p.raw,
                "confidence": p.confidence,
                "in_lexicon": p.in_lexicon,
                "margin": p.margin,
                "confident": accept_pseudo(p, min_pseudo_confidence),
                "label": w.label if w.label_source == "manual" else "",
                "label_source": w.label_source,
                "split": "test" if w.key in test_keys else "train",
                "chars": [[x0, x1, c] for x0, x1, c in p.char_ranges],
            }
        )
    (out_dir / "predictions.json").write_text(json.dumps(predictions), encoding="utf-8")
    fonts = discover_fonts()
    metrics = {
        "format": MODEL_FORMAT,
        "preset": preset,
        "trained_seconds": int(time.perf_counter() - started),
        "parameters": count_parameters(model),
        "words_total": len(words),
        "verified_words": len(verified),
        "verified_test_words": len(test_words),
        "pseudo_labels_per_round": pseudo_counts,
        "teacher_labels_per_round": teacher_counts,
        "teacher_words": sum(1 for w in words if w.label_source == "ocr"),
        "confident_words": confident,
        "confident_ratio": round(confident / max(1, len(words)), 4),
        "test": test_metrics,
        "train_verified": train_metrics,
        "synthetic_accuracy_after_pretraining": synth_acc_pre,
        "synthetic_accuracy": synth_acc,
        "letters_seen": dict(sorted(char_hist.items())),
        "alphabet_letters": len(letter_samples),
        "alphabet_characters": len({s.label for s in letter_samples}),
        "composed_words": len(composed),
        "fonts_used": [Path(f.path).name for f in fonts],
        "palace_script": has_palace_script(),
        "device": compute.describe(),
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    report(0.99, "Model saved")
    return metrics


# ---------------------------------------------------------------------------
# Version management
# ---------------------------------------------------------------------------
def list_versions(models_dir: Path) -> list[Path]:
    versions = []
    for path in models_dir.glob("v*"):
        if path.is_dir() and path.name[1:].isdigit() and (path / "model.pt").exists():
            versions.append(path)
    return sorted(versions, key=lambda p: int(p.name[1:]))


def next_version_dir(models_dir: Path) -> Path:
    numbers = [int(p.name[1:]) for p in models_dir.glob("v*") if p.name[1:].isdigit()]
    return models_dir / f"v{(max(numbers) + 1) if numbers else 1}"


def publish_version(models_dir: Path, new_dir: Path) -> list[str]:
    """Make ``new_dir`` current and delete every older version."""
    removed = []
    for path in models_dir.glob("v*"):
        if path.is_dir() and path.resolve() != new_dir.resolve():
            shutil.rmtree(path, ignore_errors=True)
            removed.append(path.name)
    (models_dir / "CURRENT").write_text(new_dir.name, encoding="utf-8")
    return removed


def current_version_dir(models_dir: Path) -> Path | None:
    marker = models_dir / "CURRENT"
    if marker.exists():
        path = models_dir / marker.read_text(encoding="utf-8").strip()
        if (path / "model.pt").exists():
            return path
    versions = list_versions(models_dir)
    return versions[-1] if versions else None


def load_model(version_dir: Path) -> CRNN:
    payload = torch.load(version_dir / "model.pt", map_location="cpu", weights_only=False)
    model = CRNN(
        num_classes=int(payload.get("num_classes", NUM_CLASSES)),
        arch=str(payload.get("arch", "v1")),
    )
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model
