"""Handwriting-specific text recognition.

TrOCR (``microsoft/trocr-base-handwritten``) is an optional, local handwriting
recognizer. When the optional ML dependencies or model weights are unavailable,
the pipeline continues without labels and asks the user to transcribe lines.
Confidence values are mean token probabilities from the model, not calibrated
accuracy estimates.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Any

import numpy as np

from app.core.config import Settings, get_settings
from app.core.logging import get_logger

logger = get_logger(__name__)


@dataclass
class OcrLineResult:
    text: str
    confidence: float
    error: str | None = None


class OcrEngine:
    name = "none"
    available = False

    def recognize_batch(self, images: list[np.ndarray]) -> list[OcrLineResult]:
        return [OcrLineResult("", 0.0, "OCR engine unavailable") for _ in images]

    def status(self) -> dict[str, Any]:
        return {"engine": self.name, "available": self.available, "detail": "disabled"}


class NullOcrEngine(OcrEngine):
    name = "none"
    available = False

    def status(self) -> dict[str, Any]:
        return {
            "engine": "none",
            "available": False,
            "detail": (
                "Automatic recognition is disabled. Transcribe detected lines "
                "manually in the review step."
            ),
        }


class TrOcrEngine(OcrEngine):
    name = "trocr"

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._lock = threading.Lock()
        self._model = None
        self._processor = None
        self._load_error: str | None = None
        self._load_attempted = False
        self.on_gpu = False
        self._device = None
        self.available = False
        # Keep downloaded weights inside local storage (git-ignored).
        import os

        os.environ.setdefault("HF_HOME", str(settings.storage_dir / "models"))
        try:
            import torch  # noqa: F401
            from transformers import (  # noqa: F401
                TrOCRProcessor,
                VisionEncoderDecoderModel,
            )

            self._imports_ok = True
        except Exception as exc:  # pragma: no cover - environment dependent
            self._imports_ok = False
            self._load_error = f"Optional OCR dependencies are not installed: {exc}"
            logger.info("TrOCR unavailable: %s", exc)

    def _ensure_loaded(self) -> bool:
        if self._load_attempted:
            return self._model is not None
        with self._lock:
            if self._load_attempted:
                return self._model is not None
            self._load_attempted = True
            if not self._imports_ok:
                return False
            try:
                import torch
                from transformers import TrOCRProcessor, VisionEncoderDecoderModel

                logger.info("Loading handwriting OCR model %s", self.settings.ocr_model)
                self._processor = TrOCRProcessor.from_pretrained(
                    self.settings.ocr_model,
                    local_files_only=self.settings.ocr_local_files_only,
                )
                self._model = VisionEncoderDecoderModel.from_pretrained(
                    self.settings.ocr_model,
                    local_files_only=self.settings.ocr_local_files_only,
                )
                self._model.eval()
                # GPU when available: NVIDIA/AMD (CUDA/ROCm, fp16) or Apple MPS.
                from app.ml.device import select_device

                device = select_device(
                    self.settings.training_device, self.settings.training_threads
                )
                self._device = torch.device("cpu")
                if device.kind in {"cuda", "mps"}:
                    self._device = device.torch_device
                    self._model = self._model.to(self._device)
                    if device.kind == "cuda":
                        self._model = self._model.half()
                self.on_gpu = self._device.type != "cpu"
                self._torch = torch
                self.available = True
                logger.info("Handwriting OCR model ready on %s", self._device)
                return True
            except Exception as exc:  # pragma: no cover - network/model dependent
                self._load_error = (
                    "The handwriting recognition model could not be loaded. "
                    "Transcribe lines manually, or install the OCR extra and retry."
                )
                logger.warning("TrOCR load failed: %s", exc)
                return False

    def recognize_batch(self, images: list[np.ndarray]) -> list[OcrLineResult]:
        if not images:
            return []
        if not self._ensure_loaded():
            return [OcrLineResult("", 0.0, self._load_error) for _ in images]

        import torch
        from PIL import Image

        results: list[OcrLineResult] = []
        batch_size = max(1, self.settings.ocr_batch_size)
        if self.on_gpu:
            batch_size = max(batch_size, 16)
        for start in range(0, len(images), batch_size):
            chunk = images[start : start + batch_size]
            pil_images = []
            for image in chunk:
                if image.ndim == 2:
                    pil = Image.fromarray(image).convert("RGB")
                else:
                    pil = Image.fromarray(image[:, :, ::-1]).convert("RGB")
                pil_images.append(pil)
            try:
                pixel_values = self._processor(images=pil_images, return_tensors="pt").pixel_values
                pixel_values = pixel_values.to(
                    self._device, dtype=next(self._model.parameters()).dtype
                )
                with torch.inference_mode():
                    output = self._model.generate(
                        pixel_values,
                        max_new_tokens=96,
                        num_beams=1,
                        do_sample=False,
                        output_scores=True,
                        return_dict_in_generate=True,
                    )
                texts = self._processor.batch_decode(output.sequences, skip_special_tokens=True)
                probs = self._sequence_confidence(output.scores, output.sequences)
                for text, confidence in zip(texts, probs, strict=False):
                    cleaned = " ".join(str(text).split())
                    results.append(OcrLineResult(cleaned, float(confidence)))
            except Exception as exc:  # pragma: no cover - runtime dependent
                logger.warning("OCR batch failed: %s", exc)
                results.extend(
                    OcrLineResult("", 0.0, "Recognition failed for this line.") for _ in chunk
                )
        return results

    def _sequence_confidence(self, scores, sequences) -> list[float]:
        """Mean token probability for each generated sequence.

        This is a model-internal score exposed for triage. It is *not* a
        calibrated probability that the transcription is correct.
        """
        import torch

        if not scores:
            return [0.0] * len(sequences)
        token_ids = sequences[:, 1:]  # skip decoder start token
        values: list[float] = []
        for row in range(token_ids.shape[0]):
            log_probs: list[float] = []
            for step, logits in enumerate(scores):
                if step >= token_ids.shape[1]:
                    break
                token = token_ids[row, step]
                if token == self._processor.tokenizer.pad_token_id:
                    continue
                logp = torch.log_softmax(logits[row], dim=-1)[token].item()
                log_probs.append(logp)
            values.append(float(np.exp(np.mean(log_probs))) if log_probs else 0.0)
        return values

    def status(self) -> dict[str, Any]:
        return {
            "engine": self.name,
            "available": self.available if self._load_attempted else bool(self._imports_ok),
            "detail": self._load_error
            or (
                "Handwriting recognition model is available and runs locally. "
                "It downloads once, then works offline."
                if self._imports_ok
                else "Optional OCR dependencies are not installed."
            ),
            "model": self.settings.ocr_model,
        }


_ENGINE_LOCK = threading.Lock()
_ENGINE: OcrEngine | None = None


def get_ocr_engine(settings: Settings | None = None) -> OcrEngine:
    global _ENGINE
    settings = settings or get_settings()
    with _ENGINE_LOCK:
        if _ENGINE is not None:
            return _ENGINE
        if settings.ocr_engine == "none":
            _ENGINE = NullOcrEngine()
        elif settings.ocr_engine == "trocr":
            _ENGINE = TrOcrEngine(settings)
        else:  # auto
            engine = TrOcrEngine(settings)
            _ENGINE = engine if engine._imports_ok else NullOcrEngine()
        return _ENGINE


def reset_ocr_engine() -> None:
    global _ENGINE
    _ENGINE = None
