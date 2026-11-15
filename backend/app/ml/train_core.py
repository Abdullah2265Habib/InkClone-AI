"""Low-level training utilities: synthetic data generation, batching, loop."""

from __future__ import annotations

import math
import random
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from app.ml.charset import encode
from app.ml.images import INPUT_HEIGHT, WIDTH_STRIDE, collate
from app.ml.model import CRNN, output_lengths


@dataclass
class Sample:
    image: np.ndarray  # uint8 [40, W], ink bright
    label: str
    weight: float = 1.0
    source: str = "synthetic"  # synthetic | pseudo | verified


# ---------------------------------------------------------------------------
# Synthetic generation (process pool, falls back to in-process)
# ---------------------------------------------------------------------------
def _synth_chunk(args: tuple[int, int, list[str]]) -> list[tuple[np.ndarray, str]]:
    seed, count, extra = args
    from app.ml.synth import SyntheticWords

    gen = SyntheticWords(seed, extra_vocabulary=extra)
    out = []
    for _ in range(count):
        image, label = gen.sample()
        out.append(((image * 255).astype(np.uint8), label))
    return out


def generate_synthetic(
    count: int,
    *,
    seed: int = 0,
    extra_vocabulary: list[str] | None = None,
    workers: int = 3,
    progress: Callable[[float], None] | None = None,
) -> list[Sample]:
    chunk = 500
    jobs = [
        (seed * 100_003 + i, min(chunk, count - i * chunk), list(extra_vocabulary or []))
        for i in range(math.ceil(count / chunk))
    ]
    samples: list[Sample] = []
    done = 0
    try:
        with ProcessPoolExecutor(max_workers=max(1, workers)) as pool:
            for result in pool.map(_synth_chunk, jobs):
                samples.extend(Sample(img, label) for img, label in result)
                done += 1
                if progress:
                    progress(done / len(jobs))
    except Exception:  # pragma: no cover - platform dependent (no fork/spawn)
        samples = []
        for i, job in enumerate(jobs):
            samples.extend(Sample(img, label) for img, label in _synth_chunk(job))
            if progress:
                progress((i + 1) / len(jobs))
    return samples


# ---------------------------------------------------------------------------
# Augmentation for real samples
# ---------------------------------------------------------------------------
def augment(image: np.ndarray, rng: random.Random) -> np.ndarray:
    out = image
    if rng.random() < 0.5:
        sx = rng.uniform(0.88, 1.14)
        new_w = max(WIDTH_STRIDE * 4, int(out.shape[1] * sx))
        out = cv2.resize(out, (new_w, INPUT_HEIGHT), interpolation=cv2.INTER_LINEAR)
    if rng.random() < 0.35:
        k = np.ones((2, 2), np.uint8)
        out = cv2.dilate(out, k) if rng.random() < 0.5 else cv2.erode(out, k)
    if rng.random() < 0.4:
        shear = rng.uniform(-0.18, 0.18)
        h, w = out.shape
        pad = int(abs(shear) * h) + 1
        m = np.array([[1, shear, pad - shear * h / 2], [0, 1, 0]], dtype=np.float32)
        out = cv2.warpAffine(out, m, (w + 2 * pad, h), borderValue=0)
    w = int(math.ceil(out.shape[1] / WIDTH_STRIDE) * WIDTH_STRIDE)
    if w != out.shape[1]:
        out = np.pad(out, ((0, 0), (0, w - out.shape[1])))
    return out


# ---------------------------------------------------------------------------
# Batching
# ---------------------------------------------------------------------------
def make_batches(samples: list[Sample], batch_size: int, rng: random.Random) -> list[list[int]]:
    """Width-bucketed batches: shuffle, sort within pools, shuffle batches."""
    order = list(range(len(samples)))
    rng.shuffle(order)
    batches: list[list[int]] = []
    pool = batch_size * 40
    for start in range(0, len(order), pool):
        chunk = sorted(order[start : start + pool], key=lambda i: samples[i].image.shape[1])
        for b in range(0, len(chunk), batch_size):
            batches.append(chunk[b : b + batch_size])
    rng.shuffle(batches)
    return batches


def to_tensors(images: list[np.ndarray]) -> tuple[torch.Tensor, torch.Tensor]:
    floats = [img.astype(np.float32) / 255.0 for img in images]
    batch, widths = collate(floats)
    return torch.from_numpy(batch), torch.from_numpy(widths)


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------
def train_epochs(
    model: CRNN,
    samples: list[Sample],
    *,
    epochs: float,
    lr: float,
    batch_size: int = 32,
    seed: int = 0,
    augment_real: bool = True,
    progress: Callable[[float, str], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> dict[str, float]:
    rng = random.Random(seed)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    batches_per_epoch = max(1, math.ceil(len(samples) / batch_size))
    total_steps = max(1, int(batches_per_epoch * epochs))
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=lr, total_steps=total_steps, pct_start=0.15, anneal_strategy="cos"
    )
    step = 0
    started = time.perf_counter()
    running = 0.0
    seen = 0
    while step < total_steps:
        for batch_idx in make_batches(samples, batch_size, rng):
            if step >= total_steps:
                break
            if should_stop and should_stop():
                return {"loss": running / max(1, seen), "steps": step}
            images = []
            targets: list[int] = []
            target_lengths = []
            weights = []
            for i in batch_idx:
                sample = samples[i]
                img = sample.image
                if augment_real and sample.source != "synthetic":
                    img = augment(img, rng)
                enc = encode(sample.label)
                if not enc:
                    continue
                images.append(img)
                targets.extend(enc)
                target_lengths.append(len(enc))
                weights.append(sample.weight)
            if not images:
                continue
            x, widths = to_tensors(images)
            log_probs = model(x)
            in_lengths = output_lengths(widths)
            tl = torch.tensor(target_lengths, dtype=torch.long)
            losses = F.ctc_loss(
                log_probs,
                torch.tensor(targets, dtype=torch.long),
                in_lengths,
                tl,
                blank=0,
                reduction="none",
                zero_infinity=True,
            )
            w = torch.tensor(weights, dtype=torch.float32)
            loss = (losses / tl.clamp(min=1) * w).sum() / w.sum()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            scheduler.step()
            step += 1
            running += float(loss) * len(images)
            seen += len(images)
            if progress and (step % 20 == 0 or step == total_steps):
                elapsed = time.perf_counter() - started
                eta = elapsed / step * (total_steps - step)
                progress(
                    step / total_steps,
                    f"step {step}/{total_steps} · loss {running / max(1, seen):.3f} · "
                    f"~{int(eta // 60)}m{int(eta % 60):02d}s left",
                )
                running, seen = 0.0, 0
    model.eval()
    return {"steps": step, "seconds": time.perf_counter() - started}


@torch.inference_mode()
def predict_log_probs(
    model: CRNN, images: list[np.ndarray], batch_size: int = 64
) -> list[torch.Tensor]:
    """Return per-image [T_i, K] log-probability tensors (uint8 inputs)."""
    model.eval()
    order = sorted(range(len(images)), key=lambda i: images[i].shape[1])
    out: list[torch.Tensor | None] = [None] * len(images)
    for start in range(0, len(order), batch_size):
        idx = order[start : start + batch_size]
        x, widths = to_tensors([images[i] for i in idx])
        lp = model(x)
        lengths = output_lengths(widths)
        for j, i in enumerate(idx):
            out[i] = lp[: int(lengths[j]), j, :].clone()
    return [t for t in out if t is not None]
