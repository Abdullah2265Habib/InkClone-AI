"""CTC decoding, confidence and forced alignment helpers (NumPy)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from app.ml.charset import BLANK, CHARS, encode


@dataclass
class CharSpan:
    char: str
    start: int  # first frame (inclusive)
    end: int  # last frame (exclusive)
    confidence: float


@dataclass
class Decoded:
    text: str
    confidence: float
    spans: list[CharSpan]


def greedy_decode(log_probs: np.ndarray) -> Decoded:
    """Best-path decoding of one sequence ``[T, K]`` (log-probabilities)."""
    best = log_probs.argmax(axis=1)
    probs = np.exp(log_probs.max(axis=1))
    spans: list[CharSpan] = []
    prev = BLANK
    for t, k in enumerate(best):
        k = int(k)
        if k != BLANK and k != prev:
            spans.append(CharSpan(CHARS[k - 1], t, t + 1, float(probs[t])))
        elif k != BLANK and k == prev and spans:
            spans[-1].end = t + 1
            spans[-1].confidence = max(spans[-1].confidence, float(probs[t]))
        prev = k
    text = "".join(span.char for span in spans)
    if spans:
        confidence = float(np.exp(np.mean([np.log(max(1e-6, s.confidence)) for s in spans])))
    else:
        confidence = float(np.exp(log_probs[:, BLANK].mean()))
    return Decoded(text=text, confidence=confidence, spans=spans)


def forced_align(log_probs: np.ndarray, text: str) -> list[CharSpan] | None:
    """Viterbi alignment of ``text`` to frames. Returns per-char frame spans."""
    target = encode(text)
    if not target:
        return None
    T = log_probs.shape[0]
    L = len(target)
    S = 2 * L + 1
    ext = np.zeros(S, dtype=np.int64)
    ext[1::2] = target
    if T < L:
        return None
    neg_inf = -1e30
    dp = np.full((T, S), neg_inf, dtype=np.float64)
    back = np.zeros((T, S), dtype=np.int8)  # 0 stay, 1 from s-1, 2 from s-2
    emit = log_probs[:, ext]  # [T, S]
    dp[0, 0] = emit[0, 0]
    if S > 1:
        dp[0, 1] = emit[0, 1]
    # Skips allowed into label states whose label differs from s-2's label.
    can_skip = np.zeros(S, dtype=bool)
    for s in range(2, S):
        if ext[s] != BLANK and ext[s] != ext[s - 2]:
            can_skip[s] = True
    for t in range(1, T):
        prev = dp[t - 1]
        stay = prev
        step = np.concatenate(([neg_inf], prev[:-1]))
        skip = np.concatenate(([neg_inf, neg_inf], prev[:-2]))
        skip = np.where(can_skip, skip, neg_inf)
        stacked = np.stack([stay, step, skip])
        choice = stacked.argmax(axis=0)
        dp[t] = stacked[choice, np.arange(S)] + emit[t]
        back[t] = choice
    # End in last label or trailing blank.
    end_state = S - 1 if dp[T - 1, S - 1] >= dp[T - 1, S - 2] else S - 2
    if dp[T - 1, end_state] <= neg_inf / 2:
        return None
    path = np.zeros(T, dtype=np.int64)
    s = end_state
    for t in range(T - 1, -1, -1):
        path[t] = s
        s -= int(back[t, s])
    spans: list[CharSpan] = []
    probs = np.exp(log_probs)
    for i, k in enumerate(target):
        state = 2 * i + 1
        frames = np.nonzero(path == state)[0]
        if len(frames) == 0:
            return None
        conf = float(probs[frames, k].max())
        spans.append(CharSpan(CHARS[k - 1], int(frames[0]), int(frames[-1]) + 1, conf))
    return spans


def char_boundaries(spans: list[CharSpan], total_frames: int) -> list[tuple[int, int]]:
    """Convert peaky CTC spans into contiguous [start, end) frame ranges.

    CTC emits a character at roughly its centre; the boundary between two
    characters is placed halfway between consecutive peaks' edges.
    """
    if not spans:
        return []
    bounds: list[tuple[int, int]] = []
    edges = [0]
    for left, right in zip(spans, spans[1:], strict=False):
        edges.append(int(round((left.end + right.start) / 2)))
    edges.append(total_frames)
    for i in range(len(spans)):
        start = max(edges[i], spans[i].start - 2) if i == 0 else edges[i]
        end = min(edges[i + 1], spans[i].end + 2) if i == len(spans) - 1 else edges[i + 1]
        bounds.append((start, max(start + 1, end)))
    return bounds


def edit_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb))
        prev = cur
    return prev[-1]
