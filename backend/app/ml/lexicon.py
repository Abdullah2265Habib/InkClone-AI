"""Lexicon-guided decoding used for pseudo-labelling real handwriting.

The recognizer's raw best-path output is matched against an English word
list (plus vocabulary already confirmed in this profile). Candidates come
from a character-bigram index and are re-scored with the exact CTC
likelihood of the image, so a dictionary word only wins when the ink
actually supports it.
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from app.ml.charset import encode, normalize_label

_EDGE_PUNCT = re.compile(r"^([\"'(\[]*)(.*?)([\"')\].,;:!?]*)$")


@dataclass
class LexiconMatch:
    text: str  # best transcription (case/punctuation restored)
    in_lexicon: bool
    nll: float  # CTC negative log-likelihood of ``text``
    margin: float  # nll gap to the runner-up (higher = less ambiguous)
    greedy: str
    greedy_nll: float


def split_punct(token: str) -> tuple[str, str, str]:
    match = _EDGE_PUNCT.match(token)
    if not match:
        return "", token, ""
    return match.group(1), match.group(2), match.group(3)


def apply_case(word: str, pattern: str) -> str:
    letters = [ch for ch in pattern if ch.isalpha()]
    if letters and len(letters) >= 2 and all(ch.isupper() for ch in letters):
        return word.upper()
    if pattern[:1].isupper():
        return word[:1].upper() + word[1:]
    return word


class Lexicon:
    def __init__(self, words: list[str] | tuple[str, ...], extra: list[str] | None = None) -> None:
        vocab: list[str] = []
        seen: set[str] = set()
        for word in list(extra or []) + list(words):
            w = word.lower()
            if w and w not in seen and re.fullmatch(r"[a-z][a-z'\-]*", w):
                seen.add(w)
                vocab.append(w)
        self.words = vocab
        self.extra_count = len({w.lower() for w in (extra or [])})
        self.rank = {w: i for i, w in enumerate(vocab)}
        self.lengths = np.array([len(w) for w in vocab], dtype=np.int32)
        index: dict[str, list[int]] = defaultdict(list)
        self.gram_counts = np.zeros(len(vocab), dtype=np.int32)
        for i, word in enumerate(vocab):
            grams = set(self._grams(word))
            self.gram_counts[i] = len(grams)
            for gram in grams:
                index[gram].append(i)
        self.index = {g: np.array(ids, dtype=np.int32) for g, ids in index.items()}

    @staticmethod
    def _grams(word: str) -> list[str]:
        padded = f"^{word}$"
        return [padded[i : i + 2] for i in range(len(padded) - 1)]

    def __contains__(self, word: str) -> bool:
        return self.known(word)

    def known(self, word: str) -> bool:
        """Dictionary word, with stricter frequency limits for short words.

        Frequency lists contain lots of junk 2-4 letter tokens ("ky", "ln");
        a short word only counts when it is genuinely common.
        """
        rank = self.rank.get(word.lower())
        if rank is None:
            return False
        if rank < self.extra_count:
            return True
        length = len(word)
        limit = 400 if length <= 2 else 3000 if length == 3 else 9000 if length == 4 else None
        return limit is None or rank < limit + self.extra_count

    def candidates(self, query: str, k: int = 24) -> list[str]:
        q = query.lower()
        if not q:
            return []
        grams = set(self._grams(q))
        counts = np.zeros(len(self.words), dtype=np.float32)
        for gram in grams:
            ids = self.index.get(gram)
            if ids is not None:
                counts[ids] += 1
        union = len(grams) + self.gram_counts - counts
        score = counts / np.maximum(union, 1)
        score[np.abs(self.lengths - len(q)) > max(2, len(q) // 3)] = 0
        if not score.any():
            return []
        top = np.argpartition(-score, min(k, len(score) - 1))[:k]
        top = top[score[top] > 0.12]
        top = top[np.argsort(-score[top])]
        return [self.words[i] for i in top]


def ctc_nll(log_probs: torch.Tensor, texts: list[str]) -> list[float]:
    """Exact CTC NLL of each text under one sequence ``log_probs`` [T, K]."""
    valid = [(i, encode(t)) for i, t in enumerate(texts)]
    out = [float("inf")] * len(texts)
    valid = [(i, enc) for i, enc in valid if enc]
    if not valid:
        return out
    T = log_probs.shape[0]
    n = len(valid)
    lp = log_probs.unsqueeze(1).expand(T, n, log_probs.shape[1])
    targets = torch.tensor([k for _i, enc in valid for k in enc], dtype=torch.long)
    target_lengths = torch.tensor([len(enc) for _i, enc in valid], dtype=torch.long)
    input_lengths = torch.full((n,), T, dtype=torch.long)
    losses = F.ctc_loss(
        lp, targets, input_lengths, target_lengths, blank=0, reduction="none", zero_infinity=True
    )
    for (i, enc), loss in zip(valid, losses.tolist(), strict=False):
        out[i] = float(loss) if loss > 0 or len(enc) <= T else float("inf")
    return out


def match_word(
    log_probs: torch.Tensor,
    greedy: str,
    lexicon: Lexicon,
    *,
    in_lexicon_bonus: float = 1.5,
) -> LexiconMatch:
    """Pick the most plausible transcription for one word image."""
    greedy = normalize_label(greedy)
    lead, core, trail = split_punct(greedy)
    options: list[tuple[str, bool]] = [(greedy, lexicon.known(core))]
    if core and not any(ch.isdigit() for ch in core):
        for word in lexicon.candidates(core):
            if not lexicon.known(word):
                continue
            text = f"{lead}{apply_case(word, core)}{trail}"
            if text != greedy:
                options.append((text, True))
    texts = [text for text, _ in options]
    nlls = ctc_nll(log_probs, texts)
    scored = []
    for (text, in_lex), nll in zip(options, nlls, strict=False):
        bonus = in_lexicon_bonus if in_lex else 0.0
        scored.append((nll - bonus, nll, text, in_lex))
    scored.sort(key=lambda item: item[0])
    best = scored[0]
    margin = (scored[1][0] - best[0]) if len(scored) > 1 else 10.0
    return LexiconMatch(
        text=best[2],
        in_lexicon=best[3],
        nll=best[1],
        margin=float(margin),
        greedy=greedy,
        greedy_nll=float(nlls[0]),
    )
