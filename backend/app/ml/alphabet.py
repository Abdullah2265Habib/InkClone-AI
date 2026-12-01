"""Map the glyphs on an alphabet sheet to the known character sequence.

Two sheet layouts exist:

* **Rows** (current): one row per character in the order of
  ``ALPHABET_SEQUENCE``, each row holding several samples of that character.
  :func:`assign_rows` maps rows to characters.
* **Legacy**: one character per detected "word", in the order
  ``a…z A…Z 0…9``, handled by :func:`align_glyphs` below.

For the legacy layout: Word segmentation is usually exact, but a skipped character or
a stray mark would shift every later label if glyphs were assigned by index
alone. This module therefore aligns glyphs to the expected sequence while
allowing a character to be missing (no glyph) or a glyph to be extra (no
character), and reports a confidence for each assignment so the review page can
ask the user to check ambiguous ones.

Alignment is line-aware: when the sheet has the recommended three rows, each
row is matched to lowercase / uppercase / digits independently. That keeps a
missing letter from shifting the other two rows.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from app.core.constants import (
    ALPHABET_GROUPS,
    ALPHABET_LEGACY_GROUPS,
    ALPHABET_LEGACY_SEQUENCE,
    ALPHABET_SEQUENCE,
)


@dataclass(frozen=True)
class GlyphCandidate:
    """One detected glyph, in reading order."""

    index: int
    line_key: str
    reading: str = ""


@dataclass(frozen=True)
class GlyphAssignment:
    char: str
    glyph_index: int | None
    confidence: float
    reason: str  # exact | aligned | missing
    group: str  # lower | upper | digits


@dataclass
class AlphabetAlignment:
    assignments: list[GlyphAssignment]
    extra_glyph_indices: list[int] = field(default_factory=list)
    used_line_groups: bool = False

    @property
    def matched(self) -> int:
        return sum(1 for item in self.assignments if item.glyph_index is not None)

    @property
    def missing(self) -> list[str]:
        return [item.char for item in self.assignments if item.glyph_index is None]


@dataclass
class RealLetter:
    """A verified single-character image for recognizer training."""

    key: str
    char: str
    image: np.ndarray  # uint8 [40, W], ink bright
    weight: float = 6.0
    # The glyph at its original scan size (ink=255, tight crop). Needed to
    # compose words from the writer's letters at their true relative size.
    ink: np.ndarray | None = None


_CHAR_GROUP = {
    char: key for key, _label, chars in ALPHABET_GROUPS for char in chars
}


def _runs(glyphs: list[GlyphCandidate]) -> list[list[GlyphCandidate]]:
    runs: list[list[GlyphCandidate]] = []
    for glyph in glyphs:
        if runs and runs[-1][0].line_key == glyph.line_key:
            runs[-1].append(glyph)
        else:
            runs.append([glyph])
    return runs


def _match_cost(glyph: GlyphCandidate, char: str, i: int, n: int, j: int, m: int) -> float:
    reading = glyph.reading
    if reading == char:
        return 0.0
    if reading:
        return 1.4
    # With no reading, gently prefer a diagonal assignment so a missing
    # character is spread through the row instead of piling every glyph at the
    # start. The review page remains the source of truth.
    drift = abs(i / max(1, n) - j / max(1, m))
    return 0.12 + 0.28 * drift


def _align_block(
    glyphs: list[GlyphCandidate],
    expected: str,
    group: str,
) -> tuple[list[GlyphAssignment], list[int]]:
    """Order-preserving alignment of one row against one character group."""
    if len(glyphs) == len(expected):
        return (
            [
                GlyphAssignment(
                    char=char,
                    glyph_index=glyph.index,
                    confidence=0.99,
                    reason="exact",
                    group=group,
                )
                for glyph, char in zip(glyphs, expected, strict=False)
            ],
            [],
        )

    n, m = len(glyphs), len(expected)
    inf = 1e9
    dp = np.full((n + 1, m + 1), inf, dtype=np.float64)
    choice: list[list[tuple[int, int, str] | None]] = [
        [None] * (m + 1) for _ in range(n + 1)
    ]
    dp[0][0] = 0.0
    for i in range(n + 1):
        for j in range(m + 1):
            if dp[i][j] >= inf:
                continue
            if j < m and dp[i][j] + 1.0 < dp[i][j + 1]:
                dp[i][j + 1] = dp[i][j] + 1.0
                choice[i][j + 1] = (i, j, "missing")
            if i < n and dp[i][j] + 0.9 < dp[i + 1][j]:
                dp[i + 1][j] = dp[i][j] + 0.9
                choice[i + 1][j] = (i, j, "extra")
            if i < n and j < m:
                cost = _match_cost(glyphs[i], expected[j], i, n, j, m)
                if dp[i][j] + cost < dp[i + 1][j + 1]:
                    dp[i + 1][j + 1] = dp[i][j] + cost
                    choice[i + 1][j + 1] = (i, j, "match")

    matches: dict[int, int] = {}  # expected index -> glyph index
    extras: list[int] = []
    i, j = n, m
    while i > 0 or j > 0:
        step = choice[i][j]
        if step is None:  # pragma: no cover - defensive
            break
        pi, pj, kind = step
        if kind == "match":
            matches[pj] = glyphs[pi].index
        elif kind == "extra":
            extras.append(glyphs[pi].index)
        i, j = pi, pj

    assignments: list[GlyphAssignment] = []
    for index, char in enumerate(expected):
        glyph_index = matches.get(index)
        if glyph_index is None:
            assignments.append(
                GlyphAssignment(
                    char=char,
                    glyph_index=None,
                    confidence=0.0,
                    reason="missing",
                    group=group,
                )
            )
            continue
        glyph = next(g for g in glyphs if g.index == glyph_index)
        if glyph.reading == char:
            confidence, reason = 0.92, "aligned"
        else:
            confidence, reason = 0.6, "aligned"
        assignments.append(
            GlyphAssignment(
                char=char,
                glyph_index=glyph_index,
                confidence=confidence,
                reason=reason,
                group=group,
            )
        )
    extras.sort()
    return assignments, extras


def align_glyphs(
    glyphs: list[GlyphCandidate],
    expected: str = ALPHABET_LEGACY_SEQUENCE,
) -> AlphabetAlignment:
    """Assign detected glyph indices to ``expected`` characters in order."""
    if not glyphs:
        return AlphabetAlignment(
            assignments=[
                GlyphAssignment(
                    char=char,
                    glyph_index=None,
                    confidence=0.0,
                    reason="missing",
                    group=_CHAR_GROUP.get(char, "lower"),
                )
                for char in expected
            ]
        )

    if len(glyphs) == len(expected):
        return AlphabetAlignment(
            assignments=[
                GlyphAssignment(
                    char=char,
                    glyph_index=glyph.index,
                    confidence=0.99,
                    reason="exact",
                    group=_CHAR_GROUP.get(char, "lower"),
                )
                for glyph, char in zip(glyphs, expected, strict=False)
            ],
            used_line_groups=False,
        )

    group_sizes = [len(chars) for _key, _label, chars in ALPHABET_LEGACY_GROUPS]
    blocks = _split_blocks(_runs(glyphs), group_sizes)
    if blocks is not None:
        assignments: list[GlyphAssignment] = []
        extras: list[int] = []
        for block, (group_key, _label, chars) in zip(blocks, ALPHABET_LEGACY_GROUPS, strict=False):
            block_assignments, block_extras = _align_block(block, chars, group_key)
            assignments.extend(block_assignments)
            extras.extend(block_extras)
        return AlphabetAlignment(
            assignments=assignments,
            extra_glyph_indices=sorted(extras),
            used_line_groups=True,
        )

    assignments, extras = _align_block(glyphs, expected, "lower")
    # Re-label groups for the global fallback.
    assignments = [
        GlyphAssignment(
            char=item.char,
            glyph_index=item.glyph_index,
            confidence=item.confidence,
            reason=item.reason,
            group=_CHAR_GROUP.get(item.char, "lower"),
        )
        for item in assignments
    ]
    return AlphabetAlignment(assignments=assignments, extra_glyph_indices=sorted(extras))


def _split_blocks(
    runs: list[list[GlyphCandidate]], group_sizes: list[int]
) -> list[list[GlyphCandidate]] | None:
    """Split runs into exactly three non-empty contiguous blocks."""
    if len(runs) < 3:
        return None
    best: tuple[float, list[list[GlyphCandidate]]] | None = None
    for first in range(1, len(runs) - 1):
        for second in range(first + 1, len(runs)):
            blocks = [runs[:first], runs[first:second], runs[second:]]
            sizes = [sum(len(run) for run in block) for block in blocks]
            if any(size == 0 for size in sizes):
                continue
            cost = float(
                sum(
                    abs(size - target)
                    for size, target in zip(sizes, group_sizes, strict=False)
                )
            )
            if best is None or cost < best[0]:
                best = (cost, blocks)
    if best is None:
        return None
    return [[glyph for run in block for glyph in run] for block in best[1]]


# ---------------------------------------------------------------------------
# Row layout: one character per row
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class RowAssignment:
    row_index: int
    char: str  # "" when the row is beyond the expected sequence
    confidence: float
    reason: str  # exact | prefix | order | extra
    group: str


def char_group(char: str) -> str:
    return _CHAR_GROUP.get(char, "extra")


def assign_rows(row_count: int, expected: str = ALPHABET_SEQUENCE) -> list[RowAssignment]:
    """Map detected rows to characters in order.

    The count is the only signal available before a model exists: when it
    matches the full sequence (or exactly the letters-and-digits prefix, for a
    sheet without special characters) every row is trusted. Otherwise rows are
    still labelled in order so the review page shows a sensible starting point,
    but nothing is auto-confirmed: one missed or split row would shift every
    row after it, and the writer fixes that with a single "row is X, shift the
    rest" correction.
    """
    prefix = len(ALPHABET_LEGACY_SEQUENCE)
    if row_count == len(expected):
        confidence, reason = 0.99, "exact"
    elif row_count == prefix and expected.startswith(ALPHABET_LEGACY_SEQUENCE):
        confidence, reason = 0.97, "prefix"
    else:
        confidence, reason = 0.5, "order"
    out: list[RowAssignment] = []
    for index in range(row_count):
        if index < len(expected):
            char = expected[index]
            out.append(RowAssignment(index, char, confidence, reason, char_group(char)))
        else:
            out.append(RowAssignment(index, "", 0.0, "extra", "extra"))
    return out


def relabel_rows(
    row_chars: dict[int, str],
    row_index: int,
    char: str,
    *,
    shift_following: bool,
    expected: str = ALPHABET_SEQUENCE,
) -> dict[int, str]:
    """New row → char mapping after the writer says ``row_index`` is ``char``.

    With ``shift_following`` every later row continues the sequence from
    ``char`` (fixing a missed, merged or split row in one step). Rows that run
    past the end of the sequence become unassigned ("").
    """
    updated = dict(row_chars)
    updated[row_index] = char
    start = expected.find(char) if char else -1
    if not shift_following or start < 0:
        return updated
    later = sorted(index for index in row_chars if index > row_index)
    for offset, index in enumerate(later, start=1):
        position = start + offset
        updated[index] = expected[position] if position < len(expected) else ""
    return updated
