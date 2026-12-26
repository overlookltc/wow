"""Format earlier published chapters for planner and reviewer context."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

MAX_EARLIER_WORDS = 60_000
OPENING_CHAPTERS = 3


@dataclass(frozen=True)
class EarlierText:
    """Formatted published text of earlier chapters and the chapter numbers included verbatim."""

    text: str = ""
    chapters: frozenset[int] = frozenset()

    def __bool__(self) -> bool:
        return bool(self.text)


def _format_chapter(seq: int, text: str) -> str:
    return f"[Chapter {seq}]\n{text}"


def _omission_note(omitted: Sequence[tuple[int, str, int]]) -> str:
    first, last = omitted[0][0], omitted[-1][0]
    if first == last:
        return f"Chapter {first} is left out here. The history has its summary."
    return f"Chapters {first} to {last} are left out here. The history has their summaries."


def format_earlier_chapters(
    chapters: Sequence[tuple[int, str]],
    *,
    max_words: int = MAX_EARLIER_WORDS,
) -> EarlierText:
    """Render ``(seq, content)`` pairs into an ``EarlierText`` within ``max_words``.

    Keeps every chapter when the total word count is within ``max_words``.
    When over the limit, keeps the opening three chapters and as many of the
    most recent whole chapters as fit, noting any omitted middle range.
    Returns an empty ``EarlierText`` when there are no earlier chapters.
    """
    items = [
        (seq, cleaned, len(cleaned.split()))
        for seq, content in chapters
        if isinstance(content, str) and (cleaned := content.strip())
    ]
    if not items:
        return EarlierText()
    if sum(words for _, _, words in items) <= max_words:
        return EarlierText(
            "\n\n".join(_format_chapter(seq, text) for seq, text, _ in items),
            frozenset(seq for seq, _, _ in items),
        )

    kept_head: list[tuple[int, str, int]] = []
    used = 0
    for item in items[:OPENING_CHAPTERS]:
        if used + item[2] <= max_words:
            kept_head.append(item)
            used += item[2]
        else:
            break

    rest = items[len(kept_head):]
    remaining = max_words - used
    tail_rev: list[tuple[int, str, int]] = []
    for item in reversed(rest):
        if item[2] <= remaining:
            tail_rev.append(item)
            remaining -= item[2]
        else:
            break
    tail = list(reversed(tail_rev))
    omitted = rest[: len(rest) - len(tail)]

    parts = [_format_chapter(seq, text) for seq, text, _ in kept_head]
    if omitted:
        parts.append(_omission_note(omitted))
    parts.extend(_format_chapter(seq, text) for seq, text, _ in tail)
    return EarlierText(
        "\n\n".join(parts),
        frozenset(seq for seq, _, _ in (*kept_head, *tail)),
    )
