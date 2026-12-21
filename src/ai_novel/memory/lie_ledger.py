"""Planned lies: who says what is false, which clues break it, and when the truth comes out.

The ledger lives in ``Story_Graph["lie_ledger"]``. Planners and reviewers see all of it. The
agents that write the page only learn that a line is false, so they cannot give the truth away.
"""
from __future__ import annotations

import logging
import math
import re
from collections import Counter
from typing import Any

from pydantic import ValidationError

from ai_novel.models import Lie, LieClue

logger = logging.getLogger(__name__)

MAX_TELLS_PER_CHAPTER = 2
# Readers are fooled together with the protagonist; they may suspect first in one lie out of four.
READER_FIRST_ONE_IN = 4
_PLACEHOLDER = re.compile(r"<[^<>]*>")


def _text(value: Any) -> str:
    text = value.strip() if isinstance(value, str) else ""
    return "" if _PLACEHOLDER.fullmatch(text) else text


def _chapter(value: Any) -> int | None:
    """A positive chapter number from 3, 3.0, "3", or "chapter 3"; None for anything else."""
    if isinstance(value, bool):
        return None
    if isinstance(value, str):
        match = re.search(r"\d+", value)
        value = int(match.group()) if match else None
    if isinstance(value, float) and math.isfinite(value) and value.is_integer():
        value = int(value)
    return value if isinstance(value, int) and value > 0 else None


def _flag(value: Any) -> bool:
    return value is True or (isinstance(value, str) and value.strip().lower() in ("true", "yes", "1"))


# ── planning ──────────────────────────────────────────────────────────

def plan_lies(raw: Any, volume_structure: Any = None) -> list[dict[str, Any]]:
    """Turn the planner's lies into a ledger, dropping any that could not be fair to the reader."""
    volumes = volume_structure if isinstance(volume_structure, list) else []
    last_chapter = sum(_chapter(v.get("chapters")) or 0 for v in volumes if isinstance(v, dict))
    lies: list[Lie] = []
    told: Counter[int] = Counter()
    for index, item in enumerate(raw if isinstance(raw, list) else [], start=1):
        lie, problem = _planned_lie(item, last_chapter)
        if lie is not None and told[lie.tell_chapter] >= MAX_TELLS_PER_CHAPTER:
            lie, problem = None, f"chapter already has {MAX_TELLS_PER_CHAPTER} new lies"
        if lie is None:
            logger.warning("planned lie %d dropped: %s", index, problem)
            continue
        told[lie.tell_chapter] += 1
        lie.lie_id = f"LIE_{len(lies) + 1:03d}"
        lies.append(lie)
    allowed = len(lies) // READER_FIRST_ONE_IN
    for lie in lies:
        # The reader can only be ahead if the protagonist has a sound reason to miss the clue.
        lie.reader_first = lie.reader_first and bool(lie.misreading) and allowed > 0
        allowed -= lie.reader_first
        lie.misreading = lie.misreading if lie.reader_first else ""
    return [lie.model_dump() for lie in lies]


def _planned_lie(item: Any, last_chapter: int) -> tuple[Lie | None, str]:
    if not isinstance(item, dict):
        return None, "not an object"
    speaker, claim, truth = (_text(item.get(key)) for key in ("speaker", "claim", "truth"))
    if not (speaker and claim and truth):
        return None, "speaker, claim, or truth is missing"
    if claim.casefold() == truth.casefold():
        return None, "the claim is the truth"
    tell, expose = _chapter(item.get("tell_chapter")), _chapter(item.get("expose_chapter"))
    if tell is None or expose is None:
        return None, "the chapter where it is told or exposed is missing"
    if last_chapter and expose > last_chapter:
        return None, "it is exposed after the book ends"
    raw_clues = item.get("clues")
    clues = []
    for clue in raw_clues if isinstance(raw_clues, list) else []:
        chapter = _chapter(clue.get("chapter")) if isinstance(clue, dict) else None
        detail = _text(clue.get("detail")) if isinstance(clue, dict) else ""
        # Evidence on the page before or beside the claim would make the listener a fool.
        if detail and chapter is not None and tell < chapter < expose:
            clues.append(LieClue(chapter=chapter, detail=detail))
    if not clues:
        return None, "no clue appears between the telling and the exposure"
    return Lie(
        speaker=speaker, claim=claim, truth=truth, motive=_text(item.get("motive")),
        tell_chapter=tell, clues=clues, expose_chapter=expose,
        reader_first=_flag(item.get("reader_first")), misreading=_text(item.get("misreading")),
    ), ""


# ── one chapter ───────────────────────────────────────────────────────

def _load(entry: Any) -> Lie | None:
    try:
        return Lie.model_validate(entry)
    except ValidationError:
        logger.warning("lie ledger entry is malformed and was skipped")
        return None


def _due(lie: Lie, seq: int) -> tuple[bool, list[int], bool]:
    """Whether the lie is told now, which of its clues appear now, and whether it is exposed now.

    Anything that missed its chapter stays due. A lie is exposed only once the reader has heard it
    and has had at least one clue, each in an earlier chapter.
    """
    if lie.exposed_in is not None:
        return False, [], False
    if lie.told_in is None:
        return lie.tell_chapter <= seq, [], False
    if lie.expose_chapter <= seq and any(clue.shown_in is not None for clue in lie.clues):
        return False, [], True
    clues = [n for n, clue in enumerate(lie.clues) if clue.shown_in is None and clue.chapter <= seq]
    return False, clues, False


def _schedule(ledger: Any, seq: int) -> list[tuple[int, Lie, bool, list[int], bool]]:
    rows = []
    tells = 0
    for index, entry in enumerate(ledger if isinstance(ledger, list) else []):
        lie = _load(entry)
        if lie is None:
            continue
        tell, clues, expose = _due(lie, seq)
        if tell:
            tells += 1
            tell = tells <= MAX_TELLS_PER_CHAPTER
        rows.append((index, lie, tell, clues, expose))
    return rows


def lies_for_planners(ledger: Any, chapter_seq: int) -> dict[str, list[dict[str, Any]]]:
    """This chapter's part of the ledger, truth included. Empty groups are left out."""
    groups: dict[str, list[dict[str, Any]]] = {"tell": [], "clue": [], "expose": [], "standing": []}
    for _, lie, tell, clues, expose in _schedule(ledger, chapter_seq):
        known = {"speaker": lie.speaker, "claim": lie.claim, "truth": lie.truth}

        def item(suffix: str, planned: int, **extra: Any) -> dict[str, Any]:
            late = {"late": True} if planned < chapter_seq else {}
            return {"item_id": f"{lie.lie_id}:{suffix}", **known, **extra, **late}

        if tell:
            groups["tell"].append(item("tell", lie.tell_chapter, motive=lie.motive))
        for n in clues:
            misreading = {"misreading": lie.misreading} if lie.reader_first else {}
            groups["clue"].append(item(f"clue{n + 1}", lie.clues[n].chapter, detail=lie.clues[n].detail, **misreading))
        if expose:
            seen = [clue.detail for clue in lie.clues if clue.shown_in is not None]
            groups["expose"].append(item("expose", lie.expose_chapter, motive=lie.motive, clues_seen=seen))
        elif lie.told_in is not None and lie.exposed_in is None:
            groups["standing"].append({**known, "expose_chapter": lie.expose_chapter})
    return {name: items for name, items in groups.items() if items}


_WRITER_FIELDS = {
    "tell": ("speaker", "claim"),
    "clue": ("detail", "misreading"),
    "expose": ("speaker", "claim", "truth", "motive", "clues_seen"),
    "standing": ("speaker", "claim"),
}


def lies_for_writers(planned: dict[str, list[dict[str, Any]]]) -> dict[str, list[dict[str, Any]]]:
    """The same plan without any truth that has not come out yet."""
    return {
        name: [{key: item[key] for key in _WRITER_FIELDS[name] if key in item} for item in items]
        for name, items in planned.items()
    }


def record_chapter(ledger: Any, chapter_seq: int, checks: Any = None) -> list[Any]:
    """Mark what the published chapter used. Items the reviewer did not find stay due."""
    checks = checks if isinstance(checks, dict) else {}
    updated = list(ledger) if isinstance(ledger, list) else []

    def on_page(lie: Lie, suffix: str) -> bool:
        state = checks.get(f"{lie.lie_id}:{suffix}")
        missing = state is False or (isinstance(state, str) and state.strip().lower() in ("missing", "no", "false"))
        if missing:
            logger.warning("%s:%s was not on the page in chapter %d; it stays due", lie.lie_id, suffix, chapter_seq)
        return not missing

    for index, lie, tell, clues, expose in _schedule(ledger, chapter_seq):
        if tell and on_page(lie, "tell"):
            lie.told_in = chapter_seq
        for n in clues:
            if on_page(lie, f"clue{n + 1}"):
                lie.clues[n].shown_in = chapter_seq
        if expose and on_page(lie, "expose"):
            lie.exposed_in = chapter_seq
        updated[index] = lie.model_dump()
    return updated
