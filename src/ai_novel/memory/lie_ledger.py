"""Planned lies: who says what is false, which clues break it, and when the truth comes out.

The ledger lives in ``Story_Graph["lie_ledger"]``. Planners and the beta reader see all of it.
The agents that write the page only learn that a line is false, so they cannot give the truth
away. The critic, whose notes they read, sees none of it.
"""
from __future__ import annotations

import logging
import math
import re
from collections import Counter
from typing import Any, NamedTuple

from pydantic import ValidationError

from ai_novel.models import Lie, LieClue, LieSetup
from ai_novel.utils import is_placeholder

logger = logging.getLogger(__name__)

MAX_TELLS_PER_CHAPTER = 2
# Readers are fooled together with the protagonist; they may suspect first in one lie out of four.
READER_FIRST_ONE_IN = 4
# Ways a model says that a clue needs no setup, as whole words with the punctuation taken out.
_NO_SETUP = re.compile(
    r"((no|none|null|nil|n a|na|not|nothing|empty|blank|setup|fact|detail|everyday|is|are|needed|required|necessary"
    r"|applicable|unnecessary|self explanatory|(the |this )?(clue )?speaks for itself)( |$))*"
)


def _text(value: Any) -> str:
    text = value.strip() if isinstance(value, str) else ""
    return "" if is_placeholder(text) else text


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
            clues.append(LieClue(chapter=chapter, detail=detail, setup=_planned_setup(clue.get("setup"), tell, chapter, detail)))
    if not clues:
        return None, "no clue appears between the telling and the exposure"
    return Lie(
        speaker=speaker, claim=claim, truth=truth, motive=_text(item.get("motive")),
        tell_chapter=tell, clues=clues, expose_chapter=expose,
        reader_first=_flag(item.get("reader_first")), misreading=_text(item.get("misreading")),
    ), ""


def _key(text: str) -> str:
    """Text reduced to its words, to compare details that differ only in case or punctuation."""
    return " ".join(re.findall(r"\w+", text.casefold()))


def _planned_setup(raw: Any, tell: int, clue_chapter: int, clue: str) -> LieSetup | None:
    """The fact shown before the clue. One placed too late moves to the chapter where the lie is told."""
    detail = _text(raw.get("detail") if isinstance(raw, dict) else raw)
    # Only the part before a reason counts: "None needed; the clue is plain enough."
    opening = _key(re.split(r"[.;:,]|\b(?:because|since|as)\b", detail, maxsplit=1)[0])
    if _NO_SETUP.fullmatch(_key(detail)) or (opening and _NO_SETUP.fullmatch(opening)) or _key(detail) == _key(clue):
        return None
    chapter = _chapter(raw.get("chapter")) if isinstance(raw, dict) else None
    return LieSetup(chapter=tell if chapter is None or chapter >= clue_chapter else chapter, detail=detail)


# ── one chapter ───────────────────────────────────────────────────────

def _load(entry: Any) -> Lie | None:
    try:
        return Lie.model_validate(entry)
    except ValidationError:
        logger.warning("lie ledger entry is malformed and was skipped")
        return None


class _Due(NamedTuple):
    """The steps of one lie that belong in a chapter. Setups and clues are positions in ``lie.clues``."""
    tell: bool = False
    setups: list[int] = []
    clues: list[int] = []
    expose: bool = False


def _due(lie: Lie, seq: int) -> _Due:
    """Which steps of the lie belong in this chapter.

    Anything that missed its chapter stays due. A lie is exposed only once the reader has heard it
    and has had at least one clue, each in an earlier chapter. A clue waits until the everyday fact
    it depends on has been shown in an earlier chapter.
    """
    if lie.exposed_in is not None:
        return _Due()
    if lie.told_in is not None and lie.expose_chapter <= seq and any(clue.shown_in is not None for clue in lie.clues):
        return _Due(expose=True)
    open_clues = [(n, clue) for n, clue in enumerate(lie.clues) if clue.shown_in is None]
    # Several clues may depend on the same fact. Showing it once is enough for all of them.
    shown = {_key(clue.setup.detail) for clue in lie.clues if clue.setup and clue.setup.shown_in is not None}
    missing: dict[str, int] = {}
    for n, clue in open_clues:
        if clue.setup and clue.setup.chapter <= seq and _key(clue.setup.detail) not in shown:
            missing.setdefault(_key(clue.setup.detail), n)
    setups = list(missing.values())
    if lie.told_in is None:
        return _Due(tell=lie.tell_chapter <= seq, setups=setups)
    ready = [n for n, clue in open_clues if clue.chapter <= seq and (clue.setup is None or _key(clue.setup.detail) in shown)]
    return _Due(setups=setups, clues=ready)


def _schedule(ledger: Any, seq: int) -> list[tuple[int, Lie, _Due]]:
    rows = []
    tells = 0
    for index, entry in enumerate(ledger if isinstance(ledger, list) else []):
        lie = _load(entry)
        if lie is None:
            continue
        due = _due(lie, seq)
        if due.tell:
            tells += 1
            due = due._replace(tell=tells <= MAX_TELLS_PER_CHAPTER)
        rows.append((index, lie, due))
    return rows


def lies_for_planners(ledger: Any, chapter_seq: int) -> dict[str, list[dict[str, Any]]]:
    """This chapter's part of the ledger, truth included. Empty groups are left out."""
    groups: dict[str, list[dict[str, Any]]] = {"tell": [], "setup": [], "clue": [], "expose": [], "standing": []}
    for _, lie, due in _schedule(ledger, chapter_seq):
        known = {"speaker": lie.speaker, "claim": lie.claim, "truth": lie.truth}

        def item(suffix: str, planned: int, **extra: Any) -> dict[str, Any]:
            late = {"late": True} if planned < chapter_seq else {}
            return {"item_id": f"{lie.lie_id}:{suffix}", **known, **extra, **late}

        if due.tell:
            groups["tell"].append(item("tell", lie.tell_chapter, motive=lie.motive))
        for n in due.setups:
            # The lie may not have been told yet, so nobody learns here what this fact is for.
            setup = lie.clues[n].setup
            late = {"late": True} if setup.chapter < chapter_seq else {}
            groups["setup"].append({"item_id": f"{lie.lie_id}:setup{n + 1}", "detail": setup.detail, **late})
        for n in due.clues:
            misreading = {"misreading": lie.misreading} if lie.reader_first else {}
            groups["clue"].append(item(f"clue{n + 1}", lie.clues[n].chapter, detail=lie.clues[n].detail, **misreading))
        if due.expose:
            shown = [clue for clue in lie.clues if clue.shown_in is not None]
            seen: dict[str, str] = {}
            for step in (step for clue in shown for step in (clue.setup, clue) if step is not None):
                seen.setdefault(_key(step.detail), step.detail)
            groups["expose"].append(item("expose", lie.expose_chapter, motive=lie.motive, clues_seen=list(seen.values())))
        elif lie.told_in is not None and lie.exposed_in is None:
            groups["standing"].append({**known, "expose_chapter": lie.expose_chapter})
    return {name: items for name, items in groups.items() if items}


_WRITER_FIELDS = {
    "tell": ("speaker", "claim"),
    "setup": ("detail",),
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


def without_truth(story_graph: dict[str, Any]) -> dict[str, Any]:
    """The story plan for an agent whose own words reach the page: who will lie and what they say."""
    ledger = story_graph.get("lie_ledger")
    if not ledger:
        return story_graph
    lies = [lie for lie in map(_load, ledger if isinstance(ledger, list) else []) if lie is not None]
    return {**story_graph, "lie_ledger": [{"speaker": lie.speaker, "claim": lie.claim} for lie in lies]}


def _reported(checks: Any) -> dict[str, Any]:
    """The reviewer's findings by item id, from an object or a list of objects."""
    if isinstance(checks, list):
        checks = {c["item_id"]: c for c in checks if isinstance(c, dict) and isinstance(c.get("item_id"), str)}
    if not isinstance(checks, dict):
        return {}
    return {
        str(key).strip().upper(): value.get("status", value.get("on_page")) if isinstance(value, dict) else value
        for key, value in checks.items()
    }


def _found(status: Any) -> bool:
    words = re.sub(r"[\W_]+", " ", str(status)).strip().lower()
    return re.match(r"(on (the )?page|yes|true|present|found)\b", words) is not None


def record_chapter(ledger: Any, chapter_seq: int, checks: Any = None) -> list[Any]:
    """Mark what the published chapter used.

    An item the reviewer does not mention counts as used, since the chapter passed. One reported
    with any status other than "on_page" stays due.
    """
    reported = _reported(checks)
    updated = list(ledger) if isinstance(ledger, list) else []

    def on_page(lie: Lie, suffix: str) -> bool:
        item_id = f"{lie.lie_id}:{suffix}"
        used = item_id.upper() not in reported or _found(reported[item_id.upper()])
        if not used:
            logger.warning("%s was not on the page in chapter %d (%r); it stays due",
                           item_id, chapter_seq, reported[item_id.upper()])
        return used

    for index, lie, due in _schedule(ledger, chapter_seq):
        if due.tell and on_page(lie, "tell"):
            lie.told_in = chapter_seq
        for n in due.setups:
            if on_page(lie, f"setup{n + 1}"):
                lie.clues[n].setup.shown_in = chapter_seq
        for n in due.clues:
            if on_page(lie, f"clue{n + 1}"):
                lie.clues[n].shown_in = chapter_seq
        if due.expose and on_page(lie, "expose"):
            lie.exposed_in = chapter_seq
        updated[index] = lie.model_dump()
    return updated
