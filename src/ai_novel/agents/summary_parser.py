"""Lenient parsing of N7's [SUMMARY_JSON] block into a ChapterSummary.

Real model output often uses near-miss shapes (``{"seed": ..., "status": ...}``
instead of ``{"id", "old_status", "new_status"}``, objects in ``new_elements``).
Rejecting the whole summary for that throws away the model's account of what
it actually wrote, so we map common variants and drop only the items that
still don't fit.
"""
from __future__ import annotations

import json
import logging
import re
from typing import Any, Callable

from pydantic import ValidationError

from ai_novel.models import (
    ChapterSummary,
    CharacterDelta,
    Claim,
    KeyEvent,
    LocationDelta,
    SeedDelta,
    StateChanges,
)

from ai_novel.utils import is_placeholder

logger = logging.getLogger(__name__)

# Prompt-template values the model sometimes echoes back verbatim.
_PLACEHOLDER_TITLES = {"string", "title"}
RECORD_MARKER = "[SUMMARY_JSON]"
_MARKER_LINE = re.compile(r"^[*_`#> \t]*\[?[ \t]*summary[ _]json[ \t]*\]?[*_`: \t]*$", re.IGNORECASE | re.MULTILINE)
_UNMARKED_RECORD = re.compile(r'\n\s*(?:```(?:json)?\s*)?\{\s*"(?:chapter_id|title|summary_200)"\s*:')
_DASH = r"[\s:.\u2013\u2014-]*"
_CHAPTER_LABEL = re.compile(rf"[*_#>\s]*part\s+1{_DASH}the\s+chapter[.:*_\s]*", re.IGNORECASE)
_RECORD_LABEL = re.compile(rf"[*_#>\s]*part\s+2(?:{_DASH}(?:the\s+)?(?:chapter\s+)?record)?[.:*_\s]*", re.IGNORECASE)


def split_record(text: str) -> tuple[str, str]:
    """Separate a chapter from its record, dropping the labels a model may put around them."""
    marker = _MARKER_LINE.search(text)
    unmarked = _UNMARKED_RECORD.search(text)
    if marker:
        prose, record = text[:marker.start()], text[marker.end():]
    elif RECORD_MARKER in text:
        prose, record = text.split(RECORD_MARKER, 1)
    elif unmarked:
        prose, record = text[:unmarked.start()], text[unmarked.start():]
    else:
        prose, record = text, ""
    lines = prose.split("\n")
    while lines and (not lines[-1].strip("*_`#>- \t\r") or _RECORD_LABEL.fullmatch(lines[-1])):
        lines.pop()
    while lines and (not lines[0].strip() or _CHAPTER_LABEL.fullmatch(lines[0])):
        lines.pop(0)
    return "\n".join(lines).rstrip(), record


def _text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        text = value.strip()
        return "" if is_placeholder(text) else text
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    return str(value)


def _first(item: dict[str, Any], *keys: str) -> Any:
    for key in keys:
        if item.get(key) not in (None, ""):
            return item[key]
    return None


def _strings(values: Any) -> list[str]:
    out = []
    for v in values if isinstance(values, list) else []:
        if isinstance(v, dict):
            name = _text(_first(v, "name", "title", "id", "thread"))
            kind = _text(_first(v, "type", "kind"))
            desc = _text(_first(v, "description", "desc", "detail", "note", "status"))
            label = f"{name} ({kind})" if name and kind else (name or kind)
            text = f"{label}: {desc}" if label and desc else (label or desc)
        else:
            text = _text(v)
        if text:
            out.append(text)
    return out


def _key_event(item: Any) -> KeyEvent:
    if isinstance(item, str):
        return KeyEvent(event_type="other", outcome=item)
    chars = item.get("characters_involved") or item.get("characters") or []
    return KeyEvent(
        event_type=_text(_first(item, "event_type", "type")) or "other",
        characters_involved=[_text(c) for c in chars] if isinstance(chars, list) else [_text(chars)],
        location=_text(item.get("location")),
        trigger_seed=_text(_first(item, "trigger_seed", "seed")) or None,
        outcome=_text(_first(item, "outcome", "description", "event", "summary")),
    )


def _character_delta(item: dict[str, Any]) -> CharacterDelta:
    return CharacterDelta(
        id=_text(_first(item, "id", "character", "name", "char_id")),
        stress_level=_text(item.get("stress_level")) or None,
        moral_position=_text(_first(item, "moral_position", "moral_alignment_shift")) or None,
        arc_stage_progress=_text(_first(item, "arc_stage_progress", "arc_progress")) or None,
        location_change=_text(item.get("location_change")) or None,
        relationship_change=_text(item.get("relationship_change")) or None,
    )


def _location_delta(item: dict[str, Any]) -> LocationDelta:
    return LocationDelta(
        id=_text(_first(item, "id", "location", "name", "location_id")),
        status=_text(_first(item, "status", "change", "description", "event")) or None,
        faction_control=_text(item.get("faction_control")) or None,
    )


def _seed_delta(item: dict[str, Any]) -> SeedDelta:
    return SeedDelta(
        id=_text(_first(item, "id", "seed_id", "seed")),
        old_status=_text(_first(item, "old_status", "from", "previous_status")),
        new_status=_text(_first(item, "new_status", "status", "to")),
        note=_text(_first(item, "note", "change", "description", "detail")),
    )


def _claim(item: Any) -> Claim:
    if isinstance(item, dict):
        claim = Claim(speaker=_text(_first(item, "speaker", "character", "name")), claim=_text(_first(item, "claim", "statement", "line")))
    else:
        claim = Claim(claim=_text(item))
    if not claim.claim:
        raise ValueError("no claim")
    return claim


def _items(raw: Any, build: Callable[[Any], Any], field: str, dropped: list[str],
           needs_id: bool = True) -> list[Any]:
    out = []
    for i, item in enumerate(raw if isinstance(raw, list) else []):
        try:
            if needs_id and not isinstance(item, dict):
                raise ValueError("not an object")
            built = build(item)
            if needs_id and not built.id:
                raise ValueError("no id")
            out.append(built)
        except (ValueError, ValidationError, AttributeError, TypeError) as e:
            dropped.append(f"{field}[{i}]: {e.__class__.__name__}")
    return out


def coerce_chapter_summary(data: dict[str, Any], chapter_id: str) -> tuple[ChapterSummary, list[str]]:
    """Build a ChapterSummary from loosely shaped model output.

    Returns the summary and a list of the items that had to be dropped.
    """
    dropped: list[str] = []
    sc = data.get("state_changes") if isinstance(data.get("state_changes"), dict) else {}
    title = _text(data.get("title"))
    summary = ChapterSummary(
        chapter_id=_text(data.get("chapter_id")) or chapter_id,
        title="" if title in _PLACEHOLDER_TITLES else title,
        summary_200=_text(_first(data, "summary_200", "summary")),
        key_events=_items(data.get("key_events"), _key_event, "key_events", dropped, needs_id=False),
        state_changes=StateChanges(
            character_deltas=_items(sc.get("character_deltas"), _character_delta, "character_deltas", dropped),
            location_deltas=_items(sc.get("location_deltas"), _location_delta, "location_deltas", dropped),
            seed_deltas=_items(sc.get("seed_deltas"), _seed_delta, "seed_deltas", dropped),
        ),
        unresolved_threads=_strings(data.get("unresolved_threads")),
        new_elements=_strings(data.get("new_elements")),
        claims=_items(data.get("claims"), _claim, "claims", dropped, needs_id=False),
    )
    return summary, dropped
