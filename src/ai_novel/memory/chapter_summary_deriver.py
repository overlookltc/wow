import logging
from typing import Any

from ai_novel.models import (
    ChapterSummary,
    KeyEvent,
    CharacterDelta,
    StateChanges,
)
from ai_novel.utils import shorten

logger = logging.getLogger(__name__)

# About as long as the summaries and event outcomes the novelist writes itself.
_SUMMARY_CHARS = 1000
_OUTCOME_CHARS = 300

_EVENT_TYPE_MAP = {
    "SETUP": "discovery",
    "CONFRONTATION": "confrontation",
    "RESOLUTION": "resolution",
    "CLIFFHANGER": "other",
}


def derive_chapter_summary(
    beat_sheet: dict[str, Any] | None,
    n3_audit: dict[str, Any] | None,
    chapter_id: str,
    chapter_title: str = "",
) -> ChapterSummary | None:
    if not beat_sheet:
        return None

    key_beats = beat_sheet.get("key_beats") or []
    if not isinstance(key_beats, list):
        key_beats = []
    structural_role = beat_sheet.get("structural_role")
    if not isinstance(structural_role, str):
        structural_role = ""

    summary_text = " ".join(_as_sentence(str(b)) for b in key_beats[:6] if str(b).strip())

    limited_beats = key_beats[:5]
    events: list[KeyEvent] = []
    for i, beat in enumerate(limited_beats):
        events.append(KeyEvent(
            event_type=_infer_event_type(structural_role, i, len(limited_beats)),
            characters_involved=_extract_chars(beat_sheet),
            outcome=shorten(str(beat), _OUTCOME_CHARS),
        ))

    deltas: list[CharacterDelta] = []
    n3 = n3_audit if isinstance(n3_audit, dict) else {}
    character_states = n3.get("character_states")
    if not isinstance(character_states, dict):
        character_states = {}
    for char_name, state in character_states.items():
        if isinstance(state, dict):
            deltas.append(CharacterDelta(
                id=char_name,
                stress_level=_text(state.get("stress_level")),
                arc_stage_progress=_text(state.get("moral_alignment_shift")),
                relationship_change=_text(state.get("relationship_delta")),
            ))

    # Extract new characters from Agent 3's detection
    new_chars = n3.get("new_characters_detected")
    if not isinstance(new_chars, list):
        new_chars = []
    new_elements = [
        f"New character: {c.get('name', '')} ({c.get('role', 'cameo')})"
        for c in new_chars if isinstance(c, dict) and c.get("name")
    ]

    return ChapterSummary(
        chapter_id=chapter_id,
        title=chapter_title,
        summary_200=shorten(summary_text, _SUMMARY_CHARS),
        key_events=events,
        state_changes=StateChanges(character_deltas=deltas),
        new_elements=new_elements,
    )


def _as_sentence(beat: str) -> str:
    """End the beat with a period, so later compression can cut between beats."""
    text = beat.strip()
    ended = text.rstrip("\"'”’)").endswith((".", "!", "?", "…"))
    return text if ended else f"{text}."


def _text(value: Any) -> str:
    if value is None:
        return ""
    return value if isinstance(value, str) else str(value)


def _infer_event_type(role: str, index: int, total: int) -> str:
    mapped = _EVENT_TYPE_MAP.get(role.upper(), "other")
    if index == total - 1 and mapped == "confrontation":
        return "transformation"
    return mapped


def _extract_chars(beat_sheet: dict[str, Any]) -> list[str]:
    assets = beat_sheet.get("character_assets_used", [])
    if isinstance(assets, list):
        return [str(a) for a in assets[:3] if a]
    return []
