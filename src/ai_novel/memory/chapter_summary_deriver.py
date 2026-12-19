import logging
from typing import Any

from ai_novel.models import (
    ChapterSummary,
    KeyEvent,
    CharacterDelta,
    StateChanges,
)

logger = logging.getLogger(__name__)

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
    structural_role = beat_sheet.get("structural_role", "")

    summary_text = "；".join(str(b) for b in key_beats[:6]) if key_beats else ""

    events: list[KeyEvent] = []
    for i, beat in enumerate(key_beats[:5]):
        events.append(KeyEvent(
            event_type=_infer_event_type(structural_role, i, len(key_beats)),
            characters_involved=_extract_chars(beat_sheet),
            outcome=str(beat)[:200],
        ))

    deltas: list[CharacterDelta] = []
    n3 = n3_audit or {}
    for char_name, state in n3.get("character_states", {}).items():
        if isinstance(state, dict):
            deltas.append(CharacterDelta(
                id=char_name,
                stress_level=str(state.get("stress_level", "")),
                arc_stage_progress=str(state.get("moral_alignment_shift", "")),
                relationship_change=str(state.get("relationship_delta", "")),
            ))

    # Extract new characters from Agent 3's detection
    new_chars = n3.get("new_characters_detected", [])
    new_elements = [
        f"新角色: {c.get('name', '')} ({c.get('role', 'cameo')})"
        for c in new_chars if isinstance(c, dict) and c.get("name")
    ]

    return ChapterSummary(
        chapter_id=chapter_id,
        title=chapter_title,
        summary_200=summary_text[:200],
        key_events=events,
        state_changes=StateChanges(character_deltas=deltas),
        new_elements=new_elements,
    )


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
