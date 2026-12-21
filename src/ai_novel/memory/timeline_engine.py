"""PostgreSQL-backed timeline engine storing state in ``l2_documents`` via ``L2Store``."""
from __future__ import annotations

import copy
import logging
import re
from datetime import datetime, timezone
from typing import Any

import psycopg

from ai_novel.memory.l2_store import L2Store
from ai_novel.models import AMSDocument, FlashbackAnnotation, SnapshotData, TimeJump, TimelineEvent
from ai_novel.utils import validate_path_segment

logger = logging.getLogger(__name__)

_MODULE_NAME = "Timeline_Engine"
_SNAPSHOT_PREFIX = "Timeline_Snapshot_"
_DEFAULT_PAYLOAD: dict[str, Any] = {
    "calendar": {},
    "events": [],
    "time_jumps": [],
    "flashback_registry": [],
}


def _next_event_id(events: list[dict[str, Any]]) -> str:
    highest = 0
    for event in events:
        raw = str(event.get("event_id", ""))
        if not raw.startswith("EVT_"):
            continue
        try:
            highest = max(highest, int(raw.split("_", 1)[1]))
        except ValueError:
            continue
    return f"EVT_{highest + 1:03d}"


def _snapshot_module_name(chapter: str) -> str:
    safe_chapter = validate_path_segment(chapter, field_name="chapter")
    return validate_path_segment(f"{_SNAPSHOT_PREFIX}{safe_chapter}", field_name="snapshot_module")


class TimelineEngine:
    """Manages event chronology, time jumps, flashbacks, and per-chapter snapshots."""

    def __init__(self, project_id: str):
        self.project_id = validate_path_segment(project_id, field_name="project_id")
        self._l2 = L2Store(self.project_id)

    def load(self, conn: psycopg.Connection[Any] | None = None) -> dict[str, Any]:
        doc = self._l2.read(_MODULE_NAME, conn=conn)
        default = copy.deepcopy(_DEFAULT_PAYLOAD)
        if doc is None:
            return default
        business = dict(doc.payload)
        for key, value in default.items():
            if key not in business:
                business[key] = value
        return business

    def save(
        self,
        data: dict[str, Any],
        conn: psycopg.Connection[Any] | None = None,
    ) -> None:
        if not isinstance(data, dict):
            raise ValueError(f"Timeline payload must be a dict, got {type(data).__name__}")
        # Fail closed if the existing row is corrupt instead of overwriting it silently.
        self._l2.read(_MODULE_NAME, conn=conn)
        doc = AMSDocument(
            agent_id="timeline-engine",
            module_name=_MODULE_NAME,
            module_type="L2_GLOBAL_STATE",
            update_timestamp=datetime.now(timezone.utc),
            updated_by="timeline-engine",
            payload=data,
        )
        self._l2.write(doc, conn=conn)

    def add_event(
        self,
        chapter: str,
        story_time: str = "",
        event_type: str = "",
        description: str = "",
        characters: list[str] | None = None,
        location: str = "",
        is_flashback: bool = False,
        flashback_depth: int = 0,
        parent_event: str | None = None,
        conn: psycopg.Connection[Any] | None = None,
    ) -> str:
        data = self.load(conn=conn)
        eid = _next_event_id(data["events"])
        event = TimelineEvent(
            event_id=eid,
            chapter=chapter,
            story_time=story_time,
            event_type=event_type,
            description=description,
            characters=characters or [],
            location=location,
            is_flashback=is_flashback,
            flashback_depth=flashback_depth,
            parent_event=parent_event,
        )
        data["events"].append(event.model_dump())
        self.save(data, conn=conn)
        return eid

    def add_time_jump(
        self,
        from_chapter: str,
        to_chapter: str,
        duration: str,
        reason: str = "",
        state_freeze: dict[str, dict[str, Any]] | None = None,
        conn: psycopg.Connection[Any] | None = None,
    ) -> str:
        data = self.load(conn=conn)
        jid = f"TJ_{len(data['time_jumps']) + 1:03d}"
        jump = TimeJump(
            jump_id=jid,
            between=[from_chapter, to_chapter],
            duration=duration,
            reason=reason,
            state_freeze=state_freeze or {},
        )
        data["time_jumps"].append(jump.model_dump())
        self.save(data, conn=conn)
        return jid

    def add_flashback(
        self,
        present_chapter: str,
        story_time: str,
        pov_character: str,
        trigger: str = "",
        duration: str = "partial_scene",
        key_revelation: str = "",
        conn: psycopg.Connection[Any] | None = None,
    ) -> str:
        data = self.load(conn=conn)
        fid = f"FB_{len(data['flashback_registry']) + 1:03d}"
        fb = FlashbackAnnotation(
            flashback_id=fid,
            present_chapter=present_chapter,
            story_time_of_flashback=story_time,
            pov_character=pov_character,
            trigger=trigger,
            duration=duration,
            key_revelation=key_revelation,
        )
        data.setdefault("flashback_registry", []).append(fb.model_dump())
        self.save(data, conn=conn)
        return fid

    def store_snapshot(
        self,
        chapter: str,
        story_time: str,
        character_states: dict[str, dict[str, Any]],
        world_state: dict[str, Any],
        active_seeds: list[str],
        conn: psycopg.Connection[Any] | None = None,
    ) -> None:
        ss = SnapshotData(
            snapshot_id=f"SS_{chapter}",
            chapter=chapter,
            story_time=story_time,
            characters=character_states,
            world_snapshot=world_state,
            seeds_active=active_seeds,
        )
        doc = AMSDocument(
            agent_id="timeline-engine",
            module_name=_snapshot_module_name(chapter),
            module_type="L2_GLOBAL_STATE",
            update_timestamp=datetime.now(timezone.utc),
            updated_by="timeline-engine",
            payload=ss.model_dump(mode="json"),
        )
        self._l2.write(doc, conn=conn)

    def get_snapshot(
        self,
        chapter: str,
        conn: psycopg.Connection[Any] | None = None,
    ) -> dict[str, Any] | None:
        doc = self._l2.read(_snapshot_module_name(chapter), conn=conn)
        return dict(doc.payload) if doc is not None else None

    def get_events_since(
        self,
        chapter: str,
        event_type: str | None = None,
        conn: psycopg.Connection[Any] | None = None,
    ) -> list[dict[str, Any]]:
        data = self.load(conn=conn)
        events = data.get("events", [])

        def chapter_number(value: Any) -> int | None:
            match = re.search(r"(\d+)\s*$", str(value or ""))
            return int(match.group(1)) if match else None

        target = chapter_number(chapter)
        if target is None:
            result = []
        else:
            result = [
                e
                for e in events
                if isinstance(e, dict)
                and (num := chapter_number(e.get("chapter"))) is not None
                and num > target
            ]
        if event_type:
            result = [e for e in result if e.get("event_type") == event_type]
        return result
