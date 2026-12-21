import json
import logging
import re
from pathlib import Path
from typing import Any

from ai_novel.memory.l2_store import coerce_ams_business, read_ams_envelope
from ai_novel.models import TimelineEvent, TimeJump, FlashbackAnnotation, SnapshotData
from ai_novel.utils import atomic_write_json

logger = logging.getLogger(__name__)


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


class TimelineEngine:
    """Manages event chronology, time jumps, flashbacks, and per-chapter snapshots."""

    def __init__(self, project_root: Path | str):
        self.root = Path(project_root)
        self.timeline_dir = self.root / "l2_nusg"
        self.timeline_dir.mkdir(parents=True, exist_ok=True)
        self.snapshots_dir = self.timeline_dir / "snapshots"
        self.snapshots_dir.mkdir(parents=True, exist_ok=True)
        self._events_path = self.timeline_dir / "Timeline_Engine.json"
        self._ams_envelope: dict[str, Any] | None = None

    def load(self) -> dict[str, Any]:
        default = {"calendar": {}, "events": [], "time_jumps": [], "flashback_registry": []}
        if not self._events_path.exists():
            self._ams_envelope = None
            return default
        data = json.loads(self._events_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"Timeline file is not a JSON object: {self._events_path}")
        envelope, business = coerce_ams_business(data, default)
        self._ams_envelope = envelope
        return business

    def save(self, data: dict[str, Any]) -> None:
        envelope = self._ams_envelope if self._ams_envelope is not None else read_ams_envelope(self._events_path)
        if envelope is not None:
            envelope["payload"] = data
            self._ams_envelope = envelope
            data = envelope
        atomic_write_json(self._events_path, data, ensure_ascii=False)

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
    ) -> str:
        data = self.load()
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
        self.save(data)
        return eid

    def add_time_jump(
        self,
        from_chapter: str,
        to_chapter: str,
        duration: str,
        reason: str = "",
        state_freeze: dict[str, dict[str, Any]] | None = None,
    ) -> str:
        data = self.load()
        jid = f"TJ_{len(data['time_jumps']) + 1:03d}"
        jump = TimeJump(
            jump_id=jid,
            between=[from_chapter, to_chapter],
            duration=duration,
            reason=reason,
            state_freeze=state_freeze or {},
        )
        data["time_jumps"].append(jump.model_dump())
        self.save(data)
        return jid

    def add_flashback(
        self,
        present_chapter: str,
        story_time: str,
        pov_character: str,
        trigger: str = "",
        duration: str = "partial_scene",
        key_revelation: str = "",
    ) -> str:
        data = self.load()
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
        self.save(data)
        return fid

    def store_snapshot(self, chapter: str, story_time: str, character_states: dict[str, dict[str, Any]], world_state: dict[str, Any], active_seeds: list[str]) -> None:
        ss = SnapshotData(
            snapshot_id=f"SS_{chapter}",
            chapter=chapter,
            story_time=story_time,
            characters=character_states,
            world_snapshot=world_state,
            seeds_active=active_seeds,
        )
        path = self.snapshots_dir / f"SS_{chapter}.json"
        atomic_write_json(path, ss.model_dump(), ensure_ascii=False)

    def get_snapshot(self, chapter: str) -> dict[str, Any] | None:
        path = self.snapshots_dir / f"SS_{chapter}.json"
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def get_events_since(self, chapter: str, event_type: str | None = None) -> list[dict[str, Any]]:
        data = self.load()
        events = data.get("events", [])

        def chapter_number(value: Any) -> int | None:
            match = re.search(r"(\d+)\s*$", str(value or ""))
            return int(match.group(1)) if match else None

        target = chapter_number(chapter)
        if target is None:
            result = []
        else:
            result = [
                e for e in events
                if isinstance(e, dict)
                and (num := chapter_number(e.get("chapter"))) is not None
                and num > target
            ]
        if event_type:
            result = [e for e in result if e.get("event_type") == event_type]
        return result
