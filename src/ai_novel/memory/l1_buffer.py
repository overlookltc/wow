import json
import re
from pathlib import Path
from typing import Any


from ai_novel.models import ChapterSummary
from ai_novel.utils import atomic_write_json


class L1Buffer:
    def __init__(self, project_root: Path | str):
        self.root = Path(project_root)
        self.buffer_dir = self.root / "l1_buffer"
        self.buffer_dir.mkdir(parents=True, exist_ok=True)
        self._beats_path = self.buffer_dir / "beat_sheet_history.json"
        self._events_path = self.buffer_dir / "event_nodes.json"
        self._prose_path = self.buffer_dir / "recent_prose.json"
        self._summaries_path = self.buffer_dir / "chapter_summaries.json"
        for p in [self._beats_path, self._events_path, self._prose_path, self._summaries_path]:
            if not p.exists():
                atomic_write_json(p, {"entries": []} if p == self._summaries_path else {})

    def _load(self, path: Path) -> dict[str, Any]:
        return json.loads(path.read_text(encoding="utf-8"))

    def _save(self, path: Path, data: dict[str, Any]) -> None:
        atomic_write_json(path, data, ensure_ascii=False)

    def append_beat_sheet(self, chapter_id: str, beat_sheet: dict[str, Any], state_deltas: dict[str, Any]) -> None:
        data = self._load(self._beats_path)
        entries = data.get("entries", [])
        entries.append({"chapter_id": chapter_id, "beat_sheet": beat_sheet, "state_deltas": state_deltas})
        data["entries"] = entries[-5:]
        self._save(self._beats_path, data)

    def get_recent_beat_sheets(self, limit: int = 3) -> list[dict[str, Any]]:
        if limit <= 0:
            return []
        data = self._load(self._beats_path)
        return data.get("entries", [])[-limit:]

    def append_event(self, event_text: str) -> None:
        data = self._load(self._events_path)
        entries = data.get("entries", [])
        entries.append(event_text)
        data["entries"] = entries[-15:]
        self._save(self._events_path, data)

    def append_prose(self, chapter_id: str, excerpt: str) -> None:
        data = self._load(self._prose_path)
        entries = data.get("entries", [])
        entries.append({"chapter_id": chapter_id, "excerpt": excerpt})
        data["entries"] = entries[-3:]
        self._save(self._prose_path, data)

    def get_recent_events(self, limit: int = 5) -> list[str]:
        if limit <= 0:
            return []
        data = self._load(self._events_path)
        return data.get("entries", [])[-limit:]

    def get_recent_prose(self, limit: int = 2) -> list[dict[str, Any]]:
        if limit <= 0:
            return []
        data = self._load(self._prose_path)
        return data.get("entries", [])[-limit:]

    def append_chapter_summary(self, summary: ChapterSummary) -> None:
        data = self._load(self._summaries_path)
        entries: list[dict[str, Any]] = data.get("entries", [])
        entries.append(summary.model_dump())
        data["entries"] = entries
        self._save(self._summaries_path, data)

    def get_chapter_summaries(self, chapter_range: tuple[int, int] | None = None) -> list[dict[str, Any]]:
        data = self._load(self._summaries_path)
        entries: list[dict[str, Any]] = data.get("entries", [])
        if chapter_range is None:
            return entries
        start, end = chapter_range
        result: list[dict[str, Any]] = []
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            raw_id = entry.get("chapter_id")
            if not isinstance(raw_id, str):
                continue
            match = re.search(r"(\d+)\s*$", raw_id)
            if match is None:
                continue
            if start <= int(match.group(1)) <= end:
                result.append(entry)
        return result
