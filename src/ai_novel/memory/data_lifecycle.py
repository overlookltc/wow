import json
import logging
from pathlib import Path
from typing import Any

from ai_novel.utils import atomic_write_json

logger = logging.getLogger(__name__)

_HOT_WINDOWS: dict[str, int] = {
    "appearance_log": 20,
    "state_changes": 20,
    "events": 50,
    "chapter_assignments": 20,
    "status_history": 5,
}


class DataLifecycle:
    """Manages hot/cold archive separation for linearly growing L2 data arrays."""

    def __init__(self, project_root: Path | str):
        self.root = Path(project_root)
        self.nusg_dir = self.root / "l2_nusg"
        self.archive_dir = self.nusg_dir / "archive"
        self.archive_dir.mkdir(parents=True, exist_ok=True)

    def archive_if_needed(self, module_name: str, array_field: str, entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
        window = _HOT_WINDOWS.get(array_field)
        if window is None or len(entries) <= window:
            return entries

        to_archive = entries[:-window]
        hot = entries[-window:]

        archive_path = self.archive_dir / f"{module_name}_{array_field}_full.json"
        existing: list[dict[str, Any]] = []
        if archive_path.exists():
            existing = json.loads(archive_path.read_text(encoding="utf-8"))

        seen = {json.dumps(entry, sort_keys=True, ensure_ascii=False) for entry in existing}
        for entry in to_archive:
            key = json.dumps(entry, sort_keys=True, ensure_ascii=False)
            if key not in seen:
                existing.append(entry)
                seen.add(key)
        atomic_write_json(archive_path, existing, ensure_ascii=False)

        summary = self._aggregate(to_archive)
        summary_path = self.archive_dir / f"{module_name}_{array_field}_summary.json"
        atomic_write_json(summary_path, summary, ensure_ascii=False)

        logger.info("Archived %d %s entries from %s", len(to_archive), array_field, module_name)
        return hot

    def get_full_archive(self, module_name: str, array_field: str) -> list[dict[str, Any]]:
        archive_path = self.archive_dir / f"{module_name}_{array_field}_full.json"
        if not archive_path.exists():
            return []
        return json.loads(archive_path.read_text(encoding="utf-8"))

    @staticmethod
    def _aggregate(entries: list[dict[str, Any]]) -> dict[str, Any]:
        first = entries[0] if entries else {}
        last = entries[-1] if entries else {}
        return {
            "count": len(entries),
            "first_entry": first.get("chapter", first.get("chapter_id", "")),
            "last_entry": last.get("chapter", last.get("chapter_id", "")),
        }
