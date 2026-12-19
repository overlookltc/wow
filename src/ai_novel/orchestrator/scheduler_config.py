"""Global scheduler configuration stored as scheduler_config.json in workspace root."""

import json
from pathlib import Path
from typing import Any

DEFAULT_TIMEZONE = "America/Los_Angeles"

DEFAULT_CONFIG: dict[str, Any] = {
    "cooldown_minutes": 5,
    "timezone": DEFAULT_TIMEZONE,
    "lock_timeout_minutes": 30,
    "default_window_hours": 4,
}


class SchedulerConfig:
    def __init__(self, config_path: Path):
        self.path = config_path
        self._cache: dict[str, Any] | None = None

    @classmethod
    def load(cls, workspace_root: Path, create_if_missing: bool = False) -> "SchedulerConfig":
        path = workspace_root / "scheduler_config.json"
        cfg = cls(path)
        if not path.exists():
            if create_if_missing:
                cfg.save(DEFAULT_CONFIG)
            else:
                cfg._cache = dict(DEFAULT_CONFIG)
                return cfg
        cfg._cache = cfg.read()
        return cfg

    def read(self) -> dict[str, Any]:
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, FileNotFoundError):
            return dict(DEFAULT_CONFIG)

    def save(self, data: dict[str, Any]) -> None:
        from ai_novel.utils import atomic_write_json
        self.path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(self.path, data, indent=2, ensure_ascii=False)
        self._cache = data

    @property
    def cooldown_minutes(self) -> int:
        return (self._cache or {}).get("cooldown_minutes", DEFAULT_CONFIG["cooldown_minutes"])

    @property
    def lock_timeout_seconds(self) -> float:
        minutes = (self._cache or {}).get("lock_timeout_minutes", DEFAULT_CONFIG["lock_timeout_minutes"])
        return float(minutes) * 60.0

    @property
    def default_window_hours(self) -> int:
        return (self._cache or {}).get("default_window_hours", DEFAULT_CONFIG["default_window_hours"])

    @property
    def timezone(self) -> str:
        return (self._cache or {}).get("timezone", DEFAULT_CONFIG["timezone"])
