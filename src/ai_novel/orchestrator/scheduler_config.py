"""Global scheduler configuration stored as scheduler_config.json in workspace root."""

import json
import math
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
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError, UnicodeDecodeError):
            return dict(DEFAULT_CONFIG)
        if not isinstance(raw, dict):
            return dict(DEFAULT_CONFIG)
        result = dict(DEFAULT_CONFIG)
        for key, default in DEFAULT_CONFIG.items():
            if key not in raw:
                continue
            value = raw[key]
            if key == "timezone":
                if isinstance(value, str) and value.strip():
                    result[key] = value
            elif isinstance(value, (int, float)) and not isinstance(value, bool):
                try:
                    finite = math.isfinite(value)
                except (TypeError, OverflowError):
                    continue
                if not finite:
                    continue
                if key == "cooldown_minutes" and value < 0:
                    continue
                if key in ("lock_timeout_minutes", "default_window_hours") and value <= 0:
                    continue
                result[key] = value
        return result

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
