"""Global scheduler configuration stored in the PostgreSQL ``scheduler_config`` table."""
from __future__ import annotations

import json
import math
from typing import Any

import psycopg
from psycopg.types.json import Jsonb

from ai_novel.db.pg_pool import PGPool

DEFAULT_TIMEZONE = "America/Los_Angeles"

DEFAULT_CONFIG: dict[str, Any] = {
    "cooldown_minutes": 5.0,
    "timezone": DEFAULT_TIMEZONE,
    "lock_timeout_minutes": 30.0,
    "default_window_hours": 4.0,
}

_CORE_KEYS = frozenset(DEFAULT_CONFIG.keys())


def _strict_json_dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def _is_valid_number(key: str, value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        if not math.isfinite(value):
            return False
    except (TypeError, OverflowError):
        return False
    if key == "cooldown_minutes":
        return value >= 0
    if key in ("lock_timeout_minutes", "default_window_hours"):
        return value > 0
    return True


def _sanitize_row(row: dict[str, Any] | None) -> dict[str, Any]:
    """Normalize a database row into config dict, falling back on invalid values."""
    result = dict(DEFAULT_CONFIG)
    extra: dict[str, Any] = {}
    if isinstance(row, dict):
        tz_val = row.get("timezone")
        if isinstance(tz_val, str) and tz_val.strip():
            result["timezone"] = tz_val.strip()
        for key in ("cooldown_minutes", "lock_timeout_minutes", "default_window_hours"):
            val = row.get(key)
            if _is_valid_number(key, val):
                result[key] = float(val)
        raw_extra = row.get("extra")
        if isinstance(raw_extra, dict):
            extra = dict(raw_extra)
    result["extra"] = extra
    return result


def _validate_for_save(data: dict[str, Any]) -> dict[str, Any]:
    """Strictly validate configuration payload before persisting to PostgreSQL."""
    if not isinstance(data, dict):
        raise ValueError(f"scheduler config must be a dict, got {type(data).__name__}.")

    normalized = dict(DEFAULT_CONFIG)
    if "timezone" in data:
        tz_val = data["timezone"]
        if not isinstance(tz_val, str) or not tz_val.strip():
            raise ValueError(f"timezone must be a non-empty string, got {tz_val!r}.")
        normalized["timezone"] = tz_val.strip()

    for key in ("cooldown_minutes", "lock_timeout_minutes", "default_window_hours"):
        if key not in data:
            continue
        value = data[key]
        if not _is_valid_number(key, value):
            rule = ">= 0" if key == "cooldown_minutes" else "> 0"
            raise ValueError(
                f"{key} must be a finite non-boolean number {rule}, got {value!r}."
            )
        normalized[key] = float(value)

    extra: dict[str, Any] = {}
    if "extra" in data:
        raw_extra = data["extra"]
        if not isinstance(raw_extra, dict):
            raise ValueError(f"extra must be a dict, got {type(raw_extra).__name__}.")
        extra.update(raw_extra)
    for key, value in data.items():
        if key not in _CORE_KEYS and key != "extra":
            extra[key] = value
    # Reject NaN / Infinity / -Infinity in extra JSONB at the boundary.
    _strict_json_dumps(extra)
    normalized["extra"] = extra
    return normalized


class SchedulerConfig:
    """Single-row (``id = 1``) PostgreSQL-backed global scheduler configuration."""

    def __init__(self, cache: dict[str, Any] | None = None):
        self._cache: dict[str, Any] = (
            dict(cache) if cache is not None else {**DEFAULT_CONFIG, "extra": {}}
        )

    @classmethod
    def load(
        cls,
        *,
        create_if_missing: bool = False,
        conn: psycopg.Connection[Any] | None = None,
    ) -> "SchedulerConfig":
        cfg = cls()
        if create_if_missing:
            if conn is not None:
                conn.execute(
                    "INSERT INTO scheduler_config (id) VALUES (1) ON CONFLICT (id) DO NOTHING"
                )
            else:
                with PGPool.transaction() as c:
                    c.execute(
                        "INSERT INTO scheduler_config (id) VALUES (1) ON CONFLICT (id) DO NOTHING"
                    )
        cfg._cache = cfg.read(conn=conn)
        return cfg

    def read(self, conn: psycopg.Connection[Any] | None = None) -> dict[str, Any]:
        query = (
            "SELECT id, timezone, cooldown_minutes, lock_timeout_minutes, "
            "default_window_hours, extra, updated_at "
            "FROM scheduler_config WHERE id = 1"
        )
        if conn is not None:
            row = conn.execute(query).fetchone()
        else:
            with PGPool.connection() as c:
                row = c.execute(query).fetchone()
        result = _sanitize_row(row)
        self._cache = dict(result)
        return result

    def save(
        self,
        data: dict[str, Any],
        conn: psycopg.Connection[Any] | None = None,
    ) -> dict[str, Any]:
        validated = _validate_for_save(data)
        sql = """
            INSERT INTO scheduler_config (
                id, timezone, cooldown_minutes, lock_timeout_minutes,
                default_window_hours, extra
            )
            VALUES (1, %s, %s, %s, %s, %s)
            ON CONFLICT (id) DO UPDATE SET
                timezone = EXCLUDED.timezone,
                cooldown_minutes = EXCLUDED.cooldown_minutes,
                lock_timeout_minutes = EXCLUDED.lock_timeout_minutes,
                default_window_hours = EXCLUDED.default_window_hours,
                extra = EXCLUDED.extra
        """
        params = (
            validated["timezone"],
            validated["cooldown_minutes"],
            validated["lock_timeout_minutes"],
            validated["default_window_hours"],
            Jsonb(validated["extra"], dumps=_strict_json_dumps),
        )
        if conn is not None:
            conn.execute(sql, params)
        else:
            with PGPool.transaction() as c:
                c.execute(sql, params)
        self._cache = dict(validated)
        return dict(validated)

    @property
    def cooldown_minutes(self) -> float:
        return float(self._cache.get("cooldown_minutes", DEFAULT_CONFIG["cooldown_minutes"]))

    @property
    def lock_timeout_seconds(self) -> float:
        minutes = self._cache.get(
            "lock_timeout_minutes", DEFAULT_CONFIG["lock_timeout_minutes"]
        )
        return float(minutes) * 60.0

    @property
    def default_window_hours(self) -> float:
        return float(
            self._cache.get("default_window_hours", DEFAULT_CONFIG["default_window_hours"])
        )

    @property
    def timezone(self) -> str:
        return str(self._cache.get("timezone", DEFAULT_CONFIG["timezone"]))

    @property
    def extra(self) -> dict[str, Any]:
        raw = self._cache.get("extra")
        return dict(raw) if isinstance(raw, dict) else {}
