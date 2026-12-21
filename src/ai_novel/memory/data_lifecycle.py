"""PostgreSQL-backed hot/cold archive manager for ``l2_archives``."""
from __future__ import annotations

import json
import logging
from contextlib import contextmanager
from typing import Any, Iterator

import psycopg
from psycopg.types.json import Jsonb

from ai_novel.db.pg_pool import PGPool
from ai_novel.utils import validate_path_segment

logger = logging.getLogger(__name__)

_HOT_WINDOWS: dict[str, int] = {
    "appearance_log": 20,
    "state_changes": 20,
    "events": 50,
    "chapter_assignments": 20,
    "status_history": 5,
}


def _strict_json_dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def _canonical_entry_key(entry: Any) -> str:
    return json.dumps(entry, sort_keys=True, ensure_ascii=False, allow_nan=False)


@contextmanager
def _read_conn(conn: psycopg.Connection[Any] | None) -> Iterator[psycopg.Connection[Any]]:
    if conn is not None:
        yield conn
        return
    with PGPool.connection() as pooled:
        yield pooled


@contextmanager
def _write_conn(conn: psycopg.Connection[Any] | None) -> Iterator[psycopg.Connection[Any]]:
    if conn is not None:
        yield conn
        return
    with PGPool.transaction() as pooled:
        yield pooled


class DataLifecycle:
    """Manages hot/cold archive separation for linearly growing L2 data arrays."""

    def __init__(self, project_id: str):
        self.project_id = validate_path_segment(project_id, field_name="project_id")

    def archive_if_needed(
        self,
        module_name: str,
        array_field: str,
        entries: list[dict[str, Any]],
        conn: psycopg.Connection[Any] | None = None,
    ) -> list[dict[str, Any]]:
        safe_module = validate_path_segment(module_name, field_name="module_name")
        safe_field = validate_path_segment(array_field, field_name="array_field")
        window = _HOT_WINDOWS.get(safe_field)
        if window is None or len(entries) <= window:
            return entries

        to_archive = entries[:-window]
        hot = entries[-window:]

        with _write_conn(conn) as c:
            c.execute(
                """
                INSERT INTO l2_archives (project_id, module_name, array_field, entries, summary)
                VALUES (%s, %s, %s, '[]'::jsonb, '{}'::jsonb)
                ON CONFLICT (project_id, module_name, array_field) DO NOTHING
                """,
                (self.project_id, safe_module, safe_field),
            )
            row = c.execute(
                """
                SELECT entries
                FROM l2_archives
                WHERE project_id = %s AND module_name = %s AND array_field = %s
                FOR UPDATE
                """,
                (self.project_id, safe_module, safe_field),
            ).fetchone()
            existing: list[dict[str, Any]] = list(row["entries"] or []) if row is not None else []

            seen = {_canonical_entry_key(entry) for entry in existing}
            for entry in to_archive:
                key = _canonical_entry_key(entry)
                if key not in seen:
                    existing.append(entry)
                    seen.add(key)

            summary = self._aggregate(existing)
            c.execute(
                """
                INSERT INTO l2_archives (project_id, module_name, array_field, entries, summary)
                VALUES (%s, %s, %s, %s, %s)
                ON CONFLICT (project_id, module_name, array_field) DO UPDATE SET
                    entries = EXCLUDED.entries,
                    summary = EXCLUDED.summary
                """,
                (
                    self.project_id,
                    safe_module,
                    safe_field,
                    Jsonb(existing, dumps=_strict_json_dumps),
                    Jsonb(summary, dumps=_strict_json_dumps),
                ),
            )

        logger.info("Archived %d %s entries from %s", len(to_archive), safe_field, safe_module)
        return hot

    def get_full_archive(
        self,
        module_name: str,
        array_field: str,
        conn: psycopg.Connection[Any] | None = None,
    ) -> list[dict[str, Any]]:
        safe_module = validate_path_segment(module_name, field_name="module_name")
        safe_field = validate_path_segment(array_field, field_name="array_field")
        with _read_conn(conn) as c:
            row = c.execute(
                """
                SELECT entries
                FROM l2_archives
                WHERE project_id = %s AND module_name = %s AND array_field = %s
                """,
                (self.project_id, safe_module, safe_field),
            ).fetchone()
        return list(row["entries"] or []) if row is not None else []

    def get_archive_summary(
        self,
        module_name: str,
        array_field: str,
        conn: psycopg.Connection[Any] | None = None,
    ) -> dict[str, Any]:
        safe_module = validate_path_segment(module_name, field_name="module_name")
        safe_field = validate_path_segment(array_field, field_name="array_field")
        with _read_conn(conn) as c:
            row = c.execute(
                """
                SELECT summary
                FROM l2_archives
                WHERE project_id = %s AND module_name = %s AND array_field = %s
                """,
                (self.project_id, safe_module, safe_field),
            ).fetchone()
        return dict(row["summary"] or {}) if row is not None else {}

    @staticmethod
    def _aggregate(entries: list[dict[str, Any]]) -> dict[str, Any]:
        first = entries[0] if entries else {}
        last = entries[-1] if entries else {}
        return {
            "count": len(entries),
            "first_entry": first.get("chapter", first.get("chapter_id", "")),
            "last_entry": last.get("chapter", last.get("chapter_id", "")),
        }
