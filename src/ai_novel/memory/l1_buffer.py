"""PostgreSQL-backed L1 sliding buffer and chapter summaries."""
from __future__ import annotations

import json
import re
from contextlib import contextmanager
from typing import Any, Iterator

import psycopg
from psycopg.types.json import Jsonb

from ai_novel.db.pg_pool import PGPool
from ai_novel.models import ChapterSummary
from ai_novel.utils import validate_path_segment

_BEAT_SHEET_WINDOW = 5
_EVENT_WINDOW = 15
_PROSE_WINDOW = 3
_WINDOW_COLUMNS = frozenset({"beat_sheet_history", "event_nodes", "recent_prose"})


def closing_excerpt(prose: str, max_chars: int = 2500) -> str:
    """The end of a chapter, cut at a paragraph or sentence start, for the next one to follow.

    2,500 characters are about 420 words, a fifth of a chapter.
    """
    text = prose.rstrip()
    if len(text) <= max_chars:
        return text
    tail = text[-max_chars:]
    start = re.search(r"\n+", tail[: max_chars // 2]) or re.search(
        r"(?:[.!?…][\"'”’]?\s+|[。！？][”’」]?)", tail[: max_chars // 2]
    )
    return tail[start.end():] if start else tail


def _strict_json_dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def _extract_chapter_seq(chapter_id: str) -> int:
    if not isinstance(chapter_id, str):
        raise ValueError(f"chapter_id must be a string, got {type(chapter_id).__name__}")
    match = re.search(r"(\d+)\s*$", chapter_id.strip())
    if match is None:
        raise ValueError(f"Cannot extract chapter sequence number from chapter_id {chapter_id!r}")
    seq = int(match.group(1))
    if seq <= 0:
        raise ValueError(f"chapter_seq must be > 0, got {seq} from {chapter_id!r}")
    return seq


def _validate_int(value: int, *, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field_name} must be an integer, got {value!r}")
    return value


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


class L1Buffer:
    """Stateless PostgreSQL gateway for ``l1_buffers`` and ``chapter_summaries``."""

    def __init__(self, project_id: str):
        self.project_id = validate_path_segment(project_id, field_name="project_id")

    def _ensure_row(self, conn: psycopg.Connection[Any]) -> None:
        conn.execute(
            """
            INSERT INTO l1_buffers (project_id)
            VALUES (%s)
            ON CONFLICT (project_id) DO NOTHING
            """,
            (self.project_id,),
        )

    def _append_window_entry(
        self,
        column: str,
        entry: Any,
        max_len: int,
        conn: psycopg.Connection[Any] | None = None,
    ) -> None:
        if column not in _WINDOW_COLUMNS:
            raise ValueError(f"Unsupported L1 window column {column!r}")
        with _write_conn(conn) as c:
            self._ensure_row(c)
            row = c.execute(
                f"SELECT {column} FROM l1_buffers WHERE project_id = %s FOR UPDATE",
                (self.project_id,),
            ).fetchone()
            raw = row[column] if row is not None else None
            if raw is None:
                entries: list[Any] = []
            elif isinstance(raw, list):
                entries = list(raw)
            else:
                raise ValueError(
                    f"Corrupt L1 buffer column '{column}' for project '{self.project_id}': "
                    f"expected list, got {type(raw).__name__}"
                )
            entries.append(entry)
            trimmed = entries[-max_len:]
            c.execute(
                f"UPDATE l1_buffers SET {column} = %s WHERE project_id = %s",
                (Jsonb(trimmed, dumps=_strict_json_dumps), self.project_id),
            )

    def _get_window_entries(
        self,
        column: str,
        limit: int,
        conn: psycopg.Connection[Any] | None = None,
    ) -> list[Any]:
        if column not in _WINDOW_COLUMNS:
            raise ValueError(f"Unsupported L1 window column {column!r}")
        valid_limit = _validate_int(limit, field_name="limit")
        if valid_limit <= 0:
            return []
        with _read_conn(conn) as c:
            row = c.execute(
                f"SELECT {column} FROM l1_buffers WHERE project_id = %s",
                (self.project_id,),
            ).fetchone()
        if row is None or row[column] is None:
            return []
        raw = row[column]
        if not isinstance(raw, list):
            raise ValueError(
                f"Corrupt L1 buffer column '{column}' for project '{self.project_id}': "
                f"expected list, got {type(raw).__name__}"
            )
        return raw[-valid_limit:]

    def append_beat_sheet(
        self,
        chapter_id: str,
        beat_sheet: dict[str, Any],
        state_deltas: dict[str, Any],
        conn: psycopg.Connection[Any] | None = None,
    ) -> None:
        entry = {
            "chapter_id": chapter_id,
            "beat_sheet": beat_sheet,
            "state_deltas": state_deltas,
        }
        self._append_window_entry("beat_sheet_history", entry, _BEAT_SHEET_WINDOW, conn=conn)

    def get_recent_beat_sheets(
        self,
        limit: int = 3,
        conn: psycopg.Connection[Any] | None = None,
    ) -> list[dict[str, Any]]:
        return self._get_window_entries("beat_sheet_history", limit, conn=conn)

    def append_event(
        self,
        event_text: str,
        conn: psycopg.Connection[Any] | None = None,
    ) -> None:
        self._append_window_entry("event_nodes", event_text, _EVENT_WINDOW, conn=conn)

    def get_recent_events(
        self,
        limit: int = 5,
        conn: psycopg.Connection[Any] | None = None,
    ) -> list[str]:
        return self._get_window_entries("event_nodes", limit, conn=conn)

    def append_prose(
        self,
        chapter_id: str,
        excerpt: str,
        conn: psycopg.Connection[Any] | None = None,
    ) -> None:
        entry = {"chapter_id": chapter_id, "excerpt": excerpt}
        self._append_window_entry("recent_prose", entry, _PROSE_WINDOW, conn=conn)

    def get_recent_prose(
        self,
        limit: int = 2,
        conn: psycopg.Connection[Any] | None = None,
    ) -> list[dict[str, Any]]:
        return self._get_window_entries("recent_prose", limit, conn=conn)

    def set_compressed_history(
        self,
        compressed: dict[str, Any] | None,
        conn: psycopg.Connection[Any] | None = None,
    ) -> None:
        if compressed is not None and not isinstance(compressed, dict):
            raise ValueError(
                f"compressed_history must be a dict or None, got {type(compressed).__name__}"
            )
        value = Jsonb(compressed, dumps=_strict_json_dumps) if compressed is not None else None
        with _write_conn(conn) as c:
            self._ensure_row(c)
            c.execute(
                "UPDATE l1_buffers SET compressed_history = %s WHERE project_id = %s",
                (value, self.project_id),
            )

    def get_compressed_history(
        self,
        conn: psycopg.Connection[Any] | None = None,
    ) -> dict[str, Any] | None:
        with _read_conn(conn) as c:
            row = c.execute(
                "SELECT compressed_history FROM l1_buffers WHERE project_id = %s",
                (self.project_id,),
            ).fetchone()
        if row is None or row["compressed_history"] is None:
            return None
        return dict(row["compressed_history"])

    def append_chapter_summary(
        self,
        summary: ChapterSummary,
        conn: psycopg.Connection[Any] | None = None,
    ) -> None:
        if not isinstance(summary, ChapterSummary):
            raise TypeError(f"Expected ChapterSummary, got {type(summary).__name__}")
        chapter_seq = _extract_chapter_seq(summary.chapter_id)
        safe_chapter_id = validate_path_segment(summary.chapter_id, field_name="chapter_id")
        payload = summary.model_dump(mode="json")
        with _write_conn(conn) as c:
            c.execute(
                """
                INSERT INTO chapter_summaries (project_id, chapter_seq, chapter_id, summary)
                VALUES (%s, %s, %s, %s)
                ON CONFLICT (project_id, chapter_seq) DO UPDATE SET
                    chapter_id = EXCLUDED.chapter_id,
                    summary = EXCLUDED.summary
                """,
                (
                    self.project_id,
                    chapter_seq,
                    safe_chapter_id,
                    Jsonb(payload, dumps=_strict_json_dumps),
                ),
            )

    def get_chapter_summaries(
        self,
        chapter_range: tuple[int, int] | None = None,
        conn: psycopg.Connection[Any] | None = None,
    ) -> list[dict[str, Any]]:
        if chapter_range is None:
            sql = """
                SELECT summary
                FROM chapter_summaries
                WHERE project_id = %s
                ORDER BY chapter_seq ASC
            """
            params: tuple[Any, ...] = (self.project_id,)
        else:
            start = _validate_int(chapter_range[0], field_name="chapter_range[0]")
            end = _validate_int(chapter_range[1], field_name="chapter_range[1]")
            sql = """
                SELECT summary
                FROM chapter_summaries
                WHERE project_id = %s
                  AND chapter_seq >= %s
                  AND chapter_seq <= %s
                ORDER BY chapter_seq ASC
            """
            params = (self.project_id, start, end)

        with _read_conn(conn) as c:
            rows = c.execute(sql, params).fetchall()
        return [dict(row["summary"]) for row in rows if isinstance(row["summary"], dict)]
