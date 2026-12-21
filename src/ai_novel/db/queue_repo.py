"""PostgreSQL-backed scheduling queue with ``FOR UPDATE SKIP LOCKED`` claiming."""
from __future__ import annotations

from contextlib import contextmanager
from datetime import date, datetime, timedelta, timezone
from typing import Any, Iterator, Mapping
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import psycopg

from ai_novel.db.pg_pool import PGPool
from ai_novel.orchestrator.scheduler_config import DEFAULT_TIMEZONE, SchedulerConfig
from ai_novel.utils import strip_unstorable_chars, validate_path_segment

_QUEUE_COLUMNS = (
    "project_id, scheduled_at, status, last_run_at, "
    "last_chapter_seq, chapters_today, today_date, updated_at, "
    "consecutive_failures, last_failed_at, last_error"
)

FAILURE_RETRY_BASE = timedelta(minutes=15)
FAILURE_RETRY_MAX = timedelta(hours=6)
_MAX_ERROR_CHARS = 500


def _now_utc() -> datetime:
    return datetime.now(timezone.utc)


def _to_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def failure_retry_at(row: Mapping[str, Any]) -> datetime | None:
    """When the scheduler may try a failing project again: 15m, 30m, 1h, ... up to 6h."""
    failures = int(row["consecutive_failures"] or 0)
    if failures <= 0 or row["last_failed_at"] is None:
        return None
    delay = FAILURE_RETRY_BASE * 2 ** min(failures - 1, 10)  # bounded to avoid overflow
    return _to_utc(row["last_failed_at"]) + min(delay, FAILURE_RETRY_MAX)


def _resolve_tz(tz_name: str) -> ZoneInfo:
    try:
        return ZoneInfo(tz_name)
    except (ZoneInfoNotFoundError, ValueError, TypeError):
        return ZoneInfo(DEFAULT_TIMEZONE)


def _coerce_day(day: date | str | None, conn: psycopg.Connection[Any] | None = None) -> date:
    if isinstance(day, datetime):
        return day.date()
    if isinstance(day, date):
        return day
    if isinstance(day, str) and day.strip():
        return date.fromisoformat(day.strip())
    tz_name = SchedulerConfig.load(conn=conn).timezone
    return _now_utc().astimezone(_resolve_tz(tz_name)).date()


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


class QueueRepository:
    """Stateless PostgreSQL repository for ``publishing_queue``."""

    def _local_today(self, conn: psycopg.Connection[Any] | None = None) -> date:
        return _coerce_day(None, conn=conn)

    # ── core scheduling ops ──────────────────────────────────────────

    def upsert(
        self,
        project_id: str,
        scheduled_at: datetime,
        conn: psycopg.Connection[Any] | None = None,
    ) -> None:
        safe_id = validate_path_segment(project_id, field_name="project_id")
        with _write_conn(conn) as c:
            c.execute(
                """
                INSERT INTO publishing_queue (project_id, scheduled_at, status, updated_at)
                VALUES (%s, %s, 'pending', %s)
                ON CONFLICT (project_id) DO UPDATE SET
                    scheduled_at = EXCLUDED.scheduled_at,
                    updated_at = EXCLUDED.updated_at
                """,
                (safe_id, _to_utc(scheduled_at), _now_utc()),
            )

    def add(
        self,
        project_id: str,
        scheduled_at: datetime,
        conn: psycopg.Connection[Any] | None = None,
    ) -> None:
        """Alias for upsert."""
        self.upsert(project_id, scheduled_at, conn=conn)

    def get(
        self,
        project_id: str,
        conn: psycopg.Connection[Any] | None = None,
    ) -> dict[str, Any] | None:
        safe_id = validate_path_segment(project_id, field_name="project_id")
        with _read_conn(conn) as c:
            row = c.execute(
                f"SELECT {_QUEUE_COLUMNS} FROM publishing_queue WHERE project_id = %s",
                (safe_id,),
            ).fetchone()
        return dict(row) if row is not None else None

    def claim_next_due(
        self,
        conn: psycopg.Connection[Any] | None = None,
    ) -> dict[str, Any] | None:
        """Atomically claim the earliest due pending project using SKIP LOCKED."""
        with _write_conn(conn) as c:
            candidate = c.execute(
                """
                SELECT q.project_id
                FROM publishing_queue q
                JOIN projects p ON p.project_id = q.project_id
                WHERE q.status = 'pending'
                  AND q.scheduled_at <= now()
                  AND p.status IN ('serializing', 'suspended')
                ORDER BY q.scheduled_at ASC
                FOR UPDATE OF q SKIP LOCKED
                LIMIT 1
                """
            ).fetchone()
            if candidate is None:
                return None
            updated = c.execute(
                f"""
                UPDATE publishing_queue
                SET status = 'running', updated_at = %s
                WHERE project_id = %s
                RETURNING {_QUEUE_COLUMNS}
                """,
                (_now_utc(), candidate["project_id"]),
            ).fetchone()
        return dict(updated) if updated is not None else None

    def pop_ready(
        self,
        conn: psycopg.Connection[Any] | None = None,
    ) -> dict[str, Any] | None:
        """Atomically claim a due pending row regardless of project status."""
        with _write_conn(conn) as c:
            candidate = c.execute(
                """
                SELECT project_id
                FROM publishing_queue
                WHERE status = 'pending'
                  AND scheduled_at <= now()
                ORDER BY scheduled_at ASC
                FOR UPDATE SKIP LOCKED
                LIMIT 1
                """
            ).fetchone()
            if candidate is None:
                return None
            updated = c.execute(
                f"""
                UPDATE publishing_queue
                SET status = 'running', updated_at = %s
                WHERE project_id = %s
                RETURNING {_QUEUE_COLUMNS}
                """,
                (_now_utc(), candidate["project_id"]),
            ).fetchone()
        return dict(updated) if updated is not None else None

    def complete(
        self,
        project_id: str,
        conn: psycopg.Connection[Any] | None = None,
    ) -> None:
        """Remove a running entry."""
        safe_id = validate_path_segment(project_id, field_name="project_id")
        with _write_conn(conn) as c:
            c.execute(
                "DELETE FROM publishing_queue WHERE project_id = %s AND status = 'running'",
                (safe_id,),
            )

    # ── time-slotted scheduler ops ────────────────────────────────────

    def list_all(
        self,
        conn: psycopg.Connection[Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Return all queue entries for scheduler status display."""
        with _read_conn(conn) as c:
            rows = c.execute(
                f"SELECT {_QUEUE_COLUMNS} FROM publishing_queue ORDER BY project_id ASC"
            ).fetchall()
        return [dict(r) for r in rows]

    def set_running(
        self,
        project_id: str,
        conn: psycopg.Connection[Any] | None = None,
    ) -> None:
        safe_id = validate_path_segment(project_id, field_name="project_id")
        with _write_conn(conn) as c:
            c.execute(
                "UPDATE publishing_queue SET status = 'running', updated_at = %s WHERE project_id = %s",
                (_now_utc(), safe_id),
            )

    def set_idle(
        self,
        project_id: str,
        conn: psycopg.Connection[Any] | None = None,
    ) -> None:
        safe_id = validate_path_segment(project_id, field_name="project_id")
        with _write_conn(conn) as c:
            c.execute(
                "UPDATE publishing_queue SET status = 'pending', updated_at = %s WHERE project_id = %s",
                (_now_utc(), safe_id),
            )

    def record_run(
        self,
        project_id: str,
        chapter_seq: int,
        next_scheduled_at: datetime,
        day: date | str | None = None,
        conn: psycopg.Connection[Any] | None = None,
    ) -> None:
        """Record a completed run, bump daily counter for ``day``, and reschedule."""
        safe_id = validate_path_segment(project_id, field_name="project_id")
        next_at = _to_utc(next_scheduled_at)
        now = _now_utc()
        with _write_conn(conn) as c:
            today = _coerce_day(day, conn=c)
            current = c.execute(
                "SELECT chapters_today, today_date FROM publishing_queue WHERE project_id = %s FOR UPDATE",
                (safe_id,),
            ).fetchone()
            if current is None:
                c.execute(
                    """
                    INSERT INTO publishing_queue (project_id, scheduled_at, status, updated_at)
                    VALUES (%s, %s, 'pending', %s)
                    ON CONFLICT (project_id) DO NOTHING
                    """,
                    (safe_id, next_at, now),
                )
                current = c.execute(
                    "SELECT chapters_today, today_date FROM publishing_queue WHERE project_id = %s FOR UPDATE",
                    (safe_id,),
                ).fetchone()
            cnt = int(current["chapters_today"] or 0) if current else 0
            prev_date = current["today_date"] if current else None
            if prev_date != today:
                cnt = 0
            cnt += 1
            c.execute(
                """
                UPDATE publishing_queue SET
                    status = 'pending',
                    scheduled_at = %s,
                    last_run_at = %s,
                    last_chapter_seq = %s,
                    chapters_today = %s,
                    today_date = %s,
                    updated_at = %s,
                    consecutive_failures = 0,
                    last_failed_at = NULL,
                    last_error = NULL
                WHERE project_id = %s
                """,
                (next_at, now, chapter_seq, cnt, today, now, safe_id),
            )

    def record_failure(
        self,
        project_id: str,
        error: str,
        conn: psycopg.Connection[Any] | None = None,
    ) -> None:
        """Release a running row after a failed run and count the failure.

        Does nothing if the row is no longer ``running``: another worker finished the run.
        """
        safe_id = validate_path_segment(project_id, field_name="project_id")
        message = strip_unstorable_chars(error).strip()[:_MAX_ERROR_CHARS] or "unknown error"
        now = _now_utc()
        with _write_conn(conn) as c:
            c.execute(
                """
                UPDATE publishing_queue SET
                    status = 'pending',
                    consecutive_failures = consecutive_failures + 1,
                    last_failed_at = %s,
                    last_error = %s,
                    updated_at = %s
                WHERE project_id = %s AND status = 'running'
                """,
                (now, message, now, safe_id),
            )

    def get_chapters_today(
        self,
        project_id: str,
        day: date | str | None = None,
        conn: psycopg.Connection[Any] | None = None,
    ) -> int:
        """Return chapter count for ``day`` (auto-resets when stored DATE differs)."""
        safe_id = validate_path_segment(project_id, field_name="project_id")
        with _read_conn(conn) as c:
            row = c.execute(
                "SELECT chapters_today, today_date FROM publishing_queue WHERE project_id = %s",
                (safe_id,),
            ).fetchone()
            if row is None:
                return 0
            today = _coerce_day(day, conn=c)
        if row["today_date"] != today:
            return 0
        return int(row["chapters_today"] or 0)

    def reset_daily_counter(
        self,
        project_id: str,
        conn: psycopg.Connection[Any] | None = None,
    ) -> None:
        safe_id = validate_path_segment(project_id, field_name="project_id")
        with _write_conn(conn) as c:
            c.execute(
                "UPDATE publishing_queue SET chapters_today = 0, today_date = NULL WHERE project_id = %s",
                (safe_id,),
            )

    def delete(
        self,
        project_id: str,
        conn: psycopg.Connection[Any] | None = None,
    ) -> None:
        safe_id = validate_path_segment(project_id, field_name="project_id")
        with _write_conn(conn) as c:
            c.execute("DELETE FROM publishing_queue WHERE project_id = %s", (safe_id,))
