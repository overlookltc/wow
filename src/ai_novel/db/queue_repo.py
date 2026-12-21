from __future__ import annotations
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from ai_novel.db.connection import DBManager
from ai_novel.orchestrator.scheduler_config import DEFAULT_TIMEZONE, SchedulerConfig


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _utc_iso(value: datetime) -> str:
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    else:
        value = value.astimezone(timezone.utc)
    return value.isoformat()


def _parse_iso_utc(value: str) -> datetime:
    dt = datetime.fromisoformat(value)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


class QueueRepository:
    """SQLite-backed scheduling state for the time-slotted scheduler.

    Each project has exactly one row in publishing_queue, tracking its
    schedule timing, daily chapter count, and last run status.
    """

    def __init__(self, db_path: Path | str):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        from ai_novel.db.schema import init_project_db
        init_project_db(self.db_path)

    def _local_today(self) -> str:
        workspace = self.db_path.resolve().parent.parent
        try:
            if hasattr(SchedulerConfig, "load"):
                tz_name = SchedulerConfig.load(workspace).timezone
            else:
                tz_name = SchedulerConfig(workspace).timezone
        except Exception:
            tz_name = DEFAULT_TIMEZONE
        try:
            tz = ZoneInfo(tz_name)
        except Exception:
            tz = ZoneInfo(DEFAULT_TIMEZONE)
        return datetime.now(timezone.utc).astimezone(tz).date().isoformat()

    # ── core scheduling ops ──────────────────────────────────────────

    def upsert(self, project_id: str, scheduled_at: datetime) -> None:
        with DBManager.transaction(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO publishing_queue (project_id, scheduled_at, status, updated_at)
                VALUES (?, ?, 'pending', ?)
                ON CONFLICT(project_id) DO UPDATE SET
                    scheduled_at=excluded.scheduled_at,
                    updated_at=excluded.updated_at
                """,
                (project_id, _utc_iso(scheduled_at), _now_iso()),
            )

    def add(self, session_id: str, scheduled_at: datetime) -> None:
        """Alias for upsert — kept for backward compatibility."""
        self.upsert(session_id, scheduled_at)

    def get(self, project_id: str) -> dict[str, Any] | None:
        with DBManager.transaction(self.db_path) as conn:
            row = conn.execute(
                """SELECT project_id, scheduled_at, status, updated_at,
                          last_run_at, last_chapter_seq, chapters_today, today_date
                   FROM publishing_queue WHERE project_id = ?""",
                (project_id,),
            ).fetchone()
        if not row:
            return None
        return dict(row)

    def pop_ready(self) -> dict[str, Any] | None:
        """Find a pending project whose scheduled_at <= now, mark it running."""
        with DBManager.transaction(self.db_path) as conn:
            now = datetime.now(timezone.utc)
            rows = conn.execute(
                "SELECT project_id, scheduled_at FROM publishing_queue WHERE status = 'pending'"
            ).fetchall()
            ready: list[tuple[datetime, Any]] = []
            for row in rows:
                try:
                    when = _parse_iso_utc(row["scheduled_at"])
                except (TypeError, ValueError):
                    continue
                if when <= now:
                    ready.append((when, row))
            if not ready:
                return None
            ready.sort(key=lambda item: item[0])
            row = ready[0][1]
            conn.execute(
                "UPDATE publishing_queue SET status = 'running', updated_at = ? WHERE project_id = ?",
                (_now_iso(), row["project_id"]),
            )
            updated = conn.execute(
                "SELECT project_id, scheduled_at, status, updated_at FROM publishing_queue WHERE project_id = ?",
                (row["project_id"],),
            ).fetchone()
            return {
                "project_id": updated["project_id"],
                "scheduled_at": updated["scheduled_at"],
                "status": updated["status"],
                "updated_at": updated["updated_at"],
            }

    def complete(self, project_id: str) -> None:
        """Remove a running entry (legacy — kept for backward compat)."""
        with DBManager.transaction(self.db_path) as conn:
            conn.execute(
                "DELETE FROM publishing_queue WHERE project_id = ? AND status = 'running'",
                (project_id,),
            )

    # ── time-slotted scheduler ops ────────────────────────────────────

    def list_all(self) -> list[dict[str, Any]]:
        """Return all queue entries for scheduler status display."""
        with DBManager.transaction(self.db_path) as conn:
            rows = conn.execute(
                """SELECT project_id, scheduled_at, status, updated_at,
                          last_run_at, last_chapter_seq, chapters_today, today_date
                   FROM publishing_queue ORDER BY project_id"""
            ).fetchall()
        return [dict(r) for r in rows]

    def set_running(self, project_id: str) -> None:
        with DBManager.transaction(self.db_path) as conn:
            conn.execute(
                "UPDATE publishing_queue SET status = 'running', updated_at = ? WHERE project_id = ?",
                (_now_iso(), project_id),
            )

    def set_idle(self, project_id: str) -> None:
        with DBManager.transaction(self.db_path) as conn:
            conn.execute(
                "UPDATE publishing_queue SET status = 'pending', updated_at = ? WHERE project_id = ?",
                (_now_iso(), project_id),
            )

    def record_run(
        self,
        project_id: str,
        chapter_seq: int,
        next_scheduled_at: datetime,
        day: str | None = None,
    ) -> None:
        """After a chapter is generated: bump counter, record timing, reschedule.

        ``day`` is the scheduler timezone's calendar date. The queue must not
        invent a UTC date for the daily cap.
        """
        next_iso = _utc_iso(next_scheduled_at)
        with DBManager.transaction(self.db_path) as conn:
            today = day or self._local_today()
            # reset daily counter if day changed
            current = conn.execute(
                "SELECT chapters_today, today_date FROM publishing_queue WHERE project_id = ?",
                (project_id,),
            ).fetchone()
            if current is None:
                conn.execute(
                    """
                    INSERT INTO publishing_queue (project_id, scheduled_at, status, updated_at)
                    VALUES (?, ?, 'pending', ?)
                    """,
                    (project_id, next_iso, _now_iso()),
                )
                current = {"chapters_today": 0, "today_date": None}
            cnt = (current["chapters_today"] or 0) if current else 0
            prev_date = current["today_date"] if current else None
            if prev_date != today:
                cnt = 0
            cnt += 1
            conn.execute(
                """UPDATE publishing_queue SET
                       status = 'pending',
                       scheduled_at = ?,
                       last_run_at = ?,
                       last_chapter_seq = ?,
                       chapters_today = ?,
                       today_date = ?,
                       updated_at = ?
                   WHERE project_id = ?""",
                (
                    next_iso,
                    _now_iso(),
                    chapter_seq,
                    cnt,
                    today,
                    _now_iso(),
                    project_id,
                ),
            )

    def get_chapters_today(self, project_id: str, day: str | None = None) -> int:
        """Return the chapter count for ``day`` (auto-reset when the date differs).

        ``day`` is the scheduler timezone's calendar date. When omitted, derive
        it from the scheduler config so it matches ``TimeSlottedScheduler.local_day``.
        """
        with DBManager.transaction(self.db_path) as conn:
            row = conn.execute(
                "SELECT chapters_today, today_date FROM publishing_queue WHERE project_id = ?",
                (project_id,),
            ).fetchone()
            if not row:
                return 0
            today = day or self._local_today()
            if row["today_date"] != today:
                return 0
            return row["chapters_today"] or 0

    def reset_daily_counter(self, project_id: str) -> None:
        with DBManager.transaction(self.db_path) as conn:
            conn.execute(
                "UPDATE publishing_queue SET chapters_today = 0, today_date = NULL WHERE project_id = ?",
                (project_id,),
            )

    def delete(self, project_id: str) -> None:
        with DBManager.transaction(self.db_path) as conn:
            conn.execute("DELETE FROM publishing_queue WHERE project_id = ?", (project_id,))
