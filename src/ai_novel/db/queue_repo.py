from __future__ import annotations
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ai_novel.db.connection import DBManager


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _today_str() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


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

    # ── core scheduling ops ──────────────────────────────────────────

    def upsert(self, project_id: str, scheduled_at: datetime) -> None:
        with DBManager.transaction(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO publishing_queue (project_id, scheduled_at, status, updated_at)
                VALUES (?, ?, 'pending', ?)
                ON CONFLICT(project_id) DO UPDATE SET
                    scheduled_at=excluded.scheduled_at,
                    status='pending',
                    updated_at=excluded.updated_at
                """,
                (project_id, scheduled_at.isoformat(), _now_iso()),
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
            row = conn.execute(
                """
                SELECT project_id, scheduled_at FROM publishing_queue
                WHERE status = 'pending' AND scheduled_at <= ?
                ORDER BY scheduled_at ASC LIMIT 1
                """,
                (now.isoformat(),),
            ).fetchone()
            if not row:
                return None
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
        with DBManager.transaction(self.db_path) as conn:
            today = day or _today_str()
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
                    (project_id, next_scheduled_at.isoformat(), _now_iso()),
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
                    next_scheduled_at.isoformat(),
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

        ``day`` is the scheduler timezone's calendar date. Omit it only when the
        caller has no timezone and must fall back to UTC.
        """
        with DBManager.transaction(self.db_path) as conn:
            row = conn.execute(
                "SELECT chapters_today, today_date FROM publishing_queue WHERE project_id = ?",
                (project_id,),
            ).fetchone()
            if not row:
                return 0
            today = day or _today_str()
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
