"""PostgreSQL-backed time-slotted scheduler for AI Novel serialization.

Uses ``FOR UPDATE OF q SKIP LOCKED`` inside short transactions paired with
``PGPool.advisory_lock`` around slow LLM generation so multiple workers can
run concurrently without double-generating or holding long DB transactions.
"""
from __future__ import annotations

import logging
from datetime import date, datetime, timedelta, timezone
from typing import Any, Collection, Optional
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import psycopg

from ai_novel.db.pg_pool import PGPool
from ai_novel.db.project_repo import ProjectRepository
from ai_novel.db.queue_repo import QueueRepository, failure_retry_at
from ai_novel.memory.l2_store import L2Store
from ai_novel.models import ProjectManifest
from ai_novel.orchestrator.scheduler_config import DEFAULT_TIMEZONE, SchedulerConfig

logger = logging.getLogger(__name__)


def resolve_timezone(name: str | None) -> ZoneInfo:
    raw = name or DEFAULT_TIMEZONE
    try:
        return ZoneInfo(raw)
    except (ZoneInfoNotFoundError, ValueError, TypeError):
        logger.warning("invalid scheduler timezone %r; using %s", raw, DEFAULT_TIMEZONE)
        return ZoneInfo(DEFAULT_TIMEZONE)


def as_utc(now: datetime) -> datetime:
    if now.tzinfo is None:
        return now.replace(tzinfo=timezone.utc)
    return now.astimezone(timezone.utc)


def wall_clock(now: datetime, tz_name: str | None) -> datetime:
    """Wall clock in the configured zone. Instants themselves stay UTC."""
    return as_utc(now).astimezone(resolve_timezone(tz_name))


# ── window helpers ────────────────────────────────────────────────────

def _parse_time(value: str) -> float:
    """Parse 'HH:MM' into fractional hours (0-48, supports cross-midnight via offset)."""
    parts = value.strip().split(":")
    if len(parts) != 2:
        raise ValueError(f"Invalid window spec: {value}")
    h = int(parts[0])
    m = int(parts[1])
    if not (0 <= h <= 23 and 0 <= m <= 59):
        raise ValueError(f"Invalid window spec: {value}")
    return h + m / 60.0


def parse_window(window_spec: str) -> tuple[float, float]:
    """Parse 'HH:MM-HH:MM' into (start, end) in fractional hours.

    Cross-midnight windows (e.g. '22:00-02:00') return end > 24.
    """
    if not isinstance(window_spec, str) or not window_spec or "-" not in window_spec:
        raise ValueError(f"Invalid window spec: {window_spec}")
    start_str, end_str = window_spec.split("-", 1)
    start = _parse_time(start_str)
    end = _parse_time(end_str)
    if end <= start:
        end += 24.0  # cross-midnight
    return start, end


def _now_hours(now: datetime) -> float:
    return now.hour + now.minute / 60.0 + now.second / 3600.0


def is_in_window(now: datetime, window_spec: str | None) -> bool:
    """Check whether 'now' falls inside the given time window."""
    if window_spec is None:
        return True  # no window = always active
    start, end = parse_window(window_spec)
    h = _now_hours(now)
    if end > 24:
        # cross-midnight: also match h+24
        return start <= h < end or start <= h + 24 < end
    return start <= h < end


def _window_segments(window: tuple[float, float]) -> list[tuple[float, float]]:
    """Split a cross-midnight window into 0-24 pieces, matching find_free_slots."""
    start, end = window
    if end > 24:
        return [(start, 24.0), (0.0, end - 24.0)]
    return [(start, end)]


def _hours_to_hm(h: float) -> tuple[int, int]:
    total_minutes = round((h % 24) * 60)
    hour, minute = divmod(total_minutes, 60)
    return hour % 24, minute


def _format_span(start: float, end: float) -> str:
    sh, sm = _hours_to_hm(start)
    eh, em = _hours_to_hm(end)
    dur = round(float(end - start), 2)
    dur_str = f"{int(dur)}h" if dur.is_integer() else f"{dur:g}h"
    return f"{sh:02d}:{sm:02d}-{eh:02d}:{em:02d} ({dur_str})"


def compute_overlap(w1: tuple[float, float], w2: tuple[float, float]) -> Optional[str]:
    """Return human-readable overlap description, or None if no overlap."""
    pieces: list[str] = []
    for left in _window_segments(w1):
        for right in _window_segments(w2):
            start = max(left[0], right[0])
            end = min(left[1], right[1])
            if start < end:
                pieces.append(_format_span(start, end))
    if not pieces:
        return None
    return ", ".join(pieces)


def format_window_hours(h: float) -> str:
    hh, mm = _hours_to_hm(h)
    return f"{hh:02d}:{mm:02d}"


def compute_next_scheduled(
    now: datetime,
    frequency_hours: int = 24,
    time_window: str | None = None,
) -> datetime:
    """Compute the next scheduled time respecting the time window.

    if no window: now + frequency_hours
    if window: snap candidate into the next window start if it falls outside
    """
    if time_window is None:
        return now + timedelta(hours=frequency_hours)

    start, end = parse_window(time_window)
    if end > 24:
        end -= 24  # normalize for comparison below

    candidate = now + timedelta(hours=frequency_hours)
    ch = _now_hours(candidate)

    if end > start:
        in_win = start <= ch < end
    else:
        in_win = ch >= start or ch < end

    if in_win:
        return candidate

    sh, sm = _hours_to_hm(start)
    next_win = candidate.replace(hour=sh, minute=sm, second=0, microsecond=0)
    if next_win <= candidate:
        next_win += timedelta(days=1)
    return next_win


def find_free_slots(
    occupied_windows: list[tuple[float, float]], window_hours: float = 4
) -> list[tuple[float, float]]:
    """Find available time slots given a list of occupied windows.

    Returns slots of at least window_hours duration in (start_hour, end_hour) format.
    All values are in the 0-24 range.
    """
    if (
        isinstance(window_hours, bool)
        or not isinstance(window_hours, (int, float))
        or window_hours <= 0
    ):
        return []
    segments: list[tuple[float, float]] = []
    for s, e in occupied_windows:
        if e > 24:
            segments.append((s, 24.0))
            segments.append((0.0, e - 24.0))
        else:
            segments.append((s, e))

    segments.sort()
    merged: list[tuple[float, float]] = []
    for s, e in segments:
        if merged and s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))

    free: list[tuple[float, float]] = []
    cursor = 0.0
    for s, e in merged:
        if s > cursor:
            free.append((cursor, s))
        cursor = max(cursor, e)
    if cursor < 24.0:
        free.append((cursor, 24.0))

    result: list[tuple[float, float]] = []
    for s, e in free:
        duration = e - s
        if duration < window_hours:
            continue
        pos = s
        while pos + window_hours <= e:
            slot_end = min(pos + window_hours, e)
            result.append((pos, slot_end))
            pos += window_hours
            if len(result) >= 10:
                break
        if len(result) >= 10:
            break

    return result[:10]


def _window_sort_key(schedule: dict[str, Any]) -> tuple[int, float]:
    window = (schedule or {}).get("preferred_time_window")
    if window:
        try:
            start, _ = parse_window(window)
            return (0, start)
        except ValueError:
            return (0, 999.0)
    return (1, 0.0)


def _coerce_day(value: date | str | None, fallback: date) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str) and value.strip():
        return date.fromisoformat(value.strip())
    return fallback


class TimeSlottedScheduler:
    """Stateless PostgreSQL-backed window scheduler for multi-project serialization."""

    def __init__(self) -> None:
        self.config = SchedulerConfig.load()
        self._projects = ProjectRepository()
        self._queue = QueueRepository()

    def ensure_config(self, conn: psycopg.Connection[Any] | None = None) -> SchedulerConfig:
        """Ensure the singleton ``scheduler_config`` row exists and refresh cache."""
        self.config = SchedulerConfig.load(create_if_missing=True, conn=conn)
        return self.config

    # ── project discovery ──────────────────────────────────────────

    def discover_projects(self, conn: psycopg.Connection[Any] | None = None) -> list[ProjectManifest]:
        """Return all projects registered in PostgreSQL."""
        return self._projects.list_all(conn=conn)

    def get_serializing_projects(self, conn: psycopg.Connection[Any] | None = None) -> list[ProjectManifest]:
        """Return only projects with status == 'serializing', sorted by window start."""
        projects = self._projects.list_all(status="serializing", conn=conn)
        projects.sort(key=lambda m: (_window_sort_key(m.schedule), m.project_id))
        return projects

    # ── window matching ────────────────────────────────────────────

    def find_active_project(self, now: datetime) -> ProjectManifest | None:
        """Return the first serializing project whose time window contains 'now'."""
        local = wall_clock(now, self.config.timezone)
        for manifest in self.get_serializing_projects():
            window = manifest.schedule.get("preferred_time_window")
            try:
                in_win = is_in_window(local, window)
            except ValueError:
                logger.warning("skipping project %s with invalid window %r", manifest.project_id, window)
                continue
            if in_win:
                return manifest
        return None

    def local_day(self, now: datetime | None = None) -> str:
        """Calendar date in the scheduler timezone. This is the daily-cap day."""
        moment = now or datetime.now(timezone.utc)
        return wall_clock(moment, self.config.timezone).date().isoformat()

    def is_project_daily_complete(
        self,
        manifest: ProjectManifest,
        day: date | str | None = None,
        conn: psycopg.Connection[Any] | None = None,
    ) -> bool:
        """Check if the project has reached its daily chapter limit."""
        max_ch = int(manifest.schedule.get("max_chapters_per_day", 1) or 1)
        cnt = self._queue.get_chapters_today(
            manifest.project_id,
            day=day or self.local_day(),
            conn=conn,
        )
        return cnt >= max_ch

    # ── conflict detection ─────────────────────────────────────────

    def detect_conflicts(
        self,
        exclude_project_id: str,
        new_window: str | None,
        conn: psycopg.Connection[Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Return list of projects whose windows overlap with new_window."""
        if new_window is None:
            return []
        new_start, new_end = parse_window(new_window)
        conflicts: list[dict[str, Any]] = []
        for manifest in self._projects.list_all(statuses=("init", "serializing"), conn=conn):
            if manifest.project_id == exclude_project_id:
                continue
            existing = manifest.schedule.get("preferred_time_window")
            if existing is None:
                continue
            try:
                ex_start, ex_end = parse_window(existing)
            except ValueError:
                continue
            overlap = compute_overlap((new_start, new_end), (ex_start, ex_end))
            if overlap:
                conflicts.append({
                    "project_id": manifest.project_id,
                    "title": manifest.title,
                    "existing_window": existing,
                    "overlap": overlap,
                })
        return conflicts

    def suggest_alternatives(
        self,
        window_hours: float | None = None,
        conn: psycopg.Connection[Any] | None = None,
    ) -> list[str]:
        """Suggest available time windows as formatted strings."""
        if window_hours is None:
            window_hours = float(self.config.default_window_hours)
        occupied: list[tuple[float, float]] = []
        for manifest in self._projects.list_all(statuses=("init", "serializing"), conn=conn):
            w = manifest.schedule.get("preferred_time_window")
            if w:
                try:
                    occupied.append(parse_window(w))
                except ValueError:
                    pass
        slots = find_free_slots(occupied, window_hours)
        return [f"{format_window_hours(s)}-{format_window_hours(e)}" for s, e in slots]

    # ── run cycle claiming ─────────────────────────────────────────

    def _claim_pending_due(
        self,
        now: datetime,
        local: datetime,
        today: date,
        cooldown: timedelta,
        exclude: Collection[str] = (),
    ) -> tuple[str | None, bool, bool]:
        """Atomically claim one eligible pending serializing project using per-row SKIP LOCKED.

        Eligibility matches TimeSlottedScheduler semantics: ``serializing`` status,
        inside ``preferred_time_window``, ``chapters_today < max_chapters_per_day``,
        past ``cooldown_minutes`` and past any wait after failed runs (see
        ``failure_retry_at``). ``scheduled_at`` is informational (next
        expected window time) and does not block intra-day multi-chapter runs.

        Locking one candidate row at a time avoids locking out unrelated pending
        projects when two workers run concurrently. ``exclude`` lists projects this
        cycle already found busy.

        Returns the claimed project (or ``None``) and whether any project was skipped
        for its cooldown or for a failure wait.
        """
        skipped_cooldown = False
        skipped_retry = False
        # 1. Ensure every serializing project has a queue row before discovery.
        with PGPool.transaction() as conn:
            conn.execute(
                """
                INSERT INTO publishing_queue (project_id, scheduled_at, status, updated_at)
                SELECT p.project_id, %s, 'pending', %s
                FROM projects p
                WHERE p.status = 'serializing'
                  AND NOT EXISTS (
                      SELECT 1 FROM publishing_queue q WHERE q.project_id = p.project_id
                  )
                ON CONFLICT (project_id) DO NOTHING
                """,
                (now, now),
            )

        # 2. Read-only scan (no row locks) to order candidates by window priority.
        with PGPool.connection() as conn:
            rows = conn.execute(
                """
                SELECT q.project_id, q.scheduled_at, q.last_run_at,
                       q.chapters_today, q.today_date,
                       q.consecutive_failures, q.last_failed_at,
                       p.schedule
                FROM publishing_queue q
                JOIN projects p ON p.project_id = q.project_id
                WHERE p.status = 'serializing'
                  AND q.status = 'pending'
                """
            ).fetchall()

        rows.sort(
            key=lambda r: (
                _window_sort_key(r["schedule"] or {}),
                as_utc(r["scheduled_at"]),
                r["project_id"],
            )
        )

        candidates: list[str] = []
        for row in rows:
            pid = row["project_id"]
            if pid in exclude:
                continue
            schedule = dict(row["schedule"] or {})
            window = schedule.get("preferred_time_window")
            try:
                in_win = is_in_window(local, window)
            except ValueError:
                logger.warning("skipping project %s with invalid window %r", pid, window)
                continue
            if not in_win:
                continue

            max_ch = int(schedule.get("max_chapters_per_day", 1) or 1)
            chapters_today = int(row["chapters_today"] or 0) if row["today_date"] == today else 0
            if chapters_today >= max_ch:
                continue

            last_run_at = row["last_run_at"]
            if last_run_at is not None and now - as_utc(last_run_at) < cooldown:
                skipped_cooldown = True
                continue

            retry_at = failure_retry_at(row)
            if retry_at is not None and now < retry_at:
                skipped_retry = True
                continue

            candidates.append(pid)

        # 3. Claim exactly one candidate row at a time with FOR UPDATE OF q SKIP LOCKED.
        for pid in candidates:
            with PGPool.transaction() as conn:
                locked = conn.execute(
                    """
                    SELECT q.project_id, q.last_run_at, q.chapters_today, q.today_date,
                           q.consecutive_failures, q.last_failed_at, p.schedule
                    FROM publishing_queue q
                    JOIN projects p ON p.project_id = q.project_id
                    WHERE q.project_id = %s
                      AND p.status = 'serializing'
                      AND q.status = 'pending'
                    FOR UPDATE OF q SKIP LOCKED
                    """,
                    (pid,),
                ).fetchone()
                if locked is None:
                    continue

                schedule = dict(locked["schedule"] or {})
                window = schedule.get("preferred_time_window")
                try:
                    if not is_in_window(local, window):
                        continue
                except ValueError:
                    continue

                max_ch = int(schedule.get("max_chapters_per_day", 1) or 1)
                chapters_today = (
                    int(locked["chapters_today"] or 0) if locked["today_date"] == today else 0
                )
                if chapters_today >= max_ch:
                    continue

                last_run_at = locked["last_run_at"]
                if last_run_at is not None and now - as_utc(last_run_at) < cooldown:
                    skipped_cooldown = True
                    continue

                retry_at = failure_retry_at(locked)
                if retry_at is not None and now < retry_at:
                    skipped_retry = True
                    continue

                conn.execute(
                    """
                    UPDATE publishing_queue
                    SET status = 'running', updated_at = %s
                    WHERE project_id = %s
                    """,
                    (now, pid),
                )
                return pid, skipped_cooldown, skipped_retry

        return None, skipped_cooldown, skipped_retry

    def _list_stale_running_candidates(
        self,
        local: datetime,
        today: date,
        stale_cutoff: datetime,
    ) -> list[str]:
        """List serializing projects stuck in 'running' past ``lock_timeout_minutes``."""
        candidates: list[str] = []
        with PGPool.connection() as conn:
            rows = conn.execute(
                """
                SELECT q.project_id, q.updated_at, q.chapters_today, q.today_date, p.schedule
                FROM publishing_queue q
                JOIN projects p ON p.project_id = q.project_id
                WHERE p.status = 'serializing'
                  AND q.status = 'running'
                  AND q.updated_at <= %s
                ORDER BY q.updated_at ASC, q.project_id ASC
                """,
                (stale_cutoff,),
            ).fetchall()

        for row in rows:
            pid = row["project_id"]
            schedule = dict(row["schedule"] or {})
            window = schedule.get("preferred_time_window")
            try:
                if not is_in_window(local, window):
                    continue
            except ValueError:
                logger.warning("skipping stale project %s with invalid window %r", pid, window)
                continue
            max_ch = int(schedule.get("max_chapters_per_day", 1) or 1)
            chapters_today = int(row["chapters_today"] or 0) if row["today_date"] == today else 0
            if chapters_today >= max_ch:
                continue
            candidates.append(pid)
        return candidates

    def _reclaim_stale_running(self, pid: str, now: datetime, stale_cutoff: datetime) -> bool:
        """Re-verify and refresh a stale 'running' row while holding its advisory lock."""
        with PGPool.transaction() as conn:
            row = conn.execute(
                """
                SELECT q.project_id
                FROM publishing_queue q
                JOIN projects p ON p.project_id = q.project_id
                WHERE q.project_id = %s
                  AND p.status = 'serializing'
                  AND q.status = 'running'
                  AND q.updated_at <= %s
                FOR UPDATE OF q SKIP LOCKED
                """,
                (pid, stale_cutoff),
            ).fetchone()
            if row is None:
                return False
            conn.execute(
                "UPDATE publishing_queue SET updated_at = %s WHERE project_id = %s",
                (now, pid),
            )
            return True

    def _still_claimed(self, pid: str) -> bool:
        """Whether the claimed row is still 'running'; a run that finished since set it back."""
        with PGPool.connection() as conn:
            row = conn.execute(
                "SELECT status FROM publishing_queue WHERE project_id = %s", (pid,)
            ).fetchone()
        return row is not None and row["status"] == "running"

    def _reset_to_pending(self, pid: str) -> None:
        try:
            with PGPool.transaction() as conn:
                conn.execute(
                    """
                    UPDATE publishing_queue
                    SET status = 'pending', updated_at = %s
                    WHERE project_id = %s
                    """,
                    (datetime.now(timezone.utc), pid),
                )
        except Exception:
            logger.exception("failed to reset %s to pending; stale recovery will reclaim it later", pid)

    def _record_failure(self, pid: str, exc: Exception) -> None:
        try:
            self._queue.record_failure(pid, str(exc) or type(exc).__name__)
        except Exception:
            logger.exception("failed to record failure of %s; stale recovery will reclaim it later", pid)

    def _execute_claimed_project(
        self,
        orch: Any,
        pid: str,
        local: datetime,
        today: date,
    ) -> dict[str, Any]:
        """Generate and commit one chapter for ``pid`` while its advisory lock is held."""
        try:
            manifest = self._projects.get(pid)
            if manifest is None or manifest.status != "serializing":
                self._reset_to_pending(pid)
                return {
                    "status": "idle",
                    "project_id": pid,
                    "message": f"Project {pid} is no longer serializing",
                }

            next_chapter = int(manifest.progress.get("current_chapter", 0) or 0) + 1
            result = orch.run_chapter_for_project(pid, next_chapter)

            manifest = self._projects.get(pid)
            if manifest is not None and manifest.status == "serializing":
                freq = manifest.schedule.get("frequency_hours", 24)
                window = manifest.schedule.get("preferred_time_window")
                try:
                    next_at = as_utc(compute_next_scheduled(local, freq, window))
                except (ValueError, TypeError):
                    logger.warning(
                        "invalid preferred_time_window %r for %s; scheduling without window",
                        window, pid,
                    )
                    next_at = as_utc(compute_next_scheduled(local, freq, None))

                orch.final_commit(
                    pid,
                    result,
                    queue_update={
                        "chapter_seq": next_chapter,
                        "next_scheduled_at": next_at,
                        "day": today,
                    },
                )
                self._run_maintenance(orch, pid)
                return {
                    "status": "generated",
                    "project_id": pid,
                    "chapter_seq": next_chapter,
                    "next_scheduled_at": next_at.isoformat(),
                }

            # Circuit breaker triggered — do not auto-retry suspended projects.
            self._reset_to_pending(pid)
            self._run_maintenance(orch, pid)
            return {
                "status": "suspended",
                "project_id": pid,
                "chapter_seq": next_chapter,
                "message": "Quality gate suspended the project",
            }
        except Exception as exc:
            logger.exception("run_cycle failed for %s", pid)
            self._record_failure(pid, exc)
            return {
                "status": "error",
                "project_id": pid,
                "message": str(exc) or "Unexpected error during cycle",
            }

    # ── run cycle ──────────────────────────────────────────────────

    def run_cycle(self, llm: Any) -> dict[str, Any]:
        """Execute one scheduling cycle without holding long PG transactions.

        Short PG transaction claims a due ``serializing`` project row with
        ``FOR UPDATE OF q SKIP LOCKED`` and sets it to ``running``. Slow LLM
        generation and single-transaction chapter commit then execute outside
        that transaction under ``PGPool.advisory_lock("project:" + pid)``.
        """
        from ai_novel.orchestrator.app import NovelOrchestrator

        self.ensure_config()
        now = datetime.now(timezone.utc)
        local = wall_clock(now, self.config.timezone)
        today = local.date()
        cooldown = timedelta(minutes=self.config.cooldown_minutes)
        stale_cutoff = now - timedelta(seconds=self.config.lock_timeout_seconds)
        orch = NovelOrchestrator(llm)

        # 1. Try claiming a due pending serializing project in a short transaction. A
        # project someone else holds (e.g. a manual ``continue``) must not stall the rest.
        busy: list[str] = []
        while True:
            pid, skipped_cooldown, skipped_retry = self._claim_pending_due(
                now, local, today, cooldown, exclude=busy
            )
            if pid is None:
                break
            with PGPool.advisory_lock(f"project:{pid}") as acquired:
                if acquired:
                    if self._still_claimed(pid):
                        return self._execute_claimed_project(orch, pid, local, today)
                    # A manual run published a chapter between the claim and the lock.
                    continue
            self._reset_to_pending(pid)
            busy.append(pid)

        # 2. Recover stale 'running' jobs whose advisory lock is no longer held.
        for stale_pid in self._list_stale_running_candidates(local, today, stale_cutoff):
            lock_key = f"project:{stale_pid}"
            with PGPool.advisory_lock(lock_key) as acquired:
                if not acquired:
                    continue
                if not self._reclaim_stale_running(stale_pid, now, stale_cutoff):
                    continue
                logger.warning("Reclaimed stale running job for project %s", stale_pid)
                return self._execute_claimed_project(orch, stale_pid, local, today)

        if busy:
            return {
                "status": "locked",
                "project_id": busy[0],
                "message": "Project advisory lock is held by another worker",
            }

        # 3. No eligible project claimed — run daily maintenance once.
        self._run_maintenance(orch, "")
        if skipped_retry:
            return {
                "status": "cooldown",
                "retry_wait": True,
                "message": "Waiting to retry after a failure",
            }
        if skipped_cooldown:
            return {
                "status": "cooldown",
                "message": f"Cooldown active ({self.config.cooldown_minutes}min)",
            }
        return {"status": "idle", "message": "No project in active window"}

    def _run_maintenance(self, orch: Any, pid: str) -> None:
        """Daily maintenance: expire stale choices and trigger weekly polls."""
        try:
            orch._daily_maintenance()
        except Exception:
            logger.warning("daily_maintenance failed for %s", pid, exc_info=True)

    # ── status display ─────────────────────────────────────────────

    def get_status_table(self, verbose: bool = False) -> str:
        """Generate a human-readable status table using a single PG connection."""
        layout = " {:<24}  {:<11}  {:<11}  {:<5}  {:<12}  {:<9}  {:<7}  {:<16}"  # header and rows share it
        header = layout.format("Project", "Status", "Window", "Today", "Ch/Words", "Activity", "Memory", "Last run")
        lines = [header, "─" * len(header)]

        today = _coerce_day(self.local_day(), datetime.now(timezone.utc).date())
        with PGPool.connection() as conn:
            rows = conn.execute(
                """
                SELECT
                    p.project_id,
                    p.status,
                    p.title,
                    p.schedule,
                    p.progress,
                    q.last_run_at,
                    q.chapters_today,
                    q.today_date,
                    COALESCE(pv.cnt, 0) + COALESCE(cv.cnt, 0) AS vote_count
                FROM projects p
                LEFT JOIN publishing_queue q ON q.project_id = p.project_id
                LEFT JOIN (
                    SELECT project_id, COUNT(*) AS cnt FROM plot_votes GROUP BY project_id
                ) pv ON pv.project_id = p.project_id
                LEFT JOIN (
                    SELECT project_id, COUNT(*) AS cnt FROM character_votes GROUP BY project_id
                ) cv ON cv.project_id = p.project_id
                ORDER BY p.created_at ASC, p.project_id ASC
                """
            ).fetchall()

            for row in rows:
                pid = row["project_id"]
                status = row["status"]
                schedule = dict(row["schedule"] or {})
                progress = dict(row["progress"] or {})
                window = schedule.get("preferred_time_window") or "-"
                max_ch = int(schedule.get("max_chapters_per_day", 1) or 1)

                chapters_today = int(row["chapters_today"] or 0) if row["today_date"] == today else 0
                progress_str = f"{chapters_today}/{max_ch}"

                total_chapters = int(progress.get("current_chapter", 0) or 0)
                total_words = int(progress.get("total_published_words", 0) or 0)
                words_k = f"{total_words / 1000:.1f}K" if total_words >= 1000 else str(total_words)
                chapters_str = f"{total_chapters}/{words_k}"

                vote_count = int(row["vote_count"] or 0)
                interactions = f"{vote_count} vote{'' if vote_count == 1 else 's'}" if vote_count > 0 else "-"

                try:
                    size = L2Store.directory_size_bytes(pid, conn=conn)
                    memory_str = f"{size // 1024}KB" if size is not None else "-"
                except Exception:
                    memory_str = "-"

                last_run_raw = row["last_run_at"]
                if last_run_raw is not None:
                    last_run = as_utc(last_run_raw).isoformat()[:16].replace("T", " ")
                else:
                    last_run = "-"

                status_label = {
                    "init": "Unconfirmed",
                    "serializing": "Serializing",
                    "suspended": "Suspended",
                    "completed": "Completed",
                }.get(status, status)

                title = (row["title"] or pid)[:24]
                lines.append(
                    layout.format(
                        title, status_label, window, progress_str, chapters_str, interactions, memory_str, last_run
                    )
                )
                if verbose:
                    lines.append(f"   PID: {pid}")
        return "\n".join(lines)
