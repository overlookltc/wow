"""Time-slotted scheduler for AI Novel serialization.

Replaces the legacy PublishingQueue with a window-based scheduling model:
- Each project gets a daily time window (e.g. "02:00-06:00").
- The scheduler (via cron + run-cycle) processes projects sequentially
  within their windows, one chapter per cycle invocation.
- Window conflict detection prevents overlapping project schedules.
"""

import json
import logging
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Any, Optional
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from filelock import FileLock, Timeout

from ai_novel.models import ProjectManifest
from ai_novel.db.queue_repo import QueueRepository
from ai_novel.orchestrator.scheduler_config import DEFAULT_TIMEZONE, SchedulerConfig
from ai_novel.utils import load_project_manifest, safe_join, validate_path_segment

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

    # check if candidate is inside the window
    in_win = False
    if end > start:
        in_win = start <= ch < end
    else:
        # cross-midnight window
        in_win = ch >= start or ch < end

    if in_win:
        return candidate

    # snap to next window start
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
    # Convert occupied windows (which may exceed 24 for cross-midnight) to 0-24 segments
    segments: list[tuple[float, float]] = []
    for s, e in occupied_windows:
        if e > 24:
            segments.append((s, 24.0))
            segments.append((0.0, e - 24.0))
        else:
            segments.append((s, e))

    # Merge overlapping segments
    segments.sort()
    merged: list[tuple[float, float]] = []
    for s, e in segments:
        if merged and s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))

    # Find gaps between merged segments
    free: list[tuple[float, float]] = []
    cursor = 0.0
    for s, e in merged:
        if s > cursor:
            free.append((cursor, s))
        cursor = max(cursor, e)
    if cursor < 24.0:
        free.append((cursor, 24.0))

    # Subdivide free gaps into window_hours-sized slots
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


# ── schedulers ────────────────────────────────────────────────────────

class PublishingQueue:
    """Legacy queue — retained for backward compatibility only.

    New code should use TimeSlottedScheduler.
    """

    def __init__(self, queue_path: Path | str):
        self.path = Path(queue_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock_path = self.path.with_suffix(".lock")
        novel_db = self.path.parent / "novel.db"
        self._db = QueueRepository(novel_db)

    # ── backward-compat JSON stubs for existing tests ──────────────

    def _load(self) -> dict[str, Any]:
        """Legacy JSON loader — kept for test compatibility."""
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, FileNotFoundError):
            return {"queue": []}

    def _save(self, data: dict[str, Any]) -> None:
        """Legacy JSON saver — kept for test compatibility."""
        from ai_novel.utils import atomic_write_json
        atomic_write_json(self.path, data)

    # ── core ops (delegate to SQLite) ──────────────────────────────

    def add(self, session_id: str, scheduled_at: datetime) -> None:
        # legacy JSON write
        with FileLock(str(self.lock_path)):
            data = self._load()
            data["queue"] = [
                i for i in data["queue"]
                if not (i["session_id"] == session_id and i["status"] in ("pending", "running"))
            ]
            data["queue"].append({"session_id": session_id, "scheduled_at": scheduled_at.isoformat(), "status": "pending"})
            self._save(data)
        self._db.upsert(session_id, scheduled_at)

    def pop_ready(self) -> dict[str, Any] | None:
        with FileLock(str(self.lock_path)):
            data = self._load()
            now = datetime.now(timezone.utc)
            for item in data["queue"]:
                if item["status"] == "pending":
                    scheduled = datetime.fromisoformat(item["scheduled_at"])
                    if scheduled.tzinfo is None:
                        scheduled = scheduled.replace(tzinfo=timezone.utc)
                    if scheduled <= now:
                        item["status"] = "running"
                        self._save(data)
                        return item
        return self._db.pop_ready()

    def complete(self, session_id: str) -> None:
        with FileLock(str(self.lock_path)):
            data = self._load()
            data["queue"] = [i for i in data["queue"] if not (i["session_id"] == session_id and i["status"] == "running")]
            self._save(data)
        self._db.complete(session_id)


class TimeSlottedScheduler:
    """Window-based scheduler for multi-project novel serialization.

    Usage (cron every 5 min):
        scheduler = TimeSlottedScheduler(workspace_root)
        scheduler.run_cycle(llm)
    """

    def __init__(self, workspace_root: Path | str):
        self.workspace = Path(workspace_root)
        self.config = SchedulerConfig.load(self.workspace)
        self._lock_path = self.workspace / ".scheduler.lock"

    def ensure_config_file(self) -> None:
        """Persist default scheduler config for mutating entrypoints only."""
        if not self.config.path.exists():
            self.config = SchedulerConfig.load(self.workspace, create_if_missing=True)

    # ── project discovery ──────────────────────────────────────────

    def _safe_discovered_dir(self, entry: Path) -> Path | None:
        """Resolve a workspace entry as a project dir, rejecting symlink escapes."""
        try:
            if entry.is_symlink():
                raise ValueError("symlink project directory is not allowed")
            return safe_join(self.workspace, entry.name)
        except ValueError as exc:
            logger.warning("skipping unsafe project directory %s: %s", entry.name, exc)
            return None

    def _manifest_matches_project_dir(self, manifest: ProjectManifest, proj_dir: Path) -> bool:
        """Validate manifest.project_id is a safe segment matching the directory name."""
        proj_dir = Path(proj_dir)
        if proj_dir.is_symlink():
            logger.warning(
                "skipping project directory %s: symlink project directory is not allowed",
                proj_dir.name,
            )
            return False
        try:
            validate_path_segment(manifest.project_id, field_name="project_id")
            resolved = safe_join(self.workspace, manifest.project_id)
        except ValueError as exc:
            logger.warning(
                "skipping project directory %s with invalid manifest.project_id %r: %s",
                proj_dir.name, manifest.project_id, exc,
            )
            return False
        if manifest.project_id != proj_dir.name:
            logger.warning(
                "skipping project directory %s: manifest.project_id %r does not match directory name",
                proj_dir.name, manifest.project_id,
            )
            return False
        manifest_path = proj_dir / "manifest.json"
        if manifest_path.is_symlink() or not manifest_path.is_file():
            logger.warning(
                "skipping project directory %s: invalid manifest.json",
                proj_dir.name,
            )
            return False
        if resolved != proj_dir.resolve():
            logger.warning(
                "skipping project directory %s: resolved manifest path escapes project directory",
                proj_dir.name,
            )
            return False
        return True

    def discover_projects(self) -> list[tuple[ProjectManifest, Path]]:
        """Scan workspace for all Option A-valid projects with manifest.json."""
        results: list[tuple[ProjectManifest, Path]] = []
        if not self.workspace.exists():
            return results
        for d in sorted(self.workspace.iterdir()):
            if d.is_symlink() or not d.is_dir():
                continue
            proj_dir = self._safe_discovered_dir(d)
            if proj_dir is None:
                continue
            mf = proj_dir / "manifest.json"
            if mf.is_symlink():
                logger.warning(
                    "skipping project with invalid manifest: %s (symlink manifest.json is not allowed)",
                    d.name,
                )
                continue
            if not mf.is_file():
                continue
            try:
                manifest = load_project_manifest(proj_dir)
            except (OSError, ValueError) as exc:
                logger.warning("skipping project %s with invalid manifest: %s", d.name, exc)
                continue
            if not self._manifest_matches_project_dir(manifest, proj_dir):
                continue
            results.append((manifest, proj_dir))
        return results

    def invalid_manifest_ids(self) -> list[str]:
        """Project folders on disk that are not valid Option A projects.

        Includes corrupt/unparseable manifests, manifest.project_id mismatch,
        symlink manifests, and symlink project directories. Directories with
        no manifest at all are not projects and are ignored.
        """
        invalid: list[str] = []
        if not self.workspace.exists():
            return invalid
        for d in sorted(self.workspace.iterdir()):
            if d.is_symlink():
                try:
                    has_manifest = (d / "manifest.json").is_file()
                except OSError:
                    has_manifest = False
                if d.is_dir() or has_manifest:
                    logger.warning("skipping unsafe project directory %s", d.name)
                    invalid.append(d.name)
                continue
            if not d.is_dir():
                continue
            try:
                proj_dir = safe_join(self.workspace, d.name)
            except ValueError as exc:
                logger.warning("skipping unsafe project directory %s: %s", d.name, exc)
                invalid.append(d.name)
                continue
            mf = proj_dir / "manifest.json"
            if mf.is_symlink():
                invalid.append(d.name)
                continue
            if not mf.exists():
                continue
            try:
                load_project_manifest(proj_dir)
            except (OSError, ValueError):
                invalid.append(d.name)
        return invalid

    def get_serializing_projects(self) -> list[tuple[ProjectManifest, Path]]:
        """Return only projects with status == 'serializing', sorted by window start."""
        projects = [
            (m, d) for m, d in self.discover_projects() if m.status == "serializing"
        ]
        # sort: projects with a time window come first, ordered by window start;
        # projects without a window come last
        def _sort_key(item: tuple[ProjectManifest, Path]) -> tuple[int, float]:
            m = item[0]
            window = m.schedule.get("preferred_time_window")
            if window:
                try:
                    start, _ = parse_window(window)
                    return (0, start)
                except ValueError:
                    return (0, 999)
            return (1, 0)

        projects.sort(key=_sort_key)
        return projects

    # ── window matching ────────────────────────────────────────────

    def find_active_project(
        self, now: datetime
    ) -> tuple[ProjectManifest, Path] | None:
        """Return the first serializing project whose time window contains 'now'.

        Projects without a window are always eligible (matched last).
        Projects with a window are only eligible during their window.
        """
        projects = self.get_serializing_projects()
        local = wall_clock(now, self.config.timezone)
        for manifest, proj_dir in projects:
            window = manifest.schedule.get("preferred_time_window")
            try:
                in_win = is_in_window(local, window)
            except ValueError:
                logger.warning("skipping project %s with invalid window %r", manifest.project_id, window)
                continue
            if in_win:
                return manifest, proj_dir
        return None

    def local_day(self, now: datetime | None = None) -> str:
        """Calendar date in the scheduler timezone. This is the daily-cap day."""
        moment = now or datetime.now(timezone.utc)
        return wall_clock(moment, self.config.timezone).date().isoformat()

    def is_project_daily_complete(
        self,
        manifest: ProjectManifest,
        day: str | None = None,
        proj_dir: Path | None = None,
    ) -> bool:
        """Check if the project has reached its daily chapter limit."""
        max_ch = manifest.schedule.get("max_chapters_per_day", 1)
        if proj_dir is None:
            try:
                validate_path_segment(manifest.project_id, field_name="project_id")
                proj_dir = safe_join(self.workspace, manifest.project_id)
            except ValueError as exc:
                raise ValueError(f"invalid project_id {manifest.project_id!r}: {exc}") from exc
        if not self._manifest_matches_project_dir(manifest, proj_dir):
            raise ValueError(
                f"manifest.project_id {manifest.project_id!r} does not match project directory {Path(proj_dir).name!r}"
            )
        proj_dir = Path(proj_dir).resolve()
        novel_db = proj_dir / "novel.db"
        repo = QueueRepository(novel_db)
        cnt = repo.get_chapters_today(proj_dir.name, day=day or self.local_day())
        return cnt >= max_ch

    def reconcile_committed_chapter(
        self,
        manifest: ProjectManifest,
        proj_dir: Path,
        *,
        orch: Any,
        day: str | None = None,
        now: datetime | None = None,
        repo: QueueRepository | None = None,
    ) -> dict[str, Any] | None:
        """Record progress committed before record_run landed.

        Shared by run_cycle and the manual CLI continue/run paths so a crash
        between final_commit and queue accounting cannot bypass the daily cap.
        """
        proj_dir = Path(proj_dir)
        pid = proj_dir.name
        repo = repo or QueueRepository(proj_dir / "novel.db")
        entry = repo.get(pid)
        accounted = int((entry or {}).get("last_chapter_seq") or 0)
        current = int(manifest.progress.get("current_chapter", 0) or 0)
        if current <= accounted:
            return None
        moment = now or datetime.now(timezone.utc)
        local = wall_clock(moment, self.config.timezone)
        day_value = day or local.date().isoformat()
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
        repo.record_run(pid, current, next_at, day=day_value)
        manifest.schedule["next_scheduled_at"] = next_at.isoformat()
        orch._write_manifest(proj_dir, manifest)
        return {
            "project_id": pid,
            "chapter_seq": current,
            "next_scheduled_at": next_at.isoformat(),
        }

    # ── conflict detection ─────────────────────────────────────────

    def detect_conflicts(
        self, exclude_project_id: str, new_window: str | None
    ) -> list[dict[str, Any]]:
        """Return list of projects whose windows overlap with new_window."""
        if new_window is None:
            return []
        new_start, new_end = parse_window(new_window)
        conflicts: list[dict[str, Any]] = []
        for manifest, _ in self.discover_projects():
            if manifest.project_id == exclude_project_id:
                continue
            if manifest.status not in ("init", "serializing"):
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

    def suggest_alternatives(self, window_hours: float | None = None) -> list[str]:
        """Suggest available time windows as formatted strings."""
        if window_hours is None:
            window_hours = float(self.config.default_window_hours)
        occupied = []
        for manifest, _ in self.discover_projects():
            if manifest.status not in ("init", "serializing"):
                continue
            w = manifest.schedule.get("preferred_time_window")
            if w:
                try:
                    occupied.append(parse_window(w))
                except ValueError:
                    pass
        slots = find_free_slots(occupied, window_hours)
        return [f"{format_window_hours(s)}-{format_window_hours(e)}" for s, e in slots]

    # ── run cycle ──────────────────────────────────────────────────

    def run_cycle(self, llm: Any) -> dict[str, Any]:
        """Execute one scheduling cycle.

        Called by cron every 5 min. Acquires a file lock, finds the active
        project, generates one chapter, and exits.

        Returns:
            dict with keys: status, project_id, chapter_seq, message
        """
        from ai_novel.orchestrator.app import NovelOrchestrator

        self.ensure_config_file()

        # 1. acquire lock (timeout from config, in seconds)
        lock_timeout = self.config.lock_timeout_seconds
        lock = FileLock(str(self._lock_path))
        try:
            lock.acquire(timeout=lock_timeout)
        except Timeout:
            return {"status": "locked", "message": "Another cycle is running"}

        pid: str | None = None
        repo: QueueRepository | None = None

        try:
            now = datetime.now(timezone.utc)
            local = wall_clock(now, self.config.timezone)
            day = local.date().isoformat()
            invalid = self.invalid_manifest_ids()
            if invalid:
                return {
                    "status": "error",
                    "message": "invalid manifest: " + ", ".join(invalid),
                }
            orch = NovelOrchestrator(self.workspace, llm)

            # 2. find active project (skip daily-complete and cooling projects)
            projects = self.get_serializing_projects()
            found = None
            skipped_cooldown = False
            cooldown = timedelta(minutes=self.config.cooldown_minutes)
            for manifest, proj_dir in projects:
                window = manifest.schedule.get("preferred_time_window")
                try:
                    in_win = is_in_window(local, window)
                except ValueError:
                    logger.warning("skipping project %s with invalid window %r", manifest.project_id, window)
                    continue
                if not in_win:
                    continue
                if self.is_project_daily_complete(manifest, day=day, proj_dir=proj_dir):
                    continue
                dir_pid = proj_dir.name
                candidate_repo = QueueRepository(proj_dir / "novel.db")
                entry = candidate_repo.get(dir_pid)
                if entry is None:
                    candidate_repo.upsert(dir_pid, now)
                    entry = candidate_repo.get(dir_pid)
                if entry and entry.get("last_run_at"):
                    last_run = datetime.fromisoformat(entry["last_run_at"])
                    if last_run.tzinfo is None:
                        last_run = last_run.replace(tzinfo=timezone.utc)
                    if now - last_run < cooldown:
                        skipped_cooldown = True
                        continue
                found = (manifest, proj_dir, candidate_repo)
                break

            if found is None:
                self._run_maintenance(orch, self.workspace, "")
                if skipped_cooldown:
                    return {
                        "status": "cooldown",
                        "message": f"Cooldown active ({self.config.cooldown_minutes}min)",
                    }
                return {"status": "idle", "message": "No project in active window"}

            manifest, proj_dir, repo = found
            pid = proj_dir.name

            # A commit can land before record_run. Count that chapter before
            # generating another one, using the progress already on disk.
            reconciled = self.reconcile_committed_chapter(
                manifest, proj_dir, orch=orch, day=day, now=now, repo=repo
            )
            if reconciled is not None:
                self._run_maintenance(orch, self.workspace, pid)
                return {"status": "reconciled", **reconciled}

            # 5. generate chapter
            next_chapter = manifest.progress.get("current_chapter", 0) + 1
            repo.set_running(pid)
            result = orch.run_chapter_for_project(pid, next_chapter)

            # re-read manifest (may have changed to suspended)
            manifest = load_project_manifest(proj_dir)

            if manifest.status == "serializing":
                orch.final_commit(pid, result)

                # re-read manifest after final_commit (which updated progress)
                manifest = load_project_manifest(proj_dir)

                # compute next scheduled time
                freq = manifest.schedule.get("frequency_hours", 24)
                window = manifest.schedule.get("preferred_time_window")
                next_at = as_utc(compute_next_scheduled(local, freq, window))

                repo.record_run(pid, next_chapter, next_at, day=day)
                manifest.schedule["next_scheduled_at"] = next_at.isoformat()
                orch._write_manifest(proj_dir, manifest)

                # 6. daily maintenance (expire choices, weekly polls)
                self._run_maintenance(orch, proj_dir, pid)

                return {
                    "status": "generated",
                    "project_id": pid,
                    "chapter_seq": next_chapter,
                    "next_scheduled_at": next_at.isoformat(),
                }
            else:
                # circuit breaker triggered — mark as pending for next window
                repo.set_idle(pid)
                self._run_maintenance(orch, self.workspace, pid)
                return {
                    "status": "suspended",
                    "project_id": pid,
                    "chapter_seq": next_chapter,
                    "message": "Quality gate suspended the project",
                }

        except Exception:
            logger.exception("run_cycle failed for %s", pid or "unknown")
            # ensure project is not left in 'running' state
            if pid and repo:
                try:
                    repo.set_idle(pid)
                except Exception:
                    logger.exception("failed to reset %s to idle; it may stay marked running", pid)
            return {"status": "error", "project_id": pid, "message": "Unexpected error during cycle"}
        finally:
            try:
                lock.release()
            except Exception:
                logger.warning("scheduler lock release failed", exc_info=True)

    def _run_maintenance(self, orch: Any, proj_dir: Path, pid: str) -> None:
        """Daily maintenance: expire stale choices and trigger weekly polls."""
        try:
            orch._daily_maintenance()
        except Exception:
            logger.warning("daily_maintenance failed for %s", pid, exc_info=True)

    # ── status display ─────────────────────────────────────────────

    def get_status_table(self, verbose: bool = False) -> str:
        """Generate a human-readable status table for all projects."""
        sep = "─" * 110
        header = f" {'项目':<12} {'状态':<6}  {'窗口':<12} {'进度':<6} {'总章/字':<10} {'互动':<8} {'记忆':<8} {'上次运行':<16}"
        lines = [header, sep]
        for manifest, proj_dir in self.discover_projects():
            pid = manifest.project_id
            status = manifest.status
            window = manifest.schedule.get("preferred_time_window") or "-"
            max_ch = manifest.schedule.get("max_chapters_per_day", 1)

            novel_db = proj_dir / "novel.db"
            has_novel_db = novel_db.exists()
            if has_novel_db:
                repo = QueueRepository(novel_db)
                chapters_today = repo.get_chapters_today(pid, day=self.local_day())
                entry = repo.get(pid)
            else:
                repo = None
                chapters_today = 0
                entry = None
            progress_str = f"{chapters_today}/{max_ch}"

            total_chapters = manifest.progress.get("current_chapter", 0)
            total_words = manifest.progress.get("total_published_words", 0)
            words_k = f"{total_words / 1000:.1f}K" if total_words >= 1000 else str(total_words)
            chapters_str = f"{total_chapters}章/{words_k}"

            # interactions count (actual votes from platform.db)
            interactions = ""
            try:
                import sqlite3
                platform_db = self.workspace / "platform.db"
                if platform_db.exists() and has_novel_db:
                    pdb = sqlite3.connect(str(platform_db))
                    try:
                        novel_conn = sqlite3.connect(str(novel_db))
                        try:
                            choice_ids = [r[0] for r in novel_conn.execute(
                                "SELECT choice_id FROM plot_choices WHERE project_id = ?", (pid,)
                            ).fetchall()]
                            poll_ids = [r[0] for r in novel_conn.execute(
                                "SELECT poll_id FROM character_polls WHERE project_id = ?", (pid,)
                            ).fetchall()]
                            total = 0
                            if choice_ids:
                                placeholders = ",".join("?" * len(choice_ids))
                                total += pdb.execute(
                                    f"SELECT count(*) FROM plot_votes WHERE choice_id IN ({placeholders})", choice_ids
                                ).fetchone()[0]
                            if poll_ids:
                                placeholders = ",".join("?" * len(poll_ids))
                                total += pdb.execute(
                                    f"SELECT count(*) FROM character_votes WHERE poll_id IN ({placeholders})", poll_ids
                                ).fetchone()[0]
                            interactions = f"{total}票" if total > 0 else "-"
                        finally:
                            novel_conn.close()
                    finally:
                        pdb.close()
                else:
                    interactions = "-"
            except Exception:
                interactions = "-"

            # L2 memory size
            memory_str = ""
            try:
                l2_dir = proj_dir / "l2_nusg"
                if l2_dir.exists():
                    total = sum(f.stat().st_size for f in l2_dir.rglob("*") if f.is_file())
                    memory_str = f"{total // 1024}KB"
                else:
                    memory_str = "-"
            except Exception:
                memory_str = "-"

            # last run
            last_run = ""
            if entry and entry.get("last_run_at"):
                last_run = str(entry["last_run_at"])[:16].replace("T", " ")
            else:
                last_run = "-"

            status_cn = {
                "init": "待确认", "serializing": "连载中",
                "suspended": "已熔断", "completed": "已完结",
            }.get(status, status)

            title = (manifest.title or pid)[:12]
            lines.append(
                f" {title:<12}  {status_cn:<6}  {window:<12}  {progress_str:<6}  {chapters_str:<10}  {interactions:<8}  {memory_str:<8}  {last_run:<16}"
            )
            if verbose:
                lines.append(f"   PID: {pid}")
        return "\n".join(lines)
