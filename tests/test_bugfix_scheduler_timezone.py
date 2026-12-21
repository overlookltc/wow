"""Scheduler windows and Monday polls follow the configured timezone."""
from datetime import datetime, timezone
from unittest.mock import patch
from zoneinfo import ZoneInfo

from ai_novel.interact.models import CharacterCandidate
from ai_novel.interact.service import InteractService
from ai_novel.memory.l2_store import L2Store
from ai_novel.models import AMSDocument
from ai_novel.orchestrator.app import NovelOrchestrator
from ai_novel.orchestrator.scheduler import TimeSlottedScheduler
from ai_novel.orchestrator.scheduler_config import SchedulerConfig
from tests._pg_helpers import create_project

LONDON = ZoneInfo("Europe/London")


def _seed_project(project_id: str, window: str) -> None:
    create_project(
        project_id,
        status="serializing",
        title="夜航",
        genre="奇幻",
        created_at=datetime(2026, 12, 1, tzinfo=timezone.utc),
        schedule={
            "frequency_hours": 24,
            "preferred_time_window": window,
            "max_chapters_per_day": 1,
        },
    )


def test_london_window_closed_at_1030_utc_open_at_0230_utc(pg_pool):
    _seed_project("novel_a", "02:00-06:00")
    SchedulerConfig().save({"timezone": "Europe/London"})
    sched = TimeSlottedScheduler()
    closed = datetime(2026, 12, 9, 10, 30, tzinfo=timezone.utc)
    opened = datetime(2026, 12, 9, 2, 30, tzinfo=timezone.utc)

    assert sched.find_active_project(closed) is None
    found = sched.find_active_project(opened)
    assert found is not None
    assert found.project_id == "novel_a"


def test_invalid_timezone_falls_back_to_los_angeles(pg_pool, caplog):
    _seed_project("novel_a", "02:00-06:00")
    with pg_pool.transaction() as conn:
        conn.execute(
            """
            INSERT INTO scheduler_config (id, cooldown_minutes, timezone, lock_timeout_minutes, default_window_hours)
            VALUES (1, 5, 'Not/AZone', 30, 4)
            ON CONFLICT (id) DO UPDATE SET
                cooldown_minutes = EXCLUDED.cooldown_minutes,
                timezone = EXCLUDED.timezone,
                lock_timeout_minutes = EXCLUDED.lock_timeout_minutes,
                default_window_hours = EXCLUDED.default_window_hours
            """
        )

    sched = TimeSlottedScheduler()
    closed = datetime(2026, 12, 9, 2, 30, tzinfo=timezone.utc)
    with caplog.at_level("WARNING"):
        found = sched.find_active_project(closed)
    assert found is None
    assert any("America/Los_Angeles" in record.message for record in caplog.records)


def test_monday_poll_uses_configured_timezone(pg_pool):
    _seed_project("novel_a", "02:00-06:00")
    L2Store("novel_a").write(AMSDocument(
        agent_id="character-psychologist",
        module_name="Psycho_Matrix",
        module_type="L2_GLOBAL_STATE",
        updated_by="init",
        payload={"protagonist": {"name": "叶凡", "role": "主角"}, "supporting": []},
    ))
    InteractService().create_character_poll(
        "novel_a",
        "old-week",
        "旧投票",
        [CharacterCandidate(candidate_id="c1", name="叶凡", role="主角", quote="")],
    )
    SchedulerConfig().save({"timezone": "Europe/London"})
    # Monday 00:30 UTC is Monday 00:30 in Europe/London (still Sunday 16:30 in America/Los_Angeles).
    instant = datetime(2026, 12, 7, 0, 30, tzinfo=timezone.utc)

    class Fixed(datetime):
        @classmethod
        def now(cls, tz=None):
            if tz is None:
                return instant.replace(tzinfo=None)
            return instant.astimezone(tz)

    orch = NovelOrchestrator(llm=None)
    with patch("ai_novel.orchestrator.app.datetime", Fixed):
        orch._daily_maintenance()

    labels = {poll.week_label for poll in InteractService().list_character_polls("novel_a")}
    assert instant.astimezone(LONDON).strftime("%Y-W%W") in labels
