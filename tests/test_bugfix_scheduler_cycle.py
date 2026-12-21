"""A cooling project does not block the next in-window project, and status releases PG connections."""
from contextlib import contextmanager
from datetime import datetime, timezone
from unittest.mock import patch

from ai_novel.db.pg_pool import PGPool
from ai_novel.db.queue_repo import QueueRepository
from ai_novel.orchestrator.scheduler import TimeSlottedScheduler
from tests._pg_helpers import create_project


def _project(project_id: str) -> None:
    create_project(
        project_id,
        status="serializing",
        title=project_id,
        genre="奇幻",
        created_at=datetime(2026, 12, 1, tzinfo=timezone.utc),
        schedule={"frequency_hours": 24, "preferred_time_window": None, "max_chapters_per_day": 1},
        progress={"current_chapter": 0},
    )


def test_run_cycle_skips_project_in_cooldown(pg_pool):
    _project("novel_a")
    _project("novel_b")
    QueueRepository().upsert("novel_a", datetime.now(timezone.utc))
    with pg_pool.transaction() as conn:
        conn.execute(
            "UPDATE publishing_queue SET last_run_at = %s WHERE project_id = %s",
            (datetime.now(timezone.utc), "novel_a"),
        )

    with patch(
        "ai_novel.orchestrator.app.NovelOrchestrator.run_chapter_for_project",
        side_effect=RuntimeError("stop"),
    ):
        result = TimeSlottedScheduler().run_cycle(None)

    assert result["status"] != "cooldown"
    assert result["project_id"] == "novel_b"


def test_status_table_returns_pg_connections_without_leak(pg_pool, monkeypatch):
    _project("novel_a")
    QueueRepository().upsert("novel_a", datetime.now(timezone.utc))

    entered = 0
    exited = 0
    real_conn = PGPool.connection.__func__

    @contextmanager
    def tracked(cls):
        nonlocal entered, exited
        entered += 1
        with real_conn(cls) as conn:
            try:
                yield conn
            finally:
                exited += 1

    monkeypatch.setattr(PGPool, "connection", classmethod(tracked))
    table = TimeSlottedScheduler().get_status_table()

    assert "novel_a" in table
    assert entered >= 1
    assert exited == entered
