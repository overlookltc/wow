"""A manual run that beats the scheduler to the project lock."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

from ai_novel.db.chapter_repo import ChapterRepository
from ai_novel.db.pg_pool import PGPool
from ai_novel.db.queue_repo import QueueRepository
from ai_novel.orchestrator.app import NovelOrchestrator
from ai_novel.orchestrator.scheduler import TimeSlottedScheduler
from tests.test_pg_final_review_p2_fixes import _AgentLLM
from tests.test_pg_stage5_orchestrator import _make_sample_result, _seed_serializing_project


def test_manual_run_that_wins_the_race_counts_toward_the_daily_cap(pg_pool, monkeypatch):
    pid = _seed_serializing_project(pg_pool, "race")
    claim = TimeSlottedScheduler._claim_pending_due
    raced = []

    def claim_then_lose_the_race(self, now, local, today, cooldown, exclude=()):
        claimed = claim(self, now, local, today, cooldown, exclude=exclude)
        if claimed[0] and not raced:
            raced.append(claimed[0])
            update = {"chapter_seq": 1, "next_scheduled_at": datetime.now(timezone.utc) + timedelta(hours=24), "day": today}
            NovelOrchestrator(None).final_commit(pid, _make_sample_result(1), queue_update=update)
        return claimed

    monkeypatch.setattr(TimeSlottedScheduler, "_claim_pending_due", claim_then_lose_the_race)
    result = NovelOrchestrator(_AgentLLM()).run_single_cycle()

    assert raced == [pid] and result["status"] != "generated"
    assert ChapterRepository().get(pid, 2) is None
    [row] = QueueRepository().list_all()
    assert (row["status"], row["chapters_today"]) == ("pending", 1)


def test_still_claimed_only_while_the_row_is_running(pg_pool):
    pid = _seed_serializing_project(pg_pool, "claimed")
    scheduler = NovelOrchestrator(None)._scheduler
    assert scheduler._still_claimed(pid) is False
    with PGPool.transaction() as conn:
        conn.execute("UPDATE publishing_queue SET status = 'running' WHERE project_id = %s", (pid,))
    assert scheduler._still_claimed(pid) is True
    assert scheduler._still_claimed("nobody") is False
