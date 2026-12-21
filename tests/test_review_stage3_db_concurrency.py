"""Stage 3 regressions (PG-backed): UTC queue normalization, poll concurrency, vote/interaction atomicity."""
from __future__ import annotations

import threading
from datetime import datetime, timedelta, timezone
from unittest.mock import patch
from zoneinfo import ZoneInfo

import pytest

from ai_novel.db.interact_repo import InteractRepository
from ai_novel.db.queue_repo import QueueRepository
from ai_novel.db.user_repo import UserRepository
from ai_novel.interact.models import CharacterCandidate, CharacterPoll, PlotChoice, PlotOption
from ai_novel.interact.service import InteractService
from ai_novel.orchestrator.app import NovelOrchestrator
from ai_novel.orchestrator.scheduler_config import SchedulerConfig
from ai_novel.user.models import User, UserInteraction
from tests._pg_helpers import create_project, register_pg_users


def _options() -> list[PlotOption]:
    return [
        PlotOption(option_id="opt_a", label="A", title="A", description="", hint=""),
        PlotOption(option_id="opt_b", label="B", title="B", description="", hint=""),
    ]


def _candidates() -> list[CharacterCandidate]:
    return [
        CharacterCandidate(candidate_id="c1", name="Alice", role="Lead", quote="Hi"),
        CharacterCandidate(candidate_id="c2", name="Bob", role="Rival", quote="Yo"),
    ]


def test_queue_repository_normalizes_scheduled_at_and_pops_by_instant(pg_pool):
    for pid in ("future", "overdue", "older", "naive_future"):
        create_project(pid)
    repo = QueueRepository()
    now = datetime.now(timezone.utc)
    la = ZoneInfo("America/Los_Angeles")
    lon = ZoneInfo("Europe/London")

    repo.upsert("future", (now + timedelta(hours=6)).astimezone(la))
    repo.upsert("overdue", (now - timedelta(hours=2)).astimezone(lon))
    repo.upsert("older", (now - timedelta(hours=4)).astimezone(la))
    repo.upsert("naive_future", datetime(2099, 1, 1, 0, 0))

    with pg_pool.connection() as conn:
        rows = conn.execute("SELECT project_id, scheduled_at FROM publishing_queue").fetchall()
    stored = {r["project_id"]: r["scheduled_at"] for r in rows}
    for value in stored.values():
        assert value.tzinfo is not None

    first = repo.pop_ready()
    second = repo.pop_ready()
    third = repo.pop_ready()
    assert first is not None and first["project_id"] == "older"
    assert second is not None and second["project_id"] == "overdue"
    assert third is None


def test_queue_repository_default_day_uses_scheduler_config_timezone(pg_pool, monkeypatch):
    create_project("novel_a")
    SchedulerConfig.load(create_if_missing=True).save({"timezone": "America/Los_Angeles"})
    moment = datetime(2026, 12, 21, 3, 30, tzinfo=timezone.utc)

    class Frozen(datetime):
        @classmethod
        def now(cls, tz=None):
            return moment if tz is None else moment.astimezone(tz)

    monkeypatch.setattr("ai_novel.db.queue_repo.datetime", Frozen)
    repo = QueueRepository()
    next_at = datetime(2026, 12, 22, 3, 30, tzinfo=timezone.utc)
    repo.record_run("novel_a", 1, next_at)

    assert str(repo.get("novel_a")["today_date"]) == "2026-12-20"
    assert repo.get_chapters_today("novel_a") == 1
    assert repo.get_chapters_today("novel_a", day="2026-12-20") == 1
    assert repo.get_chapters_today("novel_a", day="2026-12-21") == 0

    SchedulerConfig.load().save({"timezone": "Europe/London"})
    assert repo.get_chapters_today("novel_a") == 0
    repo.record_run("novel_a", 2, next_at)
    assert str(repo.get("novel_a")["today_date"]) == "2026-12-21"


def test_record_manual_chapter_reads_now_once(pg_pool, monkeypatch):
    create_project("novel_a", progress={"current_chapter": 1})
    moments = [
        datetime(2035, 12, 21, 7, 30, tzinfo=timezone.utc),  # LA: 2035-12-20
        datetime(2035, 12, 21, 8, 30, tzinfo=timezone.utc),  # LA: 2035-12-21
    ]

    class FakeDatetime(datetime):
        calls = 0

        @classmethod
        def now(cls, tz=None):
            value = moments[min(cls.calls, len(moments) - 1)]
            cls.calls += 1
            return value if tz is not None else value.replace(tzinfo=None)

    monkeypatch.setattr("ai_novel.orchestrator.app.datetime", FakeDatetime)
    NovelOrchestrator(llm=None).record_manual_chapter("novel_a")

    assert str(QueueRepository().get("novel_a")["today_date"]) == "2035-12-20"
    assert FakeDatetime.calls == 1


def test_vote_character_poll_rejects_invalid_and_missing_ids(pg_pool):
    create_project("p1")
    register_pg_users("u1")
    svc = InteractService()
    with pytest.raises(ValueError, match="not found"):
        svc.vote_character_poll("u1", "../escape", "c1")
    with pytest.raises(ValueError, match="not found"):
        svc.vote_character_poll("u1", "cp_missing", "c1")


def test_concurrent_poll_create_votes_keep_counts_and_single_active(pg_pool):
    create_project("p1")
    users = tuple(f"u{i}" for i in range(6))
    register_pg_users(*users)
    svc = InteractService()

    for round_no in range(3):
        poll = svc.create_character_poll("p1", f"W{round_no}", "Best?", _candidates())
        barrier = threading.Barrier(len(users) + 1)
        successes: list[str] = []
        closed_errors: list[Exception] = []
        unexpected: list[Exception] = []
        create_errors: list[Exception] = []
        lock = threading.Lock()

        def vote(uid: str):
            barrier.wait()
            try:
                svc.vote_character_poll(uid, poll.poll_id, "c1")
                with lock:
                    successes.append(uid)
            except ValueError as exc:
                with lock:
                    closed_errors.append(exc)
            except Exception as exc:
                with lock:
                    unexpected.append(exc)

        def create():
            barrier.wait()
            try:
                svc.create_character_poll("p1", f"W{round_no}b", "Next?", _candidates())
            except Exception as exc:
                create_errors.append(exc)

        threads = [threading.Thread(target=vote, args=(u,)) for u in users]
        threads.append(threading.Thread(target=create))
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10)
        assert all(not t.is_alive() for t in threads)
        assert not create_errors and not unexpected

        old = svc.get_character_poll(poll.poll_id)
        assert old is not None and old.status == "closed"
        votes = svc.store.list_votes(poll.poll_id)
        assert old.total_votes == len(votes) == len(successes)
        assert sum(c.vote_count for c in old.candidates) == old.total_votes
        assert len([p for p in svc.list_character_polls("p1") if p.status == "active"]) == 1


def test_concurrent_character_poll_creations_leave_one_active(pg_pool):
    create_project("p1")
    svc = InteractService()
    barrier = threading.Barrier(6)
    errors: list[Exception] = []

    def create(idx: int):
        barrier.wait()
        try:
            svc.create_character_poll("p1", f"W{idx}", "Best?", _candidates())
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=create, args=(i,)) for i in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)
    assert all(not t.is_alive() for t in threads)
    assert not errors
    polls = svc.list_character_polls("p1")
    assert len(polls) == 6
    assert len([p for p in polls if p.status == "active"]) == 1


def test_interaction_delete_and_upsert_reject_empty_keys_and_match_exact_type(pg_pool):
    create_project("p1")
    repo = UserRepository()
    repo.save_user(User(user_id="u1"))
    repo.add_interaction(UserInteraction(
        user_id="u1", interaction_type="plot_choice", project_id="p1",
        choice_id="pc_1", status="a",
    ))
    repo.add_interaction(UserInteraction(
        user_id="u1", interaction_type="plot_choice", project_id="p1",
        choice_id="pc_2", status="b",
    ))
    assert len(repo.list_interactions("u1")) == 2

    with pytest.raises(ValueError):
        repo.upsert_interaction(UserInteraction(
            user_id="u1", interaction_type="plot_choice", project_id="p1",
            choice_id=None, poll_id="", status="empty",
        ))
    assert len(repo.list_interactions("u1")) == 2

    with pytest.raises(ValueError):
        repo.delete_interaction_by_key("u1", "plot_choice", "")
    assert len(repo.list_interactions("u1")) == 2

    repo.add_interaction(UserInteraction(
        user_id="u1", interaction_type="plot_choice", project_id="p1",
        choice_id="shared", status="plot",
    ))
    repo.add_interaction(UserInteraction(
        user_id="u1", interaction_type="character_vote", project_id="p1",
        poll_id="shared", candidate_id="c1", status="char",
    ))
    repo.delete_interaction_by_key("u1", "plot_choice", "shared")
    remaining = repo.list_interactions("u1")
    assert not any(i.interaction_type == "plot_choice" and i.choice_id == "shared" for i in remaining)
    assert any(i.interaction_type == "character_vote" and i.poll_id == "shared" for i in remaining)

    repo.add_interaction(UserInteraction(
        user_id="u1", interaction_type="character_vote", project_id="p1",
        poll_id="pc_new", candidate_id="c2", status="char2",
    ))
    repo.upsert_interaction(UserInteraction(
        user_id="u1", interaction_type="plot_choice", project_id="p1",
        choice_id="pc_new", status="plot2",
    ))
    after = repo.list_interactions("u1")
    assert any(i.interaction_type == "plot_choice" and i.choice_id == "pc_new" for i in after)
    assert any(i.interaction_type == "character_vote" and i.poll_id == "pc_new" for i in after)


def test_db_writes_normalize_naive_datetimes_to_utc(pg_pool):
    create_project("p1")
    repo = InteractRepository()
    choice = PlotChoice(
        choice_id="pc_naive_write",
        project_id="p1",
        chapter_seq=1,
        chapter_title="Ch 1",
        question="Q?",
        description="",
        deadline=datetime(2026, 1, 3, 4, 5, 6),
        options=_options(),
        created_at=datetime(2026, 1, 2, 3, 4, 5),
    )
    repo.save_plot_choice(choice)
    poll = CharacterPoll(
        poll_id="cp_naive_write",
        project_id="p1",
        week_label="W1",
        question="Q?",
        description="",
        candidates=_candidates(),
        status="closed",
        created_at=datetime(2026, 1, 4, 5, 6, 7),
        closed_at=datetime(2026, 1, 5, 6, 7, 8),
    )
    repo.save_character_poll(poll)

    loaded_choice = repo.get_plot_choice("pc_naive_write")
    loaded_poll = repo.get_character_poll("cp_naive_write")
    assert loaded_choice.created_at.tzinfo is not None
    assert loaded_choice.deadline.tzinfo is not None
    assert loaded_poll.created_at.tzinfo is not None
    assert loaded_poll.closed_at.tzinfo is not None
