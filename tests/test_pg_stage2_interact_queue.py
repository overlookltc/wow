"""Stage P2-2 behavioral tests against real PostgreSQL."""
from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone

import pytest

from ai_novel.db.interact_repo import InteractRepository
from ai_novel.db.project_repo import ProjectRepository
from ai_novel.db.queue_repo import QueueRepository
from ai_novel.db.user_repo import UserRepository
from ai_novel.interact.models import (
    CharacterCandidate,
    CharacterPoll,
    PlotChoice,
    PlotOption,
)
from ai_novel.models import ProjectManifest
from ai_novel.orchestrator.scheduler_config import SchedulerConfig
from ai_novel.user.models import User


def _seed_project(project_id: str, status: str = "serializing") -> ProjectManifest:
    manifest = ProjectManifest(
        project_id=project_id,
        status=status,
        title=f"Novel {project_id}",
        genre="悬疑",
        created_at=datetime(2026, 12, 1, 0, 0, tzinfo=timezone.utc),
    )
    return ProjectRepository().create(manifest)


def _seed_users(*user_ids: str) -> None:
    repo = UserRepository()
    for uid in user_ids:
        repo.save_user(User(user_id=uid))


def _make_choice(project_id: str, choice_id: str, chapter_seq: int = 1) -> PlotChoice:
    return PlotChoice(
        choice_id=choice_id,
        project_id=project_id,
        chapter_seq=chapter_seq,
        chapter_title=f"第{chapter_seq}章",
        question="主角该怎么做？",
        description="决定下一章走向",
        deadline=datetime.now(timezone.utc) + timedelta(days=1),
        options=[
            PlotOption(option_id="opt_a", label="A", title="正面迎战", description="", hint=""),
            PlotOption(option_id="opt_b", label="B", title="暂避锋芒", description="", hint=""),
            PlotOption(option_id="opt_c", label="C", title="设下陷阱", description="", hint=""),
        ],
    )


def _make_poll(project_id: str, poll_id: str, week_label: str = "2026-W51") -> CharacterPoll:
    return CharacterPoll(
        poll_id=poll_id,
        project_id=project_id,
        week_label=week_label,
        question="本周人气角色",
        description="选出你最喜欢的角色",
        candidates=[
            CharacterCandidate(candidate_id="c1", name="苏晚", role="主角", quote="..."),
            CharacterCandidate(candidate_id="c2", name="陆沉", role="宿敌", quote="..."),
        ],
    )


# ── InteractRepository ─────────────────────────────────────────────────────


def test_interact_repo_choice_and_poll_crud_and_direct_lookup(pg_pool):
    _seed_project("p1")
    _seed_project("p2")
    _seed_users("u1", "u2")

    repo = InteractRepository()
    repo.save_plot_choice(_make_choice("p1", "ch_p1_1", chapter_seq=1))
    repo.save_plot_choice(_make_choice("p2", "ch_p2_1", chapter_seq=1))
    repo.save_character_poll(_make_poll("p1", "poll_p1_w1", week_label="2026-W50"))
    repo.save_character_poll(_make_poll("p2", "poll_p2_w1", week_label="2026-W51"))

    # Direct lookup by ID without any external index file.
    c1 = repo.get_plot_choice("ch_p1_1")
    assert c1 is not None and c1.project_id == "p1"
    assert repo.get_plot_choice("missing") is None
    assert [c.choice_id for c in repo.list_plot_choices("p1")] == ["ch_p1_1"]

    p1 = repo.get_character_poll("poll_p1_w1")
    assert p1 is not None and p1.project_id == "p1"
    assert repo.get_character_poll("missing") is None
    assert [p.poll_id for p in repo.list_character_polls("p1")] == ["poll_p1_w1"]
    assert {p.poll_id for p in repo.list_all_character_polls()} == {"poll_p1_w1", "poll_p2_w1"}

    # Vote dedup + vote change updates counts atomically.
    repo.record_plot_vote("u1", "ch_p1_1", "opt_a", "p1")
    repo.record_plot_vote("u1", "ch_p1_1", "opt_b", "p1")
    repo.record_plot_vote("u2", "ch_p1_1", "opt_b", "p1")
    updated_choice = repo.get_plot_choice("ch_p1_1")
    assert updated_choice is not None
    assert updated_choice.total_votes == 2
    assert {o.option_id: o.vote_count for o in updated_choice.options} == {
        "opt_a": 0,
        "opt_b": 2,
        "opt_c": 0,
    }
    assert repo.get_plot_vote("u1", "ch_p1_1").option_id == "opt_b"
    assert len(repo.list_plot_votes("ch_p1_1")) == 2

    # Character vote dedup + close_active preserves counts.
    repo.record_character_vote("u1", "poll_p1_w1", "c1", "p1")
    repo.record_character_vote("u1", "poll_p1_w1", "c2", "p1")
    closed_at = datetime(2026, 12, 20, 12, 0, tzinfo=timezone.utc)
    assert repo.close_active_character_polls("p1", closed_at) == 1
    closed = repo.get_character_poll("poll_p1_w1")
    assert closed is not None
    assert closed.status == "closed"
    assert closed.closed_at == closed_at
    assert closed.total_votes == 1
    assert {c.candidate_id: c.vote_count for c in closed.candidates} == {"c1": 0, "c2": 1}
    assert [p.poll_id for p in repo.list_all_character_polls(status="active")] == ["poll_p2_w1"]

    # Read methods succeed under READ ONLY transaction.
    with pg_pool.connection() as conn:
        conn.execute("SET TRANSACTION READ ONLY")
        try:
            assert repo.get_plot_choice("ch_p1_1", conn=conn) is not None
            assert repo.list_plot_choices("p1", conn=conn)
            assert repo.get_character_poll("poll_p1_w1", conn=conn) is not None
            assert repo.list_character_polls("p1", conn=conn)
            assert repo.get_plot_vote("u1", "ch_p1_1", conn=conn) is not None
            assert repo.get_character_vote("u1", "poll_p1_w1", conn=conn) is not None
            assert repo.list_plot_votes("ch_p1_1", conn=conn)
            assert repo.list_character_votes("poll_p1_w1", conn=conn)
        finally:
            conn.rollback()


def test_interact_repo_concurrent_votes_keep_exact_counts(pg_pool):
    _seed_project("p_conc")
    n_voters = 12
    user_ids = [f"voter_{i}" for i in range(n_voters)]
    _seed_users(*user_ids)

    repo = InteractRepository()
    repo.save_plot_choice(_make_choice("p_conc", "ch_conc"))
    repo.save_character_poll(_make_poll("p_conc", "poll_conc"))

    choice_options = ["opt_a", "opt_b", "opt_c"]
    expected_choice = {"opt_a": 0, "opt_b": 0, "opt_c": 0}
    for i in range(n_voters):
        expected_choice[choice_options[i % 3]] += 1

    poll_cands = ["c1", "c2"]
    expected_poll = {"c1": 0, "c2": 0}
    for i in range(n_voters):
        expected_poll[poll_cands[i % 2]] += 1

    barrier = threading.Barrier(4)

    def vote_batch(indices: list[int]) -> None:
        barrier.wait()
        for i in indices:
            repo.record_plot_vote(user_ids[i], "ch_conc", choice_options[i % 3], "p_conc")
            repo.record_character_vote(user_ids[i], "poll_conc", poll_cands[i % 2], "p_conc")

    batches = [list(range(k, n_voters, 4)) for k in range(4)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(vote_batch, batches))

    final_choice = repo.get_plot_choice("ch_conc")
    assert final_choice is not None
    assert final_choice.total_votes == n_voters
    assert {o.option_id: o.vote_count for o in final_choice.options} == expected_choice

    final_poll = repo.get_character_poll("poll_conc")
    assert final_poll is not None
    assert final_poll.total_votes == n_voters
    assert {c.candidate_id: c.vote_count for c in final_poll.candidates} == expected_poll


# ── QueueRepository ────────────────────────────────────────────────────────


def test_queue_repo_skip_locked_claim_and_status_filtering(pg_pool):
    _seed_project("p_first", status="serializing")
    _seed_project("p_second", status="suspended")
    _seed_project("p_init", status="init")
    _seed_project("p_done", status="completed")
    _seed_project("p_future", status="serializing")

    q = QueueRepository()
    now = datetime.now(timezone.utc)
    q.upsert("p_first", now - timedelta(minutes=30))
    q.upsert("p_second", now - timedelta(minutes=20))
    q.upsert("p_init", now - timedelta(minutes=50))
    q.upsert("p_done", now - timedelta(minutes=40))
    q.upsert("p_future", now + timedelta(hours=2))

    # Deterministic SKIP LOCKED proof: conn1 holds FOR UPDATE lock on p_first,
    # conn2 must immediately skip p_first and claim p_second instead of blocking or duplicating.
    with pg_pool.transaction() as conn1:
        locked = conn1.execute(
            "SELECT project_id FROM publishing_queue WHERE project_id = 'p_first' FOR UPDATE"
        ).fetchone()
        assert locked == {"project_id": "p_first"}

        claimed_by_2 = q.claim_next_due()
        assert claimed_by_2 is not None
        assert claimed_by_2["project_id"] == "p_second"
        assert claimed_by_2["status"] == "running"

    # Now conn1 released lock; next claim gets p_first.
    claimed_by_1 = q.claim_next_due()
    assert claimed_by_1 is not None
    assert claimed_by_1["project_id"] == "p_first"
    assert claimed_by_1["status"] == "running"

    # init, completed, and future projects are never claimed.
    assert q.claim_next_due() is None

    # Concurrent double-claim race: reset both to pending and claim from 4 threads simultaneously.
    q.set_idle("p_first")
    q.set_idle("p_second")
    barrier = threading.Barrier(4)

    def try_claim(_idx: int):
        barrier.wait()
        return q.claim_next_due()

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(try_claim, range(4)))

    claimed_ids = [r["project_id"] for r in results if r is not None]
    assert len(claimed_ids) == 2
    assert set(claimed_ids) == {"p_first", "p_second"}


def test_queue_repo_local_day_rollover_and_readonly_queries(pg_pool):
    _seed_project("p_tz", status="serializing")
    SchedulerConfig().save({"timezone": "America/Los_Angeles"})

    q = QueueRepository()
    next_at = datetime(2026, 12, 22, 18, 0, tzinfo=timezone.utc)
    day1 = date(2026, 12, 20)
    day2 = date(2026, 12, 21)

    q.record_run("p_tz", chapter_seq=1, next_scheduled_at=next_at, day=day1)
    q.record_run("p_tz", chapter_seq=2, next_scheduled_at=next_at, day=day1)
    assert q.get_chapters_today("p_tz", day=day1) == 2
    assert q.get_chapters_today("p_tz", day=day2) == 0

    # Rolling over to day2 resets counter to 1.
    q.record_run("p_tz", chapter_seq=3, next_scheduled_at=next_at, day=day2)
    assert q.get_chapters_today("p_tz", day=day2) == 1
    assert q.get_chapters_today("p_tz", day="2026-12-21") == 1
    assert q.get_chapters_today("p_tz", day=day1) == 0

    entry = q.get("p_tz")
    assert entry is not None
    assert entry["last_chapter_seq"] == 3
    assert entry["today_date"] == day2
    assert entry["status"] == "pending"

    # Read methods succeed inside READ ONLY transaction.
    with pg_pool.connection() as conn:
        conn.execute("SET TRANSACTION READ ONLY")
        try:
            assert q.get("p_tz", conn=conn) is not None
            assert len(q.list_all(conn=conn)) == 1
            assert q.get_chapters_today("p_tz", day=day2, conn=conn) == 1
        finally:
            conn.rollback()

    q.reset_daily_counter("p_tz")
    assert q.get_chapters_today("p_tz", day=day2) == 0
    q.delete("p_tz")
    assert q.get("p_tz") is None
