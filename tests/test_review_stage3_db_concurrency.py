"""Stage 3 regressions: inode-aware DB cache, queue UTC, poll locks, schema locks, UTC DB writes."""
from __future__ import annotations

import json
import shutil
import sqlite3
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch
from zoneinfo import ZoneInfo

import pytest
from fastapi.testclient import TestClient
from filelock import FileLock

from ai_novel.api.server import app
from ai_novel.db.connection import DBManager
from ai_novel.db.interact_repo import InteractRepository
from ai_novel.db.queue_repo import QueueRepository
from ai_novel.db.schema import (
    PROJECT_SCHEMA,
    _db_init_lock_path,
    clear_init_cache,
    init_platform_db,
    init_project_db,
)
from ai_novel.db.user_repo import UserRepository
from ai_novel.interact import index as interact_index
from ai_novel.interact.models import (
    CharacterCandidate,
    CharacterPoll,
    PlotChoice,
    PlotOption,
    VoteRecord,
)
from ai_novel.interact.service import InteractService
from ai_novel.interact.store import InteractStore
from ai_novel.models import ProjectManifest
from ai_novel.orchestrator.app import NovelOrchestrator
from ai_novel.orchestrator.scheduler_config import SchedulerConfig
from ai_novel.user.models import ReadingProgress, User, UserInteraction


def _write_manifest(project_dir: Path, project_id: str | None = None, current_chapter: int = 1) -> Path:
    project_dir.mkdir(parents=True, exist_ok=True)
    pid = project_id or project_dir.name
    manifest = ProjectManifest(
        project_id=pid,
        status="serializing",
        title="Stage Three",
        genre="fantasy",
        created_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        schedule={
            "frequency_hours": 24,
            "preferred_time_window": None,
            "max_chapters_per_day": 1,
        },
        progress={"current_chapter": current_chapter, "total_published_words": 0},
    )
    path = project_dir / "manifest.json"
    path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    return path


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


def _project_and_service(tmp_path: Path, pid: str = "p1", users: tuple[str, ...] = ("u1",)) -> tuple[Path, InteractService]:
    from tests.conftest import register_users

    project = tmp_path / pid
    _write_manifest(project, pid)
    register_users(tmp_path, *users)
    return project, InteractService(project)


# ── P0-03: DBManager inode-aware cache ──────────────────────────────────────


def test_dbmanager_reopens_after_unlink_and_external_new_inode(tmp_path):
    project_dir = tmp_path / "p1"
    project_dir.mkdir()
    db_path = project_dir / "novel.db"
    t0 = datetime(2026, 12, 21, 0, 0, tzinfo=timezone.utc)
    repo = QueueRepository(db_path)
    repo.upsert("p1", t0)
    assert DBManager.get(db_path).execute("SELECT COUNT(*) FROM publishing_queue").fetchone()[0] == 1

    # Delete and recreate the directory while the same thread keeps its cached connection.
    shutil.rmtree(project_dir)
    project_dir.mkdir()
    assert not db_path.exists()
    repo_after = QueueRepository(db_path)
    assert db_path.exists()
    assert repo_after.get("p1") is None

    # Externally create a brand-new database inode with its own state; the long-lived
    # thread must switch to the new inode instead of reading/writing the unlinked one.
    shutil.rmtree(project_dir)
    project_dir.mkdir()
    raw = sqlite3.connect(str(db_path))
    try:
        raw.executescript(PROJECT_SCHEMA)
        raw.execute(
            "INSERT INTO publishing_queue (project_id, scheduled_at, status, chapters_today, today_date) "
            "VALUES ('p1', ?, 'running', 99, '2099-01-01')",
            (t0.isoformat(),),
        )
        raw.commit()
    finally:
        raw.close()

    repo_new = QueueRepository(db_path)
    row = repo_new.get("p1")
    assert row is not None
    assert row["status"] == "running"
    assert row["chapters_today"] == 99
    repo_new.upsert("p2", t0)

    check = sqlite3.connect(str(db_path))
    try:
        rows = check.execute(
            "SELECT project_id, status, chapters_today FROM publishing_queue ORDER BY project_id"
        ).fetchall()
    finally:
        check.close()
    assert rows == [("p1", "running", 99), ("p2", "pending", 0)]


# ── P1-04: QueueRepository UTC normalization + scheduler timezone day ───────


def test_queue_repository_normalizes_scheduled_at_and_pops_by_instant(tmp_path):
    repo = QueueRepository(tmp_path / "q.db")
    now = datetime.now(timezone.utc)
    la = ZoneInfo("America/Los_Angeles")
    lon = ZoneInfo("Europe/London")

    future = (now + timedelta(hours=6)).astimezone(la)
    overdue = (now - timedelta(hours=2)).astimezone(lon)
    older = (now - timedelta(hours=4)).astimezone(la)
    naive_future = datetime(2099, 1, 1, 0, 0)

    repo.upsert("future", future)
    repo.upsert("overdue", overdue)
    repo.upsert("older", older)
    repo.upsert("naive_future", naive_future)

    conn = sqlite3.connect(str(repo.db_path))
    try:
        stored = dict(conn.execute("SELECT project_id, scheduled_at FROM publishing_queue").fetchall())
    finally:
        conn.close()
    for value in stored.values():
        assert value.endswith("+00:00"), value
        assert datetime.fromisoformat(value).tzinfo is not None
    assert stored["naive_future"] == "2099-01-01T00:00:00+00:00"

    first = repo.pop_ready()
    second = repo.pop_ready()
    third = repo.pop_ready()
    assert first is not None and first["project_id"] == "older"
    assert second is not None and second["project_id"] == "overdue"
    assert third is None


def test_queue_repository_default_day_uses_scheduler_config_timezone(tmp_path, monkeypatch):
    ws = tmp_path / "ws"
    project_dir = ws / "novel_a"
    project_dir.mkdir(parents=True)
    SchedulerConfig.load(ws, create_if_missing=True).save(
        {"timezone": "America/Los_Angeles"}
    )

    moment = datetime(2026, 12, 21, 3, 30, tzinfo=timezone.utc)

    class Frozen(datetime):
        @classmethod
        def now(cls, tz=None):
            return moment if tz is None else moment.astimezone(tz)

    monkeypatch.setattr("ai_novel.db.queue_repo.datetime", Frozen)
    repo = QueueRepository(project_dir / "novel.db")
    next_at = datetime(2026, 12, 22, 3, 30, tzinfo=timezone.utc)
    repo.record_run("novel_a", 1, next_at)

    assert repo.get("novel_a")["today_date"] == "2026-12-20"
    assert repo.get_chapters_today("novel_a") == 1
    assert repo.get_chapters_today("novel_a", day="2026-12-20") == 1
    assert repo.get_chapters_today("novel_a", day="2026-12-21") == 0

    SchedulerConfig.load(ws).save({"timezone": "Europe/London"})
    assert repo.get_chapters_today("novel_a") == 0
    repo.record_run("novel_a", 2, next_at)
    assert repo.get("novel_a")["today_date"] == "2026-12-21"


def test_record_manual_chapter_reads_now_once(tmp_path, monkeypatch):
    project = tmp_path / "novel_a"
    _write_manifest(project, "novel_a", current_chapter=1)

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
    orch = NovelOrchestrator(tmp_path, llm=None)
    orch.record_manual_chapter("novel_a")

    repo = QueueRepository(project / "novel.db")
    assert repo.get("novel_a")["today_date"] == "2035-12-20"
    assert FakeDatetime.calls == 1


# ── P1-05 / P1-07: poll locking and half-failure self-healing ───────────────


def test_vote_character_poll_validates_poll_id_without_creating_lock(tmp_path):
    _, svc = _project_and_service(tmp_path)
    with pytest.raises(ValueError, match="not found"):
        svc.vote_character_poll("u1", "../escape", "c1")
    with pytest.raises(ValueError, match="not found"):
        svc.vote_character_poll("u1", "cp_missing", "c1")
    assert not list(tmp_path.glob(".poll_*.lock"))


def test_character_poll_create_and_vote_share_project_lock(tmp_path):
    project, svc = _project_and_service(tmp_path, users=("u1",))
    p1 = svc.create_character_poll("p1", "W1", "Best?", _candidates())
    lock_path = tmp_path / ".poll_p1.lock"

    vote_result: list[object] = []
    vote_errors: list[Exception] = []
    create_errors: list[Exception] = []

    def run_vote():
        try:
            vote_result.append(svc.vote_character_poll("u1", p1.poll_id, "c1"))
        except Exception as exc:  # expected ValueError if create wins the lock
            vote_errors.append(exc)

    def run_create():
        try:
            svc.create_character_poll("p1", "W2", "Best W2?", _candidates())
        except Exception as exc:
            create_errors.append(exc)

    with FileLock(str(lock_path)):
        vote_thread = threading.Thread(target=run_vote)
        create_thread = threading.Thread(target=run_create)
        vote_thread.start()
        create_thread.start()
        time.sleep(0.2)
        assert vote_thread.is_alive()
        assert create_thread.is_alive()
    vote_thread.join(timeout=5)
    create_thread.join(timeout=5)
    assert not vote_thread.is_alive()
    assert not create_thread.is_alive()
    assert not create_errors

    if vote_result:
        assert not vote_errors
        assert vote_result[0].total_votes == 1
    else:
        assert len(vote_errors) == 1 and isinstance(vote_errors[0], ValueError)

    polls = svc.list_character_polls("p1")
    assert len([p for p in polls if p.status == "active"]) == 1
    old = svc.get_character_poll(p1.poll_id)
    assert old is not None and old.status == "closed"
    assert old.total_votes == len(svc.store.list_votes(p1.poll_id))
    if vote_result:
        assert old.total_votes == 1
        assert next(c for c in old.candidates if c.candidate_id == "c1").vote_count == 1
    else:
        assert old.total_votes == 0


def test_concurrent_poll_create_votes_keep_counts_and_single_active(tmp_path):
    users = tuple(f"u{i}" for i in range(6))
    _, svc = _project_and_service(tmp_path, users=users)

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


def test_concurrent_character_poll_creations_leave_one_active(tmp_path):
    _, svc = _project_and_service(tmp_path)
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


def test_plot_vote_half_failure_self_heals_and_close_uses_latest_counts(tmp_path):
    _, svc = _project_and_service(tmp_path)
    repo = svc.store._repo("p1")

    choice = svc.create_plot_choice("p1", 1, "C1", "Q?", "", _options())
    with patch.object(
        repo,
        "recompute_plot_choice_counts",
        side_effect=sqlite3.OperationalError("database is locked"),
    ):
        with pytest.raises(sqlite3.OperationalError):
            svc.vote_plot_choice("u1", choice.choice_id, "opt_b")

    assert len(svc.store.list_votes(choice.choice_id)) == 1
    retried = svc.vote_plot_choice("u1", choice.choice_id, "opt_b")
    assert retried.total_votes == 1
    assert next(o for o in retried.options if o.option_id == "opt_b").vote_count == 1

    choice2 = svc.create_plot_choice("p1", 2, "C2", "Q2?", "", _options())
    with patch.object(
        repo,
        "recompute_plot_choice_counts",
        side_effect=sqlite3.OperationalError("database is locked"),
    ):
        with pytest.raises(sqlite3.OperationalError):
            svc.vote_plot_choice("u1", choice2.choice_id, "opt_b")

    closed = svc.close_plot_choice(choice2.choice_id)
    assert closed.status == "resolved"
    assert closed.winner_option_id == "opt_b"
    assert closed.total_votes == 1
    assert next(o for o in closed.options if o.option_id == "opt_b").vote_count == 1


def test_character_vote_half_failure_self_heals_on_same_option_retry(tmp_path):
    _, svc = _project_and_service(tmp_path)
    repo = svc.store._repo("p1")
    poll = svc.create_character_poll("p1", "W1", "Best?", _candidates())

    with patch.object(
        repo,
        "recompute_character_poll_counts",
        side_effect=sqlite3.OperationalError("database is locked"),
    ):
        with pytest.raises(sqlite3.OperationalError):
            svc.vote_character_poll("u1", poll.poll_id, "c1")

    assert len(svc.store.list_votes(poll.poll_id)) == 1
    retried = svc.vote_character_poll("u1", poll.poll_id, "c1")
    assert retried.total_votes == 1
    assert next(c for c in retried.candidates if c.candidate_id == "c1").vote_count == 1


# ── P1-06: per-path schema lock + migration rollback/triggers ───────────────


def test_schema_cache_hit_not_blocked_by_other_db_init_lock(tmp_path, monkeypatch):
    platform_db = tmp_path / "platform.db"
    proj_db = tmp_path / "proj_a" / "novel.db"
    proj_db.parent.mkdir(parents=True)
    init_platform_db(platform_db)

    ext_lock = FileLock(str(_db_init_lock_path(proj_db)))
    ext_lock.acquire(timeout=5)

    from ai_novel.db import schema as schema_mod

    entered = threading.Event()
    orig_acquire = schema_mod._acquire_db_init_lock

    def wrapped_acquire(path):
        entered.set()
        return orig_acquire(path)

    monkeypatch.setattr(schema_mod, "_acquire_db_init_lock", wrapped_acquire)
    errors: list[Exception] = []

    def run_proj_init():
        try:
            init_project_db(proj_db)
        except Exception as exc:
            errors.append(exc)

    t1 = threading.Thread(target=run_proj_init)
    cached_done = threading.Event()

    def run_cached_platform_init():
        init_platform_db(platform_db)
        cached_done.set()

    t2 = threading.Thread(target=run_cached_platform_init)
    try:
        t1.start()
        assert entered.wait(timeout=2)
        t2.start()
        try:
            assert cached_done.wait(timeout=0.5), (
                "cached init blocked behind another DB path's file lock"
            )
        finally:
            if ext_lock.is_locked:
                ext_lock.release()
        t1.join(timeout=5)
        t2.join(timeout=5)
    finally:
        try:
            if ext_lock.is_locked:
                ext_lock.release()
        except Exception:
            pass
        for thread in (t1, t2):
            thread.join(timeout=5)
    assert not t1.is_alive()
    assert not t2.is_alive()
    assert not errors


@pytest.mark.parametrize("kind", ["platform", "project"])
def test_schema_migration_failure_rolls_back_and_keeps_triggers(tmp_path, kind, monkeypatch):
    if kind == "platform":
        db_path = tmp_path / "platform.db"
        init_platform_db(db_path)
        raw = sqlite3.connect(str(db_path))
        try:
            for uid in ("u1", "u2"):
                raw.execute(
                    "INSERT INTO users (user_id, openid, nickname, created_at, updated_at) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (uid, uid, "N", "2026-01-01T00:00:00+00:00", "2026-01-02 03:04:05"),
                )
            raw.commit()
        finally:
            raw.close()
        expected_triggers = {
            "trg_users_updated_at",
            "trg_reading_progress_updated_at",
            "trg_subscriptions_updated_at",
        }
        init_fn = init_platform_db
    else:
        db_path = tmp_path / "novel.db"
        init_project_db(db_path)
        raw = sqlite3.connect(str(db_path))
        try:
            for pid in ("p1", "p2"):
                raw.execute(
                    "INSERT INTO publishing_queue (project_id, scheduled_at, status, updated_at) "
                    "VALUES (?, ?, 'pending', ?)",
                    (pid, "2026-01-01T00:00:00+00:00", "2026-01-02 03:04:05"),
                )
            raw.commit()
        finally:
            raw.close()
        expected_triggers = {"trg_publishing_queue_updated_at"}
        init_fn = init_project_db

    clear_init_cache()
    from ai_novel.db import schema as schema_mod

    orig_norm = schema_mod._normalize_utc_timestamp
    calls = {"n": 0}

    def flaky(value):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("injected normalization error")
        return orig_norm(value)

    with patch.object(schema_mod, "_normalize_utc_timestamp", side_effect=flaky):
        with pytest.raises(RuntimeError, match="injected normalization error"):
            init_fn(db_path)

    conn = DBManager.get(db_path)
    assert conn.in_transaction is False
    triggers = {
        row[0]
        for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'trigger'")
    }
    assert expected_triggers <= triggers
    with DBManager.transaction(db_path) as tx:
        assert tx.execute("SELECT 1").fetchone()[0] == 1


def test_migration_normalizes_new_timestamp_columns(tmp_path):
    proj_db = tmp_path / "novel.db"
    platform_db = tmp_path / "platform.db"
    init_project_db(proj_db)
    init_platform_db(platform_db)

    conn = sqlite3.connect(str(proj_db))
    try:
        conn.execute(
            "INSERT INTO plot_choices (choice_id, project_id, chapter_seq, question, options_json, created_at, deadline) "
            "VALUES ('pc1', 'p1', 1, 'Q?', '[]', '2026-01-02 03:04:05', '2026-01-03 04:05:06')"
        )
        conn.execute(
            "INSERT INTO character_polls (poll_id, project_id, week_label, question, candidates_json, created_at, closed_at) "
            "VALUES ('cp1', 'p1', 'W1', 'Q?', '[]', '2026-01-04 05:06:07', '2026-01-05 06:07:08')"
        )
        conn.commit()
    finally:
        conn.close()

    conn = sqlite3.connect(str(platform_db))
    try:
        conn.execute(
            "INSERT INTO user_interactions (user_id, type, data, created_at) "
            "VALUES ('u1', 'plot_choice', '{}', '2026-01-06 07:08:09')"
        )
        conn.commit()
    finally:
        conn.close()

    DBManager.close_all()
    init_project_db(proj_db)
    init_platform_db(platform_db)

    expected = "2026-01-02T03:04:05.000+00:00"
    conn = sqlite3.connect(str(proj_db))
    try:
        created = conn.execute("SELECT created_at FROM plot_choices WHERE choice_id='pc1'").fetchone()[0]
        deadline = conn.execute("SELECT deadline FROM plot_choices WHERE choice_id='pc1'").fetchone()[0]
        poll_created = conn.execute("SELECT created_at FROM character_polls WHERE poll_id='cp1'").fetchone()[0]
        poll_closed = conn.execute("SELECT closed_at FROM character_polls WHERE poll_id='cp1'").fetchone()[0]
    finally:
        conn.close()
    assert created == expected
    assert deadline == "2026-01-03T04:05:06.000+00:00"
    assert poll_created == "2026-01-04T05:06:07.000+00:00"
    assert poll_closed == "2026-01-05T06:07:08.000+00:00"
    for value in (created, deadline, poll_created, poll_closed):
        assert datetime.fromisoformat(value).tzinfo is not None

    conn = sqlite3.connect(str(platform_db))
    try:
        interaction_created = conn.execute(
            "SELECT created_at FROM user_interactions WHERE user_id='u1'"
        ).fetchone()[0]
    finally:
        conn.close()
    assert interaction_created == "2026-01-06T07:08:09.000+00:00"
    assert datetime.fromisoformat(interaction_created).tzinfo is not None


# ── P1-08: index written after DB, orphan votes rejected ────────────────────


def test_store_writes_db_before_index_and_rejects_phantom_votes(tmp_path):
    from tests.conftest import register_users

    project = tmp_path / "p1"
    _write_manifest(project, "p1")
    register_users(tmp_path, "u1")
    store = InteractStore(project)
    ws = project.parent

    choice = PlotChoice(
        choice_id="pc_orphan1",
        project_id="p1",
        chapter_seq=1,
        chapter_title="Ch 1",
        question="Q?",
        description="",
        deadline=datetime.now(timezone.utc) + timedelta(days=7),
        options=_options(),
    )
    with patch.object(InteractRepository, "save_plot_choice", side_effect=RuntimeError("db write failed")):
        with pytest.raises(RuntimeError, match="db write failed"):
            store.save_plot_choice(choice)
    assert interact_index.get_choice_project("pc_orphan1", workspace=ws) is None
    with pytest.raises(ValueError, match="not registered"):
        store.record_vote(VoteRecord(
            vote_id="v1", user_id="u1", poll_type="plot_choice",
            poll_id="pc_orphan1", option_id="opt_a",
        ))

    poll = CharacterPoll(
        poll_id="cp_orphan1",
        project_id="p1",
        week_label="W1",
        question="Q?",
        description="",
        candidates=_candidates(),
    )
    with patch.object(InteractRepository, "save_character_poll", side_effect=RuntimeError("db write failed")):
        with pytest.raises(RuntimeError, match="db write failed"):
            store.save_character_poll(poll)
    assert interact_index.get_poll_project("cp_orphan1", workspace=ws) is None
    with pytest.raises(ValueError, match="not registered"):
        store.record_vote(VoteRecord(
            vote_id="v2", user_id="u1", poll_type="character_poll",
            poll_id="cp_orphan1", candidate_id="c1",
        ))

    # A stale/orphan index entry must not allow ghost votes into platform.db.
    interact_index.register_choice("pc_phantom", "p1", workspace=ws)
    with pytest.raises(ValueError):
        store.record_vote(VoteRecord(
            vote_id="v3", user_id="u1", poll_type="plot_choice",
            poll_id="pc_phantom", option_id="opt_a",
        ))
    interact_index.register_poll("cp_phantom", "p1", workspace=ws)
    with pytest.raises(ValueError):
        store.record_vote(VoteRecord(
            vote_id="v4", user_id="u1", poll_type="character_poll",
            poll_id="cp_phantom", candidate_id="c1",
        ))
    assert store.list_votes("pc_phantom") == []
    assert store.list_votes("cp_phantom") == []


# ── S4-8 / S4-9 / S4-10 ──────────────────────────────────────────────────────


def test_interaction_delete_and_upsert_reject_empty_keys_and_match_exact_type(tmp_path):
    repo = UserRepository(tmp_path / "platform.db")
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
    assert not any(
        i.interaction_type == "plot_choice" and i.choice_id == "shared" for i in remaining
    )
    assert any(
        i.interaction_type == "character_vote" and i.poll_id == "shared" for i in remaining
    )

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


def test_single_db_interact_repository_initializes_platform_tables(tmp_path):
    repo = InteractRepository(tmp_path / "single.db")
    assert repo.list_plot_votes("pc_1") == []
    assert repo.list_character_votes("cp_1") == []
    assert repo.get_plot_vote("u1", "pc_1") is None
    assert repo.get_character_vote("u1", "cp_1") is None


def test_db_writes_normalize_naive_datetimes_to_utc(tmp_path):
    project = tmp_path / "p1"
    _write_manifest(project, "p1")
    platform_db = tmp_path / "platform.db"
    repo = InteractRepository(project / "novel.db", platform_db)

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

    conn = sqlite3.connect(str(project / "novel.db"))
    try:
        row = conn.execute(
            "SELECT created_at, deadline FROM plot_choices WHERE choice_id='pc_naive_write'"
        ).fetchone()
        poll_row = conn.execute(
            "SELECT created_at, closed_at FROM character_polls WHERE poll_id='cp_naive_write'"
        ).fetchone()
    finally:
        conn.close()
    assert row[0] == "2026-01-02T03:04:05+00:00"
    assert row[1] == "2026-01-03T04:05:06+00:00"
    assert poll_row[0] == "2026-01-04T05:06:07+00:00"
    assert poll_row[1] == "2026-01-05T06:07:08+00:00"

    user_repo = UserRepository(platform_db)
    user_repo.save_user(User(user_id="u1", joined_at=datetime(2026, 1, 1, 0, 0)))
    user_repo.save_progress(ReadingProgress(
        user_id="u1", project_id="p1", current_chapter_seq=1,
        last_read_at=datetime(2026, 1, 2, 0, 0),
    ))
    user_repo.add_interaction(UserInteraction(
        user_id="u1", interaction_type="plot_choice", project_id="p1",
        choice_id="pc1", created_at=datetime(2026, 1, 3, 0, 0),
    ))
    conn = sqlite3.connect(str(platform_db))
    try:
        user_created = conn.execute("SELECT created_at FROM users WHERE user_id='u1'").fetchone()[0]
        last_read = conn.execute(
            "SELECT last_read_at FROM reading_progress WHERE user_id='u1'"
        ).fetchone()[0]
        interaction_created = conn.execute(
            "SELECT created_at FROM user_interactions WHERE user_id='u1'"
        ).fetchone()[0]
    finally:
        conn.close()
    assert user_created == "2026-01-01T00:00:00+00:00"
    assert last_read == "2026-01-02T00:00:00+00:00"
    assert interaction_created == "2026-01-03T00:00:00+00:00"
    assert user_repo.get_user("u1").joined_at.tzinfo is not None
    assert user_repo.get_progress("u1", "p1").last_read_at.tzinfo is not None


def test_mixed_naive_aware_resolved_choices_and_polls_api_200(tmp_path):
    ws = tmp_path / "workspace"
    ws.mkdir()
    project = ws / "n1"
    _write_manifest(project, "n1")
    repo = InteractRepository(project / "novel.db", ws / "platform.db")

    c1 = PlotChoice(
        choice_id="pc_old",
        project_id="n1",
        chapter_seq=1,
        chapter_title="Ch 1",
        question="Q1?",
        description="",
        deadline=datetime(2026, 1, 2, tzinfo=timezone.utc),
        options=_options(),
        status="resolved",
        winner_option_id="opt_a",
        created_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
    )
    c2 = PlotChoice(
        choice_id="pc_new",
        project_id="n1",
        chapter_seq=2,
        chapter_title="Ch 2",
        question="Q2?",
        description="",
        deadline=datetime(2026, 1, 3, tzinfo=timezone.utc),
        options=_options(),
        status="resolved",
        winner_option_id="opt_b",
        created_at=datetime(2026, 1, 2, tzinfo=timezone.utc),
    )
    repo.save_plot_choice(c1)
    repo.save_plot_choice(c2)
    p1 = CharacterPoll(
        poll_id="cp_old",
        project_id="n1",
        week_label="W1",
        question="Q1?",
        description="",
        candidates=_candidates(),
        status="closed",
        created_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        closed_at=datetime(2026, 1, 2, tzinfo=timezone.utc),
    )
    p2 = CharacterPoll(
        poll_id="cp_new",
        project_id="n1",
        week_label="W2",
        question="Q2?",
        description="",
        candidates=_candidates(),
        status="closed",
        created_at=datetime(2026, 1, 2, tzinfo=timezone.utc),
        closed_at=datetime(2026, 1, 3, tzinfo=timezone.utc),
    )
    repo.save_character_poll(p1)
    repo.save_character_poll(p2)

    # Simulate legacy rows written before UTC normalization.
    conn = sqlite3.connect(str(project / "novel.db"))
    try:
        conn.execute(
            "UPDATE plot_choices SET created_at=?, deadline=? WHERE choice_id='pc_old'",
            ("2026-01-01 00:00:00", "2026-01-02 00:00:00"),
        )
        conn.execute(
            "UPDATE character_polls SET created_at=?, closed_at=? WHERE poll_id='cp_old'",
            ("2026-01-01 00:00:00", "2026-01-02 00:00:00"),
        )
        conn.commit()
    finally:
        conn.close()

    fetched = repo.get_plot_choice("pc_old")
    assert fetched is not None
    assert fetched.created_at.tzinfo is not None
    assert fetched.deadline.tzinfo is not None

    client = TestClient(app, raise_server_exceptions=False)
    resp = client.get("/api/novels/n1/choices/resolved")
    assert resp.status_code == 200, resp.text
    body = resp.json()["data"]
    assert body["choice_id"] == "pc_new"

    polls_resp = client.get("/api/novels/n1/polls/recent")
    assert polls_resp.status_code == 200, polls_resp.text


# ── Stage 2 chapters.py suffix/seq cleanup ──────────────────────────────────


def test_chapters_api_ignores_non_md_and_non_positive_files(tmp_path):
    ws = tmp_path / "workspace"
    ws.mkdir()
    project = ws / "n1"
    _write_manifest(project, "n1", current_chapter=2)
    chapters = project / "chapters"
    chapters.mkdir()
    (chapters / "CH_000.md").write_text("---\ntitle: zero\n---\nZero", encoding="utf-8")
    (chapters / "CH_001.txt").write_text("---\ntitle: txt\n---\nPlain", encoding="utf-8")
    (chapters / "CH_001.md").write_text("---\ntitle: one\n---\nBody one", encoding="utf-8")
    (chapters / "CH_002.md").write_text("---\ntitle: two\n---\nBody two", encoding="utf-8")
    (chapters / "CH_003.md").write_text("---\ntitle: three\n---\nBody three", encoding="utf-8")

    client = TestClient(app)
    resp = client.get("/api/novels/n1/chapters")
    assert resp.status_code == 200
    ids = [c["chapter_id"] for c in resp.json()["data"]["chapters"]]
    assert ids == ["CH_001", "CH_002"]

    one = client.get("/api/novels/n1/chapters/1")
    assert one.status_code == 200
    assert one.json()["data"]["body"].strip() == "Body one"
