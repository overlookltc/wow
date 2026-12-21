"""Stage P2-1 behavioral tests against real PostgreSQL."""
from __future__ import annotations

from datetime import datetime, timezone

import psycopg
import pytest
from psycopg.types.json import Jsonb

from ai_novel.db.project_repo import ProjectRepository
from ai_novel.db.user_repo import UserRepository
from ai_novel.models import ProjectManifest
from ai_novel.orchestrator.scheduler_config import (
    DEFAULT_CONFIG,
    DEFAULT_TIMEZONE,
    SchedulerConfig,
)
from ai_novel.user.models import (
    Feedback,
    PushSubscription,
    ReadingProgress,
    User,
    UserInteraction,
)


def _make_manifest(project_id: str = "novel_alpha", **overrides) -> ProjectManifest:
    data = {
        "project_id": project_id,
        "status": "init",
        "title": "星海纪元",
        "genre": "科幻",
        "synopsis": "一段关于星舰与记忆的旅程",
        "tags": ["科幻", "群像"],
        "season": "第一季",
        "update_schedule": "每日一更",
        "created_at": datetime(2026, 12, 1, 8, 30, tzinfo=timezone.utc),
        "schedule": {
            "frequency_hours": 24,
            "preferred_time_window": "09:00-12:00",
            "max_chapters_per_day": 1,
        },
        "progress": {"current_chapter": 0, "total_published_words": 0},
        "quality_gate": {"min_score": 7.0},
    }
    data.update(overrides)
    return ProjectManifest(**data)


# ── ProjectRepository ──────────────────────────────────────────────────────


def test_project_repository_crud_and_partial_updates(pg_pool):
    repo = ProjectRepository()
    assert repo.list_all() == []
    assert repo.get("novel_alpha") is None

    created = repo.create(_make_manifest("novel_alpha"))
    assert created.project_id == "novel_alpha"
    assert created.status == "init"
    assert created.created_at.tzinfo is not None
    assert created.tags == ["科幻", "群像"]

    with pytest.raises(psycopg.errors.UniqueViolation):
        repo.create(_make_manifest("novel_alpha"))

    fetched = repo.get("novel_alpha")
    assert fetched is not None
    assert fetched.title == "星海纪元"
    assert fetched.confirmed_at is None

    confirmed = datetime(2026, 12, 2, 10, 0, tzinfo=timezone.utc)
    updated_status = repo.update_status("novel_alpha", "serializing", confirmed_at=confirmed)
    assert updated_status is not None
    assert updated_status.status == "serializing"
    assert updated_status.confirmed_at == confirmed

    # Merge progress preserves existing keys; replace overwrites.
    merged = repo.update_progress("novel_alpha", {"current_chapter": 3}, merge=True)
    assert merged is not None
    assert merged.progress == {"current_chapter": 3, "total_published_words": 0}

    replaced = repo.update_progress(
        "novel_alpha", {"current_chapter": 4, "total_published_words": 9500}
    )
    assert replaced is not None
    assert replaced.progress == {"current_chapter": 4, "total_published_words": 9500}

    sched = repo.update_schedule(
        "novel_alpha",
        {"max_chapters_per_day": 2},
        update_schedule="每日两更",
        merge=True,
    )
    assert sched is not None
    assert sched.update_schedule == "每日两更"
    assert sched.schedule["frequency_hours"] == 24
    assert sched.schedule["max_chapters_per_day"] == 2

    upserted = repo.upsert(_make_manifest("novel_alpha", title="星海纪元·修订版", status="suspended"))
    assert upserted.title == "星海纪元·修订版"
    assert upserted.status == "suspended"

    repo.create(_make_manifest("novel_beta", status="completed"))
    assert [p.project_id for p in repo.list_all()] == ["novel_alpha", "novel_beta"]
    assert [p.project_id for p in repo.list_all(status="suspended")] == ["novel_alpha"]
    assert [p.project_id for p in repo.list_all(statuses=["completed"])] == ["novel_beta"]
    assert repo.list_all(statuses=[]) == []

    assert repo.delete("novel_alpha") is True
    assert repo.delete("novel_alpha") is False
    assert repo.get("novel_alpha") is None


def test_project_repository_validates_boundaries_and_conn_rollback(pg_pool):
    repo = ProjectRepository()
    for bad_id in ["", ".", "..", "a/b", "a\\b", "x\x00y"]:
        with pytest.raises(ValueError):
            repo.get(bad_id)

    with pytest.raises(ValueError):
        repo.create(_make_manifest("bad_nan", quality_gate={"score": float("nan")}))

    with pytest.raises(ValueError):
        repo.update_status("novel_alpha", "nonexistent")

    with pytest.raises(RuntimeError, match="rollback"):
        with pg_pool.transaction() as conn:
            repo.create(_make_manifest("tx_proj"), conn=conn)
            raise RuntimeError("rollback")

    assert repo.get("tx_proj") is None


# ── SchedulerConfig ────────────────────────────────────────────────────────


def test_scheduler_config_defaults_persistence_and_extra(pg_pool):
    # No row in DB returns defaults without creating a row.
    cfg = SchedulerConfig.load()
    assert cfg.timezone == DEFAULT_TIMEZONE == "America/Los_Angeles"
    assert cfg.cooldown_minutes == DEFAULT_CONFIG["cooldown_minutes"]
    assert cfg.lock_timeout_seconds == DEFAULT_CONFIG["lock_timeout_minutes"] * 60.0
    assert cfg.default_window_hours == DEFAULT_CONFIG["default_window_hours"]
    assert cfg.extra == {}

    with pg_pool.connection() as conn:
        assert conn.execute("SELECT COUNT(*) AS c FROM scheduler_config").fetchone()["c"] == 0

    # create_if_missing persists the default singleton row id=1.
    SchedulerConfig.load(create_if_missing=True)
    with pg_pool.connection() as conn:
        row = conn.execute("SELECT id, timezone FROM scheduler_config").fetchone()
    assert row == {"id": 1, "timezone": "America/Los_Angeles"}

    # Save valid boundary values and extra JSONB fields.
    cfg.save(
        {
            "cooldown_minutes": 0,
            "lock_timeout_minutes": 1.5,
            "default_window_hours": 2,
            "timezone": "UTC",
            "extra": {"feature_flag": True},
            "owner": "worker-1",
        }
    )
    reloaded = SchedulerConfig.load()
    assert reloaded.cooldown_minutes == 0.0
    assert reloaded.lock_timeout_seconds == 90.0
    assert reloaded.default_window_hours == 2.0
    assert reloaded.timezone == "UTC"
    assert reloaded.extra == {"feature_flag": True, "owner": "worker-1"}

    # Transaction conn rollback support.
    with pytest.raises(RuntimeError, match="abort"):
        with pg_pool.transaction() as conn:
            cfg.save({"timezone": "Europe/London"}, conn=conn)
            raise RuntimeError("abort")
    assert SchedulerConfig.load().timezone == "UTC"


@pytest.mark.parametrize(
    "field,bad_value",
    [
        ("cooldown_minutes", -1),
        ("cooldown_minutes", float("nan")),
        ("cooldown_minutes", float("inf")),
        ("cooldown_minutes", True),
        ("lock_timeout_minutes", 0),
        ("lock_timeout_minutes", -5),
        ("lock_timeout_minutes", float("nan")),
        ("lock_timeout_minutes", float("-inf")),
        ("lock_timeout_minutes", False),
        ("default_window_hours", 0),
        ("default_window_hours", -2),
        ("default_window_hours", float("inf")),
        ("default_window_hours", True),
        ("timezone", ""),
        ("timezone", "   "),
        ("timezone", 123),
    ],
)
def test_scheduler_config_save_rejects_invalid_values(pg_pool, field, bad_value):
    cfg = SchedulerConfig()
    with pytest.raises(ValueError):
        cfg.save({field: bad_value})


def test_scheduler_config_rejects_nan_in_extra_and_sanitizes_corrupt_row(pg_pool):
    cfg = SchedulerConfig()
    with pytest.raises(ValueError):
        cfg.save({"extra": {"bad": float("nan")}})

    with pg_pool.transaction() as conn:
        conn.execute(
            """
            INSERT INTO scheduler_config (
                id, timezone, cooldown_minutes, lock_timeout_minutes, default_window_hours, extra
            ) VALUES (1, '   ', 'NaN'::double precision, 'Infinity'::double precision, 'NaN'::double precision, %s)
            """,
            (Jsonb({"ok": 1}),),
        )
    loaded = SchedulerConfig.load()
    assert loaded.timezone == DEFAULT_TIMEZONE
    assert loaded.cooldown_minutes == DEFAULT_CONFIG["cooldown_minutes"]
    assert loaded.lock_timeout_seconds == DEFAULT_CONFIG["lock_timeout_minutes"] * 60.0
    assert loaded.default_window_hours == DEFAULT_CONFIG["default_window_hours"]
    assert loaded.extra == {"ok": 1}


# ── UserRepository ─────────────────────────────────────────────────────────


def test_user_repository_full_lifecycle_and_fk_constraints(pg_pool):
    projects = ProjectRepository()
    projects.create(_make_manifest("p1"))
    projects.create(_make_manifest("p2"))

    repo = UserRepository()

    # Save user generates api_token when empty and preserves it on subsequent save without token.
    u1 = User(user_id="u1", nickname="林风", settings={"theme": "dark"})
    repo.save_user(u1)
    assert len(u1.api_token) == 32

    original_token = u1.api_token
    repo.save_user(User(user_id="u1", nickname="林风改", settings={"theme": "light"}))
    got = repo.get_user("u1")
    assert got is not None
    assert got.nickname == "林风改"
    assert got.settings == {"theme": "light"}
    assert got.api_token == original_token
    assert got.joined_at.tzinfo is not None

    assert repo.get_user("missing") is None

    # NaN in user settings rejected.
    with pytest.raises(ValueError):
        repo.save_user(User(user_id="u_bad", settings={"ratio": float("nan")}))

    # Reading progress requires existing user & project FK and respects 0..100 CHECK.
    with pytest.raises(ValueError, match="User not found"):
        repo.save_progress(
            ReadingProgress(user_id="ghost", project_id="p1", current_chapter_seq=1, percent=10)
        )

    with pytest.raises(psycopg.errors.ForeignKeyViolation):
        repo.save_progress(
            ReadingProgress(user_id="u1", project_id="no_such_proj", current_chapter_seq=1, percent=10)
        )

    with pytest.raises(psycopg.errors.CheckViolation):
        repo.save_progress(
            ReadingProgress(user_id="u1", project_id="p1", current_chapter_seq=1, percent=101)
        )

    repo.save_progress(
        ReadingProgress(
            user_id="u1",
            project_id="p1",
            current_chapter_seq=2,
            current_chapter_title="第二章",
            percent=45,
        )
    )
    repo.save_user(User(user_id="u2"))
    repo.save_progress(
        ReadingProgress(user_id="u2", project_id="p1", current_chapter_seq=1, percent=10)
    )
    repo.save_progress(
        ReadingProgress(user_id="u1", project_id="p2", current_chapter_seq=5, percent=100)
    )
    prog = repo.get_progress("u1", "p1")
    assert prog is not None
    assert prog.current_chapter_seq == 2
    assert prog.current_chapter_title == "第二章"
    assert prog.percent == 45
    assert repo.get_progress("u1", "missing") is None
    assert repo.count_project_readers("p1") == 2
    assert repo.count_project_readers("p2") == 1
    assert repo.count_project_readers("empty") == 0

    # Interactions upsert / delete using JSONB ->> exact key matching.
    repo.upsert_interaction(
        UserInteraction(
            user_id="u1",
            interaction_type="plot_choice",
            project_id="p1",
            chapter_seq=2,
            choice_id="ch_2",
            candidate_id="opt_a",
            status="ongoing",
        )
    )
    repo.upsert_interaction(
        UserInteraction(
            user_id="u1",
            interaction_type="plot_choice",
            project_id="p1",
            chapter_seq=2,
            choice_id="ch_2",
            candidate_id="opt_b",
            status="ongoing",
        )
    )
    repo.upsert_interaction(
        UserInteraction(
            user_id="u1",
            interaction_type="plot_choice",
            project_id="p1",
            chapter_seq=3,
            choice_id="ch_20",
            candidate_id="opt_x",
            status="ongoing",
        )
    )
    repo.upsert_interaction(
        UserInteraction(
            user_id="u1",
            interaction_type="character_vote",
            project_id="p1",
            poll_id="poll_1",
            candidate_id="c1",
            status="ongoing",
        )
    )
    interactions = repo.list_interactions("u1")
    assert len(interactions) == 3
    ch2 = [i for i in interactions if i.choice_id == "ch_2"]
    assert len(ch2) == 1 and ch2[0].candidate_id == "opt_b"

    repo.delete_interaction_by_key("u1", "plot_choice", "ch_2")
    remaining = repo.list_interactions("u1")
    assert {i.choice_id or i.poll_id for i in remaining} == {"ch_20", "poll_1"}

    # Feedback & subscriptions.
    repo.save_feedback(Feedback(user_id="u1", content="节奏很棒"))
    repo.save_subscription(PushSubscription(user_id="u1", project_id="p1", enabled=True))
    sub = repo.get_subscription("u1", "p1")
    assert sub is not None and sub.enabled is True
    repo.save_subscription(PushSubscription(user_id="u1", project_id="p1", enabled=False))
    sub2 = repo.get_subscription("u1", "p1")
    assert sub2 is not None and sub2.enabled is False
    assert repo.get_subscription("u1", "p2") is None


def test_user_repository_read_methods_use_readonly_queries(pg_pool):
    repo = UserRepository()
    projects = ProjectRepository()
    projects.create(_make_manifest("ro_p"))
    repo.save_user(User(user_id="ro_u"))
    repo.save_progress(
        ReadingProgress(user_id="ro_u", project_id="ro_p", current_chapter_seq=1, percent=20)
    )
    repo.save_subscription(PushSubscription(user_id="ro_u", project_id="ro_p", enabled=True))

    with pg_pool.connection() as conn:
        conn.execute("SET TRANSACTION READ ONLY")
        try:
            assert repo.get_user("ro_u", conn=conn) is not None
            assert repo.get_progress("ro_u", "ro_p", conn=conn) is not None
            assert repo.list_interactions("ro_u", conn=conn) == []
            assert repo.get_subscription("ro_u", "ro_p", conn=conn) is not None
            assert repo.count_project_readers("ro_p", conn=conn) == 1
        finally:
            conn.rollback()
