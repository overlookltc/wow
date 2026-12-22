"""Migration 0003: English defaults for new projects, and only untouched old rows change."""
from __future__ import annotations

from datetime import datetime, timezone

from alembic import command as alembic_command

from ai_novel.db.pg_pool import PGPool
from ai_novel.models import ProjectManifest
from tests.test_pg_stage1_infra import _alembic_config

OLD = ("第一季", "每周一更")
NEW = ("Season 1", "New chapters weekly")


def _insert(pid: str, **columns: str) -> None:
    values = {"project_id": pid, "status": "init", "title": pid, "genre": "Mystery", **columns}
    names = ", ".join(values)
    with PGPool.transaction() as conn:
        conn.execute(f"INSERT INTO projects ({names}) VALUES ({', '.join(['%s'] * len(values))})", tuple(values.values()))


def _rows() -> dict[str, tuple[str, str]]:
    with PGPool.connection() as conn:
        rows = conn.execute("SELECT project_id, season, update_schedule FROM projects").fetchall()
    return {row["project_id"]: (row["season"], row["update_schedule"]) for row in rows}


def test_defaults_change_to_english_without_touching_entered_text(pg_pool):
    config = _alembic_config(pg_pool._dsn)
    PGPool.close()
    try:
        alembic_command.downgrade(config, "0002_queue_failure_backoff")
        PGPool.configure(config.attributes["database_url"], min_size=1, max_size=2)
        _insert("untouched")
        _insert("own_season", season="第二季")
        _insert("own_schedule", update_schedule="Every Friday")
        assert _rows() == {"untouched": OLD, "own_season": ("第二季", OLD[1]), "own_schedule": (OLD[0], "Every Friday")}

        alembic_command.upgrade(config, "head")
        _insert("created_later")
        upgraded = {
            "untouched": NEW, "own_season": ("第二季", NEW[1]), "own_schedule": (NEW[0], "Every Friday"), "created_later": NEW,
        }
        assert _rows() == upgraded

        # Going back restores the defaults for new rows only.
        alembic_command.downgrade(config, "0002_queue_failure_backoff")
        _insert("after_downgrade")
        assert _rows() == {**upgraded, "after_downgrade": OLD}
    finally:
        PGPool.close()
        PGPool.ensure_schema(config.attributes["database_url"])


def test_database_and_model_defaults_agree(pg_pool):
    _insert("one")
    manifest = ProjectManifest(project_id="x", status="init", title="X", genre="Mystery", created_at=datetime.now(timezone.utc))
    assert _rows()["one"] == (manifest.season, manifest.update_schedule) == NEW
