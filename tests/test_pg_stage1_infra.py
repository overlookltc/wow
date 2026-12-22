"""Stage P1 behavioral tests against real PostgreSQL 16 + pgvector."""
from __future__ import annotations

import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import psycopg
import pytest
from alembic import command as alembic_command
from alembic.config import Config as AlembicConfig
from psycopg.types.json import Jsonb

from ai_novel.db.pg_pool import (
    PGPool,
    normalize_pg_url,
    parse_database_name,
    parse_pool_size,
    validate_pool_bounds,
)
from tests.conftest import assert_safe_test_database_url

REPO_ROOT = Path(__file__).resolve().parents[1]
ALEMBIC_INI = REPO_ROOT / "alembic.ini"

_EXPECTED_TABLES = {
    "scheduler_config",
    "projects",
    "chapters",
    "l2_documents",
    "l2_archives",
    "l1_buffers",
    "chapter_summaries",
    "l3_chunks",
    "publishing_queue",
    "checkpoints",
    "users",
    "reading_progress",
    "plot_choices",
    "plot_votes",
    "character_polls",
    "character_votes",
    "subscriptions",
    "feedbacks",
    "user_interactions",
}


def _alembic_config(pg_url: str) -> AlembicConfig:
    cfg = AlembicConfig(str(ALEMBIC_INI))
    cfg.attributes["database_url"] = normalize_pg_url(pg_url, for_sqlalchemy=True)
    cfg.attributes["configure_logger"] = False
    return cfg


def _unit_vec(index: int, dim: int = 384) -> np.ndarray:
    vec = np.zeros(dim, dtype=np.float32)
    vec[index] = 1.0
    return vec


def test_url_and_pool_boundary_validation():
    assert normalize_pg_url("postgres://u:p@localhost:5432/db") == "postgresql://u:p@localhost:5432/db"
    assert normalize_pg_url("postgresql://u:p@localhost/db") == "postgresql://u:p@localhost/db"
    assert normalize_pg_url("postgresql+psycopg://u:p@localhost/db") == "postgresql://u:p@localhost/db"
    assert (
        normalize_pg_url("postgresql://u:p@localhost/db", for_sqlalchemy=True)
        == "postgresql+psycopg://u:p@localhost/db"
    )
    assert parse_database_name("postgres://u:p@localhost:5432/ai_novel_test?sslmode=disable") == "ai_novel_test"

    for bad_url in [
        "",
        "   ",
        "sqlite:///tmp/test.db",
        "http://localhost:5432/db",
        "postgresql+psycopg2://u:p@localhost/db",
        "postgresql:///only_path",
    ]:
        with pytest.raises(ValueError):
            normalize_pg_url(bad_url)

    assert validate_pool_bounds("2", 10) == (2, 10)
    assert validate_pool_bounds(4, 4) == (4, 4)

    for bad_size in [0, -1, True, False, 1.5, float("nan"), float("inf"), "abc", "2.0", ""]:
        with pytest.raises(ValueError):
            parse_pool_size(bad_size, name="DB_POOL_MIN_SIZE")

    with pytest.raises(ValueError):
        validate_pool_bounds(5, 2)


def test_test_database_url_safety_guard():
    assert assert_safe_test_database_url("postgresql://u:p@127.0.0.1:5432/ai_novel_test").endswith("/ai_novel_test")
    assert assert_safe_test_database_url("postgres://u:p@127.0.0.1:5432/my_TEST_db").endswith("/my_TEST_db")

    for unsafe in [
        "postgresql://u:p@127.0.0.1:5432/ai_novel",
        "postgresql://u:p@127.0.0.1:5432/prod",
        "postgresql://u:p@127.0.0.1:5432/postgres",
        "postgresql://u:p@127.0.0.1:5432/",
    ]:
        with pytest.raises(RuntimeError, match="non-test database"):
            assert_safe_test_database_url(unsafe)


def test_alembic_roundtrip_and_empty_db_pool_safety(pg_pool):
    pg_url = pg_pool._dsn
    assert pg_url is not None
    cfg = _alembic_config(pg_url)

    try:
        PGPool.close()
        alembic_command.downgrade(cfg, "base")

        # Pool must open and run ordinary queries before vector extension exists.
        PGPool.configure(pg_url, min_size=1, max_size=2)
        with PGPool.connection() as conn:
            assert conn.execute("SELECT 1 AS ok").fetchone() == {"ok": 1}
            tables = {
                row["table_name"]
                for row in conn.execute(
                    "SELECT table_name FROM information_schema.tables "
                    "WHERE table_schema = current_schema()"
                ).fetchall()
            }
            assert not (_EXPECTED_TABLES & tables)
            fn = conn.execute(
                "SELECT 1 FROM pg_proc WHERE proname = 'set_updated_at'"
            ).fetchone()
            assert fn is None
            ext = conn.execute(
                "SELECT 1 FROM pg_extension WHERE extname = 'vector'"
            ).fetchone()
            assert ext is None

        # ensure_schema runs upgrade head and recycles the active pool for vector registration.
        PGPool.ensure_schema(pg_url)
        with PGPool.connection() as conn:
            tables = {
                row["table_name"]
                for row in conn.execute(
                    "SELECT table_name FROM information_schema.tables "
                    "WHERE table_schema = current_schema()"
                ).fetchall()
            }
            assert _EXPECTED_TABLES.issubset(tables)
        assert PGPool.verify_vector_dimension(384) == 384
    finally:
        PGPool.ensure_schema(pg_url)


def test_connection_read_write_and_transaction_commit_rollback(pg_pool):
    with pg_pool.connection() as conn:
        conn.execute(
            "INSERT INTO projects (project_id, status, title, genre) "
            "VALUES (%s, %s, %s, %s)",
            ("p_conn", "init", "Conn Test", "fantasy"),
        )
        conn.commit()

    with pg_pool.connection() as conn:
        row = conn.execute(
            "SELECT project_id, status, title FROM projects WHERE project_id = %s",
            ("p_conn",),
        ).fetchone()
    assert row == {"project_id": "p_conn", "status": "init", "title": "Conn Test"}

    # Successful transaction commits.
    with pg_pool.transaction() as conn:
        conn.execute(
            "INSERT INTO projects (project_id, status, title, genre) "
            "VALUES (%s, %s, %s, %s)",
            ("p_tx_ok", "serializing", "TX OK", "scifi"),
        )

    # Exception inside transaction rolls back all writes.
    with pytest.raises(RuntimeError, match="boom"):
        with pg_pool.transaction() as conn:
            conn.execute(
                "INSERT INTO projects (project_id, status, title, genre) "
                "VALUES (%s, %s, %s, %s)",
                ("p_tx_fail", "init", "TX Fail", "scifi"),
            )
            raise RuntimeError("boom")

    with pg_pool.connection() as conn:
        ids = {
            row["project_id"]
            for row in conn.execute("SELECT project_id FROM projects").fetchall()
        }
    assert ids == {"p_conn", "p_tx_ok"}


def test_core_constraints_defaults_triggers_and_cascades(pg_pool):
    # scheduler_config defaults (America/Los_Angeles) and single-row id=1 check.
    with pg_pool.transaction() as conn:
        conn.execute("INSERT INTO scheduler_config DEFAULT VALUES")
        row = conn.execute(
            "SELECT id, timezone, cooldown_minutes, lock_timeout_minutes, "
            "default_window_hours, updated_at FROM scheduler_config WHERE id = 1"
        ).fetchone()
    assert row["id"] == 1
    assert row["timezone"] == "America/Los_Angeles"
    assert row["updated_at"].tzinfo is not None

    with pytest.raises(psycopg.errors.CheckViolation):
        with pg_pool.transaction() as conn:
            conn.execute("INSERT INTO scheduler_config (id) VALUES (2)")

    with pytest.raises(psycopg.errors.CheckViolation):
        with pg_pool.transaction() as conn:
            conn.execute("UPDATE scheduler_config SET cooldown_minutes = -0.1 WHERE id = 1")

    # updated_at trigger advances on UPDATE (backdate first so test needs no sleep).
    past = datetime.now(timezone.utc) - timedelta(hours=1)
    with pg_pool.transaction() as conn:
        conn.execute(
            "UPDATE scheduler_config SET updated_at = %s WHERE id = 1",
            (past,),
        )
        conn.execute(
            "UPDATE scheduler_config SET cooldown_minutes = 7.5 WHERE id = 1"
        )
        after = conn.execute(
            "SELECT updated_at FROM scheduler_config WHERE id = 1"
        ).fetchone()["updated_at"]
    assert after > past

    # Project & child CHECK constraints + trigger + CASCADE / SET NULL.
    with pg_pool.transaction() as conn:
        conn.execute(
            "INSERT INTO projects (project_id, status, title, genre, updated_at) "
            "VALUES (%s, %s, %s, %s, %s)",
            ("p1", "serializing", "Test Novel", "xianxia", past),
        )
        conn.execute(
            "UPDATE projects SET title = %s WHERE project_id = %s",
            ("Updated Novel", "p1"),
        )
        proj_updated = conn.execute(
            "SELECT updated_at FROM projects WHERE project_id = 'p1'"
        ).fetchone()["updated_at"]
        assert proj_updated > past

        conn.execute(
            "INSERT INTO chapters (project_id, seq, chapter_id, title, content, word_count) "
            "VALUES ('p1', 1, 'CH_001', 'First', 'Hello world', 100)"
        )
        conn.execute("INSERT INTO l1_buffers (project_id) VALUES ('p1')")
        conn.execute(
            "INSERT INTO l2_documents (project_id, module_name, agent_id, updated_by) "
            "VALUES ('p1', 'Psycho_Matrix', 'agent_a', 'agent_a')"
        )
        conn.execute(
            "INSERT INTO users (user_id, api_token) VALUES ('u1', 'tok_1')"
        )
        conn.execute(
            "INSERT INTO reading_progress (user_id, project_id, chapter_seq, percent) "
            "VALUES ('u1', 'p1', 1, 50)"
        )
        conn.execute(
            "INSERT INTO feedbacks (user_id, project_id, content) "
            "VALUES ('u1', 'p1', 'Nice!')"
        )

    with pytest.raises(psycopg.errors.CheckViolation):
        with pg_pool.transaction() as conn:
            conn.execute(
                "INSERT INTO projects (project_id, status, title, genre) "
                "VALUES ('bad_status', 'unknown', 'Bad', 'g')"
            )

    with pytest.raises(psycopg.errors.CheckViolation):
        with pg_pool.transaction() as conn:
            conn.execute(
                "INSERT INTO chapters (project_id, seq, chapter_id, title, content, word_count) "
                "VALUES ('p1', 0, 'CH_000', 'Zero', '', 0)"
            )

    with pytest.raises(psycopg.errors.CheckViolation):
        with pg_pool.transaction() as conn:
            conn.execute(
                "UPDATE reading_progress SET percent = 101 "
                "WHERE user_id = 'u1' AND project_id = 'p1'"
            )

    # Deleting project cascades to chapters/l1/l2/reading_progress and SET NULL on feedbacks.
    with pg_pool.transaction() as conn:
        conn.execute("DELETE FROM projects WHERE project_id = 'p1'")
        assert conn.execute("SELECT count(*) AS c FROM chapters").fetchone()["c"] == 0
        assert conn.execute("SELECT count(*) AS c FROM l1_buffers").fetchone()["c"] == 0
        assert conn.execute("SELECT count(*) AS c FROM l2_documents").fetchone()["c"] == 0
        assert conn.execute("SELECT count(*) AS c FROM reading_progress").fetchone()["c"] == 0
        fb = conn.execute("SELECT project_id, content FROM feedbacks").fetchone()
        assert fb == {"project_id": None, "content": "Nice!"}


def test_l3_chunks_pgvector_inner_product_and_jsonb_filter(pg_pool):
    v0 = _unit_vec(0)
    v1 = _unit_vec(1)
    v_mix = (0.8 * v0 + 0.6 * v1).astype(np.float32)

    with pg_pool.transaction() as conn:
        conn.execute(
            "INSERT INTO projects (project_id, status, title, genre) "
            "VALUES ('p_vec', 'serializing', 'Vec Test', 'scifi')"
        )
        rows = [
            ("p_vec", "prose", "d1", 1, "Exact match", {"tag": "combat", "arc": 1}, v0),
            ("p_vec", "prose", "d2", 2, "Mixed match", {"tag": "combat", "arc": 2}, v_mix),
            ("p_vec", "prose", "d3", 3, "Orthogonal", {"tag": "combat", "arc": 1}, v1),
            ("p_vec", "prose", "d4", 4, "Filtered out", {"tag": "slice", "arc": 1}, v0),
            ("p_vec", "lore", "d5", 1, "Other partition", {"tag": "combat", "arc": 1}, v0),
        ]
        for project_id, partition, doc_id, seq, content, meta, emb in rows:
            conn.execute(
                "INSERT INTO l3_chunks (project_id, partition, doc_id, chapter_seq, content, metadata, embedding) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s)",
                (project_id, partition, doc_id, seq, content, Jsonb(meta), emb),
            )

    with pg_pool.connection() as conn:
        results = conn.execute(
            """
            SELECT doc_id, content, -(embedding <#> %s::vector) AS score
            FROM l3_chunks
            WHERE project_id = %s
              AND partition = %s
              AND metadata @> %s::jsonb
            ORDER BY embedding <#> %s::vector
            LIMIT 5
            """,
            (v0, "p_vec", "prose", json.dumps({"tag": "combat"}), v0),
        ).fetchall()

    assert [r["doc_id"] for r in results] == ["d1", "d2", "d3"]
    assert math.isclose(results[0]["score"], 1.0, abs_tol=1e-5)
    assert math.isclose(results[1]["score"], 0.8, abs_tol=1e-5)
    assert math.isclose(results[2]["score"], 0.0, abs_tol=1e-5)

    # Partial unique index prevents duplicate (project_id, partition, doc_id) when doc_id IS NOT NULL.
    with pytest.raises(psycopg.errors.UniqueViolation):
        with pg_pool.transaction() as conn:
            conn.execute(
                "INSERT INTO l3_chunks (project_id, partition, doc_id, content) "
                "VALUES ('p_vec', 'prose', 'd1', 'dup')"
            )


def test_verify_vector_dimension(pg_pool):
    assert PGPool.verify_vector_dimension(384) == 384

    with pg_pool.connection() as conn:
        assert PGPool.verify_vector_dimension(384, conn=conn) == 384

    with pytest.raises(ValueError, match="dimension mismatch.*vector\\(384\\).*vector\\(64\\).*alembic upgrade head"):
        PGPool.verify_vector_dimension(64)

    with pytest.raises(ValueError, match="expected_dim"):
        PGPool.verify_vector_dimension(True)

    with pytest.raises(ValueError, match="expected_dim"):
        PGPool.verify_vector_dimension(0)
