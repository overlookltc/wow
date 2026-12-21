"""A project whose generation keeps failing waits longer each time instead of blocking the rest."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
from alembic import command as alembic_command

from ai_novel import cli
from ai_novel.db.pg_pool import PGPool
from ai_novel.db.queue_repo import QueueRepository, failure_retry_at
from ai_novel.orchestrator.app import NovelOrchestrator
from tests._pg_helpers import create_project
from tests.test_pg_final_review_p2_fixes import _AgentLLM, _run_cli
from tests.test_pg_stage1_infra import _alembic_config
from tests.test_pg_stage5_orchestrator import _seed_serializing_project


@pytest.fixture
def generation(monkeypatch):
    """``broken`` projects raise during generation; ``attempts`` records every try."""
    control = SimpleNamespace(broken=set(), attempts=[])
    original = NovelOrchestrator.run_chapter_for_project

    def run(self, project_id, chapter_seq):
        control.attempts.append(project_id)
        if project_id in control.broken:
            raise RuntimeError("LLM quota\x00 exceeded")
        return original(self, project_id, chapter_seq)

    monkeypatch.setattr(NovelOrchestrator, "run_chapter_for_project", run)
    return control


def _cycle() -> dict:
    return NovelOrchestrator(_AgentLLM()).run_single_cycle()


def _age_failure(project_id: str, minutes: float) -> None:
    with PGPool.transaction() as conn:
        conn.execute(
            "UPDATE publishing_queue SET last_failed_at = %s WHERE project_id = %s",
            (datetime.now(timezone.utc) - timedelta(minutes=minutes), project_id),
        )


def _failure_state(project_id: str) -> tuple:
    row = QueueRepository().get(project_id)
    return row["status"], row["consecutive_failures"], row["last_error"]


def test_retry_delay_doubles_up_to_six_hours():
    failed_at = datetime(2026, 1, 1, tzinfo=timezone.utc)

    def delay(failures: int) -> timedelta:
        return failure_retry_at({"consecutive_failures": failures, "last_failed_at": failed_at}) - failed_at

    assert [delay(n) / timedelta(minutes=1) for n in (1, 2, 3, 4, 5, 6)] == [15, 30, 60, 120, 240, 360]
    assert delay(10_000) == timedelta(hours=6)
    assert failure_retry_at({"consecutive_failures": 0, "last_failed_at": None}) is None


def test_failing_project_lets_the_others_run(pg_pool, generation):
    bad = _seed_serializing_project(pg_pool, "a_bad")
    good = _seed_serializing_project(pg_pool, "b_good")
    generation.broken.add(bad)

    assert _cycle()["status"] == "error"
    assert _failure_state(bad) == ("pending", 1, "LLM quota exceeded")

    result = _cycle()
    assert (result["status"], result["project_id"]) == ("generated", good)
    assert generation.attempts == [bad, good]


def test_retries_wait_longer_and_success_clears_the_count(pg_pool, generation):
    pid = _seed_serializing_project(pg_pool)
    generation.broken.add(pid)
    assert _cycle()["status"] == "error"

    result = _cycle()
    assert result["status"] == "cooldown" and result["retry_wait"] is True

    _age_failure(pid, 16)
    assert _cycle()["status"] == "error"
    assert _failure_state(pid)[1] == 2
    _age_failure(pid, 16)  # the second wait is 30 minutes
    assert _cycle()["status"] == "cooldown"
    assert generation.attempts == [pid, pid]

    generation.broken.clear()
    _age_failure(pid, 31)
    assert _cycle()["status"] == "generated"
    row = QueueRepository().get(pid)
    assert (row["consecutive_failures"], row["last_failed_at"], row["last_error"]) == (0, None, None)


def test_manual_continue_ignores_the_wait_and_clears_it(pg_pool, pg_test_url, generation, monkeypatch, capsys):
    monkeypatch.setenv("DATABASE_URL", pg_test_url)
    pid = _seed_serializing_project(pg_pool)
    generation.broken.add(pid)
    assert _cycle()["status"] == "error"

    generation.broken.clear()
    monkeypatch.setattr(cli, "_build_llm", _AgentLLM)
    assert _run_cli(monkeypatch, "continue", pid) == 0
    assert "Chapter 1 generated and committed." in capsys.readouterr().out
    assert _failure_state(pid) == ("pending", 0, None)


def test_failure_after_another_worker_finished_the_run_is_not_counted(pg_pool):
    create_project("book")
    queue = QueueRepository()
    now = datetime.now(timezone.utc)
    queue.upsert("book", now)
    queue.set_running("book")
    queue.record_run("book", 1, now)  # another worker published and released the row

    queue.record_failure("book", "chapter_seq 1 is not the next chapter (2)")

    assert _failure_state("book") == ("pending", 0, None)


def test_long_and_empty_errors_are_stored_safely(pg_pool):
    create_project("book")
    queue = QueueRepository()
    queue.upsert("book", datetime.now(timezone.utc))
    for message, stored in (("x" * 5000, "x" * 500), ("", "unknown error")):
        queue.set_running("book")
        queue.record_failure("book", message)
        assert _failure_state("book")[2] == stored


def test_cli_explains_the_wait(pg_pool, pg_test_url, generation, monkeypatch, capsys):
    monkeypatch.setenv("DATABASE_URL", pg_test_url)
    pid = _seed_serializing_project(pg_pool)
    assert _run_cli(monkeypatch, "status") == 0
    assert "failed" not in capsys.readouterr().out

    generation.broken.add(pid)
    assert _cycle()["status"] == "error"
    retry_at = failure_retry_at(QueueRepository().get(pid)).strftime("%Y-%m-%d %H:%M")

    assert _run_cli(monkeypatch, "status") == 0
    assert f"failed 1x in a row, next try after {retry_at}: LLM quota exceeded" in capsys.readouterr().out
    assert _run_cli(monkeypatch, "run-cycle") == 0
    assert "waiting to retry after a failure" in capsys.readouterr().out


def test_migration_keeps_queue_rows_in_both_directions(pg_pool):
    create_project("book")
    QueueRepository().upsert("book", datetime.now(timezone.utc))
    config = _alembic_config(pg_pool._dsn)
    PGPool.close()
    try:
        alembic_command.downgrade(config, "0001_initial_schema")
        PGPool.configure(config.attributes["database_url"].replace("+psycopg", ""), min_size=1, max_size=4)
        with PGPool.connection() as conn:
            row = conn.execute("SELECT * FROM publishing_queue").fetchone()
        assert row["project_id"] == "book"
        assert not {"consecutive_failures", "last_failed_at", "last_error"} & set(row)
    finally:
        alembic_command.upgrade(config, "head")
    assert _failure_state("book") == ("pending", 0, None)
