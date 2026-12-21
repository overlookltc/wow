"""Regression tests for handoff task package C (PG scheduler config, read-only CLI, exits, naive deadline)."""
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import pytest

from ai_novel.cli import main
from ai_novel.interact.models import PlotOption
from ai_novel.interact.service import InteractService
from ai_novel.orchestrator.scheduler import TimeSlottedScheduler
from ai_novel.orchestrator.scheduler_config import SchedulerConfig
from tests._pg_helpers import create_project, register_pg_users


def test_scheduler_config_load_does_not_write_by_default(pg_pool):
    cfg = SchedulerConfig.load()
    assert cfg.timezone == "America/Los_Angeles"
    with pg_pool.connection() as conn:
        count = conn.execute("SELECT COUNT(*) AS n FROM scheduler_config").fetchone()["n"]
    assert count == 0

    SchedulerConfig.load(create_if_missing=True)
    with pg_pool.connection() as conn:
        count = conn.execute("SELECT COUNT(*) AS n FROM scheduler_config").fetchone()["n"]
    assert count == 1


def test_status_does_not_write_scheduler_config(pg_pool, capsys):
    create_project("init_proj", status="init", title="待确认小说", genre="奇幻")
    with patch("sys.argv", ["ai-novel", "status"]):
        main()
    out = capsys.readouterr().out
    assert "待确认" in out
    with pg_pool.connection() as conn:
        assert conn.execute("SELECT COUNT(*) AS n FROM scheduler_config").fetchone()["n"] == 0


def test_status_table_shows_project_title(pg_pool):
    create_project("init_proj", status="init", title="待确认小说", genre="奇幻")
    table = TimeSlottedScheduler().get_status_table()
    assert "待确认小说" in table


def test_run_cycle_persists_scheduler_config_for_mutating_command(pg_pool):
    sched = TimeSlottedScheduler()
    with pg_pool.connection() as conn:
        assert conn.execute("SELECT COUNT(*) AS n FROM scheduler_config").fetchone()["n"] == 0
    sched.run_cycle(None)
    with pg_pool.connection() as conn:
        assert conn.execute("SELECT COUNT(*) AS n FROM scheduler_config").fetchone()["n"] == 1


def test_delete_missing_project_exits_nonzero(pg_pool):
    with patch("sys.argv", ["ai-novel", "delete", "ghost", "--force"]):
        with pytest.raises(SystemExit) as exited:
            main()
    assert exited.value.code == 1


def test_continue_missing_project_exits_nonzero(pg_pool):
    with patch("sys.argv", ["ai-novel", "continue", "ghost"]):
        with pytest.raises(SystemExit) as exited:
            main()
    assert exited.value.code == 1


def _service_and_choice():
    create_project("p1")
    register_pg_users("u1")
    svc = InteractService()
    choice = svc.create_plot_choice("p1", 1, "C1", "Q?", "", [
        PlotOption(option_id="a", label="A", title="A", description="", hint=""),
        PlotOption(option_id="b", label="B", title="B", description="", hint=""),
    ])
    return svc, choice


def test_naive_deadline_vote_does_not_raise_type_error(pg_pool):
    svc, choice = _service_and_choice()
    # Force a naive deadline (as if loaded from legacy data).
    choice.deadline = datetime.now(timezone.utc).replace(tzinfo=None) + timedelta(hours=1)
    svc.store.save_plot_choice(choice)

    result = svc.vote_plot_choice("u1", choice.choice_id, "a")
    assert result.total_votes == 1

    expired = svc.create_plot_choice("p1", 1, "C2", "Q?", "", choice.options, deadline=(
        datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(hours=1)
    ))
    with pytest.raises(ValueError, match="closed"):
        svc.vote_plot_choice("u1", expired.choice_id, "a")


def test_invalid_or_missing_choice_id_raises_not_found(pg_pool):
    svc, _choice = _service_and_choice()
    with pytest.raises(ValueError, match="not found"):
        svc.vote_plot_choice("u1", "pc_missing", "a")
    with pytest.raises(ValueError, match="not found"):
        svc.vote_plot_choice("u1", "../escape", "a")
    with pytest.raises(ValueError, match="not found"):
        svc.close_plot_choice("pc_missing")
