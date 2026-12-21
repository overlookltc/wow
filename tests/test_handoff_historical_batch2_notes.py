"""Follow-up regression tests for historical review batch 2 notes (PG-backed)."""
import sys

import pytest

import ai_novel.cli as cli
from ai_novel.db.project_repo import ProjectRepository
from ai_novel.orchestrator.app import NovelOrchestrator
from tests._pg_helpers import create_project


@pytest.mark.parametrize("command", ["run-cycle", "schedule"])
def test_run_cycle_and_schedule_locked_exit_nonzero(pg_pool, monkeypatch, capsys, command):
    monkeypatch.setattr(
        "ai_novel.orchestrator.app.NovelOrchestrator.run_single_cycle",
        lambda self: {"status": "locked", "message": "Another cycle is running"},
    )
    monkeypatch.setattr(sys, "argv", ["ai-novel", command])

    with pytest.raises(SystemExit) as exc:
        cli.main()

    assert exc.value.code == 1
    captured = capsys.readouterr()
    assert "locked" in (captured.out + captured.err).lower()


def test_interactive_cancel_still_returns_zero(pg_pool, monkeypatch, capsys):
    create_project("novel_a", status="serializing", title="Book", genre="g")
    monkeypatch.setattr("builtins.input", lambda _prompt="": "q")
    monkeypatch.setattr(sys, "argv", ["ai-novel", "delete"])
    cli.main()  # q cancellation returns normally (exit code 0)
    capsys.readouterr()

    monkeypatch.setattr("builtins.input", lambda _prompt="": "not-a-number")
    monkeypatch.setattr(sys, "argv", ["ai-novel", "continue"])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 1
    capsys.readouterr()


def test_config_project_explicit_invalid_params_error_while_project_locked(pg_pool):
    create_project(
        "novel_a",
        status="serializing",
        title="Book",
        genre="g",
        schedule={
            "frequency_hours": 24,
            "preferred_time_window": "02:00-04:00",
            "max_chapters_per_day": 1,
        },
        progress={"current_chapter": 0, "total_published_words": 0},
    )
    orch = NovelOrchestrator(llm=None)

    with pg_pool.advisory_lock("project:novel_a") as acquired:
        assert acquired
        assert orch.config_project("novel_a", max_chapters_per_day=0)["status"] == "error"
        assert (
            orch.config_project("novel_a", preferred_time_window="bad", force=True)["status"]
            == "error"
        )
        assert orch.config_project("novel_a", preferred_time_window="")["status"] == "locked"
        assert orch.config_project("novel_a", title="New title")["status"] == "locked"

    saved = ProjectRepository().get("novel_a")
    assert saved is not None
    assert saved.title == "Book"
    assert saved.schedule["preferred_time_window"] == "02:00-04:00"
    assert saved.schedule["max_chapters_per_day"] == 1
