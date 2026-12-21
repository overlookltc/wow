"""Regression tests for handoff task package C (vote race, read-only CLI, exits)."""
import json
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from filelock import FileLock

from ai_novel.cli import main
from ai_novel.interact.models import PlotOption
from ai_novel.interact.service import InteractService
from ai_novel.models import ProjectManifest
from ai_novel.orchestrator.scheduler import TimeSlottedScheduler
from ai_novel.orchestrator.scheduler_config import SchedulerConfig


def _init_project(workspace: Path, project_id: str = "init_proj") -> Path:
    project = workspace / project_id
    project.mkdir(parents=True)
    manifest = ProjectManifest(
        project_id=project_id,
        status="init",
        title="待确认小说",
        genre="奇幻",
        created_at=datetime(2026, 12, 1, tzinfo=timezone.utc),
    )
    (project / "manifest.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    return project


def test_scheduler_config_load_does_not_write_by_default(tmp_path):
    cfg = SchedulerConfig.load(tmp_path)
    assert not (tmp_path / "scheduler_config.json").exists()
    assert cfg.timezone == "America/Los_Angeles"

    SchedulerConfig.load(tmp_path, create_if_missing=True)
    assert (tmp_path / "scheduler_config.json").exists()


def test_status_does_not_create_novel_db_or_scheduler_config(tmp_path, monkeypatch, capsys):
    workspace = tmp_path / "workspace"
    _init_project(workspace)
    (workspace / "platform.db").write_bytes(b"")  # existing global DB must not trigger novel.db creation
    monkeypatch.setenv("AI_NOVEL_WORKSPACE", str(workspace))
    monkeypatch.setenv("AI_NOVEL_FAKE_LLM", "1")
    monkeypatch.setattr("sys.argv", ["ai-novel", "status"])

    main()
    out = capsys.readouterr().out
    assert "待确认" in out
    assert not (workspace / "init_proj" / "novel.db").exists()
    assert not (workspace / "scheduler_config.json").exists()


def test_status_table_preserves_existing_novel_db_behavior(tmp_path):
    workspace = tmp_path / "workspace"
    project = _init_project(workspace)
    from ai_novel.db.queue_repo import QueueRepository

    QueueRepository(project / "novel.db")
    table = TimeSlottedScheduler(workspace).get_status_table()
    assert "待确认小说" in table


def test_run_cycle_persists_scheduler_config_for_mutating_command(tmp_path):
    sched = TimeSlottedScheduler(tmp_path)
    assert not (tmp_path / "scheduler_config.json").exists()
    sched.run_cycle(None)
    assert (tmp_path / "scheduler_config.json").exists()


def test_delete_explicit_corrupt_project_directory(tmp_path, monkeypatch, capsys):
    workspace = tmp_path / "workspace"
    corrupt = workspace / "broken_proj"
    corrupt.mkdir(parents=True)
    (corrupt / "manifest.json").write_text("{corrupt", encoding="utf-8")
    (corrupt / "keep.txt").write_text("data", encoding="utf-8")
    monkeypatch.setenv("AI_NOVEL_WORKSPACE", str(workspace))
    monkeypatch.setenv("AI_NOVEL_FAKE_LLM", "1")
    monkeypatch.setattr("sys.argv", ["ai-novel", "delete", "broken_proj", "--force"])

    main()
    assert not corrupt.exists()
    assert "Traceback" not in capsys.readouterr().err


def test_delete_missing_project_exits_nonzero(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.setenv("AI_NOVEL_WORKSPACE", str(workspace))
    monkeypatch.setattr("sys.argv", ["ai-novel", "delete", "ghost", "--force"])
    with pytest.raises(SystemExit) as exited:
        main()
    assert exited.value.code == 1


def test_delete_rejects_unrelated_workspace_directory(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"
    notes = workspace / "notes"
    notes.mkdir(parents=True)
    (notes / "private.txt").write_text("keep", encoding="utf-8")
    monkeypatch.setenv("AI_NOVEL_WORKSPACE", str(workspace))
    monkeypatch.setattr("sys.argv", ["ai-novel", "delete", "notes", "--force"])
    with pytest.raises(SystemExit) as exited:
        main()
    assert exited.value.code == 1
    assert (notes / "private.txt").exists()


def test_delete_rejects_symlink_to_workspace_root(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "self_link").symlink_to(workspace, target_is_directory=True)
    monkeypatch.setenv("AI_NOVEL_WORKSPACE", str(workspace))
    monkeypatch.setattr("sys.argv", ["ai-novel", "delete", "self_link", "--force"])
    with pytest.raises(SystemExit) as exited:
        main()
    assert exited.value.code == 1
    assert workspace.exists()


def test_delete_numeric_corrupt_project_directory(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"
    corrupt = workspace / "123"
    corrupt.mkdir(parents=True)
    (corrupt / "manifest.json").write_text("{corrupt", encoding="utf-8")
    monkeypatch.setenv("AI_NOVEL_WORKSPACE", str(workspace))
    monkeypatch.setattr("sys.argv", ["ai-novel", "delete", "123", "--force"])
    main()
    assert not corrupt.exists()


def test_continue_missing_project_exits_nonzero(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.setenv("AI_NOVEL_WORKSPACE", str(workspace))
    monkeypatch.setattr("sys.argv", ["ai-novel", "continue", "ghost"])
    with pytest.raises(SystemExit) as exited:
        main()
    assert exited.value.code == 1


def _service_and_choice(tmp_path):
    from tests.conftest import register_users

    project_dir = tmp_path / "p1"
    project_dir.mkdir(parents=True, exist_ok=True)
    (project_dir / "manifest.json").write_text(
        json.dumps({"project_id": "p1"}), encoding="utf-8"
    )
    register_users(tmp_path, "u1")
    svc = InteractService(tmp_path)
    choice = svc.create_plot_choice("p1", 1, "C1", "Q?", "", [
        PlotOption(option_id="a", label="A", title="A", description="", hint=""),
        PlotOption(option_id="b", label="B", title="B", description="", hint=""),
    ])
    return svc, choice


def test_naive_deadline_vote_does_not_raise_type_error(tmp_path):
    svc, choice = _service_and_choice(tmp_path)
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


def test_invalid_or_missing_choice_id_does_not_create_lock_file(tmp_path):
    svc, _choice = _service_and_choice(tmp_path)
    with pytest.raises(ValueError, match="not found"):
        svc.vote_plot_choice("u1", "pc_missing", "a")
    with pytest.raises(ValueError, match="not found"):
        svc.vote_plot_choice("u1", "../escape", "a")
    with pytest.raises(ValueError, match="not found"):
        svc.close_plot_choice("pc_missing")
    assert not list(tmp_path.glob(".choice_*.lock"))


def test_plot_vote_and_close_share_choice_lock(tmp_path):
    svc, choice = _service_and_choice(tmp_path)
    lock_path = tmp_path / f".choice_{choice.choice_id}.lock"

    results = {}

    def run_vote():
        results["vote"] = svc.vote_plot_choice("u1", choice.choice_id, "a")

    with FileLock(str(lock_path)):
        worker = threading.Thread(target=run_vote)
        worker.start()
        worker.join(timeout=0.2)
        assert worker.is_alive()  # blocked on the shared choice lock
    worker.join(timeout=3)
    assert not worker.is_alive()
    assert results["vote"].total_votes == 1

    def run_close():
        results["close"] = svc.close_plot_choice(choice.choice_id)

    with FileLock(str(lock_path)):
        worker = threading.Thread(target=run_close)
        worker.start()
        time.sleep(0.05)
        worker.join(timeout=0.2)
        assert worker.is_alive()
    worker.join(timeout=3)
    assert not worker.is_alive()
    assert results["close"].status == "resolved"
