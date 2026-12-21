"""Stage 7 P2 regressions: auth order, config bounds, CLI reconciliation, wizard input, read locks."""
from __future__ import annotations

import json
import logging
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from ai_novel.api.server import app
from ai_novel.cli import main as cli_main
from ai_novel.cli_wizard import InitWizard
from ai_novel.db.connection import DBManager
from ai_novel.db.queue_repo import QueueRepository
from ai_novel.interact.models import PlotOption
from ai_novel.interact.service import InteractService
from ai_novel.models import ProjectManifest
from ai_novel.orchestrator.scheduler import TimeSlottedScheduler
from ai_novel.orchestrator.scheduler_config import DEFAULT_CONFIG, SchedulerConfig
from ai_novel.user.service import UserService
from tests.conftest import register_users


def _write_manifest(
    project_dir: Path,
    project_id: str | None = None,
    *,
    status: str = "serializing",
    current_chapter: int = 0,
    max_chapters_per_day: int = 1,
) -> Path:
    project_dir.mkdir(parents=True, exist_ok=True)
    pid = project_id if project_id is not None else project_dir.name
    manifest = ProjectManifest(
        project_id=pid,
        status=status,
        title=f"Title {pid}",
        genre="悬疑",
        created_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        schedule={
            "frequency_hours": 24,
            "preferred_time_window": None,
            "max_chapters_per_day": max_chapters_per_day,
        },
        progress={"current_chapter": current_chapter, "total_published_words": 0},
    )
    (project_dir / "manifest.json").write_text(
        manifest.model_dump_json(indent=2), encoding="utf-8"
    )
    return project_dir


# ── P2-1: progress API authenticates before resolving the project ───────────


def test_progress_api_authenticates_before_resolving_project(tmp_path, monkeypatch):
    monkeypatch.setenv("AI_NOVEL_WORKSPACE", str(tmp_path))
    broken = tmp_path / "broken"
    broken.mkdir()
    (broken / "manifest.json").write_text("{broken", encoding="utf-8")
    outside = tmp_path / "outside"
    outside.mkdir()
    (tmp_path / "linked").symlink_to(outside, target_is_directory=True)

    client = TestClient(app)
    created = client.post("/api/users").json()["data"]
    user_id = created["user_id"]
    valid_headers = {"X-User-Token": created["api_token"]}

    for project_id in ("broken", "linked"):
        for headers in ({}, {"X-User-Token": "wrong-token"}):
            post = client.post(
                f"/api/users/{user_id}/progress",
                json={"project_id": project_id, "chapter_seq": 1, "percent": 0},
                headers=headers,
            )
            get = client.get(
                f"/api/users/{user_id}/progress/{project_id}", headers=headers
            )
            assert post.status_code == 401, (project_id, headers, post.text)
            assert get.status_code == 401, (project_id, headers, get.text)

        valid_post = client.post(
            f"/api/users/{user_id}/progress",
            json={"project_id": project_id, "chapter_seq": 1, "percent": 0},
            headers=valid_headers,
        )
        valid_get = client.get(
            f"/api/users/{user_id}/progress/{project_id}", headers=valid_headers
        )
        assert valid_post.status_code == 500
        assert valid_get.status_code == 500
        assert valid_post.json()["detail"] == "Invalid project manifest"
        assert valid_get.json()["detail"] == "Invalid project manifest"


# ── P2-2: SchedulerConfig numeric bounds and finiteness ─────────────────────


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
        ("default_window_hours", 0),
        ("default_window_hours", -2),
        ("default_window_hours", float("inf")),
    ],
)
def test_scheduler_config_rejects_non_finite_and_out_of_range_values(
    tmp_path, field, bad_value
):
    (tmp_path / "scheduler_config.json").write_text(
        json.dumps({field: bad_value}), encoding="utf-8"
    )
    cfg = SchedulerConfig.load(tmp_path)
    if field == "lock_timeout_minutes":
        assert cfg.lock_timeout_seconds == DEFAULT_CONFIG[field] * 60.0
    else:
        assert getattr(cfg, field) == DEFAULT_CONFIG[field]


def test_scheduler_config_accepts_valid_boundary_values(tmp_path):
    (tmp_path / "scheduler_config.json").write_text(
        json.dumps(
            {
                "cooldown_minutes": 0,
                "lock_timeout_minutes": 1.5,
                "default_window_hours": 2,
                "timezone": "UTC",
            }
        ),
        encoding="utf-8",
    )
    cfg = SchedulerConfig.load(tmp_path)
    assert cfg.cooldown_minutes == 0
    assert cfg.lock_timeout_seconds == 90.0
    assert cfg.default_window_hours == 2
    assert cfg.timezone == "UTC"


# ── P2-3: CLI continue/run reconciliation + unified manifest loading ────────


@pytest.mark.parametrize("command", [["continue", "p1"], ["run", "p1", "2"]])
def test_cli_continue_and_run_reconcile_committed_chapter_before_daily_cap(
    tmp_path, monkeypatch, capsys, command
):
    workspace = tmp_path / "workspace"
    project_dir = _write_manifest(workspace / "p1", current_chapter=1, max_chapters_per_day=1)
    repo = QueueRepository(project_dir / "novel.db")
    repo.upsert("p1", datetime(2026, 1, 1, tzinfo=timezone.utc))

    monkeypatch.setenv("AI_NOVEL_WORKSPACE", str(workspace))
    monkeypatch.setattr("ai_novel.cli._build_llm", lambda: object())

    def fail_generation(*_args, **_kwargs):
        raise AssertionError("generation should not run after reaching daily cap")

    monkeypatch.setattr(
        "ai_novel.orchestrator.app.NovelOrchestrator.run_chapter_for_project",
        fail_generation,
    )
    monkeypatch.setattr(sys, "argv", ["ai-novel", *command])

    cli_main()
    assert "completed daily chapters" in capsys.readouterr().out
    row = repo.get("p1")
    assert row is not None
    assert row["last_chapter_seq"] == 1
    assert row["chapters_today"] == 1
    assert row["today_date"] == TimeSlottedScheduler(workspace).local_day()
    saved = ProjectManifest.model_validate_json(
        (project_dir / "manifest.json").read_text(encoding="utf-8")
    )
    assert saved.progress["current_chapter"] == 1
    assert saved.schedule["next_scheduled_at"] == row["scheduled_at"]

    # Running the same command again is idempotent: no double accounting.
    cli_main()
    assert "completed daily chapters" in capsys.readouterr().out
    assert repo.get("p1")["chapters_today"] == 1


@pytest.mark.parametrize("command", [["continue", "p1"], ["run", "p1", "2"]])
def test_cli_manifest_read_errors_after_lock_exit_cleanly(
    tmp_path, monkeypatch, capsys, command
):
    workspace = tmp_path / "workspace"
    project_dir = _write_manifest(workspace / "p1", current_chapter=0)
    monkeypatch.setenv("AI_NOVEL_WORKSPACE", str(workspace))
    monkeypatch.setattr("ai_novel.cli._build_llm", lambda: object())

    class _DummyLock:
        released = False

        def release(self):
            self.released = True

    lock = _DummyLock()

    def acquire_lock_then_break_manifest(_orch):
        (project_dir / "manifest.json").unlink()
        return lock

    monkeypatch.setattr("ai_novel.cli._acquire_scheduler_lock", acquire_lock_then_break_manifest)
    monkeypatch.setattr(sys, "argv", ["ai-novel", *command])

    with pytest.raises(SystemExit) as exc_info:
        cli_main()
    assert exc_info.value.code == 1
    err = capsys.readouterr().err
    assert "Error" in err
    assert "Traceback" not in err
    assert lock.released


def test_cli_continue_handles_file_not_found_from_manifest_load(
    tmp_path, monkeypatch, capsys
):
    workspace = tmp_path / "workspace"
    _write_manifest(workspace / "p1", current_chapter=0)
    monkeypatch.setenv("AI_NOVEL_WORKSPACE", str(workspace))
    monkeypatch.setattr("ai_novel.cli._build_llm", lambda: object())

    class _DummyLock:
        def release(self):
            pass

    monkeypatch.setattr("ai_novel.cli._acquire_scheduler_lock", lambda _orch: _DummyLock())
    monkeypatch.setattr(
        "ai_novel.cli.load_project_manifest",
        lambda _project_dir: (_ for _ in ()).throw(FileNotFoundError("manifest vanished")),
    )
    monkeypatch.setattr(sys, "argv", ["ai-novel", "continue", "p1"])

    with pytest.raises(SystemExit) as exc_info:
        cli_main()
    assert exc_info.value.code == 1
    err = capsys.readouterr().err
    assert "Error" in err and "manifest vanished" in err
    assert "Traceback" not in err


# ── P2-4: CLI progress bounds + vote interaction history ────────────────────


def test_cli_user_progress_enforces_chapter_boundaries(tmp_path, monkeypatch, capsys):
    workspace = tmp_path / "workspace"
    project_dir = _write_manifest(workspace / "book", current_chapter=2)
    monkeypatch.setenv("AI_NOVEL_WORKSPACE", str(workspace))
    monkeypatch.setattr("ai_novel.cli._build_llm", lambda: object())

    monkeypatch.setattr(sys, "argv", ["ai-novel", "user", "get", "u1"])
    cli_main()
    capsys.readouterr()

    for bad_seq in ("-1", "1000001", "3"):
        monkeypatch.setattr(sys, "argv", ["ai-novel", "user", "progress", "u1", "book", bad_seq])
        with pytest.raises(SystemExit) as exc_info:
            cli_main()
        assert exc_info.value.code == 1
        err = capsys.readouterr().err
        assert "Error" in err
    assert UserService(workspace).get_progress("u1", "book") is None

    monkeypatch.setattr(sys, "argv", ["ai-novel", "user", "progress", "u1", "book", "2"])
    cli_main()
    out = json.loads(capsys.readouterr().out)
    assert out["current_chapter_seq"] == 2

    # Absent projects retain the legacy progress path.
    monkeypatch.setattr(
        sys, "argv", ["ai-novel", "user", "progress", "u1", "missing_project", "7"]
    )
    cli_main()
    out = json.loads(capsys.readouterr().out)
    assert out["current_chapter_seq"] == 7


def _vote_setup(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"
    project_dir = _write_manifest(workspace / "p1", current_chapter=1)
    monkeypatch.setenv("AI_NOVEL_WORKSPACE", str(workspace))
    monkeypatch.setattr("ai_novel.cli._build_llm", lambda: object())
    register_users(workspace, "u1", "u2")
    svc = InteractService(project_dir)
    choice = svc.create_plot_choice(
        "p1",
        1,
        "CH_001",
        "Choose?",
        "",
        [
            PlotOption(option_id="a", label="A", title="Option A", description="", hint=""),
            PlotOption(option_id="b", label="B", title="Option B", description="", hint=""),
        ],
    )
    return workspace, project_dir, svc, choice


def test_cli_interact_vote_records_user_interaction_history(
    tmp_path, monkeypatch, capsys
):
    workspace, _project_dir, svc, choice = _vote_setup(tmp_path, monkeypatch)
    monkeypatch.setattr(
        sys, "argv", ["ai-novel", "interact", "vote", "u1", choice.choice_id, "b"]
    )
    cli_main()
    assert "Vote recorded." in capsys.readouterr().out
    assert svc.get_plot_choice(choice.choice_id).total_votes == 1

    history = UserService(workspace).list_interactions("u1")
    assert len(history) == 1
    entry = history[0]
    assert entry.interaction_type == "plot_choice"
    assert entry.project_id == "p1"
    assert entry.choice_id == choice.choice_id
    assert entry.chapter_seq == 1
    assert entry.status == "Option B"

    # Re-voting updates the single upserted record.
    monkeypatch.setattr(
        sys, "argv", ["ai-novel", "interact", "vote", "u1", choice.choice_id, "a"]
    )
    cli_main()
    capsys.readouterr()
    history = UserService(workspace).list_interactions("u1")
    assert len(history) == 1
    assert history[0].status == "Option A"


def test_cli_interact_vote_history_failure_keeps_vote_and_logs_warning(
    tmp_path, monkeypatch, capsys, caplog
):
    _workspace, _project_dir, svc, choice = _vote_setup(tmp_path, monkeypatch)
    monkeypatch.setattr(
        UserService,
        "upsert_interaction",
        lambda self, interaction: (_ for _ in ()).throw(RuntimeError("history db down")),
    )
    monkeypatch.setattr(
        sys, "argv", ["ai-novel", "interact", "vote", "u2", choice.choice_id, "a"]
    )

    with caplog.at_level(logging.WARNING):
        cli_main()
    assert "Vote recorded." in capsys.readouterr().out
    assert svc.get_plot_choice(choice.choice_id).total_votes == 1
    assert svc.store.get_user_vote("u2", choice.choice_id) is not None
    assert any(
        "recording user interaction failed" in record.getMessage()
        for record in caplog.records
    )


# ── P2-5: wizard choice input case/quit and re-edit seed preservation ───────


def test_prompt_choice_preserves_case_and_handles_control_keys():
    wiz = InitWizard(lambda _p: "{}")

    with patch("builtins.input", side_effect=["Cyberpunk Noir"]):
        assert wiz._prompt_choice("类型", ["悬疑", "自行输入"], allow_skip=True) == "Cyberpunk Noir"

    with patch("builtins.input", side_effect=["2", "Cyberpunk NOIR"]):
        assert wiz._prompt_choice("类型", ["悬疑", "自行输入"], allow_skip=True) == "Cyberpunk NOIR"

    with patch("builtins.input", side_effect=["S"]):
        assert wiz._prompt_choice("类型", ["悬疑", "自行输入"], allow_skip=True) is None

    with patch("builtins.input", side_effect=["Q"]):
        with pytest.raises(SystemExit) as exc_info:
            wiz._prompt_choice("类型", ["悬疑", "自行输入"], allow_skip=True)
        assert exc_info.value.code == 0

    with patch("builtins.input", side_effect=["2", "Q"]):
        with pytest.raises(SystemExit) as exc_info:
            wiz._prompt_choice("类型", ["悬疑", "自行输入"], allow_skip=True)
        assert exc_info.value.code == 0


def test_reedit_story_seed_restores_original_when_skipped_or_empty():
    wiz = InitWizard(lambda _p: "{}")
    wiz.profile.story_seed = "Original Seed"
    with patch("builtins.input", side_effect=["s"]):
        wiz._reedit_stage(1)
    assert wiz.profile.story_seed == "Original Seed"

    wiz_new = InitWizard(lambda _p: "{}")
    wiz_new.profile.story_seed = "Original Seed"
    with patch.object(wiz_new, "_multiline_input", return_value=None):
        wiz_new._reedit_stage(1)
    assert wiz_new.profile.story_seed == "Original Seed"

    wiz_empty = InitWizard(lambda _p: "{}")
    with patch("builtins.input", side_effect=["s"]):
        wiz_empty._reedit_stage(1)
    assert wiz_empty.profile.story_seed == "（待补充）"

    wiz_changed = InitWizard(lambda _p: "{}")
    wiz_changed.profile.story_seed = "Original Seed"
    with patch("builtins.input", side_effect=["New Seed", ""]):
        wiz_changed._reedit_stage(1)
    assert wiz_changed.profile.story_seed == "New Seed"


# ── P2-6: QueueRepository read queries do not take write locks ──────────────


def test_queue_repository_read_queries_survive_concurrent_write_lock(tmp_path):
    db_path = tmp_path / "novel.db"
    repo = QueueRepository(db_path)
    now = datetime(2026, 12, 20, 12, 0, tzinfo=timezone.utc)
    repo.upsert("p1", now)
    repo.record_run("p1", 2, now, day="2026-12-20")
    DBManager.get(db_path).execute("PRAGMA busy_timeout = 100")

    blocker = sqlite3.connect(str(db_path))
    try:
        blocker.execute("BEGIN IMMEDIATE")
        blocker.execute("UPDATE publishing_queue SET status = status WHERE project_id = 'p1'")
        assert repo.get("p1")["last_chapter_seq"] == 2
        assert [row["project_id"] for row in repo.list_all()] == ["p1"]
        assert repo.get_chapters_today("p1", day="2026-12-20") == 1
    finally:
        blocker.rollback()
        blocker.close()
