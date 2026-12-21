"""Stage 7 P2 regressions (PG-backed): auth order, config bounds, CLI reconciliation, wizard input."""
from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from ai_novel.api.server import app
from ai_novel.cli import main as cli_main
from ai_novel.cli_wizard import InitWizard
from ai_novel.db.project_repo import ProjectRepository
from ai_novel.db.queue_repo import QueueRepository
from ai_novel.interact.models import PlotOption
from ai_novel.interact.service import InteractService
from ai_novel.orchestrator.scheduler import TimeSlottedScheduler
from ai_novel.orchestrator.scheduler_config import DEFAULT_CONFIG, SchedulerConfig
from ai_novel.user.service import UserService
from tests._pg_helpers import create_project, register_pg_users


def test_progress_api_authenticates_before_resolving_project(pg_pool):
    client = TestClient(app)
    created = client.post("/api/users").json()["data"]
    user_id = created["user_id"]

    for headers in ({}, {"X-User-Token": "wrong-token"}):
        post = client.post(
            f"/api/users/{user_id}/progress",
            json={"project_id": "../evil", "chapter_seq": 1, "percent": 0},
            headers=headers,
        )
        get = client.get(f"/api/users/{user_id}/progress/../evil", headers=headers)
        assert post.status_code == 401
        assert get.status_code in (401, 404)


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
def test_scheduler_config_rejects_non_finite_and_out_of_range_values(pg_pool, field, bad_value):
    with pytest.raises((ValueError, TypeError)):
        SchedulerConfig().save({field: bad_value})


def test_scheduler_config_accepts_valid_boundary_values(pg_pool):
    SchedulerConfig().save(
        {
            "cooldown_minutes": 0,
            "lock_timeout_minutes": 1.5,
            "default_window_hours": 2,
            "timezone": "UTC",
        }
    )
    cfg = SchedulerConfig.load()
    assert cfg.cooldown_minutes == 0
    assert cfg.lock_timeout_seconds == 90.0
    assert cfg.default_window_hours == 2
    assert cfg.timezone == "UTC"


@pytest.mark.parametrize("command", [["continue", "p1"], ["run", "p1", "2"]])
def test_cli_continue_and_run_respect_daily_cap_from_pg_queue(
    pg_pool, monkeypatch, capsys, command
):
    create_project("p1", status="serializing", progress={"current_chapter": 1})
    repo = QueueRepository()
    repo.record_run("p1", 1, datetime(2026, 1, 1, tzinfo=timezone.utc))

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
    assert str(row["today_date"]) == TimeSlottedScheduler().local_day()

    cli_main()
    assert "completed daily chapters" in capsys.readouterr().out
    assert repo.get("p1")["chapters_today"] == 1


def test_cli_user_progress_enforces_chapter_boundaries(pg_pool, monkeypatch, capsys):
    create_project("book", status="serializing", progress={"current_chapter": 2})
    monkeypatch.setattr("ai_novel.cli._build_llm", lambda: object())

    monkeypatch.setattr(sys, "argv", ["ai-novel", "user", "get", "u1"])
    cli_main()
    capsys.readouterr()

    for bad_seq in ("-1", "1000001", "3"):
        monkeypatch.setattr(sys, "argv", ["ai-novel", "user", "progress", "u1", "book", bad_seq])
        with pytest.raises(SystemExit) as exc_info:
            cli_main()
        assert exc_info.value.code == 1
        assert "Error" in capsys.readouterr().err
    assert UserService().get_progress("u1", "book") is None

    monkeypatch.setattr(sys, "argv", ["ai-novel", "user", "progress", "u1", "book", "2"])
    cli_main()
    out = json.loads(capsys.readouterr().out)
    assert out["current_chapter_seq"] == 2


def _vote_setup():
    create_project("p1", status="serializing", progress={"current_chapter": 1})
    register_pg_users("u1", "u2")
    svc = InteractService()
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
    return svc, choice


def test_cli_interact_vote_records_user_interaction_history(pg_pool, monkeypatch, capsys):
    svc, choice = _vote_setup()
    monkeypatch.setattr(sys, "argv", ["ai-novel", "interact", "vote", "u1", choice.choice_id, "b"])
    cli_main()
    assert "Vote recorded." in capsys.readouterr().out
    assert svc.get_plot_choice(choice.choice_id).total_votes == 1

    history = UserService().list_interactions("u1")
    assert len(history) == 1
    entry = history[0]
    assert entry.interaction_type == "plot_choice"
    assert entry.project_id == "p1"
    assert entry.choice_id == choice.choice_id
    assert entry.chapter_seq == 1
    assert entry.status == "Option B"

    monkeypatch.setattr(sys, "argv", ["ai-novel", "interact", "vote", "u1", choice.choice_id, "a"])
    cli_main()
    capsys.readouterr()
    history = UserService().list_interactions("u1")
    assert len(history) == 1
    assert history[0].status == "Option A"


def test_cli_interact_vote_history_failure_keeps_vote_and_logs_warning(
    pg_pool, monkeypatch, capsys, caplog
):
    svc, choice = _vote_setup()
    monkeypatch.setattr(
        UserService,
        "upsert_interaction",
        lambda self, interaction: (_ for _ in ()).throw(RuntimeError("history db down")),
    )
    monkeypatch.setattr(sys, "argv", ["ai-novel", "interact", "vote", "u2", choice.choice_id, "a"])

    with caplog.at_level(logging.WARNING):
        cli_main()
    assert "Vote recorded." in capsys.readouterr().out
    assert svc.get_plot_choice(choice.choice_id).total_votes == 1
    assert svc.store.get_user_vote("u2", choice.choice_id) is not None
    assert any("recording user interaction failed" in record.getMessage() for record in caplog.records)


def test_prompt_choice_preserves_case_and_handles_control_keys():
    wiz = InitWizard(lambda _p: "{}")

    with patch("builtins.input", side_effect=["Cyberpunk Noir"]):
        assert wiz._prompt_choice("类型", ["悬疑", "Type my own"], allow_skip=True) == "Cyberpunk Noir"

    with patch("builtins.input", side_effect=["2", "Cyberpunk NOIR"]):
        assert wiz._prompt_choice("类型", ["悬疑", "Type my own"], allow_skip=True) == "Cyberpunk NOIR"

    with patch("builtins.input", side_effect=["S"]):
        assert wiz._prompt_choice("类型", ["悬疑", "Type my own"], allow_skip=True) is None

    with patch("builtins.input", side_effect=["Q"]):
        with pytest.raises(SystemExit) as exc_info:
            wiz._prompt_choice("类型", ["悬疑", "Type my own"], allow_skip=True)
        assert exc_info.value.code == 0

    with patch("builtins.input", side_effect=["2", "Q"]):
        with pytest.raises(SystemExit) as exc_info:
            wiz._prompt_choice("类型", ["悬疑", "Type my own"], allow_skip=True)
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
    assert wiz_empty.profile.story_seed == "(to be added)"

    wiz_changed = InitWizard(lambda _p: "{}")
    wiz_changed.profile.story_seed = "Original Seed"
    with patch("builtins.input", side_effect=["New Seed", ""]):
        wiz_changed._reedit_stage(1)
    assert wiz_changed.profile.story_seed == "New Seed"
