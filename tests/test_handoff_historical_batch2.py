"""Regression tests for historical review batch 2 (PG-backed)."""
import stat
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

from ai_novel.db.project_repo import ProjectRepository
from ai_novel.interact.models import CharacterCandidate, PlotOption
from ai_novel.interact.service import InteractService
from ai_novel.memory.l2_store import L2Store
from ai_novel.models import AMSDocument, ChapterState
from ai_novel.orchestrator.app import NovelOrchestrator
from ai_novel.orchestrator.scheduler import TimeSlottedScheduler
from ai_novel.orchestrator.scheduler_config import SchedulerConfig
from tests._pg_helpers import create_project


def test_config_project_defaults_use_latest_stored_values(pg_pool):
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
        progress={"current_chapter": 5},
    )
    # Concurrent update changes schedule before config_project reads it.
    ProjectRepository().update_schedule(
        "novel_a",
        {
            "frequency_hours": 24,
            "preferred_time_window": "05:00-06:00",
            "max_chapters_per_day": 3,
        },
    )
    orch = NovelOrchestrator(llm=None)
    result = orch.config_project("novel_a", title="New title")
    assert result["status"] == "configured"

    saved = ProjectRepository().get("novel_a")
    assert saved is not None
    assert saved.title == "New title"
    assert saved.schedule["preferred_time_window"] == "05:00-06:00"
    assert saved.schedule["max_chapters_per_day"] == 3
    assert saved.progress["current_chapter"] == 5

    result = orch.config_project("novel_a", preferred_time_window="")
    assert result["status"] == "configured"
    saved = ProjectRepository().get("novel_a")
    assert saved.schedule["preferred_time_window"] is None
    assert saved.schedule["max_chapters_per_day"] == 3

    result = orch.config_project("novel_a", max_chapters_per_day=5)
    assert result["status"] == "configured"
    saved = ProjectRepository().get("novel_a")
    assert saved.schedule["max_chapters_per_day"] == 5


def test_maintain_and_poll_create_respect_pg_advisory_lock(pg_pool, monkeypatch, capsys):
    create_project("novel_a", status="serializing", title="Book", genre="g")
    L2Store("novel_a").write(AMSDocument(
        agent_id="character-psychologist",
        module_name="Psycho_Matrix",
        module_type="L2_GLOBAL_STATE",
        updated_by="init",
        payload={"protagonist": {"name": "Lin", "role": "主角"}, "supporting": []},
    ))
    interact = InteractService()
    interact.create_character_poll(
        "novel_a",
        "2026-W01",
        "Who?",
        [CharacterCandidate(candidate_id="c1", name="Lin", role="主角", quote="")],
    )
    expired = interact.create_plot_choice(
        "novel_a",
        1,
        "CH_001",
        "Q?",
        "",
        [PlotOption(option_id="a", label="A", title="A", description="", hint="")],
        deadline=datetime(2020, 1, 1, tzinfo=timezone.utc),
    )
    SchedulerConfig().save({"lock_timeout_minutes": 0.001, "cooldown_minutes": 5, "timezone": "UTC"})
    from ai_novel.cli import main

    # Hold the PG advisory locks for maintenance/poll creation.
    with pg_pool.advisory_lock("project:novel_a") as a1, pg_pool.advisory_lock("maintenance:all") as a2:
        assert a1 and a2
        for argv in (
            ["ai-novel", "maintain", "novel_a"],
            ["ai-novel", "maintain", "--all"],
            ["ai-novel", "interact", "poll", "create", "novel_a"],
        ):
            monkeypatch.setattr(sys, "argv", argv)
            with pytest.raises(SystemExit) as exc:
                main()
            assert exc.value.code == 1
            captured = capsys.readouterr()
            assert "locked" in (captured.out + captured.err).lower()

    assert len(InteractService().list_character_polls("novel_a")) == 1
    assert InteractService().get_plot_choice(expired.choice_id).status == "active"


def test_orchestrator_rejects_unsafe_project_ids(pg_pool):
    orch = NovelOrchestrator(llm=None)
    state = ChapterState(project_id="x", chapter_seq=1)
    bad_ids = ["../outside", "/tmp/outside", "sub/proj", ".."]
    for pid in bad_ids:
        with pytest.raises(ValueError):
            orch.run_chapter_for_project(pid, 1)
        with pytest.raises(ValueError):
            orch.record_manual_chapter(pid)
        with pytest.raises(ValueError):
            orch.final_commit(pid, {})
        with pytest.raises(ValueError):
            orch._apply_reader_decisions(pid, 2, ChapterState(project_id=pid, chapter_seq=2))
        with pytest.raises(ValueError):
            orch._auto_create_interactions(pid, 1, state)
        with pytest.raises(ValueError):
            orch._next_generation_time(pid)
        with pytest.raises(ValueError):
            orch._daily_maintenance(pid)
        assert orch.config_project(pid)["status"] == "error"
        assert orch.confirm_project(pid)["status"] == "error"

    from types import SimpleNamespace
    effective, winner = orch._resolve_plot_choice(
        SimpleNamespace(choice_id="choice_escape", project_id="../outside")
    )
    assert (effective, winner) == (False, None)


@pytest.mark.parametrize("args", [["--force", "novel_a"], ["novel_a", "--force"]])
def test_delete_force_before_or_after_pid_skips_input(pg_pool, monkeypatch, args):
    create_project("novel_a", status="serializing", title="Book", genre="g")

    def no_input(*_args, **_kwargs):
        raise AssertionError("delete --force should not read input")

    monkeypatch.setattr("builtins.input", no_input)
    monkeypatch.setattr(sys, "argv", ["ai-novel", "delete", *args])
    from ai_novel.cli import main

    main()
    assert ProjectRepository().get("novel_a") is None


def test_remaining_cli_error_branches_exit_nonzero(pg_pool, monkeypatch, capsys):
    from ai_novel.cli import main

    commands = [
        ["ai-novel", "config", "99"],
        ["ai-novel", "config", "ghost"],
        ["ai-novel", "maintain", "99"],
        ["ai-novel", "maintain", "ghost"],
        ["ai-novel", "interact", "choices", "ghost"],
        ["ai-novel", "interact", "polls", "ghost"],
        ["ai-novel", "interact", "heat", "ghost"],
        ["ai-novel", "interact", "poll", "create", "ghost"],
        ["ai-novel", "interact", "vote", "u1", "missing_choice", "a"],
        ["ai-novel", "interact", "close", "missing_choice"],
    ]
    for argv in commands:
        monkeypatch.setattr(sys, "argv", argv)
        with pytest.raises(SystemExit) as exc:
            main()
        assert exc.value.code == 1, argv
        capsys.readouterr()


def test_setup_local_prod_env_script_always_creates_600_env(tmp_path):
    repo_root = Path(__file__).resolve().parents[1]
    source_script = repo_root / "scripts" / "setup_local_prod_env.sh"
    root = tmp_path / "project"
    (root / "scripts").mkdir(parents=True)
    script = root / "scripts" / source_script.name
    script.write_text(source_script.read_text(encoding="utf-8"), encoding="utf-8")
    (root / ".env").write_text(
        "DEEPSEEK_API_KEY=sk-test123\nDEEPSEEK_MODEL=deepseek-flash\n"
        "DATABASE_URL=postgresql://ai_novel:ai_novel@127.0.0.1:5432/ai_novel_test\n",
        encoding="utf-8",
    )

    subprocess.run(["bash", str(script)], cwd=root, check=True, capture_output=True, text=True)
    env_file = root / ".env.prod.local"
    assert env_file.exists()
    assert stat.S_IMODE(env_file.stat().st_mode) == 0o600
    assert "DEEPSEEK_API_KEY=sk-test123" in env_file.read_text(encoding="utf-8")

    # Existing skip branch also tightens loosened permissions.
    env_file.chmod(0o644)
    result = subprocess.run(
        ["bash", str(script)], cwd=root, check=True, capture_output=True, text=True
    )
    assert "SKIP" in result.stdout
    assert stat.S_IMODE(env_file.stat().st_mode) == 0o600

    # Existing file that needs regeneration is tightened before writing.
    env_file.write_text("DEEPSEEK_API_KEY=\n", encoding="utf-8")
    env_file.chmod(0o644)
    subprocess.run(["bash", str(script)], cwd=root, check=True, capture_output=True, text=True)
    assert "DEEPSEEK_API_KEY=sk-test123" in env_file.read_text(encoding="utf-8")
    assert stat.S_IMODE(env_file.stat().st_mode) == 0o600
