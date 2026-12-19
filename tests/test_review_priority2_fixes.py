"""Regression tests for Priority 2 review fixes."""
import json
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import pytest
from filelock import FileLock

from ai_novel.agents.nodes import make_n3_character, make_n7_editor
from ai_novel.db.connection import DBManager
from ai_novel.interact.models import PlotOption
from ai_novel.interact.service import InteractService
from ai_novel.memory.l2_store import L2Store
from ai_novel.models import ChapterState, ChapterSummary, ProjectManifest
from ai_novel.orchestrator.app import NovelOrchestrator
from ai_novel.orchestrator.scheduler import (
    TimeSlottedScheduler,
    compute_next_scheduled,
    format_window_hours,
    parse_window,
)


class _ScriptedLLM:
    def __init__(self, responses=None):
        self.responses = list(responses or [])

    def invoke(self, _prompt: str) -> str:
        return self.responses.pop(0) if self.responses else "{}"

    __call__ = invoke


INIT = [
    '{"genre": "mystery", "title_candidates": ["Book"], "logline": "L", "tropes": []}',
    '{"setting": "S"}',
    '{"arc": "A", "volume_structure": [{"volume": 1, "chapters": 10}], "seeds": []}',
    '{"protagonist": {"name": "Lin"}, "supporting": []}',
]


@pytest.fixture(autouse=True)
def _close_db():
    yield
    DBManager.close_all()


def test_confirm_and_config_validate_window_even_with_force_and_bounds(tmp_path):
    orch = NovelOrchestrator(tmp_path, _ScriptedLLM(INIT))
    pid = orch.init_project("bounds test")

    assert orch.confirm_project("../evil")["status"] == "error"
    assert orch.config_project("../evil")["status"] == "error"
    assert orch.confirm_project(pid, max_chapters_per_day=0)["status"] == "error"
    assert orch.confirm_project(pid, preferred_time_window="bad", force=True)["status"] == "error"

    assert orch.confirm_project(pid, preferred_time_window="02:00-06:00")["status"] == "confirmed"
    assert orch.config_project(pid, max_chapters_per_day=0)["status"] == "error"
    assert orch.config_project(pid, preferred_time_window="bad", force=True)["status"] == "error"

    manifest = json.loads((tmp_path / pid / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["schedule"]["preferred_time_window"] == "02:00-06:00"
    assert manifest["schedule"]["max_chapters_per_day"] == 1


def test_run_cycle_skips_invalid_window_and_runs_maintenance_on_idle(tmp_path):
    bad_dir = tmp_path / "bad_win"
    bad_dir.mkdir()
    bad_manifest = ProjectManifest(
        project_id="bad_win",
        status="serializing",
        title="Bad",
        genre="g",
        created_at=datetime(2026, 12, 1, tzinfo=timezone.utc),
        schedule={"frequency_hours": 24, "preferred_time_window": "not-a-window", "max_chapters_per_day": 1},
    )
    (bad_dir / "manifest.json").write_text(bad_manifest.model_dump_json(indent=2), encoding="utf-8")

    # Good project outside current window with an expired choice
    good_dir = tmp_path / "good_win"
    good_dir.mkdir()
    now_local = datetime.now(timezone.utc)
    # Pick a 1-hour window safely far from current UTC & LA times via monkeypatching is_in_window
    good_manifest = ProjectManifest(
        project_id="good_win",
        status="serializing",
        title="Good",
        genre="g",
        created_at=datetime(2026, 12, 1, tzinfo=timezone.utc),
        schedule={"frequency_hours": 24, "preferred_time_window": "03:00-04:00", "max_chapters_per_day": 1},
    )
    (good_dir / "manifest.json").write_text(good_manifest.model_dump_json(indent=2), encoding="utf-8")
    interact = InteractService(good_dir)
    expired = interact.create_plot_choice(
        "good_win", 1, "CH_001", "Q?", "",
        [PlotOption(option_id="opt_a", label="A", title="A", description="", hint="")],
        deadline=now_local - timedelta(hours=1),
    )

    with patch("ai_novel.orchestrator.scheduler.is_in_window", return_value=False):
        res = TimeSlottedScheduler(tmp_path).run_cycle(_ScriptedLLM())

    assert res["status"] == "idle"
    assert interact.get_plot_choice(expired.choice_id).status == "resolved"


def test_daily_maintenance_skips_init_novel_db_and_creates_poll_any_day(tmp_path):
    orch = NovelOrchestrator(tmp_path, _ScriptedLLM(INIT + INIT))
    init_pid = orch.init_project("init only")
    live_pid = orch.init_project("live book")
    orch.confirm_project(live_pid)

    # Wednesday (weekday=2) in UTC
    wed = datetime(2026, 12, 9, 12, 0, tzinfo=timezone.utc)

    class FixedDT(datetime):
        @classmethod
        def now(cls, tz=None):
            return wed.replace(tzinfo=None) if tz is None else wed.astimezone(tz)

    with patch("ai_novel.orchestrator.app.datetime", FixedDT):
        orch._daily_maintenance()

    assert not (tmp_path / init_pid / "novel.db").exists()
    polls = InteractService(tmp_path / live_pid).list_character_polls(live_pid)
    assert len(polls) == 1


def test_window_format_and_snap_have_no_float_truncation():
    for h in range(24):
        for m in range(60):
            s = f"{h:02d}:{m:02d}"
            start, _ = parse_window(f"{s}-23:59")
            assert format_window_hours(start) == s
    now = datetime(2026, 12, 1, 10, 0, tzinfo=timezone.utc)
    snapped = compute_next_scheduled(now, frequency_hours=1, time_window="01:01-02:00")
    assert (snapped.hour, snapped.minute) == (1, 1)


def test_n7_clears_stale_summary_and_n3_handles_null_pov_decision(tmp_path):
    l2 = L2Store(tmp_path)
    l2.init_defaults("p")
    n7 = make_n7_editor(_ScriptedLLM(["Revised prose without summary marker."]), l2, None, None)
    stale_state = ChapterState(
        project_id="p",
        chapter_seq=1,
        chapter_summary=ChapterSummary(chapter_id="CH_001", summary_200="old draft"),
    )
    out = n7(stale_state)
    assert out["chapter_summary"] is None

    n3 = make_n3_character(_ScriptedLLM(['{"consistency_score": 9}']), l2, None, None)
    state_null_pov = ChapterState(
        project_id="p",
        chapter_seq=1,
        n4_narrative_decision={"pov_decision": None},
    )
    audit_out = n3(state_null_pov)
    assert audit_out["n3_character_audit"]["consistency_score"] == 9


def test_cli_continue_lock_delete_force_and_maintain_index(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("AI_NOVEL_WORKSPACE", str(tmp_path))
    monkeypatch.setenv("AI_NOVEL_FAKE_LLM", "1")
    orch = NovelOrchestrator(tmp_path, _ScriptedLLM(INIT))
    pid = orch.init_project("cli checks")
    orch.confirm_project(pid)

    # Set short lock timeout so holding lock triggers locked exit cleanly
    (tmp_path / "scheduler_config.json").write_text(
        json.dumps({"lock_timeout_minutes": 0.001, "cooldown_minutes": 5, "timezone": "UTC"}),
        encoding="utf-8",
    )
    from ai_novel.cli import main

    lock = FileLock(str(tmp_path / ".scheduler.lock"))
    with lock:
        monkeypatch.setattr("sys.argv", ["ai-novel", "continue", pid])
        with pytest.raises(SystemExit) as exc:
            main()
    assert exc.value.code == 1
    captured = capsys.readouterr()
    assert "locked" in (captured.out + captured.err).lower()

    # maintain 1 selects first project directly without calling input()
    monkeypatch.setattr("builtins.input", lambda _p="": (_ for _ in ()).throw(AssertionError("should not prompt")))
    monkeypatch.setattr("sys.argv", ["ai-novel", "maintain", "1"])
    main()
    assert f"Running maintenance for: {pid}" in capsys.readouterr().out

    # delete --force does not interpret --force as project_id
    monkeypatch.setattr("builtins.input", lambda _p="": "q")
    monkeypatch.setattr("sys.argv", ["ai-novel", "delete", "--force"])
    main()
    assert "Project '--force' not found" not in capsys.readouterr().out
