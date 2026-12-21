"""Scheduler windows and Monday polls follow the configured timezone."""
import json
from datetime import datetime, timezone
from unittest.mock import patch
from zoneinfo import ZoneInfo

from ai_novel.interact.models import CharacterCandidate
from ai_novel.interact.service import InteractService
from ai_novel.models import ProjectManifest
from ai_novel.orchestrator.app import NovelOrchestrator
from ai_novel.orchestrator.scheduler import TimeSlottedScheduler

LONDON = ZoneInfo("Europe/London")


def _manifest(project_id: str, window: str) -> ProjectManifest:
    return ProjectManifest(
        project_id=project_id,
        status="serializing",
        title="夜航",
        genre="奇幻",
        created_at=datetime(2026, 12, 1, tzinfo=timezone.utc),
        schedule={
            "frequency_hours": 24,
            "preferred_time_window": window,
            "max_chapters_per_day": 1,
        },
    )


def test_london_window_closed_at_1030_utc_open_at_0230_utc(tmp_path):
    project = tmp_path / "novel_a"
    project.mkdir()
    (project / "manifest.json").write_text(
        _manifest("novel_a", "02:00-06:00").model_dump_json(indent=2),
        encoding="utf-8",
    )
    (tmp_path / "scheduler_config.json").write_text(
        json.dumps({"timezone": "Europe/London"}), encoding="utf-8",
    )
    sched = TimeSlottedScheduler(tmp_path)
    closed = datetime(2026, 12, 9, 10, 30, tzinfo=timezone.utc)
    opened = datetime(2026, 12, 9, 2, 30, tzinfo=timezone.utc)

    assert sched.find_active_project(closed) is None
    found = sched.find_active_project(opened)
    assert found is not None
    assert found[0].project_id == "novel_a"


def test_invalid_timezone_falls_back_to_los_angeles(tmp_path, caplog):
    project = tmp_path / "novel_a"
    project.mkdir()
    (project / "manifest.json").write_text(
        _manifest("novel_a", "02:00-06:00").model_dump_json(indent=2),
        encoding="utf-8",
    )
    (tmp_path / "scheduler_config.json").write_text(json.dumps({
        "cooldown_minutes": 5,
        "timezone": "Not/AZone",
        "lock_timeout_minutes": 30,
        "default_window_hours": 4,
    }), encoding="utf-8")

    sched = TimeSlottedScheduler(tmp_path)
    closed = datetime(2026, 12, 9, 2, 30, tzinfo=timezone.utc)
    with caplog.at_level("WARNING"):
        found = sched.find_active_project(closed)
    assert found is None
    assert any("America/Los_Angeles" in record.message for record in caplog.records)


def test_monday_poll_uses_configured_timezone(tmp_path):
    project = tmp_path / "novel_a"
    (project / "l2_nusg").mkdir(parents=True)
    (project / "manifest.json").write_text(
        _manifest("novel_a", "02:00-06:00").model_dump_json(indent=2),
        encoding="utf-8",
    )
    (project / "l2_nusg" / "Psycho_Matrix.json").write_text(json.dumps({
        "ams_version": "1.0",
        "agent_id": "character-psychologist",
        "module_name": "Psycho_Matrix",
        "module_type": "L2_GLOBAL_STATE",
        "updated_by": "init",
        "payload": {"protagonist": {"name": "叶凡", "role": "主角"}, "supporting": []},
    }, ensure_ascii=False), encoding="utf-8")
    InteractService(project).create_character_poll(
        "novel_a",
        "old-week",
        "旧投票",
        [CharacterCandidate(candidate_id="c1", name="叶凡", role="主角", quote="")],
    )

    (tmp_path / "scheduler_config.json").write_text(json.dumps({
        "timezone": "Europe/London",
    }), encoding="utf-8")
    # Monday 00:30 UTC is Monday 00:30 in Europe/London (still Sunday 16:30 in America/Los_Angeles).
    instant = datetime(2026, 12, 7, 0, 30, tzinfo=timezone.utc)

    class Fixed(datetime):
        @classmethod
        def now(cls, tz=None):
            if tz is None:
                return instant.replace(tzinfo=None)
            return instant.astimezone(tz)

    orch = NovelOrchestrator(tmp_path, llm=None)
    with patch("ai_novel.orchestrator.app.datetime", Fixed):
        orch._daily_maintenance()

    labels = {poll.week_label for poll in InteractService(project).list_character_polls("novel_a")}
    assert instant.astimezone(LONDON).strftime("%Y-W%W") in labels
