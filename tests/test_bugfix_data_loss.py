"""Regressions for the five ways a later run destroys or skips published work."""
import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from ai_novel.db.queue_repo import QueueRepository
from ai_novel.memory.l2_store import L2Store
from ai_novel.models import ProjectManifest
from ai_novel.orchestrator.app import NovelOrchestrator, ProjectAlreadyExists
from ai_novel.orchestrator.scheduler import TimeSlottedScheduler


class FakeLLM:
    def __init__(self, responses: list[str] | None = None):
        self.responses = responses or []
        self.calls = 0

    def invoke(self, prompt: str) -> str:
        self.calls += 1
        if self.calls <= len(self.responses):
            return self.responses[self.calls - 1]
        return "{}"

    def __call__(self, prompt: str) -> str:
        return self.invoke(prompt)


def _manifest(project_id: str, **kwargs) -> ProjectManifest:
    data = dict(
        project_id=project_id,
        status="serializing",
        title="旧题",
        genre="奇幻",
        created_at=datetime(2026, 6, 1, tzinfo=timezone.utc),
        schedule={
            "frequency_hours": 24,
            "preferred_time_window": None,
            "max_chapters_per_day": 1,
        },
        progress={"current_chapter": 5, "total_published_words": 1000},
    )
    data.update(kwargs)
    return ProjectManifest(**data)


def _write_project(root: Path, manifest: ProjectManifest) -> Path:
    project = root / manifest.project_id
    project.mkdir()
    L2Store(project).init_defaults(manifest.project_id)
    (project / "manifest.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    return project


def test_reinit_keeps_existing_progress_and_world(tmp_path):
    project = _write_project(tmp_path, _manifest("kept_novel", progress={"current_chapter": 4}))
    world = project / "l2_nusg" / "World_Codex.json"
    world.write_text(world.read_text(encoding="utf-8").replace("{}", '{"setting": "雨城"}', 1), encoding="utf-8")

    with pytest.raises(ProjectAlreadyExists):
        NovelOrchestrator(tmp_path, llm=FakeLLM()).init_project("kept_novel")

    saved = ProjectManifest.model_validate_json((project / "manifest.json").read_text(encoding="utf-8"))
    assert saved.progress["current_chapter"] == 4
    assert "雨城" in world.read_text(encoding="utf-8")


def test_config_keeps_progress_committed_after_the_manifest_was_read(tmp_path, monkeypatch):
    project = _write_project(tmp_path, _manifest("novel_a"))
    original = Path.read_text
    bumped = {"done": False}

    def wrapped(self, *args, **kwargs):
        text = original(self, *args, **kwargs)
        if self.name == "manifest.json" and not bumped["done"]:
            bumped["done"] = True
            data = json.loads(text)
            data["progress"]["current_chapter"] = 6
            self.write_text(json.dumps(data), encoding="utf-8")
        return text

    monkeypatch.setattr(Path, "read_text", wrapped)
    result = NovelOrchestrator(tmp_path, llm=None).config_project("novel_a", title="新题")
    saved = ProjectManifest.model_validate_json(original(project / "manifest.json", encoding="utf-8"))

    assert result["status"] == "configured"
    assert saved.title == "新题"
    assert saved.progress["current_chapter"] == 6


def test_cycle_accounts_for_a_committed_chapter_before_writing_another(tmp_path):
    manifest = _manifest("novel_a", progress={"current_chapter": 1, "total_published_words": 100})
    project = _write_project(tmp_path, manifest)
    chapters = project / "chapters"
    chapters.mkdir()
    (chapters / "CH_001.md").write_text("already published", encoding="utf-8")
    QueueRepository(project / "novel.db").upsert("novel_a", datetime(2026, 6, 1, tzinfo=timezone.utc))
    llm = FakeLLM(["should not generate"])

    result = NovelOrchestrator(tmp_path, llm).run_single_cycle()

    assert result["status"] in {"reconciled", "daily_done"}
    assert llm.calls == 0
    assert not (chapters / "CH_002.md").exists()
    assert (chapters / "CH_001.md").read_text(encoding="utf-8") == "already published"
    assert QueueRepository(project / "novel.db").get_chapters_today("novel_a") == 1


def test_daily_cap_uses_the_scheduler_timezone(tmp_path, monkeypatch):
    """17:30 in Los Angeles is already the next UTC date. The local day still counts."""
    project = _write_project(tmp_path, _manifest("novel_a", progress={"current_chapter": 1}))
    repo = QueueRepository(project / "novel.db")
    repo.upsert("novel_a", datetime(2026, 6, 15, tzinfo=timezone.utc))
    from ai_novel.db.connection import DBManager

    with DBManager.transaction(repo.db_path) as conn:
        conn.execute(
            "UPDATE publishing_queue SET chapters_today = 1, today_date = ? WHERE project_id = ?",
            ("2026-06-15", "novel_a"),
        )

    class Frozen(datetime):
        @classmethod
        def now(cls, tz=None):
            moment = datetime(2026, 6, 16, 0, 30, tzinfo=timezone.utc)
            return moment if tz is None else moment.astimezone(tz)

    monkeypatch.setattr("ai_novel.orchestrator.scheduler.datetime", Frozen)
    sched = TimeSlottedScheduler(tmp_path)
    manifest = ProjectManifest.model_validate_json((project / "manifest.json").read_text(encoding="utf-8"))

    assert sched.is_project_daily_complete(manifest) is True


_PASS = [
    '{"branch_type": "conservative"}',
    '{"chapter_id": "CH_001", "structural_role": "setup", "atomic_beats": [], "state_deltas": {}, "estimated_word_count": 2000}',
    '{"consistency_score": 9}',
    '{"scenes": []}',
    "Recovered prose.",
    '{"verdict": "Pass", "scores": {"logic_consistency": 8, "plot_progression": 8, "pacing_hook": 7, "information_density": 7, "thematic_alignment": 8}}',
    '{"scores": {"thematic_resonance": 7, "originality": 7, "aesthetic_texture": 7, "cultural_relevance": 7, "character_arc_depth": 7, "prose_quality": 7}, "overall_verdict": "Pass"}',
]


def test_successful_chapter_after_suspension_can_be_committed(tmp_path):
    llm = FakeLLM(["{}"] * 4 + _PASS)
    orch = NovelOrchestrator(tmp_path, llm)
    pid = orch.init_project("suspended novel")
    orch.confirm_project(pid, preferred_time_window="02:00-06:00", max_chapters_per_day=2)
    project = tmp_path / pid
    manifest = ProjectManifest.model_validate_json((project / "manifest.json").read_text(encoding="utf-8"))
    manifest.status = "suspended"
    (project / "manifest.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")

    result = orch.run_chapter_for_project(pid, 1)
    manifest = ProjectManifest.model_validate_json((project / "manifest.json").read_text(encoding="utf-8"))
    if manifest.status == "serializing":
        orch.final_commit(pid, result)

    saved = ProjectManifest.model_validate_json((project / "manifest.json").read_text(encoding="utf-8"))
    assert saved.status == "serializing"
    assert saved.schedule["preferred_time_window"] == "02:00-06:00"
    assert saved.schedule["max_chapters_per_day"] == 2
    assert (project / "chapters" / "CH_001.md").exists()
