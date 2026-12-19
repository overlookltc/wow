"""Omitting the time window keeps the one already on the manifest."""
from datetime import datetime, timezone

from ai_novel.models import ProjectManifest
from ai_novel.orchestrator.app import NovelOrchestrator


def test_config_title_keeps_preferred_time_window(tmp_path):
    project = tmp_path / "novel_a"
    project.mkdir()
    manifest = ProjectManifest(
        project_id="novel_a",
        status="serializing",
        title="旧题",
        genre="奇幻",
        created_at=datetime.now(timezone.utc),
        schedule={
            "frequency_hours": 24,
            "preferred_time_window": "02:00-06:00",
            "max_chapters_per_day": 1,
        },
    )
    (project / "manifest.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")

    result = NovelOrchestrator(tmp_path, llm=None).config_project("novel_a", title="新题")
    saved = ProjectManifest.model_validate_json((project / "manifest.json").read_text(encoding="utf-8"))

    assert result["status"] == "configured"
    assert saved.title == "新题"
    assert saved.schedule["preferred_time_window"] == "02:00-06:00"
