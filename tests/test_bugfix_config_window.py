"""Omitting the time window keeps the one already stored in PostgreSQL."""
from ai_novel.db.project_repo import ProjectRepository
from ai_novel.orchestrator.app import NovelOrchestrator
from tests._pg_helpers import create_project


def test_config_title_keeps_preferred_time_window(pg_pool):
    create_project(
        "novel_a",
        status="serializing",
        title="旧题",
        genre="奇幻",
        schedule={
            "frequency_hours": 24,
            "preferred_time_window": "02:00-06:00",
            "max_chapters_per_day": 1,
        },
    )

    result = NovelOrchestrator(llm=None).config_project("novel_a", title="新题")
    saved = ProjectRepository().get("novel_a")

    assert result["status"] == "configured"
    assert saved is not None
    assert saved.title == "新题"
    assert saved.schedule["preferred_time_window"] == "02:00-06:00"
