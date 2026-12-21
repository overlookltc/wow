"""Chapter lists sort by number, and a novel with no chapters is an empty list."""
import json
import os
from pathlib import Path

from fastapi.testclient import TestClient

from ai_novel.api.server import app


def _workspace() -> Path:
    return Path(os.environ["AI_NOVEL_WORKSPACE"])


def _write_manifest(project_id: str, current_chapter: int = 0) -> None:
    project = _workspace() / project_id
    project.mkdir(parents=True)
    (project / "manifest.json").write_text(
        json.dumps({
            "project_id": project_id,
            "progress": {"current_chapter": current_chapter},
        }),
        encoding="utf-8",
    )


def test_chapters_past_999_sort_by_chapter_number():
    _write_manifest("long_novel", current_chapter=1000)
    chapters = _workspace() / "long_novel" / "chapters"
    chapters.mkdir()
    for stem in ("CH_101", "CH_1000", "CH_099"):
        (chapters / f"{stem}.md").write_text(f"---\ntitle: {stem}\n---\n{stem}\n", encoding="utf-8")

    response = TestClient(app).get("/api/novels/long_novel/chapters")

    assert response.status_code == 200
    assert [chapter["seq"] for chapter in response.json()["data"]["chapters"]] == [99, 101, 1000]


def test_novel_with_no_chapters_returns_empty_list_and_missing_novel_stays_404():
    _write_manifest("empty_novel")
    client = TestClient(app)

    empty = client.get("/api/novels/empty_novel/chapters")
    missing = client.get("/api/novels/missing_novel/chapters")

    assert empty.status_code == 200
    assert empty.json()["data"]["chapters"] == []
    assert missing.status_code == 404
