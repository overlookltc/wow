"""Chapter lists sort by number, and a novel with no chapters is an empty list."""
from fastapi.testclient import TestClient

from ai_novel.api.server import app
from tests._pg_helpers import create_chapter, create_project


def test_chapters_past_999_sort_by_chapter_number(pg_pool):
    create_project("long_novel", progress={"current_chapter": 1000})
    for seq in (101, 1000, 99):
        create_chapter("long_novel", seq=seq, title=f"CH_{seq:03d}", content=f"CH_{seq:03d}")

    response = TestClient(app).get("/api/novels/long_novel/chapters")

    assert response.status_code == 200
    assert [chapter["seq"] for chapter in response.json()["data"]["chapters"]] == [99, 101, 1000]


def test_novel_with_no_chapters_returns_empty_list_and_missing_novel_stays_404(pg_pool):
    create_project("empty_novel")
    client = TestClient(app)

    empty = client.get("/api/novels/empty_novel/chapters")
    missing = client.get("/api/novels/missing_novel/chapters")

    assert empty.status_code == 200
    assert empty.json()["data"]["chapters"] == []
    assert missing.status_code == 404
