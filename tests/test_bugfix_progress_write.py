"""Progress writes reject bad numbers and unknown users the same way reads do."""
from fastapi.testclient import TestClient

from ai_novel.api.server import app
from tests._pg_helpers import create_project


def _user(client: TestClient) -> tuple[str, dict[str, str]]:
    created = client.post("/api/users")
    assert created.status_code == 200
    data = created.json()["data"]
    return data["user_id"], {"X-User-Token": data["api_token"]}


def test_progress_write_rejects_chapter_and_percent_out_of_range(pg_pool):
    create_project("novel_a", progress={"current_chapter": 10})
    client = TestClient(app)
    user_id, headers = _user(client)
    url = f"/api/users/{user_id}/progress"

    negative_seq = client.post(url, json={"project_id": "novel_a", "chapter_seq": -1, "percent": 10}, headers=headers)
    assert negative_seq.status_code == 422

    below = client.post(url, json={"project_id": "novel_a", "chapter_seq": 1, "percent": -1}, headers=headers)
    assert below.status_code == 422

    above = client.post(url, json={"project_id": "novel_a", "chapter_seq": 1, "percent": 101}, headers=headers)
    assert above.status_code == 422

    lower_edge = client.post(url, json={"project_id": "novel_a", "chapter_seq": 0, "percent": 0}, headers=headers)
    assert lower_edge.status_code == 200
    upper_edge = client.post(url, json={"project_id": "novel_a", "chapter_seq": 1, "percent": 100}, headers=headers)
    assert upper_edge.status_code == 200


def test_unknown_user_progress_write_returns_404(pg_pool):
    response = TestClient(app).post(
        "/api/users/ghost/progress",
        json={"project_id": "novel_a", "chapter_seq": 1, "percent": 10},
    )
    assert response.status_code == 404


def test_progress_write_rejects_illegal_project_id(pg_pool):
    client = TestClient(app)
    user_id, headers = _user(client)
    response = client.post(
        f"/api/users/{user_id}/progress",
        json={"project_id": "a/b", "chapter_seq": 1, "percent": 10},
        headers=headers,
    )
    assert response.status_code == 400
