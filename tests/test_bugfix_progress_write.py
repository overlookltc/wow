"""Progress writes reject bad numbers and unknown users the same way reads do."""
from fastapi.testclient import TestClient

from ai_novel.api.server import app


def _user_id(client: TestClient) -> str:
    created = client.post("/api/users")
    assert created.status_code == 200
    return created.json()["data"]["user_id"]


def test_progress_write_rejects_chapter_and_percent_out_of_range():
    client = TestClient(app)
    user_id = _user_id(client)
    url = f"/api/users/{user_id}/progress"

    negative_seq = client.post(url, json={"project_id": "novel_a", "chapter_seq": -1, "percent": 10})
    assert negative_seq.status_code == 422

    below = client.post(url, json={"project_id": "novel_a", "chapter_seq": 1, "percent": -1})
    assert below.status_code == 422

    above = client.post(url, json={"project_id": "novel_a", "chapter_seq": 1, "percent": 101})
    assert above.status_code == 422

    lower_edge = client.post(url, json={"project_id": "novel_a", "chapter_seq": 0, "percent": 0})
    assert lower_edge.status_code == 200
    upper_edge = client.post(url, json={"project_id": "novel_a", "chapter_seq": 1, "percent": 100})
    assert upper_edge.status_code == 200


def test_unknown_user_progress_write_returns_404():
    response = TestClient(app).post(
        "/api/users/ghost/progress",
        json={"project_id": "novel_a", "chapter_seq": 1, "percent": 10},
    )
    assert response.status_code == 404


def test_progress_write_rejects_illegal_project_id():
    client = TestClient(app)
    response = client.post(
        f"/api/users/{_user_id(client)}/progress",
        json={"project_id": "a/b", "chapter_seq": 1, "percent": 10},
    )
    assert response.status_code == 400
