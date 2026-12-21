"""Reading progress whose chapter title was cut in the middle of an emoji."""
from __future__ import annotations

from fastapi.testclient import TestClient

from ai_novel.api.server import app
from ai_novel.orchestrator.app import NovelOrchestrator
from ai_novel.user.store import UserStore
from tests.test_pg_stage5_orchestrator import _make_sample_result, _seed_serializing_project


def test_title_cut_in_the_middle_of_an_emoji_is_saved_without_the_half(pg_pool):
    pid = _seed_serializing_project(pg_pool, "emoji")
    NovelOrchestrator(None).final_commit(pid, _make_sample_result(1))
    client = TestClient(app, raise_server_exceptions=False)
    user = client.post("/api/users").json()["data"]
    url, headers = f"/api/users/{user['user_id']}/progress", {"X-User-Token": user["api_token"], "Content-Type": "application/json"}
    body = '{"project_id": "%s", "chapter_seq": 1, "chapter_title": "Fog\\ud83d"}' % pid
    assert client.post(url, content=body, headers=headers).status_code == 200
    assert UserStore().get_progress(user["user_id"], pid).current_chapter_title == "Fog"
    assert client.post(url, content=body, headers={"Content-Type": "application/json"}).status_code in (401, 403)
