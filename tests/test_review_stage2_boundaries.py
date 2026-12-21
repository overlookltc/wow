"""Stage 2 regression tests (PG-backed): path validation, auth tokens, progress bounds, mock script."""
from __future__ import annotations

import asyncio
import os
import subprocess
import sys
from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient

from ai_novel.api.server import app
from ai_novel.interact.service import InteractService
from ai_novel.models import BeatSheet, ChapterState
from ai_novel.orchestrator.app import NovelOrchestrator
from ai_novel.utils import validate_path_segment
from tests._pg_helpers import create_chapter, create_project


def test_validate_path_segment_rejects_unsafe_and_overlong_names():
    for bad in ("", ".", "..", "a/b", "a\\b", "a\x00b", "é" * 65, "中" * 43):
        with pytest.raises(ValueError):
            validate_path_segment(bad, field_name="project_id")

    assert validate_path_segment("a" * 128, field_name="project_id") == "a" * 128
    assert validate_path_segment("中" * 42, field_name="project_id") == "中" * 42


def test_auto_create_interactions_uses_own_project_schedule(pg_pool):
    create_project(
        "own_project",
        current_chapter_unused=None,
        schedule={"frequency_hours": 12, "preferred_time_window": None, "max_chapters_per_day": 1},
        progress={"current_chapter": 1},
    ) if False else create_project(
        "own_project",
        schedule={"frequency_hours": 12, "preferred_time_window": None, "max_chapters_per_day": 1},
        progress={"current_chapter": 1},
    )
    create_project(
        "other_project",
        schedule={"frequency_hours": 168, "preferred_time_window": None, "max_chapters_per_day": 1},
        progress={"current_chapter": 1},
    )
    orch = NovelOrchestrator(llm=lambda _p: "{}")
    beat = BeatSheet(
        chapter_id="CH_001",
        chapter_title="Ch1",
        structural_role="SETUP",
        has_plot_choice=True,
        plot_choice={"question": "Q?", "option_a": "A", "option_b": "B"},
    )
    state = ChapterState(project_id="own_project", chapter_seq=1, n5_beat_sheet=beat)
    before = datetime.now(timezone.utc)
    orch._auto_create_interactions("own_project", 1, state)
    choices = InteractService().list_plot_choices("own_project")
    assert len(choices) == 1
    deadline = choices[0].deadline
    if deadline.tzinfo is None:
        deadline = deadline.replace(tzinfo=timezone.utc)
    delta_hours = (deadline - before).total_seconds() / 3600.0
    assert 6.0 <= delta_hours <= 20.0


def _raw_asgi_get(path: str, token_bytes: bytes) -> tuple[int | None, Exception | None]:
    status_code: int | None = None
    caught: Exception | None = None
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": b"",
        "headers": [
            (b"host", b"testserver"),
            (b"x-user-token", token_bytes),
        ],
        "client": ("127.0.0.1", 12345),
        "server": ("testserver", 80),
    }

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message):
        nonlocal status_code
        if message["type"] == "http.response.start":
            status_code = message["status"]

    async def run():
        nonlocal caught
        try:
            await app(scope, receive, send)
        except Exception as exc:
            caught = exc

    asyncio.run(run())
    return status_code, caught


def test_non_ascii_token_returns_401_for_equal_and_unequal_lengths(pg_pool):
    client = TestClient(app)
    created = client.post("/api/users").json()["data"]
    uid = created["user_id"]
    token_len = len(created["api_token"])

    for token_bytes in (b"\xe9" * token_len, b"\xe9" * max(1, token_len - 5), b"\xe9" * (token_len + 7)):
        status_code, caught = _raw_asgi_get(f"/api/users/{uid}/interactions", token_bytes)
        assert caught is None, caught
        assert status_code == 401


def test_overlong_project_id_returns_400_not_500(pg_pool):
    long_id = "a" * 256
    client = TestClient(app, raise_server_exceptions=True)
    created = client.post("/api/users").json()["data"]
    uid = created["user_id"]
    headers = {"X-User-Token": created["api_token"]}

    assert client.get(f"/api/novels/{long_id}/profile").status_code == 400
    assert client.get(f"/api/novels/{long_id}/chapters").status_code == 400
    assert client.get(f"/api/novels/{long_id}/stats").status_code == 400
    assert client.get(f"/api/novels/{long_id}/polls/current").status_code == 400
    assert client.post(
        f"/api/users/{uid}/progress",
        headers=headers,
        json={"project_id": long_id, "chapter_seq": 0, "percent": 0},
    ).status_code == 400
    assert client.get(f"/api/users/{uid}/progress/{long_id}", headers=headers).status_code == 400
    assert client.get(f"/api/novels/{'a' * 128}/profile").status_code == 404


def test_chapter_routes_gate_by_published_status_and_current_chapter(pg_pool):
    create_project("novel", progress={"current_chapter": 2})
    create_chapter("novel", seq=1, title="One", content="Body one", status="published")
    create_chapter("novel", seq=2, title="Two", content="Body two", status="published")
    create_chapter("novel", seq=3, title="Three", content="Body three", status="draft")

    client = TestClient(app, raise_server_exceptions=True)
    listed = client.get("/api/novels/novel/chapters")
    assert listed.status_code == 200
    items = listed.json()["data"]["chapters"]
    assert [c["seq"] for c in items] == [1, 2]
    assert [c["chapter_id"] for c in items] == ["CH_001", "CH_002"]

    latest = client.get("/api/novels/novel/chapters/latest")
    assert latest.status_code == 200
    assert latest.json()["data"]["seq"] == 2
    assert latest.json()["data"]["body"] == "Body two"

    one = client.get("/api/novels/novel/chapters/1")
    assert one.status_code == 200
    assert one.json()["data"]["chapter_id"] == items[0]["chapter_id"]
    assert one.json()["data"]["body"] == "Body one"

    assert client.get("/api/novels/novel/chapters/3").status_code == 404
    assert client.get("/api/novels/novel/chapters/4").status_code == 404


def test_progress_chapter_seq_upper_bound_returns_422(pg_pool):
    client = TestClient(app, raise_server_exceptions=True)
    created = client.post("/api/users").json()["data"]
    uid = created["user_id"]
    headers = {"X-User-Token": created["api_token"]}
    url = f"/api/users/{uid}/progress"

    for bad_seq in (2**63, 1_000_001, -1):
        resp = client.post(
            url,
            headers=headers,
            json={"project_id": "any_proj", "chapter_seq": bad_seq, "percent": 0},
        )
        assert resp.status_code == 422, (bad_seq, resp.status_code, resp.text)

    create_project("book", progress={"current_chapter": 1})
    ahead = client.post(
        url,
        headers=headers,
        json={"project_id": "book", "chapter_seq": 2, "percent": 0},
    )
    assert ahead.status_code == 400
    assert "exceeds published chapters" in ahead.json()["detail"]


def test_create_mock_interactions_rejects_missing_and_creates_for_valid_project(pg_pool, pg_test_url):
    from pathlib import Path
    repo_root = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env["DATABASE_URL"] = pg_test_url
    env["DEEPSEEK_API_KEY"] = ""
    env.pop("AI_NOVEL_FAKE_LLM", None)

    missing = subprocess.run(
        [sys.executable, str(repo_root / "scripts" / "create_mock_interactions.py"), "nonexistent_proj"],
        cwd=str(repo_root), env=env, capture_output=True, text=True, timeout=30,
    )
    assert missing.returncode == 1
    assert "Error" in (missing.stdout + missing.stderr)

    create_project("valid_proj")
    ok = subprocess.run(
        [sys.executable, str(repo_root / "scripts" / "create_mock_interactions.py"), "valid_proj"],
        cwd=str(repo_root), env=env, capture_output=True, text=True, timeout=30,
    )
    assert ok.returncode == 0, ok.stdout + ok.stderr
    assert "Created mock plot choice" in ok.stdout
    assert "Created mock character poll" in ok.stdout
