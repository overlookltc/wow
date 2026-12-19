"""Unknown readers cannot mint accounts by voting or saving progress."""
import os
import sqlite3
import sys
from pathlib import Path

from fastapi.testclient import TestClient

from ai_novel.api.server import app
from ai_novel.interact.models import PlotOption
from ai_novel.interact.service import InteractService
from ai_novel.models import ProjectManifest
from datetime import datetime, timezone


def _workspace() -> Path:
    return Path(os.environ["AI_NOVEL_WORKSPACE"])


def _user_exists(user_id: str) -> bool:
    db = _workspace() / "platform.db"
    if not db.exists():
        return False
    conn = sqlite3.connect(db)
    try:
        row = conn.execute("SELECT 1 FROM users WHERE user_id = ?", (user_id,)).fetchone()
    finally:
        conn.close()
    return row is not None


def _novel_with_choice() -> str:
    workspace = _workspace()
    project = workspace / "novel_a"
    project.mkdir(parents=True, exist_ok=True)
    manifest = ProjectManifest(
        project_id="novel_a",
        status="serializing",
        title="夜航",
        genre="奇幻",
        created_at=datetime(2026, 12, 1, tzinfo=timezone.utc),
        progress={"current_chapter": 3},
    )
    (project / "manifest.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    choice = InteractService(project).create_plot_choice(
        "novel_a",
        1,
        "第一章",
        "去还是留？",
        "",
        [
            PlotOption(option_id="opt_a", label="一", title="留下", description="", hint="守"),
            PlotOption(option_id="opt_b", label="二", title="离开", description="", hint="走"),
        ],
    )
    return choice.choice_id


def test_unknown_user_cannot_vote_or_save_progress():
    choice_id = _novel_with_choice()
    client = TestClient(app)

    vote = client.post(
        f"/api/choices/{choice_id}/vote",
        json={"user_id": "ghost", "option_id": "opt_a"},
    )
    progress = client.post(
        "/api/users/ghost/progress",
        json={"project_id": "novel_a", "chapter_seq": 1},
    )

    assert vote.status_code >= 400
    assert progress.status_code >= 400
    assert _user_exists("ghost") is False


def test_created_user_can_vote_and_save_progress():
    choice_id = _novel_with_choice()
    client = TestClient(app)
    created = client.post("/api/users")
    assert created.status_code == 200
    user_id = created.json()["data"]["user_id"]

    token = created.json()["data"]["api_token"]
    headers = {"X-User-Token": token}
    progress = client.post(
        f"/api/users/{user_id}/progress",
        json={"project_id": "novel_a", "chapter_seq": 3, "chapter_title": "三", "percent": 12},
        headers=headers,
    )
    vote = client.post(
        f"/api/choices/{choice_id}/vote",
        json={"user_id": user_id, "option_id": "opt_a"},
        headers=headers,
    )
    assert progress.status_code == 200
    assert vote.status_code == 200
    assert _user_exists(user_id) is True


def test_unknown_user_progress_and_interactions_are_404():
    client = TestClient(app)
    assert client.get("/api/users/ghost/progress/novel_a").status_code == 404
    assert client.get("/api/users/ghost/interactions").status_code == 404


def test_cors_allows_localhost_only():
    client = TestClient(app)
    evil = client.get("/health", headers={"Origin": "http://evil.example"})
    local = client.get("/health", headers={"Origin": "http://127.0.0.1:5173"})
    assert evil.headers.get("access-control-allow-origin") != "*"
    assert "access-control-allow-origin" not in evil.headers
    assert local.headers.get("access-control-allow-origin") == "http://127.0.0.1:5173"


def test_serve_defaults_to_loopback_and_host_overrides(monkeypatch):
    captured: list[str] = []

    def fake_run(*_args, **kwargs):
        captured.append(kwargs["host"])

    monkeypatch.setattr("uvicorn.run", fake_run)
    from ai_novel.cli import main

    monkeypatch.setattr(sys, "argv", ["ai-novel", "serve"])
    main()
    monkeypatch.setattr(sys, "argv", ["ai-novel", "serve", "--host", "0.0.0.0"])
    main()
    assert captured == ["127.0.0.1", "0.0.0.0"]
