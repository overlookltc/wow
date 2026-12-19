"""Deleting a novel removes its platform rows, including JSON-backed interactions."""
import json
import os
import sqlite3
from datetime import datetime, timezone
from unittest.mock import patch

from ai_novel.cli import main
from ai_novel.db.connection import DBManager
from ai_novel.db.schema import init_platform_db
from ai_novel.models import ProjectManifest


def test_delete_clears_platform_rows_for_project(tmp_path, monkeypatch, capsys):
    workspace = tmp_path / "workspace"
    project = workspace / "novel_a"
    project.mkdir(parents=True)
    manifest = ProjectManifest(
        project_id="novel_a",
        status="serializing",
        title="夜航",
        genre="奇幻",
        created_at=datetime(2026, 12, 1, tzinfo=timezone.utc),
    )
    (project / "manifest.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    monkeypatch.setenv("AI_NOVEL_WORKSPACE", str(workspace))

    db_path = workspace / "platform.db"
    init_platform_db(db_path)
    conn = sqlite3.connect(db_path)
    conn.execute(
        "INSERT INTO users (user_id, openid, nickname, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
        ("u1", "u1", "读者", "2026-12-01T00:00:00+00:00", "2026-12-01T00:00:00+00:00"),
    )
    conn.execute(
        "INSERT INTO reading_progress (user_id, project_id, chapter_seq) VALUES (?, ?, ?)",
        ("u1", "novel_a", 3),
    )
    conn.execute(
        "INSERT INTO user_interactions (user_id, type, data) VALUES (?, ?, ?)",
        ("u1", "plot_choice", json.dumps({"project_id": "novel_a", "choice_id": "c1"})),
    )
    conn.execute(
        "INSERT INTO user_interactions (user_id, type, data) VALUES (?, ?, ?)",
        ("u1", "plot_choice", json.dumps({"project_id": "novel_b", "choice_id": "c2"})),
    )
    conn.execute(
        "INSERT INTO plot_votes (user_id, choice_id, option_id, project_id) VALUES (?, ?, ?, ?)",
        ("u1", "c1", "opt_a", "novel_a"),
    )
    conn.execute(
        "INSERT INTO character_votes (user_id, poll_id, candidate_id, project_id) VALUES (?, ?, ?, ?)",
        ("u1", "p1", "cand", "novel_a"),
    )
    conn.commit()
    conn.close()
    DBManager.close_all()

    with patch("sys.argv", ["ai-novel", "delete", "novel_a", "--force"]):
        main()
    output = capsys.readouterr().out
    assert "OperationalError" not in output

    conn = sqlite3.connect(db_path)
    try:
        assert conn.execute(
            "SELECT COUNT(*) FROM user_interactions WHERE json_extract(data, '$.project_id') = ?",
            ("novel_a",),
        ).fetchone()[0] == 0
        assert conn.execute(
            "SELECT COUNT(*) FROM user_interactions WHERE json_extract(data, '$.project_id') = ?",
            ("novel_b",),
        ).fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM plot_votes WHERE project_id = ?", ("novel_a",)).fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM character_votes WHERE project_id = ?", ("novel_a",)).fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM reading_progress WHERE project_id = ?", ("novel_a",)).fetchone()[0] == 0
    finally:
        conn.close()
