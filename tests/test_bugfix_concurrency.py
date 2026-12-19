"""Index updates lock, atomic writes use unique temps, and reads do not open transactions."""
import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from fastapi.testclient import TestClient

from ai_novel.api.server import app
from ai_novel.db.connection import DBManager
from ai_novel.db.schema import init_platform_db
from ai_novel.interact import index
from ai_novel.models import ProjectManifest
from ai_novel.orchestrator.app import NovelOrchestrator
from ai_novel.utils import atomic_write_json


def test_interact_index_update_takes_a_file_lock(tmp_path, monkeypatch):
    monkeypatch.setenv("AI_NOVEL_WORKSPACE", str(tmp_path))
    index.register_choice("choice_1", "novel_a")
    index.register_poll("poll_1", "novel_a")
    assert index.get_choice_project("choice_1") == "novel_a"
    assert index.get_poll_project("poll_1") == "novel_a"
    assert (tmp_path / ".interact_index.json.lock").exists()


def test_atomic_write_json_uses_a_unique_temp_name(tmp_path, monkeypatch):
    seen: list[Path] = []
    real_replace = os.replace

    def capture(src, dst):
        seen.append(Path(src))
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", capture)
    target = tmp_path / "chapter.json"
    atomic_write_json(target, {"n": 1})
    atomic_write_json(target, {"n": 2})

    assert [path.parent for path in seen] == [tmp_path, tmp_path]
    assert seen[0].name != seen[1].name
    assert target.with_suffix(".tmp") not in seen
    assert json.loads(target.read_text(encoding="utf-8")) == {"n": 2}


def test_new_connections_set_busy_timeout(tmp_path):
    DBManager.close_all()
    conn = DBManager.get(tmp_path / "fresh.db")
    timeout = conn.execute("PRAGMA busy_timeout").fetchone()[0]
    assert timeout > 0


def test_reader_counts_do_not_open_write_transactions(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"
    project = workspace / "novel_a"
    project.mkdir(parents=True)
    manifest = ProjectManifest(
        project_id="novel_a",
        status="serializing",
        title="夜航",
        genre="奇幻",
        created_at=datetime(2026, 12, 1, tzinfo=timezone.utc),
        progress={"current_chapter": 2, "total_published_words": 100},
    )
    (project / "manifest.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    db_path = workspace / "platform.db"
    init_platform_db(db_path)
    conn = sqlite3.connect(db_path)
    conn.execute(
        "INSERT INTO users (user_id, openid, nickname, created_at, updated_at) VALUES ('u1', 'u1', '读者', 't', 't')"
    )
    conn.execute(
        "INSERT INTO reading_progress (user_id, project_id, chapter_seq) VALUES ('u1', 'novel_a', 4)"
    )
    conn.commit()
    conn.close()
    DBManager.close_all()
    monkeypatch.setenv("AI_NOVEL_WORKSPACE", str(workspace))

    opened: list[str] = []
    real = DBManager.transaction.__func__

    def spy(cls, path):
        opened.append(Path(path).name)
        return real(cls, path)

    monkeypatch.setattr(DBManager, "transaction", classmethod(spy))
    body = TestClient(app).get("/api/novels/novel_a/stats").json()
    ranking = TestClient(app).get("/api/battle-ranking").json()
    assert body["data"]["total_readers"] == 1
    assert opened == []
    assert ranking["code"] == 0


class _Choice:
    def __init__(self, choice_id: str, project_id: str):
        self.choice_id = choice_id
        self.project_id = project_id


def test_weighted_vote_loads_progress_in_one_query(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    db_path = workspace / "platform.db"
    init_platform_db(db_path)
    conn = sqlite3.connect(db_path)
    for user_id, chapter in (("u1", 10), ("u2", 10)):
        conn.execute(
            "INSERT INTO users (user_id, openid, nickname, created_at, updated_at) VALUES (?, ?, ?, 't', 't')",
            (user_id, user_id, user_id),
        )
        conn.execute(
            "INSERT INTO reading_progress (user_id, project_id, chapter_seq) VALUES (?, 'novel_a', ?)",
            (user_id, chapter),
        )
        conn.execute(
            "INSERT INTO plot_votes (user_id, choice_id, option_id, project_id) VALUES (?, 'choice_1', 'opt_b', 'novel_a')",
            (user_id,),
        )
    conn.commit()
    conn.close()
    DBManager.close_all()

    gets: list[str] = []
    real = DBManager.get.__func__

    def spy(cls, path):
        gets.append(Path(path).name)
        return real(cls, path)

    monkeypatch.setattr(DBManager, "get", classmethod(spy))
    effective, winner = NovelOrchestrator(workspace, llm=None)._resolve_plot_choice(_Choice("choice_1", "novel_a"))
    assert gets.count("platform.db") == 1
    assert (effective, winner) == (False, None)
