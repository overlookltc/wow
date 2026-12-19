"""Observable regressions for leftover review defects."""
import json
import sqlite3
from pathlib import Path
from unittest.mock import patch

import pytest

from fastapi.testclient import TestClient

from ai_novel.db.schema import init_platform_db
from ai_novel.memory.data_lifecycle import DataLifecycle
from ai_novel.memory.l3_index import L3Index
from ai_novel.orchestrator.app import NovelOrchestrator
from ai_novel.user.store import UserStore


class ScriptedLLM:
    def __init__(self, responses=None):
        self.responses = list(responses or [])

    def invoke(self, prompt: str) -> str:
        return self.responses.pop(0) if self.responses else "{}"

    __call__ = invoke


INIT = [
    '{"genre": "fantasy", "title_candidates": ["T"], "logline": "L", "tropes": []}',
    '{"setting": "S"}',
    '{"arc": "A", "volume_structure": [{"volume": 1, "chapters": 10}], "seeds": []}',
    '{"protagonist": {"name": "P"}, "supporting": []}',
]


def _insert_legacy_user(workspace: Path) -> None:
    db = workspace / "platform.db"
    init_platform_db(db)
    conn = sqlite3.connect(db)
    conn.execute(
        "INSERT INTO users (user_id, openid, nickname, created_at, updated_at) "
        "VALUES ('legacy', 'legacy', '读者', '2026-12-01T00:00:00+00:00', '2026-12-01T00:00:00+00:00')"
    )
    conn.commit()
    conn.close()


def test_legacy_user_can_recover_a_token_and_write_progress(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("AI_NOVEL_WORKSPACE", str(tmp_path))
    monkeypatch.setenv("AI_NOVEL_FAKE_LLM", "1")
    _insert_legacy_user(tmp_path)
    from ai_novel.api.server import app
    client = TestClient(app)
    locked = client.post("/api/users/legacy/progress", json={"project_id": "p1", "chapter_seq": 1})
    assert locked.status_code == 401

    monkeypatch.setattr("sys.argv", ["ai-novel", "user", "get", "legacy"])
    from ai_novel.cli import main
    main()
    dumped = json.loads(capsys.readouterr().out)
    token = dumped["api_token"]
    assert token
    written = client.post(
        "/api/users/legacy/progress",
        json={"project_id": "p1", "chapter_seq": 1},
        headers={"X-User-Token": token},
    )
    assert written.status_code == 200
    assert UserStore(tmp_path).get_user("legacy").api_token == token


def test_run_cycle_exits_nonzero_when_a_manifest_is_corrupt(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("AI_NOVEL_WORKSPACE", str(tmp_path))
    monkeypatch.setenv("AI_NOVEL_FAKE_LLM", "1")
    llm = ScriptedLLM(INIT)
    orch = NovelOrchestrator(tmp_path, llm)
    pid = orch.init_project("cycle error")
    orch.confirm_project(pid)
    (tmp_path / pid / "manifest.json").write_text("{bad", encoding="utf-8")
    monkeypatch.setattr("ai_novel.cli._build_llm", lambda: ScriptedLLM())
    monkeypatch.setattr("sys.argv", ["ai-novel", "run-cycle"])
    from ai_novel.cli import main
    with pytest.raises(SystemExit) as exited:
        main()
    assert exited.value.code == 1
    captured = capsys.readouterr()
    assert "Error" in (captured.out + captured.err)


def test_status_exits_nonzero_when_a_manifest_is_corrupt(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("AI_NOVEL_WORKSPACE", str(tmp_path))
    monkeypatch.setenv("AI_NOVEL_FAKE_LLM", "1")
    llm = ScriptedLLM(INIT)
    orch = NovelOrchestrator(tmp_path, llm)
    pid = orch.init_project("cycle error")
    orch.confirm_project(pid)
    (tmp_path / pid / "manifest.json").write_text("{bad", encoding="utf-8")
    monkeypatch.setattr("sys.argv", ["ai-novel", "status"])
    from ai_novel.cli import main
    with pytest.raises(SystemExit) as exited:
        main()
    assert exited.value.code == 1
    captured = capsys.readouterr()
    assert "Error" in (captured.out + captured.err)
    assert "invalid manifest" in (captured.out + captured.err)


def test_status_succeeds_when_manifests_are_valid(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("AI_NOVEL_WORKSPACE", str(tmp_path))
    monkeypatch.setenv("AI_NOVEL_FAKE_LLM", "1")
    llm = ScriptedLLM(INIT)
    orch = NovelOrchestrator(tmp_path, llm)
    pid = orch.init_project("cycle error")
    orch.confirm_project(pid)
    monkeypatch.setattr("sys.argv", ["ai-novel", "status"])
    from ai_novel.cli import main
    main()
    captured = capsys.readouterr()
    assert "T" in captured.out
    assert "连载中" in captured.out
    assert "Error" not in captured.out


def test_archive_crash_keeps_the_previous_cold_file(tmp_path):
    life = DataLifecycle(tmp_path)
    archive = life.archive_dir / "Timeline_Engine_events_full.json"
    archive.write_text(json.dumps([{"chapter_id": "CH_000", "n": 0}]), encoding="utf-8")
    original = archive.read_text(encoding="utf-8")
    entries = [{"chapter_id": f"CH_{i:03d}", "n": i} for i in range(55)]

    def boom(src, dst):
        raise OSError("disk full")

    with patch("os.replace", boom):
        try:
            life.archive_if_needed("Timeline_Engine", "events", entries)
        except OSError:
            pass
    assert archive.read_text(encoding="utf-8") == original


def test_l3_docs_crash_keeps_the_previous_index(tmp_path):
    index = L3Index(tmp_path)
    index.add_document("prose", "CH_001", "old text")
    original = index.docs_path.read_text(encoding="utf-8")

    def boom(src, dst):
        raise OSError("disk full")

    with patch("os.replace", boom):
        try:
            index.add_document("prose", "CH_002", "new text")
        except OSError:
            pass
    assert index.docs_path.read_text(encoding="utf-8") == original
