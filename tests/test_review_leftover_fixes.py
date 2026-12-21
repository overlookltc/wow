"""Observable regressions for leftover review defects (PG-backed)."""
import json

import pytest
from fastapi.testclient import TestClient

from ai_novel.api.server import app
from ai_novel.memory.data_lifecycle import DataLifecycle
from ai_novel.memory.l3_index import L3Index
from ai_novel.orchestrator.app import NovelOrchestrator
from ai_novel.user.store import UserStore
from tests._pg_helpers import create_project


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


def test_legacy_user_can_recover_a_token_and_write_progress(pg_pool, monkeypatch, capsys):
    create_project("p1", progress={"current_chapter": 5})
    with pg_pool.transaction() as conn:
        conn.execute(
            "INSERT INTO users (user_id, nickname, api_token) VALUES ('legacy', '读者', '')"
        )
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
    assert UserStore().get_user("legacy").api_token == token


def test_status_succeeds_when_projects_are_valid(pg_pool, monkeypatch, capsys):
    llm = ScriptedLLM(INIT)
    orch = NovelOrchestrator(llm)
    pid = orch.init_project("cycle error")
    orch.confirm_project(pid)
    monkeypatch.setattr("sys.argv", ["ai-novel", "status"])
    from ai_novel.cli import main
    main()
    captured = capsys.readouterr()
    assert "T" in captured.out
    assert "serializing" in captured.out
    assert "Error" not in captured.out


def test_archive_write_is_atomic_in_pg(pg_pool):
    create_project("p_arch")
    life = DataLifecycle("p_arch")
    initial = [{"chapter_id": f"CH_{i:03d}", "n": i} for i in range(55)]
    life.archive_if_needed("Timeline_Engine", "events", initial)
    before = life.get_full_archive("Timeline_Engine", "events")
    assert len(before) == 5

    # Invalid non-dict entry or DB error must leave previous cold rows intact.
    with pytest.raises(Exception):
        with pg_pool.transaction() as conn:
            conn.execute(
                "INSERT INTO l2_archives (project_id, module_name, array_field, entries) "
                "VALUES ('missing_proj', 'Timeline_Engine', 'events', '[]'::jsonb)"
            )
    assert life.get_full_archive("Timeline_Engine", "events") == before


def test_l3_index_transaction_rollback_preserves_previous_docs(pg_pool):
    create_project("p_l3")
    index = L3Index("p_l3")
    index.add_document("prose", "CH_001", "old text")

    with pytest.raises(RuntimeError):
        with pg_pool.transaction() as conn:
            index.add_document("prose", "CH_002", "new text", conn=conn)
            raise RuntimeError("disk full")

    assert [d["doc_id"] for d in index.search("prose", "old")] == ["CH_001"]
    assert index.search("prose", "new") == []
