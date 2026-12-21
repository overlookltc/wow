"""Former silent `except: pass` paths now log (review task 6)."""
import logging
from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient

from ai_novel.agents.nodes import make_n5_plot
from ai_novel.db.pg_pool import PGPool
from ai_novel.memory.l1_buffer import L1Buffer
from ai_novel.memory.l2_store import L2Store
from ai_novel.memory.l3_builder import L3Builder
from ai_novel.models import ChapterState
from ai_novel.orchestrator.app import NovelOrchestrator
from tests._pg_helpers import create_project


def test_empty_novels_list_returns_empty(pg_pool):
    from ai_novel.api.server import app
    resp = TestClient(app).get("/api/novels")
    assert resp.status_code == 200 and resp.json()["data"]["novels"] == []


def test_weighted_vote_failure_is_logged(pg_pool, caplog):
    orch = NovelOrchestrator(lambda p: "{}")
    choice = SimpleNamespace(choice_id="pc_x", project_id="p1")
    with patch.object(PGPool, "connection", side_effect=RuntimeError("db gone")), \
         caplog.at_level(logging.ERROR):
        assert orch._resolve_plot_choice(choice) == (False, None)
    assert any("weighted vote tally failed" in r.getMessage() for r in caplog.records)


def test_invalid_beat_sheet_fallback_is_logged(pg_pool, caplog):
    create_project("p1")
    l2 = L2Store("p1")
    l2.init_defaults("p1")
    n5 = make_n5_plot(lambda p: '{"estimated_word_count": "not a number"}', l2, L1Buffer("p1"), L3Builder("p1"))
    with caplog.at_level(logging.WARNING):
        out = n5(ChapterState(project_id="p1", chapter_seq=4))
    assert out["n5_beat_sheet"].chapter_id == "CH_004"  # default skeleton
    assert any("N5 beat sheet invalid" in r.getMessage() for r in caplog.records)
