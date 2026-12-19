"""Former silent `except: pass` paths now log (review task 6)."""
import logging
from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient

from ai_novel.agents.nodes import make_n5_plot
from ai_novel.memory.l1_buffer import L1Buffer
from ai_novel.memory.l2_store import L2Store
from ai_novel.memory.l3_builder import L3Builder
from ai_novel.models import ChapterState
from ai_novel.orchestrator.app import NovelOrchestrator


def test_corrupt_manifest_is_skipped_with_warning(tmp_path, monkeypatch, caplog):
    monkeypatch.setenv("AI_NOVEL_WORKSPACE", str(tmp_path))
    (tmp_path / "broken").mkdir()
    (tmp_path / "broken" / "manifest.json").write_text("{not json", encoding="utf-8")
    from ai_novel.api.server import app
    with caplog.at_level(logging.WARNING):
        resp = TestClient(app).get("/api/novels")
    assert resp.status_code == 200 and resp.json()["data"]["novels"] == []
    assert any("invalid manifest" in r.getMessage() and "broken" in r.getMessage() for r in caplog.records)


def test_weighted_vote_failure_is_logged(tmp_path, caplog):
    orch = NovelOrchestrator(tmp_path, lambda p: "{}")
    choice = SimpleNamespace(choice_id="pc_x", project_id="p1")
    with patch("ai_novel.db.connection.DBManager.transaction", side_effect=RuntimeError("db gone")), \
         caplog.at_level(logging.ERROR):
        assert orch._resolve_plot_choice(choice) == (False, None)
    assert any("weighted vote tally failed" in r.getMessage() for r in caplog.records)


def test_invalid_beat_sheet_fallback_is_logged(tmp_path, caplog):
    l2 = L2Store(tmp_path)
    l2.init_defaults("p1")
    n5 = make_n5_plot(lambda p: '{"estimated_word_count": "not a number"}', l2, L1Buffer(tmp_path), L3Builder(tmp_path))
    with caplog.at_level(logging.WARNING):
        out = n5(ChapterState(project_id="p1", chapter_seq=4))
    assert out["n5_beat_sheet"].chapter_id == "CH_004"  # default skeleton
    assert any("N5 beat sheet invalid" in r.getMessage() for r in caplog.records)
