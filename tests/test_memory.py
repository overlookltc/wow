import json
from datetime import datetime, timezone

import pytest
from ai_novel.models import AMSDocument, ProjectManifest, ChapterState


def test_ams_document_defaults():
    doc = AMSDocument(agent_id="agent-1", module_name="Test", module_type="L2_GLOBAL_STATE", updated_by="test")
    assert doc.ams_version == "1.0"
    assert doc.data_freshness == "high"


def test_project_manifest():
    manifest = ProjectManifest(project_id="p1", status="init", title="Test", genre="sci-fi", created_at=datetime.now(timezone.utc))
    assert manifest.project_id == "p1"


def test_chapter_state_reject_count():
    state = ChapterState(project_id="p1", chapter_seq=1)
    assert state.reject_count == 0


import tempfile
from pathlib import Path
from ai_novel.memory.l2_store import L2Store
from ai_novel.memory.checkpoint import CheckpointManager

def test_l2_store_roundtrip():
    with tempfile.TemporaryDirectory() as tmp:
        store = L2Store(tmp)
        store.init_defaults("p1")
        assert "World_Codex" in store.list_modules()
        payload = store.read_payload("Genre_Engine")
        assert payload == {}


def test_l2_store_corruption_fails_closed():
    with tempfile.TemporaryDirectory() as tmp:
        store = L2Store(tmp)
        bad_path = store._path("World_Codex")
        bad_path.write_text("not json", encoding="utf-8")
        with pytest.raises(ValueError):
            store.read("World_Codex")
        with pytest.raises(ValueError):
            store.read_payload("World_Codex")
        assert bad_path.read_text(encoding="utf-8") == "not json"


def test_checkpoint_save_and_restore():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        store = L2Store(root)
        store.init_defaults("p1")
        cp = CheckpointManager(root)
        cp.save(1)
        # Modify L2
        from ai_novel.models import AMSDocument
        store.write(AMSDocument(agent_id="test", module_name="World_Codex", module_type="L2_GLOBAL_STATE", updated_by="test", payload={"x": 1}))
        assert store.read_payload("World_Codex") == {"x": 1}
        cp.restore(1)
        assert store.read_payload("World_Codex") == {}


from ai_novel.memory.l1_buffer import L1Buffer
from ai_novel.memory.l3_index import L3Index

def test_l1_buffer_beats():
    with tempfile.TemporaryDirectory() as tmp:
        buf = L1Buffer(tmp)
        buf.append_beat_sheet("CH_001", {"beats": []}, {"delta": 1})
        buf.append_beat_sheet("CH_002", {"beats": []}, {"delta": 2})
        recent = buf.get_recent_beat_sheets(limit=2)
        assert len(recent) == 2
        assert recent[-1]["chapter_id"] == "CH_002"


def test_l1_buffer_events():
    with tempfile.TemporaryDirectory() as tmp:
        buf = L1Buffer(tmp)
        buf.append_event("Event A")
        buf.append_event("Event B")
        buf.append_event("Event C")
        recent = buf.get_recent_events(limit=2)
        assert len(recent) == 2
        assert recent[-1] == "Event C"


def test_l1_buffer_prose():
    with tempfile.TemporaryDirectory() as tmp:
        buf = L1Buffer(tmp)
        buf.append_prose("CH_001", "It was a dark and stormy night.")
        buf.append_prose("CH_002", "The sun rose over the horizon.")
        recent = buf.get_recent_prose(limit=1)
        assert len(recent) == 1
        assert recent[-1]["chapter_id"] == "CH_002"


def test_l1_buffer_corruption_recovery():
    with tempfile.TemporaryDirectory() as tmp:
        buf = L1Buffer(tmp)
        buf._beats_path.write_text("not json", encoding="utf-8")
        try:
            buf.get_recent_beat_sheets()
        except json.JSONDecodeError:
            assert buf._beats_path.read_text(encoding="utf-8") == "not json"
        else:
            raise AssertionError("corrupt L1 JSON must not load as empty history")


def test_l3_index_search():
    with tempfile.TemporaryDirectory() as tmp:
        idx = L3Index(tmp)
        idx.add_document("prose_archive", "ch1", "The rain fell heavily on the neon streets.")
        results = idx.search("prose_archive", "rain", top_k=1)
        assert len(results) == 1
        assert results[0]["doc_id"] == "ch1"


def test_l3_index_search_scores_token_overlap_and_returns_no_miss_results():
    with tempfile.TemporaryDirectory() as tmp:
        idx = L3Index(tmp)
        idx.add_document("prose_archive", "ch1", "The rain revealed the clue.")
        idx.add_document("prose_archive", "ch2", "A temple in the rain.")
        idx.add_document("prose_archive", "ch3", "The sun shone brightly.")
        results = idx.search("prose_archive", "temple rain", top_k=2)
        assert len(results) == 2
        # ch2 matches both tokens, ch1 matches one token
        assert results[0]["doc_id"] == "ch2"
        assert results[1]["doc_id"] == "ch1"
        # non-overlapping query should return empty
        assert idx.search("prose_archive", "spaceship reactor", top_k=2) == []


def test_l3_index_search_returns_empty_for_non_overlapping_query():
    with tempfile.TemporaryDirectory() as tmp:
        idx = L3Index(tmp)
        idx.add_document("prose_archive", "ch1", "The temple bell rang.")
        idx.add_document("prose_archive", "ch2", "Forest moss grew thick.")
        assert idx.search("prose_archive", "spaceship reactor", top_k=2) == []


def test_l3_index_search_breaks_score_ties_by_recency():
    with tempfile.TemporaryDirectory() as tmp:
        idx = L3Index(tmp)
        idx.add_document("prose_archive", "ch1", "The temple bell rang in the rain.")
        idx.add_document("prose_archive", "ch2", "Forest rain fell on the temple.")
        results = idx.search("prose_archive", "temple rain", top_k=2)
        assert len(results) == 2
        # Both docs match both tokens (score 2), but ch2 is newer and should rank first
        assert results[0]["doc_id"] == "ch2"
        assert results[1]["doc_id"] == "ch1"


def test_l3_index_search_survives_new_instance():
    with tempfile.TemporaryDirectory() as tmp:
        idx1 = L3Index(tmp)
        idx1.add_document("prose_archive", "ch1", "hero meets dragon")

        idx2 = L3Index(tmp)
        results = idx2.search("prose_archive", "dragon")
        assert [doc["doc_id"] for doc in results] == ["ch1"]


def test_l3_index_persists_multiple_documents():
    with tempfile.TemporaryDirectory() as tmp:
        idx1 = L3Index(tmp)
        idx1.add_document("prose_archive", "ch1", "hero meets dragon")
        idx1.add_document("dialog_archive", "ch1", "hello dragon")
        idx1.add_document("prose_archive", "ch2", "hero meets wizard")

        idx2 = L3Index(tmp)
        prose_results = idx2.search("prose_archive", "hero")
        assert sorted([doc["doc_id"] for doc in prose_results]) == ["ch1", "ch2"]
        dialog_results = idx2.search("dialog_archive", "dragon")
        assert [doc["doc_id"] for doc in dialog_results] == ["ch1"]


def test_l3_index_filters_by_partition_after_reload():
    with tempfile.TemporaryDirectory() as tmp:
        idx1 = L3Index(tmp)
        idx1.add_document("prose_archive", "ch1", "dragon fire")
        idx1.add_document("dialog_archive", "ch1", "dragon speech")

        idx2 = L3Index(tmp)
        prose_results = idx2.search("prose_archive", "dragon")
        assert [doc["doc_id"] for doc in prose_results] == ["ch1"]
        assert all(doc["partition"] == "prose_archive" for doc in prose_results)


def test_l3_index_duplicate_doc_replaces_existing():
    with tempfile.TemporaryDirectory() as tmp:
        idx1 = L3Index(tmp)
        idx1.add_document("prose_archive", "ch1", "old text about swords")
        idx1.add_document("prose_archive", "ch1", "new text about dragons")

        idx2 = L3Index(tmp)
        results = idx2.search("prose_archive", "dragons")
        assert [doc["doc_id"] for doc in results] == ["ch1"]
        assert idx2.search("prose_archive", "swords") == []


from ai_novel.memory.context_assembly import assemble_context

def test_assemble_context():
    with tempfile.TemporaryDirectory() as tmp:
        l2 = L2Store(tmp)
        l2.init_defaults("p1")
        l1 = L1Buffer(tmp)
        l3 = L3Index(tmp)
        ctx = assemble_context("plot-architect", l2, l1, l3, {"scene": "lab"}, "You are Plot Architect")
        assert "<context_assembly>" in ctx
        assert "World_Codex" in ctx
        assert "lab" in ctx


def test_assemble_context_includes_l3_rag_injections():
    with tempfile.TemporaryDirectory() as tmp:
        l2 = L2Store(tmp)
        l2.init_defaults("p1")
        l1 = L1Buffer(tmp)
        l3 = L3Index(tmp)
        l3.add_document("prose_archive", "ch1", "The neon rain fell on cyberpunk streets.")
        l3.add_document("dialog_archive", "ch1", "'Hello,' said Kaito.")
        l3.add_document("prose_archive", "ch2", "The sun rose over Neo-Tokyo.")
        ctx = assemble_context("editor", l2, l1, l3, {"scene": "rain cyberpunk"}, "You are Editor")
        assert "<rag_injections>" in ctx
        assert '<doc partition="prose_archive"' in ctx
        assert "cyberpunk streets" in ctx
        assert "current_task" in ctx
        assert '"scene": "rain cyberpunk"' in ctx


def test_assemble_context_does_not_inject_unrelated_l3_docs():
    with tempfile.TemporaryDirectory() as tmp:
        l2 = L2Store(tmp)
        l2.init_defaults("p1")
        l1 = L1Buffer(tmp)
        l3 = L3Index(tmp)
        l3.add_document("prose_archive", "ch1", "A dragon slept under the mountain.")
        ctx = assemble_context(
            "editor",
            l2,
            l1,
            l3,
            {"scene": "subway rain clue"},
            "You are Editor",
        )
        # Extract the rag_injections section and assert it is empty
        start = ctx.find("<rag_injections>")
        end = ctx.find("</rag_injections>")
        assert start != -1 and end != -1
        injection_block = ctx[start + len("<rag_injections>") : end]
        assert injection_block.strip() == ""
        assert "dragon slept" not in ctx


def test_assemble_context_prefers_matching_l3_docs_over_recent_noise():
    with tempfile.TemporaryDirectory() as tmp:
        l2 = L2Store(tmp)
        l2.init_defaults("p1")
        l1 = L1Buffer(tmp)
        l3 = L3Index(tmp)
        # Older relevant doc
        l3.add_document("prose_archive", "ch1", "The rain revealed the clue under the subway seat.")
        # Recent unrelated doc
        l3.add_document("prose_archive", "ch2", "A dragon flew over the mountain at noon.")
        ctx = assemble_context(
            "editor",
            l2,
            l1,
            l3,
            {"scene": "subway rain clue"},
            "You are Editor",
        )
        assert "rain revealed the clue" in ctx
        assert "dragon flew" not in ctx


def test_assemble_context_uses_task_terms_for_l3_matching():
    with tempfile.TemporaryDirectory() as tmp:
        l2 = L2Store(tmp)
        l2.init_defaults("p1")
        l1 = L1Buffer(tmp)
        l3 = L3Index(tmp)
        # A doc whose text happens to contain JSON punctuation should NOT match
        l3.add_document("prose_archive", "ch1", 'The scene contained braces and quotes like {"key": "value"}.')
        # A doc that matches actual task terms should match
        l3.add_document("prose_archive", "ch2", "The subway rain clue was hidden.")
        ctx = assemble_context(
            "editor",
            l2,
            l1,
            l3,
            {"scene": "subway rain clue", "chapter_seq": 3},
            "You are Editor",
        )
        assert "subway rain clue was hidden" in ctx
        assert "braces and quotes" not in ctx
