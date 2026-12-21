"""Regression tests for Priority 1 review fixes (PG-backed)."""
import sys
import types
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from ai_novel.db.project_repo import ProjectRepository
from ai_novel.memory.character_graph import CharacterGraph
from ai_novel.memory.embedding import DEFAULT_LOCAL_MODEL
from ai_novel.memory.l1_compressor import L1Compressor
from ai_novel.memory.l2_store import L2Store
from ai_novel.memory.l3_builder import L3Builder
from ai_novel.memory.selector import L0Selector
from ai_novel.memory.tension_tracker import TensionTracker
from ai_novel.models import (
    BeatSheet,
    ChapterSummary,
    CharacterDelta,
    StateChanges,
)
from ai_novel.orchestrator.app import NovelOrchestrator
from tests._pg_helpers import create_project


class _DummyEncoder:
    dimension = 512

    def encode(self, texts: list[str]) -> np.ndarray:
        vec = np.zeros((len(texts), 512), dtype=np.float32)
        vec[:, 0] = 1.0
        return vec


class _ScriptedLLM:
    def __init__(self, responses=None):
        self.responses = list(responses or [])

    def invoke(self, _prompt: str) -> str:
        return self.responses.pop(0) if self.responses else "{}"

    __call__ = invoke


INIT = [
    '{"genre": "mystery", "title_candidates": ["Test Novel"], "logline": "L", "tropes": []}',
    '{"setting": "S"}',
    '{"arc": "A", "volume_structure": [{"volume": 1, "chapters": 10}, {"volume": 2, "chapters": 10}], "seeds": []}',
    '{"protagonist": {"name": "Lin"}, "supporting": [{"name": "Su", "role": "partner"}]}',
]


def test_empty_env_vars_fall_back_to_defaults(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_MODEL", "")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    monkeypatch.setenv("EMBEDDING_LOCAL_MODEL", "")

    fake_chat = MagicMock()
    with patch("langchain_openai.ChatOpenAI", fake_chat):
        from ai_novel.cli import _build_llm
        _build_llm()
    assert fake_chat.call_args.kwargs["model"] == "deepseek-flash"

    fake_st = MagicMock()
    monkeypatch.setitem(sys.modules, "sentence_transformers", types.SimpleNamespace(SentenceTransformer=fake_st))
    with patch("ai_novel.memory.embedding._LOCAL_MODEL", None):
        from ai_novel.memory.embedding import _get_local_model
        _get_local_model()
    assert fake_st.call_args.args[0] == DEFAULT_LOCAL_MODEL


def test_beatsheet_keeps_tension_profile_and_clears_breathing_time(pg_pool):
    bs = BeatSheet(
        chapter_id="CH_001",
        structural_role="SETUP",
        tension_profile={
            "opening_beat_tension": 1,
            "inciting_incident_tension": 2,
            "development_tension": 2,
            "climax_tension": 3,
            "resolution_tension": 2,
        },
    )
    assert bs.tension_profile["resolution_tension"] == 2

    orch = NovelOrchestrator(_ScriptedLLM(INIT))
    pid = orch.init_project("tension test")
    orch.confirm_project(pid)

    tt = TensionTracker(pid)
    for ch in (1, 2, 3):
        tt.update(9, ch)
    assert tt.load()["current_curve"]["breathing_time"] is True

    ProjectRepository().update_progress(pid, {"current_chapter": 10})

    with patch("ai_novel.memory.vector_store.create_encoder", return_value=_DummyEncoder()), \
         patch("ai_novel.memory.vector_store.encoder_dimension", return_value=512):
        orch.final_commit(pid, {"chapter_seq": 11, "n5_beat_sheet": bs, "n7_prose": "quiet rest chapter"})

    curve = tt.load()["current_curve"]
    assert curve["breathing_time"] is False
    assert curve["recent_tension"][-1] == pytest.approx(2.0)
    assert curve["chapter_in_volume"] == 1


def test_l2_filter_matches_name_and_l0_keeps_prose_summary_l3(pg_pool):
    create_project("p")
    l2 = L2Store("p")
    l2.init_defaults("p")
    doc = l2.read("Character_Graph")
    doc.payload = {
        "nodes": [
            {"char_id": "PROTAG", "name": "Lin"},
            {"char_id": "CHAR_A", "name": "Su"},
        ],
        "edges": [{"edge_id": "EDGE_001", "from_id": "PROTAG", "to_id": "CHAR_A"}],
    }
    l2.write(doc)

    by_name = l2.filter("Character_Graph", characters=["Lin"])
    assert [n["char_id"] for n in by_name["nodes"]] == ["PROTAG"]
    assert len(by_name["edges"]) == 1

    props_only = l2.filter("Character_Graph", characters=["旧怀表"])
    assert len(props_only["nodes"]) == 2

    with patch("ai_novel.memory.vector_store.create_encoder", return_value=_DummyEncoder()), \
         patch("ai_novel.memory.vector_store.encoder_dimension", return_value=512):
        l3 = L3Builder("p")
        l3.index_chapter("CH_001", "a long enough prose chunk about Lin holding an old watch in the rain")
        selector = L0Selector(l2, L1Compressor("p"), l3)
        hits = selector.get_working_set(
            "beta-reader",
            {"beat_sheet": {"character_assets_used": ["Lin", "旧怀表"]}},
        )["l3_injections"]
    assert any(h.get("partition") == "prose" for h in hits)


def test_commit_resolves_character_by_name_and_edge_ids_do_not_collide(pg_pool):
    cg = CharacterGraph()
    cg.get_or_create_node("PROTAG", name="Lin", char_type="protagonist", tier="S")
    cg.get_or_create_node("CHAR_A", name="Su", char_type="supporting", tier="A")
    cg.get_or_create_node("CHAR_B", name="Chen", char_type="supporting", tier="B")
    e1 = cg.add_edge("PROTAG", "CHAR_A", relation_type="ally")
    e1_upd = cg.add_edge("PROTAG", "CHAR_A", relation_type="rival")
    e2 = cg.add_edge("PROTAG", "CHAR_B", relation_type="ally")
    assert e1.edge_id == e1_upd.edge_id
    assert e2.edge_id != e1.edge_id

    orch = NovelOrchestrator(_ScriptedLLM(INIT))
    pid = orch.init_project("char resolve")
    orch.confirm_project(pid)

    summary = ChapterSummary(
        chapter_id="CH_001",
        summary_200="Lin meets Su",
        state_changes=StateChanges(
            character_deltas=[
                CharacterDelta(id="Lin", arc_stage_progress="intro", relationship_change="Su: rival")
            ]
        ),
    )
    with patch("ai_novel.memory.vector_store.create_encoder", return_value=_DummyEncoder()), \
         patch("ai_novel.memory.vector_store.encoder_dimension", return_value=512):
        orch.final_commit(pid, {"chapter_seq": 1, "chapter_summary": summary, "n7_prose": "Lin meets Su."})

    cg_after = CharacterGraph(L2Store(pid).read_payload("Character_Graph"))
    assert len([n for n in cg_after.nodes if n.name == "Lin"]) == 1
    assert cg_after.get_node("PROTAG").lifecycle.last_appearance == "CH_001"
    edge = cg_after.get_edge_between("PROTAG", "CHAR_A")
    assert edge is not None and edge.relation_type == "rival"
