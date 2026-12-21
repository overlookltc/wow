"""Regression tests for Priority 1 review fixes."""
import json
import sys
import types
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from ai_novel.api.dependencies import get_workspace_root
from ai_novel.db.connection import DBManager
from ai_novel.interact import index as interact_index
from ai_novel.interact.models import PlotOption
from ai_novel.interact.service import InteractService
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


class _DummyEncoder:
    dimension = 4

    def encode(self, texts: list[str]) -> np.ndarray:
        return np.tile(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32), (len(texts), 1))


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


@pytest.fixture(autouse=True)
def _close_db():
    yield
    DBManager.close_all()


def test_empty_env_vars_fall_back_to_defaults(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_MODEL", "")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    monkeypatch.setenv("AI_NOVEL_WORKSPACE", "")
    monkeypatch.setenv("EMBEDDING_LOCAL_MODEL", "")

    assert get_workspace_root().name == "workspace"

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


def test_beatsheet_keeps_tension_profile_and_clears_breathing_time(tmp_path):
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

    orch = NovelOrchestrator(tmp_path, _ScriptedLLM(INIT))
    pid = orch.init_project("tension test")
    orch.confirm_project(pid)
    project_dir = tmp_path / pid

    # Arm breathing_time
    tt = TensionTracker(project_dir)
    for ch in (1, 2, 3):
        tt.update(9, ch)
    assert tt.load()["current_curve"]["breathing_time"] is True

    # Commit chapter 11 (chapter 1 in volume 2) with low tension using resolution_tension key
    manifest_path = project_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["progress"]["current_chapter"] = 10
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with patch("ai_novel.memory.vector_store.create_encoder", return_value=_DummyEncoder()), \
         patch("ai_novel.memory.vector_store.encoder_dimension", return_value=4):
        orch.final_commit(pid, {"chapter_seq": 11, "n5_beat_sheet": bs, "n7_prose": "quiet rest chapter"})

    curve = tt.load()["current_curve"]
    assert curve["breathing_time"] is False
    assert curve["recent_tension"][-1] == pytest.approx(2.0)
    assert curve["chapter_in_volume"] == 1


def test_l2_filter_matches_name_and_l0_keeps_prose_summary_l3(tmp_path):
    l2 = L2Store(tmp_path)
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
         patch("ai_novel.memory.vector_store.encoder_dimension", return_value=4):
        l3 = L3Builder(tmp_path)
        l3.index_chapter("CH_001", "a long enough prose chunk about Lin holding an old watch in the rain")
        selector = L0Selector(l2, L1Compressor(tmp_path), l3)
        hits = selector.get_working_set(
            "beta-reader",
            {"beat_sheet": {"character_assets_used": ["Lin", "旧怀表"]}},
        )["l3_injections"]
    assert any(h.get("partition") == "prose" for h in hits)


def test_commit_resolves_character_by_name_and_edge_ids_do_not_collide(tmp_path):
    cg = CharacterGraph()
    cg.get_or_create_node("PROTAG", name="Lin", char_type="protagonist", tier="S")
    cg.get_or_create_node("CHAR_A", name="Su", char_type="supporting", tier="A")
    cg.get_or_create_node("CHAR_B", name="Chen", char_type="supporting", tier="B")
    e1 = cg.add_edge("PROTAG", "CHAR_A", relation_type="ally")
    e1_upd = cg.add_edge("PROTAG", "CHAR_A", relation_type="rival")
    e2 = cg.add_edge("PROTAG", "CHAR_B", relation_type="ally")
    assert e1.edge_id == e1_upd.edge_id
    assert e2.edge_id != e1.edge_id

    orch = NovelOrchestrator(tmp_path, _ScriptedLLM(INIT))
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
         patch("ai_novel.memory.vector_store.encoder_dimension", return_value=4):
        orch.final_commit(pid, {"chapter_seq": 1, "chapter_summary": summary, "n7_prose": "Lin meets Su."})

    cg_after = CharacterGraph(L2Store(tmp_path / pid).read_payload("Character_Graph"))
    assert len([n for n in cg_after.nodes if n.name == "Lin"]) == 1
    assert cg_after.get_node("PROTAG").lifecycle.last_appearance == "CH_001"
    edge = cg_after.get_edge_between("PROTAG", "CHAR_A")
    assert edge is not None and edge.relation_type == "rival"


def test_interact_store_uses_its_own_workspace_index(tmp_path, monkeypatch):
    env_ws = tmp_path / "env_ws"
    custom_ws = tmp_path / "custom_ws"
    proj_dir = custom_ws / "proj_x"
    proj_dir.mkdir(parents=True)
    (proj_dir / "manifest.json").write_text(json.dumps({"project_id": "proj_x"}), encoding="utf-8")

    monkeypatch.setenv("AI_NOVEL_WORKSPACE", str(env_ws))
    svc = InteractService(proj_dir)
    choice = svc.create_plot_choice(
        "proj_x", 1, "CH_001", "Which?", "",
        [PlotOption(option_id="opt_a", label="A", title="A", description="", hint="")],
    )

    assert (custom_ws / ".interact_index.json").exists()
    assert not (env_ws / ".interact_index.json").exists()
    assert interact_index.get_choice_project(choice.choice_id, workspace=custom_ws) == "proj_x"
    assert svc.get_plot_choice(choice.choice_id) is not None
